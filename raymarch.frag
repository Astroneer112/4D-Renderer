#version 430 core
// GPU port of the sdf class in 4DFunctions.h.
// Runs once per pixel. Keep this in sync with the C++ version (which still drives camera movement).

uniform vec4  uCamPos;
uniform vec4  uFwd;
uniform vec4  uRight;
uniform vec4  uUp;
uniform vec2  uRes;
uniform int   uSpaceView;   // 0 = raymarch (scene), 1 = raymarch_space
// Several cameras in one draw (the bodies' head cameras, brain.h): when uCamCount > 0 the target is a grid
// of uCamCount tiles of uRes, uCamCols per row (row 0 at the bottom), tile k drawn from camera k, which sees
// only its own body (info.x) and the rest of the scene. uCamPos etc. are then unused.
struct Camera { vec4 pos; vec4 fwd; vec4 right; vec4 up; ivec4 info; };
layout(std430, binding = 6) readonly buffer CameraData { Camera cams[]; };
uniform int uCamCount;
uniform int uCamCols;
int gOnlyBody = -1;                                     // >= 0: sdf_body sees only this body

out vec4 fragColor;

const float PI = 3.14159265358979;

// ---- scene parameters (sdf members) ----
const float sharpness    = 0.2;
const float throatLength = 2.0;
const float wormholeRad  = 0.5;
const vec4  wormholePos  = vec4(0.0, 1.0, 0.0, throatLength / 2.0);
const float spaceRad     = 10.0;

// Hard caps: GPU loops must terminate or the driver may kill the context.
const int MAX_MARCH_STEPS = 6000;
const int MAX_SPACE_STEPS = 512;

// Inside the dense part of an arc tube, steps along the tube can be this long (physical 4D units).
// arcStep follows the bend exactly, so this is safe; tested headless: 1.0 and 2.0 render the same
// as a fine-step reference, and 2.0 is no faster (the across-tube limit and the mouths dominate).
const float MAX_TUBE_STEP = 1.0;

// Offset used by the tetrahedral normal estimate in spaceNorm.
const float NORMAL_EPS = 0.002;

const float FAR = 1e9;

// ---- sdf_return ----
struct Hit {
    float dist;
    vec3  color;
    float spaceDensity;
    vec4  densityDir;
    float mouthDist;   // arc tubes only: distance along the arc to the nearer mouth (FAR elsewhere)
    vec2  arcC;        // arc tubes only: centre of the arc in the xw plane
};

Hit mkHit(float d)          { return Hit(d, vec3(1.0), 1.0, vec4(0.0), FAR, vec2(0.0)); }
Hit mkHit(float d, vec3 c)  { return Hit(d, c, 1.0, vec4(0.0), FAR, vec2(0.0)); }
Hit hmin(Hit a, Hit b)      { return (a.dist < b.dist) ? a : b; }

// ---- primitives ----
Hit sdf_extrude_sphere(vec4 p, vec4 c, float r, float h){
    float d  = length(p.xyz - c.xyz) - r;
    float dw = abs(p.w - c.w) - h / 2.0;
    float ext_d  = max(d, 0.0);
    float ext_dw = max(dw, 0.0);
    return mkHit(min(max(d, dw), 0.0) + sqrt(ext_d * ext_d + ext_dw * ext_dw));
}

Hit sdf_arc_tube_xw(vec4 p, vec4 start, vec4 end, bool dir, float r, float density){
    vec4  c    = (start + end) * 0.5;
    vec2  d    = vec2(end.x - start.x, end.w - start.w);
    float rho  = length(d) * 0.5;
    vec2  side = dir ? vec2(d.y, -d.x) : vec2(-d.y, d.x);
    float qx = p.x - c.x, qw = p.w - c.w;
    float d_tube;

    vec4 t = vec4(0.0);
    float u0x = (start.x - c.x) / rho, u0w = (start.w - c.w) / rho;
    float cr = u0x * qw - u0w * qx, dt = u0x * qx + u0w * qw;
    float theta = atan(dir ? cr : -cr, dt);          // 0 at start .. pi at end
    float sArc = rho * theta, L = rho * PI;

    float e0 = r + sharpness, e1 = e0 + 1.0;
    float ramp = smoothstep(e0, e1, sArc) * smoothstep(e0, e1, L - sArc);
    float mouthDist = 0.0;   // off the arc (near the end caps) counts as "at a mouth"
    if(qx * side.x + qw * side.y >= 0.0){
        mouthDist = min(sArc, L - sArc);
        float qm      = length(vec2(qx, qw));
        float inPlane = qm - rho;
        float perp2   = (p.y - c.y)*(p.y - c.y) + (p.z - c.z)*(p.z - c.z);
        d_tube = sqrt(inPlane*inPlane + perp2);
        if(qm > 1e-6) t = vec4(-qw / qm, 0.0, 0.0, qx / qm);
    } else {
        float ds = length(p - start), de = length(p - end);
        d_tube = min(ds, de);
        float sm = length(side);
        vec4 tS = vec4(side.x / sm, 0.0, 0.0, side.y / sm);
        t = (ds < de) ? tS : -tS;
    }
    Hit o = mkHit(d_tube - r);
    o.densityDir   = t;
    o.spaceDensity = 1.0 + (density - 1.0) * ramp;
    o.mouthDist    = mouthDist;
    o.arcC         = c.xw;
    return o;
}

Hit sdf_hypercylinder_xw(vec4 p, vec4 c, float r){
    return mkHit(length(vec2(p.x - c.x, p.w - c.w)) - r);
}

// ---- STL models ----
// GLSL can't read files, so models are listed in main.cpp (stlObjects) and loaded by stl.h, which sends
// every triangle here as an array, plus a BVH (a tree of boxes over the triangles) so a distance query
// only tests the few triangles near the point. Object i's placement (centre found by walking its offset
// along the space from its origin, axes along the space there, rot applied) is computed on the CPU.
const int MAX_STL   = 8;                // must match MAX_STL in stl.h
const int STL_STACK = 32;               // must match STL_STACK in stl.h
// A query only searches this far (world units). Past it, it returns this value, which is still a safe
// lower bound for the raymarcher, so far-away rays don't walk the tree for nothing.
// Tested headless with the teapot filling the view at 1440x1080: 0.1 took 20 ms a frame against 43 ms at
// 1.0 and 61 ms at 2.0, and it also filled in 262 pixels along the outline that came out black at 1.0.
const float STL_QUERY_CAP = 0.1;
uniform int           uStlCount;            // 0 when no models are loaded
uniform samplerBuffer uStlTris;             // 3 texels per triangle: vertices in model units
uniform samplerBuffer uStlNodes;            // 2 texels per BVH node: (min.xyz, a) and (max.xyz, count),
                                            // a and count stored as int bits. Leaf: count > 0, triangles
                                            // [a, a+count). Inner: left child = this + 1, right child = a.
uniform vec4          uStlCenter[MAX_STL];  // object centre on the space
uniform mat4          uStlAxes[MAX_STL];    // rows: model x, y, z axes in 4D, then the space's normal
uniform int           uStlRoot[MAX_STL];    // the object's root node
uniform vec4          uStlParams[MAX_STL];  // x: scale (world units per model unit), y: half thickness along the normal
uniform vec3          uStlColor[MAX_STL];

float dot2(vec3 v){ return dot(v, v); }

// squared distance from q to triangle abc (Inigo Quilez)
float udTriangle2(vec3 q, vec3 a, vec3 b, vec3 c){
    vec3 ba = b - a, qa = q - a, cb = c - b, qb = q - b, ac = a - c, qc = q - c;
    vec3 nor = cross(ba, ac);
    return (sign(dot(cross(ba, nor), qa)) + sign(dot(cross(cb, nor), qb)) + sign(dot(cross(ac, nor), qc)) < 2.0)
        ? min(min(dot2(ba * clamp(dot(ba, qa) / dot2(ba), 0.0, 1.0) - qa),
                  dot2(cb * clamp(dot(cb, qb) / dot2(cb), 0.0, 1.0) - qb)),
                  dot2(ac * clamp(dot(ac, qc) / dot2(ac), 0.0, 1.0) - qc))
        : dot(nor, qa) * dot(nor, qa) / dot2(nor);
}

// squared distance from q to BVH node n's box (0 inside it)
float stlBoxDist2(vec3 q, int n){
    vec3 d = max(max(texelFetch(uStlNodes, 2 * n).xyz - q, q - texelFetch(uStlNodes, 2 * n + 1).xyz), 0.0);
    return dot(d, d);
}

// Unsigned distance (model units) from q to the nearest triangle under `root`, searching up to `cap`.
float stlMeshDist(vec3 q, int root, float cap){
    float rootD2 = stlBoxDist2(q, root);
    if(rootD2 >= cap * cap) return sqrt(rootD2);      // outside the model's box: the box distance is a safe lower bound
    float best = cap * cap;
    int stack[STL_STACK];
    int sp = 0;
    stack[sp++] = root;
    while(sp > 0){
        int  n = stack[--sp];
        vec4 lo = texelFetch(uStlNodes, 2 * n), hi = texelFetch(uStlNodes, 2 * n + 1);
        vec3 d = max(max(lo.xyz - q, q - hi.xyz), 0.0);
        if(dot(d, d) >= best) continue;               // can't hold anything closer than what we have
        int a = floatBitsToInt(lo.w), count = floatBitsToInt(hi.w);
        if(count > 0){
            for(int k = 0; k < count; ++k){
                int t = 3 * (a + k);
                best = min(best, udTriangle2(q, texelFetch(uStlTris, t).xyz, texelFetch(uStlTris, t + 1).xyz,
                                                texelFetch(uStlTris, t + 2).xyz));
            }
        } else {
            // visit the nearer child first (pushed last); skip a child whose box is already too far
            int   l = n + 1, r = a;
            float dl = stlBoxDist2(q, l), dr = stlBoxDist2(q, r);
            if(dl < dr){ if(dr < best) stack[sp++] = r; if(dl < best) stack[sp++] = l; }
            else       { if(dl < best) stack[sp++] = l; if(dr < best) stack[sp++] = r; }
        }
    }
    return sqrt(best);
}

Hit sdf_stl(vec4 p, int i){
    vec4  l     = uStlAxes[i] * (p - uStlCenter[i]);         // xyz: along the model's axes, w: off the space
    float scale = uStlParams[i].x;
    float d3    = stlMeshDist(l.xyz / scale, uStlRoot[i], STL_QUERY_CAP / scale) * scale;
    // give the 3D model a thickness along the space's normal (like sdf_extrude_sphere does in w)
    float dn = abs(l.w) - uStlParams[i].y;
    return mkHit(min(max(d3, dn), 0.0) + length(max(vec2(d3, dn), 0.0)), uStlColor[i]);
}

// ---- bodies (boxes posed by body.h, uploaded by BodyRenderer) ----
// Every body's data is in one storage buffer: per body a bounding box, a sphere per group of parts
// (torso + head, arms, legs) and the parts themselves, then a BVH over every body's parts. The main view
// walks the BVH (hundreds of bodies may stand in the same place); a head camera tests only its own body.
const int MAX_BODIES      = 256;                // must match the constants in body.h
const int MAX_BODY_PARTS  = 16;                 // per body
const int MAX_BODY_GROUPS = 8;                  // per body
struct BodyPart  { mat4 axes;                   // rows: box x, y, z axes in 4D, then the space's normal
                   vec4 center;                 // box centre on the space
                   vec4 halfSize;               // xyz: half sizes, w: half thickness along the normal
                   vec4 color;                  // rgb
                   vec4 paint; };               // xyz: a face painted white (outward along the box's axes), 0 = none
struct BodyGroup { vec4 center;                 // xyz w: sphere centre
                   vec4 info; };                // x: radius, y: first part, z: end part (within the body)
struct BodyBound { mat4 axes;                   // whole-body box: rows body x, y, z, the space's normal,
                   vec4 center;                 // centre,
                   vec4 halfSize;               // half sizes,
                   vec4 sphere;                 // x: radius of the sphere around the box (same centre)
                   ivec4 info; };               // x: parts, y: groups
struct BodyNode  { vec4 mn; vec4 mx;            // 4D box around the node's parts
                   ivec4 kids;                  // left, right, leaf (1)
                   ivec4 parts; };              // a leaf's parts (index into bodyPart; -1: none)
layout(std430, binding = 5) readonly buffer BodyData {
    ivec4     bodyHeader;                       // x: number of bodies, y: BVH nodes (root first)
    vec4      bodiesCenter;                     // a sphere around every body:
    vec4      bodiesRadius;                     // x: its radius
    vec4      bvhOrigin;                        // the BVH's frame: origin and rows (orthonormal)
    mat4      bvhAxes;
    BodyBound bodyBound[MAX_BODIES];
    BodyGroup bodyGroup[MAX_BODIES * MAX_BODY_GROUPS];
    BodyPart  bodyPart[MAX_BODIES * MAX_BODY_PARTS];
    BodyNode  bodyNode[];
};

const vec3  BODY_LINE_COLOR = vec3(1.0);
const float BODY_LINE_WIDTH = 0.006;            // world units; a body is 1 unit tall
const float BODY_BOUND_SKIP = 0.05;             // farther than this from a body's box: step by the box alone
const float BODY_PRUNE_SLACK = 0.0002;          // BVH nodes at most this much nearer than the nearest box are skipped

// `limit`: distance to the rest of the scene. Bodies and boxes that can't be closer than that are skipped,
// and FAR is returned when nothing is (scene_sdf then keeps the rest of the scene, as before).
// Distance from p to body part i (bestD, bi, bl: the nearest so far, its index and p in its box's axes).
void bodyPartTest(int i, vec4 p, inout float bestD, inout int bi, inout vec3 bl){
    vec4  l  = bodyPart[i].axes * (p - bodyPart[i].center);   // xyz: along the box's axes, w: off the space
    vec3  q  = abs(l.xyz) - bodyPart[i].halfSize.xyz;
    float d3 = length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
    float dn = abs(l.w) - bodyPart[i].halfSize.w;             // thickness along the normal, like sdf_stl
    float d  = min(max(d3, dn), 0.0) + length(max(vec2(d3, dn), 0.0));
    if(d < bestD){ bestD = d; bi = i; bl = l.xyz; }
}
float bodyNodeDist(int n, vec4 q){ return length(max(max(bodyNode[n].mn - q, q - bodyNode[n].mx), 0.0)); }   // q in the BVH's frame

// `limit`: distance to the rest of the scene. Bodies and boxes that can't be closer than that are skipped,
// and FAR is returned when nothing is (scene_sdf then keeps the rest of the scene, as before). Far from
// every box (more than BODY_BOUND_SKIP) the distance to the bounds is returned as a safe step, no surface.
Hit sdf_body(vec4 p, float limit){
    float bestD = limit;                                // nearest box so far
    float stepD = limit;                                // nearest far-away bound (a safe step, no surface)
    int   bi = -1;
    vec3  bl = vec3(0.0);                               // nearest box's local position
    int n = min(bodyHeader.x, MAX_BODIES);
    if(gOnlyBody >= 0){                                 // a head camera: only its own body
        int b = gOnlyBody;
        if(b >= n) return mkHit(FAR);
        if(length(p - bodyBound[b].center) - bodyBound[b].sphere.x >= limit) return mkHit(FAR);
        // Distance to the whole-body box (only the outside matters: inside it the boxes are checked anyway).
        float db = length(max(abs(bodyBound[b].axes * (p - bodyBound[b].center)) - bodyBound[b].halfSize, 0.0));
        if(db >= limit) return mkHit(FAR);
        if(db > BODY_BOUND_SKIP) return mkHit(db);      // the body is never closer than its box
        for(int g = 0; g < bodyBound[b].info.y; ++g){
            BodyGroup grp = bodyGroup[b * MAX_BODY_GROUPS + g];
            if(length(p - grp.center) - grp.info.x >= bestD) continue;
            for(int k = int(grp.info.y); k < int(grp.info.z); ++k) bodyPartTest(b * MAX_BODY_PARTS + k, p, bestD, bi, bl);
        }
    } else {                                            // the main view: every body, through the BVH
        if(n == 0 || bodyHeader.y == 0 || length(p - bodiesCenter) - bodiesRadius.x >= limit) return mkHit(FAR);
        vec4 q = bvhAxes * (p - bvhOrigin);
        int stack[32];
        int sp = 0;
        stack[sp++] = 0;
        while(sp > 0){
            int nd = stack[--sp];
            float d = bodyNodeDist(nd, q);
            // (BODY_PRUNE_SLACK: boxes that coincide with the nearest one, as every body's do at the start of an
            // episode, have bounds as near as it up to rounding; they can't make a visible difference)
            if(d >= min(bestD, stepD) - BODY_PRUNE_SLACK) continue;
            if(d > BODY_BOUND_SKIP){ stepD = d; continue; }   // nothing in it is closer than its box
            ivec4 kids = bodyNode[nd].kids;
            if(kids.z == 1){
                ivec4 parts = bodyNode[nd].parts;
                for(int k = 0; k < 4; ++k){ if(parts[k] < 0) break; bodyPartTest(parts[k], p, bestD, bi, bl); }
            } else if(sp < 31){                         // nearer child on top
                float dl = bodyNodeDist(kids.x, q), dr = bodyNodeDist(kids.y, q);
                if(dl < dr){ stack[sp++] = kids.y; stack[sp++] = kids.x; }
                else       { stack[sp++] = kids.x; stack[sp++] = kids.y; }
            }
        }
    }
    if(bi < 0 || stepD < bestD) return stepD < limit ? mkHit(stepD) : mkHit(FAR);

    vec3 h = bodyPart[bi].halfSize.xyz;
    vec3 color = bodyPart[bi].color.rgb;
    // On an edge when the point is within the line width of two faces at once.
    vec3 atFace = step(h - BODY_LINE_WIDTH, abs(bl));
    if(atFace.x + atFace.y + atFace.z >= 2.0) color = BODY_LINE_COLOR;
    // On the painted face (rays stop up to 0.001 outside a surface, so allow a little slack).
    vec3 pf = bodyPart[bi].paint.xyz;
    if(dot(pf, pf) > 0.0 && dot(bl, pf) >= dot(h, abs(pf)) - 0.002) color = BODY_LINE_COLOR;
    return mkHit(bestD, color);
}

Hit union_round(Hit a, Hit b, float r){
    vec2 q = max(vec2(r - a.dist, r - b.dist), 0.0);
    Hit closer = hmin(a, b);
    closer.dist = max(closer.dist, r) - length(q);
    return closer;
}

// ---- scene ----
Hit sdf_wormholes(vec4 p){
    Hit wormhole0 = sdf_extrude_sphere(p, wormholePos, wormholeRad, throatLength);
    Hit wormhole1 = sdf_arc_tube_xw(p, vec4(10.0, 1.0, 0.0, -10.0),
                                       vec4(10.0, 1.0, 0.0, throatLength * 2.0 + spaceRad * 3.0),
                                       true, wormholeRad, 1.0 / 66.0);
    return hmin(wormhole0, wormhole1);
}

Hit space_sdf(vec4 p){
    Hit space0 = sdf_hypercylinder_xw(p, vec4(0.0, 0.0, 0.0, -spaceRad), spaceRad);
    space0.color = vec3(1.0, 0.0, 0.0);
    Hit space1 = sdf_hypercylinder_xw(p, vec4(0.0, 0.0, 0.0, throatLength + spaceRad), spaceRad);
    space1.color = vec3(0.0, 1.0, 0.0);
    Hit space2 = sdf_hypercylinder_xw(p, vec4(0.0, 0.0, 0.0, throatLength * 2.0 + spaceRad * 3.0), spaceRad);
    space2.color = vec3(0.0, 0.0, 1.0);

    Hit a = hmin(hmin(space0, space1), space2);
    Hit b = sdf_wormholes(p);
    return union_round(a, b, sharpness);
}

Hit scene_sdf(vec4 p){
    Hit floor = mkHit(p.y, space_sdf(p).color);
    for(int i = 0; i < uStlCount; ++i) floor = hmin(floor, sdf_stl(p, i));   // models from main.cpp's stlObjects
    floor = hmin(floor, sdf_body(p, floor.dist));                             // the bodies from body.h
    return floor;
}

// ---- geometry helpers ----
// Tetrahedral (4-simplex) gradient estimate: 5 SDF samples instead of 8 for central differences.
// The 5 offsets are the corners of a regular 4D simplex: unit length, summing to zero, and evenly
// spread, so sum(u_i * f(p + eps*u_i)) points along the gradient.
const float S_A = 0.5590170;    // 1 / sqrt(3.2)
const float S_B = 0.2500000;    // (1/sqrt(5)) / sqrt(3.2)
const float S_C = 1.0;          // (4/sqrt(5)) / sqrt(3.2)
const vec4 SIMPLEX_U0 = vec4( S_A,  S_A,  S_A, -S_B);
const vec4 SIMPLEX_U1 = vec4( S_A, -S_A, -S_A, -S_B);
const vec4 SIMPLEX_U2 = vec4(-S_A,  S_A, -S_A, -S_B);
const vec4 SIMPLEX_U3 = vec4(-S_A, -S_A,  S_A, -S_B);
const vec4 SIMPLEX_U4 = vec4( 0.0,  0.0,  0.0,  S_C);

vec4 spaceNorm(vec4 p){
    vec4 g = SIMPLEX_U0 * space_sdf(p + SIMPLEX_U0 * NORMAL_EPS).dist
           + SIMPLEX_U1 * space_sdf(p + SIMPLEX_U1 * NORMAL_EPS).dist
           + SIMPLEX_U2 * space_sdf(p + SIMPLEX_U2 * NORMAL_EPS).dist
           + SIMPLEX_U3 * space_sdf(p + SIMPLEX_U3 * NORMAL_EPS).dist
           + SIMPLEX_U4 * space_sdf(p + SIMPLEX_U4 * NORMAL_EPS).dist;
    float m = length(g);
    if(m < 1e-8) return vec4(0.0);
    return g / m;
}

vec4 rotAB(vec4 v, vec4 a, vec4 b){
    float c = dot(a, b);
    vec4 w = b - a * c;
    float s = length(w);
    if(s < 1e-7) return v;
    w = w / s;
    float va = dot(v, a), vw = dot(v, w);
    return v + a * ((c - 1.0) * va - s * vw) + w * (s * va + (c - 1.0) * vw);
}

vec4 projectToSpace(vec4 p){
    for(int i = 0; i < 5; ++i){
        float d = space_sdf(p).dist;
        if(abs(d) < 1e-5) break;
        vec4 n = spaceNorm(p);
        if(length(n) == 0.0) break;
        p = p - n * d;
    }
    return p;
}

vec4 feltToPhys(Hit s, vec4 dir){
    if(length(s.densityDir) == 0.0) return dir / s.spaceDensity;    // isotropic
    float a = dot(dir, s.densityDir);
    return dir + s.densityDir * (a * (1.0 / s.spaceDensity - 1.0));
}

// ---- arc tube stepping ----
// Rotate a 4D vector in the xw plane by angle a. Positive a turns +x toward +w, which is the same
// sense as densityDir t = (-q.w, 0, 0, q.x)/|q| in sdf_arc_tube_xw.
vec4 rotXW(vec4 v, float a){
    float c = cos(a), s = sin(a);
    return vec4(v.x * c - v.w * s, v.y, v.z, v.x * s + v.w * c);
}

// Fix 1: one step inside an arc tube that follows the bend exactly.
// The part of the step across the tube is a straight move (it is short: limited to minStep),
// and the part along the tube is a rotation about the arc centre C. A straight chord would drift
// outward and get pushed around the tube's cross-section by projectToSpace.
// dir is carried by the same rotation (this replaces the rotAB transport for these steps).
void arcStep(inout vec4 p, inout vec4 dir, vec2 C, float density, float f){
    vec2  q0 = vec2(p.x - C.x, p.w - C.y);
    float r0 = length(q0);
    vec4  t  = vec4(-q0.y, 0.0, 0.0, q0.x) / r0;
    float dt = dot(dir, t);

    p += (dir - t * dt) * f;                          // across the tube: not compressed by density

    float rMid = 0.5 * (r0 + length(vec2(p.x - C.x, p.w - C.y)));
    float ang  = (dt / density) * f / rMid;           // along the tube: physical arc length / radius
    vec4  c4   = vec4(C.x, 0.0, 0.0, C.y);
    vec4  off  = p - c4;
    float rOff = length(off.xw);
    off = rotXW(off, ang);
    // For tiny angles cos() rounds to exactly 1 in float, so each rotation grows the radius slightly.
    // Over thousands of steps that pushes rays toward the outer side; restore the radius exactly.
    off.xw *= rOff / length(off.xw);
    p   = c4 + off;
    dir = rotXW(dir, ang);
}

// Fix 2: the real geodesic bending inside a bent tube whose inner side is shorter.
// The felt length of the tube at distance r from the arc centre is proportional to r, so
//   (a) r * (along-tube part of dir) is conserved as the ray moves between sides, and
//   (b) the across-tube part is pushed toward larger r (the outer side) by dt^2 / r per unit felt length.
// rBefore is r at the start of the step, n the surface normal at p, f the felt length of the step.
vec4 tubeBend(vec4 dir, vec4 p, vec2 C, float rBefore, vec4 n, float f){
    vec2  q  = vec2(p.x - C.x, p.w - C.y);
    float r  = length(q);
    vec4  t  = vec4(-q.y, 0.0, 0.0, q.x) / r;
    vec4  er = vec4( q.x, 0.0, 0.0, q.y) / r;         // direction of increasing r

    float dt   = dot(dir, t);
    vec4  perp = dir - t * dt;
    perp += (er - n * dot(er, n)) * (dt * dt / r) * f;      // (b), kept along the surface

    float dtNew = dt * rBefore / r;                         // (a)
    // (a) and (b) together keep the length at 1 to first order; normalise away the small remainder.
    // (Don't force the across-tube part to sqrt(1 - dtNew^2): for a ray aimed straight down the
    // tube that is 0 on the first step and would cancel the push from (b).)
    return normalize(t * dtNew + perp);
}

// ---- marchers ----
Hit raymarch(vec4 p, vec4 dir){
    float dist  = scene_sdf(p).dist;
    float moved = 0.0;
    int minCounter = 0;

    for(int i = 0; i < MAX_MARCH_STEPS; ++i){
        if(dist <= 0.001) return mkHit(moved, scene_sdf(p).color);
        if(moved >= 10.0) return mkHit(-1.0);

        Hit throat = sdf_wormholes(p);
        float minStep = 0.1 * wormholeRad;

        Hit here = space_sdf(p);
        vec4  v = feltToPhys(here, dir);
        float vLen = length(v);

        float step;
        // Distance along the arc before the density ramp starts (e1 in sdf_arc_tube_xw).
        float safeAlong = throat.mouthDist - (wormholeRad + sharpness + 1.0);
        bool inTube = throat.dist < sharpness && safeAlong > minStep && length(throat.densityDir) > 0.0;
        if(inTube){
            // Deep inside an arc tube: density is constant here, so steps along the tube can be long.
            step = min(safeAlong, MAX_TUBE_STEP);
            // The part of the step going around the tube's small cross-section (radius wormholeRad)
            // must stay at minStep, or the ray would jump off the surface.
            vec4  t = throat.densityDir;
            float perpFrac = length(v - t * dot(v, t)) / vLen;
            step = max(minStep, min(step, minStep / max(perpFrac, 1e-4)));
            step = min(dist, step);
        } else {
            step = min(dist, max(throat.dist - sharpness, minStep));
        }

        float f = step / vLen;
        moved += f;
        float rBefore = 0.0;
        if(inTube){
            rBefore = length(vec2(p.x - throat.arcC.x, p.w - throat.arcC.y));
            arcStep(p, dir, throat.arcC, here.spaceDensity, f);
        } else {
            p = p + v * f;
        }

        if(step == minStep){
            minCounter += 1;
            if(minCounter >= 2000) return mkHit(-1.0);
        } else {
            minCounter = 0;
        }

        p = projectToSpace(p);
        vec4 n = spaceNorm(p);

        if(inTube){
            dir = tubeBend(dir, p, throat.arcC, rBefore, n, f);   // arcStep already carried dir around the bend
        } else {
            Hit there = space_sdf(p);
            vec4 t0 = here.densityDir, t1 = there.densityDir;
            if(here.spaceDensity < 1.0 && length(t0) > 0.0 && length(t1) > 0.0){
                if(dot(t0, t1) < 0.0) t1 = -t1;     // guard against a sign flip
                dir = rotAB(dir, t0, t1);           // carry dir around the bend
            }
        }

        if(length(n) > 0.0){
            vec4 t = dir - n * dot(dir, n);
            if(length(t) > 1e-6) dir = normalize(t);
        }

        dist = scene_sdf(p).dist;
    }
    return mkHit(-1.0);   // ran out of steps
}

Hit raymarch_space(vec4 p, vec4 dir){
    float dist  = space_sdf(p).dist;
    float moved = 0.0;
    for(int i = 0; i < MAX_SPACE_STEPS; ++i){
        if(dist <= 0.01) return mkHit(moved, space_sdf(p).color);
        if(moved >= 50.0) return mkHit(-1.0);
        p = p + dir * dist;
        moved += dist;
        dist = space_sdf(p).dist;
    }
    return mkHit(-1.0);
}

void main(){
    // Match the CPU pixel mapping exactly: x,y are integer pixel indices with y=0 at the top.
    vec2 pix = floor(gl_FragCoord.xy);
    vec4 camPos = uCamPos, camFwd = uFwd, camRight = uRight, camUp = uUp;
    if(uCamCount > 0){                                  // camera grid: which tile, and the pixel within it
        int col = int(pix.x / uRes.x), row = int(pix.y / uRes.y);
        int k = row * uCamCols + col;
        if(col >= uCamCols || k >= uCamCount){ fragColor = vec4(0.0); return; }
        pix -= vec2(float(col), float(row)) * uRes;
        camPos = cams[k].pos; camFwd = cams[k].fwd; camRight = cams[k].right; camUp = cams[k].up;
        gOnlyBody = cams[k].info.x;
    }
    // scale x by width/height so pixels stay square on non-square windows (vertical FOV is unchanged)
    float screenX = (pix.x / uRes.x - 0.5) * (uRes.x / uRes.y);
    float screenY = 0.5 - (uRes.y - 1.0 - pix.y) / uRes.y;
    vec4 dir = normalize(camFwd + camRight * screenX + camUp * screenY);

    Hit h;
    float falloff;
    if(uSpaceView == 1){ h = raymarch_space(camPos, dir); falloff = 50.0; }
    else               { h = raymarch(camPos, dir);       falloff = 10.0; }

    if(h.dist < 0.0){
        fragColor = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float brightness = clamp(1.0 - h.dist / falloff, 0.0, 1.0);
    fragColor = vec4(h.color * brightness, 1.0);
}

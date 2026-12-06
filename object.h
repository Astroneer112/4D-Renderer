#pragma once
// Object: the base class for things that live on the curved space and can take part in physics.h.
//
// Every object has:
//   position   a 4D point on the space (its origin: a body's base point, a mesh's bounding-box centre)
//   rotation   its orientation, relative to the space's tangent directions at position (sdf::tangentFrame)
//   velocity   4D, kept tangent to the space
//   angularVelocity  radians per second about its centre of mass (massProperties), in its local axes:
//              off-centre contacts tip and spin it
//   gravity    whether physics.h pulls it down
//   collision  whether physics.h keeps it out of the scene and out of other colliding objects
//   an optional triangle mesh + BVH (loadMesh), used by the default sdf() and contactPoints()
//   sdf(p)     its distance function in 4D world space, overridable (Body overrides it with its boxes)
//   velocityAt / invMassAt / impulseAt / pushAt: how contacts push it (rigid by default; a Body overrides
//              them so a contact pushes the part it touches)
//
// Local coordinates: x, y, z along the object's axes (axis(0..2)), w along the space's normal (axis(3)).
// Objects have a thickness of 2 * halfThickness along the normal, like the STL models in raymarch.frag.
//
// Note: the method is called sdf like the space class `sdf` in 4DFunctions.h. Inside Object and its
// subclasses the plain name means the method, so the space class is written ::sdf there.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "4DFunctions.h"
#include "stl.h"   // StlMesh, loadStl, StlNode, stlBuild

struct Mat3 {
    float m[3][3];
    static Mat3 identity(){ Mat3 r{}; r.m[0][0] = r.m[1][1] = r.m[2][2] = 1; return r; }
    // Euler angles in degrees applied X, then Y, then Z (R = Rz * Ry * Rx, same as stl.h).
    static Mat3 fromEulerDeg(vec3 deg){
        const float d2r = (float)M_PI / 180.0f;
        float cx = std::cos(deg.x * d2r), sx = std::sin(deg.x * d2r), cy = std::cos(deg.y * d2r), sy = std::sin(deg.y * d2r);
        float cz = std::cos(deg.z * d2r), sz = std::sin(deg.z * d2r);
        Mat3 r;
        r.m[0][0] = cz*cy; r.m[0][1] = cz*sy*sx - sz*cx; r.m[0][2] = cz*sy*cx + sz*sx;
        r.m[1][0] = sz*cy; r.m[1][1] = sz*sy*sx + cz*cx; r.m[1][2] = sz*sy*cx - cz*sx;
        r.m[2][0] = -sy;   r.m[2][1] = cy*sx;            r.m[2][2] = cy*cx;
        return r;
    }
    Mat3 operator*(const Mat3& o) const {
        Mat3 r{};
        for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b)
            for(int k = 0; k < 3; ++k) r.m[a][b] += m[a][k] * o.m[k][b];
        return r;
    }
    vec3 operator*(const vec3& v) const {
        return vec3(m[0][0]*v.x + m[0][1]*v.y + m[0][2]*v.z,
                    m[1][0]*v.x + m[1][1]*v.y + m[1][2]*v.z,
                    m[2][0]*v.x + m[2][1]*v.y + m[2][2]*v.z);
    }
    vec3 transposeMul(const vec3& v) const {     // R^T v (the inverse rotation)
        return vec3(m[0][0]*v.x + m[1][0]*v.y + m[2][0]*v.z,
                    m[0][1]*v.x + m[1][1]*v.y + m[2][1]*v.z,
                    m[0][2]*v.x + m[1][2]*v.y + m[2][2]*v.z);
    }
    Mat3 operator+(const Mat3& o) const { Mat3 r; for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b) r.m[a][b] = m[a][b] + o.m[a][b]; return r; }
    Mat3 transpose() const { Mat3 r; for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b) r.m[a][b] = m[b][a]; return r; }
    Mat3 inverse() const {
        const float (&a)[3][3] = m;
        float c00 = a[1][1]*a[2][2] - a[1][2]*a[2][1], c01 = a[1][2]*a[2][0] - a[1][0]*a[2][2], c02 = a[1][0]*a[2][1] - a[1][1]*a[2][0];
        float det = a[0][0]*c00 + a[0][1]*c01 + a[0][2]*c02;
        if(std::abs(det) < 1e-30f) return Mat3{};
        float id = 1.0f / det;
        Mat3 r;
        r.m[0][0] = c00 * id; r.m[0][1] = (a[0][2]*a[2][1] - a[0][1]*a[2][2]) * id; r.m[0][2] = (a[0][1]*a[1][2] - a[0][2]*a[1][1]) * id;
        r.m[1][0] = c01 * id; r.m[1][1] = (a[0][0]*a[2][2] - a[0][2]*a[2][0]) * id; r.m[1][2] = (a[0][2]*a[1][0] - a[0][0]*a[1][2]) * id;
        r.m[2][0] = c02 * id; r.m[2][1] = (a[0][1]*a[2][0] - a[0][0]*a[2][1]) * id; r.m[2][2] = (a[0][0]*a[1][1] - a[0][1]*a[1][0]) * id;
        return r;
    }
    // Rotation by |v| radians about v.
    static Mat3 axisAngle(vec3 v){
        float th = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
        if(th < 1e-12f) return identity();
        float x = v.x / th, y = v.y / th, z = v.z / th, c = std::cos(th), s = std::sin(th), t = 1 - c;
        Mat3 r;
        r.m[0][0] = t*x*x + c;   r.m[0][1] = t*x*y - s*z; r.m[0][2] = t*x*z + s*y;
        r.m[1][0] = t*x*y + s*z; r.m[1][1] = t*y*y + c;   r.m[1][2] = t*y*z - s*x;
        r.m[2][0] = t*x*z - s*y; r.m[2][1] = t*y*z + s*x; r.m[2][2] = t*z*z + c;
        return r;
    }
    // Removes rounding drift so the columns stay unit length and perpendicular.
    void orthonormalize(){
        vec3 c0(m[0][0], m[1][0], m[2][0]), c1(m[0][1], m[1][1], m[2][1]);
        auto dot = [](vec3 a, vec3 b){ return a.x*b.x + a.y*b.y + a.z*b.z; };
        auto unit = [&](vec3 a){ return a * (1.0f / std::sqrt(dot(a, a))); };
        c0 = unit(c0);
        c1 = unit(c1 - c0 * dot(c0, c1));
        vec3 c2(c0.y*c1.z - c0.z*c1.y, c0.z*c1.x - c0.x*c1.z, c0.x*c1.y - c0.y*c1.x);
        m[0][0] = c0.x; m[1][0] = c0.y; m[2][0] = c0.z;
        m[0][1] = c1.x; m[1][1] = c1.y; m[2][1] = c1.z;
        m[0][2] = c2.x; m[1][2] = c2.y; m[2][2] = c2.z;
    }
};

inline float dot3(const vec3& a, const vec3& b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
inline vec3  cross3(const vec3& a, const vec3& b){ return vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); }


class Object {
    friend class GpuBodyPhysics;           // (gpu_physics.h mirrors bodies to and from the GPU)
public:
    vec4  position;                        // on the space
    Mat3  rotation = Mat3::identity();     // relative to the space's tangent frame at position
    vec4  velocity;                        // world units per second, tangent to the space
    vec3  angularVelocity;                 // radians per second about the centre of mass, in local axes
    bool  gravity   = false;
    bool  collision = false;
    bool  fixed     = false;               // collides but is never moved (infinite mass)
    float mass      = 1.0f;                // only matters when two moving objects collide
    float friction  = 0.6f;                // Coulomb friction coefficient when touching something
    float halfThickness = 0.25f;           // extent along the space's normal

    // Optional mesh (model units, centred on its bounding box), scaled by meshScale into local units.
    std::vector<float>   tris;             // 9 floats per triangle
    std::vector<StlNode> nodes;            // BVH, same layout as stl.h (root = 0)
    float meshScale = 1.0f;

    bool dirty = true;                     // set when the object moved or changed shape (for re-uploading)

    // Sleeping (physics.h): an object that has barely moved for a while stops being simulated until something
    // wakes it (a moving object touching it, giving it a velocity, or wake()).
    bool  asleep = false;
    float stillTime = 0;                   // seconds it has been nearly still
    std::vector<vec4> lastPoints;          // its contact points last step, to measure how fast it moves
    void wake(){ asleep = false; stillTime = 0; lastPoints.clear(); }
    // Stops all motion (used when it falls asleep). Override to also stop internal motion.
    virtual void stopMotion(){ velocity = vec4(); angularVelocity = vec3(0, 0, 0); }

    virtual ~Object() = default;

    // Puts the object at origin (projected onto the space) + offset walked along the space,
    // turned by rotDeg (degrees, X then Y then Z).
    void place(::sdf& space, vec4 origin, vec3 offset, vec3 rotDeg){
        vec4 o = space.projectToSpace(origin);
        position = space.localToWorld(o, offset, space.tangentFrame(o));
        rotation = Mat3::fromEulerDeg(rotDeg);
        refreshFrame(space);
    }

    // Puts the object back onto the space and recomputes its 4D axes after position or rotation changed.
    void refreshFrame(::sdf& space){
        position = space.projectToSpace(position);
        ::sdf::Frame fr = space.tangentFrame(position);
        E[0] = fr.x; E[1] = fr.y; E[2] = fr.z;
        normal = space.spaceNorm(position);
        rotation.orthonormalize();
        updateAxes();
    }

    // Recomputes the 4D axes from rotation, keeping the space's directions from the last refreshFrame()
    // (cheap; for small changes inside one physics step).
    void updateAxes(){
        for(int k = 0; k < 3; ++k) B[k] = E[0] * rotation.m[0][k] + E[1] * rotation.m[1][k] + E[2] * rotation.m[2][k];
        dirty = true;
    }

    // Turns the object by the rotation vector theta (radians, local axes) about the local point `pivot`,
    // which stays where it is. Call refreshFrame() when done changing the object.
    void rotateAbout(vec3 theta, vec3 pivot){
        Mat3 dR = Mat3::axisAngle(theta);
        position = position + toWorldDir(pivot - dR * pivot);
        rotation = rotation * dR;
        updateAxes();
    }

    // Axes 0..2: the object's x, y, z in 4D; axis 3: the space's normal.
    vec4 axis(int k) const { return k < 3 ? B[k] : normal; }
    vec4 toWorld(vec3 l) const { return position + B[0] * l.x + B[1] * l.y + B[2] * l.z; }
    vec4 toWorldDir(vec3 l) const { return B[0] * l.x + B[1] * l.y + B[2] * l.z; }
    vec4 toLocal(vec4 p) const {
        vec4 d = p - position;
        return vec4(d.dot(B[0]), d.dot(B[1]), d.dot(B[2]), d.dot(normal));
    }
    vec3 dirToLocal(vec4 d) const { return vec3(d.dot(B[0]), d.dot(B[1]), d.dot(B[2])); }
    vec3 local3(vec4 p) const { vec4 l = toLocal(p); return vec3(l.x, l.y, l.z); }

    // Loads an STL as this object's mesh and builds its BVH. Returns false if it can't be loaded.
    bool loadMesh(const std::string& file, float scale = 1.0f){
        StlMesh mesh;
        if(!loadStl(file, mesh)) return false;
        int n = (int)(mesh.tris.size() / 9);
        std::vector<int> order(n);
        for(int i = 0; i < n; ++i) order[i] = i;
        nodes.clear();
        int depth = 0;
        stlBuild(mesh.tris, order, 0, n, nodes, depth, 0);
        tris.resize(mesh.tris.size());
        for(int i = 0; i < n; ++i) std::copy(&mesh.tris[(size_t)order[i] * 9], &mesh.tris[(size_t)order[i] * 9 + 9], &tris[(size_t)i * 9]);
        meshScale = scale;
        dirty = true;
        return true;
    }
    bool hasMesh() const { return !nodes.empty(); }

    // Distance from p (4D world) to the object. Default: the mesh (unsigned, so a point inside it reads as
    // near the surface, not negative), or "far away" without a mesh.
    virtual float sdf(vec4 p) const {
        if(!hasMesh()) return 1e9f;
        vec4 l = toLocal(p);
        float s = meshScale;
        float ud = std::sqrt(meshDistance2(vec3(l.x / s, l.y / s, l.z / s))) * s;
        return extrude(ud, l.w);
    }

    // Points on the object that collisions test against the scene and other objects (4D world).
    // Default: up to 256 of the mesh's vertices, or just the position.
    virtual void contactPoints(std::vector<vec4>& out) const {
        out.clear();
        if(!hasMesh()){ out.push_back(position); return; }
        size_t verts = tris.size() / 3, step = std::max<size_t>(1, verts / 256);
        for(size_t v = 0; v < verts; v += step)
            out.push_back(toWorld(vec3(tris[v*3], tris[v*3+1], tris[v*3+2]) * meshScale));
    }

    // Internal motion, called by physics.h every physics step before the object is moved.
    // gravityLocal: the gravity acceleration in the object's local x, y, z (zero when gravity is off).
    virtual void update(float dt, vec3 gravityLocal){ (void)dt; (void)gravityLocal; }

    // Centre of mass (local) and the inverse of the inertia tensor about it (local axes) for `mass`.
    // Default: a solid box the size of the mesh's bounds, or a ball of radius 0.1 without a mesh.
    virtual void massProperties(vec3& com, Mat3& invInertia) const {
        Mat3 I{};
        if(hasMesh()){
            const StlNode& r = nodes[0];
            float s = meshScale;
            com = vec3((r.mn[0] + r.mx[0]) * 0.5f, (r.mn[1] + r.mx[1]) * 0.5f, (r.mn[2] + r.mx[2]) * 0.5f) * s;
            float hx = (r.mx[0] - r.mn[0]) * 0.5f * s, hy = (r.mx[1] - r.mn[1]) * 0.5f * s, hz = (r.mx[2] - r.mn[2]) * 0.5f * s;
            I.m[0][0] = mass / 3 * (hy*hy + hz*hz); I.m[1][1] = mass / 3 * (hx*hx + hz*hz); I.m[2][2] = mass / 3 * (hx*hx + hy*hy);
        } else {
            com = vec3(0, 0, 0);
            I.m[0][0] = I.m[1][1] = I.m[2][2] = 0.4f * mass * 0.01f;
        }
        invInertia = I.inverse();
    }

    // ---- how contacts push on the object (physics.h) ----
    // p: a 4D point on the object; pointIndex: its index in contactPoints(), or -1 for any other point.
    // The defaults treat the object as one rigid body; Body overrides them so each contact pushes the part it's on.

    // 4D velocity of the object's material at p.
    virtual vec4 velocityAt(vec4 p, int pointIndex) const {
        (void)pointIndex;
        vec3 com; Mat3 invI; massProperties(com, invI);
        return velocity + toWorldDir(cross3(angularVelocity, local3(p) - com));
    }
    // How much the speed at p along unit direction d changes per unit impulse along d (0: can't move).
    virtual float invMassAt(vec4 p, int pointIndex, vec4 d) const {
        (void)pointIndex;
        if(fixed) return 0;
        vec3 com; Mat3 invI; massProperties(com, invI);
        vec3 rn = cross3(local3(p) - com, dirToLocal(d));
        return 1.0f / mass + dot3(rn, invI * rn);
    }
    // Applies impulse P (4D, mass * units/s) at p.
    virtual void impulseAt(vec4 p, int pointIndex, vec4 P){
        (void)pointIndex;
        if(fixed) return;
        vec3 com; Mat3 invI; massProperties(com, invI);
        velocity = velocity + P * (1.0f / mass);
        angularVelocity = angularVelocity + invI * cross3(local3(p) - com, dirToLocal(P));
    }
    // Moves the object (without changing its velocity) so the point p moves `amount` along unit d, by moving
    // and turning it the way an impulse at p would. Call refreshFrame() when done.
    virtual void pushAt(vec4 p, int pointIndex, vec4 d, float amount){
        if(fixed) return;
        float k = invMassAt(p, pointIndex, d);
        if(k <= 0) return;
        float l = amount / k;
        vec3 com; Mat3 invI; massProperties(com, invI);
        position = position + d * (l / mass);
        rotateAbout(invI * cross3(local3(p) - com, dirToLocal(d)) * l, com);
    }

    // ---- the phases of a physics step (physics.h calls these on every awake object) ----
    // The defaults move the object as one rigid body; Body overrides them to move its parts and hold its joints.
    // 1. start: gravity and the object's own motion (update)
    virtual void beginStep(::sdf& space, vec4 gravityWorld, float dt){
        update(dt, gravity ? dirToLocal(gravityWorld) : vec3(0, 0, 0));
        if(!gravity) return;
        vec4 n = space.spaceNorm(position);
        velocity = velocity + (gravityWorld - n * gravityWorld.dot(n)) * dt;
    }
    // 2. called once per solver pass, between passes over the contacts (Body: its joints)
    virtual void solveStep(int pass, float dt){ (void)pass; (void)dt; }
    // 3. move by the velocities
    virtual void integrate(::sdf& space, float dt){
        vec3 w = angularVelocity;
        if(w.x != 0 || w.y != 0 || w.z != 0){
            vec3 com; Mat3 invI;
            massProperties(com, invI);
            rotateAbout(w * dt, com);
        }
        position = position + velocity * dt;
        refreshFrame(space);
        velocity = velocity - normal * velocity.dot(normal);
    }
    // 4. called once per position pass, after contacts were pushed apart (Body: rejoins its joints)
    virtual void positionStep(){}
    // 5. finish (put back onto the space)
    virtual void endStep(::sdf& space){ refreshFrame(space); }

protected:
    vec4 B[3] = { vec4(1,0,0,0), vec4(0,1,0,0), vec4(0,0,1,0) };
    vec4 E[3] = { vec4(1,0,0,0), vec4(0,1,0,0), vec4(0,0,1,0) };   // the space's tangent frame at position
    vec4 normal = vec4(0,0,0,1);

    // Combines a 3D distance with the object's thickness along the normal (w): the 4D distance to
    // the 3D shape extruded by +-halfThickness.
    float extrude(float d3, float w) const {
        float dn = std::abs(w) - halfThickness;
        float ox = std::max(d3, 0.0f), oy = std::max(dn, 0.0f);
        return std::min(std::max(d3, dn), 0.0f) + std::sqrt(ox*ox + oy*oy);
    }

    // Squared distance from p (model units) to the mesh, walking the BVH.
    float meshDistance2(vec3 p) const {
        float best = 1e30f;
        int stack[64], sp = 0;
        stack[sp++] = 0;
        while(sp > 0){
            const StlNode& nd = nodes[stack[--sp]];
            float dx = std::max({ nd.mn[0] - p.x, 0.0f, p.x - nd.mx[0] });
            float dy = std::max({ nd.mn[1] - p.y, 0.0f, p.y - nd.mx[1] });
            float dz = std::max({ nd.mn[2] - p.z, 0.0f, p.z - nd.mx[2] });
            if(dx*dx + dy*dy + dz*dz >= best) continue;
            if(nd.count > 0){
                for(int t = nd.a; t < nd.a + nd.count; ++t) best = std::min(best, triDistance2(p, &tris[(size_t)t * 9]));
            } else if(sp + 2 <= 64){
                int self = (int)(&nd - nodes.data());
                stack[sp++] = nd.a;          // right
                stack[sp++] = self + 1;      // left (visited first)
            }
        }
        return best;
    }

    // Squared distance from p to triangle v (9 floats) - Inigo Quilez's udTriangle.
    static float triDistance2(vec3 p, const float* v){
        auto sub = [](const float* a, const float* b){ return vec3(a[0]-b[0], a[1]-b[1], a[2]-b[2]); };
        auto dot = [](vec3 a, vec3 b){ return a.x*b.x + a.y*b.y + a.z*b.z; };
        auto cross = [](vec3 a, vec3 b){ return vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x); };
        float pp[3] = { p.x, p.y, p.z };
        vec3 ba = sub(v+3, v), pa = sub(pp, v), cb = sub(v+6, v+3), pb = sub(pp, v+3), ac = sub(v, v+6), pc = sub(pp, v+6);
        vec3 nor = cross(ba, ac);
        float sgn = (dot(cross(ba, nor), pa) >= 0 ? 1.f : -1.f) + (dot(cross(cb, nor), pb) >= 0 ? 1.f : -1.f)
                  + (dot(cross(ac, nor), pc) >= 0 ? 1.f : -1.f);
        if(sgn < 2.0f){
            auto seg = [&](vec3 e, vec3 q){
                float t = std::clamp(dot(e, q) / dot(e, e), 0.0f, 1.0f);
                vec3 d = e * t - q;
                return dot(d, d);
            };
            return std::min({ seg(ba, pa), seg(cb, pb), seg(ac, pc) });
        }
        float d = dot(nor, pa);
        return d * d / dot(nor, nor);
    }
};

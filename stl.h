#pragma once
// STL models for raymarch.frag.
//
// A shader can't read files, so the CPU loads each STL and sends its triangles to the GPU as an array
// (a buffer texture, 3 texels per triangle). sdf_stl() in raymarch.frag measures the exact distance to
// those triangles. Checking every triangle on every call would be far too slow (it runs several times
// per ray step), so the CPU also builds a BVH: a tree of boxes over the triangles, sent as a second
// array. A distance query walks the tree and only tests triangles in boxes closer than the best found.
// The distance is unsigned (to the surface, no inside/outside), which is all the raymarcher needs to
// stop on the surface, and it works on meshes that aren't fully closed.
//
// Placement in 4D: each object has an origin on the space and a 3D offset from it. The offset is walked
// along the curved space (sdf::localToWorld) to find the object's centre. The model's x/y/z axes follow
// the space's tangent directions there (sdf::tangentFrame, then turned by rot), and the model gets a
// thickness of 2*halfThickness along the space's normal (the 4th direction there). Near the start
// position the red layer's normal is w, so there the model is flat in w with axes on world x/y/z.
// The tangent axes are straight, so a model looks undistorted while it is small compared with the
// layer radius (10): at 2 units from its centre the layer has curved 0.2 units away from them.

#ifndef GL_GLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#endif
#include <GL/gl.h>
#include <GL/glext.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <iostream>
#include "4DFunctions.h"

const int MAX_STL      = 8;     // must match MAX_STL in raymarch.frag
const int STL_LEAF     = 4;     // most triangles in one BVH leaf
const int STL_STACK    = 32;    // must match STL_STACK in raymarch.frag; a query needs depth + 1 entries

struct StlObject {
    std::string file;             // path to a binary or ASCII .stl
    vec4  origin;                 // a point on (or near) the space; projected onto it
    vec3  offset;                 // walked along the space from origin, in origin's tangent frame
    vec3  rotDeg;                 // Euler angles in degrees, applied X, then Y, then Z
    float scale = 1.0f;           // world units per model unit
    vec3  color = vec3(0.8f, 0.8f, 0.8f);
    float halfThickness = 1.0f;   // extent along the space's normal: must cover the layer's curvature
                                  // over the model, but stay under the gap to the next layer (2 units)
    // A user-written constructor turns off brace-initialising the fields one by one, so every value an
    // entry in stlObjects may give has to be a parameter here; the optional ones keep the defaults above.
    StlObject(std::string file_, vec4 origin_, vec3 offset_, vec3 rotDeg_, float scale_ = 1.0f,
              vec3 color_ = vec3(0.8f, 0.8f, 0.8f), float halfThickness_ = 1.0f){
        file = file_;
        origin = origin_;
        offset = offset_;
        rotDeg = rotDeg_;
        scale = scale_;
        color = color_;
        halfThickness = halfThickness_;
    }
};

struct StlMesh {
    std::vector<float> tris;      // 9 floats per triangle, centred on the bounding-box centre
    vec3 half;                    // half size of the bounding box
};

// Loads a binary or ASCII STL. Degenerate triangles are dropped. Returns false (and prints why) on failure.
inline bool loadStl(const std::string& path, StlMesh& out){
    std::ifstream f(path, std::ios::binary);
    if(!f){ std::cout << "STL: can't open " << path << std::endl; return false; }
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    std::vector<float> raw;
    uint32_t count = 0;
    if(data.size() >= 84) std::memcpy(&count, data.data() + 80, 4);
    if(data.size() >= 84 && data.size() == 84 + (size_t)count * 50){
        // binary: 80-byte header, count, then per triangle: normal, 3 vertices, 2-byte attribute
        raw.resize((size_t)count * 9);
        for(uint32_t i = 0; i < count; ++i)
            std::memcpy(&raw[i * 9], data.data() + 84 + (size_t)i * 50 + 12, 36);
    } else if(data.compare(0, 5, "solid") == 0){
        std::istringstream in(data);
        std::string word;
        while(in >> word){
            if(word == "vertex"){ float x, y, z; in >> x >> y >> z; raw.push_back(x); raw.push_back(y); raw.push_back(z); }
        }
        raw.resize(raw.size() / 9 * 9);
    } else {
        std::cout << "STL: " << path << " is neither a valid binary nor an ASCII STL" << std::endl;
        return false;
    }

    float mn[3] = { 1e30f, 1e30f, 1e30f }, mx[3] = { -1e30f, -1e30f, -1e30f };
    out.tris.clear();
    for(size_t t = 0; t + 9 <= raw.size(); t += 9){
        const float* v = &raw[t];
        float ux = v[3]-v[0], uy = v[4]-v[1], uz = v[5]-v[2], wx = v[6]-v[0], wy = v[7]-v[1], wz = v[8]-v[2];
        float cx = uy*wz - uz*wy, cy = uz*wx - ux*wz, cz = ux*wy - uy*wx;
        if(cx*cx + cy*cy + cz*cz < 1e-24f) continue;          // zero area: would divide by zero in the shader
        out.tris.insert(out.tris.end(), v, v + 9);
        for(int k = 0; k < 9; ++k){ mn[k % 3] = std::min(mn[k % 3], v[k]); mx[k % 3] = std::max(mx[k % 3], v[k]); }
    }
    if(out.tris.empty()){ std::cout << "STL: " << path << " has no triangles" << std::endl; return false; }

    float c[3] = { (mn[0]+mx[0]) * 0.5f, (mn[1]+mx[1]) * 0.5f, (mn[2]+mx[2]) * 0.5f };
    for(size_t i = 0; i < out.tris.size(); ++i) out.tris[i] -= c[i % 3];
    out.half = vec3((mx[0]-mn[0]) * 0.5f, (mx[1]-mn[1]) * 0.5f, (mx[2]-mn[2]) * 0.5f);
    return true;
}

// ---- BVH ----
// Nodes are stored depth first: an inner node's left child is the next node, `a` is its right child.
// A leaf has count > 0 and holds triangles [a, a + count).
struct StlNode { float mn[3], mx[3]; int a, count; };

// Builds the tree over triangles [start, end) of `order`, reordering them so each leaf is contiguous.
// Median split on the longest axis of the triangle centres keeps the tree balanced (depth ~ log2(n/4)).
inline int stlBuild(const std::vector<float>& tris, std::vector<int>& order, int start, int end,
                    std::vector<StlNode>& nodes, int& maxDepth, int depth){
    maxDepth = std::max(maxDepth, depth);
    StlNode nd;
    float cmn[3] = { 1e30f, 1e30f, 1e30f }, cmx[3] = { -1e30f, -1e30f, -1e30f };
    for(int k = 0; k < 3; ++k){ nd.mn[k] = 1e30f; nd.mx[k] = -1e30f; }
    for(int i = start; i < end; ++i){
        const float* v = &tris[(size_t)order[i] * 9];
        for(int k = 0; k < 3; ++k){
            float c = (v[k] + v[3+k] + v[6+k]) / 3.0f;
            cmn[k] = std::min(cmn[k], c); cmx[k] = std::max(cmx[k], c);
            nd.mn[k] = std::min({ nd.mn[k], v[k], v[3+k], v[6+k] });
            nd.mx[k] = std::max({ nd.mx[k], v[k], v[3+k], v[6+k] });
        }
    }
    int idx = (int)nodes.size();
    nodes.push_back(nd);
    if(end - start <= STL_LEAF){
        nodes[idx].a = start; nodes[idx].count = end - start;
        return idx;
    }
    int axis = 0;
    for(int k = 1; k < 3; ++k) if(cmx[k] - cmn[k] > cmx[axis] - cmn[axis]) axis = k;
    int mid = (start + end) / 2;
    std::nth_element(order.begin() + start, order.begin() + mid, order.begin() + end, [&](int x, int y){
        const float* a = &tris[(size_t)x * 9]; const float* b = &tris[(size_t)y * 9];
        return a[axis] + a[3+axis] + a[6+axis] < b[axis] + b[3+axis] + b[6+axis];
    });
    stlBuild(tris, order, start, mid, nodes, maxDepth, depth + 1);          // left = idx + 1
    nodes[idx].a = stlBuild(tris, order, mid, end, nodes, maxDepth, depth + 1);
    nodes[idx].count = 0;
    return idx;
}

struct StlScene {
    GLuint trisBuf = 0, trisTex = 0, nodesBuf = 0, nodesTex = 0;
    int    count = 0;
    int    root[MAX_STL];
    float  center[MAX_STL * 4], axes[MAX_STL * 16], params[MAX_STL * 4], color[MAX_STL * 3];
};

static void stlMakeBufferTexture(const std::vector<float>& data, GLuint& buf, GLuint& tex){
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, data.size() * sizeof(float), data.data(), GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf);     // GL 3.3 buffer textures have no RGB32F
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);
}

// Loads every object's file, builds the BVHs, uploads the arrays and works out each object's placement.
// Needs a current GL context.
inline StlScene stlSetup(const std::vector<StlObject>& objects, sdf& space){
    StlScene sc;
    struct Model { std::string file; int root; };
    std::vector<Model> models;
    std::vector<int> modelOf;                 // per placed object: which model it uses
    std::vector<const StlObject*> placed;
    std::vector<float> triTexels, nodeTexels; // all models together, RGBA texels

    auto t0 = std::chrono::steady_clock::now();
    for(const StlObject& o : objects){
        if((int)placed.size() == MAX_STL){ std::cout << "STL: more than " << MAX_STL << " objects, ignoring the rest" << std::endl; break; }
        int m = -1;
        for(size_t i = 0; i < models.size(); ++i) if(models[i].file == o.file) m = (int)i;   // same file: share the data
        if(m < 0){
            StlMesh mesh;
            if(!loadStl(o.file, mesh)) continue;
            int nTris = (int)(mesh.tris.size() / 9);
            std::vector<int> order(nTris);
            std::iota(order.begin(), order.end(), 0);
            std::vector<StlNode> nodes;
            int maxDepth = 0;
            stlBuild(mesh.tris, order, 0, nTris, nodes, maxDepth, 0);
            if(maxDepth + 2 > STL_STACK){ std::cout << "STL: " << o.file << ": BVH too deep for the shader's stack" << std::endl; continue; }

            // append to the shared arrays, shifting indices by what is already there
            int triBase = (int)(triTexels.size() / 12), nodeBase = (int)(nodeTexels.size() / 8);
            for(int t : order)
                for(int v = 0; v < 3; ++v){
                    const float* p = &mesh.tris[(size_t)t * 9 + v * 3];
                    triTexels.insert(triTexels.end(), { p[0], p[1], p[2], 0.0f });
                }
            for(const StlNode& nd : nodes){
                int a = nd.count > 0 ? nd.a + triBase : nd.a + nodeBase;
                float af, cf;                   // the shader reads these back with floatBitsToInt
                std::memcpy(&af, &a, 4); std::memcpy(&cf, &nd.count, 4);
                nodeTexels.insert(nodeTexels.end(), { nd.mn[0], nd.mn[1], nd.mn[2], af, nd.mx[0], nd.mx[1], nd.mx[2], cf });
            }
            models.push_back({ o.file, nodeBase });
            m = (int)models.size() - 1;
            std::cout << "STL: " << o.file << ": " << nTris << " triangles, " << nodes.size()
                      << " BVH nodes, depth " << maxDepth << std::endl;
        }
        modelOf.push_back(m);
        placed.push_back(&o);
    }
    if(placed.empty()) return sc;

    stlMakeBufferTexture(triTexels, sc.trisBuf, sc.trisTex);
    stlMakeBufferTexture(nodeTexels, sc.nodesBuf, sc.nodesTex);
    std::cout << "STL: loaded and built in " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()
              << " ms" << std::endl;

    // ---- placement ----
    for(size_t i = 0; i < placed.size(); ++i){
        const StlObject& o = *placed[i];

        vec4 origin = space.projectToSpace(o.origin);
        vec4 c = space.localToWorld(origin, o.offset, space.tangentFrame(origin));
        sdf::Frame fr = space.tangentFrame(c);
        vec4 n = space.spaceNorm(c);
        vec4 E[3] = { fr.x, fr.y, fr.z };

        // R = Rz * Ry * Rx: a model point m sits at  c + sum_j (R m)_j E_j  (before scaling)
        const float d2r = (float)M_PI / 180.0f;
        float ax = o.rotDeg.x * d2r, ay = o.rotDeg.y * d2r, az = o.rotDeg.z * d2r;
        float cx = std::cos(ax), sx = std::sin(ax), cy = std::cos(ay), sy = std::sin(ay), cz = std::cos(az), sz = std::sin(az);
        float R[3][3] = {
            { cz*cy, cz*sy*sx - sz*cx, cz*sy*cx + sz*sx },
            { sz*cy, sz*sy*sx + cz*cx, sz*sy*cx - cz*sx },
            { -sy,   cy*sx,            cy*cx            } };
        // model axis k in 4D: B_k = sum_j R[j][k] E_j, so m_k = (p - c) . B_k / scale
        vec4 B[3];
        for(int k = 0; k < 3; ++k) B[k] = E[0] * R[0][k] + E[1] * R[1][k] + E[2] * R[2][k];

        float* ce = &sc.center[i * 4]; ce[0] = c.x; ce[1] = c.y; ce[2] = c.z; ce[3] = c.w;
        vec4 rows[4] = { B[0], B[1], B[2], n };
        for(int r = 0; r < 4; ++r){
            float* a = &sc.axes[i * 16 + r * 4]; a[0] = rows[r].x; a[1] = rows[r].y; a[2] = rows[r].z; a[3] = rows[r].w;
        }
        sc.root[i] = models[modelOf[i]].root;
        float* pa = &sc.params[i * 4]; pa[0] = o.scale; pa[1] = o.halfThickness; pa[2] = 0; pa[3] = 0;
        float* co = &sc.color[i * 3]; co[0] = o.color.x; co[1] = o.color.y; co[2] = o.color.z;
        std::cout << "STL: object " << i << " (" << o.file << ") centre (" << c.x << ", " << c.y << ", " << c.z << ", " << c.w << ")" << std::endl;
    }
    sc.count = (int)placed.size();
    return sc;
}

// Sends the objects to raymarch.frag: triangles on texture unit `unit`, BVH nodes on `unit + 1`.
// Call with prog in use; the two buffer textures must stay bound on those units while rendering.
inline void stlUpload(const StlScene& sc, GLuint prog, int unit){
    glUniform1i(glGetUniformLocation(prog, "uStlCount"), sc.count);
    if(sc.count == 0) return;
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_BUFFER, sc.trisTex);
    glActiveTexture(GL_TEXTURE0 + unit + 1);
    glBindTexture(GL_TEXTURE_BUFFER, sc.nodesTex);
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(glGetUniformLocation(prog, "uStlTris"), unit);
    glUniform1i(glGetUniformLocation(prog, "uStlNodes"), unit + 1);
    glUniform4fv(glGetUniformLocation(prog, "uStlCenter"), sc.count, sc.center);
    glUniformMatrix4fv(glGetUniformLocation(prog, "uStlAxes"), sc.count, GL_TRUE, sc.axes);   // rows as written
    glUniform1iv(glGetUniformLocation(prog, "uStlRoot"), sc.count, sc.root);
    glUniform4fv(glGetUniformLocation(prog, "uStlParams"), sc.count, sc.params);
    glUniform3fv(glGetUniformLocation(prog, "uStlColor"), sc.count, sc.color);
}

inline void stlFree(StlScene& sc){
    if(sc.trisTex)  glDeleteTextures(1, &sc.trisTex);
    if(sc.nodesTex) glDeleteTextures(1, &sc.nodesTex);
    if(sc.trisBuf)  glDeleteBuffers(1, &sc.trisBuf);
    if(sc.nodesBuf) glDeleteBuffers(1, &sc.nodesBuf);
    sc = StlScene();
}

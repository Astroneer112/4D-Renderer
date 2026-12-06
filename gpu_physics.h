#pragma once
// Many Bodies' physics on the GPU (physics.comp): body.h's ragdoll step plus physics.h's floor contacts and
// sleeping, one workgroup per body, all bodies at once. Results agree closely with PhysicsWorld (not bit for
// bit: GPU rounding differs).
//
//   GpuBodyPhysics gpu(bodies, space, world);    // settings (gravity, fixedDt, iterations...) from world
//   gpu.init(SHADER_DIR "/physics.comp");        // needs an OpenGL 4.3 context
//   every frame:  gpu.step(dt);                  // whole fixed steps on the GPU (doesn't wait for it)
//   gpu.fetch();                                 // before reading the Body objects (waits for the GPU)
//   gpu.markChanged();                           // after changing them (move_joint, resets...): they go up
//                                                // before the next step
//
// The Body objects stay the ones the rest of the program uses: they are copies of the GPU's state after
// fetch(), and the GPU takes their state after markChanged(). Only the floor is collided with (other
// Objects in a PhysicsWorld don't touch GPU bodies). A body whose joint rows are fresh (a Body just copied
// from one that was never stepped, like an episode's starting pose) starts without warm starting, as on
// the CPU.

#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "body.h"
#include "neural.h"     // nn_detail::compileCompute
#include "physics.h"

class GpuBodyPhysics {
public:
    // settings (copied from the PhysicsWorld given to the constructor)
    vec4  gravity;
    float fixedDt;
    int   maxSteps, iterations, positionIterations;
    float impactSpeed, sleepSpeed, sleepTime;

    GpuBodyPhysics(const std::vector<Body*>& bodies, ::sdf& space, const PhysicsWorld& settings)
        : gravity(settings.gravity), fixedDt(settings.fixedDt), maxSteps(settings.maxSteps),
          iterations(settings.iterations), positionIterations(settings.positionIterations),
          impactSpeed(settings.impactSpeed), sleepSpeed(settings.sleepSpeed), sleepTime(settings.sleepTime),
          bodies(bodies), space(space) {}

    ~GpuBodyPhysics(){ }   // (release() needs the GL context: call it before the context goes away)

    // Loads physics.comp and uploads every body. Returns false (with a message) if it didn't work.
    bool init(const std::string& shaderPath){
        std::ifstream f(shaderPath);
        if(!f){ std::cout << "GpuBodyPhysics: can't read " << shaderPath << std::endl; return false; }
        std::stringstream ss; ss << f.rdbuf();
        std::string src = ss.str();
        prog = nn_detail::compileCompute(src.c_str(), "physics.comp");
        if(!prog || bodies.empty()) return false;

        const int n = (int)bodies.size();
        glGenBuffers(BUFS, buf);
        auto alloc = [&](int k, size_t bytes, const void* data){
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[k]);
            glBufferData(GL_SHADER_STORAGE_BUFFER, std::max<size_t>(bytes, 16), data, GL_DYNAMIC_COPY);
            if(!data){ float zero = 0; glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, &zero); }
        };
        alloc(BODIES,  sizeof(BodyS) * n, nullptr);
        alloc(WARM,    sizeof(float) * 12 * NJ * n, nullptr);
        alloc(FLOORLN, sizeof(float) * NC * n, nullptr);
        alloc(LASTPTS, sizeof(float) * 4 * NC * n, nullptr);
        alloc(SELFS,   sizeof(float) * 36 * MAXS * n, nullptr);
        alloc(FLOORS,  sizeof(float) * 16 * NC * n, nullptr);
        std::vector<float> consts = constants(*bodies[0]);
        alloc(CONSTS,  consts.size() * 4, consts.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        cpuAhead = true;
        upload();
        ok = true;
        return true;
    }
    bool ready() const { return ok; }
    int  count() const { return (int)bodies.size(); }

    // Runs whole fixed steps for dt (like PhysicsWorld::step: leftover time carries over, at most maxSteps).
    void step(float dt){
        if(!ok) return;
        accumulator += dt;
        int n = 0;
        while(accumulator >= fixedDt && n < maxSteps){ accumulator -= fixedDt; ++n; }
        if(n == maxSteps) accumulator = 0;
        if(n == 0) return;
        if(cpuAhead) upload();
        GLint oldProg = 0; glGetIntegerv(GL_CURRENT_PROGRAM, &oldProg);
        glUseProgram(prog);
        bindAll();
        glUniform1i(loc("uBodies"), (GLint)bodies.size());
        glUniform1i(loc("uSubsteps"), n);
        glUniform1i(loc("uIterations"), iterations);
        glUniform1i(loc("uPosIterations"), positionIterations);
        glUniform1f(loc("uH"), fixedDt);
        glUniform1f(loc("uImpactSpeed"), impactSpeed);
        glUniform1f(loc("uSleepSpeed"), sleepSpeed);
        glUniform1f(loc("uSleepTime"), sleepTime);
        glUniform4f(loc("uGravity"), gravity.x, gravity.y, gravity.z, gravity.w);
        glUniform4f(loc("uSpace"), space.sharpness, space.throatLength, space.wormholeRad, space.spaceRad);
        glUniform4f(loc("uWormholePos"), space.wormholePos.x, space.wormholePos.y, space.wormholePos.z, space.wormholePos.w);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glDispatchCompute((GLuint)bodies.size(), 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glUseProgram(oldProg);
        gpuAhead = true;
    }

    // The GPU's state into the Body objects (waits for the GPU to finish its steps).
    void fetch(){
        if(!ok || !gpuAhead) return;
        std::vector<BodyS> s(bodies.size());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[BODIES]);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(BodyS) * s.size(), s.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        for(size_t k = 0; k < bodies.size(); ++k) toCpu(s[k], *bodies[k]);
        gpuAhead = false;
    }

    // The Body objects were changed: the GPU takes their state before its next step.
    void markChanged(){ cpuAhead = true; }

    void release(){
        if(buf[0]) glDeleteBuffers(BUFS, buf);
        for(GLuint& b : buf) b = 0;
        if(prog) glDeleteProgram(prog);
        prog = 0;
        locs.clear();
        ok = false;
    }

private:
    static const int NP = Body::PART_COUNT, NJ = Body::JOINT_COUNT, NC = NP * 8;
    static const int MAXS = 256;                         // must match MAXS in physics.comp
    enum { BODIES, WARM, FLOORLN, LASTPTS, SELFS, FLOORS, CONSTS, BUFS };

    // physics.comp's BodyS (std430: every member a vec4)
    struct V4 { float v[4]; };
    struct PartS  { V4 x, R0, R1, R2, v, w; };
    struct JointS { V4 ts, sv, res; };
    struct BodyS {
        V4 position, rot0, rot1, rot2, E0, E1, E2, B0, B1, B2, normal, velocity, angVel, params, sleep;
        PartS  parts[NP];
        JointS joints[NJ];
    };

    std::vector<Body*> bodies;
    ::sdf& space;
    GLuint prog = 0;
    GLuint buf[BUFS] = {};
    bool   ok = false, gpuAhead = false, cpuAhead = true;
    float  accumulator = 0;

    static V4 v4(float a, float b, float c, float d){ return V4{ { a, b, c, d } }; }
    static V4 v4(vec4 p){ return v4(p.x, p.y, p.z, p.w); }
    static V4 v4(vec3 p){ return v4(p.x, p.y, p.z, 0); }
    static vec4 f4(const V4& a){ return vec4(a.v[0], a.v[1], a.v[2], a.v[3]); }
    static vec3 f3(const V4& a){ return vec3(a.v[0], a.v[1], a.v[2]); }
    static V4 row(const Mat3& m, int r){ return v4(m.m[r][0], m.m[r][1], m.m[r][2], 0); }
    static Mat3 rows(const V4& a, const V4& b, const V4& c){
        Mat3 m; const V4* r[3] = { &a, &b, &c };
        for(int i = 0; i < 3; ++i) for(int k = 0; k < 3; ++k) m.m[i][k] = r[i]->v[k];
        return m;
    }

    // Parts, joints and edge points (the same for every body).
    static std::vector<float> constants(const Body& b){
        std::vector<float> c;
        auto put = [&](float x, float y, float z, float w){ c.push_back(x); c.push_back(y); c.push_back(z); c.push_back(w); };
        auto puti = [&](int x, int y, int z, int w){ int v[4] = { x, y, z, w }; for(int i : v){ float f; std::memcpy(&f, &i, 4); c.push_back(f); } };
        put(b.totalVolume, 0, 0, 0);
        put(b.comRest.x, b.comRest.y, b.comRest.z, 0);
        int first = 0;
        for(int i = 0; i < NP; ++i){
            const auto& p = b.parts[i];
            put(p.pivot.x, p.pivot.y, p.pivot.z, 0);
            put(p.center.x, p.center.y, p.center.z, 0);
            put(p.half.x, p.half.y, p.half.z, b.sampleRadius[i]);
            puti(p.parent, first, (int)b.samples[i].size(), 0);
            first += (int)b.samples[i].size();
        }
        for(int j = 0; j < NJ; ++j){
            const auto& J = b.joints[j];
            put(J.rest.x, J.rest.y, J.rest.z, 0);
            put(J.dirX.x, J.dirX.y, J.dirX.z, 0);
            put(J.dirY.x, J.dirY.y, J.dirY.z, 0);
            put(J.minX, J.maxX, J.minY, J.maxY);
        }
        for(int i = 0; i < NP; ++i) for(const vec3& s : b.samples[i]) put(s.x, s.y, s.z, 0);
        return c;
    }

    static BodyS fromCpu(const Body& b){
        BodyS s{};
        s.position = v4(b.position);
        s.rot0 = row(b.rotation, 0); s.rot1 = row(b.rotation, 1); s.rot2 = row(b.rotation, 2);
        s.E0 = v4(b.E[0]); s.E1 = v4(b.E[1]); s.E2 = v4(b.E[2]);
        s.B0 = v4(b.B[0]); s.B1 = v4(b.B[1]); s.B2 = v4(b.B[2]); s.normal = v4(b.normal);
        s.velocity = v4(b.velocity); s.angVel = v4(b.angularVelocity);
        s.params = v4(b.mass, b.friction, b.halfThickness, (float)((b.gravity ? 1 : 0) | (b.collision ? 2 : 0) | (b.fixed ? 4 : 0)));
        s.sleep = v4(b.asleep ? 1.0f : 0.0f, b.stillTime, b.lastPoints.size() == (size_t)NC ? 1.0f : 0.0f, 0);
        for(int i = 0; i < NP; ++i){
            const auto& p = b.st[i];
            s.parts[i] = PartS{ v4(p.x), row(p.R, 0), row(p.R, 1), row(p.R, 2), v4(p.v), v4(p.w) };
        }
        for(int j = 0; j < NJ; ++j){
            const auto& J = b.joints[j];
            bool warm = b.rows[j].c == j + 1;               // last step's rows are there (see Body::prepareJoint)
            s.joints[j] = JointS{ v4(J.targetX, J.targetY, J.servoX, J.servoY),
                                  v4(J.servoVX, J.servoVY, J.relaxed ? 1.0f : 0.0f, warm ? 1.0f : 0.0f),
                                  v4(J.stiffness, J.damping, J.strength, 0) };
        }
        return s;
    }

    static void toCpu(const BodyS& s, Body& b){
        b.position = f4(s.position);
        b.rotation = rows(s.rot0, s.rot1, s.rot2);
        b.E[0] = f4(s.E0); b.E[1] = f4(s.E1); b.E[2] = f4(s.E2);
        b.B[0] = f4(s.B0); b.B[1] = f4(s.B1); b.B[2] = f4(s.B2); b.normal = f4(s.normal);
        b.velocity = f4(s.velocity); b.angularVelocity = f3(s.angVel);
        b.asleep = s.sleep.v[0] > 0.5f;
        b.stillTime = s.sleep.v[1];
        if(s.sleep.v[2] > 0.5f) b.lastPoints.resize(NC);    // (the GPU keeps the points themselves)
        else b.lastPoints.clear();
        for(int i = 0; i < NP; ++i){
            auto& p = b.st[i];
            const PartS& q = s.parts[i];
            p.x = f3(q.x); p.R = rows(q.R0, q.R1, q.R2); p.v = f3(q.v); p.w = f3(q.w);
        }
        b.forgetInertia();
        for(int j = 0; j < NJ; ++j){
            auto& J = b.joints[j];
            const JointS& q = s.joints[j];
            J.targetX = q.ts.v[0]; J.targetY = q.ts.v[1]; J.servoX = q.ts.v[2]; J.servoY = q.ts.v[3];
            J.servoVX = q.sv.v[0]; J.servoVY = q.sv.v[1]; J.relaxed = q.sv.v[2] > 0.5f;
            bool warm = q.sv.v[3] > 0.5f;
            b.rows[j].c = warm ? j + 1 : -1;
            b.rows[j].p = warm ? b.parts[j + 1].parent : -1;
        }
        b.dirty = true;
    }

    void upload(){
        std::vector<BodyS> s(bodies.size());
        for(size_t k = 0; k < bodies.size(); ++k) s[k] = fromCpu(*bodies[k]);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[BODIES]);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(BodyS) * s.size(), s.data());
        // a body starting over (fresh joint rows) forgets last step's floor pushes too
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[FLOORLN]);
        float zero = 0;
        for(size_t k = 0; k < bodies.size(); ++k)
            if(bodies[k]->rows[0].c != 1)
                glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32F, (GLintptr)(k * NC * 4), NC * 4, GL_RED, GL_FLOAT, &zero);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        cpuAhead = false;
    }

    void bindAll(){ for(int k = 0; k < BUFS; ++k) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, k, buf[k]); }

    std::vector<std::pair<std::string, GLint>> locs;
    GLint loc(const char* name){
        for(auto& e : locs) if(e.first == name) return e.second;
        GLint l = glGetUniformLocation(prog, name);
        locs.push_back({ name, l });
        return l;
    }
};

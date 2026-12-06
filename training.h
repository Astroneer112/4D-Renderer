#pragma once
// Several bodies learning at once: the main body plus extra copies placed like it (spaced sideways by spacing; 0: all in the same place), all drawn
// in the scene and all controlled by one Brain (brain.h). Each body has its own PhysicsWorld (and its own
// copy of the space), so bodies don't collide with each other.
//
//   Training training(body, physics, space, marchProg, "brain.bin", 8, origin, offset, rotDeg, spacing,
//                     SHADER_DIR "/physics.comp");
//   every frame:      training.step(dt);     physics for every body, then the brain
//   before drawing:   training.draw();       uploads the bodies that moved (raymarch.frag draws them all)
//
// Physics: given physicsShader, every body is simulated on the GPU at once (gpu_physics.h: the same
// ragdoll and floor, results agree closely but not bit for bit); the PhysicsWorlds aren't stepped then, so
// other objects added to them don't move or touch the bodies. Without it (or if the GPU version can't
// start), each world steps on its own CPU thread, exactly as PhysicsWorld does.
//
// The extra bodies are placed like the main body (origin, offset, rotation), shifted sideways (along the
// offset's z, which the space doesn't curve) by spacing, alternating sides: +1, -1, +2, -2, ...

#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "body.h"
#include "brain.h"
#include "gpu_physics.h"
#include "physics.h"

class Training {
public:
    Training(Body& mainBody, PhysicsWorld& mainWorld, ::sdf& mainSpace, GLuint marchProg, const std::string& path,
             int bodyCount, vec4 origin, vec3 offset, vec3 rotDeg, float spacing = 0.0f,
             const std::string& physicsShader = "")
    {
        bodyCount = std::clamp(bodyCount, 1, std::min(MAX_BODIES, Brain::MAX_AGENTS));
        worlds.push_back(&mainWorld);
        bodies.push_back(&mainBody);
        spaces.push_back(&mainSpace);
        for(int k = 1; k < bodyCount; ++k){
            int side = (k + 1) / 2 * (k % 2 ? 1 : -1);
            ownSpaces.push_back(std::make_unique<::sdf>(mainSpace));
            ::sdf& sp = *ownSpaces.back();
            ownBodies.push_back(std::make_unique<Body>(sp, origin, offset + vec3(0, 0, side * spacing), rotDeg, mainBody.halfThickness));
            Body& b = *ownBodies.back();
            b.gravity = mainBody.gravity;
            b.collision = mainBody.collision;
            ownWorlds.push_back(std::make_unique<PhysicsWorld>(sp));
            PhysicsWorld& w = *ownWorlds.back();
            copySettings(mainWorld, w);
            w.add(b);
            worlds.push_back(&w); bodies.push_back(&b); spaces.push_back(&sp);
        }
        for(Body* b : bodies) renderer.bodies.push_back(b);
        renderer.upload(true);

        std::vector<Brain::AgentSetup> setups;
        for(size_t k = 0; k < bodies.size(); ++k) setups.push_back({ bodies[k], worlds[k], spaces[k] });
        brainPtr = std::make_unique<Brain>(setups, renderer, marchProg, path);

        if(!physicsShader.empty()){
            gpu = std::make_unique<GpuBodyPhysics>(bodies, mainSpace, mainWorld);
            if(gpu->init(physicsShader)) std::cout << "Training: physics of " << bodies.size() << " bodies on the GPU" << std::endl;
            else { std::cout << "Training: GPU physics didn't start, using CPU threads" << std::endl; gpu->release(); gpu.reset(); }
        }
        // CPU: worker threads share the worlds after the first (the calling thread steps the first one itself)
        if(!gpu && worlds.size() > 1){
            int hw = (int)std::max(2u, std::thread::hardware_concurrency());
            int n = std::min((int)worlds.size() - 1, hw - 1);
            for(int k = 0; k < n; ++k) threads.emplace_back([this, k, n]{ worker(k, n); });
        }
    }

    ~Training(){
        { std::lock_guard<std::mutex> l(m); quit = true; }
        go.notify_all();
        for(std::thread& t : threads) t.join();
    }

    // Physics for every body by dt (on the GPU, or the worlds shared out over CPU threads), then the brain.
    void step(float dt){
        if(gpu){
            gpu->step(dt);
            if(brainPtr->decisionDue(dt)){
                gpu->fetch();                         // the brain sees and moves the bodies as they are now
                brainPtr->update(dt);
                gpu->markChanged();
            } else brainPtr->update(dt);
            return;
        }
        {
            std::lock_guard<std::mutex> l(m);
            stepDt = dt;
            remaining = (int)threads.size();
            ++generation;
        }
        go.notify_all();
        worlds[0]->step(dt);
        {
            std::unique_lock<std::mutex> l(m);
            done.wait(l, [this]{ return remaining == 0; });
        }
        brainPtr->update(dt);
    }

    void draw(){                                  // before rendering the main view
        if(gpu) gpu->fetch();
        renderer.upload();
        renderer.bind();
    }
    Brain& brain(){ return *brainPtr; }
    int count() const { return (int)bodies.size(); }

    void release(){ brainPtr->release(); renderer.release(); if(gpu) gpu->release(); }   // before the GL context goes away
    bool gpuPhysics() const { return gpu != nullptr; }

private:
    std::vector<PhysicsWorld*> worlds;
    std::vector<Body*> bodies;
    std::vector<::sdf*> spaces;
    std::vector<std::unique_ptr<::sdf>> ownSpaces;
    std::vector<std::unique_ptr<Body>> ownBodies;
    std::vector<std::unique_ptr<PhysicsWorld>> ownWorlds;
    BodyRenderer renderer;
    std::unique_ptr<Brain> brainPtr;
    std::unique_ptr<GpuBodyPhysics> gpu;

    std::vector<std::thread> threads;
    std::mutex m;
    std::condition_variable go, done;
    long long generation = 0;
    int   remaining = 0;
    float stepDt = 0;
    bool  quit = false;

    static void copySettings(const PhysicsWorld& from, PhysicsWorld& to){
        to.gravity = from.gravity; to.fixedDt = from.fixedDt; to.maxSteps = from.maxSteps;
        to.iterations = from.iterations; to.positionIterations = from.positionIterations;
        to.impactSpeed = from.impactSpeed; to.sleepSpeed = from.sleepSpeed; to.sleepTime = from.sleepTime;
    }

    void worker(int first, int stride){   // steps worlds 1 + first, 1 + first + stride, ...
        long long seen = 0;
        for(;;){
            float dt;
            {
                std::unique_lock<std::mutex> l(m);
                go.wait(l, [&]{ return quit || generation != seen; });
                if(quit) return;
                seen = generation;
                dt = stepDt;
            }
            for(size_t k = 1 + first; k < worlds.size(); k += stride) worlds[k]->step(dt);
            {
                std::lock_guard<std::mutex> l(m);
                if(--remaining == 0) done.notify_one();
            }
        }
    }
};

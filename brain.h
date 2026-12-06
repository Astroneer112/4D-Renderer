#pragma once
// A neural network (neural.h, on the GPU) that controls one or more Bodies (body.h) and learns to move forward.
// All bodies share the one network; each is an "agent" with its own camera, physics world and episode
// (training.h runs many at once, their physics together on the GPU or on CPU threads).
//
// Every decisionTime seconds (of physics time), for every agent at once, the brain:
//   1. sees: renders a 50x50 picture with raymarch.frag from the body's head, looking out of the white
//      face, into a texture that a compute shader copies straight into the network's inputs (RGB, -0.5..0.5)
//      (each camera sees only its own body: the others are in other physics worlds, it couldn't touch them)
//   2. feels: per part, whether any of its corners touches anything that isn't the body itself (the floor,
//      or another colliding object in its PhysicsWorld): 1 or 0
//   3. knows: every joint's swing (x, y), scaled to -1..1 across its limits, and whether it is relaxed,
//      and which way is down (a unit vector in the torso's axes: (0, -1, 0) when upright), a balance sense
//   4. acts: per joint, a move_joint along (x, y) of up to maxDegreesPerStep degrees, and whether to toggle
//      its relaxed state
//   5. learns: reward = how far the hips (between the thighs' tops) moved along the direction the body faced at the start
//      of the episode (rewardScale per unit), held back until the body is upright (its torso within
//      uprightTilt of vertical and its hips within hipsOverFoot of being straight above either foot, whatever
//      it touches, even in the air) and then paid all at once (lost if
//      it falls or the episode ends first, so diving forward earns nothing), plus uprightReward per second
//      while upright (as above) with no part but the feet touching the ground (hands on the ground earn
//      nothing, though they don't count as a fall); the network also predicts the reward to come
//   6. every roundSteps decisions: for every agent and step of the round, the return (the rewards that
//      followed, plus the predicted value of where the round ended; nothing after a fall) against the value it predicted there
//      is the advantage: actions that did better than expected become more likely, worse ones less, and the
//      value learns to predict the return. All agents' steps make one batched update (A2C, see neural.h)
//
// Network: 7556 inputs (7500 camera, 14 touch, 26 joint angles, 13 relaxed flags, 3 down), 5 hidden layers of
// 256, 256, 128, 128, 64 neurons, 40 outputs (26 joint moves, 13 toggles, 1 value).
//
// Episodes: each body has its own. After episodeTime seconds (a time limit, not a failure: what the network
// expected of the final pose still counts) the body is put back where it started (in a T pose, tensed if
// startTensed) and a new one begins; the reset comes after the network has seen the final pose, so the one
// step that spans it is left out of the learning. Every summaryEvery seconds a summary of the episodes that
// ended in that time is printed. With resetOnFall, a body that
// touches the ground with any part but its feet, hands and calves has fallen: its episode ends there (no
// reward after it counts, so falling loses what staying up would have earned) and it starts again at once,
// before the cameras render, so its next decision already sees the fresh start.
//
// Weights are loaded from `path` when the brain starts (if the file exists and has the same shape) and
// saved every saveEvery seconds and by save(). Needs an OpenGL 4.3 context (compute shaders).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include "body.h"
#include "neural.h"
#include "physics.h"

class Brain {
public:
    static const int CAM = 50;                                      // camera width and height
    static const int N_PIXELS  = CAM * CAM * 3;
    static const int N_TOUCH   = Body::PART_COUNT;
    static const int N_ANGLES  = Body::JOINT_COUNT * 2;
    static const int N_RELAXED = Body::JOINT_COUNT;
    static const int N_DOWN    = 3;                                  // which way is down, in the torso's own axes
    static const int N_SENSES  = N_TOUCH + N_ANGLES + N_RELAXED + N_DOWN;
    static const int N_INPUTS  = N_PIXELS + N_SENSES;
    static const int N_MOVES   = Body::JOINT_COUNT * 2;
    static const int N_TOGGLES = Body::JOINT_COUNT;
    static const int N_OUTPUTS = N_MOVES + N_TOGGLES + 1;
    static const int MAX_AGENTS = MAX_BODIES;                      // (the renderer's limit)

    // What one agent controls: its body, the world that steps it, and that world's space.
    struct AgentSetup { Body* body; PhysicsWorld* world; ::sdf* space; };

    // ---- settings ----
    bool  training          = true;     // false: only acts, never changes the weights
    float decisionTime      = 0.05f;    // seconds between decisions (20 per second)
    float maxDegreesPerStep = 6.0f;     // most a joint's target moves per decision (120 degrees / second)
    float rewardScale       = 30.0f;    // reward per unit moved forward
    float gamma             = 0.99f;    // per decision: how much later reward counts (about 5 s ahead)
    static const int roundSteps = 10;   // decisions per learning round (0.5 s)
    float valueClip         = 5.0f;     // the value's error is clipped to +-this when learning (Huber)
    float episodeTime       = 15.0f;    // seconds per episode at most (each body's own; a fall ends it sooner)
    float summaryEvery      = 15.0f;    // seconds between summary lines
    bool  startTensed       = true;     // episodes start with every joint tensed (standing); false: relaxed
    float saveEvery         = 60.0f;    // real seconds between automatic saves (also in fast forward)
    float touchDistance     = 0.01f;    // a corner this close to something counts as touching
    float uprightReward     = 1.0f;     // reward per second while upright with only the feet touching the ground
    float uprightTilt       = 10.0f;    // degrees: upright (the forward reward is paid then) is the torso within this of vertical
    float hipsOverFoot      = 0.1f;     //   and the hips within this (sideways, along the floor) of straight above either foot
    bool  resetOnFall       = true;     // a fall (the ground touching any part but the feet, hands and calves)
                                        // ends that body's episode and puts it back at the start

    // Stats (saved with the weights). episodes counts every agent's episodes.
    long long episodes = 0, decisions = 0;
    double    bestDistance = 0;

    // renderer: draws every body (the cameras render with it); agent a is the renderer's body a.
    Brain(const std::vector<AgentSetup>& setups, BodyRenderer& renderer, GLuint marchProg, std::string path)
        : renderer(renderer), prog(marchProg), path(std::move(path)),
          net({ N_INPUTS, 256, 256, 128, 128, 64, N_OUTPUTS }, 12345, std::min((int)setups.size(), MAX_AGENTS), roundSteps + 1)
    {
        head.nGauss = N_MOVES;
        head.nBern  = N_TOGGLES;
        head.valueWeight = 0.5f;
        std::random_device rd;
        agents.reserve(net.agents);
        for(int a = 0; a < net.agents; ++a) agents.push_back(Agent(setups[a], rd()));
        const size_t n = agents.size();
        roundGrad.assign((size_t)roundSteps * n * N_OUTPUTS, 0.0f);
        roundValue.assign((size_t)(roundSteps + 1) * n, 0.0f);
        roundReward.assign((size_t)roundSteps * n, 0.0f);
        roundEnd.assign((size_t)roundSteps * n, END_NONE);
        roundSkip.assign((size_t)roundSteps * n, 0);
        if(!net.init() || !setupGL()){ std::cout << "Brain: GPU setup failed, the bodies won't be controlled" << std::endl; return; }
        std::vector<double> extra;
        if(net.load(this->path, &extra)){
            if(extra.size() >= 3){ episodes = (long long)extra[0]; decisions = (long long)extra[1]; bestDistance = extra[2]; }
            std::cout << "Brain: loaded " << this->path << " (" << episodes << " episodes, " << decisions
                      << " decisions so far, best " << bestDistance << " units)" << std::endl;
        } else {
            net.randomize(initialOutputBias());
            std::cout << "Brain: no saved weights at " << this->path << ", starting fresh ("
                      << net.weightCount() << " weights)" << std::endl;
        }
        std::cout << "Brain: controlling " << agents.size() << " bodies" << std::endl;
        ready = true;
        for(int a = 0; a < (int)agents.size(); ++a) beginEpisode(a);
        summaryClock = 0;
    }

    // Call after every physics step of the bodies (all stepped by the same dt).
    void update(float dt){
        if(!ready) return;
        sinceDecision += dt;
        if(sinceDecision < decisionTime) return;
        summaryClock += sinceDecision;
        float elapsed = sinceDecision;
        sinceDecision = 0;
        decide(elapsed);
        if(summaryClock >= summaryEvery) printSummary();
        auto now = std::chrono::steady_clock::now();
        if(std::chrono::duration<float>(now - lastSave).count() >= saveEvery){ save(); lastSave = now; }
    }

    // Whether update(dt) will make a decision (so the bodies must be up to date first).
    bool decisionDue(float dt) const { return ready && sinceDecision + dt >= decisionTime; }

    bool save(){
        if(!ready) return false;
        bool ok = net.save(path, { (double)episodes, (double)decisions, bestDistance });
        if(!ok) std::cout << "Brain: could not save " << path << std::endl;
        return ok;
    }

    // Throws away everything learned: fresh random weights, stats back to zero, new episodes. The old
    // weights file is kept as path + ".bak" (until the next reset), then the fresh weights are saved.
    void reset_weights(){
        if(!ready) return;
        std::error_code ec;
        if(std::filesystem::exists(path, ec)) std::filesystem::copy_file(path, path + ".bak", std::filesystem::copy_options::overwrite_existing, ec);
        net.randomize(initialOutputBias());
        episodes = decisions = 0;
        bestDistance = 0;
        for(int a = 0; a < (int)agents.size(); ++a) beginEpisode(a);
        summaryClock = 0;
        save();
        std::cout << "Brain: weights reset to fresh random ones (the old file is now " << path << ".bak)" << std::endl;
    }

    // Frees the GPU objects (call before the GL context goes away).
    void release(){
        net.release();
        if(fbo) glDeleteFramebuffers(1, &fbo);
        fbo = 0;
        if(camTex) glDeleteTextures(1, &camTex);
        if(camBuf) glDeleteBuffers(1, &camBuf);
        if(gatherProg) glDeleteProgram(gatherProg);
        camTex = camBuf = gatherProg = 0;
        ready = false;
    }

    bool active() const { return ready; }
    int  agentCount() const { return (int)agents.size(); }
    NeuralNet& network() { return net; }

private:
    struct CameraGPU { float pos[4], fwd[4], right[4], up[4]; int info[4]; };   // raymarch.frag's Camera (std430)
    std::vector<CameraGPU> cams;

    struct Agent {
        Body* body; PhysicsWorld* world; ::sdf* space;
        Body  start;                  // the body as it was placed (each episode starts from this)
        std::mt19937 rng;
        vec4  forward0, startHips, lastHips;   // (distances are measured at the hips)
        float episodeReward = 0, uprightTime = 0;
        bool  onlyFeetOnGround = true;   // from touchCheck(): no part but the feet touches the ground
        bool  fallen = false;            // from touchCheck(): a part that may not touch the ground does
        bool  touch[Body::PART_COUNT] = {};   // from touchCheck(): per part, touching anything
        vec3  down = vec3(0, -1, 0);     // from touchCheck(): which way is down, in the torso's axes
        float heldReward = 0;            // forward reward not paid yet (the body hasn't been upright since)
        float clock = 0;                 // seconds into this episode
        bool  upright = true;            // from touchCheck(): torso near vertical, hips above a foot
        Agent(const AgentSetup& s, unsigned seed) : body(s.body), world(s.world), space(s.space), start(*s.body), rng(seed) {}
    };

    BodyRenderer& renderer;
    GLuint prog;
    std::string path;
    NeuralNet net;
    PolicyHead head;
    std::vector<Agent> agents;

    bool  ready = false;
    GLuint fbo = 0, camTex = 0, camBuf = 0, gatherProg = 0;   // camTex: every agent's camera, a grid of tiles
    int    camCols = 1, camRows = 1;
    GLint  uCamCount = -1, uCamCols = -1, uRes = -1, uSpaceView = -1;
    float sinceDecision = 0, summaryClock = 0;
    // The current round: step t's inputs and activations are in the network's slot t (t = 0..roundSteps;
    // the last is the state the round ends in). Per step and agent: the policy's output gradient for the
    // action taken (before the advantage), the predicted value, and the reward that followed.
    int   step = 0;
    std::vector<float> roundGrad, roundValue, roundReward;
    // Per step and agent: how the episode went on after the step (END_*), and whether the step is left out
    // (its action was chosen from an episode's final pose, then the body was reset).
    enum { END_NONE = 0, END_FELL = 1, END_TIME = 2 };
    std::vector<unsigned char> roundEnd, roundSkip;
    // this period's finished episodes (printed and cleared by printSummary)
    long long pEpisodes = 0, pFalls = 0;
    double    pDist = 0, pUp = 0, pReward = 0, pBest = -1e9;
    std::chrono::steady_clock::time_point lastSave = std::chrono::steady_clock::now();

    // Toggle outputs start strongly "no" (about one toggle per joint every 3 seconds), so the body doesn't
    // flop on and off from the first moment.
    std::vector<float> initialOutputBias() const {
        std::vector<float> b(N_OUTPUTS, 0.0f);
        for(int k = 0; k < N_TOGGLES; ++k) b[N_MOVES + k] = -4.0f;
        return b;
    }

    bool setupGL(){
        int n = (int)agents.size();
        camCols = (int)std::ceil(std::sqrt((double)n));
        camRows = (n + camCols - 1) / camCols;
        glGenTextures(1, &camTex);
        glBindTexture(GL_TEXTURE_2D, camTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, CAM * camCols, CAM * camRows, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glBindTexture(GL_TEXTURE_2D, 0);
        glGenFramebuffers(1, &fbo);
        GLint oldFbo = 0; glGetIntegerv(GL_FRAMEBUFFER_BINDING, &oldFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, camTex, 0);
        bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        glBindFramebuffer(GL_FRAMEBUFFER, oldFbo);

        glGenBuffers(1, &camBuf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, camBuf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(CameraGPU) * n, nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        uCamCount = glGetUniformLocation(prog, "uCamCount");
        uCamCols  = glGetUniformLocation(prog, "uCamCols");
        uRes      = glGetUniformLocation(prog, "uRes");     uSpaceView = glGetUniformLocation(prog, "uSpaceView");

        // camera tile a -> agent a's first N_PIXELS inputs (top row first, RGB per pixel)
        static const char* GATHER_CS = R"(#version 430
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 2) buffer Acts { float act[]; };
uniform sampler2D uCam;
uniform int uSize, uBase, uStride, uCols;
void main(){
    ivec3 p = ivec3(gl_GlobalInvocationID.xyz);
    if(p.x >= uSize || p.y >= uSize) return;
    ivec2 tile = ivec2(p.z % uCols, p.z / uCols) * uSize;
    vec3 c = texelFetch(uCam, tile + p.xy, 0).rgb;
    int i = uBase + p.z * uStride + ((uSize - 1 - p.y) * uSize + p.x) * 3;
    act[i] = c.r - 0.5; act[i + 1] = c.g - 0.5; act[i + 2] = c.b - 0.5;
}
)";
        gatherProg = nn_detail::compileCompute(GATHER_CS, "brain camera gather");
        return complete && gatherProg && prog && uCamCount >= 0;
    }

    // The hips: halfway between the two hip joints, each at the centre of its thigh's top face.
    static vec4 hipsWorld(const Body& b){
        float center[MAX_BODY_PARTS * 4], axes[MAX_BODY_PARTS * 16], half[MAX_BODY_PARTS * 4],
              color[MAX_BODY_PARTS * 3], paint[MAX_BODY_PARTS * 3];
        b.shaderData(center, axes, half, color, paint);
        vec4 sum(0, 0, 0, 0);
        for(int p : { (int)Body::L_THIGH, (int)Body::R_THIGH }){
            const float* c = &center[p * 4];
            const float* y = &axes[p * 16 + 4];                     // the thigh's own y axis (up along it), in 4D
            float h = half[p * 4 + 1];
            sum = sum + vec4(c[0] + y[0] * h, c[1] + y[1] * h, c[2] + y[2] * h, c[3] + y[3] * h);
        }
        return sum * 0.5f;
    }

    void beginEpisode(int a){
        Agent& A = agents[a];
        *A.body = A.start;
        A.body->wake();
        A.body->set_all_relaxed(!startTensed);
        A.body->dirty = true;
        A.forward0 = A.body->axis(2);
        A.startHips = A.lastHips = hipsWorld(*A.body);
        A.episodeReward = 0;
        A.uprightTime = 0;
        A.heldReward = 0;
        A.clock = 0;
    }

    // Agent a's episode is over (fell: by a fall, else by the time limit): adds it to this period's stats.
    void finishEpisode(int a, bool fell){
        Agent& A = agents[a];
        float dist = (hipsWorld(*A.body) - A.startHips).dot(A.forward0);
        pDist += dist; pUp += A.uprightTime; pReward += A.episodeReward; pBest = std::max(pBest, (double)dist);
        ++pEpisodes; if(fell) ++pFalls;
        ++episodes;
        bestDistance = std::max(bestDistance, (double)dist);
    }

    // One line for every episode that ended since the last one (falls and time limits).
    void printSummary(){
        double k = (double)std::max(pEpisodes, 1LL);
        std::cout << "Brain: " << pEpisodes << " episodes (" << pFalls << " ended by a fall, " << episodes
                  << " so far): moved " << pDist / k << " forward on average (best " << pBest << "), upright "
                  << pUp / k << " s, reward " << pReward / k << " (best distance so far " << bestDistance << ")" << std::endl;
        pEpisodes = pFalls = 0; pDist = pUp = pReward = 0; pBest = -1e9;
        summaryClock = 0;
    }

    // Renders every agent's head camera (all in one draw, tiles stacked in camTex) and copies them into the inputs.
    void see(){
        renderer.upload(false, false);                         // the bodies' current poses (no BVH: the cameras don't use it)
        const int n = (int)agents.size();
        GLint oldProg = 0, oldFbo = 0, vp[4];
        glGetIntegerv(GL_CURRENT_PROGRAM, &oldProg);
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &oldFbo);
        glGetIntegerv(GL_VIEWPORT, vp);

        cams.resize(n);
        auto put = [](float* dst, vec4 v){ dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w; };
        for(int a = 0; a < n; ++a){
            const Body& b = *agents[a].body;
            float center[MAX_BODY_PARTS * 4], axes[MAX_BODY_PARTS * 16], half[MAX_BODY_PARTS * 4],
                  color[MAX_BODY_PARTS * 3], paint[MAX_BODY_PARTS * 3];
            b.shaderData(center, axes, half, color, paint);
            const int h = Body::HEAD;
            auto row = [&](int k){ const float* r = &axes[h * 16 + k * 4]; return vec4(r[0], r[1], r[2], r[3]); };
            vec4 bx = row(0), up = row(1), fwd = row(2);
            vec4 c(center[h * 4], center[h * 4 + 1], center[h * 4 + 2], center[h * 4 + 3]);
            vec4 eye = agents[a].space->projectToSpace(c + fwd * (half[h * 4 + 2] + 0.02f));   // just in front of the face
            CameraGPU& k = cams[a];
            put(k.pos, eye); put(k.fwd, fwd); put(k.right, bx * -1.0f); put(k.up, up);   // body x points to its left
            k.info[0] = a;                                     // sees only its own body (agent a = renderer body a)
            k.info[1] = k.info[2] = k.info[3] = 0;
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, camBuf);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(CameraGPU) * n, cams.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, camBuf);
        renderer.bind();
        glUseProgram(prog);
        glUniform1i(uCamCount, n);
        glUniform1i(uCamCols, camCols);
        glUniform2f(uRes, (float)CAM, (float)CAM);
        glUniform1i(uSpaceView, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, CAM * camCols, CAM * camRows);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glUniform1i(uCamCount, 0);                             // back to the main camera
        glBindFramebuffer(GL_FRAMEBUFFER, oldFbo);
        glViewport(vp[0], vp[1], vp[2], vp[3]);

        // into the network (texture unit 7, out of the way of the scene's textures)
        glUseProgram(gatherProg);
        glActiveTexture(GL_TEXTURE7);
        glBindTexture(GL_TEXTURE_2D, camTex);
        glUniform1i(glGetUniformLocation(gatherProg, "uCam"), 7);
        glUniform1i(glGetUniformLocation(gatherProg, "uSize"), CAM);
        glUniform1i(glGetUniformLocation(gatherProg, "uCols"), camCols);
        glUniform1i(glGetUniformLocation(gatherProg, "uBase"), (GLint)net.inputIndex(step, 0));
        glUniform1i(glGetUniformLocation(gatherProg, "uStride"), N_INPUTS);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, net.activationBuffer());
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        glDispatchCompute((CAM + 15) / 16, (CAM + 15) / 16, (GLuint)n);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glBindTexture(GL_TEXTURE_2D, 0);
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(oldProg);
    }

    // Touch, joint angles, relaxed flags: the inputs after the camera.
    // What agent a's body touches now: per part (touch), whether only the feet touch the ground
    // (onlyFeetOnGround, for the upright reward) and whether it has fallen (the ground touching a part
    // other than the feet, hands and calves). The ground only for those two, not other objects.
    void touchCheck(int a){
        Agent& A = agents[a];
        const Body& body = *A.body;
        std::vector<vec4> pts;
        body.contactPoints(pts);                                  // 8 corners per part, in part order
        A.onlyFeetOnGround = true;
        A.fallen = false;
        for(int p = 0; p < N_TOUCH; ++p){
            bool touching = false, ground = false;
            for(int c = 0; c < 8; ++c){
                size_t i = (size_t)p * 8 + c;
                if(i >= pts.size()) break;
                if(A.space->scene_sdf(pts[i]).dist < touchDistance) touching = ground = true;
                for(Object* o : A.world->objects)
                    if(!touching && o != &body && o->collision && o->sdf(pts[i]) < touchDistance) touching = true;
            }
            A.touch[p] = touching;
            if(!ground) continue;
            bool foot = p == Body::L_FOOT || p == Body::R_FOOT;
            bool mayTouch = foot || p == Body::L_HAND || p == Body::R_HAND || p == Body::L_CALF || p == Body::R_CALF;
            if(!foot) A.onlyFeetOnGround = false;
            if(!mayTouch) A.fallen = true;
        }
        A.down = downInTorso(body, A.world->gravity);
        A.upright = -A.down.y >= std::cos(uprightTilt * 3.14159265f / 180.0f) && hipsAboveAFoot(body, A.world->gravity, hipsOverFoot);
    }

    // Whether the hips are within `reach` of straight above either foot (the foot's centre): their offset
    // with its parts along gravity and along the space's normal removed (so only the sideways part counts).
    static bool hipsAboveAFoot(const Body& body, vec4 g, float reach){
        float center[MAX_BODY_PARTS * 4], axes[MAX_BODY_PARTS * 16], half[MAX_BODY_PARTS * 4],
              color[MAX_BODY_PARTS * 3], paint[MAX_BODY_PARTS * 3];
        body.shaderData(center, axes, half, color, paint);
        const float* ax = &axes[Body::TORSO * 16];
        vec4 n(ax[12], ax[13], ax[14], ax[15]);                     // the space's normal
        vec4 down = g - n * g.dot(n);
        float dl = std::sqrt(down.dot(down));
        if(dl < 1e-9f) return true;                                 // no gravity: no up or down to be above
        down = down * (1.0f / dl);
        vec4 hips = hipsWorld(body);
        for(int p : { (int)Body::L_FOOT, (int)Body::R_FOOT }){
            const float* c = &center[p * 4];
            vec4 d = hips - vec4(c[0], c[1], c[2], c[3]);
            d = d - n * d.dot(n);
            d = d - down * d.dot(down);
            if(d.dot(d) <= reach * reach) return true;
        }
        return false;
    }

    // Which way is down (a balance sense): gravity along the space (its part along the space's normal
    // removed, as physics.h does), as a unit vector in the torso's x, y, z. Standing upright it's (0, -1, 0).
    static vec3 downInTorso(const Body& body, vec4 g){
        float center[MAX_BODY_PARTS * 4], axes[MAX_BODY_PARTS * 16], half[MAX_BODY_PARTS * 4],
              color[MAX_BODY_PARTS * 3], paint[MAX_BODY_PARTS * 3];
        body.shaderData(center, axes, half, color, paint);
        const float* ax = &axes[Body::TORSO * 16];                  // rows: torso x, y, z in 4D, then the space's normal
        vec4 nrm(ax[12], ax[13], ax[14], ax[15]);
        float gn = g.x * nrm.x + g.y * nrm.y + g.z * nrm.z + g.w * nrm.w;
        float d[3], len2 = 0;
        for(int k = 0; k < 3; ++k){
            const float* r = &ax[k * 4];
            d[k] = (g.x - gn * nrm.x) * r[0] + (g.y - gn * nrm.y) * r[1] + (g.z - gn * nrm.z) * r[2] + (g.w - gn * nrm.w) * r[3];
            len2 += d[k] * d[k];
        }
        float inv = len2 > 1e-12f ? 1.0f / std::sqrt(len2) : 0.0f;
        return vec3(d[0] * inv, d[1] * inv, d[2] * inv);
    }

    void feel(int a){
        Agent& A = agents[a];
        const Body& body = *A.body;
        float in[N_SENSES];
        for(int p = 0; p < N_TOUCH; ++p) in[p] = A.touch[p] ? 1.0f : 0.0f;   // (touchCheck, this decision)
        for(int j = 0; j < Body::JOINT_COUNT; ++j){
            vec2 s = body.joint_swing(j);
            vec4 l = body.joint_limits(j);
            auto scaled = [](float v, float lo, float hi){ return hi > lo ? std::clamp((2 * v - lo - hi) / (hi - lo), -1.0f, 1.0f) : 0.0f; };
            in[N_TOUCH + 2 * j]     = scaled(s.x, l.x, l.y);
            in[N_TOUCH + 2 * j + 1] = scaled(s.y, l.z, l.w);
            in[N_TOUCH + N_ANGLES + j] = body.joint_relaxed(j) ? 1.0f : 0.0f;
        }
        in[N_TOUCH + N_ANGLES + N_RELAXED + 0] = A.down.x;      // which way is down (touchCheck, this decision)
        in[N_TOUCH + N_ANGLES + N_RELAXED + 1] = A.down.y;
        in[N_TOUCH + N_ANGLES + N_RELAXED + 2] = A.down.z;
        net.setInputs(in, N_SENSES, N_PIXELS, step, a);
    }

    void decide(float elapsed){
        const int n = (int)agents.size();
        std::vector<unsigned char> timedOut(n, 0);

        // what each body touches, the reward for the previous step (how far it moved forward since, and
        // whether it stayed upright), and how the episode goes on: a fallen body's episode ends with that
        // step and it starts again now, before the cameras render; one out of time is reset after acting
        // below (the network sees its final pose first, whose value stands in for what would have followed)
        for(int a = 0; a < n; ++a){
            Agent& A = agents[a];
            A.clock += elapsed;
            touchCheck(a);
            vec4 hips = hipsWorld(*A.body);
            // forward movement is held until the body is upright, then paid all at once
            A.heldReward += (hips - A.lastHips).dot(A.forward0) * rewardScale;
            float reward = 0;
            if(A.upright){ reward += A.heldReward; A.heldReward = 0; }
            if(A.onlyFeetOnGround && A.upright){ reward += uprightReward * elapsed; A.uprightTime += elapsed; }   // (not crawling)
            A.lastHips = hips;
            A.episodeReward += reward;
            bool fell = resetOnFall && A.fallen;
            timedOut[a] = !fell && A.clock >= episodeTime;
            if(step > 0){
                roundReward[(size_t)(step - 1) * n + a] = reward;
                roundEnd[(size_t)(step - 1) * n + a] = fell ? END_FELL : timedOut[a] ? END_TIME : END_NONE;
            }
            if(fell){
                finishEpisode(a, true);
                beginEpisode(a);
                touchCheck(a);
            }
        }

        see();
        for(int a = 0; a < n; ++a) feel(a);
        std::vector<float> z((size_t)n * N_OUTPUTS);
        net.forward(step, z.data());
        for(float v : z) if(!std::isfinite(v)){
            std::cout << "Brain: the network's outputs went bad (NaN); reloading the last save" << std::endl;
            if(!net.load(path)) net.randomize(initialOutputBias());
            for(int a = 0; a < n; ++a) beginEpisode(a);
            step = 0;
            return;
        }
        decisions += n;
        for(int a = 0; a < n; ++a) roundValue[(size_t)step * n + a] = head.value(&z[(size_t)a * N_OUTPUTS]);
        // the round is over: learn from it
        if(training && step > 0 && step == roundSteps) learnRound(step);
        if(step == roundSteps){                                // this state starts the next round
            net.copySlot(step, 0);
            for(int a = 0; a < n; ++a) roundValue[a] = roundValue[(size_t)step * n + a];
            step = 0;
        }

        std::vector<float> moves(N_MOVES);
        bool toggles[N_TOGGLES];
        for(int a = 0; a < n; ++a){
            Body& body = *agents[a].body;
            head.act(&z[(size_t)a * N_OUTPUTS], agents[a].rng, moves.data(), toggles,
                     &roundGrad[((size_t)step * n + a) * N_OUTPUTS]);
            for(int j = 0; j < Body::JOINT_COUNT; ++j){
                vec2 d(moves[2 * j], moves[2 * j + 1]);
                float mag = d.mag();
                if(mag > 1e-4f) body.move_joint(j, d, std::min(mag, 1.0f) * maxDegreesPerStep);
                if(toggles[j]) body.set_joint_relaxed(j, !body.joint_relaxed(j));
            }
            // out of time: this action came from the final pose, so it's left out; the new episode starts now
            roundSkip[(size_t)step * n + a] = timedOut[a];
            if(timedOut[a]){ finishEpisode(a, false); beginEpisode(a); }
        }
        step = training ? step + 1 : 0;
    }

    // Steps [0, T) of the round, with the value of step T as what comes after them.
    void learnRound(int T){
        const int n = (int)agents.size();
        std::vector<float> adv((size_t)T * n), verr((size_t)T * n);
        for(int a = 0; a < n; ++a){
            float R = roundValue[(size_t)T * n + a];
            for(int t = T - 1; t >= 0; --t){
                size_t i = (size_t)t * n + a;
                if(roundEnd[i] == END_FELL)      R = roundReward[i];                                       // nothing after a fall
                else if(roundEnd[i] == END_TIME) R = roundReward[i] + gamma * roundValue[(size_t)(t + 1) * n + a];   // the final pose's value
                else                             R = roundReward[i] + gamma * R;
                adv[i]  = R - roundValue[i];
                verr[i] = std::clamp(R - roundValue[i], -valueClip, valueClip);
            }
        }
        // advantages normalized over the round's kept steps (mean 0, spread 1): how much better than the others'
        double mean = 0, var = 0;
        size_t kept = 0;
        for(size_t i = 0; i < adv.size(); ++i) if(!roundSkip[i]){ mean += adv[i]; ++kept; }
        mean /= std::max(kept, (size_t)1);
        for(size_t i = 0; i < adv.size(); ++i) if(!roundSkip[i]) var += (adv[i] - mean) * (adv[i] - mean);
        float inv = 1.0f / (float)std::sqrt(var / std::max(kept, (size_t)1) + 1e-8);
        if(kept < 2) inv = 1.0f, mean = 0;
        std::vector<float> grads((size_t)T * n * N_OUTPUTS, 0.0f);
        for(size_t i = 0; i < adv.size(); ++i){
            if(roundSkip[i]) continue;                         // (left out: no gradient)
            float A = (adv[i] - (float)mean) * inv;
            const float* g = &roundGrad[i * N_OUTPUTS];
            float* o = &grads[i * N_OUTPUTS];
            for(int k = 0; k < N_MOVES + N_TOGGLES; ++k) o[k] = g[k] * A;
            o[N_OUTPUTS - 1] = head.valueWeight * verr[i];
        }
        net.learn(T, grads.data());
        glFlush();   // start the learning on the GPU now, so it runs while the CPU does the physics
    }
};

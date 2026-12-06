#pragma once
// A fully connected neural network that runs and learns on the GPU (OpenGL 4.3 compute shaders).
//
// Layers: sizes[0] inputs, then hidden layers (tanh), then sizes.back() outputs (linear: whoever uses the
// network turns them into actions, see PolicyHead below). Every neuron has a bias.
//
// Learning: batched (synchronous advantage actor-critic, "A2C"). Many agents (e.g. bodies) share the
// network, and it keeps a round of `steps` decisions for all of them:
//   - forward(slot, out) runs every agent's current inputs (in that slot of the round) through the network
//   - learn(steps, outputGrads) takes d(objective)/d(output) for every agent and step of the round (from
//     PolicyHead and the returns: "make good actions more likely" plus "predict the value"), runs them back
//     through the network all at once, averages the weight gradients over the round, clips their overall
//     size (gradClip), and takes one Adam step (learningRate) uphill.
//   - copySlot(from, to): the state the round ended on is where the next round starts.
// The cost of learning doesn't depend on how many agents there are (one weight update per round), so
// hundreds of agents can share the network; the heavy work runs as tiled matrix multiplies.
//
// All weights, activations and gradients stay in GPU buffers; per decision only the outputs (a few dozen
// floats per agent) come back to the CPU, and per round the output gradients go up.
//
// save() / load(): weights to / from a binary file (sizes are checked; a different shape starts fresh).
// The file format is unchanged from earlier versions (the optimizer's state isn't saved).

#ifndef GL_GLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#endif
#include <GL/gl.h>
#include <GL/glext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace nn_detail {

inline GLuint compileCompute(const char* src, const char* name){
    GLuint s = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if(!ok){
        GLint len = 0; glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
        std::string log(len > 0 ? len : 1, '\0'); glGetShaderInfoLog(s, len, nullptr, &log[0]);
        std::cout << "Compute shader compile error in " << name << ":\n" << log << std::endl;
        glDeleteShader(s);
        return 0;
    }
    GLuint p = glCreateProgram();
    glAttachShader(p, s);
    glLinkProgram(p);
    glDeleteShader(s);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if(!ok){
        GLint len = 0; glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
        std::string log(len > 0 ? len : 1, '\0'); glGetProgramInfoLog(p, len, nullptr, &log[0]);
        std::cout << "Compute shader link error in " << name << ":\n" << log << std::endl;
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

// What happens to a matrix product C(m, n) = sum_k A(m, k) B(k, n) before it is stored (shared by the
// multiply and the split-sum reduce). X is a fourth buffer:
//   mode 0: C = s * uScale                                (weight gradients)
//   mode 1: C = s + X[uXOff + m * uXRs], then tanh if uTanh (a layer's forward: X = the weights, the bias)
//   mode 2: C = s * (1 - x * x), x = X at C's position from uXOff (backward through tanh: X = activations)
static const char* MM_COMMON = R"(
layout(std430, binding = 2) buffer MC { float C[]; };
layout(std430, binding = 3) readonly buffer MX { float X[]; };
uniform int uM, uN;
uniform int uCOff, uCRs, uCCs, uXOff, uXRs;
uniform int uMode, uTanh;
uniform float uScale;
void store(int m, int n, float s){
    int c = uCOff + m * uCRs + n * uCCs;
    if(uMode == 1){ s += X[uXOff + m * uXRs]; if(uTanh == 1) s = tanh(clamp(s, -15.0, 15.0)); }
    else if(uMode == 2){ float x = X[uXOff + m * uCRs + n * uCCs]; s *= 1.0 - x * x; }
    else s *= uScale;
    C[c] = s;
}
)";

// Tiled matrix multiply: a 64x64 tile of C per workgroup (4x4 per thread), k in steps of 16 through shared
// memory. A(m, k) = MA[uAOff + m * uARs + k * uACs], B(k, n) likewise (and 1 in column uOneCol, for the
// biases' gradient). Workgroup z sums only k in [z * uSplitK, (z + 1) * uSplitK); with more than one z the
// raw partial sums go to the scratch buffer (bound as MC) at z * M * N + m * N + n, for MM_REDUCE.
static const char* MM_BODY = R"(
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer MA { float A[]; };
layout(std430, binding = 1) readonly buffer MB { float B[]; };
uniform int uK, uAOff, uARs, uACs, uBOff, uBRs, uBCs, uOneCol, uSplitK;
shared float As[16][65];
shared float Bs[16][65];
void main(){
    int tx = int(gl_LocalInvocationID.x), ty = int(gl_LocalInvocationID.y), tid = ty * 16 + tx;
    int m0 = int(gl_WorkGroupID.x) * 64, n0 = int(gl_WorkGroupID.y) * 64;
    int kBeg = int(gl_WorkGroupID.z) * uSplitK, kEnd = min(uK, kBeg + uSplitK);
    float acc[4][4];
    for(int i = 0; i < 4; ++i) for(int j = 0; j < 4; ++j) acc[i][j] = 0.0;
    for(int k0 = kBeg; k0 < kEnd; k0 += 16){
        for(int r = 0; r < 4; ++r){                     // the tiles, read along whichever index is contiguous
            int e = tid + r * 256, mm, kk, nn, kb;
            if(uACs == 1){ kk = e & 15; mm = e >> 4; } else { mm = e & 63; kk = e >> 6; }
            int m = m0 + mm, k = k0 + kk;
            As[kk][mm] = (m < uM && k < kEnd) ? A[uAOff + m * uARs + k * uACs] : 0.0;
            if(uBRs == 1){ kb = e & 15; nn = e >> 4; } else { nn = e & 63; kb = e >> 6; }
            int n = n0 + nn; k = k0 + kb;
            Bs[kb][nn] = (n < uN && k < kEnd) ? (n == uOneCol ? 1.0 : B[uBOff + k * uBRs + n * uBCs]) : 0.0;
        }
        barrier();
        for(int kk = 0; kk < 16; ++kk){
            float a0 = As[kk][ty], a1 = As[kk][ty + 16], a2 = As[kk][ty + 32], a3 = As[kk][ty + 48];
            for(int j = 0; j < 4; ++j){
                float b = Bs[kk][tx + 16 * j];
                acc[0][j] += a0 * b; acc[1][j] += a1 * b; acc[2][j] += a2 * b; acc[3][j] += a3 * b;
            }
        }
        barrier();
    }
    bool split = gl_NumWorkGroups.z > 1u;
    for(int i = 0; i < 4; ++i) for(int j = 0; j < 4; ++j){
        int m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
        if(m >= uM || n >= uN) continue;
        if(split) C[int(gl_WorkGroupID.z) * uM * uN + m * uN + n] = acc[i][j];
        else store(m, n, acc[i][j]);
    }
}
)";

// Adds up the split partial sums (scratch bound as MA) and stores them.
static const char* MM_REDUCE = R"(
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer MA { float A[]; };
uniform int uSplits;
void main(){
    int e = int(gl_GlobalInvocationID.x);
    if(e >= uM * uN) return;
    float s = 0.0;
    for(int z = 0; z < uSplits; ++z) s += A[z * uM * uN + e];
    store(e / uN, e % uN, s);
}
)";

const int NORM_GROUPS = 256;     // must match NORM_GROUPS in ADAM_CS

// Sum of squares of the weight gradients, one partial sum per workgroup.
static const char* NORM_CS = R"(#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer G { float g[]; };
layout(std430, binding = 1) buffer P { float part[]; };
uniform uint uCount;
shared float s[256];
void main(){
    uint t = gl_LocalInvocationID.x;
    float v = 0.0;
    for(uint k = gl_GlobalInvocationID.x; k < uCount; k += gl_NumWorkGroups.x * 256u){ float x = g[k]; v += x * x; }
    s[t] = v;
    barrier();
    for(uint k = 128u; k > 0u; k >>= 1){ if(t < k) s[t] += s[t + k]; barrier(); }
    if(t == 0u) part[gl_WorkGroupID.x] = s[0];
}
)";

// One Adam step uphill for every weight, with the gradient scaled down if its overall size is over uClipNorm.
static const char* ADAM_CS = R"(#version 430
layout(local_size_x = 256) in;
const int NORM_GROUPS = 256;
layout(std430, binding = 0) readonly buffer G { float g[]; };
layout(std430, binding = 1) readonly buffer P { float part[]; };
layout(std430, binding = 2) buffer W { float w[]; };
layout(std430, binding = 3) buffer M1 { float m1[]; };
layout(std430, binding = 4) buffer M2 { float m2[]; };
uniform uint uCount;
uniform float uRate, uB1, uB2, uEps, uC1, uC2, uClipNorm, uWeightClip;
shared float s[256];
void main(){
    uint t = gl_LocalInvocationID.x;
    s[t] = part[t];                                     // NORM_GROUPS == 256: one each
    barrier();
    for(uint k = 128u; k > 0u; k >>= 1){ if(t < k) s[t] += s[t + k]; barrier(); }
    float norm = sqrt(s[0]);
    float scale = (uClipNorm > 0.0 && norm > uClipNorm) ? uClipNorm / norm : 1.0;
    for(uint k = gl_GlobalInvocationID.x; k < uCount; k += gl_NumWorkGroups.x * 256u){
        float x = g[k] * scale;
        float a = uB1 * m1[k] + (1.0 - uB1) * x;
        float b = uB2 * m2[k] + (1.0 - uB2) * x * x;
        m1[k] = a; m2[k] = b;
        w[k] = clamp(w[k] + uRate * (a / uC1) / (sqrt(b / uC2) + uEps), -uWeightClip, uWeightClip);
    }
}
)";

} // namespace nn_detail

class NeuralNet {
public:
    std::vector<int> sizes;           // inputs, hidden..., outputs
    int   agents = 1;                 // how many agents share the network (set before init)
    int   slots  = 1;                 // decisions kept per round (a round of n steps needs n + 1: the last is
                                      // the state it ends in)
    float learningRate = 3e-4f;       // Adam step size
    float beta1 = 0.9f, beta2 = 0.999f, adamEps = 1e-8f;
    float gradClip     = 0.5f;        // the round's averaged weight gradient is scaled down to at most this size
    float weightClip   = 8.0f;        // weights are kept within +-this (a runaway can't blow up the sums)

    explicit NeuralNet(std::vector<int> layerSizes, uint32_t seed = 12345, int agentCount = 1, int slotCount = 1)
        : sizes(std::move(layerSizes)), agents(agentCount), slots(slotCount), rng(seed) {}

    // Needs a current OpenGL 4.3+ context. Returns false if the shaders didn't build.
    bool init(){
        agents = std::max(agents, 1);
        slots  = std::max(slots, 1);
        std::string head = "#version 430\n";
        std::string mm  = head + nn_detail::MM_COMMON + nn_detail::MM_BODY;
        std::string red = head + nn_detail::MM_COMMON + nn_detail::MM_REDUCE;
        progMM     = nn_detail::compileCompute(mm.c_str(),  "nn matrix multiply");
        progReduce = nn_detail::compileCompute(red.c_str(), "nn matrix reduce");
        progNorm   = nn_detail::compileCompute(nn_detail::NORM_CS, "nn gradient norm");
        progAdam   = nn_detail::compileCompute(nn_detail::ADAM_CS, "nn adam");
        if(!progMM || !progReduce || !progNorm || !progAdam) return false;

        int L = layers();
        size_t S = (size_t)agents * slots;
        wOff.assign(L + 1, 0); aOff.assign(L + 2, 0); gOff.assign(L + 2, 0);
        for(int l = 0; l < L; ++l) wOff[l + 1] = wOff[l] + (size_t)sizes[l + 1] * (sizes[l] + 1);
        for(int l = 0; l <= L; ++l) aOff[l + 1] = aOff[l] + sizes[l] * S;
        for(int l = 1; l <= L; ++l) gOff[l + 1] = gOff[l] + sizes[l] * S;   // no gradients for the inputs
        size_t W = wOff[L];
        scratchSize = 1;
        for(int l = 0; l < L; ++l){            // the split forward and backward products' partial sums
            scratchSize = std::max(scratchSize, (size_t)splitsFor(sizes[l + 1], agents, sizes[l]) * sizes[l + 1] * agents);
            if(l >= 1) scratchSize = std::max(scratchSize, (size_t)splitsFor(sizes[l], (int)S, sizes[l + 1]) * sizes[l] * S);
        }

        glGenBuffers(BUFS, buf);
        glGenBuffers(1, &staging);
        glGenBuffers(1, &gradStaging);
        glGenBuffers(1, &readback);
        glBindBuffer(GL_COPY_WRITE_BUFFER, readback);
        glBufferData(GL_COPY_WRITE_BUFFER, (GLsizeiptr)agents * outputs() * 4, nullptr, GL_STREAM_READ);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
        auto alloc = [](GLuint b, size_t floats){
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
            glBufferData(GL_SHADER_STORAGE_BUFFER, std::max<size_t>(floats, 1) * 4, nullptr, GL_DYNAMIC_DRAW);
            float zero = 0;
            glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, &zero);
        };
        alloc(buf[WEIGHTS], W); alloc(buf[ACTS], aOff[L + 1]); alloc(buf[GRADS], gOff[L + 1]);
        alloc(buf[WGRAD], W); alloc(buf[MOM1], W); alloc(buf[MOM2], W);
        alloc(buf[SCRATCH], scratchSize); alloc(buf[PARTS], nn_detail::NORM_GROUPS);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        randomize();
        return true;
    }

    int    layers() const { return (int)sizes.size() - 1; }
    size_t weightCount() const { return wOff.back(); }
    int    outputs() const { return sizes.back(); }
    GLuint activationBuffer() const { return buf[ACTS]; }
    // Where (in floats, in activationBuffer()) the inputs of agent `agent` in slot `slot` start; one agent's
    // inputs after another's (sizes[0] floats each).
    size_t inputIndex(int slot, int agent) const { return ((size_t)slot * agents + agent) * sizes[0]; }

    // Fresh random weights (uniform, scaled by 1/sqrt(fan-in)); the last layer starts small, so the first
    // actions are gentle and the value starts near 0. outputBias (optional) sets the last layer's biases.
    void randomize(const std::vector<float>& outputBias = {}){
        std::vector<float> w(wOff.back());
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        for(int l = 0; l < layers(); ++l){
            int nIn = sizes[l], nOut = sizes[l + 1];
            float scale = std::sqrt(3.0f / nIn) * (l == layers() - 1 ? 0.05f : 1.0f);
            for(int o = 0; o < nOut; ++o){
                float* row = &w[wOff[l] + (size_t)o * (nIn + 1)];
                for(int i = 0; i < nIn; ++i) row[i] = u(rng) * scale;
                row[nIn] = (l == layers() - 1 && o < (int)outputBias.size()) ? outputBias[o] : 0.0f;
            }
        }
        setWeights(w);
        resetOptimizer();
    }

    // Writes inputs [offset, offset + n) of one agent in one slot (the rest stay as they were). Goes through
    // a fresh staging buffer and a GPU-side copy, so the CPU never waits for the GPU.
    void setInputs(const float* data, int n, int offset, int slot, int agent){
        glBindBuffer(GL_COPY_READ_BUFFER, staging);
        glBufferData(GL_COPY_READ_BUFFER, (GLsizeiptr)n * 4, data, GL_STREAM_DRAW);   // new storage each time
        glBindBuffer(GL_COPY_WRITE_BUFFER, buf[ACTS]);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0,
                            (GLintptr)(inputIndex(slot, agent) + offset) * 4, (GLsizeiptr)n * 4);
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    }

    // Runs every agent's inputs in `slot` through the network; out gets agents * outputs() raw outputs
    // (agent after agent).
    void forward(int slot, float* out){
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        const int A = agents;
        for(int l = 0; l < layers(); ++l){
            int nIn = sizes[l], nOut = sizes[l + 1];
            // C(o, a) = sum_i W(o, i) x(i, a), then + bias and tanh
            MM p;
            p.M = nOut; p.N = A; p.K = nIn;
            p.a = buf[WEIGHTS]; p.aOff = wOff[l]; p.aRs = nIn + 1; p.aCs = 1;
            p.b = buf[ACTS]; p.bOff = aOff[l] + (size_t)slot * A * nIn; p.bRs = 1; p.bCs = nIn;
            p.c = buf[ACTS]; p.cOff = aOff[l + 1] + (size_t)slot * A * nOut; p.cRs = 1; p.cCs = nOut;
            p.x = buf[WEIGHTS]; p.xOff = wOff[l] + nIn; p.xRs = nIn + 1;
            p.mode = 1; p.tanh = l < layers() - 1;
            multiply(p);
        }
        // through a small buffer: reading straight from the (large) activations makes the driver move far more
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        GLsizeiptr bytes = (GLsizeiptr)A * outputs() * 4;
        glBindBuffer(GL_COPY_READ_BUFFER, buf[ACTS]);
        glBindBuffer(GL_COPY_WRITE_BUFFER, readback);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER,
                            (GLintptr)(aOff[layers()] + (size_t)slot * A * outputs()) * 4, 0, bytes);
        glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, bytes, out);
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    }

    // Learns from slots [0, steps): outputGrad holds d(objective)/d(output) for each of them, slot after slot,
    // agent after agent within a slot (steps * agents * outputs() floats). The forward() activations of
    // those slots must still be there. One Adam step uphill on the averaged gradient.
    void learn(int steps, const float* outputGrad){
        steps = std::clamp(steps, 1, slots);
        const int S = steps * agents, L = layers();
        glBindBuffer(GL_COPY_READ_BUFFER, gradStaging);       // (staged like setInputs: no waiting)
        glBufferData(GL_COPY_READ_BUFFER, (GLsizeiptr)S * outputs() * 4, outputGrad, GL_STREAM_DRAW);
        glBindBuffer(GL_COPY_WRITE_BUFFER, buf[GRADS]);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, (GLintptr)gOff[L] * 4, (GLsizeiptr)S * outputs() * 4);
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

        // back through the hidden layers: dx(i, s) = sum_o W(o, i) dy(o, s), times (1 - x^2)
        for(int l = L - 1; l >= 1; --l){
            int nIn = sizes[l], nOut = sizes[l + 1];
            MM p;
            p.M = nIn; p.N = S; p.K = nOut;
            p.a = buf[WEIGHTS]; p.aOff = wOff[l]; p.aRs = 1; p.aCs = nIn + 1;
            p.b = buf[GRADS]; p.bOff = gOff[l + 1]; p.bRs = 1; p.bCs = nOut;
            p.c = buf[GRADS]; p.cOff = gOff[l]; p.cRs = 1; p.cCs = nIn;
            p.x = buf[ACTS]; p.xOff = aOff[l];
            p.mode = 2;
            multiply(p);
        }
        // weight gradients, averaged over the round: dW(o, i) = sum_s dy(o, s) x(i, s) / S (x = 1 for the bias)
        for(int l = 0; l < L; ++l){
            int nIn = sizes[l], nOut = sizes[l + 1];
            MM p;
            p.M = nOut; p.N = nIn + 1; p.K = S;
            p.a = buf[GRADS]; p.aOff = gOff[l + 1]; p.aRs = 1; p.aCs = nOut;
            p.b = buf[ACTS]; p.bOff = aOff[l]; p.bRs = nIn; p.bCs = 1; p.oneCol = nIn;
            p.c = buf[WGRAD]; p.cOff = wOff[l]; p.cRs = nIn + 1; p.cCs = 1;
            p.x = buf[WEIGHTS];
            p.mode = 0; p.scale = 1.0f / S; p.allowSplit = false;
            multiply(p);
        }
        // its overall size, then the Adam step
        GLuint W = (GLuint)wOff.back();
        glUseProgram(progNorm);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf[WGRAD]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf[PARTS]);
        glUniform1ui(loc(progNorm, "uCount"), W);
        glDispatchCompute(nn_detail::NORM_GROUPS, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        ++adamSteps;
        glUseProgram(progAdam);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, buf[WEIGHTS]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, buf[MOM1]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, buf[MOM2]);
        glUniform1ui(loc(progAdam, "uCount"), W);
        glUniform1f(loc(progAdam, "uRate"), learningRate);
        glUniform1f(loc(progAdam, "uB1"), beta1);
        glUniform1f(loc(progAdam, "uB2"), beta2);
        glUniform1f(loc(progAdam, "uEps"), adamEps);
        glUniform1f(loc(progAdam, "uC1"), 1.0f - (float)std::pow((double)beta1, (double)adamSteps));
        glUniform1f(loc(progAdam, "uC2"), 1.0f - (float)std::pow((double)beta2, (double)adamSteps));
        glUniform1f(loc(progAdam, "uClipNorm"), gradClip);
        glUniform1f(loc(progAdam, "uWeightClip"), weightClip);
        glDispatchCompute(std::min<GLuint>((W + 255) / 256, 4096), 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    }

    // Copies every agent's activations (inputs included) from one slot to another.
    void copySlot(int from, int to){
        if(from == to) return;
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_COPY_READ_BUFFER, buf[ACTS]);
        glBindBuffer(GL_COPY_WRITE_BUFFER, buf[ACTS]);
        for(int l = 0; l <= layers(); ++l){
            size_t block = (size_t)agents * sizes[l];
            glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, (GLintptr)(aOff[l] + from * block) * 4,
                                (GLintptr)(aOff[l] + to * block) * 4, (GLsizeiptr)block * 4);
        }
        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    }

    // Forgets Adam's running averages (fresh weights, or ones loaded from a file).
    void resetOptimizer(){
        float zero = 0;
        for(int b : { MOM1, MOM2 }){
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[b]);
            glClearBufferData(GL_SHADER_STORAGE_BUFFER, GL_R32F, GL_RED, GL_FLOAT, &zero);
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        adamSteps = 0;
    }

    std::vector<float> getWeights() const {
        std::vector<float> w(wOff.back());
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[WEIGHTS]);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, w.size() * 4, w.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        return w;
    }
    void setWeights(const std::vector<float>& w){
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[WEIGHTS]);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, std::min(w.size(), (size_t)wOff.back()) * 4, w.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    // File: "4DNN", version, layer count, sizes, extra (caller's numbers, e.g. training stats), weights.
    // Written to path + ".tmp" first and then renamed, so a crash mid-save can't destroy the old file.
    bool save(const std::string& path, const std::vector<double>& extra = {}) const {
        std::vector<float> w = getWeights();
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary);
            if(!f) return false;
            uint32_t version = 1, n = (uint32_t)sizes.size(), ne = (uint32_t)extra.size();
            f.write("4DNN", 4);
            f.write((const char*)&version, 4);
            f.write((const char*)&n, 4);
            for(int s : sizes){ uint32_t v = (uint32_t)s; f.write((const char*)&v, 4); }
            f.write((const char*)&ne, 4);
            if(ne) f.write((const char*)extra.data(), ne * sizeof(double));
            f.write((const char*)w.data(), w.size() * 4);
            if(!f) return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        return !ec;
    }
    // Returns false (keeping the current weights) if the file is missing, damaged or a different shape.
    bool load(const std::string& path, std::vector<double>* extra = nullptr){
        std::ifstream f(path, std::ios::binary);
        if(!f) return false;
        char magic[4]; uint32_t version = 0, n = 0, ne = 0;
        f.read(magic, 4); f.read((char*)&version, 4); f.read((char*)&n, 4);
        if(!f || std::string(magic, 4) != "4DNN" || version != 1 || n != sizes.size()) return false;
        for(int s : sizes){ uint32_t v = 0; f.read((char*)&v, 4); if(!f || v != (uint32_t)s) return false; }
        f.read((char*)&ne, 4);
        if(!f || ne > 1024) return false;
        std::vector<double> ex(ne);
        if(ne) f.read((char*)ex.data(), ne * sizeof(double));
        std::vector<float> w(wOff.back());
        f.read((char*)w.data(), w.size() * 4);
        if(!f) return false;
        for(float v : w) if(!std::isfinite(v)) return false;
        setWeights(w);
        resetOptimizer();
        if(extra) *extra = ex;
        return true;
    }

    void release(){
        if(buf[0]) glDeleteBuffers(BUFS, buf);
        for(GLuint& b : buf) b = 0;
        if(staging) glDeleteBuffers(1, &staging);
        if(gradStaging) glDeleteBuffers(1, &gradStaging);
        if(readback) glDeleteBuffers(1, &readback);
        staging = gradStaging = readback = 0;
        for(GLuint* p : { &progMM, &progReduce, &progNorm, &progAdam }) if(*p){ glDeleteProgram(*p); *p = 0; }
        locs.clear();
    }

private:
    // Buffers: weights; activations and their gradients for every layer, slot and agent (layer after layer;
    // within a layer, slot after slot, agent after agent, neuron after neuron); the weight gradients;
    // Adam's two running averages; scratch for split products; the gradient norm's partial sums.
    enum { WEIGHTS, ACTS, GRADS, WGRAD, MOM1, MOM2, SCRATCH, PARTS, BUFS };
    std::mt19937 rng;
    GLuint buf[BUFS] = {};
    GLuint staging = 0, gradStaging = 0;   // small upload buffers (setInputs, learn)
    GLuint readback = 0;                   // forward()'s outputs on their way back
    GLuint progMM = 0, progReduce = 0, progNorm = 0, progAdam = 0;
    std::vector<size_t> wOff;          // weights of layer l start here
    std::vector<size_t> aOff;          // activations of layer l (0 = inputs) start here
    std::vector<size_t> gOff;          // their gradients (layers 1..L; gOff[1] = 0)
    size_t scratchSize = 0;
    long long adamSteps = 0;

    // One product C = A B (see MM_BODY), stored per mode (see MM_COMMON).
    struct MM {
        int M = 0, N = 0, K = 0;
        GLuint a = 0, b = 0, c = 0, x = 0;
        size_t aOff = 0, bOff = 0, cOff = 0, xOff = 0;
        int aRs = 0, aCs = 0, bRs = 0, bCs = 0, cRs = 0, cCs = 0, xRs = 0;
        int oneCol = -1, mode = 0;
        bool tanh = false, allowSplit = true;
        float scale = 1.0f;
    };
    // Long sums over few outputs (the first layer: 30000 inputs, a few hundred neurons x agents) are split
    // along k so the GPU has enough workgroups, then added up by MM_REDUCE.
    static int splitsFor(int M, int N, int K){
        int tiles = ((M + 63) / 64) * ((N + 63) / 64);
        int splits = 1;
        while(tiles * splits < 512 && K / (splits * 2) >= 256) splits *= 2;
        return splits;
    }
    void multiply(const MM& p){
        int splits = p.allowSplit ? splitsFor(p.M, p.N, p.K) : 1;
        int splitK = ((p.K + splits - 1) / splits + 15) / 16 * 16;
        splits = (p.K + splitK - 1) / splitK;
        glUseProgram(progMM);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, p.a);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, p.b);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, splits > 1 ? buf[SCRATCH] : p.c);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, p.x);
        setCommon(progMM, p);
        glUniform1i(loc(progMM, "uK"), p.K);
        glUniform1i(loc(progMM, "uAOff"), (GLint)p.aOff); glUniform1i(loc(progMM, "uARs"), p.aRs); glUniform1i(loc(progMM, "uACs"), p.aCs);
        glUniform1i(loc(progMM, "uBOff"), (GLint)p.bOff); glUniform1i(loc(progMM, "uBRs"), p.bRs); glUniform1i(loc(progMM, "uBCs"), p.bCs);
        glUniform1i(loc(progMM, "uOneCol"), p.oneCol);
        glUniform1i(loc(progMM, "uSplitK"), splitK);
        glDispatchCompute((p.M + 63) / 64, (p.N + 63) / 64, splits);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        if(splits > 1){
            glUseProgram(progReduce);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf[SCRATCH]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, p.c);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, p.x);
            setCommon(progReduce, p);
            glUniform1i(loc(progReduce, "uSplits"), splits);
            glDispatchCompute((GLuint)((p.M * p.N + 255) / 256), 1, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        }
    }
    void setCommon(GLuint prog, const MM& p){
        glUniform1i(loc(prog, "uM"), p.M); glUniform1i(loc(prog, "uN"), p.N);
        glUniform1i(loc(prog, "uCOff"), (GLint)p.cOff); glUniform1i(loc(prog, "uCRs"), p.cRs); glUniform1i(loc(prog, "uCCs"), p.cCs);
        glUniform1i(loc(prog, "uXOff"), (GLint)p.xOff); glUniform1i(loc(prog, "uXRs"), p.xRs);
        glUniform1i(loc(prog, "uMode"), p.mode); glUniform1i(loc(prog, "uTanh"), p.tanh ? 1 : 0);
        glUniform1f(loc(prog, "uScale"), p.scale);
    }
    // Uniform locations, looked up once per program and name.
    std::vector<std::pair<std::pair<GLuint, std::string>, GLint>> locs;
    GLint loc(GLuint p, const char* name){
        for(auto& e : locs) if(e.first.first == p && e.first.second == name) return e.second;
        GLint l = glGetUniformLocation(p, name);
        locs.push_back({ { p, name }, l });
        return l;
    }
};

// Turns the network's raw outputs into actions, and gives the policy's part of the output gradient for
// learn() (to be multiplied by how much better than expected the action turned out: the advantage).
// Outputs, in order: nGauss continuous actions (mean = tanh(output), Gaussian exploration of width sigma),
// nBern yes/no actions (probability = sigmoid(output)), then 1 value (the expected discounted reward to come).
struct PolicyHead {
    int   nGauss = 0, nBern = 0;
    float sigma = 0.3f;          // exploration noise of the continuous actions
    float valueWeight = 1.0f;    // how much the value prediction counts against the policy in the shared layers
    float actorWeight = 0.5f;    // scale of the policy's gradient (relative to the value's)

    int outputs() const { return nGauss + nBern + 1; }

    // Samples the actions from raw outputs z: cont[nGauss] in [-1, 1], yes[nBern]; fills grad (outputs()).
    template<class Rng>
    float act(const float* z, Rng& rng, float* cont, bool* yes, float* grad) const {
        std::normal_distribution<float> n01(0.0f, 1.0f);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        for(int k = 0; k < nGauss; ++k){
            float mu = std::tanh(std::clamp(z[k], -15.0f, 15.0f));
            float eps = n01(rng);
            float a = mu + sigma * eps;
            cont[k] = std::clamp(a, -1.0f, 1.0f);
            // d log N(a; mu, sigma) / d z = (a - mu) / sigma^2 * (1 - mu^2)
            grad[k] = actorWeight * eps / sigma * (1 - mu * mu);
        }
        for(int k = 0; k < nBern; ++k){
            float p = 1.0f / (1.0f + std::exp(-std::clamp(z[nGauss + k], -30.0f, 30.0f)));
            yes[k] = u01(rng) < p;
            grad[nGauss + k] = actorWeight * ((yes[k] ? 1.0f : 0.0f) - p);    // d log Bernoulli / d z
        }
        grad[nGauss + nBern] = valueWeight;                                 // d V / d z
        return value(z);
    }
    float value(const float* z) const { return z[nGauss + nBern]; }
};

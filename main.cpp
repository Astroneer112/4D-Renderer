#define GL_GLEXT_PROTOTYPES
#include <SDL2/SDL.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <iostream>
#include <vector>
#include <algorithm>   // std::clamp, std::min
#include <thread>
#include "4DFunctions.h"
#include "stl.h"
#include "body.h"
#include "physics.h"
#include "brain.h"
#include "training.h"
#include <fstream>
#include <sstream>
#include <filesystem>

#ifndef SHADER_DIR
#define SHADER_DIR "."
#endif

int WIDTH = 1440;
int HEIGHT = 1080;
bool FULLSCREEN = false;
std::vector<uint32_t> pixels(WIDTH*HEIGHT, 0xFF000000);
int frame = 0;

// false = normal scene raymarch (old pixel_real), true = space-only view (old pixel_space)
bool SPACE_VIEW = false;


struct Cam { vec4 pos, fwd, up, right, vel; float pitch; };
const float MAX_PITCH = 1.55f;   // ~89 degrees

const char* RECORD_PATH = "recording.bin";
// not const: recalculated in main() if FULLSCREEN changes WIDTH/HEIGHT
size_t PIXEL_BYTES  = (size_t)WIDTH * HEIGHT * sizeof(uint32_t);
size_t RECORD_SIZE  = PIXEL_BYTES + sizeof(Cam);

static bool camStateIsSane(const Cam& c){
    return std::abs(c.fwd.mag()-1) < 1e-3f && std::abs(c.up.mag()-1) < 1e-3f && std::abs(c.right.mag()-1) < 1e-3f
    && std::isfinite(c.pitch) && std::abs(c.pitch) <= MAX_PITCH + 1e-4f;
}

enum mode{LIVE,RECORD,REPLAY,CONTINUE};
mode currentMode = LIVE;

std::ofstream saveFile;
std::ifstream replayFile;

vec4 InitCamPos;
Cam cam = Cam{
    vec4(3, 1, 0, 0),
    vec4(1,0,0,0).normalize(),
    vec4(0,1,0,0).normalize(),
    vec4(0,0,1,0).normalize(),
    vec4(0,0,0,0),
    0.0f
};

// ---- STL models (drawn by sdf_stl in raymarch.frag, up to MAX_STL) ----
// file, origin on the space, offset walked along the space from origin (x, y, z), rotation in degrees
// (X then Y then Z), then optionally: scale, colour, half thickness along the space's normal.
// Relative paths are from the folder you run the program in.
std::vector<StlObject> stlObjects = {
    // { "models/teapot.stl", vec4(3, 1, 0, 0), vec3(2, 0, 0), vec3(0, 0, 0), 0.5f }   // replaced by the body
};

// ---- controls ----
float MOVE_SPEED   = 2.0f;     // world units per second
float MOUSE_SENS   = 0.002f;   // radians per pixel of mouse movement
float ROLL_SPEED   = 1.5f;     // radians per second

void moveCamera(sdf& s, Cam& c){
    float speed = c.vel.mag();
    if(speed < 1e-9f) return;
    vec4 dir = c.vel / speed;
    vec4 prevN = s.spaceNorm(c.pos);
    for(float moved = 0; moved < speed; ){
        sdf_return here = s.space_sdf(c.pos);
        vec4  v = s.feltToPhys(here, dir);
        float f = std::min(speed - moved, 0.01f / v.mag());   // ≤ 0.01 of 4D movement per substep
        moved += f;

        sdf_return throat = s.sdf_wormholes(c.pos);
        bool inTube = s.inArcTube(throat);
        if(inTube){
            // Fix 1: follow the bend exactly, and carry the whole frame (and prevN) with the same rotation
            float ang = s.arcStep(c.pos, dir, throat, here.spaceDensity, f);
            dir     = sdf::rotXW(dir,     ang);
            c.fwd   = sdf::rotXW(c.fwd,   ang);
            c.up    = sdf::rotXW(c.up,    ang);
            c.right = sdf::rotXW(c.right, ang);
            prevN   = sdf::rotXW(prevN,   ang);
        } else {
            c.pos = c.pos + v * f;
        }

        c.pos = s.projectToSpace(c.pos);

        if(!inTube){
            // carry the whole frame (and prevN) around the arc's bend (mouths / density ramp)
            sdf_return there = s.space_sdf(c.pos);
            vec4 t0 = here.densityDir, t1 = there.densityDir;
            if(here.spaceDensity < 1.0f && t0.mag() > 0.0f && t1.mag() > 0.0f){
                if(t0.dot(t1) < 0.0f) t1 = t1 * -1.0f;
                dir     = s.rotAB(dir,     t0, t1);
                c.fwd   = s.rotAB(c.fwd,   t0, t1);
                c.up    = s.rotAB(c.up,    t0, t1);
                c.right = s.rotAB(c.right, t0, t1);
                prevN   = s.rotAB(prevN,   t0, t1);   // so the normal-based step below sees only the leftover change
            }
        }

        vec4 n = s.spaceNorm(c.pos);
        if(inTube && n.mag() > 0.0f){
            // Fix 2: the inner side is shorter, so the path bends toward the outer side.
            // Same rotation for the velocity and the camera frame, so the view turns with the path.
            vec4 t, g; float k;
            s.bendAxis(c.pos, throat, n, t, g, k);
            float angle = dir.dot(t) * k * f;
            dir     = s.bendRotate(dir,     t, g, angle);
            c.fwd   = s.bendRotate(c.fwd,   t, g, angle);
            c.up    = s.bendRotate(c.up,    t, g, angle);
            c.right = s.bendRotate(c.right, t, g, angle);
        }
        if(n.mag() > 0.0f){
            if(prevN.mag() > 0.0f){
                c.fwd = s.rotAB(c.fwd, prevN, n);  c.up = s.rotAB(c.up, prevN, n);
                c.right = s.rotAB(c.right, prevN, n);  dir = s.rotAB(dir, prevN, n);
            }
            prevN = n;
            auto tang = [&](vec4 v){ return v - n * v.dot(n); };
            c.fwd = tang(c.fwd); c.up = tang(c.up); c.right = tang(c.right); dir = tang(dir);
        }
        dir     = dir.normalize();
        c.fwd   = c.fwd.normalize();
        c.up    = (c.up - c.fwd * c.up.dot(c.fwd)).normalize();
        c.right = (c.right - c.fwd * c.right.dot(c.fwd) - c.up * c.right.dot(c.up)).normalize();
    }
    c.vel = dir * speed;
}

static void rotatePlane(vec4& a, vec4& b, float ang){
    float cs = std::cos(ang), sn = std::sin(ang);
    vec4 na = a * cs + b * sn;
    vec4 nb = b * cs - a * sn;
    a = na; b = nb;
}

// Pitch is kept as an angle on top of the camera's body frame instead of being baked into it.
// cam.fwd/up/right is the "level" body frame: only yaw, roll and moveCamera change it.
static vec4 viewFwd(const Cam& c){ return c.fwd * std::cos(c.pitch) + c.up * std::sin(c.pitch); }
static vec4 viewUp (const Cam& c){ return c.up  * std::cos(c.pitch) - c.fwd * std::sin(c.pitch); }

// Mouse look, Q/E roll, then WASD / Space / Shift movement through moveCamera.
void handleInput(sdf& s, Cam& c, float dt, float mouseDX, float mouseDY){
    const Uint8* k = SDL_GetKeyboardState(nullptr);

    rotatePlane(c.fwd, c.right, mouseDX * MOUSE_SENS);    // yaw around the body's up: mouse right -> look right
    c.pitch = std::clamp(c.pitch - mouseDY * MOUSE_SENS, -MAX_PITCH, MAX_PITCH);

    float roll = (k[SDL_SCANCODE_E] ? 1.0f : 0.0f) - (k[SDL_SCANCODE_Q] ? 1.0f : 0.0f);
    if(roll != 0.0f){
        // Roll around the view direction: fold the pitch into the body frame first,
        // so the current view becomes the new "level", then roll it.
        vec4 vf = viewFwd(c), vu = viewUp(c);
        c.fwd = vf; c.up = vu; c.pitch = 0.0f;
        rotatePlane(c.up, c.right, roll * ROLL_SPEED * dt);   // E: top of view tilts right
    }

    // keep the frame orthonormal so rounding errors don't build up
    c.fwd   = c.fwd.normalize();
    c.up    = (c.up - c.fwd * c.up.dot(c.fwd)).normalize();
    c.right = (c.right - c.fwd * c.right.dot(c.fwd) - c.up * c.right.dot(c.up)).normalize();

    float f = (k[SDL_SCANCODE_W] ? 1.0f : 0.0f) - (k[SDL_SCANCODE_S] ? 1.0f : 0.0f);
    float r = (k[SDL_SCANCODE_D] ? 1.0f : 0.0f) - (k[SDL_SCANCODE_A] ? 1.0f : 0.0f);
    float u = (k[SDL_SCANCODE_SPACE] ? 1.0f : 0.0f) - ((k[SDL_SCANCODE_LSHIFT] || k[SDL_SCANCODE_RSHIFT]) ? 1.0f : 0.0f);

    vec4 move = viewFwd(c) * f + c.right * r + viewUp(c) * u;   // fly where you're looking
    float m = move.mag();
    if(m < 1e-6f){
        c.vel = vec4();
        return;
    }
    c.vel = move / m * (MOVE_SPEED * dt);   // moveCamera moves |vel| this frame
    moveCamera(s, c);
}

// ---------------- OpenGL helpers ----------------
static const char* FULLSCREEN_VS = R"(#version 330 core
out vec2 vUV;
void main(){
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);   // (0,0) (2,0) (0,2)
    vUV = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

static const char* REPLAY_FS = R"(#version 330 core
in vec2 vUV;
uniform sampler2D uTex;
out vec4 fragColor;
void main(){
    fragColor = vec4(texture(uTex, vec2(vUV.x, 1.0 - vUV.y)).rgb, 1.0);
}
)";

static std::string loadFile(const std::string& path){
    std::ifstream f(path);
    if(!f){
        std::cout << "Could not open shader file: " << path << std::endl;
        return "";
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static GLuint compileShader(GLenum type, const std::string& src, const char* name){
    GLuint s = glCreateShader(type);
    const char* c = src.c_str();
    glShaderSource(s, 1, &c, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if(!ok){
        GLint len = 0;
        glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
        std::string log(len, '\0');
        glGetShaderInfoLog(s, len, nullptr, &log[0]);
        std::cout << "Shader compile error in " << name << ":\n" << log << std::endl;
        glDeleteShader(s);
        return 0;
    }
    return s;
}

static GLuint linkProgram(GLuint vs, GLuint fs){
    if(!vs || !fs) return 0;
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if(!ok){
        GLint len = 0;
        glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
        std::string log(len, '\0');
        glGetProgramInfoLog(p, len, nullptr, &log[0]);
        std::cout << "Program link error:\n" << log << std::endl;
        glDeleteProgram(p);
        return 0;
    }
    glDetachShader(p, vs);
    glDetachShader(p, fs);
    return p;
}

static void setVec4(GLint loc, const vec4& v){ glUniform4f(loc, v.x, v.y, v.z, v.w); }

int main(int argc, char **argv) {

    auto lastTime = std::chrono::steady_clock::now();
    float deltaTime = 0;
    float totalTime = 0;
    int fpsFrames = 0;
    float fpsTimer = 0;

    // Fast forward (F toggles): the simulation (physics, brain, training) runs as fast as it can, and the
    // user camera moves and is drawn only 30 times a second, still at real-time speed.
    bool fastForward = false;
    const float FF_CAMERA_DT = 1.0f / 30.0f;   // user camera updates per second in fast forward
    const float FF_SIM_STEP  = 1.0f / 60.0f;   // simulated seconds per chunk (physics + brain)
    float ffRenderCost = 0;                    // last frame's time outside the simulation (input, drawing)
    auto ffSimEnd = std::chrono::steady_clock::now();
    double simTime = 0;                        // simulated seconds (the FPS line shows the speed-up)

    if(SDL_Init(SDL_INIT_VIDEO) < 0){
        std::cout << "SDL Failed to Initialize" << std::endl;
        return -1;
    }

    // Ask SDL for an OpenGL 3.3 core context.
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);   // 4.3: compute shaders for the brain (brain.h)
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

    Uint32 windowFlags = SDL_WINDOW_SHOWN | SDL_WINDOW_OPENGL;
    if(FULLSCREEN){
        SDL_DisplayMode dm;
        if(SDL_GetDesktopDisplayMode(0, &dm) == 0){
            WIDTH  = dm.w;
            HEIGHT = dm.h;
            pixels.assign((size_t)WIDTH * HEIGHT, 0xFF000000);
            PIXEL_BYTES = (size_t)WIDTH * HEIGHT * sizeof(uint32_t);
            RECORD_SIZE = PIXEL_BYTES + sizeof(Cam);
            windowFlags |= SDL_WINDOW_FULLSCREEN_DESKTOP;
            std::cout << "Fullscreen: " << WIDTH << "x" << HEIGHT << std::endl;
        } else {
            std::cout << "Couldn't read monitor size (" << SDL_GetError() << "), staying windowed." << std::endl;
        }
    }

    SDL_Window* window = SDL_CreateWindow("Render", SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED, WIDTH, HEIGHT, windowFlags);

    if(!window){
        std::cout << "window could not be created: " << SDL_GetError() << std::endl;
        return -1;
    }

    SDL_GLContext glctx = SDL_GL_CreateContext(window);
    if(!glctx){
        std::cout << "GL context could not be created: " << SDL_GetError() << std::endl;
        return -1;
    }
    SDL_GL_SetSwapInterval(0);   // no vsync, so the frame time printed is the real render time
    std::cout << "GL_RENDERER: " << glGetString(GL_RENDERER) << "\nGL_VERSION: " << glGetString(GL_VERSION) << std::endl;

    // Build shader.
    std::string fragPath = std::string(SHADER_DIR) + "/raymarch.frag";
    GLuint vs        = compileShader(GL_VERTEX_SHADER, FULLSCREEN_VS, "fullscreen.vert");
    GLuint marchFs   = compileShader(GL_FRAGMENT_SHADER, loadFile(fragPath), fragPath.c_str());
    GLuint replayFs  = compileShader(GL_FRAGMENT_SHADER, REPLAY_FS, "replay.frag");
    GLuint marchProg  = linkProgram(vs, marchFs);
    GLuint replayProg = linkProgram(vs, replayFs);
    glDeleteShader(vs); glDeleteShader(marchFs); glDeleteShader(replayFs);
    if(!marchProg || !replayProg){
        std::cout << "Shader setup failed, exiting." << std::endl;
        return -1;
    }

    GLint uCamPos    = glGetUniformLocation(marchProg, "uCamPos");
    GLint uFwd       = glGetUniformLocation(marchProg, "uFwd");
    GLint uRight     = glGetUniformLocation(marchProg, "uRight");
    GLint uUp        = glGetUniformLocation(marchProg, "uUp");
    GLint uRes       = glGetUniformLocation(marchProg, "uRes");
    GLint uSpaceView = glGetUniformLocation(marchProg, "uSpaceView");

    // Core profile requires a bound VAO even though we have no vertex attributes.
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    // Load the STL models and build their BVHs, then hand them to the raymarch shader
    // (triangles on texture unit 1, BVH nodes on unit 2).
    // Relative model paths: try the folder the program runs in, then the project folder (like raymarch.frag),
    // so "models/teapot.stl" works when the IDE runs the program from build/.
    for(StlObject& o : stlObjects){
        std::string inProject = std::string(SHADER_DIR) + "/" + o.file;
        if(!std::filesystem::exists(o.file) && std::filesystem::path(o.file).is_relative() && std::filesystem::exists(inProject))
            o.file = inProject;
    }
    sdf placementSpace;
    StlScene stlScene = stlSetup(stlObjects, placementSpace);
    glUseProgram(marchProg);
    stlUpload(stlScene, marchProg, 1);

    // The body (body.h): where the teapot was, standing on the floor (offset y -1 from the origin's y = 1),
    // turned -90 degrees about Y so it faces the start camera. Its joints start relaxed, so it collapses;
    // tense them with body.set_joint_relaxed(...) and pose it with body.move_joint(...).
    const vec4 BODY_ORIGIN(3, 1, 0, 0);
    const vec3 BODY_OFFSET(2, -1, 0), BODY_ROT(0, -90, 0);
    Body body(placementSpace, BODY_ORIGIN, BODY_OFFSET, BODY_ROT);

    // Gravity and collision (physics.h): any Object added here with gravity / collision on takes part.
    PhysicsWorld physics(placementSpace);
    body.gravity   = true;
    body.collision = true;
    physics.add(body);

    // Training (training.h): this body plus TRAINING_BODIES - 1 copies (all in the same place: spacing 0),
    // simulated together on the GPU (physics.comp), all drawn, all controlled by one neural network (brain.h)
    // that sees through each body's 50x50 head camera (which shows only its own body), feels touch and
    // joint angles, moves and relaxes the joints, and learns to move forward. Its weights are kept in brain.bin.
    const int TRAINING_BODIES = 256;
    Training training(body, physics, placementSpace, marchProg, std::string(SHADER_DIR) + "/brain.bin",
                      TRAINING_BODIES, BODY_ORIGIN, BODY_OFFSET, BODY_ROT, 0.0f,
                      std::string(SHADER_DIR) + "/physics.comp");
    Brain& brain = training.brain();

    // Texture used to display recorded frames in REPLAY mode.
    GLuint replayTex;
    glGenTextures(1, &replayTex);
    glBindTexture(GL_TEXTURE_2D, replayTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, WIDTH, HEIGHT, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, nullptr);

    glViewport(0, 0, WIDTH, HEIGHT);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

    bool quit = false;
    SDL_Event e;

    sdf scene1 = sdf();
    std::vector<uint32_t> rowTmp(WIDTH);

    if (currentMode == RECORD) {
        saveFile.open(RECORD_PATH, std::ios::out | std::ios::binary | std::ios::trunc);
    }
    else if(currentMode == CONTINUE){
        uintmax_t fullRecords = 0;
        std::ifstream scanFile(RECORD_PATH, std::ios::binary | std::ios::ate);
        if (scanFile.is_open()) {
            uintmax_t fileSize = static_cast<uintmax_t>(scanFile.tellg());
            fullRecords = fileSize / RECORD_SIZE;

            if (fileSize % RECORD_SIZE != 0) {
                std::cout << "Dropping incomplete frame from end of file." << std::endl;
            }

            if (fullRecords > 0) {
                scanFile.seekg(static_cast<std::streamoff>((fullRecords - 1) * RECORD_SIZE + PIXEL_BYTES), std::ios::beg);
                Cam saved;
                scanFile.read(reinterpret_cast<char*>(&saved), sizeof(Cam));
                if (scanFile && camStateIsSane(saved)) {
                    cam = saved;
                } else {
                    std::cout << "Last record isn't a valid camera state (old format?) - starting fresh." << std::endl;
                    fullRecords = 0;
                }
            }
        } else {
            std::cout << "No existing recording file found. Creating new session." << std::endl;
        }

        { std::ofstream touch(RECORD_PATH, std::ios::binary | std::ios::app); }

        saveFile.open(RECORD_PATH, std::ios::in | std::ios::out | std::ios::binary);
        saveFile.seekp(static_cast<std::streamoff>(fullRecords * RECORD_SIZE), std::ios::beg);
    }
    else if (currentMode == REPLAY) {
        replayFile.open(RECORD_PATH, std::ios::in | std::ios::binary);
        if (!replayFile.is_open()) {
            std::cout << "Failed to open recording.txt" << std::endl;
            currentMode = LIVE;
        }
    }

    // Capture the mouse. Esc releases it.
    bool mouseCaptured = (currentMode != REPLAY);
    SDL_SetRelativeMouseMode(mouseCaptured ? SDL_TRUE : SDL_FALSE);

    while(!quit){
        float mouseDX = 0, mouseDY = 0;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) quit = true;
            else if (e.type == SDL_KEYDOWN && e.key.keysym.scancode == SDL_SCANCODE_P) quit = true;
            else if (e.type == SDL_KEYDOWN && e.key.keysym.scancode == SDL_SCANCODE_G && !e.key.repeat) {
                brain.reset_weights();   // forget all training (the old weights are kept in brain.bin.bak)
            }
            else if (e.type == SDL_KEYDOWN && e.key.keysym.scancode == SDL_SCANCODE_F && !e.key.repeat) {
                fastForward = !fastForward;
                std::cout << "Fast forward " << (fastForward ? "on" : "off") << std::endl;
            }
            else if (e.type == SDL_KEYDOWN && e.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
                mouseCaptured = false;
                SDL_SetRelativeMouseMode(SDL_FALSE);
            }
            else if (e.type == SDL_MOUSEBUTTONDOWN && !mouseCaptured && currentMode != REPLAY) {
                mouseCaptured = true;
                SDL_SetRelativeMouseMode(SDL_TRUE);
            }
            else if (e.type == SDL_MOUSEMOTION && mouseCaptured) {
                mouseDX += e.motion.xrel;
                mouseDY += e.motion.yrel;
            }
        }
        auto currentTime = std::chrono::steady_clock::now();
        deltaTime = std::chrono::duration<float>(currentTime - lastTime).count();
        totalTime += deltaTime;
        lastTime = currentTime;
        frame+=1;

        // FPS counter prints once per second
        fpsFrames += 1;
        fpsTimer += deltaTime;
        static double simTimeAtFps = 0;
        if(fpsTimer >= 1.0f){
            if(fastForward) std::cout << "Fast forward: " << (simTime - simTimeAtFps) / fpsTimer << "x real time  ";
            simTimeAtFps = simTime;
            std::cout << "FPS: " << (fpsFrames / fpsTimer)
                      << "  (" << (fpsTimer / fpsFrames) * 1000.0f << " ms/frame)"
                      << "  pos (" << cam.pos.x << ", " << cam.pos.y << ", " << cam.pos.z << ", " << cam.pos.w << ")"
                      << std::endl;
            fpsFrames = 0;
            fpsTimer = 0.0f;
        }


        if (currentMode == REPLAY) {
            Cam skipcam;
            if (replayFile.read(reinterpret_cast<char*>(pixels.data()), PIXEL_BYTES) &&
                replayFile.read(reinterpret_cast<char*>(&skipcam), sizeof(skipcam))) {
            } else {
                std::cout << "Replay finished, looping" << std::endl;
                replayFile.clear();
                replayFile.seekg(0, std::ios::beg);
            }

            while(deltaTime < 0.05f){
                auto currentTime = std::chrono::steady_clock::now();
                deltaTime = std::chrono::duration<float>(currentTime - lastTime).count();
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }

            glUseProgram(replayProg);
            glBindTexture(GL_TEXTURE_2D, replayTex);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, WIDTH, HEIGHT, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, pixels.data());
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        else {
            // camera physics stays on the CPU (one call per frame); clamp dt so a slow frame can't teleport you
            handleInput(scene1, cam, std::min(deltaTime, 0.1f), mouseDX, mouseDY);

            if(fastForward){
                // Simulate in fixed chunks until this camera frame is due (30 per second, leaving time to draw).
                ffRenderCost = std::min(std::chrono::duration<float>(currentTime - ffSimEnd).count(), FF_CAMERA_DT);
                auto due = currentTime + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                               std::chrono::duration<float>(std::max(FF_CAMERA_DT - ffRenderCost, 0.0f)));
                glUseProgram(marchProg);
                do {
                    training.step(FF_SIM_STEP);           // every body's physics (in parallel), then the brain
                    simTime += FF_SIM_STEP;
                } while(std::chrono::steady_clock::now() < due);
                ffSimEnd = std::chrono::steady_clock::now();
            } else {
                training.step(std::min(deltaTime, 0.1f));   // every body's physics, then the brain (every 0.05 s)
                simTime += std::min(deltaTime, 0.1f);
            }

            //std::cout << "(" << cam.pos.x << ", " << cam.pos.y << ", " << cam.pos.z << ", " << cam.pos.w << ")" << std::endl;

            // Hand the camera to the GPU and run raymarch.frag once per pixel.
            glUseProgram(marchProg);
            training.draw();                              // uploads the bodies that moved
            setVec4(uCamPos, cam.pos);
            setVec4(uFwd,    viewFwd(cam));
            setVec4(uRight,  cam.right);
            setVec4(uUp,     viewUp(cam));
            glUniform2f(uRes, (float)WIDTH, (float)HEIGHT);
            glUniform1i(uSpaceView, SPACE_VIEW ? 1 : 0);
            glDrawArrays(GL_TRIANGLES, 0, 3);

            if (currentMode == RECORD || currentMode == CONTINUE) {
                // Read the frame back as ARGB8888 and flip it so row 0 is the top.
                glReadPixels(0, 0, WIDTH, HEIGHT, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, pixels.data());
                for(int y = 0; y < HEIGHT / 2; ++y){
                    uint32_t* a = &pixels[y * WIDTH];
                    uint32_t* b = &pixels[(HEIGHT - 1 - y) * WIDTH];
                    std::copy(a, a + WIDTH, rowTmp.begin());
                    std::copy(b, b + WIDTH, a);
                    std::copy(rowTmp.begin(), rowTmp.end(), b);
                }
                saveFile.write(reinterpret_cast<const char*>(pixels.data()), PIXEL_BYTES);
                saveFile.write(reinterpret_cast<const char*>(&cam), sizeof(Cam));
                saveFile.flush();
            }
        }

        SDL_GL_SwapWindow(window);
        // wait for the GPU so the printed frame time is the real render time; in fast forward, don't: the
        // simulation carries on on the CPU while the GPU draws (the brain's GPU work queues behind it)
        if(fastForward) glFlush(); else glFinish();
    }

    brain.save();
    training.release();
    glDeleteTextures(1, &replayTex);
    stlFree(stlScene);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(marchProg);
    glDeleteProgram(replayProg);
    SDL_GL_DeleteContext(glctx);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}

#pragma once
// A blocky body drawn by sdf_body() in raymarch.frag (see BodyRenderer at the end) (boxes, not STL meshes): a ragdoll of 14 rigid parts
// joined at 13 joints. An Object (object.h), so physics.h gives it gravity and collisions.
//
// 14 boxes: torso, cube head, and per side an upper arm, forearm, cube hand, thigh, calf and cube foot.
// 1 unit tall from the soles to the top of the head, starting in a T pose.
//
// Body (model) space: y up, z forward (the way the body faces), x toward the body's left.
// The Object's position and rotation are a reference frame on the space that the parts are simulated in
// (it starts at the soles, centred between the feet); it follows the body around (endStep re-centres it).
//
// Joints: each joint swings the part below it as a 2-axis "joystick": its swing (x, y) in degrees from the
// T pose, where
//   x = how far the part's far end has swung toward the joint's X direction,
//   y = how far it has swung toward the joint's Y direction
// (both perpendicular to the part's rest direction, listed in setupJoints()). The part turns by |(x, y)|
// degrees toward that combined direction. Parts can't twist around their own length.
// Each joint keeps x and y within its own limits; a limit of [0, 0] locks that axis (elbows and knees
// only bend one way).
//
// Physics (the step phases beginStep ... endStep, run by physics.h): every part is its own rigid body with mass (by volume), velocity and spin. Each step
// the solver enforces, together and repeatedly until they agree:
//   - the joints: each child part's pivot stays on its parent's, no twist, swing within the limits
//   - resistance: a tensed joint pulls toward its target like a damped spring
//   - contacts: part corners can't go into the floor; friction resists sliding
//   - self-collision: parts can't pass through each other, except a part and the part it is jointed to
//     (they overlap at the joint); points along each box's edges are kept out of the other boxes
// Forces go through the joints both ways (a hand on the floor holds up the arm, the arm holds up the
// torso), so momentum is conserved: nothing moves sideways without something pushing it.
//
// Resistance: move_joint(joint, direction, degrees) moves the joint's *target* by `degrees` along the 2D
// `direction` (normalised first, clamped to the limits). A tensed joint turns toward its target as a
// damped spring: stiffness (1/s^2) is how hard it pulls back (its natural frequency is sqrt(stiffness)
// radians per second), damping (1/s) how much it resists turning. Critically damped (no overshoot) when
// damping = 2 * sqrt(stiffness). Set them per joint with set_joint_resistance().
//
// Relaxed: a relaxed joint has no resistance - no spring, only RELAXED_DAMPING (a little joint friction so
// a limb doesn't swing forever). It flops under gravity and collisions, within its limits. Every joint
// starts relaxed. set_joint_relaxed(joint, false) tenses it again: its target becomes the angle it is at,
// so it holds there until move_joint moves the target. move_joint works while relaxed too, but the target
// only matters once the joint is tensed.
//
// Shoving: setting body.velocity (4D) or body.angularVelocity (local axes, about the centre of mass) adds
// that motion to every part on the next physics step (then they're cleared again).
//
// Placement in 4D: an origin on the space, a 3D offset walked along the space to the body's base point
// (between the soles), then the body's axes follow the space there, turned by rot, with a thickness
// along the space's normal. The parts are simulated in that flat frame, which is accurate while the body
// is small compared with the layer radius (10), like the rendering.

#ifndef GL_GLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#endif
#include <GL/gl.h>
#include <GL/glext.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <vector>
#include "4DFunctions.h"
#include "object.h"
#include "physics.h"

const int MAX_BODY_PARTS  = 16;  // per body; must match MAX_BODY_PARTS in raymarch.frag
const int MAX_BODY_GROUPS = 8;   // per body; must match MAX_BODY_GROUPS in raymarch.frag

class Body : public Object {
    friend class GpuBodyPhysics;           // (gpu_physics.h simulates bodies on the GPU)
public:
    // Parts. Every part after the torso hangs off the joint with index (part - 1).
    enum Part  { TORSO, HEAD, L_ARM, L_FOREARM, L_HAND, R_ARM, R_FOREARM, R_HAND,
                 L_THIGH, L_CALF, L_FOOT, R_THIGH, R_CALF, R_FOOT, PART_COUNT };
    enum Joint { NECK, L_SHOULDER, L_ELBOW, L_WRIST, R_SHOULDER, R_ELBOW, R_WRIST,
                 L_HIP, L_KNEE, L_ANKLE, R_HIP, R_KNEE, R_ANKLE, JOINT_COUNT };

    // Placement: origin on the space, offset walked along it to the base point, rotation in degrees
    // (X, then Y, then Z) applied to the body's axes, half thickness along the space's normal.
    Body(::sdf& space, vec4 origin, vec3 offset, vec3 rotDeg, float halfThickness = 0.25f){
        this->halfThickness = halfThickness;
        setupParts();
        setupJoints();
        setupSamples();
        totalVolume = 0;
        for(int i = 0; i < PART_COUNT; ++i){ vec3 h = parts[i].half; totalVolume += 8 * h.x * h.y * h.z; }
        place(space, origin, offset, rotDeg);
        for(int i = 0; i < PART_COUNT; ++i){ st[i].x = parts[i].center; st[i].R = Mat3::identity(); st[i].v = st[i].w = vec3(0, 0, 0); }
        forgetInertia();
        comRest = centreOfMass();
        std::cout << "Body: base (" << position.x << ", " << position.y << ", " << position.z << ", " << position.w << ")" << std::endl;
    }

    // Moves `joint`'s target by `degrees` along the 2D `direction` (x, y) of its swing, clamped to its
    // limits; a tensed joint then turns toward it. Returns false for a bad joint index or a zero direction.
    bool move_joint(int joint, vec2 direction, float degrees){
        if(joint < 0 || joint >= JOINT_COUNT) return false;
        float m = direction.mag();
        if(m < 1e-9f) return false;
        JointInfo& j = joints[joint];
        if(!j.relaxed) wake();
        j.targetX = std::clamp(j.targetX + direction.x / m * degrees, j.minX, j.maxX);
        j.targetY = std::clamp(j.targetY + direction.y / m * degrees, j.minY, j.maxY);
        return true;
    }

    // Current swing of a joint in degrees (x, y), and the target it is turning toward.
    vec2 joint_swing(int joint) const {
        if(joint < 0 || joint >= JOINT_COUNT) return vec2();
        float x, y, tw;
        jointCoords(joint, st[parts[joint + 1].parent].R, st[joint + 1].R, x, y, tw);
        return vec2(x, y);
    }
    // A joint's limits in degrees: (min x, max x, min y, max y).
    vec4 joint_limits(int joint) const {
        if(joint < 0 || joint >= JOINT_COUNT) return vec4(0, 0, 0, 0);
        const JointInfo& j = joints[joint];
        return vec4(j.minX, j.maxX, j.minY, j.maxY);
    }
    vec2 joint_target(int joint) const {
        if(joint < 0 || joint >= JOINT_COUNT) return vec2();
        return vec2(joints[joint].targetX, joints[joint].targetY);
    }

    // How a tensed joint moves toward its target (see Resistance above), and optionally how strong it is.
    bool set_joint_resistance(int joint, float stiffness, float damping, float strength = -1){
        if(joint < 0 || joint >= JOINT_COUNT) return false;
        joints[joint].stiffness = std::max(stiffness, 0.0f);
        joints[joint].damping   = std::max(damping, 0.0f);
        if(strength >= 0) joints[joint].strength = strength;
        return true;
    }

    // Relaxed joints have no resistance (see Relaxed above). Tensing a joint makes it hold its current angle.
    bool set_joint_relaxed(int joint, bool relaxed){
        if(joint < 0 || joint >= JOINT_COUNT) return false;
        JointInfo& j = joints[joint];
        if(j.relaxed && !relaxed){
            vec2 s = joint_swing(joint);
            j.targetX = j.servoX = s.x; j.targetY = j.servoY = s.y; j.servoVX = j.servoVY = 0;
        }
        if(j.relaxed != relaxed) wake();
        j.relaxed = relaxed;
        return true;
    }
    void set_all_relaxed(bool relaxed){ for(int j = 0; j < JOINT_COUNT; ++j) set_joint_relaxed(j, relaxed); }
    bool joint_relaxed(int joint) const { return joint >= 0 && joint < JOINT_COUNT && joints[joint].relaxed; }

    // Targets back to the T pose. instant = true also puts the parts back in the T pose (around the torso,
    // keeping its place and turn) and stops them.
    void reset_pose(bool instant = false){
        wake();
        for(JointInfo& j : joints) j.targetX = j.targetY = 0;
        if(!instant) return;
        PartState torso = st[TORSO];
        for(int i = 0; i < PART_COUNT; ++i){
            st[i].x = torso.x + torso.R * (parts[i].center - parts[TORSO].center);
            st[i].R = torso.R;
            forgetInertia(i);
            st[i].v = st[i].w = vec3(0, 0, 0);
        }
        dirty = true;
    }

    // ---- Object overrides ----

    float sdf(vec4 p) const override {
        vec4 l = toLocal(p);
        float best = 1e9f;
        for(int i = 0; i < PART_COUNT; ++i) best = std::min(best, boxDistance(i, vec3(l.x, l.y, l.z)));
        return extrude(best, l.w);
    }

    // The 8 corners of every box: point idx is corner idx % 8 of part idx / 8.
    void contactPoints(std::vector<vec4>& out) const override {
        out.clear();
        for(int idx = 0; idx < PART_COUNT * 8; ++idx) out.push_back(toWorld(cornerOf(idx)));
    }

    void massProperties(vec3& com, Mat3& invInertia) const override {
        com = centreOfMass();
        Mat3 I{};
        for(int i = 0; i < PART_COUNT; ++i){
            float m = partMass(i);
            vec3 d = st[i].x - com;
            Mat3 rotated = st[i].R * boxInertia(i) * st[i].R.transpose();
            float dd = dot3(d, d), dv[3] = { d.x, d.y, d.z };
            for(int a = 0; a < 3; ++a) for(int b = 0; b < 3; ++b)
                I.m[a][b] += rotated.m[a][b] + m * ((a == b ? dd : 0.0f) - dv[a] * dv[b]);   // parallel axis
        }
        invInertia = I.inverse();
    }

    // Contacts push the part they touch (pointIndex / 8, or the nearest part for other points).
    vec4 velocityAt(vec4 p, int pointIndex) const override {
        int i = partAt(p, pointIndex);
        return toWorldDir(st[i].v + cross3(st[i].w, local3(p) - st[i].x));
    }
    float invMassAt(vec4 p, int pointIndex, vec4 d) const override {
        if(fixed) return 0;
        int i = partAt(p, pointIndex);
        vec3 rn = cross3(local3(p) - st[i].x, dirToLocal(d));
        return 1.0f / partMass(i) + dot3(rn, invInertia(i) * rn);
    }
    void impulseAt(vec4 p, int pointIndex, vec4 P) override {
        if(fixed) return;
        int i = partAt(p, pointIndex);
        applyImpulse(i, local3(p) - st[i].x, dirToLocal(P));
    }
    void pushAt(vec4 p, int pointIndex, vec4 d, float amount) override {
        if(fixed) return;
        int i = partAt(p, pointIndex);
        vec3 r = local3(p) - st[i].x, dl = dirToLocal(d);
        vec3 rn = cross3(r, dl);
        Mat3 iI = invInertia(i);
        float k = 1.0f / partMass(i) + dot3(rn, iI * rn);
        if(k <= 0) return;
        float l = amount / k;
        movePart(i, dl * (l / partMass(i)), iI * rn * l);
    }

    void stopMotion() override {
        Object::stopMotion();
        for(PartState& s : st) s.v = s.w = vec3(0, 0, 0);
    }

    // ---- physics step phases (physics.h) ----
    void beginStep(::sdf& space, vec4 gravityWorld, float h) override {
        (void)space;
        takeShove();
        if(gravity){
            vec3 g = dirToLocal(gravityWorld);
            for(PartState& s : st) s.v = s.v + g * h;
        }
        for(int j = 0; j < JOINT_COUNT; ++j) prepareJoint(j, h, rows[j]);
        findSelfContacts(h);
    }
    // One solver pass over the joints; the order alternates so neither side is always solved first.
    void solveStep(int pass, float h) override {
        if(pass % 2 == 0) for(int j = 0; j < JOINT_COUNT; ++j) solveJoint(j, h, rows[j]);
        else              for(int j = JOINT_COUNT - 1; j >= 0; --j) solveJoint(j, h, rows[j]);
        solveSelfContacts(pass, h);
    }
    void integrate(::sdf& space, float h) override {
        (void)space;
        forgetInertia();                             // the parts turn
        for(PartState& s : st){
            s.x = s.x + s.v * h;
            s.R = Mat3::axisAngle(s.w * h) * s.R;
            s.R.orthonormalize();
        }
        dirty = true;
    }
    void positionStep() override {
        pushSelfApart();
        for(int j = 0; j < JOINT_COUNT; ++j){ fixJointPosition(j); fixJointAngles(j); }
    }
    void endStep(::sdf& space) override { recentre(space); }

    // ---- data for the shader ----
    // Fills, per part: 4D centre, 4x4 rows (box x, y, z axes in 4D, then the space's normal),
    // half sizes (xyz, then the half thickness along the normal), colour and painted face.
    void shaderData(float* center, float* axes, float* half, float* color, float* paintFace) const {
        for(int i = 0; i < PART_COUNT; ++i){
            const PartInfo& p = parts[i];
            vec4 c4 = toWorld(st[i].x);
            center[i*4+0] = c4.x; center[i*4+1] = c4.y; center[i*4+2] = c4.z; center[i*4+3] = c4.w;
            for(int k = 0; k < 3; ++k){
                // box axis k in 4D: column k of the part's rotation, written with the body's 4D axes
                vec4 a = toWorldDir(vec3(st[i].R.m[0][k], st[i].R.m[1][k], st[i].R.m[2][k]));
                float* row = &axes[i*16 + k*4]; row[0] = a.x; row[1] = a.y; row[2] = a.z; row[3] = a.w;
            }
            float* row = &axes[i*16 + 12]; row[0] = normal.x; row[1] = normal.y; row[2] = normal.z; row[3] = normal.w;
            half[i*4+0] = p.half.x; half[i*4+1] = p.half.y; half[i*4+2] = p.half.z; half[i*4+3] = halfThickness;
            color[i*3+0] = p.color.x; color[i*3+1] = p.color.y; color[i*3+2] = p.color.z;
            paintFace[i*3+0] = paint[i].x; paintFace[i*3+1] = paint[i].y; paintFace[i*3+2] = paint[i].z;
        }
    }

private:
    struct PartInfo {
        int  parent;      // -1 for the torso
        vec3 pivot;       // the joint this part turns about, body space, T pose
        vec3 center;      // box centre, body space, T pose
        vec3 half;        // half sizes along the part's own axes (body x, y, z in the T pose)
        vec3 color;
    };

    struct JointInfo {
        vec3  rest;       // direction from the joint along the part, T pose
        vec3  dirX, dirY; // the swing's X and Y directions (perpendicular to rest)
        float minX, maxX, minY, maxY;   // limits in degrees
        float targetX = 0, targetY = 0; // where move_joint wants it
        float stiffness = 3000.0f;      // 1/s^2
        float damping   = 110.0f;       // 1/s
        float strength  = 10.0f;        // most torque its muscle can give (mass * units^2 / s^2)
        bool  relaxed   = true;         // no resistance (see Relaxed at the top)
        float servoX = 0, servoY = 0, servoVX = 0, servoVY = 0;   // where the muscle is taking it, and how fast
    };

    // A part's motion, in the Object's local frame.
    struct PartState {
        vec3 x;           // centre
        Mat3 R;           // rotation from the T pose
        vec3 v, w;        // velocity, angular velocity
    };

    // Per joint, per step: what the velocity passes need.
    struct JointRows {
        int   p = -1, c = -1;       // parent and child part
        vec3  rp, rc;               // pivot relative to each part's centre
        Mat3  invK;                 // pivot constraint
        vec3  pivotError;           // child pivot - parent pivot (for a little drift correction)
        vec3  axis[3];              // relative angular velocity directions that change x, y (deg) and twist (rad)
        float mass[3];              // effective mass along each
        float value[3];             // x, y (degrees), twist (radians)
        vec3  pivotAcc;             // impulses so far: pivot,
        float twistAcc = 0;         // twist,
        float lockAcc[2] = { 0, 0 };     // locked axes
        float acc[3] = { 0, 0, 0 }; // muscle impulses so far
        float maxAcc[3] = { 0, 0, 0 };   // most muscle impulse this step (strength)
        float rate[3] = { 0, 0, 0 };     // muscle's wanted rate of change of x, y (degrees per second)
        float lim[3] = { 0, 0, 0 }; // limit impulses so far
    };

    static constexpr float RELAXED_DAMPING = 1.0f;   // 1/s: a relaxed joint's only resistance
    static constexpr float BAUMGARTE = 0.2f;         // fraction of a joint's error fixed per step by velocity

    float     totalVolume = 1;
    vec3      comRest;                 // centre of mass in the T pose (where recentre() keeps it)
    PartInfo  parts[PART_COUNT];
    vec3      paint[PART_COUNT];       // face painted white per part (see setupParts)
    JointInfo joints[JOINT_COUNT];
    PartState st[PART_COUNT];
    JointRows rows[JOINT_COUNT];       // this step's joint data (beginStep)

    // ---- self-collision ----
    // A point of part a (on its box's edges) touching or inside part b's box, this step.
    struct SelfContact {
        int   a, b;
        vec3  s;                    // the point, in part a's own box coordinates
        vec3  ra, rb;               // the point relative to each part's centre
        vec3  n, t1, t2;            // normal (out of b, toward a) and the two friction directions
        float gap;                  // distance outside b (negative: inside)
        float mass, massT1, massT2; // effective masses along n, t1, t2
        float ln = 0, lt1 = 0, lt2 = 0;   // impulses so far
    };
    static constexpr float SELF_FRICTION = 0.3f;
    static constexpr float SELF_SKIN = 0.004f;        // points this close count as touching
    std::vector<vec3> samples[PART_COUNT];            // per part: corners and points along the edges
    float sampleRadius[PART_COUNT];                   // per part: centre to the farthest corner
    std::vector<SelfContact> selfContacts;

    bool jointed(int a, int b) const { return parts[a].parent == b || parts[b].parent == a; }

    // Corners plus points along every edge, at most 0.025 apart (so a thin part crossing another part's
    // middle still has a point inside it).
    void setupSamples(){
        for(int i = 0; i < PART_COUNT; ++i){
            vec3 h = parts[i].half;
            std::vector<vec3>& out = samples[i];
            out.clear();
            float hv[3] = { h.x, h.y, h.z };
            for(int axis = 0; axis < 3; ++axis){
                int n = std::max(1, (int)std::ceil(2 * hv[axis] / 0.025f));
                int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
                for(int c = 0; c < 4; ++c)
                    for(int k = (axis == 0 ? 0 : 1); k <= (axis == 0 ? n : n - 1); ++k){   // corners only once (axis 0)
                        float v[3];
                        v[axis] = -hv[axis] + 2 * hv[axis] * k / n;
                        v[a1] = (c & 1 ? 1 : -1) * hv[a1];
                        v[a2] = (c & 2 ? 1 : -1) * hv[a2];
                        out.push_back(vec3(v[0], v[1], v[2]));
                    }
            }
            sampleRadius[i] = std::sqrt(dot3(h, h));
        }
    }

    // Outward direction of part b's box at q (body frame).
    vec3 boxNormal(int b, vec3 q) const {
        vec3 l = st[b].R.transposeMul(q - st[b].x), h = parts[b].half;
        float d[3] = { std::abs(l.x) - h.x, std::abs(l.y) - h.y, std::abs(l.z) - h.z };
        float sg[3] = { l.x < 0 ? -1.0f : 1.0f, l.y < 0 ? -1.0f : 1.0f, l.z < 0 ? -1.0f : 1.0f };
        vec3 nl;
        if(d[0] > 0 || d[1] > 0 || d[2] > 0){               // outside: toward the point from the box's nearest point
            nl = vec3(std::max(d[0], 0.0f) * sg[0], std::max(d[1], 0.0f) * sg[1], std::max(d[2], 0.0f) * sg[2]);
        } else {                                             // inside: out through the nearest face
            int k = d[0] > d[1] ? (d[0] > d[2] ? 0 : 2) : (d[1] > d[2] ? 1 : 2);
            nl = vec3(k == 0 ? sg[0] : 0, k == 1 ? sg[1] : 0, k == 2 ? sg[2] : 0);
        }
        float m = std::sqrt(dot3(nl, nl));
        return st[b].R * (m > 1e-9f ? nl * (1.0f / m) : vec3(0, 1, 0));
    }

    float pointMass(int i, vec3 r, vec3 d) const {
        vec3 rd = cross3(r, d);
        return 1.0f / partMass(i) + dot3(rd, invInertia(i) * rd);
    }

    void findSelfContacts(float h){
        (void)h;
        selfContacts.clear();
        for(int a = 0; a < PART_COUNT; ++a)
            for(int b = 0; b < PART_COUNT; ++b){
                if(a == b || jointed(a, b)) continue;
                // quick test: part a's bounding sphere against part b's box (grown by the skin)
                vec3 q = st[b].R.transposeMul(st[a].x - st[b].x), hb = parts[b].half;
                float reach = sampleRadius[a] + SELF_SKIN;
                if(std::abs(q.x) > hb.x + reach || std::abs(q.y) > hb.y + reach || std::abs(q.z) > hb.z + reach) continue;
                for(const vec3& sp : samples[a]){
                    vec3 p = st[a].x + st[a].R * sp;
                    float gap = boxDistance(b, p);
                    if(gap >= SELF_SKIN) continue;
                    SelfContact c;
                    c.a = a; c.b = b; c.s = sp; c.gap = gap;
                    c.ra = p - st[a].x; c.rb = p - st[b].x;
                    c.n = boxNormal(b, p);
                    vec3 t = std::abs(c.n.x) < 0.9f ? vec3(1, 0, 0) : vec3(0, 1, 0);
                    c.t1 = cross3(c.n, t); c.t1 = c.t1 * (1.0f / std::sqrt(dot3(c.t1, c.t1)));
                    c.t2 = cross3(c.n, c.t1);
                    auto em = [&](vec3 dir){ float k = pointMass(a, c.ra, dir) + pointMass(b, c.rb, dir); return k > 0 ? 1.0f / k : 0.0f; };
                    c.mass = em(c.n); c.massT1 = em(c.t1); c.massT2 = em(c.t2);
                    selfContacts.push_back(c);
                }
            }
    }

    vec3 relVelocity(const SelfContact& c) const {
        return (st[c.a].v + cross3(st[c.a].w, c.ra)) - (st[c.b].v + cross3(st[c.b].w, c.rb));
    }
    void selfImpulse(const SelfContact& c, vec3 P){
        applyImpulse(c.a, c.ra, P);
        applyImpulse(c.b, c.rb, P * -1.0f);
    }

    // Parts may close a gap they have this step, but not move into each other (any overlap is pushed out
    // by pushSelfApart); friction up to SELF_FRICTION times the push.
    void solveSelfContacts(int pass, float h){
        int n = (int)selfContacts.size();
        for(int k = 0; k < n; ++k){
            SelfContact& c = selfContacts[pass % 2 == 0 ? k : n - 1 - k];
            vec3 v = relVelocity(c);
            float allowed = c.gap > 0 ? -c.gap / h : 0.0f;
            float l = c.mass * (allowed - dot3(v, c.n));
            float old = c.ln; c.ln = std::max(old + l, 0.0f);
            selfImpulse(c, c.n * (c.ln - old));

            v = relVelocity(c);
            float lim = SELF_FRICTION * c.ln;
            float o1 = c.lt1; c.lt1 = std::clamp(o1 - c.massT1 * dot3(v, c.t1), -lim, lim);
            float o2 = c.lt2; c.lt2 = std::clamp(o2 - c.massT2 * dot3(v, c.t2), -lim, lim);
            selfImpulse(c, c.t1 * (c.lt1 - o1) + c.t2 * (c.lt2 - o2));
        }
    }

    // After the move: points still inside another part are pushed out (both parts, by their masses).
    void pushSelfApart(){
        for(const SelfContact& c : selfContacts){
            vec3 p = st[c.a].x + st[c.a].R * c.s;
            float gap = boxDistance(c.b, p);
            if(gap >= 0) continue;
            vec3 n = boxNormal(c.b, p), ra = p - st[c.a].x, rb = p - st[c.b].x;
            float k = pointMass(c.a, ra, n) + pointMass(c.b, rb, n);
            if(k <= 0) continue;
            float l = -gap * 0.8f / k;
            movePart(c.a, n * (l / partMass(c.a)), invInertia(c.a) * cross3(ra, n) * l);
            movePart(c.b, n * (-l / partMass(c.b)), invInertia(c.b) * cross3(rb, n) * -l);
        }
    }

    // ---- parts ----
    float partMass(int i) const { vec3 h = parts[i].half; return 8 * h.x * h.y * h.z / totalVolume * mass; }
    Mat3 boxInertia(int i) const {
        float m = partMass(i); vec3 h = parts[i].half;
        Mat3 I{};
        I.m[0][0] = m / 3 * (h.y*h.y + h.z*h.z); I.m[1][1] = m / 3 * (h.x*h.x + h.z*h.z); I.m[2][2] = m / 3 * (h.x*h.x + h.y*h.y);
        return I;
    }
    // Inverse inertia in the body frame. Kept until the part turns (or its mass changes): turning goes
    // through movePart / integrate / reset_pose, which call forgetInertia.
    Mat3 invInertia(int i) const {
        if(inertiaOk[i] && inertiaMass == mass) return inertiaCache[i];
        if(inertiaMass != mass){ forgetInertia(); inertiaMass = mass; }
        Mat3 inv = boxInertia(i);
        for(int k = 0; k < 3; ++k) inv.m[k][k] = 1.0f / inv.m[k][k];
        inertiaCache[i] = st[i].R * inv * st[i].R.transpose();
        inertiaOk[i] = true;
        return inertiaCache[i];
    }
    mutable Mat3  inertiaCache[PART_COUNT];
    mutable bool  inertiaOk[PART_COUNT] = {};
    mutable float inertiaMass = -1;
    void forgetInertia(int i = -1) const {
        if(i >= 0){ inertiaOk[i] = false; return; }
        for(bool& b : inertiaOk) b = false;
    }
    vec3 centreOfMass() const {
        vec3 c(0, 0, 0);
        for(int i = 0; i < PART_COUNT; ++i) c = c + st[i].x * (partMass(i) / mass);
        return c;
    }
    vec3 cornerOf(int idx) const {
        int i = idx / 8, c = idx % 8;
        vec3 h = parts[i].half;
        return st[i].x + st[i].R * vec3((c & 1 ? 1 : -1) * h.x, (c & 2 ? 1 : -1) * h.y, (c & 4 ? 1 : -1) * h.z);
    }
    float boxDistance(int i, vec3 q) const {
        vec3 b = st[i].R.transposeMul(q - st[i].x), h = parts[i].half;
        float qx = std::abs(b.x) - h.x, qy = std::abs(b.y) - h.y, qz = std::abs(b.z) - h.z;
        float ox = std::max(qx, 0.0f), oy = std::max(qy, 0.0f), oz = std::max(qz, 0.0f);
        return std::sqrt(ox*ox + oy*oy + oz*oz) + std::min(std::max({ qx, qy, qz }), 0.0f);
    }
    int partAt(vec4 p, int pointIndex) const {
        if(pointIndex >= 0 && pointIndex < PART_COUNT * 8) return pointIndex / 8;
        vec3 q = local3(p);
        int best = 0; float bd = 1e30f;
        for(int i = 0; i < PART_COUNT; ++i){ float d = boxDistance(i, q); if(d < bd){ bd = d; best = i; } }
        return best;
    }
    void applyImpulse(int i, vec3 r, vec3 P){
        st[i].v = st[i].v + P * (1.0f / partMass(i));
        st[i].w = st[i].w + invInertia(i) * cross3(r, P);
    }
    void applyAngularImpulse(int i, vec3 L){ st[i].w = st[i].w + invInertia(i) * L; }

    // Moves part i by dx and turns it by the rotation vector dth about its centre.
    void movePart(int i, vec3 dx, vec3 dth){
        st[i].x = st[i].x + dx;
        st[i].R = Mat3::axisAngle(dth) * st[i].R;
        forgetInertia(i);
        dirty = true;
    }

    // Setting the Object's velocity / angularVelocity shoves every part (see Shoving at the top).
    void takeShove(){
        bool lin = velocity.mag() > 0, ang = angularVelocity.x != 0 || angularVelocity.y != 0 || angularVelocity.z != 0;
        if(!lin && !ang) return;
        vec3 dv = dirToLocal(velocity), w = angularVelocity, com = centreOfMass();
        for(PartState& s : st){ s.v = s.v + dv + cross3(w, s.x - com); s.w = s.w + w; }
        velocity = vec4(); angularVelocity = vec3(0, 0, 0);
    }

    // Keeps the reference frame near the body: when the centre of mass has wandered from where it was in
    // the T pose, the frame moves along the space with it (and turns with the space, carrying the parts).
    void recentre(::sdf& space){
        vec3 d = centreOfMass() - comRest;
        if(dot3(d, d) < 0.25f * 0.25f) return;
        for(PartState& s : st) s.x = s.x - d;
        position = position + toWorldDir(d);
        refreshFrame(space);
    }

    // ---- joints ----
    // Rotation that turns rest by |swing| degrees toward (x * dirX + y * dirY).
    static Mat3 swingMatrix(const JointInfo& j, float x, float y){
        float angle = std::sqrt(x * x + y * y);
        if(angle < 1e-6f) return Mat3::identity();
        vec3 axis = cross3(j.rest, (j.dirX * x + j.dirY * y) / angle);
        return Mat3::axisAngle(axis * (angle * (float)M_PI / 180.0f));
    }

    // Swing (x, y in degrees) and twist (radians) of joint j, from the parent's and child's rotations.
    void jointCoords(int j, const Mat3& Rp, const Mat3& Rc, float& x, float& y, float& tw) const {
        const JointInfo& J = joints[j];
        Mat3 rel = Rp.transpose() * Rc;                    // child relative to parent (both from the T pose)
        vec3 d = rel * J.rest;
        float c = std::clamp(dot3(J.rest, d), -1.0f, 1.0f);
        vec3 perp = d - J.rest * c;
        float s = std::sqrt(dot3(perp, perp));
        if(s < 1e-7f){ x = y = 0; }
        else {
            float th = std::acos(c) * 180.0f / (float)M_PI;
            x = th * dot3(perp, J.dirX) / s;
            y = th * dot3(perp, J.dirY) / s;
        }
        Mat3 twist = swingMatrix(J, x, y).transpose() * rel;   // what's left: a turn about rest
        vec3 q = twist * J.dirX;
        tw = std::atan2(dot3(cross3(J.dirX, q), J.rest), dot3(J.dirX, q));
    }

    void prepareJoint(int j, float h, JointRows& r){
        JointRows last = r;                                  // last step's impulses (warm start, below)
        r = JointRows();
        r.c = j + 1; r.p = parts[r.c].parent;
        const PartState &P = st[r.p], &C = st[r.c];
        const vec3 pivot = parts[r.c].pivot;
        r.rp = P.R * (pivot - parts[r.p].center);
        r.rc = C.R * (pivot - parts[r.c].center);
        r.pivotError = (C.x + r.rc) - (P.x + r.rp);

        Mat3 iP = invInertia(r.p), iC = invInertia(r.c);
        Mat3 K{};
        float im = 1.0f / partMass(r.p) + 1.0f / partMass(r.c);
        for(int a = 0; a < 3; ++a){
            vec3 e(a == 0, a == 1, a == 2);
            // velocity change of the pivot gap per unit impulse e:  e/m + (I^-1 (r x e)) x r, both parts
            vec3 col = e * im + cross3(iC * cross3(r.rc, e), r.rc) + cross3(iP * cross3(r.rp, e), r.rp);
            K.m[0][a] = col.x; K.m[1][a] = col.y; K.m[2][a] = col.z;
        }
        r.invK = K.inverse();

        // angular rows: how x, y, twist change when the child turns relative to the parent (numerically)
        jointCoords(j, P.R, C.R, r.value[0], r.value[1], r.value[2]);
        const float e = 1e-3f;
        for(int k = 0; k < 3; ++k){
            vec3 ax(k == 0, k == 1, k == 2);
            ax = P.R * ax;                                   // a turn of the child about this local axis
            float vp[3], vm[3];
            Mat3 Rc1 = Mat3::axisAngle(ax * e) * C.R, Rc2 = Mat3::axisAngle(ax * -e) * C.R;
            jointCoords(j, P.R, Rc1, vp[0], vp[1], vp[2]);
            jointCoords(j, P.R, Rc2, vm[0], vm[1], vm[2]);
            for(int c = 0; c < 3; ++c){
                float dv = vp[c] - vm[c];
                if(c == 2){ if(dv > (float)M_PI) dv -= 2 * (float)M_PI; if(dv < -(float)M_PI) dv += 2 * (float)M_PI; }
                float g = dv / (2 * e);
                if(k == 0) r.axis[c].x = g; else if(k == 1) r.axis[c].y = g; else r.axis[c].z = g;
            }
        }
        // axis[c] so far holds d(value c)/d(turn about P.R e_k); turn that into a direction in local axes
        for(int c = 0; c < 3; ++c){
            vec3 g = r.axis[c];
            r.axis[c] = P.R * g;
            float k = dot3(r.axis[c], (iP + iC) * r.axis[c]);
            r.mass[c] = k > 1e-12f ? 1.0f / k : 0.0f;
        }

        // tensed joints: move the muscle's own angle toward the target (damped spring, implicit), clamped
        // to the limits; the joint is then driven to follow it, with at most `strength` of torque
        JointInfo& J = joints[j];
        if(!J.relaxed){
            for(int c = 0; c < 2; ++c){
                float lo = c == 0 ? J.minX : J.minY, hi = c == 0 ? J.maxX : J.maxY;
                float& sx = c == 0 ? J.servoX : J.servoY;
                float& sv = c == 0 ? J.servoVX : J.servoVY;
                float t = std::clamp(c == 0 ? J.targetX : J.targetY, lo, hi), k = J.stiffness, d = J.damping;
                sv = (sv - h * k * (sx - t)) / (1 + h * d + h * h * k);
                sx += h * sv;
                if(sx < lo || sx > hi){ sx = std::clamp(sx, lo, hi); sv = 0; }
                float ax = std::sqrt(dot3(r.axis[c], r.axis[c]));
                r.rate[c] = sv + (sx - r.value[c]) * (BAUMGARTE / h);
                r.maxAcc[c] = ax > 0 ? J.strength * h / ax : 0;
            }
        }
        // warm start: begin from last step's impulses (a body holding still needs about the same each step)
        if(last.c == r.c){
            const float keep = 0.9f;
            r.pivotAcc = last.pivotAcc * keep;
            r.twistAcc = last.twistAcc * keep;
            applyImpulse(r.c, r.rc, r.pivotAcc);
            applyImpulse(r.p, r.rp, r.pivotAcc * -1.0f);
            float ang[3] = { 0, 0, r.twistAcc };
            for(int c = 0; c < 2; ++c){
                float lo = c == 0 ? J.minX : J.minY, hi = c == 0 ? J.maxX : J.maxY;
                if(lo == hi){ r.lockAcc[c] = last.lockAcc[c] * keep; ang[c] += r.lockAcc[c]; continue; }
                const float zone = 5.0f;
                if(r.value[c] > hi - zone) r.lim[c] = std::min(last.lim[c] * keep, 0.0f);
                else if(r.value[c] < lo + zone) r.lim[c] = std::max(last.lim[c] * keep, 0.0f);
                if(!J.relaxed) r.acc[c] = std::clamp(last.acc[c] * keep, -r.maxAcc[c], r.maxAcc[c]);
                ang[c] += r.lim[c] + r.acc[c];
            }
            for(int c = 0; c < 3; ++c){
                applyAngularImpulse(r.c, r.axis[c] * ang[c]);
                applyAngularImpulse(r.p, r.axis[c] * -ang[c]);
            }
        }
        // relaxed joints: joint friction only, applied once per step
        if(J.relaxed){
            for(int c = 0; c < 2; ++c){
                float rate = dot3(r.axis[c], C.w - P.w);
                float l = -r.mass[c] * rate * (h * RELAXED_DAMPING) / (1 + h * RELAXED_DAMPING);
                applyAngularImpulse(r.c, r.axis[c] * l);
                applyAngularImpulse(r.p, r.axis[c] * -l);
            }
        }
    }

    void solveJoint(int j, float h, JointRows& r){
        PartState &P = st[r.p], &C = st[r.c];
        const JointInfo& J = joints[j];
        (void)j;

        // pivots together
        vec3 gap = (C.v + cross3(C.w, r.rc)) - (P.v + cross3(P.w, r.rp));
        vec3 imp = r.invK * (gap + r.pivotError * (BAUMGARTE / h)) * -1.0f;
        r.pivotAcc = r.pivotAcc + imp;
        applyImpulse(r.c, r.rc, imp);
        applyImpulse(r.p, r.rp, imp * -1.0f);

        auto angular = [&](int c, float l){
            applyAngularImpulse(r.c, r.axis[c] * l);
            applyAngularImpulse(r.p, r.axis[c] * -l);
        };
        auto rateOf = [&](int c){ return dot3(r.axis[c], C.w - P.w); };

        // no twist
        if(r.mass[2] > 0){
            float l = -r.mass[2] * (rateOf(2) + r.value[2] * (BAUMGARTE / h));
            r.twistAcc += l;
            angular(2, l);
        }

        for(int c = 0; c < 2; ++c){
            if(r.mass[c] <= 0) continue;
            float lo = c == 0 ? J.minX : J.minY, hi = c == 0 ? J.maxX : J.maxY, x = r.value[c];
            if(lo == hi){                                    // locked axis
                float l = -r.mass[c] * (rateOf(c) + (x - lo) * (BAUMGARTE / h));
                r.lockAcc[c] += l;
                angular(c, l);
                continue;
            }
            // tensed: the muscle drives the joint along its own path, with limited strength
            if(!J.relaxed){
                float l = -r.mass[c] * (rateOf(c) - r.rate[c]);
                float old = r.acc[c]; r.acc[c] = std::clamp(old + l, -r.maxAcc[c], r.maxAcc[c]);
                angular(c, r.acc[c] - old);
            }
            // limits: never turn past them (within the next step either)
            const float zone = 5.0f;                         // degrees: start watching this close to a limit
            if(x > hi - zone){
                float C_ = x - hi;
                float bias = C_ > 0 ? C_ * (BAUMGARTE / h) : C_ / h;
                float l = -r.mass[c] * (rateOf(c) + bias);
                float old = r.lim[c]; r.lim[c] = std::min(old + l, 0.0f);
                angular(c, r.lim[c] - old);
            } else if(x < lo + zone){
                float C_ = x - lo;
                float bias = C_ < 0 ? C_ * (BAUMGARTE / h) : C_ / h;
                float l = -r.mass[c] * (rateOf(c) + bias);
                float old = r.lim[c]; r.lim[c] = std::max(old + l, 0.0f);
                angular(c, r.lim[c] - old);
            }
        }
    }

    // Turns the child and parent back within the joint's limits, untwisted (after the step's move).
    void fixJointAngles(int j){
        int c = j + 1, p = parts[c].parent;
        const JointInfo& J = joints[j];
        float v[3];
        jointCoords(j, st[p].R, st[c].R, v[0], v[1], v[2]);
        float want[3] = { std::clamp(v[0], J.minX, J.maxX), std::clamp(v[1], J.minY, J.maxY), 0.0f };
        Mat3 iP, iC;
        bool haveInertia = false, haveSlopes = false;
        float vp[3][3], vm[3][3];                            // coordinates after small turns +-e about each axis
        const float e = 1e-3f;
        for(int k = 0; k < 3; ++k){
            float err = v[k] - want[k];
            if(std::abs(err) < (k == 2 ? 1e-4f : 0.01f)) continue;
            if(!haveInertia){ iP = invInertia(p); iC = invInertia(c); haveInertia = true; }
            // direction that changes this coordinate (as in prepareJoint, numerically); the same turns serve
            // every coordinate until a correction moves the parts
            if(!haveSlopes){
                for(int a = 0; a < 3; ++a){
                    vec3 ax = st[p].R * vec3(a == 0, a == 1, a == 2);
                    jointCoords(j, st[p].R, Mat3::axisAngle(ax * e) * st[c].R, vp[a][0], vp[a][1], vp[a][2]);
                    jointCoords(j, st[p].R, Mat3::axisAngle(ax * -e) * st[c].R, vm[a][0], vm[a][1], vm[a][2]);
                }
                haveSlopes = true;
            }
            vec3 g;
            for(int a = 0; a < 3; ++a){
                float dv = vp[a][k] - vm[a][k];
                if(k == 2){ if(dv > (float)M_PI) dv -= 2 * (float)M_PI; if(dv < -(float)M_PI) dv += 2 * (float)M_PI; }
                (a == 0 ? g.x : a == 1 ? g.y : g.z) = dv / (2 * e);
            }
            vec3 axis = st[p].R * g;
            float kk = dot3(axis, (iP + iC) * axis);
            if(kk < 1e-12f) continue;
            vec3 L = axis * (-err / kk);
            movePart(c, vec3(0, 0, 0), iC * L);
            movePart(p, vec3(0, 0, 0), iP * L * -1.0f);
            haveSlopes = false;
        }
    }

    // Moves the child and parent so the child's pivot is back on the parent's (after the step's move).
    void fixJointPosition(int j){
        int c = j + 1, p = parts[c].parent;
        const vec3 pivot = parts[c].pivot;
        vec3 rp = st[p].R * (pivot - parts[p].center), rc = st[c].R * (pivot - parts[c].center);
        vec3 err = (st[c].x + rc) - (st[p].x + rp);
        if(dot3(err, err) < 1e-12f) return;
        Mat3 iP = invInertia(p), iC = invInertia(c);
        Mat3 K{};
        float im = 1.0f / partMass(p) + 1.0f / partMass(c);
        for(int a = 0; a < 3; ++a){
            vec3 e(a == 0, a == 1, a == 2);
            vec3 col = e * im + cross3(iC * cross3(rc, e), rc) + cross3(iP * cross3(rp, e), rp);
            K.m[0][a] = col.x; K.m[1][a] = col.y; K.m[2][a] = col.z;
        }
        vec3 P = K.inverse() * err * -1.0f;
        movePart(c, P * (1.0f / partMass(c)), iC * cross3(rc, P));
        movePart(p, P * (-1.0f / partMass(p)), iP * cross3(rp, P * -1.0f));
    }

    void setupParts(){
        // Heights (soles to top of head = 1): feet 0.06, calves 0.24, thighs 0.25, torso 0.32, head 0.13.
        // Arms in the T pose at shoulder height 0.84: upper arm 0.17, forearm 0.15, hand 0.06 (span 0.98).
        // Every part is black; raymarch.frag draws white lines along the box edges (BODY_LINE_WIDTH).
        const vec3 black(0, 0, 0);
        parts[TORSO] = { -1,    vec3(0, 0.55f, 0), vec3(0, 0.71f, 0),   vec3(0.11f, 0.16f, 0.06f),     black };
        parts[HEAD]  = { TORSO, vec3(0, 0.87f, 0), vec3(0, 0.935f, 0),  vec3(0.065f, 0.065f, 0.065f), black };
        for(int side = 0; side < 2; ++side){
            float sx = side == 0 ? 1.0f : -1.0f;          // left side is +x
            int arm = side == 0 ? L_ARM : R_ARM, leg = side == 0 ? L_THIGH : R_THIGH;
            parts[arm]     = { TORSO,   vec3(sx*0.11f, 0.84f, 0), vec3(sx*0.195f, 0.84f, 0), vec3(0.085f, 0.03f, 0.03f),    black };
            parts[arm + 1] = { arm,     vec3(sx*0.28f, 0.84f, 0), vec3(sx*0.355f, 0.84f, 0), vec3(0.075f, 0.025f, 0.025f),  black };
            parts[arm + 2] = { arm + 1, vec3(sx*0.43f, 0.84f, 0), vec3(sx*0.46f,  0.84f, 0), vec3(0.03f, 0.03f, 0.03f),     black };
            parts[leg]     = { TORSO,   vec3(sx*0.06f, 0.55f, 0), vec3(sx*0.06f, 0.425f, 0), vec3(0.04f, 0.125f, 0.04f),    black };
            parts[leg + 1] = { leg,     vec3(sx*0.06f, 0.30f, 0), vec3(sx*0.06f, 0.18f, 0),  vec3(0.0325f, 0.12f, 0.0325f), black };
            parts[leg + 2] = { leg + 1, vec3(sx*0.06f, 0.06f, 0), vec3(sx*0.06f, 0.03f, 0),  vec3(0.03f, 0.03f, 0.03f),     black };
        }
        // Faces painted entirely white, as an outward direction along the box's own axes (0 = none).
        // The head's front face (+z, the way the body faces) is white; it turns with the head.
        for(int i = 0; i < PART_COUNT; ++i) paint[i] = vec3(0, 0, 0);
        paint[HEAD] = vec3(0, 0, 1);
    }

    void setupJoints(){
        const vec3 up(0, 1, 0), down(0, -1, 0), fwd(0, 0, 1);
        //                        rest  X direction  Y direction   X limits      Y limits
        joints[NECK]       = { up,   vec3(1,0,0), fwd,         -30,  30,   -30,  45 };  // X: tilt toward the left shoulder, Y: nod forward
        for(int side = 0; side < 2; ++side){
            float sx = side == 0 ? 1.0f : -1.0f;
            vec3 out(sx, 0, 0);
            int sh = side == 0 ? L_SHOULDER : R_SHOULDER, hip = side == 0 ? L_HIP : R_HIP;
            joints[sh]     = { out,  fwd,  up,                  -40, 110,   -85,  90 };  // X: swing forward, Y: raise
            joints[sh + 1] = { out,  fwd,  up,                    0, 145,     0,   0 };  // elbow: X bends the forearm forward only
            joints[sh + 2] = { out,  fwd,  up,                  -70,  70,   -20,  30 };  // wrist
            joints[hip]    = { down, out,  fwd,                 -15,  45,   -20, 110 };  // X: swing outward, Y: swing forward
            joints[hip + 1]= { down, out,  fwd,                   0,   0,  -140,   0 };  // knee: Y bends the calf backward only
            joints[hip + 2]= { down, out,  fwd,                 -20,  20,   -30,  30 };  // ankle
        }
    }
};

// Sends the body's boxes to raymarch.frag (call with prog in use) and clears body.dirty.
// ---- drawing: every body's boxes in one storage buffer (binding 5) read by sdf_body in raymarch.frag ----
const int MAX_BODIES = 256;      // must match MAX_BODIES in raymarch.frag

// std430 layout of raymarch.frag's BodyData buffer.
struct BodyPartGPU  { float axes[16]; float center[4]; float half[4]; float color[4]; float paint[4]; };
struct BodyGroupGPU { float center[4]; float info[4]; };                 // info: radius, first part, end part
struct BodyBoundGPU { float axes[16]; float center[4]; float half[4]; float sphere[4]; int info[4]; };   // sphere: radius; info: parts, groups
// The BVH over every body's parts (for the main view; a head camera only tests its own body's parts).
struct BodyNodeGPU  { float mn[4]; float mx[4]; int kids[4]; int parts[4]; };   // kids: left, right, leaf (1);
                                                                                // parts: a leaf's parts (-1: none)
struct BodyDataGPU {
    int          header[4];                                              // number of bodies, BVH nodes
    float        allCenter[4], allRadius[4];                             // a sphere around every body
    float        bvhOrigin[4], bvhAxes[16];                              // the BVH's frame (axes: column-major rows)
    BodyBoundGPU bound[MAX_BODIES];
    BodyGroupGPU group[MAX_BODIES * MAX_BODY_GROUPS];
    BodyPartGPU  part[MAX_BODIES * MAX_BODY_PARTS];
    // (then the BVH nodes, BodyNodeGPU, root first)
};

// A BVH over the parts of the first `bodies` bodies in `d`, in the frame (origin, orthonormal rows u[4]):
// 4D boxes in that frame (each part's box, extruded along the space's normal, fits in its box), at most 4
// parts per leaf, split at the median of the longest side of the centres' box. In a body's own frame the
// bodies near it have boxes nearly lined up with the axes, so their bounds are tight.
inline void bodyBuildBvh(const BodyDataGPU& d, int bodies, const vec4& origin, const vec4 (&u)[4], std::vector<BodyNodeGPU>& nodes){
    struct Prim { float mn[4], mx[4], c[4]; int part; };
    std::vector<Prim> prims;
    prims.reserve((size_t)bodies * Body::PART_COUNT);
    for(int b = 0; b < bodies; ++b)
        for(int i = 0; i < Body::PART_COUNT; ++i){
            int idx = b * MAX_BODY_PARTS + i;
            const BodyPartGPU& p = d.part[idx];
            Prim q; q.part = idx;
            float uk[4] = { 0, 0, 0, 0 };
            vec4 c(p.center[0] - origin.x, p.center[1] - origin.y, p.center[2] - origin.z, p.center[3] - origin.w);
            for(int k = 0; k < 4; ++k){
                // reach along frame axis k: sum over the box's axes a of half_a * |axis_a . u_k| (axes[c*4 + r]: row a, column c)
                float r = 0;
                for(int a = 0; a < 4; ++a)
                    r += p.half[a] * std::abs(p.axes[0 * 4 + a] * u[k].x + p.axes[1 * 4 + a] * u[k].y + p.axes[2 * 4 + a] * u[k].z + p.axes[3 * 4 + a] * u[k].w);
                uk[k] = c.dot(u[k]);
                q.mn[k] = uk[k] - r; q.mx[k] = uk[k] + r; q.c[k] = uk[k];
            }
            prims.push_back(q);
        }
    nodes.clear();
    if(prims.empty()) return;
    nodes.reserve(prims.size());
    struct Item { int node, first, count; };
    std::vector<Item> todo;
    nodes.push_back(BodyNodeGPU{});
    todo.push_back({ 0, 0, (int)prims.size() });
    while(!todo.empty()){
        Item it = todo.back(); todo.pop_back();
        BodyNodeGPU nd{};
        float cmn[4], cmx[4];
        for(int k = 0; k < 4; ++k){ nd.mn[k] = cmn[k] = 1e30f; nd.mx[k] = cmx[k] = -1e30f; }
        for(int i = it.first; i < it.first + it.count; ++i)
            for(int k = 0; k < 4; ++k){
                nd.mn[k] = std::min(nd.mn[k], prims[i].mn[k]); nd.mx[k] = std::max(nd.mx[k], prims[i].mx[k]);
                cmn[k] = std::min(cmn[k], prims[i].c[k]); cmx[k] = std::max(cmx[k], prims[i].c[k]);
            }
        if(it.count <= 4){
            nd.kids[0] = nd.kids[1] = -1; nd.kids[2] = 1; nd.kids[3] = 0;
            for(int k = 0; k < 4; ++k) nd.parts[k] = k < it.count ? prims[it.first + k].part : -1;
            nodes[it.node] = nd;
            continue;
        }
        int axis = 0;
        for(int k = 1; k < 4; ++k) if(cmx[k] - cmn[k] > cmx[axis] - cmn[axis]) axis = k;
        int half = it.count / 2;
        std::nth_element(prims.begin() + it.first, prims.begin() + it.first + half, prims.begin() + it.first + it.count,
                         [axis](const Prim& a, const Prim& b){ return a.c[axis] < b.c[axis]; });
        int left = (int)nodes.size();
        nodes.push_back(BodyNodeGPU{}); nodes.push_back(BodyNodeGPU{});
        nd.kids[0] = left; nd.kids[1] = left + 1; nd.kids[2] = 0; nd.kids[3] = 0;
        for(int k = 0; k < 4; ++k) nd.parts[k] = -1;
        nodes[it.node] = nd;
        todo.push_back({ left, it.first, half });
        todo.push_back({ left + 1, it.first + half, it.count - half });
    }
}

// Fills body slot b of the GPU data from a body's current pose.
inline void bodyFill(const Body& body, BodyDataGPU& out, int b){
    float center[MAX_BODY_PARTS * 4], axes[MAX_BODY_PARTS * 16], half[MAX_BODY_PARTS * 4], color[MAX_BODY_PARTS * 3],
          paintFace[MAX_BODY_PARTS * 3];
    body.shaderData(center, axes, half, color, paintFace);
    const int n = Body::PART_COUNT;
    for(int i = 0; i < n; ++i){
        BodyPartGPU& p = out.part[b * MAX_BODY_PARTS + i];
        // GLSL stores matrices by column: element (row r, column c) goes at c*4 + r
        for(int r = 0; r < 4; ++r) for(int c = 0; c < 4; ++c) p.axes[c*4 + r] = axes[i*16 + r*4 + c];
        for(int k = 0; k < 4; ++k){ p.center[k] = center[i*4 + k]; p.half[k] = half[i*4 + k]; }
        p.color[0] = color[i*3]; p.color[1] = color[i*3+1]; p.color[2] = color[i*3+2]; p.color[3] = 0;
        p.paint[0] = paintFace[i*3]; p.paint[1] = paintFace[i*3+1]; p.paint[2] = paintFace[i*3+2]; p.paint[3] = 0;
    }

    // Bounds so sdf_body can skip boxes. Each is rebuilt from the current pose, so a pose change can't escape it.
    // Whole body: a box on the body's own axes (and the space's normal) that just holds every part.
    // A part's reach along a unit axis u is |(centre - base) . u| + sum_k half_k |box axis k . u|.
    BodyBoundGPU& bd = out.bound[b];
    float boundC[4] = { 0, 0, 0, 0 }, boundAxes[16], boundHalf[4];
    {
        vec4 base = body.position;
        float lo[4], hi[4];
        for(int a = 0; a < 4; ++a){
            vec4 u = body.axis(a);
            float* row = &boundAxes[a*4]; row[0] = u.x; row[1] = u.y; row[2] = u.z; row[3] = u.w;
            lo[a] = 1e30f; hi[a] = -1e30f;
            for(int i = 0; i < n; ++i){
                float c = (center[i*4]-base.x)*u.x + (center[i*4+1]-base.y)*u.y + (center[i*4+2]-base.z)*u.z + (center[i*4+3]-base.w)*u.w;
                float r = 0;
                for(int k = 0; k < 4; ++k){
                    const float* ax = &axes[i*16 + k*4];
                    r += half[i*4+k] * std::abs(ax[0]*u.x + ax[1]*u.y + ax[2]*u.z + ax[3]*u.w);
                }
                lo[a] = std::min(lo[a], c - r); hi[a] = std::max(hi[a], c + r);
            }
            boundHalf[a] = (hi[a] - lo[a]) * 0.5f;
            float mid = (hi[a] + lo[a]) * 0.5f;
            boundC[0] += u.x * mid; boundC[1] += u.y * mid; boundC[2] += u.z * mid; boundC[3] += u.w * mid;
        }
        boundC[0] += base.x; boundC[1] += base.y; boundC[2] += base.z; boundC[3] += base.w;
    }
    for(int r = 0; r < 4; ++r) for(int c = 0; c < 4; ++c) bd.axes[c*4 + r] = boundAxes[r*4 + c];
    for(int k = 0; k < 4; ++k){ bd.center[k] = boundC[k]; bd.half[k] = boundHalf[k]; }
    bd.sphere[0] = std::sqrt(boundHalf[0]*boundHalf[0] + boundHalf[1]*boundHalf[1] + boundHalf[2]*boundHalf[2] + boundHalf[3]*boundHalf[3]);
    bd.sphere[1] = bd.sphere[2] = bd.sphere[3] = 0;

    // Groups of parts (torso + head, each arm, each leg; the parts are stored in that order): a sphere each,
    // centred on its boxes' average centre and reaching each box's farthest 4D corner.
    const int groups[][2] = { { Body::TORSO, 2 }, { Body::L_ARM, 3 }, { Body::R_ARM, 3 }, { Body::L_THIGH, 3 }, { Body::R_THIGH, 3 } };
    const int nGroups = 5;
    for(int g = 0; g < nGroups; ++g){
        int start = groups[g][0], count = groups[g][1];
        BodyGroupGPU& G = out.group[b * MAX_BODY_GROUPS + g];
        for(int k = 0; k < 4; ++k){ G.center[k] = 0; for(int i = start; i < start + count; ++i) G.center[k] += center[i*4+k] / count; }
        float r = 0;
        for(int i = start; i < start + count; ++i){
            float d2 = 0, h2 = 0;
            for(int k = 0; k < 4; ++k){ float d = center[i*4+k] - G.center[k]; d2 += d*d; h2 += half[i*4+k] * half[i*4+k]; }
            r = std::max(r, std::sqrt(d2) + std::sqrt(h2));   // box axes are orthonormal: corner at |half| from centre
        }
        G.info[0] = r; G.info[1] = (float)start; G.info[2] = (float)(start + count); G.info[3] = 0;
    }
    bd.info[0] = n; bd.info[1] = nGroups; bd.info[2] = bd.info[3] = 0;
}

// Uploads the bodies' poses for raymarch.frag (storage buffer binding 5). Only re-uploads when a body moved.
// The BVH (for the main view) is only rebuilt when asked for (withBvh); the head cameras don't use it.
class BodyRenderer {
public:
    std::vector<const Body*> bodies;      // drawn in this order (at most MAX_BODIES)

    // Call with a current GL context.
    void upload(bool force = false, bool withBvh = true){
        bool any = force || !buffer;
        for(const Body* b : bodies) any = any || b->dirty;
        if(!any && !(withBvh && bvhStale)) return;
        if(!buffer) glGenBuffers(1, &buffer);
        BodyDataGPU& data = *dataPtr;
        int n = std::min((int)bodies.size(), MAX_BODIES);
        if(any){
            for(int b = 0; b < n; ++b){
                bodyFill(*bodies[b], data, b);
                const_cast<Body*>(bodies[b])->dirty = false;
            }
            bvhStale = true;
        }
        if(withBvh && bvhStale){
            // the BVH's frame: the first body's (the others are usually near it)
            vec4 o = n > 0 ? bodies[0]->position : vec4(0, 0, 0, 0);
            vec4 u[4] = { vec4(1, 0, 0, 0), vec4(0, 1, 0, 0), vec4(0, 0, 1, 0), vec4(0, 0, 0, 1) };
            if(n > 0) for(int k = 0; k < 4; ++k) u[k] = bodies[0]->axis(k);
            data.bvhOrigin[0] = o.x; data.bvhOrigin[1] = o.y; data.bvhOrigin[2] = o.z; data.bvhOrigin[3] = o.w;
            for(int r = 0; r < 4; ++r){ float v[4] = { u[r].x, u[r].y, u[r].z, u[r].w }; for(int c = 0; c < 4; ++c) data.bvhAxes[c * 4 + r] = v[c]; }
            bodyBuildBvh(data, n, o, u, nodes);
            bvhStale = false;
        }
        data.header[0] = n; data.header[1] = bvhStale ? 0 : (int)nodes.size(); data.header[2] = data.header[3] = 0;
        // a sphere around them all: centred on the bodies' box centres, reaching the farthest body's sphere
        for(int k = 0; k < 4; ++k){ data.allCenter[k] = 0; for(int b = 0; b < n; ++b) data.allCenter[k] += data.bound[b].center[k] / n; }
        float r = 0;
        for(int b = 0; b < n; ++b){
            float d2 = 0;
            for(int k = 0; k < 4; ++k){ float d = data.bound[b].center[k] - data.allCenter[k]; d2 += d * d; }
            r = std::max(r, std::sqrt(d2) + data.bound[b].sphere[0]);
        }
        data.allRadius[0] = r; data.allRadius[1] = data.allRadius[2] = data.allRadius[3] = 0;
        // new storage each time (no waiting for frames still drawing with the old poses); only the bodies in use
        size_t used = offsetof(BodyDataGPU, part) + sizeof(BodyPartGPU) * (size_t)n * MAX_BODY_PARTS;
        size_t nodeBytes = header1Nodes(data) * sizeof(BodyNodeGPU);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(BodyDataGPU) + nodeBytes, nullptr, GL_STREAM_DRAW);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, used, &data);
        if(nodeBytes) glBufferSubData(GL_SHADER_STORAGE_BUFFER, sizeof(BodyDataGPU), nodeBytes, nodes.data());
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, buffer);
    }
    // Binds the buffer again (if something else used binding 5).
    void bind() const { if(buffer) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, buffer); }
    void release(){ if(buffer) glDeleteBuffers(1, &buffer); buffer = 0; }

private:
    GLuint buffer = 0;
    std::unique_ptr<BodyDataGPU> dataPtr = std::make_unique<BodyDataGPU>();   // (large: on the heap)
    std::vector<BodyNodeGPU> nodes;
    bool bvhStale = true;
    static size_t header1Nodes(const BodyDataGPU& d){ return (size_t)d.header[1]; }
};

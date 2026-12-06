#pragma once
// Gravity and collision for any Object (object.h).
//
//   PhysicsWorld world(space);
//   world.add(someObject);        // the object's gravity / collision booleans decide what happens to it
//   world.step(deltaTime);        // once per frame
//
// step() runs fixed steps of fixedDt (240 per second by default), so results don't depend on the frame rate.
// Each step, on every awake object that isn't fixed:
//   1. beginStep: gravity and the object's own motion
//   2. contacts are found: each colliding object's contactPoints() against the scene (sdf::scene_sdf: the
//      floor at y = 0) and against every other colliding object's sdf()
//   3. `iterations` solver passes: each object's solveStep (a Body's joints), then every contact
//   4. integrate: everything moves by its velocity (and back onto the space)
//   5. `positionIterations` position passes: contact points still inside are pushed out, then each
//      object's positionStep (a Body rejoins its joints)
//   6. endStep
// Solving joints and all contacts in the same passes lets forces travel through a Body to whatever it
// touches and back (a teapot on a head is held up by the feet on the floor).
//
// Contacts (solveContacts) work through the objects' velocityAt / invMassAt / impulseAt / pushAt, so they
// push whatever the touching point belongs to: a rigid object moves and turns as a whole, a Body pushes
// the part that was touched (and its joints pass that on).
//   velocity: an impulse at the contact point stops it moving into the surface (no bounce), and friction
//     (Coulomb) resists sliding
//   position: points still inside are pushed out (moving and turning what they belong to), so nothing sinks
//
// Sleeping: an object whose contact points all move slower than sleepSpeed for sleepTime stops being
// simulated (and stops completely), so a settled object doesn't jitter or creep. It wakes when an object
// that is moving touches it, when it is given a velocity, or when wake() is called (a Body wakes itself in
// move_joint, set_joint_relaxed and reset_pose).
//
// The functions used by step() (applyGravity, moveObject, collideWithScene, collideObjects) can also be
// called on their own.

#include <map>
#include <tuple>
#include <vector>
#include "object.h"

// The part of v that lies along the space at p.
inline vec4 alongSpace(::sdf& space, vec4 p, vec4 v){
    vec4 n = space.spaceNorm(p);
    return v - n * v.dot(n);
}

// Adds gravity (a 4D acceleration) to a rigid object's velocity for dt seconds.
inline void applyGravity(::sdf& space, Object& o, vec4 g, float dt){
    if(!o.gravity || o.fixed) return;
    o.velocity = o.velocity + alongSpace(space, o.position, g) * dt;
}

// Moves and turns a rigid object by its velocity and angular velocity for dt seconds, keeping it on the space.
inline void moveObject(::sdf& space, Object& o, float dt){
    if(o.fixed) return;
    vec3 w = o.angularVelocity;
    bool turning = w.x != 0 || w.y != 0 || w.z != 0;
    if(o.velocity.mag() < 1e-9f && !turning) return;
    if(turning){
        vec3 com; Mat3 invI;
        o.massProperties(com, invI);
        o.rotateAbout(w * dt, com);
    }
    o.position = o.position + o.velocity * dt;
    o.refreshFrame(space);
    o.velocity = o.velocity - o.axis(3) * o.velocity.dot(o.axis(3));
}

// Gradient of a distance function f at p, made perpendicular to the space's normal n and unit length.
template<class F>
inline vec4 contactNormal(F f, vec4 p, vec4 n){
    const float e = 0.001f;
    vec4 g((f(p + vec4(e,0,0,0)) - f(p - vec4(e,0,0,0))), (f(p + vec4(0,e,0,0)) - f(p - vec4(0,e,0,0))),
           (f(p + vec4(0,0,e,0)) - f(p - vec4(0,0,e,0))), (f(p + vec4(0,0,0,e)) - f(p - vec4(0,0,0,e))));
    g = g - n * g.dot(n);
    float m = g.mag();
    return m > 1e-9f ? g / m : vec4(0,1,0,0);
}

// A contact at point p between object a (a's contact point ia) and object b (b's point ib, -1 = any point).
// Either object may be null (the scene, or a fixed object). n points from b toward a.
struct Contact {
    Object* a = nullptr; int ia = -1;
    Object* b = nullptr; int ib = -1;
    vec4  p, n;
    vec4  spaceN;             // the space's normal there (friction stays along the space)
    float mu = 0.6f;
    float ln = 0;             // normal impulse so far (this step)
    bool  impact = false;     // arrived fast (not warm-started next step)

    float invMass(vec4 d) const { return (a ? a->invMassAt(p, ia, d) : 0.0f) + (b ? b->invMassAt(p, ib, d) : 0.0f); }
    vec4  relVelocity() const { return (a ? a->velocityAt(p, ia) : vec4()) - (b ? b->velocityAt(p, ib) : vec4()); }
    void  impulse(vec4 P){ if(a) a->impulseAt(p, ia, P); if(b) b->impulseAt(p, ib, P * -1.0f); }
};

// Velocity pass over a set of contacts (sequential impulses). Call repeatedly (iterations) to converge;
// ln carries over between calls within a step.
inline void solveContacts(std::vector<Contact>& cs, int iterations){
    for(int it = 0; it < iterations; ++it){
        for(Contact& c : cs){
            float k = c.invMass(c.n);
            if(k <= 0) continue;
            float vn = c.relVelocity().dot(c.n);
            float old = c.ln;
            c.ln = std::max(old - vn / k, 0.0f);         // contacts only push
            c.impulse(c.n * (c.ln - old));

            // friction: oppose sliding, at most mu * the normal impulse so far
            vec4 rel = c.relVelocity();
            vec4 vt = rel - c.n * rel.dot(c.n);
            vt = vt - c.spaceN * vt.dot(c.spaceN);
            float ts = vt.mag();
            if(ts < 1e-7f || c.ln <= 0) continue;
            vec4 t = vt / ts;
            float kt = c.invMass(t);
            if(kt <= 0) continue;
            float lt = std::min(ts / kt, c.mu * c.ln);
            c.impulse(t * -lt);
        }
    }
}

// Positional pass: pushes owner's contact points out of the surface `dist`, splitting the push with
// `other` (the surface's object; null: the scene or a fixed object) by how easily each moves.
template<class F>
inline bool pushOut(Object& owner, Object* other, F dist, int iterations){
    std::vector<vec4> pts;
    bool any = false;
    for(int it = 0; it < iterations; ++it){
        bool moved = false;
        owner.contactPoints(pts);
        for(int i = 0; i < (int)pts.size(); ++i){
            float d = dist(pts[i]);
            if(d >= 0) continue;
            vec4 n = contactNormal(dist, pts[i], owner.axis(3));
            float ka = owner.invMassAt(pts[i], i, n), kb = other ? other->invMassAt(pts[i], -1, n) : 0.0f;
            if(ka + kb <= 0) continue;
            owner.pushAt(pts[i], i, n, -d * ka / (ka + kb));
            if(other && kb > 0) other->pushAt(pts[i], -1, n * -1.0f, -d * kb / (ka + kb));
            moved = any = true;
            owner.contactPoints(pts);                    // it moved: fresh points
        }
        if(!moved) break;
    }
    return any;
}

// Collides a rigid object with the scene (sdf::scene_sdf). Returns true if it was touching.
inline bool collideWithScene(::sdf& space, Object& o, int velocityIterations = 8, int positionIterations = 3){
    if(!o.collision || o.fixed) return false;
    auto scene = [&](vec4 p){ return space.scene_sdf(p).dist; };
    const float skin = 0.002f;                           // closer than this counts as touching
    std::vector<vec4> pts;
    o.contactPoints(pts);
    std::vector<Contact> cs;
    for(int i = 0; i < (int)pts.size(); ++i){
        if(scene(pts[i]) >= skin) continue;
        Contact c;
        c.a = &o; c.ia = i; c.p = pts[i];
        c.n = contactNormal(scene, pts[i], o.axis(3));
        c.spaceN = o.axis(3);
        c.mu = o.friction;
        cs.push_back(c);
    }
    if(cs.empty()) return false;
    solveContacts(cs, velocityIterations);
    pushOut(o, nullptr, scene, positionIterations);
    o.refreshFrame(space);
    return true;
}

// Collides two objects: a's contact points against b's sdf, then b's against a's.
// Lighter objects move more; fixed objects don't move. Returns true if they were touching.
inline bool collideObjects(::sdf& space, Object& a, Object& b, int velocityIterations = 8, int positionIterations = 3){
    if(!a.collision || !b.collision || (a.fixed && b.fixed)) return false;
    const float skin = 0.002f;
    bool touched = false;
    for(int pass = 0; pass < 2; ++pass){
        Object& p = pass == 0 ? a : b;                  // owns the points
        Object& s = pass == 0 ? b : a;                  // owns the surface
        auto dist = [&](vec4 q){ return s.sdf(q); };
        std::vector<vec4> pts;
        p.contactPoints(pts);
        std::vector<Contact> cs;
        for(int i = 0; i < (int)pts.size(); ++i){
            if(s.sdf(pts[i]) >= skin) continue;
            Contact c;
            c.a = p.fixed ? nullptr : &p; c.ia = i;
            c.b = s.fixed ? nullptr : &s; c.ib = -1;
            c.p = pts[i];
            c.n = contactNormal(dist, pts[i], p.axis(3));
            c.spaceN = p.axis(3);
            c.mu = std::sqrt(p.friction * s.friction);
            cs.push_back(c);
        }
        if(cs.empty()) continue;
        touched = true;
        solveContacts(cs, velocityIterations);
        if(!p.fixed) pushOut(p, s.fixed ? nullptr : &s, dist, positionIterations);
        else {                                           // only s moves: push it off p's points
            for(int it = 0; it < positionIterations; ++it){
                p.contactPoints(pts);
                bool moved = false;
                for(int i = 0; i < (int)pts.size(); ++i){
                    float d = s.sdf(pts[i]);
                    if(d >= 0) continue;
                    s.pushAt(pts[i], -1, contactNormal(dist, pts[i], p.axis(3)) * -1.0f, -d);
                    moved = true;
                }
                if(!moved) break;
            }
        }
        if(!p.fixed) p.refreshFrame(space);
        if(!s.fixed) s.refreshFrame(space);
    }
    return touched;
}

class PhysicsWorld {
public:
    std::vector<Object*> objects;
    vec4  gravity    = vec4(0, -9.8f, 0, 0); // world units per second squared (the body is 1 unit tall)
    float fixedDt    = 1.0f / 240.0f;
    int   maxSteps   = 24;                   // per step() call; a long frame drops the rest instead of freezing
    int   iterations = 24;                   // solver passes per step (more: stiffer joints, steadier stacks)
    int   positionIterations = 4;
    float impactSpeed = 0.2f;                // contacts arriving faster than this (units/s) count as impacts
    float sleepSpeed = 0.08f;                // objects whose contact points all move slower than this (units/s)
    float sleepTime  = 0.5f;                 // for this long (seconds) fall asleep. A resting object still shows
                                             // about gravity * fixedDt (0.04) of jitter, so keep sleepSpeed above that.

    explicit PhysicsWorld(::sdf& space) : space(space) {}

    void add(Object& o){ objects.push_back(&o); }
    void remove(Object& o){ objects.erase(std::remove(objects.begin(), objects.end(), &o), objects.end()); }

    void step(float dt){
        accumulator += dt;
        int n = 0;
        while(accumulator >= fixedDt && n < maxSteps){ substep(fixedDt); accumulator -= fixedDt; ++n; }
        if(n == maxSteps) accumulator = 0;
    }

private:
    ::sdf& space;
    float accumulator = 0;
    std::map<std::tuple<Object*, int, Object*>, float> lastLn;   // contact impulses last step (warm start)

    static bool moving(const Object& o){
        return o.velocity.mag() > 0 || o.angularVelocity.x != 0 || o.angularVelocity.y != 0 || o.angularVelocity.z != 0;
    }

    void substep(float h){
        // wake objects that were given a velocity
        for(Object* o : objects) if(o->asleep && moving(*o)) o->wake();
        std::vector<Object*> act;                            // awake, moving objects
        for(Object* o : objects) if(!o->asleep && !o->fixed) act.push_back(o);

        for(Object* o : act) o->beginStep(space, gravity, h);

        // contacts. A sleeping object is treated as fixed; it is woken if something really moving touches it.
        auto still = [](const Object* o){ return o->fixed || o->asleep; };
        auto scene = [&](vec4 p){ return space.scene_sdf(p).dist; };
        const float skin = 0.002f;
        std::vector<Contact> cs;
        std::vector<vec4> pts;
        std::vector<std::pair<Object*, Object*>> touching;   // (points owner, surface owner) pairs to push apart
        for(Object* o : act){
            if(!o->collision) continue;
            o->contactPoints(pts);
            for(int i = 0; i < (int)pts.size(); ++i){
                if(scene(pts[i]) >= skin) continue;
                Contact c; c.a = o; c.ia = i; c.p = pts[i];
                c.n = contactNormal(scene, pts[i], o->axis(3)); c.spaceN = o->axis(3); c.mu = o->friction;
                cs.push_back(c);
            }
        }
        for(size_t i = 0; i < objects.size(); ++i)
            for(size_t k = 0; k < objects.size(); ++k){
                Object *pO = objects[i], *sO = objects[k];
                if(i == k || !pO->collision || !sO->collision || (still(pO) && still(sO))) continue;
                pO->contactPoints(pts);
                bool any = false;
                for(int n = 0; n < (int)pts.size(); ++n){
                    if(sO->sdf(pts[n]) >= skin) continue;
                    auto dist = [&](vec4 q){ return sO->sdf(q); };
                    Contact c;
                    c.a = still(pO) ? nullptr : pO; c.ia = n;
                    c.b = still(sO) ? nullptr : sO; c.ib = -1;
                    c.p = pts[n]; c.n = contactNormal(dist, pts[n], pO->axis(3)); c.spaceN = pO->axis(3);
                    c.mu = std::sqrt(pO->friction * sO->friction);
                    cs.push_back(c);
                    any = true;
                }
                if(!any) continue;
                touching.push_back({ pO, sO });
                // a sleeper touched by something really moving wakes up (from the next step)
                if(pO->asleep && sO->stillTime == 0) pO->wake();
                if(sO->asleep && pO->stillTime == 0) sO->wake();
            }

        // warm start: a resting contact that existed last step starts with (most of) last step's push.
        // Impacts (the point arriving faster than impactSpeed) aren't carried over: last step's push already
        // stopped it, and pushing that hard again would bounce it.
        std::map<std::tuple<Object*, int, Object*>, float> nextLn;
        for(Contact& c : cs){
            c.impact = c.relVelocity().dot(c.n) < -impactSpeed;
            auto it = lastLn.find({ c.a, c.ia, c.b });
            if(it == lastLn.end()) continue;
            c.ln = it->second * 0.9f;
            c.impulse(c.n * c.ln);
        }

        // velocity: joints and contacts together; the order alternates so no side is always solved first
        for(int it = 0; it < iterations; ++it){
            for(Object* o : act) o->solveStep(it, h);
            solveContacts(cs, 1);
            std::reverse(cs.begin(), cs.end());
        }

        for(Contact& c : cs) if(c.ln > 0 && !c.impact) nextLn[{ c.a, c.ia, c.b }] = c.ln;
        lastLn.swap(nextLn);

        for(Object* o : act) o->integrate(space, h);

        // position: out of the scene and each other, then joints back together
        for(int it = 0; it < positionIterations; ++it){
            for(Object* o : act) if(o->collision) pushOut(*o, nullptr, scene, 1);
            for(auto& t : touching){
                Object *pO = t.first, *sO = t.second;
                auto dist = [&](vec4 q){ return sO->sdf(q); };
                if(!still(pO)) pushOut(*pO, still(sO) ? nullptr : sO, dist, 1);
                else if(!still(sO)){                          // only the surface's owner moves
                    pO->contactPoints(pts);
                    for(int n = 0; n < (int)pts.size(); ++n){
                        float d = sO->sdf(pts[n]);
                        if(d < 0) sO->pushAt(pts[n], -1, contactNormal(dist, pts[n], pO->axis(3)) * -1.0f, -d);
                    }
                }
            }
            for(Object* o : act) o->positionStep();
        }

        for(Object* o : act) o->endStep(space);

        // sleep: measure how fast each awake object's contact points moved this step
        for(Object* o : act){
            o->contactPoints(pts);
            float fastest = 1e9f;
            if(o->lastPoints.size() == pts.size()){
                fastest = 0;
                for(size_t i = 0; i < pts.size(); ++i) fastest = std::max(fastest, (pts[i] - o->lastPoints[i]).mag() / h);
            }
            o->lastPoints = pts;
            o->stillTime = fastest < sleepSpeed ? o->stillTime + h : 0;
            if(o->stillTime >= sleepTime){ o->stopMotion(); o->asleep = true; }
        }
    }
};

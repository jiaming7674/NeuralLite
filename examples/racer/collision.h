#ifndef __RACER_COLLISION_H__
#define __RACER_COLLISION_H__

// Car collisions with impulses (header-only, no raylib).
//
// A car is an oriented box (Vehicle::Corners). Contacts are box corners behind a wall
// segment, wall vertices inside a box (cars scraping the inside of a curved wall) and box
// corners inside another box. Each contact gets a normal impulse (restitution e) and a
// Coulomb friction impulse, solved as accumulated impulses over a few iterations; then
// the remaining overlap is pushed out. Because impulses act at the contact point, an
// off-centre hit also changes the yaw rate: cars spin off walls and each other.

#include <algorithm>
#include <cmath>
#include <vector>
#include "math2.h"
#include "track.h"
#include "vehicle.h"

namespace Racer
{
  struct CollisionParams
  {
    double wallRestitution = 0.3, wallFriction = 0.4;
    double carRestitution = 0.4, carFriction = 0.3;
    int iterations = 4;
    double slop = 0.01;          // m of overlap left alone (keeps resting contacts stable)
    double correction = 0.8;     // share of the remaining overlap removed per step
  };

  struct ContactPoint
  {
    Vec2 point, normal;   // normal pushes the (first) car out
    double depth = 0;
    double bias = 0;      // target normal velocity after the bounce
    double jn = 0, jt = 0;
  };

  struct CollisionResult
  {
    double impulse = 0;   // total normal impulse (N s)
    Vec2 point;           // contact with the largest impulse
    int contacts = 0;
  };

  namespace Detail
  {
    // Is `p` inside the car's box? Returns depth to the nearest face and that face's
    // outward normal (world).
    inline bool PointInBox(const Vehicle &car, Vec2 p, double &depth, Vec2 &normal)
    {
      Vec2 l = Rotate(p - car.Position(), -car.Yaw());
      double f = car.spec.BodyFront(), r = car.spec.BodyRear(), w = car.spec.bodyWidth / 2;
      if (l.x > f || l.x < -r || l.y > w || l.y < -w) return false;
      double d[4] = {f - l.x, l.x + r, w - l.y, l.y + w};
      Vec2 n[4] = {Vec2(1, 0), Vec2(-1, 0), Vec2(0, 1), Vec2(0, -1)};
      int k = (int)(std::min_element(d, d + 4) - d);
      depth = d[k];
      normal = Rotate(n[k], car.Yaw());
      return true;
    }

    inline double Mass(const Vehicle &car, Vec2 r, Vec2 n)
    {
      double rn = Cross(r, n);
      return car.InvMass() + rn * rn * car.InvInertia();
    }
  }

  // Corner/vertex contacts between one car and the track walls, resolved in place.
  inline CollisionResult CollideWalls(Vehicle &car, const Track &track, const CollisionParams &cp,
                                      std::vector<int> &scratch)
  {
    CollisionResult res;
    Vec2 corners[4];
    car.Corners(corners);
    Vec2 lo = corners[0], hi = corners[0];
    for (const Vec2 &c : corners) {
      lo = Vec2(std::min(lo.x, c.x), std::min(lo.y, c.y));
      hi = Vec2(std::max(hi.x, c.x), std::max(hi.y, c.y));
    }
    track.QueryWalls(lo - Vec2(0.5, 0.5), hi + Vec2(0.5, 0.5), scratch);
    if (scratch.empty()) return res;

    std::vector<ContactPoint> contacts;
    // car corners behind a wall
    for (const Vec2 &c : corners) {
      ContactPoint best;
      for (int id : scratch) {
        const WallSegment &w = track.walls[id];
        Vec2 e = w.b - w.a;
        double u = Dot(c - w.a, e) / Dot(e, e);
        if (u < -0.02 || u > 1.02) continue;
        double depth = Dot(w.a - c, w.normal);
        if (depth > 0 && depth < 2.0 && depth > best.depth) {
          best.depth = depth;
          best.normal = w.normal;
          best.point = c;
        }
      }
      if (best.depth > 0) contacts.push_back(best);
    }
    // wall vertices poking into the car's side
    for (int id : scratch) {
      const WallSegment &w = track.walls[id];
      double depth;
      Vec2 n;
      if (Detail::PointInBox(car, w.a, depth, n) && depth < 2.0) {
        ContactPoint c;
        c.point = w.a;
        c.normal = -n;
        c.depth = depth;
        contacts.push_back(c);
      }
    }
    if (contacts.empty()) return res;

    for (ContactPoint &c : contacts) {
      double vn = Dot(car.PointVelocity(c.point), c.normal);
      c.bias = vn < -1.0 ? -cp.wallRestitution * vn : 0.0;
    }
    for (int it = 0; it < cp.iterations; it++) {
      for (ContactPoint &c : contacts) {
        Vec2 r = c.point - car.Position();
        Vec2 v = car.PointVelocity(c.point);
        double vn = Dot(v, c.normal);
        double jn = (c.bias - vn) / Detail::Mass(car, r, c.normal);
        double old = c.jn;
        c.jn = std::max(0.0, old + jn);
        car.ApplyImpulse(c.point, c.normal * (c.jn - old));

        Vec2 t(-c.normal.y, c.normal.x);
        double vt = Dot(car.PointVelocity(c.point), t);
        double jt = -vt / Detail::Mass(car, r, t);
        double oldT = c.jt;
        c.jt = Clamp(oldT + jt, -cp.wallFriction * c.jn, cp.wallFriction * c.jn);
        car.ApplyImpulse(c.point, t * (c.jt - oldT));
      }
    }
    // push out of the wall
    Vec2 moved(0, 0);
    for (const ContactPoint &c : contacts) {
      double remaining = c.depth - Dot(moved, c.normal);
      if (remaining > cp.slop) {
        Vec2 d = c.normal * ((remaining - cp.slop) * cp.correction);
        car.Translate(d);
        moved += d;
      }
    }
    double strongest = -1;
    for (const ContactPoint &c : contacts) {
      res.contacts++;
      res.impulse += c.jn;
      if (c.jn > strongest) { strongest = c.jn; res.point = c.point; }
    }
    return res;
  }

  // Box-box contacts between two cars, resolved in place. The normal is the separating
  // axis of least overlap (SAT); contact points are the corners inside the other box.
  inline CollisionResult CollideCars(Vehicle &a, Vehicle &b, const CollisionParams &cp)
  {
    CollisionResult res;
    double reach = a.spec.BodyFront() + a.spec.BodyRear() + b.spec.BodyFront() + b.spec.BodyRear();
    Vec2 gap = a.Position() - b.Position();
    if (Dot(gap, gap) > reach * reach) return res;

    struct Box { Vec2 c, ax, ay; double hx, hy; };
    auto box = [](const Vehicle &v) {
      Box bx;
      bx.ax = Rotate(Vec2(1, 0), v.Yaw());
      bx.ay = Vec2(-bx.ax.y, bx.ax.x);
      bx.hx = (v.spec.BodyFront() + v.spec.BodyRear()) / 2;
      bx.hy = v.spec.bodyWidth / 2;
      bx.c = v.Position() + bx.ax * ((v.spec.BodyFront() - v.spec.BodyRear()) / 2);
      return bx;
    };
    Box A = box(a), B = box(b);
    Vec2 axes[4] = {A.ax, A.ay, B.ax, B.ay};
    double depth = 1e18;
    Vec2 normal;
    Vec2 d = A.c - B.c;
    for (const Vec2 &u : axes) {
      double ra = A.hx * std::fabs(Dot(A.ax, u)) + A.hy * std::fabs(Dot(A.ay, u));
      double rb = B.hx * std::fabs(Dot(B.ax, u)) + B.hy * std::fabs(Dot(B.ay, u));
      double dist = Dot(d, u);
      double overlap = ra + rb - std::fabs(dist);
      if (overlap <= 0) return res;   // separated
      if (overlap < depth) {
        depth = overlap;
        normal = dist >= 0 ? u : -u;   // from b towards a
      }
    }

    std::vector<ContactPoint> contacts;
    Vec2 ca[4], cb[4];
    a.Corners(ca);
    b.Corners(cb);
    double dd;
    Vec2 nn;
    for (const Vec2 &p : ca)
      if (Detail::PointInBox(b, p, dd, nn)) { ContactPoint c; c.point = p; contacts.push_back(c); }
    for (const Vec2 &p : cb)
      if (Detail::PointInBox(a, p, dd, nn)) { ContactPoint c; c.point = p; contacts.push_back(c); }
    if (contacts.empty()) {
      // edges cross without a corner inside: use the middle of the overlap
      ContactPoint c;
      c.point = (A.c + B.c) * 0.5;
      contacts.push_back(c);
    }
    for (ContactPoint &c : contacts) { c.normal = normal; c.depth = depth; }

    auto relVel = [&](Vec2 p) { return a.PointVelocity(p) - b.PointVelocity(p); };
    auto mass = [&](Vec2 p, Vec2 n) {
      return Detail::Mass(a, p - a.Position(), n) + Detail::Mass(b, p - b.Position(), n);
    };
    for (ContactPoint &c : contacts) {
      double vn = Dot(relVel(c.point), c.normal);
      c.bias = vn < -1.0 ? -cp.carRestitution * vn : 0.0;
    }
    for (int it = 0; it < cp.iterations; it++) {
      for (ContactPoint &c : contacts) {
        double vn = Dot(relVel(c.point), c.normal);
        double jn = (c.bias - vn) / mass(c.point, c.normal);
        double old = c.jn;
        c.jn = std::max(0.0, old + jn);
        Vec2 j = c.normal * (c.jn - old);
        a.ApplyImpulse(c.point, j);
        b.ApplyImpulse(c.point, -j);

        Vec2 t(-c.normal.y, c.normal.x);
        double vt = Dot(relVel(c.point), t);
        double jt = -vt / mass(c.point, t);
        double oldT = c.jt;
        c.jt = Clamp(oldT + jt, -cp.carFriction * c.jn, cp.carFriction * c.jn);
        Vec2 jf = t * (c.jt - oldT);
        a.ApplyImpulse(c.point, jf);
        b.ApplyImpulse(c.point, -jf);
      }
    }
    // separate along the normal, shared by inverse mass
    if (depth > cp.slop) {
      double wa = a.InvMass() / (a.InvMass() + b.InvMass());
      Vec2 push = normal * ((depth - cp.slop) * cp.correction);
      a.Translate(push * wa);
      b.Translate(-push * (1 - wa));
    }
    double strongest = -1;
    for (const ContactPoint &c : contacts) {
      res.contacts++;
      res.impulse += c.jn;
      if (c.jn > strongest) { strongest = c.jn; res.point = c.point; }
    }
    return res;
  }
}

#endif

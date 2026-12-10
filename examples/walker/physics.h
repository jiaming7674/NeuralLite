#ifndef __WALKER_PHYSICS_H__
#define __WALKER_PHYSICS_H__

// Minimal 2D rigid-body physics for articulated figures (header-only).
//
// Bodies are capsules (a segment with a radius). Revolute joints connect them, with
// optional angle limits and motor torques. Capsules collide with the ground (flat, or
// stairs made of treads and risers) with Coulomb friction: end-caps against any surface
// feature, capsule sides against step corners. Body-body collisions are ignored. Velocities are
// solved with sequential impulses and Baumgarte stabilisation (the Box2D approach),
// positions with semi-implicit Euler.
//
// Angle convention: a body with angle 0 points straight down (its "bottom" end is
// below its "top" end); positive angles rotate counter-clockwise.

#include <algorithm>
#include <cmath>
#include <vector>

namespace Physics
{
  struct Vec2
  {
    double x = 0, y = 0;
    Vec2() {}
    Vec2(double x, double y) : x(x), y(y) {}
    Vec2 operator+(const Vec2 &o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2 &o) const { return {x - o.x, y - o.y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    Vec2 &operator+=(const Vec2 &o) { x += o.x; y += o.y; return *this; }
    Vec2 &operator-=(const Vec2 &o) { x -= o.x; y -= o.y; return *this; }
  };

  inline double Dot(const Vec2 &a, const Vec2 &b) { return a.x * b.x + a.y * b.y; }
  inline double Cross(const Vec2 &a, const Vec2 &b) { return a.x * b.y - a.y * b.x; }
  inline Vec2 Cross(double w, const Vec2 &r) { return {-w * r.y, w * r.x}; }   // w x r
  inline Vec2 Rotate(const Vec2 &v, double a)
  {
    double c = cos(a), s = sin(a);
    return {c * v.x - s * v.y, s * v.x + c * v.y};
  }

  struct Body
  {
    Vec2 pos, vel;
    double angle = 0, angVel = 0;
    double length = 1, radius = 0.05;
    double invMass = 0, invInertia = 0;
    double torque = 0;   // accumulated for the next step, cleared afterwards

    // Local frame: the segment runs from (0, +L/2) (top) to (0, -L/2) (bottom).
    Vec2 WorldPoint(const Vec2 &local) const { return pos + Rotate(local, angle); }
    Vec2 Top() const { return WorldPoint({0, length / 2}); }
    Vec2 Bottom() const { return WorldPoint({0, -length / 2}); }
    Vec2 VelocityAt(const Vec2 &world) const { return vel + Cross(angVel, world - pos); }
  };

  struct Joint
  {
    int a, b;                // parent, child body index
    Vec2 localA, localB;     // anchor in each body's local frame
    double refAngle = 0;     // child.angle - parent.angle when the joint angle is 0
    double lower = -1e9, upper = 1e9;
    double maxTorque = 0;    // motor strength; Motor(u) applies u * maxTorque
    double damping = 0;      // passive viscous damping (N m s / rad)

    // Solver state carried between steps (warm starting).
    Vec2 impulse;
    double lowerImpulse = 0, upperImpulse = 0;
  };

  // Ground surface: a polyline of points with non-decreasing x. Equal x for two
  // consecutive points makes a vertical riser (stairs); different heights make a
  // slope. The surface extends flat beyond the first and last point. An empty
  // terrain is flat ground at y = 0.
  class Terrain
  {
  public:
    std::vector<Vec2> points;

    void Clear() { points.clear(); }
    bool Flat() const { return points.empty(); }

    // Next point of the surface: a straight (possibly sloped) segment from the last one.
    void AddPoint(double x, double y) { points.push_back({x, y}); }

    // A stair step starting at x: a vertical riser to `height`, then flat until the next point.
    void AddStep(double x, double height)
    {
      if (!points.empty()) points.push_back({x, points.back().y});
      points.push_back({x, height});
    }

    double Height(double x) const
    {
      if (points.empty()) return 0.0;
      if (x < points.front().x) return points.front().y;
      if (x >= points.back().x) return points.back().y;
      // Last point with px <= x (the top of a riser at exactly x), and the next one.
      size_t k = std::upper_bound(points.begin(), points.end(), x,
                                  [](double v, const Vec2 &q) { return v < q.x; }) - points.begin() - 1;
      const Vec2 &a = points[k], &b = points[k + 1];
      return a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x);
    }

    // Closest point of the surface to p, searching segments within `range` in x.
    // Returns the signed distance (negative when p is below the surface); `normal`
    // points from the surface towards the outside (the side p should be on).
    double Closest(const Vec2 &p, double range, Vec2 *point, Vec2 *normal) const
    {
      if (points.empty()) {
        *point = {p.x, 0.0};
        *normal = {0, 1};
        return p.y;
      }
      double best = 1e18;
      Vec2 bestQ = {p.x, Height(p.x)};
      auto consider = [&](const Vec2 &a, const Vec2 &b) {
        Vec2 ab = b - a;
        double t = std::clamp(Dot(p - a, ab) / std::max(1e-12, Dot(ab, ab)), 0.0, 1.0);
        Vec2 q = a + ab * t, d = p - q;
        double dist2 = Dot(d, d);
        if (dist2 < best) { best = dist2; bestQ = q; }
      };
      double lo = p.x - range, hi = p.x + range;
      // Flat extensions beyond the ends.
      if (lo < points.front().x) consider({std::min(lo, points.front().x) - 1, points.front().y}, points.front());
      if (hi > points.back().x) consider(points.back(), {std::max(hi, points.back().x) + 1, points.back().y});
      size_t k = std::lower_bound(points.begin(), points.end(), lo,
                                  [](const Vec2 &q, double v) { return q.x < v; }) - points.begin();
      if (k > 0) k--;
      for (; k + 1 < points.size() && points[k].x <= hi; k++) consider(points[k], points[k + 1]);

      double dist = std::sqrt(best);
      bool below = p.y < Height(p.x);
      Vec2 d = below ? bestQ - p : p - bestQ;
      *point = bestQ;
      *normal = dist > 1e-9 ? d * (1.0 / dist) : Vec2(0, 1);
      return below ? -dist : dist;
    }

    // Convex corners (riser tops, crests of slopes) with x in [x0, x1].
    template <class F> void ForEachCorner(double x0, double x1, F f) const
    {
      size_t k = std::lower_bound(points.begin(), points.end(), x0,
                                  [](const Vec2 &q, double v) { return q.x < v; }) - points.begin();
      for (; k < points.size() && points[k].x <= x1; k++) {
        // The surface continues flat beyond both ends.
        Vec2 in = k > 0 ? points[k] - points[k - 1] : Vec2(1, 0);
        Vec2 out = k + 1 < points.size() ? points[k + 1] - points[k] : Vec2(1, 0);
        if (Cross(in, out) < -1e-12) f(points[k]);   // the surface turns clockwise: a convex edge
      }
    }
  };

  class World
  {
  public:
    std::vector<Body> bodies;
    std::vector<Joint> joints;
    Terrain terrain;
    Vec2 gravity = {0, -9.81};
    double friction = 0.9;
    int velocityIterations = 20;
    double baumgarte = 0.2;
    double slop = 0.002;   // allowed penetration / joint error before correction kicks in

    // Mouse spring: while dragBody >= 0, a damped spring pulls the body's local point
    // dragLocal towards dragTarget on every step (force capped at dragMaxForce).
    int dragBody = -1;
    Vec2 dragLocal, dragTarget;
    double dragStiffness = 8000, dragDamping = 200, dragMaxForce = 2000;

    // Capsule of uniform density; returns its index.
    int AddBody(Vec2 pos, double angle, double length, double radius, double mass)
    {
      Body b;
      b.pos = pos;
      b.angle = angle;
      b.length = length;
      b.radius = radius;
      b.invMass = 1.0 / mass;
      b.invInertia = 1.0 / (mass * (length * length / 12.0 + radius * radius / 2.0));
      bodies.push_back(b);
      return (int)bodies.size() - 1;
    }

    // Joins parent's bottom end to child's top end (the usual limb chain).
    int AddJoint(int parent, int child, double refAngle, double lower, double upper,
                 double maxTorque, double damping)
    {
      Joint j;
      j.a = parent;
      j.b = child;
      j.localA = {0, -bodies[parent].length / 2};
      j.localB = {0, bodies[child].length / 2};
      j.refAngle = refAngle;
      j.lower = lower;
      j.upper = upper;
      j.maxTorque = maxTorque;
      j.damping = damping;
      joints.push_back(j);
      return (int)joints.size() - 1;
    }

    double JointAngle(int j) const
    {
      const Joint &jt = joints[j];
      return bodies[jt.b].angle - bodies[jt.a].angle - jt.refAngle;
    }

    double JointSpeed(int j) const
    {
      const Joint &jt = joints[j];
      return bodies[jt.b].angVel - bodies[jt.a].angVel;
    }

    // Motor command u in [-1, 1] for the next Step (opposite torques on the two bodies).
    void Motor(int j, double u)
    {
      const Joint &jt = joints[j];
      double t = std::clamp(u, -1.0, 1.0) * jt.maxTorque;
      bodies[jt.b].torque += t;
      bodies[jt.a].torque -= t;
    }

    // Instantaneous push at a world point (N s).
    void ApplyImpulse(int i, const Vec2 &worldPoint, const Vec2 &impulse)
    {
      Body &b = bodies[i];
      b.vel += impulse * b.invMass;
      b.angVel += b.invInertia * Cross(worldPoint - b.pos, impulse);
    }

    // Closest body to a world point (distance to its capsule surface, at most maxDist),
    // or -1. localOut receives the grabbed point on the body's axis in its local frame.
    int Pick(const Vec2 &p, double maxDist, Vec2 *localOut) const
    {
      int best = -1;
      double bestDist = maxDist;
      for (size_t i = 0; i < bodies.size(); i++) {
        const Body &b = bodies[i];
        Vec2 a = b.Top(), z = b.Bottom(), az = z - a;
        double t = std::clamp(Dot(p - a, az) / std::max(1e-12, Dot(az, az)), 0.0, 1.0);
        Vec2 q = a + az * t, d = p - q;
        double dist = std::sqrt(Dot(d, d)) - b.radius;
        if (dist < bestDist) {
          bestDist = dist;
          best = (int)i;
          if (localOut) *localOut = Rotate(q - b.pos, -b.angle);
        }
      }
      return best;
    }

    // True if either end-cap of the body touches the ground.
    bool OnGround(int i, double tolerance = 0.01) const
    {
      const Body &b = bodies[i];
      Vec2 q, n;
      double d = std::min(terrain.Closest(b.Top(), b.radius + 0.1, &q, &n),
                          terrain.Closest(b.Bottom(), b.radius + 0.1, &q, &n));
      return d - b.radius < tolerance;
    }

    void Step(double dt)
    {
      // External forces, motor torques and joint damping.
      for (Body &b : bodies) {
        if (b.invMass == 0) continue;
        b.vel += gravity * dt;
        b.angVel += b.torque * b.invInertia * dt;
        b.torque = 0;
      }
      if (dragBody >= 0 && dragBody < (int)bodies.size()) {
        const Body &b = bodies[dragBody];
        Vec2 p = b.WorldPoint(dragLocal);
        Vec2 f = (dragTarget - p) * dragStiffness - b.VelocityAt(p) * dragDamping;
        double mag = std::sqrt(Dot(f, f));
        if (mag > dragMaxForce) f = f * (dragMaxForce / mag);
        ApplyImpulse(dragBody, p, f * dt);
      }
      for (const Joint &j : joints) {
        if (j.damping <= 0) continue;
        Body &A = bodies[j.a], &B = bodies[j.b];
        // Implicit damping of the relative spin, so large coefficients stay stable.
        double k = 1.0 / (A.invInertia + B.invInertia);
        double rel = B.angVel - A.angVel;
        double impulse = -rel * (1.0 - 1.0 / (1.0 + j.damping * dt * (A.invInertia + B.invInertia))) * k;
        A.angVel -= impulse * A.invInertia;
        B.angVel += impulse * B.invInertia;
      }

      BuildContacts();
      WarmStart();

      for (int it = 0; it < velocityIterations; it++) {
        for (size_t j = 0; j < joints.size(); j++) SolveLimit(j, dt);
        for (Joint &j : joints) SolvePoint(j, dt);
        for (Contact &c : m_contacts) SolveContact(c, dt);
      }

      // Remember contact impulses by (body, end) for the next step.
      m_prevContact.assign(bodies.size() * kContactSlots, {0.0, 0.0});
      for (const Contact &c : m_contacts) m_prevContact[c.key] = {c.normalImpulse, c.tangentImpulse};

      for (Body &b : bodies) {
        b.pos += b.vel * dt;
        b.angle += b.angVel * dt;
      }
    }

  private:
    struct Contact
    {
      int body;
      int key;             // body * kContactSlots + slot (0 top cap, 1 bottom cap, 2 side vs corner)
      Vec2 point;          // on the ground surface
      Vec2 normal;         // from the ground towards the body
      double penetration;
      double normalImpulse, tangentImpulse;
    };
    static constexpr int kContactSlots = 3;
    std::vector<Contact> m_contacts;
    std::vector<std::pair<double, double>> m_prevContact;   // normal, tangent impulse per key

    static void ApplyImpulse(Body &b, const Vec2 &r, const Vec2 &P)
    {
      b.vel += P * b.invMass;
      b.angVel += b.invInertia * Cross(r, P);
    }

    // Re-applies last step's impulses so the iterative solver starts near the answer.
    void WarmStart()
    {
      for (Joint &j : joints) {
        Body &A = bodies[j.a], &B = bodies[j.b];
        Vec2 rA = Rotate(j.localA, A.angle), rB = Rotate(j.localB, B.angle);
        ApplyImpulse(A, rA, j.impulse * -1.0);
        ApplyImpulse(B, rB, j.impulse);
        double lim = j.lowerImpulse + j.upperImpulse;
        A.angVel -= lim * A.invInertia;
        B.angVel += lim * B.invInertia;
      }
      for (Contact &c : m_contacts) {
        Body &b = bodies[c.body];
        Vec2 t = {c.normal.y, -c.normal.x};
        ApplyImpulse(b, c.point - b.pos, c.normal * c.normalImpulse + t * c.tangentImpulse);
      }
    }

    void BuildContacts()
    {
      m_contacts.clear();
      if (m_prevContact.size() != bodies.size() * kContactSlots) {
        m_prevContact.assign(bodies.size() * kContactSlots, {0.0, 0.0});
      }
      auto add = [&](int body, int slot, const Vec2 &point, const Vec2 &normal, double pen) {
        int key = body * kContactSlots + slot;
        m_contacts.push_back({body, key, point, normal, pen, m_prevContact[key].first, m_prevContact[key].second});
      };
      for (size_t i = 0; i < bodies.size(); i++) {
        const Body &b = bodies[i];
        Vec2 ends[2] = {b.Top(), b.Bottom()};
        // End-caps against the nearest surface feature (tread, riser or corner).
        for (int e = 0; e < 2; e++) {
          Vec2 q, n;
          double pen = b.radius - terrain.Closest(ends[e], b.radius + 0.05, &q, &n);
          if (pen > -0.005) add((int)i, e, q, n, pen);   // small margin so resting contacts don't flicker
        }
        // The capsule's side against step corners (e.g. a shin resting on a step edge).
        if (!terrain.Flat()) {
          double x0 = std::min(ends[0].x, ends[1].x) - b.radius, x1 = std::max(ends[0].x, ends[1].x) + b.radius;
          double deepest = -0.005;
          Vec2 bestQ, bestN;
          terrain.ForEachCorner(x0, x1, [&](const Vec2 &c) {
            Vec2 az = ends[1] - ends[0];
            double t = Dot(c - ends[0], az) / std::max(1e-12, Dot(az, az));
            if (t <= 0 || t >= 1) return;   // the end-caps cover these
            Vec2 onAxis = ends[0] + az * t, d = onAxis - c;
            double dist = std::sqrt(Dot(d, d));
            double pen = b.radius - dist;
            if (pen > deepest && dist > 1e-9) {
              deepest = pen;
              bestQ = c;
              bestN = d * (1.0 / dist);
            }
          });
          if (deepest > -0.005) add((int)i, 2, bestQ, bestN, deepest);
        }
      }
    }

    // Keeps the two anchors together (2D point constraint).
    void SolvePoint(Joint &j, double dt)
    {
      Body &A = bodies[j.a], &B = bodies[j.b];
      Vec2 rA = Rotate(j.localA, A.angle), rB = Rotate(j.localB, B.angle);
      double mA = A.invMass, mB = B.invMass, iA = A.invInertia, iB = B.invInertia;

      double k11 = mA + mB + iA * rA.y * rA.y + iB * rB.y * rB.y;
      double k12 = -iA * rA.x * rA.y - iB * rB.x * rB.y;
      double k22 = mA + mB + iA * rA.x * rA.x + iB * rB.x * rB.x;
      double det = k11 * k22 - k12 * k12;
      if (det == 0) return;

      Vec2 cdot = (B.vel + Cross(B.angVel, rB)) - (A.vel + Cross(A.angVel, rA));
      Vec2 error = (B.pos + rB) - (A.pos + rA);
      Vec2 rhs = cdot + error * (baumgarte / dt);

      // impulse = -K^-1 rhs
      Vec2 P = {-(k22 * rhs.x - k12 * rhs.y) / det, -(-k12 * rhs.x + k11 * rhs.y) / det};
      j.impulse += P;
      A.vel -= P * mA;
      A.angVel -= iA * Cross(rA, P);
      B.vel += P * mB;
      B.angVel += iB * Cross(rB, P);
    }

    // Angle limits as two one-sided velocity constraints. They are speculative: while
    // the joint is inside its range, the relative spin is capped so this step can't
    // cross the limit; once outside, Baumgarte pushes it back.
    void SolveLimit(size_t index, double dt)
    {
      Joint &j = joints[index];
      double &lowerImpulse = j.lowerImpulse, &upperImpulse = j.upperImpulse;
      Body &A = bodies[j.a], &B = bodies[j.b];
      double k = A.invInertia + B.invInertia;
      if (k == 0) return;
      double q = JointAngle((int)index);

      auto apply = [&](double lambda) {
        A.angVel -= lambda * A.invInertia;
        B.angVel += lambda * B.invInertia;
      };

      if (j.lower > -1e8) {
        double C = q - j.lower;   // >= 0 inside the range
        double minRel = C > 0 ? -C / dt : (baumgarte / dt) * std::max(0.0, -C - slop);
        double lambda = (minRel - (B.angVel - A.angVel)) / k;
        double old = lowerImpulse;
        lowerImpulse = std::max(0.0, old + lambda);
        apply(lowerImpulse - old);
      }
      if (j.upper < 1e8) {
        double C = j.upper - q;   // >= 0 inside the range
        double maxRel = C > 0 ? C / dt : -(baumgarte / dt) * std::max(0.0, -C - slop);
        double lambda = (maxRel - (B.angVel - A.angVel)) / k;
        double old = upperImpulse;
        upperImpulse = std::min(0.0, old + lambda);
        apply(upperImpulse - old);
      }
    }

    void SolveContact(Contact &c, double dt)
    {
      Body &b = bodies[c.body];
      Vec2 r = c.point - b.pos;
      Vec2 n = c.normal, t = {n.y, -n.x};

      // Normal: no approaching velocity, push out penetration beyond the slop.
      double rn = Cross(r, n);
      double kn = b.invMass + b.invInertia * rn * rn;
      double vn = Dot(b.VelocityAt(c.point), n);
      double bias = (baumgarte / dt) * std::max(0.0, c.penetration - slop);
      double dn = (bias - vn) / kn;
      double oldN = c.normalImpulse;
      c.normalImpulse = std::max(0.0, oldN + dn);
      dn = c.normalImpulse - oldN;
      ApplyImpulse(b, r, n * dn);

      // Friction, bounded by the normal impulse.
      double rt = Cross(r, t);
      double kt = b.invMass + b.invInertia * rt * rt;
      double vt = Dot(b.VelocityAt(c.point), t);
      double dtI = -vt / kt;
      double maxF = friction * c.normalImpulse;
      double oldT = c.tangentImpulse;
      c.tangentImpulse = std::clamp(oldT + dtI, -maxF, maxF);
      dtI = c.tangentImpulse - oldT;
      ApplyImpulse(b, r, t * dtI);
    }
  };
}

#endif

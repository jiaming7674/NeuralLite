#ifndef __RACER_MATH2_H__
#define __RACER_MATH2_H__

// Small 2D vector helpers for the racer physics (no raylib dependency, so headless
// training and the --check tests don't touch the renderer).
//
// Physics plane: x forward/east, y left/north, yaw counter-clockwise from +x.
// Body frame: x towards the nose, y towards the left side.

#include <cmath>

namespace Racer
{
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kGravity = 9.81;

  struct Vec2
  {
    double x = 0, y = 0;
    Vec2() {}
    Vec2(double x, double y) : x(x), y(y) {}
    Vec2 operator+(const Vec2 &o) const { return {x + o.x, y + o.y}; }
    Vec2 operator-(const Vec2 &o) const { return {x - o.x, y - o.y}; }
    Vec2 operator-() const { return {-x, -y}; }
    Vec2 operator*(double s) const { return {x * s, y * s}; }
    Vec2 &operator+=(const Vec2 &o) { x += o.x; y += o.y; return *this; }
    Vec2 &operator-=(const Vec2 &o) { x -= o.x; y -= o.y; return *this; }
    double Length() const { return std::sqrt(x * x + y * y); }
  };

  inline double Dot(const Vec2 &a, const Vec2 &b) { return a.x * b.x + a.y * b.y; }
  inline double Cross(const Vec2 &a, const Vec2 &b) { return a.x * b.y - a.y * b.x; }
  inline Vec2 Cross(double w, const Vec2 &r) { return {-w * r.y, w * r.x}; }   // w x r
  inline Vec2 Rotate(const Vec2 &v, double a)
  {
    double c = std::cos(a), s = std::sin(a);
    return {c * v.x - s * v.y, s * v.x + c * v.y};
  }
  inline double Clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
  inline double Sign(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }
  // Move `v` towards `target` by at most `step`.
  inline double Approach(double v, double target, double step)
  {
    if (v < target) return std::fmin(v + step, target);
    return std::fmax(v - step, target);
  }
}

#endif

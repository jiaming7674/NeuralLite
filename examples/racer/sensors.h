#ifndef __RACER_SENSORS_H__
#define __RACER_SENSORS_H__

// What a driver (the AI) can sense (header-only, no raylib):
//   * range-finder rays fanned around the heading, hitting walls or other cars,
//   * centre-line points ahead on the track, in the car's own frame.
// Ray directions and distances are measured from the centre of gravity.

#include <algorithm>
#include <cmath>
#include <vector>
#include "world.h"

namespace Racer
{
  enum class RayHit { None = 0, Wall = 1, Car = 2 };

  struct SensorConfig
  {
    int frontRays = 13;           // spread evenly over +-frontSpread
    double frontSpread = kPi / 2;
    std::vector<double> frontAngles;   // if set: exactly these (rad) instead of frontRays / frontSpread
    std::vector<double> rearRays = {kPi * 5 / 6, -kPi * 5 / 6};   // looking back over the shoulders
    double range = 120.0;         // m
    int aheadPoints = 8;          // centre-line samples ahead ...
    double aheadSpacing = 12.0;   // ... this far apart (m)
    std::vector<double> farDistances = {144, 210, 288};   // further samples, for braking from high speed (m)
    bool seeCars = true;
  };

  struct SensorReading
  {
    std::vector<double> angle;    // ray angle relative to the heading (rad, + left)
    std::vector<double> distance; // m, `range` when nothing was hit
    std::vector<RayHit> hit;
    std::vector<int> hitCar;      // index of the car hit, or -1
    std::vector<Vec2> ahead;      // centre-line points ahead, car frame (x forward, y left)
    std::vector<Vec2> far;        // the same at farDistances
    std::vector<double> curvature;// track curvature at those points (1/m)
  };

  // Distance along a unit ray to a car's box, or 1e18 if missed (or starting inside).
  inline double RayCar(Vec2 o, Vec2 d, const Vehicle &car)
  {
    Vec2 lo = Rotate(o - car.Position(), -car.Yaw()), ld = Rotate(d, -car.Yaw());
    double mn[2] = {-car.spec.BodyRear(), -car.spec.bodyWidth / 2};
    double mx[2] = {car.spec.BodyFront(), car.spec.bodyWidth / 2};
    double org[2] = {lo.x, lo.y}, dir[2] = {ld.x, ld.y};
    double t0 = 0, t1 = 1e18;
    for (int k = 0; k < 2; k++) {
      if (std::fabs(dir[k]) < 1e-12) {
        if (org[k] < mn[k] || org[k] > mx[k]) return 1e18;
        continue;
      }
      double a = (mn[k] - org[k]) / dir[k], b = (mx[k] - org[k]) / dir[k];
      if (a > b) std::swap(a, b);
      t0 = std::max(t0, a);
      t1 = std::min(t1, b);
      if (t0 > t1) return 1e18;
    }
    return t0 > 0 ? t0 : 1e18;
  }

  inline SensorReading ReadSensors(const World &w, int index, const SensorConfig &cfg = SensorConfig())
  {
    SensorReading r;
    const Vehicle &car = w.cars[index];
    Vec2 o = car.Position();
    std::vector<double> angles;
    if (!cfg.frontAngles.empty()) angles = cfg.frontAngles;
    else for (int i = 0; i < cfg.frontRays; i++)
      angles.push_back(cfg.frontRays == 1 ? 0.0 : cfg.frontSpread * (2.0 * i / (cfg.frontRays - 1) - 1.0));
    for (double a : cfg.rearRays) angles.push_back(a);

    for (double a : angles) {
      Vec2 d = Rotate(Vec2(1, 0), car.Yaw() + a);
      double best = w.track.Raycast(o, d, cfg.range);
      RayHit hit = best < cfg.range ? RayHit::Wall : RayHit::None;
      int who = -1;
      if (cfg.seeCars) {
        for (size_t j = 0; j < w.cars.size(); j++) {
          if ((int)j == index) continue;
          Vec2 gap = w.cars[j].Position() - o;
          if (Dot(gap, gap) > (best + 6) * (best + 6)) continue;
          double t = RayCar(o, d, w.cars[j]);
          if (t < best) { best = t; hit = RayHit::Car; who = (int)j; }
        }
      }
      r.angle.push_back(a);
      r.distance.push_back(std::min(best, cfg.range));
      r.hit.push_back(hit);
      r.hitCar.push_back(who);
    }

    const CarStatus &st = w.status[index];
    for (int k = 1; k <= cfg.aheadPoints; k++) {
      double s = st.s + k * cfg.aheadSpacing;
      Vec2 p = w.track.PointAt(s, 0);
      r.ahead.push_back(Rotate(p - o, -car.Yaw()));
      int idx = st.hint + (int)std::round(k * cfg.aheadSpacing / Track::kSpacing);
      r.curvature.push_back(w.track.At(idx).curvature);
    }
    for (double d : cfg.farDistances) r.far.push_back(Rotate(w.track.PointAt(st.s + d, 0) - o, -car.Yaw()));
    return r;
  }
}

#endif

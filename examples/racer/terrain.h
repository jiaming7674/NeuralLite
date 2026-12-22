#ifndef __RACER_TERRAIN_H__
#define __RACER_TERRAIN_H__

// Shape of the land around the circuit (scenery only: the physics is flat). It is flat out
// to `inner` metres from the centre, then rises through grassy hills and wooded mountains
// to an alpine range, so nearer ridges hide parts of the ones behind.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "math2.h"

namespace Racer
{
  // Smooth noise in 0..1 with one random value per unit cell.
  inline double ValueNoise(double x, double y, uint32_t seed)
  {
    double fx = std::floor(x), fy = std::floor(y);
    auto corner = [&](int dx, int dy) {
      uint32_t h = seed + (uint32_t)((int)fx + dx) * 374761393u + (uint32_t)((int)fy + dy) * 668265263u;
      h = (h ^ (h >> 13)) * 1274126177u;
      h = (h ^ (h >> 16)) * 2246822519u;
      return ((h ^ (h >> 13)) & 0xffffff) / double(0xffffff);
    };
    double u = x - fx, v = y - fy;
    u = u * u * (3 - 2 * u);
    v = v * v * (3 - 2 * v);
    double a = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * u;
    double b = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * u;
    return a + (b - a) * v;
  }

  // Sum of noise at doubling frequencies, 0..1. `ridged` folds it into sharp crests.
  inline double FractalNoise(Vec2 p, int octaves, bool ridged, uint32_t seed)
  {
    double sum = 0, weight = 1, total = 0;
    for (int i = 0; i < octaves; i++) {
      double n = ValueNoise(p.x, p.y, seed + 1013u * i);
      if (ridged) {
        n = 1 - std::fabs(2 * n - 1);
        n *= n;
      }
      sum += n * weight;
      total += weight;
      weight *= 0.5;
      p = Rotate(p, 0.6) * 2.03;   // turned, so the cells of the octaves don't line up
    }
    return sum / total;
  }

  struct Landscape
  {
    Vec2 centre;
    double inner = 600;         // flat up to here (m from the centre)
    double depth = 2900;        // width of the ring of hills and mountains
    uint32_t seed = 1;

    static double Rise(double d, double from, double to)
    {
      double t = std::clamp((d - from) / (to - from), 0.0, 1.0);
      return t * t * (3 - 2 * t);
    }

    double Height(Vec2 p) const
    {
      double d = (p - centre).Length() - inner;
      if (d <= 0) return 0;
      double hills = 50 * Rise(d, 0, 450) * (0.15 + FractalNoise(p * (1 / 260.0), 3, false, seed));
      double woods = 190 * Rise(d, 350, 1100) * FractalNoise(p * (1 / 620.0), 4, true, seed + 77);
      double alps = 620 * Rise(d, 1000, 2100) * FractalNoise(p * (1 / 1000.0), 5, true, seed + 191);
      return hills + woods + alps;
    }
  };
}

#endif

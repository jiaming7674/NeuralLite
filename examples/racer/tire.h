#ifndef __RACER_TIRE_H__
#define __RACER_TIRE_H__

// Tire model: a simplified Pacejka "magic formula" used on the combined, normalised slip.
//
//   sx = slip ratio / peak slip ratio,  sy = tan(slip angle) / tan(peak slip angle)
//   s  = |(sx, sy)|,   F = D * sin(C * atan(B * s)),   B = tan(pi / (2C))  (peak at s = 1)
//   Fx = F * sx / s,   Fy = -F * sy / s
//
// Because longitudinal and lateral slip share one friction budget, a rear wheel spinning
// under power (large sx) loses most of its side grip: that is where power oversteer and
// drifting come from. Past the peak the force falls to sin(C*pi/2) of it (~0.71 for C=1.5),
// so a sliding tire grips less than one at the limit. D = mu * Fz with load sensitivity:
// mu falls as the load rises, so the axle that takes more load transfer loses grip first.

#include <algorithm>
#include <cmath>
#include "math2.h"

namespace Racer
{
  struct TireParams
  {
    double mu = 1.05;                // peak friction coefficient at the nominal load
    double slipRatioPeak = 0.10;     // slip ratio at peak longitudinal force
    double slipAnglePeak = 0.14;     // slip angle (rad) at peak lateral force (~8 deg)
    double shapeC = 1.5;             // fall-off past the peak: sliding grip = sin(C*pi/2)
    double loadSensitivity = 0.10;   // mu lost per +100% load over the nominal load
    double nominalLoad = 3200.0;     // N
    double lowSpeed = 2.0;           // m/s floor of the slip denominators (avoids 0/0 at rest)
  };

  struct TireOutput
  {
    double fx = 0, fy = 0;      // wheel frame: x along the rolling direction, y to the left
    double slipRatio = 0;       // (wheel speed - ground speed) / |ground speed|
    double slipAngle = 0;       // rad, atan2(lateral, |longitudinal|) of the contact velocity
    double slip = 0;            // normalised combined slip s (> 1 means past the peak)
    double peak = 0;            // D, the most force this tire can give right now
  };

  inline double TirePeakForce(const TireParams &p, double fz, double surfaceMu = 1.0)
  {
    if (fz <= 0) return 0;
    double mu = p.mu * (1.0 - p.loadSensitivity * (fz - p.nominalLoad) / p.nominalLoad);
    mu = std::max(mu, 0.3 * p.mu);
    return mu * fz * surfaceMu;
  }

  // vx, vy: contact-patch velocity over the ground in the wheel frame.
  // wheelSpeed: omega * radius (surface speed of the tread).
  inline TireOutput ComputeTire(const TireParams &p, double fz, double vx, double vy,
                                double wheelSpeed, double surfaceMu = 1.0)
  {
    TireOutput o;
    double den = std::max(std::fabs(vx), p.lowSpeed);
    double kappa = (wheelSpeed - vx) / den;
    double tanA = vy / den;
    o.slipRatio = kappa;
    o.slipAngle = std::atan2(vy, std::fabs(vx));
    o.peak = TirePeakForce(p, fz, surfaceMu);

    double sx = kappa / p.slipRatioPeak;
    double sy = tanA / std::tan(p.slipAnglePeak);
    double s = std::sqrt(sx * sx + sy * sy);
    o.slip = s;
    if (s < 1e-12 || o.peak <= 0) return o;

    const double C = p.shapeC;
    const double B = std::tan(kPi / (2.0 * C));
    double f = o.peak * std::sin(C * std::atan(B * s));
    o.fx = f * sx / s;
    o.fy = -f * sy / s;
    return o;
  }
}

#endif

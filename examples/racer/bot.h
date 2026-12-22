#ifndef __RACER_BOT_H__
#define __RACER_BOT_H__

// Scripted driver (header-only). Steering: curvature feed-forward with understeer
// compensation, plus the angle between the direction of travel and the track (this also
// counter-steers slides), plus a pull towards its lane. Speed: the limit from the
// curvature ahead (v = sqrt(mu g / |k|), reduced by the distance left to brake), easing off
// the throttle while sliding. A test driver, a spectator field and later a race opponent.

#include <algorithm>
#include <cmath>
#include "world.h"

namespace Racer
{
  struct BotDriver
  {
    double skill = 1.0;      // scales cornering and braking limits
    double lane = 0.0;       // preferred lateral offset (m, + left)
    double lateralGrip = 0.78; // share of g it plans to corner with
    double brakeDecel = 6.0;   // m/s^2 it plans to brake with
    // Steadier hands, for teaching (off by default: the stock bot over-corrects a small
    // heading error above ~110 km/h and can weave itself into a spin).
    double yawDamping = 0.0;   // s, steering against yaw rate beyond what the corner needs
    double calmSpeed = 0.0;    // m/s, > 0: heading gain falls as 1 / (1 + (v / calmSpeed)^2)

    Controls Drive(const World &w, int carIndex) const
    {
      const Vehicle &car = w.cars[carIndex];
      const CarStatus &st = w.status[carIndex];
      const Track &t = w.track;
      double v = std::max(0.0, car.ForwardSpeed());

      // steering: curvature feed-forward (with understeer compensation), plus the
      // error between the direction of travel and the track ahead, plus lane offset
      double preview = 3.0 + 0.3 * v;
      int ahead = st.hint + (int)std::round(preview / Track::kSpacing);
      double kappa = t.At(ahead).curvature;
      Vec2 tangent;
      t.PointAt(st.s + preview * 0.5, 0, &tangent);
      Vec2 vel = car.Velocity();
      double course = vel.Length() > 1.0 ? std::atan2(vel.y, vel.x) : car.Yaw();
      double headingErr = std::remainder(std::atan2(tangent.y, tangent.x) - course, 2 * kPi);
      double angle = std::atan(car.spec.wheelbase * kappa) * (1.0 + v * v / 1600.0)
                   + 0.9 * headingErr / (calmSpeed > 0 ? 1.0 + v * v / (calmSpeed * calmSpeed) : 1.0)
                   - yawDamping * (car.YawRate() - v * t.At(st.hint).curvature)
                   + std::atan(0.6 * (lane - st.lateral) / (v + 3.0));
      double slip = car.BodySlip();

      // speed: the slowest corner ahead, given the distance left to brake for it
      double mu = lateralGrip * skill * kGravity, decel = brakeDecel * skill;
      double horizon = v * v / (2 * decel) + 30;
      double limit = 1e9;
      for (double ds = 0; ds < horizon; ds += Track::kSpacing) {
        int idx = st.hint + (int)std::round(ds / Track::kSpacing);
        double k = std::fabs(t.At(idx).curvature);
        double vCorner = k > 1e-6 ? std::sqrt(mu / k) : 1e9;
        limit = std::min(limit, std::sqrt(vCorner * vCorner + 2 * decel * ds));
      }
      Controls c;
      c.steer = Clamp(angle / car.spec.maxSteer, -1, 1);
      double err = limit - v;
      c.throttle = Clamp(0.3 + err * 0.4, 0, 1);
      c.brake = Clamp(-err * 0.25, 0, 1);
      if (c.brake > 0) c.throttle = 0;
      // gentle on the throttle while sliding
      // (above walking pace: creeping on full lock the body slip angle is large but harmless)
      if (v > 5.0 && std::fabs(slip) > 0.06) c.throttle = std::min(c.throttle, std::max(0.0, 0.5 - 4 * std::fabs(slip)));
      c.throttle = std::min(c.throttle, TractionLimit(car));
      return c;
    }

    // Throttle the rear tires can take (a driver feeding in the power, not a TCS): the
    // grip left over from cornering on the rear axle over the drive force at full throttle,
    // cut further while the rear wheels already spin.
    static double TractionLimit(const Vehicle &car)
    {
      const CarSpec &s = car.spec;
      Vec2 acc = car.Acceleration();
      double m = s.mass, L = s.wheelbase;
      double fzRear = m * (kGravity * s.cgToFront + acc.x * s.cgHeight) / L;
      double fyRear = m * std::fabs(acc.y) * s.cgToFront / L;
      double mu = CarSpec::RearTire().mu * 0.5 * (car.surface[RL].mu + car.surface[RR].mu);
      double budget = 0.9 * mu * std::max(0.0, fzRear);
      double fxAvail = std::sqrt(std::max(0.0, budget * budget - fyRear * fyRear));
      double drive = car.EngineTorque(std::max(car.Rpm(), s.engine.idleRpm)) * std::fabs(car.GearRatio()) / s.wheelRadius;
      double cap = drive > 1 ? fxAvail / drive : 1.0;
      double spin = 0.5 * (car.GetWheel(RL).tire.slipRatio + car.GetWheel(RR).tire.slipRatio);
      if (spin > 0.10) cap *= std::max(0.0, 1.0 - (spin - 0.10) / 0.10);
      return Clamp(cap, 0.15, 1.0);
    }
  };
}

#endif

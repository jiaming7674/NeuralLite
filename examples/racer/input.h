#ifndef __RACER_INPUT_H__
#define __RACER_INPUT_H__

// Turning on/off keys into analogue driver inputs (no raylib: the caller reads the keys).
//
// Keyboard: holding a key ramps the value up, releasing lets it fall back; steering
// self-centres, ramps slower at speed (so a tap at 150 km/h doesn't throw the car
// sideways) and counter-steers quickly (pressing the other way first snaps through
// the centre). Holding the "fine" key halves the throttle and steering limits.
// Gamepad: sticks and triggers already are analogue; only a dead zone is applied.

#include <cmath>
#include "math2.h"
#include "vehicle.h"

namespace Racer
{
  struct KeyboardState
  {
    bool left = false, right = false, throttle = false, brake = false, fine = false;
  };

  struct KeyboardTuning
  {
    double steerRate = 2.5;        // per second at low speed (full lock in 0.4 s)
    double steerSpeedFade = 20.0;  // m/s: rate is divided by (1 + speed / fade)
    double centreRate = 3.0;       // self-centring per second
    double counterBoost = 2.0;     // rate multiplier when steering back through centre
    double throttleUp = 2.5, throttleDown = 6.7;
    double brakeUp = 4.0, brakeDown = 8.0;
    double fineLimit = 0.5;
  };

  class KeyboardDriver
  {
  public:
    KeyboardTuning tuning;

    void Reset() { m_out = Controls(); }

    Controls Update(const KeyboardState &k, double dt, double speed)
    {
      const KeyboardTuning &t = tuning;
      double limit = k.fine ? t.fineLimit : 1.0;
      double fade = 1.0 / (1.0 + std::fabs(speed) / t.steerSpeedFade);

      int dir = (k.left ? 1 : 0) - (k.right ? 1 : 0);
      if (dir != 0) {
        double target = dir * limit;
        double rate = t.steerRate * fade;
        if (m_out.steer * dir < 0) rate *= t.counterBoost;   // still on the other side of centre
        m_out.steer = Approach(m_out.steer, target, rate * dt);
      }
      else {
        m_out.steer = Approach(m_out.steer, 0.0, t.centreRate * dt);
      }

      m_out.throttle = k.throttle ? Approach(m_out.throttle, limit, t.throttleUp * dt)
                                  : Approach(m_out.throttle, 0.0, t.throttleDown * dt);
      m_out.brake = k.brake ? Approach(m_out.brake, 1.0, t.brakeUp * dt)
                            : Approach(m_out.brake, 0.0, t.brakeDown * dt);
      return m_out;
    }

    const Controls &Current() const { return m_out; }

  private:
    Controls m_out;
  };

  inline double DeadZone(double v, double dz = 0.08)
  {
    if (std::fabs(v) < dz) return 0;
    return Sign(v) * (std::fabs(v) - dz) / (1 - dz);
  }

  // Gamepad: stick x in [-1, 1] (right positive), triggers in [-1, 1] (released = -1).
  inline Controls GamepadControls(double stickX, double rightTrigger, double leftTrigger)
  {
    Controls c;
    c.steer = -DeadZone(stickX);
    c.throttle = Clamp(DeadZone((rightTrigger + 1) / 2, 0.03), 0, 1);
    c.brake = Clamp(DeadZone((leftTrigger + 1) / 2, 0.03), 0, 1);
    return c;
  }
}

#endif

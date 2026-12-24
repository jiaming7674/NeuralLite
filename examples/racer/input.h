#ifndef __RACER_INPUT_H__
#define __RACER_INPUT_H__

// Turning on/off keys into analogue driver inputs (no raylib: the caller reads the keys).
//
// Keyboard: holding a key ramps the value up, releasing lets it fall back; steering
// self-centres, ramps slower at speed (so a tap at 150 km/h doesn't throw the car
// sideways) and counter-steers quickly (pressing the other way first snaps through
// the centre). Holding the "fine" key halves the throttle and steering limits.
// Gamepad: the triggers are the pedals. The stick is finer around its centre and its full
// throw is what the front tires can use at this speed (GamepadSteer), because a thumb cannot
// hold the 2% of the lock that already corners at 1 g at 200 km/h. In a slide the side that
// counter-steers opens up again. DeviceSelector: the device used last drives.

#include <algorithm>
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

  // 0 up to `dz`, then rising to 1 at `full` (worn sticks do not quite reach the end).
  inline double DeadZone(double v, double dz, double full = 1.0)
  {
    if (std::fabs(v) < dz) return 0;
    return Sign(v) * std::min(1.0, (std::fabs(v) - dz) / (full - dz));
  }

  struct GamepadTuning
  {
    double stickDeadZone = 0.15, stickFull = 0.97;   // sticks at rest read up to 0.1
    double triggerDeadZone = 0.03;
    // 0: linear, 1: cubic (finest around the centre). At speed the grip limit is reached with
    // a small part of the range, so the curve gets stronger: 1 g is about 40% of the stick.
    double curveSlow = 0.5, curveFast = 0.90;
    double fastSpeed = 50;       // m/s
    double cornerAccel = 10.5;   // m/s^2, corner the full stick must be able to hold
    double slipReserve = 1.3;    // front slip at full stick, in peak slip angles: > 1 lets it scrub
  };

  // Steering range (rad of road-wheel angle, both positive) that a full stick covers.
  struct SteerRange
  {
    double left = 0, right = 0;
  };

  inline SteerRange GamepadSteerRange(const Vehicle &car, const GamepadTuning &t = GamepadTuning())
  {
    const CarSpec &s = car.spec;
    const double grip = t.slipReserve * s.tireFront.slipAnglePeak;
    const double v = std::max(car.Speed(), 1.0);
    const double corner = s.wheelbase * t.cornerAccel / (v * v) + grip;
    // Where the front axle is heading, seen from the car: large in a slide. Wheels pointing
    // that way roll freely, so counter-steering needs that angle and the grip on top.
    // Not at walking pace or in reverse gear, where it means nothing.
    double heading = 0;
    if (car.Gear() > 0) {
      Vec2 vb = car.BodyVelocity();
      heading = std::atan2(vb.y + car.YawRate() * s.cgToFront, vb.x) * Clamp((v - 3) / 3, 0, 1);
    }
    SteerRange r;
    r.left = Clamp(std::max(corner, heading + grip), 0, s.maxSteer);
    r.right = Clamp(std::max(corner, -heading + grip), 0, s.maxSteer);
    return r;
  }

  // Stick x in [-1, 1] (right positive) -> Controls::steer (left positive).
  inline double GamepadSteer(double stickX, const Vehicle &car, const GamepadTuning &t = GamepadTuning())
  {
    double x = -DeadZone(stickX, t.stickDeadZone, t.stickFull);
    double curve = t.curveSlow + (t.curveFast - t.curveSlow) * Clamp(car.Speed() / t.fastSpeed, 0, 1);
    x = (1 - curve) * x + curve * x * x * x;
    SteerRange r = GamepadSteerRange(car, t);
    return x * (x > 0 ? r.left : r.right) / car.spec.maxSteer;
  }

  // Triggers in [-1, 1] (released = -1).
  inline Controls GamepadControls(double stickX, double rightTrigger, double leftTrigger, const Vehicle &car,
                                  const GamepadTuning &t = GamepadTuning())
  {
    Controls c;
    c.steer = GamepadSteer(stickX, car, t);
    c.throttle = Clamp(DeadZone((rightTrigger + 1) / 2, t.triggerDeadZone), 0, 1);
    c.brake = Clamp(DeadZone((leftTrigger + 1) / 2, t.triggerDeadZone), 0, 1);
    return c;
  }

  // Which device drives: the one that was picked up last. Keys or a stick that are merely
  // still held do not take over, so the two never fight.
  class DeviceSelector
  {
  public:
    // `keys`, `pad`: the device is being used now. True if the driving device changed.
    bool Update(bool keys, bool pad)
    {
      const bool before = m_pad;
      if (keys && !m_keysWere) m_pad = false;
      if (pad && !m_padWas) m_pad = true;
      m_keysWere = keys;
      m_padWas = pad;
      return m_pad != before;
    }
    bool Pad() const { return m_pad; }

  private:
    bool m_pad = false, m_keysWere = false, m_padWas = false;
  };
}

#endif

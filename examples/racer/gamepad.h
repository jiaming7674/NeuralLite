#ifndef __RACER_GAMEPAD_H__
#define __RACER_GAMEPAD_H__

// Reads the gamepad through raylib (Xbox layout). Pads may come and go at any time; the one
// in use is kept until it disconnects. A window in the background reads as a released pad:
// unlike keys, pads are reported to every program.
//
//   left stick steer, RT / LT throttle / brake, right stick camera
//   A AI driver, B back on track (or close the menu), X picture, Y camera
//   LB ABS, RB TCS, Menu pause, View graphics menu, D-pad moves in that menu

#include <raylib.h>
#include <cmath>
#include "input.h"

namespace Racer
{
  class Gamepad
  {
  public:
    double stickX = 0;                           // raw, right positive
    double leftTrigger = -1, rightTrigger = -1;  // released = -1
    Vector2 camera{0, 0};                        // right stick after its dead zone (y down)

    // Call once per frame. True in the frame in which the pad in use disappeared.
    bool Update()
    {
      const bool had = m_id >= 0;
      if (had && !IsGamepadAvailable(m_id)) m_id = -1;
      const bool lost = had && m_id < 0;
      if (m_id < 0) {
        for (int i = 0; i < 4 && m_id < 0; i++) if (IsGamepadAvailable(i)) m_id = i;
        m_leftSeen = m_rightSeen = false;
      }
      m_active = m_id >= 0 && IsWindowFocused();
      stickX = m_active ? GetGamepadAxisMovement(m_id, GAMEPAD_AXIS_LEFT_X) : 0;
      leftTrigger = Trigger(GAMEPAD_AXIS_LEFT_TRIGGER, m_leftSeen);
      rightTrigger = Trigger(GAMEPAD_AXIS_RIGHT_TRIGGER, m_rightSeen);
      camera = Vector2{CameraAxis(GAMEPAD_AXIS_RIGHT_X), CameraAxis(GAMEPAD_AXIS_RIGHT_Y)};
      return lost;
    }

    bool Connected() const { return m_id >= 0; }
    bool Pressed(int button) const { return m_active && IsGamepadButtonPressed(m_id, button); }

    // Somebody is driving with it (more than a drifting stick).
    bool Driving() const { return std::fabs(stickX) > 0.2 || leftTrigger > -0.8 || rightTrigger > -0.8; }

  private:
    int m_id = -1;
    bool m_active = false;
    bool m_leftSeen = false, m_rightSeen = false;

    // A trigger counts once it has been seen released: devices without a known layout report
    // 0, which would be half throttle.
    double Trigger(int axis, bool &seen) const
    {
      if (!m_active) return -1;
      double v = GetGamepadAxisMovement(m_id, axis);
      if (v < -0.9) seen = true;
      return seen ? v : -1;
    }

    float CameraAxis(int axis) const
    {
      return m_active ? (float)DeadZone(GetGamepadAxisMovement(m_id, axis), 0.15, 0.97) : 0.0f;
    }
  };
}

#endif

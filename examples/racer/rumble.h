#ifndef __RACER_RUMBLE_H__
#define __RACER_RUMBLE_H__

// Gamepad vibration. Rumble works out how strongly the two motors should run from what the
// car is doing; XInputMotors sends that to the pad. raylib cannot do the latter on Windows,
// so XInput is called directly (loaded at run time: nothing to link, and no vibration
// instead of an error where it is missing).
//
//   low motor (heavy, slow)    impacts, grass, curbs
//   high motor (light, fast)   sliding or spinning tires, a little of the impacts

#include <algorithm>
#include <cmath>
#include "world.h"

#ifdef _WIN32
// Declared here because windows.h and raylib.h use the same names for different things.
struct HINSTANCE__;
extern "C" __declspec(dllimport) HINSTANCE__ *__stdcall LoadLibraryA(const char *);
extern "C" __declspec(dllimport) long long(__stdcall *__stdcall GetProcAddress(HINSTANCE__ *, const char *))();
#endif

namespace Racer
{
  struct RumbleOutput
  {
    double low = 0, high = 0;   // 0..1
  };

  class Rumble
  {
  public:
    // A jolt that fades within about a third of a second.
    void Hit(double strength) { m_hit = std::max(m_hit, Clamp(strength, 0, 1)); }

    // `impulse`: collisions of this car since the last call (N s). `driving`: the player is
    // on the road with the pad; otherwise only a jolt that has begun fades out.
    RumbleOutput Update(const Vehicle &car, const CarStatus &status, double impulse, bool driving, double dt)
    {
      m_hit = std::max(0.0, m_hit - 3.0 * dt);
      double low = 0, high = 0;
      if (driving) {
        if (impulse > 150) Hit(0.2 + impulse / 6000);   // 1300 N s: 1 m/s lost
        const double speed = car.Speed();
        double grass = 0, curb = 0, slide = 0;
        for (int i = 0; i < 4; i++) {
          const Wheel &w = car.GetWheel(i);
          const Surface on = status.wheelSurface[i];
          grass += on == Surface::Grass ? 0.25 : 0;
          curb += on == Surface::Curb ? 0.25 : 0;
          // past the peak of the grip curve, weighted by the load the wheel carries
          const bool moving = speed > 3 || std::fabs(w.omega) * car.spec.wheelRadius > 5;
          if (on != Surface::Grass && moving)
            slide += Clamp((w.tire.slip - 1.2) / 2, 0, 1) * w.load / (car.spec.mass * kGravity);
        }
        const double pace = Clamp(speed / 25, 0, 1);
        m_phase = std::fmod(m_phase + std::min(speed / 2.5, 12.0) * dt, 1.0);   // the curb's stripes
        low = grass * (0.15 + 0.3 * pace) * Clamp(speed, 0, 1) + (m_phase < 0.5 ? 0.6 * curb * pace : 0);
        high = std::min(0.45, 0.9 * slide);
      }
      m_low = Follow(m_low, low, dt);
      m_high = Follow(m_high, high, dt);
      return {std::max(m_low, m_hit), std::max(m_high, 0.6 * m_hit)};
    }

  private:
    double m_hit = 0, m_low = 0, m_high = 0, m_phase = 0;

    // Up at once, down within a tenth of a second.
    static double Follow(double now, double want, double dt)
    {
      return want > now ? want : std::max(want, now - 10 * dt);
    }
  };

  // The first pad that XInput knows (with several connected, that may not be the one driving).
  class XInputMotors
  {
  public:
    ~XInputMotors() { Send(0, 0); }

    // Once per frame with the time in seconds. The motors keep running at the last value, so
    // only changes are sent, at most 30 times a second.
    void Set(const RumbleOutput &want, double now)
    {
      const int low = Level(want.low), high = Level(want.high);
      if (low == m_low && high == m_high) return;
      const bool stop = low == 0 && high == 0;
      if (!stop && now - m_sent < 1.0 / 30) return;
      m_sent = now;
      if (m_slot < 0 && (stop || now < m_retry)) return;
      if (!Send(low, high)) m_retry = now + 2;   // asking empty slots is slow
    }

    bool Send(int low, int high)
    {
#ifdef _WIN32
      if (!Load()) return false;
      struct { unsigned short left, right; } speed{(unsigned short)(low * 1024 - (low == 64)),
                                                   (unsigned short)(high * 1024 - (high == 64))};
      const int first = m_slot < 0 ? 0 : m_slot, last = m_slot < 0 ? 3 : m_slot;
      m_slot = -1;
      m_low = m_high = 0;
      for (int i = first; i <= last; i++) {
        if (m_setState((unsigned long)i, &speed) != 0) continue;
        m_slot = i;
        m_low = low;
        m_high = high;
        return true;
      }
#else
      (void)low;
      (void)high;
#endif
      return false;
    }

  private:
    int m_slot = -1, m_low = 0, m_high = 0;   // levels 0..64 as last sent
    double m_sent = -1, m_retry = 0;

    static int Level(double v) { return (int)std::lround(Clamp(v, 0, 1) * 64); }

#ifdef _WIN32
    using SetStateFn = unsigned long(__stdcall *)(unsigned long, void *);
    SetStateFn m_setState = nullptr;
    bool m_loaded = false;

    bool Load()
    {
      if (!m_loaded) {
        m_loaded = true;
        if (HINSTANCE__ *dll = LoadLibraryA("xinput1_4.dll"))
          m_setState = reinterpret_cast<SetStateFn>(reinterpret_cast<void *>(GetProcAddress(dll, "XInputSetState")));
      }
      return m_setState != nullptr;
    }
#endif
  };
}

#endif

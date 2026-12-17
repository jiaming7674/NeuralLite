#ifndef __RACER_CAMERA_H__
#define __RACER_CAMERA_H__

// Camera rig: god view (auto-frames every car, or free orbit/pan/zoom), chase camera
// behind the selected car, and an orthographic top-down view for checking lines.
//
// God view: right-drag orbits, mouse wheel zooms, middle-drag or W/A/S/D pans; any of
// those switches auto-framing off, Z switches it back on, Home shows the whole track.
// Top view: wheel zooms, middle-drag / WASD pans (stops following), Z follows again.

#include <raylib.h>
#include <raymath.h>
#include <cmath>
#include "render3d.h"
#include "world.h"

namespace Racer
{
  enum class CamMode { God = 0, Chase = 1, Top = 2 };

  inline const char *CamModeName(CamMode m)
  {
    return m == CamMode::God ? "god view" : (m == CamMode::Chase ? "chase" : "top-down");
  }

  class CameraRig
  {
  public:
    CamMode mode = CamMode::God;
    bool autoFrame = true;   // god view follows all cars
    bool topFollow = true;   // top view follows the selected car
    Camera3D cam{};

    CameraRig()
    {
      cam.up = Vector3{0, 1, 0};
      cam.fovy = 50;
      cam.projection = CAMERA_PERSPECTIVE;
    }

    void Cycle()
    {
      mode = (CamMode)(((int)mode + 1) % 3);
      m_snap = true;
    }

    void ShowWholeTrack(const Track &t)
    {
      Vec2 lo(1e18, 1e18), hi(-1e18, -1e18);
      for (const TrackPoint &p : t.points) {
        lo = Vec2(std::min(lo.x, p.pos.x), std::min(lo.y, p.pos.y));
        hi = Vec2(std::max(hi.x, p.pos.x), std::max(hi.y, p.pos.y));
      }
      m_target = To3((lo + hi) * 0.5);
      double size = std::max(hi.x - lo.x, hi.y - lo.y) + 2 * t.wallOffset;
      m_dist = (float)(size * 0.85);
      m_topSize = (float)(size * 1.1);
      autoFrame = false;
      topFollow = false;
    }

    // Reads the mouse/keys (unless the UI has them) and moves the camera.
    void Update(const World &w, int selected, float dt, bool input)
    {
      if (input) HandleInput(dt);
      float k = m_snap ? 1.0f : 1.0f - expf(-dt * 3.0f);
      m_snap = false;
      const Vehicle &sel = w.cars[selected];

      if (mode == CamMode::God) {
        if (autoFrame) {
          Vec2 lo(1e18, 1e18), hi(-1e18, -1e18);
          for (const Vehicle &c : w.cars) {
            Vec2 p = c.Position() + c.Velocity() * 0.6;   // lead a little
            lo = Vec2(std::min(lo.x, p.x), std::min(lo.y, p.y));
            hi = Vec2(std::max(hi.x, p.x), std::max(hi.y, p.y));
          }
          Vector3 want = To3((lo + hi) * 0.5);
          float size = (float)(hi - lo).Length();
          float dist = Clamp(size * 0.9f + 30.0f, 30.0f, 1100.0f);
          m_target = Vector3Lerp(m_target, want, k);
          m_dist += (dist - m_dist) * k;
        }
        Vector3 off{cosf(m_pitch) * cosf(m_yaw), sinf(m_pitch), cosf(m_pitch) * sinf(m_yaw)};
        cam.projection = CAMERA_PERSPECTIVE;
        cam.up = Vector3{0, 1, 0};
        cam.fovy = 50;
        cam.target = m_target;
        cam.position = Vector3Add(m_target, Vector3Scale(off, m_dist));
      }
      else if (mode == CamMode::Chase) {
        double diff = std::remainder(sel.Yaw() - m_chaseYaw, 2 * kPi);
        m_chaseYaw += (float)(diff * (m_snap ? 1.0 : 1.0 - std::exp(-dt * 3.5)));
        if (k >= 1.0f) m_chaseYaw = (float)sel.Yaw();
        Vec2 p = sel.Position();
        Vec2 back = Rotate(Vec2(-7.0, 0), m_chaseYaw);
        Vector3 want = To3(p + back, 2.6);
        float kp = k >= 1.0f ? 1.0f : 1.0f - expf(-dt * 8.0f);
        m_chasePos = Vector3Lerp(m_chasePos, want, kp);
        cam.projection = CAMERA_PERSPECTIVE;
        cam.up = Vector3{0, 1, 0};
        cam.position = m_chasePos;
        cam.target = To3(p + Rotate(Vec2(3.0, 0), m_chaseYaw), 0.9);
        cam.fovy = 52 + (float)std::min(sel.Speed(), 70.0) * 0.22f;
      }
      else {
        if (topFollow) m_topCentre = Vector3Lerp(m_topCentre, To3(sel.Position()), m_snap ? 1.0f : 1.0f - expf(-dt * 6.0f));
        else m_topCentre = m_target;
        cam.projection = CAMERA_ORTHOGRAPHIC;
        cam.up = Vector3{0, 0, -1};
        cam.position = Vector3{m_topCentre.x, 1500, m_topCentre.z};
        cam.target = Vector3{m_topCentre.x, 0, m_topCentre.z};
        cam.fovy = m_topSize;
      }
    }

    // Ground point under the mouse (physics coordinates), if any.
    bool MouseGround(Vec2 &out) const
    {
      Ray r = GetScreenToWorldRay(GetMousePosition(), cam);
      if (r.direction.y > -1e-4f) return false;
      float t = -r.position.y / r.direction.y;
      out = From3(Vector3Add(r.position, Vector3Scale(r.direction, t)));
      return true;
    }

  private:
    Vector3 m_target{0, 0, 0}, m_chasePos{0, 5, 0}, m_topCentre{0, 0, 0};
    float m_yaw = -0.9f, m_pitch = 0.95f, m_dist = 150;
    float m_chaseYaw = 0, m_topSize = 160;
    bool m_snap = true;

    void HandleInput(float dt)
    {
      Vector2 md = GetMouseDelta();
      float wheel = GetMouseWheelMove();
      // pan direction on the ground, relative to the view
      Vector3 fwd = Vector3Subtract(cam.target, cam.position);
      fwd.y = 0;
      if (mode == CamMode::Top) fwd = Vector3{0, 0, -1};
      fwd = Vector3Normalize(fwd);
      Vector3 right{-fwd.z, 0, fwd.x};
      float panScale = mode == CamMode::Top ? m_topSize : m_dist;
      Vector3 pan{0, 0, 0};
      if (IsKeyDown(KEY_W)) pan = Vector3Add(pan, Vector3Scale(fwd, panScale * 0.8f * dt));
      if (IsKeyDown(KEY_S)) pan = Vector3Subtract(pan, Vector3Scale(fwd, panScale * 0.8f * dt));
      if (IsKeyDown(KEY_D)) pan = Vector3Add(pan, Vector3Scale(right, panScale * 0.8f * dt));
      if (IsKeyDown(KEY_A)) pan = Vector3Subtract(pan, Vector3Scale(right, panScale * 0.8f * dt));
      if (IsMouseButtonDown(MOUSE_BUTTON_MIDDLE)) {
        float s = panScale / GetScreenHeight() * 1.2f;
        pan = Vector3Add(pan, Vector3Add(Vector3Scale(right, -md.x * s), Vector3Scale(fwd, md.y * s)));
      }
      bool panned = Vector3Length(pan) > 0;

      if (mode == CamMode::God) {
        if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT) && (md.x != 0 || md.y != 0)) {
          m_yaw += md.x * 0.005f;
          m_pitch = Clamp(m_pitch + md.y * 0.004f, 0.12f, 1.5f);
        }
        if (wheel != 0) {
          m_dist = Clamp(m_dist * powf(0.88f, wheel), 8.0f, 2500.0f);
          autoFrame = false;
        }
        if (panned) {
          if (autoFrame) autoFrame = false;
          m_target = Vector3Add(m_target, pan);
        }
        if (IsKeyPressed(KEY_Z)) autoFrame = true;
      }
      else if (mode == CamMode::Top) {
        if (wheel != 0) m_topSize = Clamp(m_topSize * powf(0.88f, wheel), 15.0f, 4000.0f);
        if (panned) {
          if (topFollow) { m_target = m_topCentre; topFollow = false; }
          m_target = Vector3Add(m_target, pan);
        }
        if (IsKeyPressed(KEY_Z)) topFollow = true;
      }
    }
  };
}

#endif

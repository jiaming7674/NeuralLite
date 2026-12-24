#ifndef __RACER_CAMERA_H__
#define __RACER_CAMERA_H__

// Camera rig: god view (follows the selected car, frames every car, or free), chase
// camera behind the selected car, a camera on its hood, and an orthographic top-down view.
//
// Chase: looks along the direction of travel, not the nose, so a drifting car is seen
// sideways and a spin does not whip the view around. The distance to the car is fixed.
// Hood: fixed to the body in front of the windscreen, so it points where the nose does and
// leans and dives with the car. The caller offers it only to a player at the wheel and does not
// draw that car, so nothing covers the road.
// God view: backs away at speed; right-drag orbits, wheel zooms (still following); middle-drag or W/A/S/D pans
// and lets go of the car. Z follows the selected car again, X frames every car.
// Top view: wheel zooms, middle-drag / WASD pans, Z follows again.
// Home shows the whole track in the current view (god / top).
// Gamepad right stick: god x orbits, y zooms; top y zooms; chase x looks around the car
// (all the way back) and hood x to the sides for as long as it is held.
//
// SetFreeArea() names the part of the window without panels: the god and top views put
// their centre in the middle of it and limit the look-ahead so the car stays inside.
//
// When following, the camera is a rigid offset from the car; only angles, zoom and the
// look-ahead are smoothed. Smoothing the position itself would trail by speed / rate.

#include <raylib.h>
#include <raymath.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "render3d.h"
#include "world.h"

namespace Racer
{
  enum class CamMode { God = 0, Chase = 1, Top = 2, Hood = 3 };
  constexpr int kCamModes = 4;

  inline const char *CamModeName(CamMode m)
  {
    return m == CamMode::Hood ? "hood" : m == CamMode::God ? "god view" : (m == CamMode::Chase ? "chase" : "top-down");
  }

  enum class GodFocus { Car, All, Free };

  class CameraRig
  {
  public:
    CamMode mode = CamMode::God;
    GodFocus godFocus = GodFocus::Car;
    bool topFollow = true;   // top view follows the selected car
    Camera3D cam{};

    // topSize: metres of ground covered by the height of the top view
    explicit CameraRig(float topSize = 160) : m_topFollowSize(topSize), m_topSize(topSize)
    {
      cam.up = Vector3{0, 1, 0};
      cam.fovy = 50;
      cam.projection = CAMERA_PERSPECTIVE;
    }

    // god -> chase -> hood (if allowed) -> top -> god
    void Cycle(bool hood)
    {
      if (mode == CamMode::Chase) mode = hood ? CamMode::Hood : CamMode::Top;
      else if (mode == CamMode::Hood) mode = CamMode::Top;
      else mode = mode == CamMode::God ? CamMode::Chase : CamMode::God;
    }

    // Views from the car itself, without a view of it from above.
    bool AtCar() const { return mode == CamMode::Chase || mode == CamMode::Hood; }

    // Jump to the final view on the next update instead of easing towards it. Changing the
    // mode or the selected car, and a car that teleports, are detected without this.
    void Snap() { m_snap = true; }

    // `area`: the unobstructed part of a `width` x `height` window (any unit).
    void SetFreeArea(Rectangle area, float width, float height)
    {
      if (area.width < 0.15f * height || area.height < 0.15f * height) area = Rectangle{0, 0, width, height};
      m_wantFree = Rectangle{(area.x + area.width / 2 - width / 2) / height,
                             (area.y + area.height / 2 - height / 2) / height,
                             area.width / height, area.height / height};
    }

    void ShowWholeTrack(const Track &t)
    {
      if (AtCar()) return;
      Vec2 lo(1e18, 1e18), hi(-1e18, -1e18);
      for (const TrackPoint &p : t.points) {
        lo = Vec2(std::min(lo.x, p.pos.x), std::min(lo.y, p.pos.y));
        hi = Vec2(std::max(hi.x, p.pos.x), std::max(hi.y, p.pos.y));
      }
      Vector3 centre = To3((lo + hi) * 0.5);
      double sx = hi.x - lo.x + 2 * t.wallOffset, sy = hi.y - lo.y + 2 * t.wallOffset;
      if (mode == CamMode::God) {
        m_target = centre;
        m_dist = (float)(std::max(sx, sy) * 1.05 / (kGodSpan * std::min(m_wantFree.width, m_wantFree.height)));
        godFocus = GodFocus::Free;
      }
      else {
        m_topCentre = centre;
        m_topSize = (float)(1.05 * std::max(sx / m_wantFree.width, sy / m_wantFree.height));
        topFollow = false;
      }
    }

    // Reads the mouse/keys (if `input`) and moves the camera. `cars` are the poses being drawn,
    // `stick` the gamepad's camera stick in [-1, 1] (x right, y down).
    void Update(const std::vector<Vehicle> &cars, int selected, float dt, bool input, Vector2 stick = Vector2{0, 0})
    {
      if (input) HandleInput(dt, stick);
      const Vehicle &sel = cars[selected];
      // chase: all the way round, hood: as far as the side windows
      const double look = !input || !AtCar() ? 0 : -stick.x * (mode == CamMode::Chase ? kPi : kPi / 2);
      if (mode != CamMode::Chase) m_chaseYaw = ViewHeading(sel);   // ready when it is chosen
      const Vec2 p = sel.Position();
      bool teleported = (p - m_lastPos).Length() > 5.0 + sel.Speed() * dt * 2;
      bool snap = m_snap || mode != m_lastMode || selected != m_lastSelected || teleported;
      m_snap = false;
      m_lastMode = mode;
      m_lastSelected = selected;
      m_lastPos = p;
      auto ease = [&](float rate) { return snap ? 1.0f : 1.0f - expf(-dt * rate); };

      float kf = ease(5);
      m_free.x += (m_wantFree.x - m_free.x) * kf;
      m_free.y += (m_wantFree.y - m_free.y) * kf;
      m_free.width += (m_wantFree.width - m_free.width) * kf;
      m_free.height += (m_wantFree.height - m_free.height) * kf;

      if (mode == CamMode::God) {
        if (godFocus == GodFocus::Car) {
          m_speedZoom += (SpeedZoom(sel.Speed()) - m_speedZoom) * ease(1.5f);
          float most = 0.25f * std::min(m_free.width, m_free.height) * kGodSpan * m_dist;
          m_godLead = Vector3Lerp(m_godLead, To3(Limit(sel.Velocity() * 0.35, most, most)), ease(3));
          m_target = Vector3Add(To3(p), m_godLead);
          m_dist += (m_followDist * m_speedZoom - m_dist) * ease(8);
        }
        else if (godFocus == GodFocus::All) {
          Vec2 lo(1e18, 1e18), hi(-1e18, -1e18);
          for (const Vehicle &c : cars) {
            Vec2 q = c.Position() + c.Velocity() * 0.6;   // lead a little
            lo = Vec2(std::min(lo.x, q.x), std::min(lo.y, q.y));
            hi = Vec2(std::max(hi.x, q.x), std::max(hi.y, q.y));
          }
          float dist = Clamp((float)(hi - lo).Length() * 0.9f / std::min({1.0f, m_free.width, m_free.height}) + 30.0f, 30.0f, 1100.0f);
          m_target = Vector3Lerp(m_target, To3((lo + hi) * 0.5), ease(3));
          m_dist += (dist - m_dist) * ease(3);
        }
        // far out, a low camera would end up inside the mountains around the circuit
        float pitch = std::max(m_pitch, 0.55f * (float)Clamp((m_dist - 300) / 600, 0, 1));
        Vector3 off{cosf(pitch) * cosf(m_yaw), sinf(pitch), cosf(pitch) * sinf(m_yaw)};
        cam.projection = CAMERA_PERSPECTIVE;
        cam.up = Vector3{0, 1, 0};
        cam.fovy = 50;
        // slide the camera in its own plane: the target moves to the middle of the free area
        Vector3 right = Vector3Normalize(Vector3CrossProduct(Vector3Negate(off), cam.up));
        Vector3 up = Vector3CrossProduct(right, Vector3Negate(off));
        float span = kGodSpan * m_dist;
        Vector3 slide = Vector3Add(Vector3Scale(right, -m_free.x * span), Vector3Scale(up, m_free.y * span));
        cam.target = Vector3Add(m_target, slide);
        cam.position = Vector3Add(cam.target, Vector3Scale(off, m_dist));
      }
      else if (mode == CamMode::Chase) {
        double diff = std::remainder(ViewHeading(sel) - m_chaseYaw, 2 * kPi);
        m_chaseYaw = std::remainder(m_chaseYaw + diff * ease(6), 2 * kPi);
        m_look += (look - m_look) * ease(8);
        const double view = m_chaseYaw + m_look;
        float fov = 52 + (float)std::min(sel.Speed(), 70.0) * 0.22f;
        m_chaseFov += (fov - m_chaseFov) * ease(4);
        cam.projection = CAMERA_PERSPECTIVE;
        cam.up = Vector3{0, 1, 0};
        cam.position = To3(p + Rotate(Vec2(-7.0, 0), view), 2.6);
        cam.target = To3(p + Rotate(Vec2(3.0, 0), view), 0.9);
        cam.fovy = m_chaseFov;
      }
      else if (mode == CamMode::Hood) {
        m_look += (look - m_look) * ease(8);
        const Matrix body = CarModel::BodyFrame(sel);
        // body coordinates (x forward, y up, z right): just ahead of the glass, above the hood
        const Vector3 eye{0.58f, 1.18f, 0};
        const Vector3 dir{(float)std::cos(m_look), -0.055f, (float)-std::sin(m_look)};
        cam.projection = CAMERA_PERSPECTIVE;
        cam.position = Vector3Transform(eye, body);
        cam.target = Vector3Transform(Vector3Add(eye, Vector3Scale(dir, 10)), body);
        cam.up = Vector3Subtract(Vector3Transform(Vector3Add(eye, Vector3{0, 1, 0}), body), cam.position);
        cam.fovy = 58 + (float)std::min(sel.Speed(), 70.0) * 0.12f;
      }
      else {
        if (topFollow) {
          // look ahead, but keep the car well inside the picture
          Vec2 lead = Limit(sel.Velocity() * 0.6, 0.3 * m_free.width * m_topSize, 0.3 * m_free.height * m_topSize);
          m_topLead = Vector3Lerp(m_topLead, To3(lead), ease(3));
          m_topCentre = Vector3Add(To3(p), m_topLead);
        }
        cam.projection = CAMERA_ORTHOGRAPHIC;
        cam.up = Vector3{0, 0, -1};
        Vector3 c{m_topCentre.x - m_free.x * m_topSize, 0, m_topCentre.z - m_free.y * m_topSize};
        cam.position = Vector3{c.x, 1500, c.z};
        cam.target = c;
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
    // Height of the picture at the target per metre of distance (god view, 50 degrees).
    static constexpr float kGodSpan = 0.9326f;

    // Free area in window heights: x, y = offset of its centre from the window's (y down).
    Rectangle m_wantFree{0, 0, 1.6f, 1}, m_free{0, 0, 1.6f, 1};
    Vector3 m_target{0, 0, 0}, m_godLead{0, 0, 0}, m_topCentre{0, 0, 0}, m_topLead{0, 0, 0};
    float m_yaw = -0.9f, m_pitch = 0.95f;
    float m_followDist = 55, m_dist = 55;   // god view: chosen (for low speed) while following / current
    float m_speedZoom = 1;
    float m_topFollowSize, m_topSize;       // top view: likewise
    double m_chaseYaw = 0;
    double m_look = 0;                      // chase view: turned away by the gamepad stick
    float m_chaseFov = 52;
    bool m_snap = true;
    CamMode m_lastMode = CamMode::God;
    int m_lastSelected = -1;
    Vec2 m_lastPos;

    // How much further away the god view goes at speed: 1 up to 15 m/s, so slow corners and
    // drifts stay close, then rising smoothly to 2.4 at 55 m/s (about a second of road ahead).
    static float SpeedZoom(double speed)
    {
      float t = Clamp((float)(speed - 15) / 40, 0, 1);
      return 1 + 1.4f * t * t * (3 - 2 * t);
    }

    // Shortens v until |x| <= mx and |y| <= my, keeping its direction.
    static Vec2 Limit(Vec2 v, double mx, double my)
    {
      double k = std::max({1.0, std::fabs(v.x) / mx, std::fabs(v.y) / my});
      return v * (1 / k);
    }

    // Direction the chase camera looks: where the car is going, blending to where it points
    // at walking pace (no clear direction of travel) and in reverse gear.
    static double ViewHeading(const Vehicle &c)
    {
      if (c.Gear() < 0) return c.Yaw();
      Vec2 v = c.BodyVelocity();
      double w = std::clamp((v.Length() - 2.0) / 4.0, 0.0, 1.0);
      return c.Yaw() + w * std::atan2(v.y, v.x);
    }

    void HandleInput(float dt, Vector2 stick)
    {
      Vector2 md = GetMouseDelta();
      float wheel = GetMouseWheelMove() - stick.y * 8 * dt;   // stick up zooms in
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
        m_yaw += stick.x * 2.0f * dt;
        if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT) && (md.x != 0 || md.y != 0)) {
          m_yaw += md.x * 0.005f;
          m_pitch = Clamp(m_pitch + md.y * 0.004f, 0.12f, 1.5f);
        }
        if (wheel != 0) {
          if (godFocus == GodFocus::All) {   // zooming takes over from the automatic framing
            m_followDist = m_dist / m_speedZoom;
            godFocus = GodFocus::Car;
          }
          float &d = godFocus == GodFocus::Car ? m_followDist : m_dist;
          d = Clamp(d * powf(0.88f, wheel), 8.0f, 2500.0f);
        }
        if (panned) {
          godFocus = GodFocus::Free;
          m_target = Vector3Add(m_target, pan);
        }
        if (IsKeyPressed(KEY_Z)) {
          godFocus = GodFocus::Car;
          m_snap = true;
        }
        if (IsKeyPressed(KEY_X)) godFocus = GodFocus::All;
      }
      else if (mode == CamMode::Top) {
        if (wheel != 0) {
          m_topSize = Clamp(m_topSize * powf(0.88f, wheel), 15.0f, 4000.0f);
          if (topFollow) m_topFollowSize = m_topSize;
        }
        if (panned) {
          topFollow = false;
          m_topCentre = Vector3Add(m_topCentre, pan);
        }
        if (IsKeyPressed(KEY_Z)) {
          topFollow = true;
          m_topSize = m_topFollowSize;
          m_snap = true;
        }
      }
    }
  };
}

#endif

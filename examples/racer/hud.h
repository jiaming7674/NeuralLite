#ifndef __RACER_HUD_H__
#define __RACER_HUD_H__

// Monitor panels (raylib 2D):
//   race     position, laps, lap times and a minimap
//   driver   tachometer, speed, gear, steering wheel, pedals, 10 s input history
//   tires    per-wheel friction circles (force / grip limit), loads, slips, g-g diagram
//   sensors  what the AI sees (rays, track ahead) and, once an AI drives, its
//            observation, action, Q value and reward terms (AiInfo)

#include <raylib.h>
#include <cmath>
#include <deque>
#include <string>
#include <vector>
#include "sensors.h"
#include "world.h"

namespace Racer
{
  // Filled in by an AI driver; left empty for players and scripted bots.
  struct AiInfo
  {
    bool attached = false;
    std::string name;
    std::vector<double> observation;   // normalised network input
    std::vector<double> action;        // steer, throttle, brake in [-1, 1]
    double q = NAN;                    // critic's value of the action
    std::vector<std::pair<std::string, double>> reward;   // reward terms of the last step
  };

  namespace Ui
  {
    // ---- fonts: a TrueType face rasterised at every size actually used, drawn 1:1 ----
    // raylib's built-in font is a 10 px bitmap; scaled to 14-18 px its strokes come out
    // uneven. Falls back to it when the system fonts are missing (non-Windows).
    inline const char *FontPath(bool bold)
    {
      static const char *regular[] = {"C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"};
      static const char *heavy[] = {"C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"};
      for (const char *f : bold ? heavy : regular)
        if (FileExists(f)) return f;
      return nullptr;
    }

    struct FontCache
    {
      std::vector<std::pair<int, Font>> fonts;   // key: size * 2 + bold
    };
    inline FontCache &Fonts() { static FontCache c; return c; }

    inline const Font &GetUiFont(int size, bool bold)
    {
      int key = size * 2 + (bold ? 1 : 0);
      for (auto &f : Fonts().fonts)
        if (f.first == key) return f.second;
      Font font = GetFontDefault();
      if (const char *path = FontPath(bold)) {
        Font loaded = LoadFontEx(path, size, nullptr, 0);
        if (loaded.texture.id != 0) {
          SetTextureFilter(loaded.texture, TEXTURE_FILTER_BILINEAR);
          font = loaded;
        }
      }
      Fonts().fonts.emplace_back(key, font);
      return Fonts().fonts.back().second;
    }

    // Free the fonts (before CloseWindow).
    inline void UnloadUiFonts()
    {
      for (auto &f : Fonts().fonts)
        if (f.second.texture.id != GetFontDefault().texture.id) UnloadFont(f.second);
      Fonts().fonts.clear();
    }

    // UI scale: panels are laid out in logical pixels (a 1440 x 900 design) and drawn
    // inside a Camera2D zoomed by this factor. Fonts are rasterised at the scaled pixel
    // size, so text stays sharp at any scale.
    inline float &UiScaleRef() { static float s = 1.0f; return s; }
    inline float UiScale() { return UiScaleRef(); }
    inline void SetUiScale(float s)
    {
      if (std::fabs(s - UiScaleRef()) < 1e-4f) return;
      UiScaleRef() = s;
      UnloadUiFonts();   // re-rasterised on demand at the new size
    }

    // Segoe UI is narrower than the bitmap font the layout was sized for: small text
    // is drawn 2 px larger so it stays readable.
    inline int UiSize(int size) { return size <= 18 ? size + 2 : size; }

    inline const Font &ScaledFont(int logicalSize, bool bold)
    {
      int px = std::max(6, (int)std::lround(logicalSize * UiScale()));
      return GetUiFont(px, bold);
    }

    inline void DrawT(const char *text, float x, float y, int size, Color c, bool bold = false)
    {
      bold = bold || size >= 22;
      size = UiSize(size);
      const Font &f = ScaledFont(size, bold);
      float s = UiScale();   // snap to whole screen pixels
      Vector2 pos{std::round(x * s) / s, std::round((y - 1) * s) / s};
      DrawTextEx(f, text, pos, (float)size, 0.0f, c);
    }

    inline int Measure(const char *text, int size, bool bold = false)
    {
      bold = bold || size >= 22;
      size = UiSize(size);
      const Font &f = ScaledFont(size, bold);
      return (int)std::ceil(MeasureTextEx(f, text, (float)size, 0.0f).x);
    }

    // Scissor rectangle given in logical (scaled) coordinates.
    inline void BeginScissorLogical(Rectangle r)
    {
      float s = UiScale();
      BeginScissorMode((int)(r.x * s), (int)(r.y * s), (int)(r.width * s), (int)(r.height * s));
    }

    const Color kBg{12, 16, 22, 200}, kEdge{255, 255, 255, 40}, kTitle{255, 214, 102, 255};
    const Color kText{235, 238, 242, 255}, kDim{150, 158, 170, 255};
    const Color kGas{70, 210, 110, 255}, kBrake{235, 70, 70, 255}, kSteer{255, 214, 102, 255};

    inline void Box(Rectangle r, const char *title)
    {
      DrawRectangleRounded(r, 0.04f, 6, kBg);
      DrawRectangleRoundedLinesEx(r, 0.04f, 6, 1.0f, kEdge);
      if (title) DrawT(title, r.x + 10, r.y + 6, 15, kTitle, true);
    }

    inline void Text(const char *t, float x, float y, int size = 16, Color c = kText)
    {
      Ui::DrawT(t, (int)x, (int)y, size, c);
    }

    inline void Bar(float x, float y, float w, float h, double v, Color c, const char *label)
    {
      DrawRectangle((int)x, (int)y, (int)w, (int)h, Color{0, 0, 0, 120});
      int fill = (int)(h * Clamp(v, 0, 1));
      DrawRectangle((int)x, (int)(y + h - fill), (int)w, fill, c);
      DrawRectangleLines((int)x, (int)y, (int)w, (int)h, kEdge);
      int tw = Ui::Measure(label, 14);
      Ui::DrawT(label, (int)(x + w / 2 - tw / 2), (int)(y + h + 4), 14, kDim);
      const char *pct = TextFormat("%d", (int)std::round(100 * Clamp(v, 0, 1)));
      tw = Ui::Measure(pct, 14);
      Ui::DrawT(pct, (int)(x + w / 2 - tw / 2), (int)(y - 16), 14, kText);
    }

    inline Color Lerp(Color a, Color b, float t)
    {
      t = (float)Clamp(t, 0, 1);
      return Color{(unsigned char)(a.r + (b.r - a.r) * t), (unsigned char)(a.g + (b.g - a.g) * t),
                   (unsigned char)(a.b + (b.b - a.b) * t), (unsigned char)(a.a + (b.a - a.a) * t)};
    }

    // Blue (slow) -> green -> red (fast).
    inline Color SpeedColor(double ms)
    {
      float t = (float)Clamp(ms / 60.0, 0, 1);
      return t < 0.5f ? Lerp(Color{60, 120, 255, 255}, Color{80, 220, 100, 255}, t * 2)
                      : Lerp(Color{80, 220, 100, 255}, Color{255, 60, 50, 255}, t * 2 - 1);
    }

    inline std::string LapTime(double t)
    {
      if (t <= 0) return "--:--.--";
      int m = (int)(t / 60);
      return TextFormat("%d:%05.2f", m, t - 60 * m);
    }
  }

  // ---------------------------------------------------------------- telemetry history

  class Telemetry
  {
  public:
    struct Sample { double t, steer, throttle, brake, speed, ax, ay, slip; };
    std::deque<Sample> samples;
    double window = 10.0;   // seconds kept

    void Record(const World &w, int car)
    {
      if (car != m_car) { samples.clear(); m_car = car; }
      if (!samples.empty() && w.time - samples.back().t < 1.0 / 30) return;
      const Vehicle &v = w.cars[car];
      const Controls &c = v.Applied();
      Vec2 a = v.Acceleration();
      samples.push_back({w.time, c.steer, c.throttle, c.brake, v.Speed(), a.x, a.y, v.BodySlip()});
      while (!samples.empty() && w.time - samples.front().t > window) samples.pop_front();
    }

  private:
    int m_car = -1;
  };

  // ---------------------------------------------------------------- minimap

  class Minimap
  {
  public:
    void Build(const Track &t)
    {
      m_lo = Vec2(1e18, 1e18);
      m_hi = Vec2(-1e18, -1e18);
      for (const TrackPoint &p : t.points) {
        m_lo = Vec2(std::min(m_lo.x, p.pos.x), std::min(m_lo.y, p.pos.y));
        m_hi = Vec2(std::max(m_hi.x, p.pos.x), std::max(m_hi.y, p.pos.y));
      }
      m_track = &t;
    }

    void Draw(Rectangle r, const World &w, int selected, const std::vector<Color> &colors)
    {
      if (!m_track) return;
      float pad = 12;
      double sx = (r.width - 2 * pad) / (m_hi.x - m_lo.x), sy = (r.height - 2 * pad) / (m_hi.y - m_lo.y);
      double sc = std::min(sx, sy);
      float ox = r.x + r.width / 2, oy = r.y + r.height / 2;
      Vec2 mid = (m_lo + m_hi) * 0.5;
      auto map = [&](Vec2 p) { return Vector2{(float)(ox + (p.x - mid.x) * sc), (float)(oy - (p.y - mid.y) * sc)}; };
      const auto &pts = m_track->points;
      for (size_t i = 0; i < pts.size(); i += 2) {
        Vector2 a = map(pts[i].pos), b = map(pts[(i + 2) % pts.size()].pos);
        DrawLineEx(a, b, 5, Color{90, 96, 106, 255});
      }
      for (size_t i = 0; i < pts.size(); i += 2) {
        if (!pts[i].curb) continue;
        Vector2 a = map(pts[i].pos), b = map(pts[(i + 2) % pts.size()].pos);
        DrawLineEx(a, b, 2, Color{200, 70, 70, 200});
      }
      Vector2 s = map(pts[0].pos);
      Vec2 n = pts[0].normal * (m_track->halfWidth * 2.5);
      DrawLineEx(map(pts[0].pos + n), map(pts[0].pos - n), 3, RAYWHITE);
      (void)s;
      for (size_t i = 0; i < w.cars.size(); i++) {
        Vector2 p = map(w.cars[i].Position());
        float rad = (int)i == selected ? 6.0f : 4.0f;
        DrawCircleV(p, rad + 1.5f, BLACK);
        DrawCircleV(p, rad, i < colors.size() ? colors[i] : WHITE);
        if ((int)i == selected) DrawCircleLinesV(p, rad + 4, Ui::kTitle);
      }
    }

  private:
    const Track *m_track = nullptr;
    Vec2 m_lo, m_hi;
  };

  // ---------------------------------------------------------------- panels

  inline void DrawRacePanel(Rectangle r, const World &w, int sel, const std::string &name, int place,
                            Minimap &map, const std::vector<Color> &colors)
  {
    using namespace Ui;
    Box(r, "RACE");
    const CarStatus &st = w.status[sel];
    float x = r.x + 12, y = r.y + 28;
    Text(TextFormat("%s", name.c_str()), x, y, 22, colors[sel]);
    Text(TextFormat("P%d/%d", place, (int)w.cars.size()), x + 150, y, 22);
    Text(TextFormat("LAP %d", st.lap + 1), x + 230, y, 22);
    y += 30;
    Text("now", x, y, 14, kDim);
    Text("last", x + 100, y, 14, kDim);
    Text("best", x + 200, y, 14, kDim);
    y += 15;
    Text(LapTime(st.lapStart >= 0 ? w.time - st.lapStart : 0).c_str(), x, y, 18);
    Text(LapTime(st.lastLap).c_str(), x + 100, y, 18);
    Text(LapTime(st.bestLap).c_str(), x + 200, y, 18, Color{180, 120, 255, 255});
    y += 26;
    const char *surf[3] = {"road", "curb", "grass"};
    int onGrass = 0;
    for (int i = 0; i < 4; i++) onGrass += st.wheelSurface[i] == Surface::Grass;
    Text(TextFormat("offset %+5.1f m   %s", st.lateral, onGrass ? TextFormat("%d wheel(s) on grass", onGrass) : surf[0]),
         x, y, 14, onGrass ? ORANGE : kDim);
    y += 18;
    if (st.wrongWayTime > 0.5) Text("WRONG WAY", x, y, 18, RED);
    else Text(TextFormat("hits: wall %.0f  car %.0f kN s", st.wallImpulseTotal / 1000, st.carImpulseTotal / 1000), x, y, 14, kDim);
    float top = y + 24;
    map.Draw(Rectangle{r.x + 6, top, r.width - 12, r.y + r.height - top - 6}, w, sel, colors);
  }

  inline void DrawStandings(Rectangle r, const World &w, int sel, const std::vector<std::string> &names,
                            const std::vector<Color> &colors)
  {
    using namespace Ui;
    Box(r, "STANDINGS");
    std::vector<int> order = w.Standings();
    float y = r.y + 28;
    double leader = order.empty() ? 0 : w.status[order[0]].progress;
    for (size_t k = 0; k < order.size(); k++) {
      int i = order[k];
      Color c = i == sel ? kTitle : kText;
      DrawRectangle((int)r.x + 10, (int)y + 3, 10, 10, colors[i]);
      Text(TextFormat("%d %s", (int)k + 1, names[i].c_str()), r.x + 26, y, 16, c);
      double gap = leader - w.status[i].progress;
      Text(k == 0 ? TextFormat("lap %d", w.status[i].lap + 1) : TextFormat("-%.0f m", gap), r.x + r.width - 70, y, 14, kDim);
      y += 20;
    }
  }

  // Lamp for a driver aid: lit green while it is switched on, dark while it is off.
  inline void DrawAidLamp(float x, float y, const char *name, bool on)
  {
    Rectangle box{x, y, 92, 22};
    DrawRectangleRounded(box, 0.5f, 6, on ? Color{30, 120, 60, 255} : Color{44, 48, 56, 255});
    DrawCircleV(Vector2{x + 13, y + 11}, 5, on ? Color{120, 255, 150, 255} : Color{90, 95, 104, 255});
    Ui::DrawT(TextFormat("%s %s", name, on ? "ON" : "OFF"), x + 25, y + 3, 14, on ? RAYWHITE : Color{150, 156, 164, 255}, true);
  }

  inline void DrawDriverPanel(Rectangle r, const Vehicle &car, const Telemetry &tel, bool ai)
  {
    using namespace Ui;
    Box(r, ai ? "DRIVER  (AI)" : "DRIVER");
    DrawAidLamp(r.x + 236, r.y + 8, "TCS", car.tcsAssist);
    DrawAidLamp(r.x + 336, r.y + 8, "ABS", car.absAssist);
    // tachometer
    Vector2 c{r.x + 92, r.y + 112};
    const double maxRpm = 8000;
    float a0 = 135, sweep = 270;
    float red = a0 + sweep * (float)(car.spec.engine.redlineRpm / maxRpm);
    float now = a0 + sweep * (float)Clamp(car.Rpm() / maxRpm, 0, 1);
    DrawRing(c, 60, 70, a0, a0 + sweep, 48, Color{50, 54, 62, 255});
    DrawRing(c, 60, 70, red, a0 + sweep, 12, Color{150, 40, 40, 255});
    DrawRing(c, 60, 70, a0, now, 48, car.Rpm() > car.spec.shiftUpRpm ? kBrake : kSteer);
    for (int k = 0; k <= 8; k++) {
      float a = (a0 + sweep * k / 8.0f) * DEG2RAD;
      DrawLineEx(Vector2{c.x + 56 * cosf(a), c.y + 56 * sinf(a)}, Vector2{c.x + 72 * cosf(a), c.y + 72 * sinf(a)}, 2, kText);
      const char *n = TextFormat("%d", k);
      Ui::DrawT(n, (int)(c.x + 46 * cosf(a) - 3), (int)(c.y + 46 * sinf(a) - 5), 10, kDim);
    }
    const char *spd = TextFormat("%d", (int)std::round(std::fabs(car.ForwardSpeed()) * 3.6));
    int tw = Ui::Measure(spd, 34);
    Ui::DrawT(spd, (int)(c.x - tw / 2), (int)(c.y - 22), 34, kText);
    Ui::DrawT("km/h", (int)c.x - 15, (int)c.y + 12, 12, kDim);
    const char *gear = car.Gear() < 0 ? "R" : TextFormat("%d", car.Gear());
    tw = Ui::Measure(gear, 28);
    Ui::DrawT(gear, (int)(c.x - tw / 2), (int)(c.y + 34), 28, car.Shifting() ? kDim : kTitle);
    Ui::DrawT(TextFormat("%4.0f rpm", car.Rpm()), (int)c.x - 30, (int)c.y + 72, 12, kDim);

    // steering wheel
    Vector2 sw{r.x + 245, r.y + 100};
    DrawRing(sw, 44, 54, 0, 360, 40, Color{200, 204, 210, 255});
    float ang = (float)(-car.SteeringWheelDegrees() * DEG2RAD) - PI / 2;
    for (float off : {0.0f, 2 * PI / 3, -2 * PI / 3}) {
      Vector2 e{sw.x + 46 * cosf(ang + off), sw.y + 46 * sinf(ang + off)};
      DrawLineEx(sw, e, off == 0 ? 6 : 4, off == 0 ? kBrake : Color{170, 174, 180, 255});
    }
    DrawCircleV(sw, 10, Color{60, 64, 70, 255});
    const char *deg = TextFormat("%+.0f deg", car.SteeringWheelDegrees());
    tw = Ui::Measure(deg, 16);
    Ui::DrawT(deg, (int)(sw.x - tw / 2), (int)(sw.y + 60), 16, kText);
    Ui::DrawT(TextFormat("wheels %+.1f", car.SteerAngle() * 180 / kPi), (int)sw.x - 38, (int)sw.y + 78, 12, kDim);

    // pedals
    const Controls &a = car.Applied();
    Bar(r.x + 330, r.y + 50, 32, 120, a.throttle, kGas, "gas");
    Bar(r.x + 380, r.y + 50, 32, 120, a.brake, kBrake, "brake");

    // input history
    Rectangle h{r.x + 10, r.y + r.height - 78, r.width - 20, 68};
    DrawRectangleRec(h, Color{0, 0, 0, 90});
    DrawLine((int)h.x, (int)(h.y + h.height / 2), (int)(h.x + h.width), (int)(h.y + h.height / 2), Color{255, 255, 255, 30});
    if (tel.samples.size() > 1) {
      double t1 = tel.samples.back().t, t0 = t1 - tel.window;
      auto px = [&](double t) { return (float)(h.x + h.width * (t - t0) / tel.window); };
      for (size_t i = 1; i < tel.samples.size(); i++) {
        const auto &p = tel.samples[i - 1], &q = tel.samples[i];
        auto line = [&](double v0, double v1, double lo, double hi, Color col) {
          float y0 = (float)(h.y + h.height * (1 - (v0 - lo) / (hi - lo)));
          float y1 = (float)(h.y + h.height * (1 - (v1 - lo) / (hi - lo)));
          DrawLineEx(Vector2{px(p.t), y0}, Vector2{px(q.t), y1}, 2, col);
        };
        line(p.throttle, q.throttle, 0, 1, kGas);
        line(p.brake, q.brake, 0, 1, kBrake);
        line(p.steer, q.steer, -1, 1, kSteer);
        line(p.speed, q.speed, 0, 80, Color{120, 180, 255, 200});
      }
    }
    Ui::DrawT("steer", (int)h.x + 4, (int)h.y + 2, 10, kSteer);
    Ui::DrawT("gas", (int)h.x + 40, (int)h.y + 2, 10, kGas);
    Ui::DrawT("brake", (int)h.x + 66, (int)h.y + 2, 10, kBrake);
    Ui::DrawT("speed", (int)h.x + 104, (int)h.y + 2, 10, Color{120, 180, 255, 255});
    Ui::DrawT("10 s", (int)(h.x + h.width - 24), (int)h.y + 2, 10, kDim);
  }

  inline void DrawTirePanel(Rectangle r, const Vehicle &car, const CarStatus &st, const Telemetry &tel)
  {
    using namespace Ui;
    Box(r, "TIRES  force / grip limit");
    // car seen from above, nose up
    Vector2 c{r.x + 170, r.y + 150};
    const CarSpec &s = car.spec;
    float sc = 34;   // px per metre
    float bf = (float)s.BodyFront() * sc, br = (float)s.BodyRear() * sc, bw = (float)s.bodyWidth / 2 * sc * 1.25f;
    DrawRectangleRounded(Rectangle{c.x - bw, c.y - bf, 2 * bw, bf + br}, 0.3f, 6, Color{60, 66, 76, 200});
    DrawCircleV(c, 4, kTitle);   // centre of gravity
    const char *names[4] = {"FL", "FR", "RL", "RR"};
    double weight = s.mass * kGravity / 4;
    for (int i = 0; i < 4; i++) {
      const Wheel &w = car.GetWheel(i);
      Vector2 p{c.x - (float)w.pos.y * sc * 1.25f, c.y - (float)w.pos.x * sc};
      const float R = 30;
      float loadK = (float)Clamp(w.load / (2 * weight), 0, 1);
      DrawCircleV(p, R, Lerp(Color{40, 60, 90, 200}, Color{60, 150, 255, 230}, loadK));
      DrawCircleLinesV(p, R, w.tire.slip > 1 ? ORANGE : kText);
      // wheel as a rotated bar
      float ang = (float)w.steer;
      Vector2 dir{-sinf(ang), -cosf(ang)};
      DrawLineEx(Vector2{p.x - dir.x * 14, p.y - dir.y * 14}, Vector2{p.x + dir.x * 14, p.y + dir.y * 14}, 6, Color{20, 20, 22, 255});
      // tire force in the body frame, scaled by the grip limit
      Vec2 f = Rotate(Vec2(w.tire.fx, w.tire.fy), w.steer);
      double peak = std::max(1.0, w.tire.peak);
      Vector2 tip{p.x - (float)(f.y / peak) * R, p.y - (float)(f.x / peak) * R};
      Color fc = w.tire.slip > 1 ? ORANGE : Color{255, 255, 255, 255};
      DrawLineEx(p, tip, 3, fc);
      DrawCircleV(tip, 4, fc);
      bool left = w.pos.y > 0;
      float tx = left ? p.x - R - 92 : p.x + R + 8;
      float ty = p.y - 24;
      Ui::DrawT(names[i], (int)tx, (int)ty, 14, kTitle);
      Ui::DrawT(TextFormat("%4.0f N %s", w.load, st.wheelSurface[i] == Surface::Grass ? "grass" : ""), (int)tx, (int)ty + 15, 12, kText);
      Ui::DrawT(TextFormat("a %+5.1f deg", w.tire.slipAngle * 180 / kPi), (int)tx, (int)ty + 29, 12, kDim);
      Ui::DrawT(TextFormat("k %+5.2f", w.tire.slipRatio), (int)tx, (int)ty + 43, 12, std::fabs(w.tire.slipRatio) > 0.2 ? ORANGE : kDim);
    }

    // g-g diagram: acceleration in the car frame (forward up, left to the left)
    Vector2 g{r.x + r.width - 95, r.y + 115};
    const float G = 70;   // px per g
    DrawCircleV(g, G * 1.2f, Color{0, 0, 0, 90});
    DrawCircleLinesV(g, G, Color{255, 255, 255, 80});
    DrawCircleLinesV(g, G * 0.5f, Color{255, 255, 255, 40});
    DrawLine((int)(g.x - G * 1.2f), (int)g.y, (int)(g.x + G * 1.2f), (int)g.y, Color{255, 255, 255, 40});
    DrawLine((int)g.x, (int)(g.y - G * 1.2f), (int)g.x, (int)(g.y + G * 1.2f), Color{255, 255, 255, 40});
    Ui::DrawT("1 g", (int)(g.x + G * 0.72f), (int)(g.y - G * 0.72f), 10, kDim);
    size_t n = tel.samples.size();
    for (size_t i = n > 90 ? n - 90 : 0; i + 1 < n; i++) {
      const auto &a = tel.samples[i], &b = tel.samples[i + 1];
      Vector2 pa{g.x - (float)(a.ay / kGravity) * G, g.y - (float)(a.ax / kGravity) * G};
      Vector2 pb{g.x - (float)(b.ay / kGravity) * G, g.y - (float)(b.ax / kGravity) * G};
      DrawLineEx(pa, pb, 2, Color{120, 180, 255, (unsigned char)(60 + 160 * i / std::max<size_t>(1, n))});
    }
    Vec2 acc = car.Acceleration();
    Vector2 now{g.x - (float)(acc.y / kGravity) * G, g.y - (float)(acc.x / kGravity) * G};
    DrawCircleV(now, 6, kTitle);
    Ui::DrawT(TextFormat("%.2f g", acc.Length() / kGravity), (int)g.x - 20, (int)(g.y + G * 1.2f + 6), 14, kText);

    float y = r.y + r.height - 26;
    Ui::DrawT(TextFormat("body slip %+5.1f deg    yaw %+5.1f deg/s", car.BodySlip() * 180 / kPi, car.YawRate() * 180 / kPi),
             (int)r.x + 12, (int)y, 14, std::fabs(car.BodySlip()) > 0.1 ? ORANGE : kText);
  }

  // Height the sensor panel needs (more once an AI is attached).
  inline float SensorPanelHeight(const AiInfo &ai) { return ai.attached ? 450.0f : 300.0f; }

  inline void DrawSensorPanel(Rectangle r, const SensorReading &sr, const SensorConfig &cfg, const AiInfo &ai)
  {
    using namespace Ui;
    Box(r, "AI VIEW  sensors");
    // radar: car at the bottom centre, nose up
    Rectangle v{r.x + 8, r.y + 26, r.width - 16, 190};
    DrawRectangleRec(v, Color{0, 0, 0, 100});
    Vector2 o{v.x + v.width / 2, v.y + v.height - 40};
    // square-root range scale: nearby walls stay readable, far ones still fit
    float radius = v.height - 50;
    auto toScreen = [&](Vec2 local) {
      double d = local.Length();
      double k = d > 1e-9 ? radius * std::sqrt(std::min(d, cfg.range) / cfg.range) / d : 0.0;
      return Vector2{o.x - (float)(local.y * k), o.y - (float)(local.x * k)};
    };
    DrawCircleLinesV(o, radius * (float)std::sqrt(10.0 / cfg.range), Color{255, 255, 255, 30});
    DrawCircleLinesV(o, radius * (float)std::sqrt(40.0 / cfg.range), Color{255, 255, 255, 30});
    DrawCircleLinesV(o, radius, Color{255, 255, 255, 30});
    BeginScissorLogical(v);
    for (size_t i = 0; i < sr.distance.size(); i++) {
      double a = sr.angle[i], d = sr.distance[i];
      Vector2 e = toScreen(Vec2(std::cos(a) * d, std::sin(a) * d));
      Color c = sr.hit[i] == RayHit::Car ? Color{255, 80, 80, 255}
              : sr.hit[i] == RayHit::Wall ? Lerp(Color{255, 120, 40, 255}, Color{255, 220, 90, 255}, (float)(d / cfg.range))
                                          : Color{120, 130, 140, 160};
      DrawLineEx(o, e, 1.5f, Color{c.r, c.g, c.b, 140});
      DrawCircleV(e, 3, c);
    }
    for (size_t k = 0; k < sr.ahead.size(); k++) {
      Vector2 p = toScreen(sr.ahead[k]);
      if (k > 0) {
        Vector2 q = toScreen(sr.ahead[k - 1]);
        DrawLineEx(q, p, 2, Color{80, 220, 230, 220});
      }
      DrawCircleV(p, 3, Color{80, 220, 230, 255});
    }
    EndScissorMode();
    DrawRectangle((int)o.x - 4, (int)o.y - 8, 8, 16, Color{255, 214, 102, 255});
    Ui::DrawT(TextFormat("rings 10 / 40 / %.0f m (sqrt scale)", cfg.range), (int)v.x + 4, (int)v.y + 4, 10, kDim);

    // ray distances as bars, left to right
    float y = v.y + v.height + 8;
    size_t n = sr.distance.size();
    float bw = (r.width - 20) / (float)std::max<size_t>(1, n);
    // display order: rear-left, left .. right, rear-right
    std::vector<size_t> order;
    for (size_t i = 0; i < n; i++) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sr.angle[a] > sr.angle[b]; });
    for (size_t k = 0; k < n; k++) {
      size_t i = order[k];
      float hgt = 36 * (float)(1 - sr.distance[i] / cfg.range);
      Color c = sr.hit[i] == RayHit::Car ? Color{255, 80, 80, 255} : Color{255, 160, 60, 255};
      DrawRectangle((int)(r.x + 10 + k * bw), (int)(y + 36 - hgt), (int)bw - 2, (int)hgt, c);
    }
    Ui::DrawT("closeness per ray (left .. right)", (int)r.x + 10, (int)y + 38, 10, kDim);
    y += 54;

    if (!ai.attached) {
      Ui::DrawT("no AI driver on this car", (int)r.x + 10, (int)y, 14, kDim);
      return;
    }
    Ui::DrawT(TextFormat("%s   Q %+.2f", ai.name.c_str(), ai.q), (int)r.x + 10, (int)y, 14, kText);
    y += 18;
    // observation strip
    size_t m = ai.observation.size();
    float ow = (r.width - 20) / (float)std::max<size_t>(1, m);
    for (size_t k = 0; k < m; k++) {
      float val = (float)Clamp(ai.observation[k], -1, 1);
      float hh = 14 * std::fabs(val);
      DrawRectangle((int)(r.x + 10 + k * ow), (int)(val >= 0 ? y + 14 - hh : y + 14), std::max(1, (int)ow - 1), (int)hh,
                    val >= 0 ? Color{120, 180, 255, 255} : Color{255, 140, 120, 255});
    }
    y += 34;
    for (const auto &term : ai.reward) {
      Ui::DrawT(TextFormat("%-10s %+7.3f", term.first.c_str(), term.second), (int)r.x + 10, (int)y, 12,
               term.second < 0 ? Color{255, 140, 120, 255} : kText);
      y += 14;
      if (y > r.y + r.height - 14) break;
    }
  }
}

#endif

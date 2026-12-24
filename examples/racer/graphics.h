#ifndef __RACER_GRAPHICS_H__
#define __RACER_GRAPHICS_H__

// Picture quality settings: the options that cost frame rate, a menu for them (G) and a
// small text file that remembers them. The sound's loudness and the gamepad's vibration are
// set there too; the presets leave those alone.

#include <raylib.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "hud.h"

namespace Racer
{
  struct GraphicsSettings
  {
    int trees = 0;        // 0 none .. 3 all; none by default, they cost the most after the resolution
    int shadows = 2;      // 0 none, 1 cars, 2 cars and scenery
    int trackside = 1;    // stands, billboards, buildings (distance boards always stay)
    int scale = 2;        // 3D resolution: 0 = 50 %, 1 = 75 %, 2 = 100 %
    int antialias = 1;    // 4x MSAA; chosen when the window opens, only works at 100 %
    int picture = 1;      // picture-in-picture: 0 every other frame, 1 every frame
    int sound = 2;        // 0 off, 1 low, 2 medium, 3 high
    int vibration = 2;    // gamepad: 0 off, 1 weak, 2 full

    double Vibration() const { return 0.5 * vibration; }
    float Volume() const { return sound <= 0 ? 0.0f : sound == 1 ? 0.18f : sound == 2 ? 0.42f : 0.9f; }
    float Scale() const { return 0.5f + 0.25f * scale; }

    // What has nothing to do with the picture comes from `o`: a preset must not change it.
    void KeepOthers(const GraphicsSettings &o) { sound = o.sound; vibration = o.vibration; }

    static GraphicsSettings Preset(int level)   // 0 low, 1 medium, 2 high
    {
      GraphicsSettings g;
      g.trees = level == 0 ? 0 : (level == 1 ? 2 : 3);
      if (level == 0) { g.shadows = 1; g.trackside = 0; g.scale = 1; g.antialias = 0; g.picture = 0; }
      if (level == 1) g.picture = 0;
      return g;
    }
    bool operator==(const GraphicsSettings &o) const
    {
      return trees == o.trees && shadows == o.shadows && trackside == o.trackside && scale == o.scale &&
             antialias == o.antialias && picture == o.picture && sound == o.sound && vibration == o.vibration;
    }
  };

  struct GraphicsOption
  {
    const char *label, *key;   // on screen / in the file
    int GraphicsSettings::*value;
    std::vector<const char *> names;
  };

  inline const std::vector<GraphicsOption> &GraphicsOptions()
  {
    static const std::vector<GraphicsOption> options = {
      {"Trees", "trees", &GraphicsSettings::trees, {"none", "few", "medium", "many"}},
      {"Shadows", "shadows", &GraphicsSettings::shadows, {"off", "cars only", "all"}},
      {"Stands and buildings", "trackside", &GraphicsSettings::trackside, {"off", "on"}},
      {"3D resolution", "scale", &GraphicsSettings::scale, {"50 %", "75 %", "100 %"}},
      {"Edge smoothing (next start)", "antialias", &GraphicsSettings::antialias, {"off", "on"}},
      {"Small picture", "picture", &GraphicsSettings::picture, {"half rate", "full rate"}},
      {"Sound (M: mute)", "sound", &GraphicsSettings::sound, {"off", "low", "medium", "high"}},
      {"Gamepad vibration", "vibration", &GraphicsSettings::vibration, {"off", "weak", "full"}},
    };
    return options;
  }

  inline const char *GraphicsFile() { return "models/racer_graphics.txt"; }

  // Missing file, unknown names and values out of range leave the defaults.
  inline GraphicsSettings LoadGraphics(const char *path = GraphicsFile())
  {
    GraphicsSettings g;
    FILE *f = std::fopen(path, "r");
    if (!f) return g;
    char key[32];
    int value;
    while (std::fscanf(f, "%31s %d", key, &value) == 2)
      for (const GraphicsOption &o : GraphicsOptions())
        if (std::strcmp(key, o.key) == 0 && value >= 0 && value < (int)o.names.size()) g.*o.value = value;
    std::fclose(f);
    return g;
  }

  inline bool SaveGraphics(const GraphicsSettings &g, const char *path = GraphicsFile())
  {
    FILE *f = std::fopen(path, "w");
    if (!f) return false;
    for (const GraphicsOption &o : GraphicsOptions()) std::fprintf(f, "%s %d\n", o.key, g.*o.value);
    return std::fclose(f) == 0;
  }

  class GraphicsMenu
  {
  public:
    bool open = false;

    // Arrow keys, the mouse (logical UI pixels) or the gamepad's D-pad (moveX / moveY: -1, 0, 1
    // in this frame, down positive); true if a setting changed.
    bool Update(GraphicsSettings &g, Rectangle r, Vector2 mouse, int moveX = 0, int moveY = 0)
    {
      if (!open) return false;
      const int rows = (int)GraphicsOptions().size() + 1;
      if (IsKeyPressed(KEY_DOWN) || moveY > 0) m_row = (m_row + 1) % rows;
      if (IsKeyPressed(KEY_UP) || moveY < 0) m_row = (m_row + rows - 1) % rows;
      int step = (IsKeyPressed(KEY_RIGHT) ? 1 : 0) - (IsKeyPressed(KEY_LEFT) ? 1 : 0);
      if (moveX != 0) step = moveX;
      for (int i = 0; i < rows; i++) {
        if (!CheckCollisionPointRec(mouse, Row(r, i))) continue;
        if (Vector2 d = GetMouseDelta(); d.x != 0 || d.y != 0) m_row = i;
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
          m_row = i;
          if (CheckCollisionPointRec(mouse, Arrow(r, i, -1))) step = -1;
          if (CheckCollisionPointRec(mouse, Arrow(r, i, 1))) step = 1;
        }
      }
      if (step == 0) return false;
      const GraphicsSettings before = g;
      if (m_row == 0) {
        int level = Level(g);
        g = GraphicsSettings::Preset(level < 0 ? (step > 0 ? 2 : 0) : std::clamp(level + step, 0, 2));
        g.KeepOthers(before);
      }
      else {
        const GraphicsOption &o = GraphicsOptions()[m_row - 1];
        g.*o.value = std::clamp(g.*o.value + step, 0, (int)o.names.size() - 1);
      }
      return !(g == before);
    }

    void Draw(const GraphicsSettings &g, Rectangle r) const
    {
      if (!open) return;
      DrawRectangleRounded(r, 0.04f, 6, Color{12, 16, 22, 190});   // more solid than the panels: it covers the car
      Ui::Box(r, "GRAPHICS");
      static const char *levels[3] = {"low", "medium", "high"};
      for (int i = 0; i <= (int)GraphicsOptions().size(); i++) {
        Rectangle row = Row(r, i);
        if (i == m_row) DrawRectangleRec(row, Color{255, 210, 60, 40});
        const char *label = "Preset", *value = Level(g) < 0 ? "custom" : levels[std::max(0, Level(g))];
        int at = Level(g), last = 2;
        if (i > 0) {
          const GraphicsOption &o = GraphicsOptions()[i - 1];
          label = o.label;
          at = g.*o.value;
          value = o.names[at];
          last = (int)o.names.size() - 1;
        }
        Ui::DrawT(label, (int)row.x + 12, (int)row.y + 7, 18, RAYWHITE, i == 0);
        Rectangle a = Arrow(r, i, -1), b = Arrow(r, i, 1);
        Color on{255, 210, 60, 255}, off{110, 116, 124, 255};
        Ui::DrawT("<", (int)a.x + 10, (int)a.y + 7, 18, at != 0 ? on : off, true);
        Ui::DrawT(">", (int)b.x + 10, (int)b.y + 7, 18, at != last ? on : off, true);
        float mid = (a.x + a.width + b.x) / 2;
        Ui::DrawT(value, mid - Ui::Measure(value, 18) / 2.0f, row.y + 7, 18, RAYWHITE);
      }
      const char *hint = "arrow keys, mouse or D-pad     G / B button close (the race is paused)";
      Ui::DrawT(hint, (int)r.x + 22, (int)(r.y + r.height - 56), 15, Color{190, 196, 204, 255});
      Ui::DrawT(TextFormat("now: %d FPS, limited to 60", GetFPS()), (int)r.x + 22, (int)(r.y + r.height - 32), 15, Color{120, 220, 120, 255});
    }

    static Rectangle Place(float sw, float sh)
    {
      float w = 540, h = 46 + 34 * (GraphicsOptions().size() + 1) + 68;
      return Rectangle{(sw - w) / 2, (sh - h) / 2, w, h};
    }

  private:
    int m_row = 0;

    static int Level(const GraphicsSettings &g)
    {
      for (int i = 0; i < 3; i++) {
        GraphicsSettings p = GraphicsSettings::Preset(i);
        p.KeepOthers(g);
        if (g == p) return i;
      }
      return -1;
    }
    static Rectangle Row(Rectangle r, int i) { return Rectangle{r.x + 10, r.y + 40 + 34 * i, r.width - 20, 32}; }
    static Rectangle Arrow(Rectangle r, int i, int side)
    {
      Rectangle row = Row(r, i);
      return Rectangle{side < 0 ? row.x + row.width - 210 : row.x + row.width - 34, row.y, 32, row.height};
    }
  };
}

#endif

#ifndef __RACER_TAGS_H__
#define __RACER_TAGS_H__

// Name tags above the cars. A tag starts just above its car's outline on the screen and
// moves up until it covers neither another tag nor another car; a thin line then links it
// to its car.

#include <raylib.h>
#include <raymath.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "hud.h"
#include "render3d.h"
#include "vehicle.h"

namespace Racer
{
  struct TagBox
  {
    int car = 0;
    Rectangle car2d{};    // the car's outline on the screen
    Rectangle rect{};     // the tag; LayoutTags() lowers rect.y (moves it up)
  };

  // Places the tags in order: earlier ones stay closer to their cars.
  inline void LayoutTags(std::vector<TagBox> &tags)
  {
    const float gap = 2;
    for (size_t i = 0; i < tags.size(); i++) {
      Rectangle &r = tags[i].rect;
      bool moved = true;
      while (moved) {   // every move is upwards past one obstacle, so this ends
        moved = false;
        for (size_t j = 0; j < tags.size(); j++) {
          if (j == i) continue;
          if (CheckCollisionRecs(r, tags[j].car2d)) { r.y = tags[j].car2d.y - r.height - gap; moved = true; }
          if (j < i && CheckCollisionRecs(r, tags[j].rect)) { r.y = tags[j].rect.y - r.height - gap; moved = true; }
        }
      }
    }
  }

  // Outline of a car in logical UI pixels; false if any of it is behind the camera.
  inline bool CarOutline(const Vehicle &car, const Camera3D &cam, float ui, Rectangle &out)
  {
    Vector3 view = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
    Vec2 corners[4];
    car.Corners(corners);
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (const Vec2 &c : corners) {
      for (double h : {0.0, 1.3}) {
        Vector3 p = To3(c, h);
        if (Vector3DotProduct(Vector3Subtract(p, cam.position), view) < 0.5f) return false;
        Vector2 s = GetWorldToScreen(p, cam);
        x0 = std::min(x0, s.x / ui); x1 = std::max(x1, s.x / ui);
        y0 = std::min(y0, s.y / ui); y1 = std::max(y1, s.y / ui);
      }
    }
    out = Rectangle{x0, y0, x1 - x0, y1 - y0};
    return true;
  }

  class NameTags
  {
  public:
    // Call inside the UI's Camera2D. `skip` is a car without a tag (-1: none); it still
    // counts as an obstacle.
    void Draw(const std::vector<Vehicle> &cars, const std::vector<std::string> &names, const std::vector<int> &place,
              int selected, int skip, const Camera3D &cam, float ui, float dt)
    {
      const float fontSize = 16, height = 20, sw = GetScreenWidth() / ui, sh = GetScreenHeight() / ui;
      m_lift.resize(cars.size(), -1.0f);
      std::vector<TagBox> tags;
      std::vector<bool> visible(cars.size(), false);
      for (int i = 0; i < (int)cars.size(); i++) {
        TagBox t;
        t.car = i;
        if (!CarOutline(cars[i], cam, ui, t.car2d)) continue;
        const Rectangle &c = t.car2d;
        if (c.x > sw || c.y > sh || c.x + c.width < 0 || c.y + c.height < 0) continue;
        if (i != skip) {
          float w = (float)Ui::Measure(Text(i, names, place), (int)fontSize) + 8;
          t.rect = Rectangle{c.x + c.width / 2 - w / 2, c.y - height - 4, w, height};
        }
        visible[i] = true;
        tags.push_back(t);
      }
      // A fixed order (selected car, then car number) keeps tags from swapping places when
      // cars overtake or the distance to the camera changes.
      std::stable_sort(tags.begin(), tags.end(), [&](const TagBox &a, const TagBox &b) {
        return (a.car == selected) > (b.car == selected);
      });
      LayoutTags(tags);

      // ease the lift above the car, so a tag slides past an obstacle instead of jumping
      for (TagBox &t : tags) {
        float lift = t.car2d.y - t.rect.y, &shown = m_lift[t.car];
        shown = shown < 0 ? lift : shown + (lift - shown) * (1 - expf(-dt * 12));
        t.rect.y = t.car2d.y - shown;
      }
      for (size_t i = 0; i < cars.size(); i++)
        if (!visible[i]) m_lift[i] = -1;

      for (const TagBox &t : tags) {
        if (t.car == skip || m_lift[t.car] < height + 10) continue;
        float x = t.rect.x + t.rect.width / 2;
        DrawLineEx(Vector2{x, t.rect.y + height}, Vector2{x, t.car2d.y + 2}, 1.5f, Color{255, 255, 255, 150});
      }
      for (size_t k = tags.size(); k-- > 0;) {   // the selected car's tag last, on top
        const TagBox &t = tags[k];
        if (t.car == skip) continue;
        bool sel = t.car == selected;
        DrawRectangleRec(t.rect, sel ? Color{255, 210, 60, 220} : Color{0, 0, 0, 150});
        Ui::DrawT(Text(t.car, names, place), (int)t.rect.x + 4, (int)t.rect.y + 2, (int)fontSize, sel ? BLACK : RAYWHITE);
      }
    }

  private:
    std::vector<float> m_lift;   // current height of each tag above its car's outline; < 0: not shown

    static const char *Text(int i, const std::vector<std::string> &names, const std::vector<int> &place)
    {
      return TextFormat("%d %s", place[i], names[i].c_str());
    }
  };
}

#endif

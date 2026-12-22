#ifndef __RACER_LAYOUT_H__
#define __RACER_LAYOUT_H__

// Where the monitor panels go, and which part of the window they leave free. The camera
// keeps the followed car and the road ahead of it in the free part.

#include <raylib.h>
#include <algorithm>
#include <vector>

namespace Racer
{
  // Which panels are open; the GUI keeps one set per camera mode.
  struct PanelToggles
  {
    bool race = true, driver = true, tires = true, sensors = true, pip = true;
  };

  struct PanelLayout
  {
    Rectangle race{}, standings{}, driver{}, tires{}, sensors{}, pip{};   // width 0: closed
    Rectangle free{};                                                     // largest open area
  };

  // Largest rectangle inside `area` that touches none of `blocks`. Its edges always lie on
  // edges of the blocks or of the area, so trying all of those is exact (few panels).
  inline Rectangle LargestFreeArea(Rectangle area, const std::vector<Rectangle> &blocks)
  {
    std::vector<float> xs{area.x, area.x + area.width}, ys{area.y, area.y + area.height};
    for (const Rectangle &b : blocks) {
      for (float x : {b.x, b.x + b.width}) if (x > area.x && x < area.x + area.width) xs.push_back(x);
      for (float y : {b.y, b.y + b.height}) if (y > area.y && y < area.y + area.height) ys.push_back(y);
    }
    std::sort(xs.begin(), xs.end());
    std::sort(ys.begin(), ys.end());
    Rectangle best{area.x, area.y, 0, 0};
    for (float x0 : xs) for (float x1 : xs) for (float y0 : ys) for (float y1 : ys) {
      if (x1 <= x0 || y1 <= y0 || (x1 - x0) * (y1 - y0) <= best.width * best.height) continue;
      Rectangle r{x0, y0, x1 - x0, y1 - y0};
      bool open = std::none_of(blocks.begin(), blocks.end(), [&](const Rectangle &b) { return CheckCollisionRecs(r, b); });
      if (open) best = r;
    }
    return best;
  }

  // `sw` x `sh`: window in logical pixels; `hud` false: everything closed.
  inline PanelLayout LayoutPanels(const PanelToggles &on, bool hud, float sw, float sh, int cars, float sensorHeight)
  {
    PanelLayout l;
    std::vector<Rectangle> blocks;
    auto open = [&](Rectangle &slot, bool show, Rectangle r) {
      if (!hud || !show) return;
      slot = r;
      blocks.push_back(Rectangle{r.x - 6, r.y - 6, r.width + 12, r.height + 12});
    };
    float standH = 34.0f + 20.0f * cars;
    open(l.race, on.race, Rectangle{10, 10, 330, 400});
    open(l.standings, true, Rectangle{sw - 230, 10, 220, standH});
    open(l.driver, on.driver, Rectangle{10, sh - 290, 440, 280});
    open(l.tires, on.tires, Rectangle{sw - 530, sh - 310, 520, 300});
    open(l.sensors, on.sensors, Rectangle{sw - 340, standH + 20, 330, sensorHeight});
    // the picture-in-picture takes a free corner on the right; only when there is none does
    // it sit at the top, where it hides more of the view
    Rectangle pip{sw - 760, 10, 400, 225};
    if (!on.tires) pip = Rectangle{sw - 410, sh - 235, 400, 225};
    else if (!on.sensors) pip = Rectangle{sw - 410, standH + 23, 400, 225};
    open(l.pip, on.pip, pip);
    l.free = LargestFreeArea(Rectangle{0, 0, sw, sh}, blocks);
    return l;
  }
}

#endif

#ifndef __RACER_TRACK_H__
#define __RACER_TRACK_H__

// Closed race track (header-only, no raylib).
//
// The centre line is a closed centripetal Catmull-Rom spline through control points,
// resampled every kSpacing metres. Across the track, measured from the centre line:
//   |lateral| <= halfWidth                     asphalt
//   halfWidth .. halfWidth + curbWidth         curb (only in corners)
//   .. wallOffset                              grass run-off
//   wallOffset                                 wall (line segments, normals face the track)
// Progress along the track is the arc length s of the nearest centre-line point.
// Walls are indexed by a uniform grid for collision queries and ray casts.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
#include "math2.h"

namespace Racer
{
  struct WallSegment
  {
    Vec2 a, b;
    Vec2 normal;   // unit, pointing towards the track
  };

  struct TrackPoint
  {
    Vec2 pos, tangent, normal;   // normal = left of the direction of travel
    double s = 0;                // arc length from the start line
    double curvature = 0;        // 1/m, positive turning left
    bool curb = false;
  };

  struct TrackProjection
  {
    int index = 0;          // segment index (point index .. index+1)
    double s = 0;           // arc length
    double lateral = 0;     // signed distance from the centre line (+ left)
    Vec2 tangent;           // direction of travel at that point
    double distance = 0;    // |lateral|
  };

  enum class Surface { Asphalt, Curb, Grass };

  class Track
  {
  public:
    static constexpr double kSpacing = 2.0;
    double halfWidth = 6.0;
    double curbWidth = 1.0;
    double wallOffset = 11.0;

    std::vector<Vec2> control;
    std::vector<TrackPoint> points;
    std::vector<WallSegment> walls;   // left wall segments first, then right
    double length = 0;
    double minRadius = 0;

    // ---- construction ----

    // The fixed reference circuit (~2.3 km): long straight, fast sweepers, a hairpin.
    static Track Standard()
    {
      std::vector<Vec2> pts = {{-100, -150}, {60, -152}, {200, -140}, {262, -82}, {242, 0}, {172, 28},
                               {148, 92}, {212, 150}, {188, 226}, {112, 214}, {44, 140}, {-28, 172},
                               {-120, 204}, {-202, 150}, {-212, 62}, {-150, 12}, {-214, -60}, {-190, -132}};
      for (Vec2 &p : pts) p = p * 1.35;
      Track t;
      t.Build(pts);
      return t;
    }

    // A random closed circuit; the same seed always gives the same track.
    static Track Random(uint32_t seed)
    {
      std::mt19937 rng(seed);
      std::uniform_real_distribution<double> u(0.0, 1.0);
      for (int attempt = 0; attempt < 500; attempt++) {
        int n = 8 + (int)(u(rng) * 7);   // 8..14 control points
        double rx = 160 + 120 * u(rng), ry = 120 + 100 * u(rng);
        std::vector<Vec2> pts;
        for (int i = 0; i < n; i++) {
          double ang = 2 * kPi * (i + (u(rng) - 0.5) * 0.6) / n;
          double r = 0.55 + 0.45 * u(rng);
          pts.push_back(Vec2(rx * r * std::cos(ang), ry * r * std::sin(ang)));
        }
        Track t;
        t.Build(pts);
        if (t.Valid()) return t;
      }
      return Standard();   // practically unreachable
    }

    // Two straights joined by half circles, for high-speed and straight-line training. The
    // start line is kOvalStart m into a straight, so the grid is not in the corner.
    // Control points are dense: sparse ones make the spline overshoot where arc meets line.
    static Track Oval(double straight = 1200.0, double radius = 80.0, bool clockwise = false)
    {
      const double kOvalStart = 40.0, kStep = 4.0;
      std::vector<Vec2> pts;
      double h = straight / 2;
      int ns = std::max(4, (int)std::round(straight / kStep)), na = std::max(12, (int)std::round(kPi * radius / kStep));
      int first = std::min(ns / 4, (int)std::round(kOvalStart / kStep));
      for (int i = first; i < ns; i++) pts.push_back(Vec2(-h + straight * i / ns, -radius));
      for (int i = 0; i < na; i++) {
        double a = -kPi / 2 + kPi * i / na;
        pts.push_back(Vec2(h + radius * std::cos(a), radius * std::sin(a)));
      }
      for (int i = 0; i < ns; i++) pts.push_back(Vec2(h - straight * i / ns, radius));
      for (int i = 0; i < na; i++) {
        double a = kPi / 2 + kPi * i / na;
        pts.push_back(Vec2(-h + radius * std::cos(a), radius * std::sin(a)));
      }
      for (int i = 0; i < first; i++) pts.push_back(Vec2(-h + straight * i / ns, -radius));
      if (clockwise)
        for (Vec2 &p : pts) p.y = -p.y;
      Track t;
      t.Build(pts);
      return t;
    }

    // Separation between non-adjacent parts, wall folding and length are all sane.
    bool Valid() const
    {
      if (points.size() < 50 || length < 700 || length > 3500) return false;
      if (minRadius < wallOffset + 3) return false;
      double clearance = 2 * wallOffset + 4;
      size_t n = points.size();
      int skip = (int)(3 * wallOffset * kPi / kSpacing);   // ignore neighbours along the track
      for (size_t i = 0; i < n; i += 2) {
        for (size_t j = i + skip; j < n; j += 2) {
          size_t gap = std::min(j - i, n - (j - i));
          if ((int)gap < skip) continue;
          Vec2 d = points[i].pos - points[j].pos;
          if (Dot(d, d) < clearance * clearance) return false;
        }
      }
      return true;
    }

    void Build(const std::vector<Vec2> &ctrl)
    {
      control = ctrl;
      // dense spline samples
      std::vector<Vec2> dense;
      size_t n = ctrl.size();
      for (size_t i = 0; i < n; i++) {
        const Vec2 &p0 = ctrl[(i + n - 1) % n], &p1 = ctrl[i], &p2 = ctrl[(i + 1) % n], &p3 = ctrl[(i + 2) % n];
        int steps = std::max(8, (int)((p2 - p1).Length() / 0.5));
        for (int k = 0; k < steps; k++) dense.push_back(CatmullRom(p0, p1, p2, p3, (double)k / steps));
      }
      // resample at equal arc length
      std::vector<double> cum(dense.size() + 1, 0.0);
      for (size_t i = 0; i < dense.size(); i++) cum[i + 1] = cum[i] + (dense[(i + 1) % dense.size()] - dense[i]).Length();
      double total = cum.back();
      int count = std::max(3, (int)std::round(total / kSpacing));
      double step = total / count;
      points.assign(count, TrackPoint());
      size_t seg = 0;
      for (int i = 0; i < count; i++) {
        double s = i * step;
        while (seg + 1 < dense.size() && cum[seg + 1] < s) seg++;
        double f = (s - cum[seg]) / std::max(1e-9, cum[seg + 1] - cum[seg]);
        points[i].pos = dense[seg] + (dense[(seg + 1) % dense.size()] - dense[seg]) * f;
      }
      // tangents, arc length, curvature
      length = 0;
      for (int i = 0; i < count; i++) {
        Vec2 d = points[(i + 1) % count].pos - points[(i + count - 1) % count].pos;
        double l = d.Length();
        points[i].tangent = d * (1.0 / l);
        points[i].normal = Vec2(-points[i].tangent.y, points[i].tangent.x);
        points[i].s = length;
        length += (points[(i + 1) % count].pos - points[i].pos).Length();
      }
      std::vector<double> raw(count);
      for (int i = 0; i < count; i++) {
        const Vec2 &a = points[(i + count - 1) % count].tangent, &b = points[(i + 1) % count].tangent;
        raw[i] = std::atan2(Cross(a, b), Dot(a, b)) / (2 * step);
      }
      minRadius = 1e9;
      for (int i = 0; i < count; i++) {
        double sum = 0;
        for (int k = -2; k <= 2; k++) sum += raw[(i + k + count) % count];
        points[i].curvature = sum / 5;
        minRadius = std::min(minRadius, 1.0 / std::max(1e-9, std::fabs(raw[i])));
      }
      // curbs where the corner is tight enough, extended a little each way
      const double curbCurv = 1.0 / 90;
      for (int i = 0; i < count; i++) {
        bool tight = false;
        for (int k = -4; k <= 4 && !tight; k++) tight = std::fabs(points[(i + k + count) % count].curvature) > curbCurv;
        points[i].curb = tight;
      }
      BuildWalls();
    }

    // ---- queries ----

    const TrackPoint &At(int i) const { int n = (int)points.size(); return points[((i % n) + n) % n]; }

    // Position and heading at arc length s, offset sideways by `lateral`.
    Vec2 PointAt(double s, double lateral, Vec2 *tangent = nullptr) const
    {
      s = Wrap(s);
      int n = (int)points.size();
      int i = std::min(n - 1, (int)(s / length * n));
      while (i > 0 && points[i].s > s) i--;
      while (i < n - 1 && points[i + 1].s <= s) i++;
      const TrackPoint &a = points[i], &b = At(i + 1);
      double segLen = (b.pos - a.pos).Length();
      double f = Clamp((s - a.s) / std::max(1e-9, segLen), 0, 1);
      Vec2 t = a.tangent * (1 - f) + b.tangent * f;
      t = t * (1.0 / t.Length());
      if (tangent) *tangent = t;
      Vec2 p = a.pos + (b.pos - a.pos) * f;
      return p + Vec2(-t.y, t.x) * lateral;
    }

    double Wrap(double s) const
    {
      s = std::fmod(s, length);
      return s < 0 ? s + length : s;
    }
    // Shortest signed difference a - b along the loop.
    double Delta(double a, double b) const
    {
      double d = std::fmod(a - b, length);
      if (d > length / 2) d -= length;
      if (d < -length / 2) d += length;
      return d;
    }

    // Nearest centre-line point. With a hint (last index) only nearby segments are searched.
    TrackProjection Project(Vec2 p, int hint = -1) const
    {
      int n = (int)points.size();
      TrackProjection best;
      double bestD = 1e18;
      auto test = [&](int i) {
        const TrackPoint &a = At(i), &b = At(i + 1);
        Vec2 e = b.pos - a.pos;
        double l2 = Dot(e, e);
        double f = Clamp(Dot(p - a.pos, e) / l2, 0, 1);
        Vec2 q = a.pos + e * f;
        double d2 = Dot(p - q, p - q);
        if (d2 < bestD) {
          bestD = d2;
          best.index = ((i % n) + n) % n;
          best.s = Wrap(a.s + f * std::sqrt(l2));
          Vec2 t = a.tangent * (1 - f) + b.tangent * f;
          best.tangent = t * (1.0 / t.Length());
          best.lateral = Cross(best.tangent, p - q) >= 0 ? std::sqrt(d2) : -std::sqrt(d2);
        }
      };
      if (hint >= 0) {
        for (int k = -20; k <= 20; k++) test(hint + k);
        if (bestD > wallOffset * wallOffset * 2.25) hint = -1;   // lost: search everything
      }
      if (hint < 0) {
        bestD = 1e18;
        for (int i = 0; i < n; i++) test(i);
      }
      best.distance = std::fabs(best.lateral);
      return best;
    }

    Surface SurfaceAt(const TrackProjection &pr) const
    {
      if (pr.distance <= halfWidth) return Surface::Asphalt;
      if (pr.distance <= halfWidth + curbWidth && points[pr.index].curb) return Surface::Curb;
      return Surface::Grass;
    }

    // Wall segments whose bounding boxes touch the box [lo, hi]. `out` is cleared.
    void QueryWalls(Vec2 lo, Vec2 hi, std::vector<int> &out) const
    {
      out.clear();
      m_stamp++;
      int x0, y0, x1, y1;
      Cell(lo, x0, y0);
      Cell(hi, x1, y1);
      for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
          for (int id : m_cells[y * m_gridW + x]) {
            if (m_seen[id] == m_stamp) continue;
            m_seen[id] = m_stamp;
            out.push_back(id);
          }
        }
      }
    }

    // Distance along the unit direction `dir` to the first wall, or maxDist if none.
    double Raycast(Vec2 origin, Vec2 dir, double maxDist) const
    {
      // walk the grid cells along the ray (Amanatides & Woo)
      double best = maxDist;
      int cx, cy;
      Cell(origin, cx, cy);
      int stepX = dir.x > 0 ? 1 : -1, stepY = dir.y > 0 ? 1 : -1;
      double nextX = m_origin.x + (cx + (stepX > 0)) * kCell, nextY = m_origin.y + (cy + (stepY > 0)) * kCell;
      double tMaxX = std::fabs(dir.x) < 1e-12 ? 1e18 : (nextX - origin.x) / dir.x;
      double tMaxY = std::fabs(dir.y) < 1e-12 ? 1e18 : (nextY - origin.y) / dir.y;
      double tDeltaX = std::fabs(dir.x) < 1e-12 ? 1e18 : kCell / std::fabs(dir.x);
      double tDeltaY = std::fabs(dir.y) < 1e-12 ? 1e18 : kCell / std::fabs(dir.y);
      m_stamp++;
      double tCell = 0;
      while (tCell < best) {
        if (cx < 0 || cy < 0 || cx >= m_gridW || cy >= m_gridH) break;
        for (int id : m_cells[cy * m_gridW + cx]) {
          if (m_seen[id] == m_stamp) continue;
          m_seen[id] = m_stamp;
          double t = RaySegment(origin, dir, walls[id].a, walls[id].b);
          if (t < best) best = t;
        }
        if (tMaxX < tMaxY) { tCell = tMaxX; tMaxX += tDeltaX; cx += stepX; }
        else { tCell = tMaxY; tMaxY += tDeltaY; cy += stepY; }
      }
      return best;
    }

    static double RaySegment(Vec2 o, Vec2 d, Vec2 a, Vec2 b)
    {
      Vec2 e = b - a;
      double den = Cross(d, e);
      if (std::fabs(den) < 1e-12) return 1e18;
      Vec2 ao = a - o;
      double t = Cross(ao, e) / den;
      double u = Cross(ao, d) / den;
      if (t < 0 || u < 0 || u > 1) return 1e18;
      return t;
    }

    // Starting grid slot k (0 = pole): two columns behind the start line.
    void GridSlot(int k, Vec2 &pos, double &heading) const
    {
      Vec2 t;
      pos = PointAt(-6.0 - 7.0 * k, (k % 2 == 0 ? 2.5 : -2.5), &t);
      heading = std::atan2(t.y, t.x);
    }

  private:
    static constexpr double kCell = 8.0;
    Vec2 m_origin;
    int m_gridW = 0, m_gridH = 0;
    std::vector<std::vector<int>> m_cells;
    mutable std::vector<uint32_t> m_seen;
    mutable uint32_t m_stamp = 0;

    static Vec2 CatmullRom(const Vec2 &p0, const Vec2 &p1, const Vec2 &p2, const Vec2 &p3, double t)
    {
      // centripetal parameterisation (no cusps or self-loops within a segment)
      auto knot = [](double ti, const Vec2 &a, const Vec2 &b) {
        return ti + std::sqrt(std::max(1e-6, (b - a).Length()));
      };
      double t0 = 0, t1 = knot(t0, p0, p1), t2 = knot(t1, p1, p2), t3 = knot(t2, p2, p3);
      double tt = t1 + (t2 - t1) * t;
      Vec2 a1 = p0 * ((t1 - tt) / (t1 - t0)) + p1 * ((tt - t0) / (t1 - t0));
      Vec2 a2 = p1 * ((t2 - tt) / (t2 - t1)) + p2 * ((tt - t1) / (t2 - t1));
      Vec2 a3 = p2 * ((t3 - tt) / (t3 - t2)) + p3 * ((tt - t2) / (t3 - t2));
      Vec2 b1 = a1 * ((t2 - tt) / (t2 - t0)) + a2 * ((tt - t0) / (t2 - t0));
      Vec2 b2 = a2 * ((t3 - tt) / (t3 - t1)) + a3 * ((tt - t1) / (t3 - t1));
      return b1 * ((t2 - tt) / (t2 - t1)) + b2 * ((tt - t1) / (t2 - t1));
    }

    void Cell(Vec2 p, int &x, int &y) const
    {
      x = std::clamp((int)std::floor((p.x - m_origin.x) / kCell), 0, m_gridW - 1);
      y = std::clamp((int)std::floor((p.y - m_origin.y) / kCell), 0, m_gridH - 1);
    }

    void BuildWalls()
    {
      walls.clear();
      int n = (int)points.size();
      for (int side = 0; side < 2; side++) {
        double off = side == 0 ? wallOffset : -wallOffset;
        for (int i = 0; i < n; i++) {
          WallSegment w;
          w.a = points[i].pos + points[i].normal * off;
          w.b = At(i + 1).pos + At(i + 1).normal * off;
          Vec2 d = w.b - w.a;
          d = d * (1.0 / std::max(1e-9, d.Length()));
          // left wall: the track is on its right; right wall: on its left
          w.normal = side == 0 ? Vec2(d.y, -d.x) : Vec2(-d.y, d.x);
          walls.push_back(w);
        }
      }
      // grid
      Vec2 lo(1e18, 1e18), hi(-1e18, -1e18);
      for (const WallSegment &w : walls) {
        lo = Vec2(std::min({lo.x, w.a.x, w.b.x}), std::min({lo.y, w.a.y, w.b.y}));
        hi = Vec2(std::max({hi.x, w.a.x, w.b.x}), std::max({hi.y, w.a.y, w.b.y}));
      }
      m_origin = lo - Vec2(kCell, kCell);
      m_gridW = (int)((hi.x - m_origin.x) / kCell) + 2;
      m_gridH = (int)((hi.y - m_origin.y) / kCell) + 2;
      m_cells.assign(m_gridW * m_gridH, {});
      for (int id = 0; id < (int)walls.size(); id++) {
        const WallSegment &w = walls[id];
        int x0, y0, x1, y1;
        Cell(Vec2(std::min(w.a.x, w.b.x), std::min(w.a.y, w.b.y)), x0, y0);
        Cell(Vec2(std::max(w.a.x, w.b.x), std::max(w.a.y, w.b.y)), x1, y1);
        for (int y = y0; y <= y1; y++)
          for (int x = x0; x <= x1; x++) m_cells[y * m_gridW + x].push_back(id);
      }
      m_seen.assign(walls.size(), 0);
      m_stamp = 0;
    }
  };
}

#endif

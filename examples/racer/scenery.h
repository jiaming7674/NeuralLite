#ifndef __RACER_SCENERY_H__
#define __RACER_SCENERY_H__

// Everything around the circuit that is only there to be looked at: grass, gravel, woods,
// braking boards, billboards, stands, buildings, a lake and shadows. Nothing here has any effect on the physics:
// the gravel, for one, drives exactly like the grass it is painted over.

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <vector>
#include "mesh.h"
#include "terrain.h"
#include "track.h"

namespace Racer
{
  // Direction the sunlight travels (raylib axes); the lighting shader and the shadows use it.
  inline Vector3 SunDirection() { return Vector3Normalize(Vector3{-0.45f, -0.8f, -0.35f}); }

  // A mesh of the scene and what decides whether it is drawn.
  struct ScenePart
  {
    enum Kind { Solid, Decal, Shadow };   // decals and shadows are see-through, drawn last
    Mesh mesh{};
    Kind kind = Solid;
    bool optional = false;   // stands, billboards and buildings: can be switched off
    int tier = 0;            // trees: drawn at tree levels >= tier
  };

  // A run of kerbed track points (first..last, may run past the end of the lap).
  struct Corner
  {
    int first = 0, last = 0;
    double outside = 1;    // side of the track the corner throws cars to: +1 left, -1 right
    double approach = 0;   // metres since the previous corner
  };

  inline std::vector<Corner> FindCorners(const Track &t)
  {
    std::vector<Corner> corners;
    int n = (int)t.points.size(), start = 0;
    while (start < n && t.At(start).curb) start++;   // begin between two corners
    if (start == n) return corners;
    int previousEnd = -1;
    for (int i = start; i < start + n; i++) {
      if (!t.At(i).curb) continue;
      Corner c;
      c.first = c.last = i;
      double turn = 0;
      while (t.At(c.last).curb) turn += t.At(c.last++).curvature;
      c.outside = turn > 0 ? -1 : 1;
      c.approach = previousEnd < 0 ? 0 : (c.first - previousEnd) * Track::kSpacing;
      previousEnd = c.last;
      i = c.last;
      corners.push_back(c);
    }
    if (!corners.empty()) corners[0].approach = (corners[0].first + n - previousEnd) * Track::kSpacing;
    return corners;
  }

  // Lateral offset of the line of least curvature at every track point: wide into a corner,
  // to the inside at its middle and wide again out of it. Only used to paint tire marks.
  inline std::vector<double> RacingLine(const Track &t)
  {
    const int n = (int)t.points.size();
    const double most = t.halfWidth - 1.8;
    std::vector<double> x(n, 0.0);
    auto q = [&](int i) { i = (i % n + n) % n; return t.points[i].pos + t.points[i].normal * x[i]; };
    for (int k : {32, 16, 8, 4, 2, 1}) {   // long bends first, then the details
      for (int sweep = 0; sweep < 80; sweep++) {
        for (int i = 0; i < n; i++) {
          Vec2 smooth = ((q(i - k) + q(i + k)) * 4 - (q(i - 2 * k) + q(i + 2 * k))) * (1 / 6.0);
          x[i] = std::clamp(Dot(smooth - t.points[i].pos, t.points[i].normal), -most, most);
        }
      }
    }
    return x;
  }

  class SceneryBuilder
  {
  public:
    SceneryBuilder(const Track &track, const Landscape &land, uint32_t seed)
      : m_t(track), m_land(land), m_rng(seed), m_corners(FindCorners(track))
    {
      FindSites();
      ShapeGround();
    }

    std::vector<ScenePart> Build()
    {
      std::vector<ScenePart> parts;
      auto add = [&](MeshBuilder &mb, ScenePart::Kind kind, bool optional, int tier) {
        if (!mb.Empty()) parts.push_back({mb.Build(), kind, optional, tier});
      };
      parts.push_back({Ground(), ScenePart::Solid, false, 0});
      MeshBuilder road;
      RoadWear(road);
      add(road, ScenePart::Decal, false, 0);

      MeshBuilder fixed, fixedShadow, extra, extraShadow;
      m_shadow = &fixedShadow;
      Gantry(fixed);
      m_shadow = &extraShadow;
      if (!Stand(extra, 0, -1, 28)) Stand(extra, 0, 1, 28);
      for (double half : {30.0, 22.0, 15.0})
        if (Pits(extra, 1, half) || Pits(extra, -1, half)) break;
      m_shadow = &fixedShadow;
      for (const Corner &c : m_corners) Boards(fixed, c);
      m_shadow = &extraShadow;
      int stands = 0;   // small stands looking into the braking zones of a few corners
      for (const Corner &c : m_corners)
        if (stands < 4 && c.approach > 90 && Stand(extra, c.first - 14, c.outside, 11)) stands++;
      Billboards(extra);
      Village(extra);
      add(fixed, ScenePart::Solid, false, 0);
      add(fixedShadow, ScenePart::Shadow, false, 0);
      add(extra, ScenePart::Solid, true, 0);
      add(extraShadow, ScenePart::Shadow, true, 0);
      Trees(parts);
      return parts;
    }

  private:

    // Grass in soft irregular patches, darker under the woods and drier further out.
    Mesh Ground()
    {
      MeshBuilder mb;
      const int n = m_n;
      auto at = [&](int i, int j) { return m_lo + Vec2(i * kTile, j * kTile); };
      auto up = [&](int i, int j) { return To3(at(i, j), m_height[i * (n + 1) + j] - 0.03); };
      std::vector<Color> colors((n + 1) * (n + 1));
      for (int i = 0; i <= n; i++) for (int j = 0; j <= n; j++) colors[i * (n + 1) + j] = Grass(at(i, j));
      for (int i = 0; i <= n; i++) for (int j = 0; j <= n; j++)   // sand and mud around the lake
        if (m_lake.r > 0 && (at(i, j) - m_lake.p).Length() < m_lake.r * 1.3) {
          double h = m_height[i * (n + 1) + j];
          Color &c = colors[i * (n + 1) + j];
          c = ColorLerp(c, Color{176, 164, 122, 255}, (float)Landscape::Rise(-h, 0.0, 0.5));
        }
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
          Vector3 a = up(i, j), b = up(i + 1, j), c = up(i + 1, j + 1), d = up(i, j + 1);
          Color ca = colors[i * (n + 1) + j], cb = colors[(i + 1) * (n + 1) + j];
          Color cc = colors[(i + 1) * (n + 1) + j + 1], cd = colors[i * (n + 1) + j + 1];
          mb.Tri(a, b, c, ca, cb, cc);
          mb.Tri(a, c, d, ca, cc, cd);
        }
      }
      Verge(mb);
      if (m_lake.r > 0) {   // a flat sheet; the ground around it hides its edge
        const int sides = 28;
        const Color deep{62, 112, 148, 255}, shallow{112, 160, 176, 255};
        for (int k = 0; k < sides; k++) {
          double a0 = 2 * kPi * k / sides, a1 = 2 * kPi * (k + 1) / sides;
          Vec2 p = Vec2(std::cos(a0), std::sin(a0)) * (m_lake.r * 1.4), q = Vec2(std::cos(a1), std::sin(a1)) * (m_lake.r * 1.4);
          mb.Tri(To3(m_lake.p, -0.6), To3(m_lake.p + p, -0.6), To3(m_lake.p + q, -0.6), deep, shallow, shallow);
        }
      }
      return mb.Build();
    }

    // Woods where the noise says so, a few single trees and bushes elsewhere, and simpler
    // trees up the hillsides. One mesh per 300 m square, so the scene can leave out those
    // the camera does not see: together they are most of the triangles in the picture. Every
    // square is split into three tiers, so fewer trees can be drawn without rebuilding.
    void Trees(std::vector<ScenePart> &parts)
    {
      struct Square { MeshBuilder trees, shadows; };
      std::map<std::pair<int, std::pair<int, int>>, Square> squares;
      auto square = [&](Vec2 p) -> Square & {
        double pick = U();
        int tier = pick < 0.3 ? 1 : (pick < 0.6 ? 2 : 3);
        return squares[{tier, {(int)std::floor(p.x / 300), (int)std::floor(p.y / 300)}}];
      };
      const double cell = 12, reach = m_land.inner + 40;
      for (double x = -reach; x < reach; x += cell) {
        for (double y = -reach; y < reach; y += cell) {
          Vec2 p = m_land.centre + Vec2(x + cell * U(), y + cell * U());
          double chance = U(), kind = U();
          float size = (float)U();
          if ((p - m_land.centre).Length() > reach) continue;
          double wood = Woods(p);
          bool inWood = chance < wood * 0.85;
          if (!inWood && chance > wood * 0.85 + 0.035) continue;
          if (!Clear(p, m_t.wallOffset + 7) || !Free(p, 4)) continue;
          Vector3 base = To3(p, GroundHeight(p) - 0.1);
          Square &sq = square(p);
          MeshBuilder &mb = sq.trees;
          m_shadow = &sq.shadows;
          // edges of a wood and open ground get the bushes; broadleaf woods come in regions
          bool bush = inWood ? wood < 0.45 && kind < 0.4 : kind < 0.45;
          bool leafy = ValueNoise(p.x / 230, p.y / 230, m_land.seed + 57) + 0.25 * (U() - 0.5) > 0.52;
          if (bush) Bush(mb, base, 0.7f + 0.7f * size);
          else if (leafy) Broadleaf(mb, base, 0.8f + 0.5f * size);
          else Conifer(mb, base, 0.8f + 0.8f * size);
        }
      }
      const double hillCell = 24, far = m_land.inner + 850;
      for (double x = -far; x < far; x += hillCell) {
        for (double y = -far; y < far; y += hillCell) {
          Vec2 p = m_land.centre + Vec2(x + hillCell * U(), y + hillCell * U());
          double chance = U();
          float size = (float)U();
          double r = (p - m_land.centre).Length();
          if (r < reach || r > far) continue;
          double h = m_land.Height(p);
          if (h > 190 || chance > std::max(Woods(p), Landscape::Rise(h, 15, 60)) * 0.8) continue;
          // sunk a little: the hillside is made of facets that cut below the exact height
          square(p).trees.Cylinder(To3(p, h - 2), 3.2f + 1.6f * size, 0, 10 + 5 * size, 5, Leaf(kConifer), false);
        }
      }
      for (auto &s : squares) {
        parts.push_back({s.second.trees.Build(), ScenePart::Solid, false, s.first.first});
        if (!s.second.shadows.Empty()) parts.push_back({s.second.shadows.Build(), ScenePart::Shadow, false, s.first.first});
      }
    }

    struct Spot { Vec2 p; double r; };

    const Track &m_t;
    const Landscape &m_land;
    std::mt19937 m_rng;
    std::vector<Corner> m_corners;
    std::vector<Spot> m_used;   // ground taken by stands and boards
    Spot m_lake{Vec2(0, 0), 0}, m_village{Vec2(0, 0), 0};   // r = 0: no room for one
    MeshBuilder *m_shadow = nullptr;   // where the shadows of what is being built go

    static constexpr double kTile = 20;   // ground grid
    int m_n = 0;
    Vec2 m_lo;
    std::vector<double> m_height;         // at the grid points

    static constexpr int kConifer = 0, kBroadleaf = 1;

    double U() { return std::uniform_real_distribution<double>(0.0, 1.0)(m_rng); }

    // 0: open grass, 1: middle of a wood.
    double Woods(Vec2 p) const
    {
      return Landscape::Rise(FractalNoise(p * (1 / 190.0), 3, false, m_land.seed + 41), 0.50, 0.62);
    }

    Color Grass(Vec2 p) const
    {
      double patch = FractalNoise(p * (1 / 75.0), 3, false, m_land.seed + 13);
      double out = Landscape::Rise((p - m_land.centre).Length(), m_land.inner * 0.35, m_land.inner);
      Color c = ColorLerp(Color{88, 144, 66, 255}, Color{120, 172, 84, 255}, (float)Landscape::Rise(patch, 0.25, 0.75));
      double dry = FractalNoise(p * (1 / 160.0), 2, false, m_land.seed + 23);
      c = ColorLerp(c, Color{150, 164, 88, 255}, (float)(Landscape::Rise(dry, 0.45, 0.8) * (0.25 + 0.45 * out)));
      return ColorLerp(c, Color{70, 112, 56, 255}, (float)(0.65 * Woods(p)));
    }

    // No part of the track within `clear` metres.
    bool Clear(Vec2 p, double clear) const
    {
      for (size_t i = 0; i < m_t.points.size(); i += 2) {
        Vec2 d = m_t.points[i].pos - p;
        if (Dot(d, d) < clear * clear) return false;
      }
      return true;
    }
    bool Free(Vec2 p, double r) const
    {
      for (const Spot &s : m_used) if ((s.p - p).Length() < s.r + r) return false;
      return true;
    }

    double TrackDistance(Vec2 p) const
    {
      double best = 1e18;
      for (size_t i = 0; i < m_t.points.size(); i += 2) {
        Vec2 d = m_t.points[i].pos - p;
        best = std::min(best, Dot(d, d));
      }
      return std::sqrt(best);
    }

    // ---- shape of the ground ----
    // The lake and the village go to the open places nearest to the track.
    void FindSites()
    {
      auto find = [&](double r, double clear) {
        Spot best{Vec2(0, 0), 0};
        double nearest = 1e18;
        for (int k = 0; k < 500; k++) {
          double a = 2 * kPi * U(), d = (m_land.inner - 60 - 1.4 * r) * std::sqrt(U());
          Vec2 p = m_land.centre + Vec2(std::cos(a), std::sin(a)) * d;
          double dist = TrackDistance(p);
          if (dist < clear + r || dist > nearest || !Free(p, 1.5 * r)) continue;
          nearest = dist;
          best = {p, r};
        }
        if (best.r > 0) m_used.push_back({best.p, 1.35 * r});
        return best;
      };
      m_lake = find(60, 62);
      m_village = find(42, 40);
    }

    // Gentle rises away from the circuit. Flat near the track (tiles are 28 m across, so
    // nothing may start before about 45 m), under the lake shore and the village, and where
    // the hills begin.
    void ShapeGround()
    {
      const Vec2 half(m_land.inner + 60, m_land.inner + 60);
      m_lo = m_land.centre - half;
      m_n = (int)std::ceil(2 * half.x / kTile);
      m_height.assign((m_n + 1) * (m_n + 1), 0.0);
      for (int i = 0; i <= m_n; i++) {
        for (int j = 0; j <= m_n; j++) {
          Vec2 p = m_lo + Vec2(i * kTile, j * kTile);
          double h = 16 * (FractalNoise(p * (1 / 170.0), 2, false, m_land.seed + 67) - 0.45);
          h *= Landscape::Rise(TrackDistance(p), 45, 150);
          double r = (p - m_land.centre).Length();
          h *= 1 - Landscape::Rise(r, m_land.inner - 110, m_land.inner - 30);
          for (const Spot &s : {m_lake, m_village})
            if (s.r > 0) h *= Landscape::Rise((p - s.p).Length(), 1.45 * s.r, 2.6 * s.r);
          if (m_lake.r > 0) {
            double shore = m_lake.r * (0.75 + 0.5 * ValueNoise(p.x / 45, p.y / 45, m_land.seed + 71));
            h -= 3 * Landscape::Rise(-(p - m_lake.p).Length(), -shore * 1.1, -shore * 0.6);
          }
          m_height[i * (m_n + 1) + j] = h;
        }
      }
    }

    // Height of the ground as drawn (the grid's triangles, not the function behind it).
    double GroundHeight(Vec2 p) const
    {
      if ((p - m_land.centre).Length() > m_land.inner) return m_land.Height(p);
      Vec2 g = (p - m_lo) * (1 / kTile);
      int i = std::clamp((int)g.x, 0, m_n - 1), j = std::clamp((int)g.y, 0, m_n - 1);
      double u = g.x - i, v = g.y - j;
      auto h = [&](int di, int dj) { return m_height[(i + di) * (m_n + 1) + j + dj]; };
      if (u >= v) return h(0, 0) + (h(1, 0) - h(0, 0)) * u + (h(1, 1) - h(1, 0)) * v;
      return h(0, 0) + (h(0, 1) - h(0, 0)) * v + (h(1, 1) - h(0, 1)) * u;
    }

    // ---- shadows ----
    // Outline of the points' shadow on the ground, as one shape: parts of an object that lie
    // over each other would otherwise darken the grass twice. `ground` is the height the
    // object stands on.
    void Shadow(const std::vector<Vector3> &points, double ground)
    {
      if (!m_shadow) return;
      const Vector3 sun = SunDirection();
      std::vector<Vec2> p, hull;
      for (const Vector3 &v : points) {
        double k = std::max(0.0, v.y - ground) / -sun.y;
        p.push_back(From3(v) + From3(sun) * k);
      }
      std::sort(p.begin(), p.end(), [](Vec2 a, Vec2 b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
      for (int pass = 0; pass < 2; pass++) {   // lower, then upper half of the hull
        size_t start = hull.size();
        for (const Vec2 &q : p) {
          while (hull.size() >= start + 2 && Cross(hull.back() - hull[hull.size() - 2], q - hull.back()) <= 0) hull.pop_back();
          hull.push_back(q);
        }
        hull.pop_back();
        std::reverse(p.begin(), p.end());
      }
      if (hull.size() < 3) return;
      auto at = [&](Vec2 q) { return To3(q, GroundHeight(q) + 0.02); };
      Vec2 mid(0, 0);
      for (const Vec2 &q : hull) mid = mid + q * (1.0 / hull.size());
      for (size_t i = 0; i < hull.size(); i++)
        m_shadow->Tri(at(mid), at(hull[i]), at(hull[(i + 1) % hull.size()]), Color{0, 0, 0, 80});
    }
    static void AddRing(std::vector<Vector3> &out, Vector3 c, float r)
    {
      for (int k = 0; k < 7; k++) out.push_back({c.x + r * cosf(2 * PI * k / 7), c.y, c.z + r * sinf(2 * PI * k / 7)});
    }
    static void AddBox(std::vector<Vector3> &out, Vec2 c, double hx, double hy, double y0, double y1, double yaw)
    {
      for (double x : {-hx, hx}) for (double y : {-hy, hy}) for (double h : {y0, y1}) out.push_back(To3(c + Rotate(Vec2(x, y), yaw), h));
    }

    // ---- road surface ----
    // Repairs in the asphalt and the dark lines tires leave, strongest where the cars brake
    // and corner.
    void RoadWear(MeshBuilder &mb)
    {
      const int n = (int)m_t.points.size();
      auto at = [&](int i, double lat, double h) {
        const TrackPoint &p = m_t.At(i);
        return To3(p.pos + p.normal * lat, h);
      };
      for (int k = 0; k < n / 22; k++) {
        int i = (int)(U() * n), len = 1 + (int)(U() * 4);
        double lat = (2 * U() - 1) * (m_t.halfWidth - 2), w = 0.5 + 0.9 * U();
        Color c = U() < 0.6 ? Color{20, 20, 22, 70} : Color{150, 150, 152, 40};
        for (int j = 0; j < len; j++)
          mb.Quad(at(i + j, lat + w, 0.004), at(i + j + 1, lat + w, 0.004), at(i + j + 1, lat - w, 0.004), at(i + j, lat - w, 0.004), c);
      }
      std::vector<double> line = RacingLine(m_t), load(n), dark(n);
      for (int i = 0; i < n; i++) {
        auto q = [&](int k) { int m = ((i + k) % n + n) % n; return m_t.points[m].pos + m_t.points[m].normal * line[m]; };
        Vec2 a = q(0) - q(-5), b = q(5) - q(0);
        load[i] = std::min(1.0, std::fabs(std::atan2(Cross(a, b), Dot(a, b))) / a.Length() * 40);
      }
      for (int i = 0; i < n; i++) {   // the marks start in the braking zone before a corner
        for (int k = 0; k < 25; k++) dark[i] = std::max(dark[i], load[(i + k) % n] * (1 - 0.6 * k / 25.0));
      }
      for (int i = 0; i < n; i++) {
        int j = (i + 1) % n;
        for (double tire : {-0.78, 0.78}) {
          // full strength in the middle, fading out to both sides
          for (double side : {-1.0, 1.0}) {
            double w = side * 0.55;
            auto shade = [&](int k) { return Color{14, 14, 16, (unsigned char)(24 + 110 * dark[k])}; };
            const Color none{14, 14, 16, 0};
            Vector3 a = at(i, line[i] + tire, 0.007), b = at(j, line[j] + tire, 0.007);
            Vector3 c = at(j, line[j] + tire + w, 0.007), d = at(i, line[i] + tire + w, 0.007);
            mb.Tri(a, b, c, shade(i), shade(j), none);
            mb.Tri(a, c, d, shade(i), none, none);
          }
        }
      }
    }

    // ---- run-off between the asphalt and the walls ----
    // Mown stripes across the track, which also show the speed; gravel outside the corners.
    void Verge(MeshBuilder &mb)
    {
      const int n = (int)m_t.points.size();
      std::vector<int> gravel(n, 0);
      for (const Corner &c : m_corners)
        for (int i = c.first; i < c.last + 6; i++) gravel[i % n] = c.outside > 0 ? 1 : -1;
      auto edge = [&](int i, double lat, double h) {
        const TrackPoint &p = m_t.At(i);
        return To3(p.pos + p.normal * lat, h);
      };
      for (int i = 0; i < n; i++) {
        for (int side : {1, -1}) {
          double a = side * m_t.halfWidth, b = side * m_t.wallOffset;
          Color mown = (i / 4) % 2 ? Color{92, 150, 70, 255} : Color{116, 174, 86, 255};
          mb.Quad(edge(i, a, -0.015), edge(i + 1, a, -0.015), edge(i + 1, b, -0.015), edge(i, b, -0.015), mown);
          if (gravel[i] != side) continue;
          // two rows of stones in slightly different shades, a grass edge left at the kerb
          double g0 = side * (m_t.halfWidth + m_t.curbWidth + 0.3), g2 = side * (m_t.wallOffset - 0.2), g1 = (g0 + g2) / 2;
          for (int row = 0; row < 2; row++) {
            Color stone = Shade(Color{196, 178, 142, 255}, (float)(0.92 + 0.12 * U()));
            double u = row ? g1 : g0, v = row ? g2 : g1;
            mb.Quad(edge(i, u, -0.002), edge(i + 1, u, -0.002), edge(i + 1, v, -0.002), edge(i, v, -0.002), stone);
          }
        }
      }
    }

    // ---- structures ----
    void Gantry(MeshBuilder &mb)
    {
      Vec2 tan, start = m_t.PointAt(0, 0, &tan), nrm(-tan.y, tan.x);
      float yaw = (float)std::atan2(tan.y, tan.x);
      for (double side : {-1.0, 1.0})
        mb.OrientedBox(To3(start + nrm * (side * (m_t.halfWidth + 2.2))), 0.25f, 0.25f, 0, 6.5f, yaw, Color{60, 60, 66, 255});
      const int cells = 16;
      const double span = 2 * (m_t.halfWidth + 2.2);
      for (int k = 0; k < cells; k++) {
        for (int row = 0; row < 2; row++) {
          Vec2 pc = start + nrm * (-span / 2 + span * (k + 0.5) / cells);
          Color c = ((k + row) & 1) ? Color{20, 20, 20, 255} : Color{245, 245, 245, 255};
          mb.OrientedBox(To3(pc), 0.2f, (float)(span / cells / 2), 5.6f + row * 0.45f, 6.05f + row * 0.45f, yaw, c);
        }
      }
      std::vector<Vector3> beam;
      AddBox(beam, start, 0.2, span / 2, 5.6, 6.5, yaw);
      Shadow(beam, 0);
    }

    // Covered stand `2 * half` metres long beside track point `i`, with flags at its ends.
    // False if there is no room for it on that side.
    bool Stand(MeshBuilder &mb, int i, double side, double half)
    {
      const int n = (int)m_t.points.size();
      const TrackPoint &tp = m_t.At((i % n + n) % n);
      Vec2 tan = tp.tangent, nrm = tp.normal, c = tp.pos + nrm * (side * (m_t.wallOffset + 5));
      for (double along = -half - 3; along <= half + 3; along += 4) {
        if (!Clear(c + tan * along, m_t.wallOffset + 1.5) || !Free(c + tan * along, 6)) return false;
        if (!Clear(c + nrm * (side * 6) + tan * along, m_t.wallOffset + 4)) return false;
      }
      float yaw = (float)std::atan2(tan.y, tan.x);
      static const Color shirts[6] = {{220, 60, 60, 255}, {60, 90, 200, 255}, {240, 200, 60, 255},
                                      {240, 240, 240, 255}, {60, 160, 90, 255}, {40, 40, 40, 255}};
      for (int step = 0; step < 5; step++) {
        Vec2 sc = c + nrm * (side * step * 1.3);
        mb.OrientedBox(To3(sc), (float)half, 0.65f, 0, 0.6f + step * 0.7f, yaw, Color{150, 150, 158, 255});
        for (double along = -half + 1; along <= half - 1; along += 0.9) {
          if (U() < 0.25) continue;
          Vec2 pp = sc + tan * along + nrm * (side * 0.2);
          mb.OrientedBox(To3(pp), 0.22f, 0.18f, 0.6f + step * 0.7f, 1.15f + step * 0.7f, yaw, shirts[m_rng() % 6]);
        }
      }
      mb.OrientedBox(To3(c + nrm * (side * 2.6)), (float)half + 1, 4.2f, 5.6f, 5.8f, yaw, Color{230, 230, 235, 255});
      for (double along : {-half, 0.0, half})
        mb.OrientedBox(To3(c + nrm * (side * 5.5) + tan * along), 0.15f, 0.15f, 0, 5.6f, yaw, Color{90, 90, 96, 255});
      std::vector<Vector3> outline;
      AddBox(outline, c + nrm * (side * 2.6), half + 1, 4.2, 5.7, 5.8, yaw);
      AddBox(outline, c + nrm * (side * 2.6), half, 3.2, 0, 1, yaw);
      Shadow(outline, 0);
      for (double end : {-1.0, 1.0})
        for (int k = 0; k < 3; k++) Flag(mb, c + tan * (end * (half + 3 + 2.5 * k)), tan, shirts[k == 1 ? 3 : (int)(m_rng() % 3)]);
      for (double along = -half - 8; along <= half + 8; along += 5) m_used.push_back({c + nrm * (side * 2.6) + tan * along, 5});
      return true;
    }

    // Pit building with garages below and glass above, and a control tower at its end.
    bool Pits(MeshBuilder &mb, double side, double half)
    {
      const TrackPoint &tp = m_t.At(0);
      Vec2 tan = tp.tangent, nrm = tp.normal, c = tp.pos + tan * 6 + nrm * (side * (m_t.wallOffset + 10));
      const double depth = 5;
      for (double along = -half - 4; along <= half + 9; along += 4) {
        if (!Free(c + tan * along, 6)) return false;
        for (double out : {-depth, depth})
          if (!Clear(c + tan * along + nrm * (side * out), m_t.wallOffset + (out < 0 ? 3 : 6))) return false;
      }
      const float yaw = (float)std::atan2(tan.y, tan.x);
      const Color white{226, 228, 232, 255}, glass{44, 62, 84, 255}, door{120, 126, 136, 255}, red{196, 44, 44, 255};
      // paved apron in front, reaching back under the building
      auto flat = [&](double x, double y) { return To3(c + tan * x + nrm * (side * y), 0.012); };
      mb.Quad(flat(-half - 3, -depth - 4), flat(half + 8, -depth - 4), flat(half + 8, depth), flat(-half - 3, depth), Color{104, 104, 108, 255});
      mb.OrientedBox(To3(c), (float)half, (float)depth, 0, 4, yaw, white);
      mb.OrientedBox(To3(c + nrm * (side * 0.8)), (float)half - 1, (float)depth - 0.8f, 4, 7, yaw, glass);
      mb.OrientedBox(To3(c), (float)half + 0.6f, (float)depth + 0.8f, 7, 7.4f, yaw, white);
      mb.OrientedBox(To3(c - nrm * (side * (depth + 0.05))), (float)half, 0.05f, 3.5f, 4, yaw, red);
      for (double x = -half + 2.5; x < half - 2; x += 5)
        mb.OrientedBox(To3(c + tan * x - nrm * (side * (depth + 0.03))), 1.9f, 0.04f, 0, 3, yaw, door);
      Vec2 tower = c + tan * (half + 4);
      mb.OrientedBox(To3(tower), 2.4f, 2.4f, 0, 11, yaw, white);
      mb.OrientedBox(To3(tower), 3.2f, 3.2f, 11, 13.6f, yaw, glass);
      mb.OrientedBox(To3(tower), 3.5f, 3.5f, 13.6f, 14, yaw, red);
      std::vector<Vector3> outline;
      AddBox(outline, c, half + 0.6, depth + 0.8, 0, 7.4, yaw);
      Shadow(outline, 0);
      outline.clear();
      AddBox(outline, tower, 2.4, 2.4, 0, 1, yaw);
      AddBox(outline, tower, 3.5, 3.5, 11, 14, yaw);
      Shadow(outline, 0);
      for (double along = -half - 2; along <= half + 8; along += 5) m_used.push_back({c + tan * along, 7});
      return true;
    }

    // Walls with a gable roof along the local x axis.
    void House(MeshBuilder &mb, Vec2 p, double hx, double hy, double wall, double roof, double yaw, Color paint, Color tiles)
    {
      const double g = GroundHeight(p), top = g + wall, eave = 0.4;
      mb.OrientedBox(To3(p), (float)hx, (float)hy, (float)g - 1, (float)top, (float)yaw, paint);
      auto at = [&](double x, double y, double h) { return To3(p + Rotate(Vec2(x, y), yaw), h); };
      const double low = top - 0.25;
      for (double s : {-1.0, 1.0}) {
        mb.Quad(at(-hx - eave, s * (hy + eave), low), at(hx + eave, s * (hy + eave), low), at(hx + eave, 0, top + roof), at(-hx - eave, 0, top + roof), tiles);
        mb.Tri(at(s * hx, -hy, top), at(s * hx, hy, top), at(s * hx, 0, top + roof), paint);
      }
      for (double s : {-1.0, 1.0})   // windows on the long sides
        for (double x = -hx + 1.4; x < hx - 1; x += 2.6)
          mb.Quad(at(x, s * (hy + 0.03), g + 1.1), at(x + 1.1, s * (hy + 0.03), g + 1.1), at(x + 1.1, s * (hy + 0.03), g + 2.3), at(x, s * (hy + 0.03), g + 2.3), Color{56, 70, 88, 255});
      std::vector<Vector3> outline;
      AddBox(outline, p, hx, hy, g, top, yaw);
      for (double x : {-hx - eave, hx + eave}) outline.push_back(at(x, 0, top + roof));
      Shadow(outline, g);
    }

    void Village(MeshBuilder &mb)
    {
      if (m_village.r <= 0) return;
      static const Color paints[4] = {{236, 228, 210, 255}, {224, 206, 176, 255}, {240, 238, 232, 255}, {214, 190, 164, 255}};
      static const Color tiles[3] = {{164, 76, 54, 255}, {140, 66, 52, 255}, {110, 84, 74, 255}};
      const Vec2 c = m_village.p;
      const double turn = 2 * kPi * U();
      // the church in the middle
      House(mb, c, 8, 4, 6, 4, turn, paints[2], tiles[2]);
      Vec2 tower = c + Rotate(Vec2(10, 0), turn);
      const double g = GroundHeight(tower);
      mb.OrientedBox(To3(tower), 2.2f, 2.2f, (float)g - 1, (float)g + 14, (float)turn, paints[2]);
      Vector3 tip = To3(tower, g + 22);
      Vec2 k[4];
      for (int i = 0; i < 4; i++) k[i] = tower + Rotate(Vec2(i == 0 || i == 3 ? 2.6 : -2.6, i < 2 ? 2.6 : -2.6), turn);
      for (int i = 0; i < 4; i++) mb.Tri(To3(k[i], g + 14), To3(k[(i + 1) % 4], g + 14), tip, tiles[2]);
      std::vector<Vector3> outline;
      AddBox(outline, tower, 2.4, 2.4, g, g + 14, turn);
      outline.push_back(tip);
      Shadow(outline, g);

      std::vector<Spot> taken = {{c, 12}, {tower, 6}};
      for (int tries = 0, houses = 0; tries < 200 && houses < 18; tries++) {
        double a = 2 * kPi * U(), r = m_village.r * (0.35 + 0.65 * std::sqrt(U()));
        Vec2 p = c + Vec2(std::cos(a), std::sin(a)) * r;
        double hx = 3.6 + 2 * U(), hy = 2.8 + 0.8 * U();
        bool room = true;
        for (const Spot &s : taken) if ((s.p - p).Length() < s.r + 7) room = false;
        if (!room) continue;
        // roughly facing the middle, as if along lanes
        House(mb, p, hx, hy, 2.8 + (U() < 0.4 ? 2.4 : 0), 2 + U(), a + kPi / 2 + 0.3 * (U() - 0.5), paints[m_rng() % 4], tiles[m_rng() % 3]);
        taken.push_back({p, hx});
        houses++;
      }
    }

    void Flag(MeshBuilder &mb, Vec2 p, Vec2 along, Color col)
    {
      if (!Clear(p, m_t.wallOffset + 1.5)) return;
      const float top = 7.5f;
      mb.Cylinder(To3(p), 0.06f, 0.05f, top, 5, Color{210, 210, 214, 255}, false);
      // three slices with a bend, as if in the wind
      Vec2 across(-along.y, along.x);
      Vec2 q[4];
      for (int k = 0; k < 4; k++) q[k] = p + along * (0.6 * k) + across * (0.22 * std::sin(k * 1.9));
      for (int k = 0; k < 3; k++) {
        float d0 = 0.08f * k, d1 = 0.08f * (k + 1);
        mb.Quad(To3(q[k], top - d0), To3(q[k + 1], top - d1), To3(q[k + 1], top - 1.15f - d1), To3(q[k], top - 1.15f - d0), Shade(col, k == 1 ? 0.85f : 1.0f));
      }
    }

    // A panel on two posts: centre `p`, its face turned against the direction `travel`.
    // Returns the point `x` metres right and `y` metres up of the middle of the face, as the
    // driver sees it, `lift` metres in front.
    struct Panel
    {
      Vec2 p, travel, right;
      double height;
      Vector3 At(double x, double y, double lift = 0.03) const { return To3(p + right * x - travel * lift, height + y); }
    };
    Panel MakePanel(MeshBuilder &mb, Vec2 p, Vec2 travel, double halfW, double halfH, double height, Color face)
    {
      Panel b{p, travel, Vec2(travel.y, -travel.x), height};
      float yaw = (float)std::atan2(travel.y, travel.x);
      for (double x : {-0.7, 0.7})
        mb.OrientedBox(To3(p + b.right * (x * halfW) + travel * 0.1), 0.07f, 0.07f, 0, (float)(height + halfH), yaw, Color{84, 84, 90, 255});
      Rect(mb, b, -halfW, -halfH, halfW, halfH, 0, face);
      m_used.push_back({p, halfW + 1});
      Shadow({b.At(-halfW, -halfH), b.At(halfW, -halfH), b.At(halfW, halfH), b.At(-halfW, halfH),
              b.At(-halfW, -halfH, -0.2), b.At(halfW, -halfH, -0.2), b.At(halfW, halfH, -0.2), b.At(-halfW, halfH, -0.2)}, 0);
      return b;
    }
    static void Rect(MeshBuilder &mb, const Panel &b, double x0, double y0, double x1, double y1, double lift, Color c)
    {
      mb.Quad(b.At(x0, y0, lift), b.At(x1, y0, lift), b.At(x1, y1, lift), b.At(x0, y1, lift), c);
    }

    // Distance boards 150 / 100 / 50 m before a corner, as far as the approach is that long.
    void Boards(MeshBuilder &mb, const Corner &c)
    {
      const int n = (int)m_t.points.size();
      for (int metres : {150, 100, 50}) {
        if (c.approach < metres + 15) continue;
        const TrackPoint &tp = m_t.At(((c.first - (int)(metres / Track::kSpacing)) % n + n) % n);
        Vec2 p = tp.pos + tp.normal * (c.outside * (m_t.wallOffset + 1.8));
        if (!Clear(p, m_t.wallOffset + 1.2) || !Free(p, 1)) continue;
        const char *text = metres == 150 ? "150" : (metres == 100 ? "100" : "50");
        double digits = metres == 50 ? 2 : 3;
        Panel b = MakePanel(mb, p, tp.tangent, 1.4, 0.75, 2.1, Color{246, 246, 246, 255});
        Rect(mb, b, -1.4, 0.75, 1.4, 0.9, 0, Color{210, 40, 40, 255});
        for (int k = 0; text[k]; k++) Digit(mb, b, (k - (digits - 1) / 2) * 0.82, text[k] - '0');
      }
    }

    // Seven-segment digit 0.58 x 1.1 m centred at x.
    static void Digit(MeshBuilder &mb, const Panel &b, double x, int digit)
    {
      // bits: top, top right, bottom right, bottom, bottom left, top left, middle
      static const int segments[10] = {0x3f, 0x06, 0x5b, 0x4f, 0x66, 0x6d, 0x7d, 0x07, 0x7f, 0x6f};
      const double w = 0.29, h = 0.55, s = 0.15;
      const double r[7][4] = {{-w, h - s, w, h}, {w - s, 0, w, h}, {w - s, -h, w, 0}, {-w, -h, w, -h + s},
                              {-w, -h, -w + s, 0}, {-w, 0, -w + s, h}, {-w, -s / 2, w, s / 2}};
      for (int k = 0; k < 7; k++)
        if (segments[digit] >> k & 1) Rect(mb, b, x + r[k][0], r[k][1], x + r[k][2], r[k][3], 0.03, Color{20, 20, 24, 255});
    }

    // Billboards along the straights, with made-up geometric designs.
    void Billboards(MeshBuilder &mb)
    {
      static const Color base[5] = {{28, 60, 130, 255}, {235, 235, 238, 255}, {206, 44, 44, 255}, {34, 34, 40, 255}, {244, 190, 40, 255}};
      static const Color mark[5] = {{250, 210, 60, 255}, {206, 44, 44, 255}, {250, 250, 250, 255}, {60, 190, 200, 255}, {30, 30, 34, 255}};
      const int n = (int)m_t.points.size();
      int count = 0;
      for (int i = 20; i < n - 10; i += 32) {
        const TrackPoint &tp = m_t.At(i);
        if (tp.curb) continue;
        double side = count % 2 ? 1 : -1;
        Vec2 p = tp.pos + tp.normal * (side * (m_t.wallOffset + 6.5));
        if (!Clear(p, m_t.wallOffset + 5) || !Free(p, 5)) continue;
        // turned towards the track, so it can be read while driving up to it
        Vec2 travel = Rotate(tp.tangent, side * 0.6);
        int k = count % 5;
        Panel b = MakePanel(mb, p, travel, 4.2, 1.4, 3.0, base[k]);
        if (k % 3 == 0) {   // diamonds (not arrows: those would read as a corner sign)
          for (int c = 0; c < 4; c++) {
            double x = -2.7 + 1.8 * c;
            mb.Quad(b.At(x - 0.75, 0), b.At(x, -0.95), b.At(x + 0.75, 0), b.At(x, 0.95), mark[k]);
          }
        }
        else if (k % 3 == 1) {   // disc and bars
          for (int a = 0; a < 14; a++) {
            double a0 = 2 * kPi * a / 14, a1 = 2 * kPi * (a + 1) / 14;
            mb.Tri(b.At(-2.6, 0), b.At(-2.6 + 0.9 * std::cos(a0), 0.9 * std::sin(a0)), b.At(-2.6 + 0.9 * std::cos(a1), 0.9 * std::sin(a1)), mark[k]);
          }
          Rect(mb, b, -1.2, 0.2, 3.6, 0.75, 0.03, mark[k]);
          Rect(mb, b, -1.2, -0.65, 2.2, -0.25, 0.03, mark[k]);
        }
        else {   // diagonal stripes
          for (int c = 0; c < 5; c++) {
            double x = -3.7 + 1.5 * c;
            mb.Quad(b.At(x, -1.4), b.At(x + 0.6, -1.4), b.At(x + 1.4, 1.4), b.At(x + 0.8, 1.4), mark[k]);
          }
        }
        count++;
      }
    }

    // ---- plants ----
    Color Leaf(int kind)
    {
      static const Color tones[2][4] = {{{58, 120, 60, 255}, {70, 132, 64, 255}, {48, 104, 58, 255}, {64, 116, 72, 255}},
                                        {{92, 146, 62, 255}, {112, 158, 66, 255}, {80, 134, 60, 255}, {138, 156, 66, 255}}};
      return tones[kind][m_rng() % 4];
    }
    void Conifer(MeshBuilder &mb, Vector3 b, float s)
    {
      Color leaf = Leaf(kConifer);
      mb.Cylinder(b, 0.25f * s, 0.2f * s, 1.6f * s, 5, Color{110, 78, 50, 255}, false);
      mb.Cylinder(Vector3{b.x, b.y + 1.2f * s, b.z}, 2.0f * s, 0.0f, 3.4f * s, 7, leaf, false);
      mb.Cylinder(Vector3{b.x, b.y + 2.8f * s, b.z}, 1.5f * s, 0.0f, 2.8f * s, 7, Shade(leaf, 1.1f), false);
      std::vector<Vector3> outline;
      AddRing(outline, Vector3{b.x, b.y + 1.2f * s, b.z}, 2.0f * s);
      AddRing(outline, Vector3{b.x, b.y + 2.8f * s, b.z}, 1.5f * s);
      outline.push_back(Vector3{b.x, b.y + 5.6f * s, b.z});
      Shadow(outline, b.y);
    }
    void Broadleaf(MeshBuilder &mb, Vector3 b, float s)
    {
      mb.Cylinder(b, 0.28f * s, 0.2f * s, 2.2f * s, 5, Color{120, 92, 64, 255}, false);
      Blob(mb, Vector3{b.x, b.y + 1.7f * s, b.z}, 2.2f * s, 3.9f * s, Leaf(kBroadleaf));
    }
    void Bush(MeshBuilder &mb, Vector3 b, float s) { Blob(mb, b, 1.1f * s, 1.3f * s, Leaf(kBroadleaf)); }
    // Rounded crown: two frustums under a flat cone.
    void Blob(MeshBuilder &mb, Vector3 b, float r, float h, Color c)
    {
      mb.Cylinder(b, 0.5f * r, r, 0.35f * h, 7, Shade(c, 0.88f), false);
      mb.Cylinder(Vector3{b.x, b.y + 0.35f * h, b.z}, r, 0.72f * r, 0.37f * h, 7, c, false);
      mb.Cylinder(Vector3{b.x, b.y + 0.72f * h, b.z}, 0.72f * r, 0.0f, 0.28f * h, 7, Shade(c, 1.1f), false);
      std::vector<Vector3> outline;
      AddRing(outline, Vector3{b.x, b.y + 0.35f * h, b.z}, r);
      AddRing(outline, Vector3{b.x, b.y + 0.72f * h, b.z}, 0.72f * r);
      Shadow(outline, GroundHeight(From3(b)));
    }
  };
}

#endif

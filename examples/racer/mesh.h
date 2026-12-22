#ifndef __RACER_MESH_H__
#define __RACER_MESH_H__

// Physics-to-raylib coordinates and a builder for vertex-coloured meshes with flat normals.

#include <raylib.h>
#include <raymath.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "math2.h"

namespace Racer
{
  inline Vector3 To3(Vec2 p, double h = 0) { return Vector3{(float)p.x, (float)h, (float)-p.y}; }
  inline Vec2 From3(Vector3 v) { return Vec2(v.x, -v.z); }

  inline Color Shade(Color c, float k)
  {
    auto ch = [&](unsigned char v) { return (unsigned char)std::min(255.0f, v * k); };
    return Color{ch(c.r), ch(c.g), ch(c.b), c.a};
  }

  // ------------------------------------------------------------------ mesh building

  class MeshBuilder
  {
  public:
    void Tri(Vector3 a, Vector3 b, Vector3 c, Color col) { Tri(a, b, c, col, col, col); }
    // One colour per corner, blended across the triangle.
    void Tri(Vector3 a, Vector3 b, Vector3 c, Color ca, Color cb, Color cc)
    {
      Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(c, a)));
      const Vector3 p[3] = {a, b, c};
      const Color col[3] = {ca, cb, cc};
      for (int i = 0; i < 3; i++) {
        m_v.insert(m_v.end(), {p[i].x, p[i].y, p[i].z});
        m_n.insert(m_n.end(), {n.x, n.y, n.z});
        m_c.insert(m_c.end(), {col[i].r, col[i].g, col[i].b, col[i].a});
      }
    }
    void Quad(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Color col)
    {
      Tri(a, b, c, col);
      Tri(a, c, d, col);
    }
    // Axis-aligned box from min to max corner (5 faces: no bottom).
    void Box(Vector3 lo, Vector3 hi, Color col, bool bottom = false)
    {
      Vector3 p[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, lo.y, hi.z}, {lo.x, lo.y, hi.z},
                      {lo.x, hi.y, lo.z}, {hi.x, hi.y, lo.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
      Quad(p[4], p[5], p[6], p[7], col);
      Quad(p[0], p[1], p[5], p[4], Shade(col, 0.9f));
      Quad(p[1], p[2], p[6], p[5], Shade(col, 0.9f));
      Quad(p[2], p[3], p[7], p[6], Shade(col, 0.9f));
      Quad(p[3], p[0], p[4], p[7], Shade(col, 0.9f));
      if (bottom) Quad(p[0], p[1], p[2], p[3], col);
    }
    // Box placed on the ground at (x, z), rotated by `yaw` about the vertical axis.
    void OrientedBox(Vector3 centre, float halfX, float halfZ, float y0, float y1, float yaw, Color col)
    {
      float c = cosf(yaw), s = sinf(yaw);
      auto pt = [&](float x, float z, float y) {
        return Vector3{centre.x + x * c + z * s, y, centre.z - x * s + z * c};
      };
      Vector3 p[8] = {pt(-halfX, -halfZ, y0), pt(halfX, -halfZ, y0), pt(halfX, halfZ, y0), pt(-halfX, halfZ, y0),
                      pt(-halfX, -halfZ, y1), pt(halfX, -halfZ, y1), pt(halfX, halfZ, y1), pt(-halfX, halfZ, y1)};
      Quad(p[4], p[5], p[6], p[7], col);
      Quad(p[0], p[1], p[5], p[4], Shade(col, 0.9f));
      Quad(p[1], p[2], p[6], p[5], Shade(col, 0.9f));
      Quad(p[2], p[3], p[7], p[6], Shade(col, 0.9f));
      Quad(p[3], p[0], p[4], p[7], Shade(col, 0.9f));
    }
    // Cylinder / cone along +y.
    void Cylinder(Vector3 base, float r0, float r1, float h, int sides, Color col, bool cap = true)
    {
      for (int i = 0; i < sides; i++) {
        float a0 = 2 * PI * i / sides, a1 = 2 * PI * (i + 1) / sides;
        Vector3 b0{base.x + r0 * cosf(a0), base.y, base.z + r0 * sinf(a0)};
        Vector3 b1{base.x + r0 * cosf(a1), base.y, base.z + r0 * sinf(a1)};
        Vector3 t0{base.x + r1 * cosf(a0), base.y + h, base.z + r1 * sinf(a0)};
        Vector3 t1{base.x + r1 * cosf(a1), base.y + h, base.z + r1 * sinf(a1)};
        Color side = Shade(col, 0.85f + 0.15f * cosf(a0 + 0.8f));
        if (r1 > 0.001f) Quad(b0, b1, t1, t0, side);
        else Tri(b0, b1, t0, side);
        if (cap && r1 > 0.001f) Tri(Vector3{base.x, base.y + h, base.z}, t0, t1, col);
      }
    }
    bool Empty() const { return m_v.empty(); }

    Mesh Build()
    {
      Mesh m{};
      m.vertexCount = (int)(m_v.size() / 3);
      m.triangleCount = m.vertexCount / 3;
      m.vertices = (float *)MemAlloc((unsigned)(m_v.size() * sizeof(float)));
      m.normals = (float *)MemAlloc((unsigned)(m_n.size() * sizeof(float)));
      m.colors = (unsigned char *)MemAlloc((unsigned)m_c.size());
      memcpy(m.vertices, m_v.data(), m_v.size() * sizeof(float));
      memcpy(m.normals, m_n.data(), m_n.size() * sizeof(float));
      memcpy(m.colors, m_c.data(), m_c.size());
      UploadMesh(&m, false);
      return m;
    }

  private:
    std::vector<float> m_v, m_n;
    std::vector<unsigned char> m_c;
  };
}

#endif

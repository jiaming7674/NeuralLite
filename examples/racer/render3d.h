#ifndef __RACER_RENDER3D_H__
#define __RACER_RENDER3D_H__

// raylib 3D drawing for the racer: procedural low-poly scenery and cars, no asset files.
//
// Everything is built once into vertex-coloured meshes with flat normals and drawn with a
// small lighting shader (sun + ambient, two-sided, distance fog). Physics (x, y) maps to
// raylib (x, height, -y), so y up and a counter-clockwise yaw stays counter-clockwise
// seen from above; a car's local frame is (forward, up, -left).

#include <raylib.h>
#include <raymath.h>
#include <rlgl.h>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include "track.h"
#include "vehicle.h"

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
    void Tri(Vector3 a, Vector3 b, Vector3 c, Color col)
    {
      Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(c, a)));
      for (const Vector3 &p : {a, b, c}) {
        m_v.insert(m_v.end(), {p.x, p.y, p.z});
        m_n.insert(m_n.end(), {n.x, n.y, n.z});
        m_c.insert(m_c.end(), {col.r, col.g, col.b, col.a});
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

  // ------------------------------------------------------------------ lighting shader

  inline const char *LitVertexShader()
  {
    return R"(#version 330
in vec3 vertexPosition;
in vec3 vertexNormal;
in vec4 vertexColor;
uniform mat4 mvp;
uniform mat4 matModel;
uniform mat4 matNormal;
out vec3 fragPos;
out vec3 fragNormal;
out vec4 fragColor;
void main() {
  fragPos = vec3(matModel * vec4(vertexPosition, 1.0));
  fragNormal = normalize(vec3(matNormal * vec4(vertexNormal, 0.0)));
  fragColor = vertexColor;
  gl_Position = mvp * vec4(vertexPosition, 1.0);
})";
  }

  inline const char *LitFragmentShader()
  {
    return R"(#version 330
in vec3 fragPos;
in vec3 fragNormal;
in vec4 fragColor;
uniform vec4 colDiffuse;
uniform vec3 sunDir;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;
out vec4 finalColor;
void main() {
  vec3 n = normalize(fragNormal);
  if (!gl_FrontFacing) n = -n;
  float diffuse = max(dot(n, -sunDir), 0.0);
  float sky = 0.5 + 0.5 * n.y;                       // hemisphere ambient
  vec3 light = vec3(0.30 + 0.18 * sky) + vec3(1.0, 0.97, 0.9) * 0.62 * diffuse;
  vec3 view = normalize(viewPos - fragPos);
  float spec = pow(max(dot(reflect(sunDir, n), view), 0.0), 24.0) * 0.18;
  vec3 col = fragColor.rgb * colDiffuse.rgb * light + vec3(spec);
  float d = length(viewPos - fragPos) * fogDensity;
  col = mix(col, fogColor, clamp(1.0 - exp(-d * d), 0.0, 1.0));
  finalColor = vec4(col, fragColor.a * colDiffuse.a);
})";
  }

  // ------------------------------------------------------------------ cars

  struct CarLook
  {
    Color paint = {200, 40, 45, 255};
    Color stripe = {245, 245, 245, 255};
  };

  // Body mesh centred on the collision box centre: x forward, y up, z = right.
  inline Mesh BuildCarBody(const CarSpec &s, const CarLook &look)
  {
    MeshBuilder mb;
    float len = (float)(s.BodyFront() + s.BodyRear()), hx = len / 2, w = (float)s.bodyWidth / 2;
    // side profile (x, height), convex, counter-clockwise
    std::vector<Vector2> prof = {{-hx, 0.28f}, {hx, 0.28f}, {hx, 0.60f}, {hx - 1.05f, 0.80f},
                                 {-hx + 0.35f, 0.90f}, {-hx, 0.86f}};
    Color dark{28, 28, 30, 255};
    struct Slab { float z0, z1; Color col; };
    Slab slabs[3] = {{-w, -0.24f, look.paint}, {-0.24f, 0.24f, look.stripe}, {0.24f, w, look.paint}};
    for (const Slab &sl : slabs) {
      // the outer side panels
      for (float z : {sl.z0, sl.z1}) {
        if (std::fabs(std::fabs(z) - w) > 1e-3) continue;
        for (size_t i = 1; i + 1 < prof.size(); i++)
          mb.Tri(Vector3{prof[0].x, prof[0].y, z}, Vector3{prof[i].x, prof[i].y, z},
                 Vector3{prof[i + 1].x, prof[i + 1].y, z}, Shade(look.paint, 0.92f));
      }
      // the faces around the profile
      for (size_t i = 0; i < prof.size(); i++) {
        Vector2 a = prof[i], b = prof[(i + 1) % prof.size()];
        Color col = i == 0 ? dark : sl.col;
        mb.Quad(Vector3{a.x, a.y, sl.z0}, Vector3{b.x, b.y, sl.z0}, Vector3{b.x, b.y, sl.z1}, Vector3{a.x, a.y, sl.z1}, col);
      }
    }
    // cabin: glass sides, painted roof
    float cb0 = -0.95f, cb1 = 0.70f, ct0 = -0.72f, ct1 = 0.12f, y0 = 0.84f, y1 = 1.27f, wb = 0.78f, wt = 0.62f;
    Vector3 b[4] = {{cb0, y0, -wb}, {cb1, y0, -wb}, {cb1, y0, wb}, {cb0, y0, wb}};
    Vector3 t[4] = {{ct0, y1, -wt}, {ct1, y1, -wt}, {ct1, y1, wt}, {ct0, y1, wt}};
    Color glass{38, 52, 72, 255};
    for (int i = 0; i < 4; i++) mb.Quad(b[i], b[(i + 1) % 4], t[(i + 1) % 4], t[i], glass);
    mb.Quad(t[0], t[1], t[2], t[3], look.paint);
    mb.Quad(Vector3{ct0, y1 + 0.003f, -0.2f}, Vector3{ct1, y1 + 0.003f, -0.2f}, Vector3{ct1, y1 + 0.003f, 0.2f},
            Vector3{ct0, y1 + 0.003f, 0.2f}, look.stripe);
    // headlights and the (unlit) tail-light housings
    for (float z : {-0.62f, 0.62f}) {
      mb.Quad(Vector3{hx + 0.005f, 0.45f, z - 0.2f}, Vector3{hx + 0.005f, 0.45f, z + 0.2f},
              Vector3{hx + 0.005f, 0.56f, z + 0.2f}, Vector3{hx + 0.005f, 0.56f, z - 0.2f}, Color{250, 246, 215, 255});
      mb.Quad(Vector3{-hx - 0.005f, 0.70f, z - 0.22f}, Vector3{-hx - 0.005f, 0.70f, z + 0.22f},
              Vector3{-hx - 0.005f, 0.80f, z + 0.22f}, Vector3{-hx - 0.005f, 0.80f, z - 0.22f}, Color{90, 10, 12, 255});
    }
    // rear wing
    float wx = -hx + 0.25f;
    mb.Box(Vector3{wx - 0.05f, 0.88f, -0.55f}, Vector3{wx + 0.05f, 1.06f, -0.48f}, dark);
    mb.Box(Vector3{wx - 0.05f, 0.88f, 0.48f}, Vector3{wx + 0.05f, 1.06f, 0.55f}, dark);
    mb.Box(Vector3{wx - 0.22f, 1.06f, -0.85f}, Vector3{wx + 0.12f, 1.10f, 0.85f}, look.paint, true);
    return mb.Build();
  }

  // Wheel centred at the origin, axle along z; the rim faces +z (outer side) when `rimPlus`.
  inline Mesh BuildWheel(const CarSpec &s, bool rimPlus)
  {
    MeshBuilder mb;
    const int sides = 16;
    float r = (float)s.wheelRadius, hw = 0.12f, rr = r * 0.66f;
    Color tire{32, 32, 34, 255};
    float outer = rimPlus ? hw : -hw, inner = -outer;
    for (int i = 0; i < sides; i++) {
      float a0 = 2 * PI * i / sides, a1 = 2 * PI * (i + 1) / sides;
      Vector3 p0{r * cosf(a0), r * sinf(a0), 0}, p1{r * cosf(a1), r * sinf(a1), 0};
      mb.Quad(Vector3{p0.x, p0.y, inner}, Vector3{p1.x, p1.y, inner}, Vector3{p1.x, p1.y, outer},
              Vector3{p0.x, p0.y, outer}, Shade(tire, (i % 2) ? 1.0f : 0.85f));
      Vector3 q0{rr * cosf(a0), rr * sinf(a0), 0}, q1{rr * cosf(a1), rr * sinf(a1), 0};
      // sidewalls
      mb.Quad(Vector3{q0.x, q0.y, outer}, Vector3{p0.x, p0.y, outer}, Vector3{p1.x, p1.y, outer},
              Vector3{q1.x, q1.y, outer}, tire);
      mb.Quad(Vector3{0, 0, inner}, Vector3{p0.x, p0.y, inner}, Vector3{p1.x, p1.y, inner}, Vector3{0, 0, inner}, tire);
      // rim: five dark spokes so the rotation is visible
      bool spoke = (i * 5 / sides) != ((i + 1) * 5 / sides) || i % (sides / 5) == 0;
      float z = outer + (rimPlus ? -0.02f : 0.02f);
      mb.Tri(Vector3{0, 0, z}, Vector3{q0.x, q0.y, z}, Vector3{q1.x, q1.y, z},
             spoke ? Color{70, 70, 76, 255} : Color{196, 198, 205, 255});
    }
    return mb.Build();
  }

  class CarModel
  {
  public:
    Model body{}, wheelLeft{}, wheelRight{};

    void Load(const CarSpec &s, const CarLook &look, Shader shader)
    {
      body = LoadModelFromMesh(BuildCarBody(s, look));
      wheelLeft = LoadModelFromMesh(BuildWheel(s, false));
      wheelRight = LoadModelFromMesh(BuildWheel(s, true));
      for (Model *m : {&body, &wheelLeft, &wheelRight}) m->materials[0].shader = shader;
      m_loaded = true;
    }
    void Unload()
    {
      if (!m_loaded) return;
      UnloadModel(body);
      UnloadModel(wheelLeft);
      UnloadModel(wheelRight);
      m_loaded = false;
    }

    // Transform of the car's ground frame at its centre of gravity.
    static Matrix Frame(const Vehicle &car)
    {
      Vec2 p = car.Position();
      return MatrixMultiply(MatrixRotateY((float)car.Yaw()), MatrixTranslate((float)p.x, 0, (float)-p.y));
    }

    void Draw(const Vehicle &car, bool brakeLights = true)
    {
      const CarSpec &s = car.spec;
      Matrix frame = Frame(car);
      for (int i = 0; i < 4; i++) {
        const Wheel &w = car.GetWheel(i);
        Matrix m = MatrixMultiply(MatrixRotateZ((float)-w.spin), MatrixRotateY((float)w.steer));
        m = MatrixMultiply(m, MatrixTranslate((float)w.pos.x, (float)s.wheelRadius, (float)-w.pos.y));
        Model &wm = w.pos.y > 0 ? wheelLeft : wheelRight;
        wm.transform = MatrixMultiply(m, frame);
        DrawModel(wm, Vector3{0, 0, 0}, 1, WHITE);
      }
      // body: box centre offset, raised, tilted by load transfer about the centre of gravity
      float centre = (float)(s.BodyFront() - s.BodyRear()) / 2;
      Matrix b = MatrixTranslate(centre, 0.02f, 0);
      b = MatrixMultiply(b, MatrixTranslate(0, -(float)s.cgHeight, 0));
      b = MatrixMultiply(b, MatrixRotateZ((float)-car.BodyPitch()));
      b = MatrixMultiply(b, MatrixRotateX((float)car.BodyRoll()));
      b = MatrixMultiply(b, MatrixTranslate(0, (float)s.cgHeight, 0));
      body.transform = MatrixMultiply(b, frame);
      DrawModel(body, Vector3{0, 0, 0}, 1, WHITE);

      // tail lights glow with the brake pedal (unlit, drawn on top of the housings)
      float brake = brakeLights ? (float)car.Applied().brake : 0.0f;
      if (brake > 0.05f) {
        float hx = (float)(s.BodyFront() + s.BodyRear()) / 2;
        rlPushMatrix();
        rlMultMatrixf(MatrixToFloat(body.transform));
        Color glow{255, (unsigned char)(40 + 40 * brake), 40, (unsigned char)(120 + 135 * brake)};
        for (float z : {-0.62f, 0.62f}) DrawCube(Vector3{-hx - 0.02f, 0.75f, z}, 0.03f, 0.11f, 0.44f, glow);
        rlPopMatrix();
      }
    }

  private:
    bool m_loaded = false;
  };

  // Blob shadow under a car.
  inline void DrawCarShadow(const Vehicle &car)
  {
    const CarSpec &s = car.spec;
    float len = (float)(s.BodyFront() + s.BodyRear()), centre = (float)(s.BodyFront() - s.BodyRear()) / 2;
    rlPushMatrix();
    rlMultMatrixf(MatrixToFloat(CarModel::Frame(car)));
    DrawPlane(Vector3{centre - 0.15f, 0.025f, 0.12f}, Vector2{len * 1.04f, (float)s.bodyWidth * 1.08f}, Color{0, 0, 0, 80});
    rlPopMatrix();
  }

  // ------------------------------------------------------------------ scenery

  class Scene
  {
  public:
    Shader shader{};
    std::vector<Model> models;
    Vector3 centre{0, 0, 0};
    float radius = 300;
    Color sky{158, 196, 228, 255}, horizon{214, 228, 236, 255};

    void Build(const Track &t, uint32_t seed)
    {
      shader = LoadShaderFromMemory(LitVertexShader(), LitFragmentShader());
      m_locSun = GetShaderLocation(shader, "sunDir");
      m_locView = GetShaderLocation(shader, "viewPos");
      m_locFog = GetShaderLocation(shader, "fogColor");
      m_locFogDensity = GetShaderLocation(shader, "fogDensity");
      shader.locs[SHADER_LOC_VECTOR_VIEW] = m_locView;

      Vec2 lo(1e18, 1e18), hi(-1e18, -1e18);
      for (const TrackPoint &p : t.points) {
        lo = Vec2(std::min(lo.x, p.pos.x), std::min(lo.y, p.pos.y));
        hi = Vec2(std::max(hi.x, p.pos.x), std::max(hi.y, p.pos.y));
      }
      Vec2 mid = (lo + hi) * 0.5;
      centre = To3(mid);
      radius = (float)((hi - lo).Length() / 2 + t.wallOffset);

      std::mt19937 rng(seed * 7919u + 17u);
      AddModel(BuildGround(t, lo, hi));
      AddModel(BuildRoad(t));
      AddModel(BuildWalls(t));
      AddModel(BuildScenery(t, mid, rng));
    }

    void Unload()
    {
      for (Model &m : models) UnloadModel(m);
      models.clear();
      UnloadShader(shader);
    }

    // Per-frame lighting uniforms; call before drawing in BeginMode3D.
    void SetCamera(const Camera3D &cam, bool orthographic)
    {
      Vector3 sun = Vector3Normalize(Vector3{-0.45f, -0.8f, -0.35f});
      float view[3] = {cam.position.x, cam.position.y, cam.position.z};
      float fog[3] = {horizon.r / 255.0f, horizon.g / 255.0f, horizon.b / 255.0f};
      float density = orthographic ? 0.0f : 0.0011f;
      SetShaderValue(shader, m_locSun, &sun, SHADER_UNIFORM_VEC3);
      SetShaderValue(shader, m_locView, view, SHADER_UNIFORM_VEC3);
      SetShaderValue(shader, m_locFog, fog, SHADER_UNIFORM_VEC3);
      SetShaderValue(shader, m_locFogDensity, &density, SHADER_UNIFORM_FLOAT);
    }

    void Draw()
    {
      for (Model &m : models) DrawModel(m, Vector3{0, 0, 0}, 1, WHITE);
    }

    void DrawSky()
    {
      DrawRectangleGradientV(0, 0, GetScreenWidth(), GetScreenHeight(), sky, horizon);
    }

  private:
    int m_locSun = -1, m_locView = -1, m_locFog = -1, m_locFogDensity = -1;

    void AddModel(Mesh mesh)
    {
      Model m = LoadModelFromMesh(mesh);
      m.materials[0].shader = shader;
      models.push_back(m);
    }

    static Mesh BuildGround(const Track &t, Vec2 lo, Vec2 hi)
    {
      MeshBuilder mb;
      const double tile = 25, margin = 600;
      int x0 = (int)std::floor((lo.x - margin) / tile), x1 = (int)std::ceil((hi.x + margin) / tile);
      int y0 = (int)std::floor((lo.y - margin) / tile), y1 = (int)std::ceil((hi.y + margin) / tile);
      for (int i = x0; i < x1; i++) {
        for (int j = y0; j < y1; j++) {
          Color c = ((i + j) & 1) ? Color{98, 158, 74, 255} : Color{108, 168, 80, 255};
          Vector3 a = To3(Vec2(i * tile, j * tile), -0.03), b = To3(Vec2((i + 1) * tile, j * tile), -0.03);
          Vector3 cc = To3(Vec2((i + 1) * tile, (j + 1) * tile), -0.03), d = To3(Vec2(i * tile, (j + 1) * tile), -0.03);
          mb.Quad(a, b, cc, d, c);
        }
      }
      (void)t;
      return mb.Build();
    }

    static Mesh BuildRoad(const Track &t)
    {
      MeshBuilder mb;
      int n = (int)t.points.size();
      std::mt19937 rng(42);
      std::uniform_int_distribution<int> jitter(-3, 3);
      auto edge = [&](int i, double lat, double h) {
        const TrackPoint &p = t.At(i);
        return To3(p.pos + p.normal * lat, h);
      };
      double hw = t.halfWidth;
      for (int i = 0; i < n; i++) {
        int j = i + 1;
        // asphalt with a slight per-segment variation
        int g = 72 + jitter(rng);
        mb.Quad(edge(i, hw, 0), edge(j, hw, 0), edge(j, -hw, 0), edge(i, -hw, 0), Color{(unsigned char)g, (unsigned char)g, (unsigned char)(g + 4), 255});
        // white edge lines and a dashed centre line
        for (double side : {1.0, -1.0}) {
          mb.Quad(edge(i, side * (hw - 0.15), 0.012), edge(j, side * (hw - 0.15), 0.012),
                  edge(j, side * (hw - 0.4), 0.012), edge(i, side * (hw - 0.4), 0.012), Color{235, 235, 235, 255});
        }
        if (i % 4 < 2) {
          mb.Quad(edge(i, 0.1, 0.012), edge(j, 0.1, 0.012), edge(j, -0.1, 0.012), edge(i, -0.1, 0.012), Color{225, 225, 225, 255});
        }
        // curbs: red and white blocks
        if (t.At(i).curb) {
          Color c = (i % 2) ? Color{205, 38, 38, 255} : Color{240, 240, 240, 255};
          for (double side : {1.0, -1.0}) {
            double a = side * hw, b = side * (hw + t.curbWidth);
            mb.Quad(edge(i, a, 0.03), edge(j, a, 0.03), edge(j, b, 0.03), edge(i, b, 0.03), c);
            mb.Quad(edge(i, b, 0.03), edge(j, b, 0.03), edge(j, b, -0.02), edge(i, b, -0.02), Shade(c, 0.8f));
          }
        }
      }
      // start/finish: checkered band across the road
      const int cols = 12;
      for (int row = 0; row < 2; row++) {
        for (int k = 0; k < cols; k++) {
          double l0 = -hw + 2 * hw * k / cols, l1 = -hw + 2 * hw * (k + 1) / cols;
          double s0 = row * 0.8, s1 = s0 + 0.8;
          Color c = ((k + row) & 1) ? Color{20, 20, 20, 255} : Color{245, 245, 245, 255};
          mb.Quad(To3(t.PointAt(s0, l0), 0.015), To3(t.PointAt(s1, l0), 0.015), To3(t.PointAt(s1, l1), 0.015),
                  To3(t.PointAt(s0, l1), 0.015), c);
        }
      }
      return mb.Build();
    }

    static Mesh BuildWalls(const Track &t)
    {
      MeshBuilder mb;
      int n = (int)t.points.size();
      const float h = 1.0f, thick = 0.5f;
      for (int i = 0; i < n; i++) {
        const TrackPoint &p = t.At(i), &q = t.At(i + 1);
        for (int side = 0; side < 2; side++) {
          double sgn = side == 0 ? 1 : -1;
          double off = sgn * t.wallOffset, back = sgn * (t.wallOffset + thick);
          // tire barriers on the outside of tight corners, concrete elsewhere
          bool outside = p.curb && p.curvature * sgn < 0;
          Color col;
          if (outside) {
            static const Color tires[3] = {{200, 40, 40, 255}, {235, 235, 235, 255}, {40, 70, 170, 255}};
            col = tires[(i / 2) % 3];
          }
          else {
            col = ((i / 4) % 2) ? Color{188, 188, 182, 255} : Color{160, 160, 156, 255};
          }
          Vector3 a0 = To3(p.pos + p.normal * off, 0), b0 = To3(q.pos + q.normal * off, 0);
          Vector3 a1 = To3(p.pos + p.normal * off, h), b1 = To3(q.pos + q.normal * off, h);
          Vector3 c1 = To3(q.pos + q.normal * back, h), d1 = To3(p.pos + p.normal * back, h);
          Vector3 c0 = To3(q.pos + q.normal * back, 0), d0 = To3(p.pos + p.normal * back, 0);
          mb.Quad(a0, b0, b1, a1, col);
          mb.Quad(a1, b1, c1, d1, Shade(col, 1.08f));
          mb.Quad(d0, c0, c1, d1, Shade(col, 0.85f));
          if (outside) {   // dark band: the stacked-tire look
            Vector3 m0 = To3(p.pos + p.normal * (off - 0.01 * sgn), 0.45), m1 = To3(q.pos + q.normal * (off - 0.01 * sgn), 0.45);
            Vector3 m2 = To3(q.pos + q.normal * (off - 0.01 * sgn), 0.55), m3 = To3(p.pos + p.normal * (off - 0.01 * sgn), 0.55);
            mb.Quad(m0, m1, m2, m3, Color{30, 30, 32, 255});
          }
        }
      }
      return mb.Build();
    }

    // Is a ground point at least `clear` metres from every part of the track centre line?
    static bool Clear(const Track &t, Vec2 p, double clear)
    {
      for (size_t i = 0; i < t.points.size(); i += 2) {
        Vec2 d = t.points[i].pos - p;
        if (Dot(d, d) < clear * clear) return false;
      }
      return true;
    }

    static void Tree(MeshBuilder &mb, Vector3 base, float scale, Color leaf)
    {
      mb.Cylinder(base, 0.25f * scale, 0.2f * scale, 1.6f * scale, 6, Color{110, 78, 50, 255}, false);
      mb.Cylinder(Vector3{base.x, base.y + 1.2f * scale, base.z}, 2.0f * scale, 0.0f, 3.4f * scale, 7, leaf, false);
      mb.Cylinder(Vector3{base.x, base.y + 2.8f * scale, base.z}, 1.5f * scale, 0.0f, 2.8f * scale, 7, Shade(leaf, 1.1f), false);
    }

    static Mesh BuildScenery(const Track &t, Vec2 mid, std::mt19937 &rng)
    {
      MeshBuilder mb;
      std::uniform_real_distribution<double> u(0.0, 1.0);
      double reach = 0;
      for (const TrackPoint &p : t.points) reach = std::max(reach, (p.pos - mid).Length());

      // grandstand and gantry at the start line, on whichever side has room
      Vec2 tan;
      Vec2 start = t.PointAt(0, 0, &tan);
      Vec2 nrm(-tan.y, tan.x);
      for (double side : {-1.0, 1.0}) {
        Vec2 c = start + nrm * (side * (t.wallOffset + 9));
        bool ok = true;
        for (double along = -30; along <= 30 && ok; along += 10)
          ok = Clear(t, c + tan * along, t.wallOffset + 3);
        if (!ok) continue;
        float yaw = (float)std::atan2(tan.y, tan.x);
        for (int step = 0; step < 5; step++) {
          Vec2 sc = c + nrm * (side * step * 1.3);
          mb.OrientedBox(To3(sc), 28, 0.65f, 0, 0.6f + step * 0.7f, yaw, Color{150, 150, 158, 255});
          for (double along = -27; along <= 27; along += 0.9) {
            if (u(rng) < 0.25) continue;
            static const Color shirts[6] = {{220, 60, 60, 255}, {60, 90, 200, 255}, {240, 200, 60, 255},
                                            {240, 240, 240, 255}, {60, 160, 90, 255}, {40, 40, 40, 255}};
            Vec2 pp = sc + tan * along + nrm * (side * 0.2);
            mb.OrientedBox(To3(pp), 0.22f, 0.18f, 0.6f + step * 0.7f, 1.15f + step * 0.7f, yaw, shirts[rng() % 6]);
          }
        }
        // roof on posts
        Vec2 rc = c + nrm * (side * 2.6);
        mb.OrientedBox(To3(rc), 29, 4.2f, 5.6f, 5.8f, yaw, Color{230, 230, 235, 255});
        for (double along : {-28.0, 0.0, 28.0})
          mb.OrientedBox(To3(c + nrm * (side * 5.5) + tan * along), 0.15f, 0.15f, 0, 5.6f, yaw, Color{90, 90, 96, 255});
        break;
      }
      {
        // gantry over the start line
        float yaw = (float)std::atan2(tan.y, tan.x);
        for (double side : {-1.0, 1.0})
          mb.OrientedBox(To3(start + nrm * (side * (t.halfWidth + 2.2))), 0.25f, 0.25f, 0, 6.5f, yaw, Color{60, 60, 66, 255});
        int cells = 16;
        double span = 2 * (t.halfWidth + 2.2);
        for (int k = 0; k < cells; k++) {
          for (int row = 0; row < 2; row++) {
            Vec2 pc = start + nrm * (-span / 2 + span * (k + 0.5) / cells);
            Color c = ((k + row) & 1) ? Color{20, 20, 20, 255} : Color{245, 245, 245, 255};
            mb.OrientedBox(To3(pc), 0.2f, (float)(span / cells / 2), 5.6f + row * 0.45f, 6.05f + row * 0.45f, yaw, c);
          }
        }
      }
      // trees: clumps outside the walls, sparser further out
      static const Color leaves[4] = {{58, 120, 60, 255}, {70, 138, 64, 255}, {48, 104, 58, 255}, {92, 140, 62, 255}};
      int placed = 0;
      for (int attempt = 0; attempt < 6000 && placed < 450; attempt++) {
        double ang = u(rng) * 2 * kPi, r = reach * 0.15 + (reach + 220) * std::sqrt(u(rng));
        Vec2 p = mid + Vec2(std::cos(ang), std::sin(ang)) * r;
        if (!Clear(t, p, t.wallOffset + 6)) continue;
        Tree(mb, To3(p), (float)(0.8 + 0.7 * u(rng)), leaves[rng() % 4]);
        placed++;
      }
      // distant mountains (the fog turns them blue-grey)
      double far = reach + 700;
      int peaks = 48;
      for (int k = 0; k < peaks; k++) {
        double a0 = 2 * kPi * k / peaks, a1 = 2 * kPi * (k + 1) / peaks, am = (a0 + a1) / 2;
        double h = 70 + 140 * u(rng);
        Vec2 p0 = mid + Vec2(std::cos(a0), std::sin(a0)) * far, p1 = mid + Vec2(std::cos(a1), std::sin(a1)) * far;
        Vec2 pm = mid + Vec2(std::cos(am), std::sin(am)) * (far + 60);
        Color c = (k % 2) ? Color{104, 124, 116, 255} : Color{92, 112, 108, 255};
        mb.Tri(To3(p0, -1), To3(p1, -1), To3(pm, h), c);
        mb.Tri(To3(p0 + (p0 - mid) * 0.08, -1), To3(p0, -1), To3(pm, h * 0.7), Shade(c, 0.9f));
      }
      return mb.Build();
    }
  };
}

#endif

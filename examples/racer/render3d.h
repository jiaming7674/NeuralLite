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
#include "mesh.h"
#include "scenery.h"
#include "terrain.h"
#include "track.h"
#include "vehicle.h"

namespace Racer
{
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

  constexpr float kBodyLift = 0.02f;   // body mesh drawn this much above its own coordinates

  // Body mesh centred on the collision box centre: x forward, y up, z = right.
  inline Mesh BuildCarBody(const CarSpec &s, const CarLook &look)
  {
    MeshBuilder mb;
    float len = (float)(s.BodyFront() + s.BodyRear()), hx = len / 2, w = (float)s.bodyWidth / 2;
    // side profile (x, height), convex, counter-clockwise
    std::vector<Vector2> prof = {{-hx, 0.28f}, {hx, 0.28f}, {hx, 0.60f}, {hx - 1.05f, 0.80f},
                                 {-hx + 0.35f, 0.90f}, {-hx, 0.86f}};
    Color dark{28, 28, 30, 255};
    // wheel arches: openings in the side panels with a dark well behind them, deep enough
    // for a front wheel at full lock (body coordinates; the body is drawn kBodyLift higher)
    const float archR = (float)s.wheelRadius + 0.08f, archY = (float)s.wheelRadius - kBodyLift, wellZ = 0.45f;
    const float archX[2] = {-hx + (float)s.overhangRear, hx - (float)s.overhangFront};
    const float floorY = prof[0].y, archHalf = sqrtf(archR * archR - (floorY - archY) * (floorY - archY));
    struct Slab { float z0, z1; Color col; };
    Slab slabs[5] = {{-w, -wellZ, look.paint}, {-wellZ, -0.24f, look.paint}, {-0.24f, 0.24f, look.stripe},
                     {0.24f, wellZ, look.paint}, {wellZ, w, look.paint}};
    for (int k = 0; k < 5; k++) {
      const Slab &sl = slabs[k];
      for (size_t i = 0; i < prof.size(); i++) {
        Vector2 a = prof[i], b = prof[(i + 1) % prof.size()];
        auto face = [&](float ax, float bx, Color col) {
          mb.Quad(Vector3{ax, a.y, sl.z0}, Vector3{bx, b.y, sl.z0}, Vector3{bx, b.y, sl.z1}, Vector3{ax, a.y, sl.z1}, col);
        };
        if (i > 0) face(a.x, b.x, sl.col);
        else if (k > 0 && k < 4) face(a.x, b.x, dark);
        else {   // the floor stops at the wheel wells
          face(-hx, archX[0] - archHalf, dark);
          face(archX[0] + archHalf, archX[1] - archHalf, dark);
          face(archX[1] + archHalf, hx, dark);
        }
      }
    }
    // outer side panels, as vertical strips between the arches / floor and the top edge
    auto topY = [&](float x) {
      for (size_t i = 2; i + 1 < prof.size(); i++) {
        Vector2 f = prof[i], r = prof[i + 1];   // the top edge runs front to rear
        if (x >= r.x) return r.y + (f.y - r.y) * (x - r.x) / (f.x - r.x);
      }
      return prof.back().y;
    };
    const int archSides = 16;
    const float archStart = asinf((floorY - archY) / archR), archSweep = PI - 2 * archStart;
    auto archPoint = [&](int arch, int i, float r) {
      float t = archStart + archSweep * i / archSides;
      return Vector2{archX[arch] - r * cosf(t), archY + r * sinf(t)};
    };
    std::vector<Vector2> lower;   // lower edge of the panel, rear to front
    lower.push_back({-hx, floorY});
    for (int arch = 0; arch < 2; arch++)
      for (int i = 0; i <= archSides; i++) lower.push_back(archPoint(arch, i, archR));
    lower.push_back({hx, floorY});
    for (size_t i = 2; i < prof.size(); i++) {   // split where the top edge bends
      for (size_t j = 1; j < lower.size(); j++) {
        Vector2 l = lower[j - 1], r = lower[j];
        if (prof[i].x <= l.x + 1e-4f || prof[i].x >= r.x - 1e-4f) continue;
        float y = l.y + (r.y - l.y) * (prof[i].x - l.x) / (r.x - l.x);
        lower.insert(lower.begin() + j, Vector2{prof[i].x, y});
        break;
      }
    }
    const Color well{16, 16, 18, 255};
    for (float side : {-1.0f, 1.0f}) {
      float z = side * w, zi = side * wellZ, zt = side * (w + 0.006f);
      for (size_t j = 1; j < lower.size(); j++) {
        Vector2 l = lower[j - 1], r = lower[j];
        mb.Quad(Vector3{l.x, l.y, z}, Vector3{r.x, r.y, z}, Vector3{r.x, topY(r.x), z}, Vector3{l.x, topY(l.x), z},
                Shade(look.paint, 0.92f));
      }
      for (int arch = 0; arch < 2; arch++) {
        for (int i = 0; i < archSides; i++) {
          Vector2 p = archPoint(arch, i, archR), q = archPoint(arch, i + 1, archR);
          Vector2 po = archPoint(arch, i, archR + 0.03f), qo = archPoint(arch, i + 1, archR + 0.03f);
          mb.Quad(Vector3{p.x, p.y, z}, Vector3{q.x, q.y, z}, Vector3{q.x, q.y, zi}, Vector3{p.x, p.y, zi}, well);
          mb.Tri(Vector3{archX[arch], floorY, zi}, Vector3{p.x, p.y, zi}, Vector3{q.x, q.y, zi}, well);
          mb.Quad(Vector3{p.x, p.y, zt}, Vector3{q.x, q.y, zt}, Vector3{qo.x, qo.y, zt}, Vector3{po.x, po.y, zt}, dark);
        }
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

    // Transform of the body mesh: box centre offset, raised, tilted by load transfer about the
    // centre of gravity.
    static Matrix BodyFrame(const Vehicle &car)
    {
      const CarSpec &s = car.spec;
      Matrix b = MatrixTranslate((float)(s.BodyFront() - s.BodyRear()) / 2, kBodyLift, 0);
      b = MatrixMultiply(b, MatrixTranslate(0, -(float)s.cgHeight, 0));
      b = MatrixMultiply(b, MatrixRotateZ((float)-car.BodyPitch()));
      b = MatrixMultiply(b, MatrixRotateX((float)car.BodyRoll()));
      b = MatrixMultiply(b, MatrixTranslate(0, (float)s.cgHeight, 0));
      return MatrixMultiply(b, Frame(car));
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
      body.transform = BodyFrame(car);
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
    // What to draw (see graphics.h).
    int treeLevel = 3;
    bool shadows = true, trackside = true;
    Vector3 centre{0, 0, 0};
    float radius = 300;
    // The fog fades to the colour of the sky at the horizon, so far mountains melt into it.
    Color sky{104, 160, 214, 255}, horizon{208, 224, 236, 255};
    Landscape land;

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

      double reach = 0;
      for (const TrackPoint &p : t.points) reach = std::max(reach, (p.pos - mid).Length());
      land.centre = mid;
      land.inner = reach + 250;
      land.seed = seed * 7919u + 5u;

      SceneryBuilder scenery(t, land, seed * 7919u + 17u);
      for (const Mesh &m : {BuildMountains(land), BuildRoad(t), BuildWalls(t)}) Add({m});
      for (const ScenePart &p : scenery.Build()) Add(p);
    }

    void Unload()
    {
      for (Item &i : m_items) UnloadModel(i.model);
      m_items.clear();
      UnloadShader(shader);
    }

    // Per-frame lighting uniforms; call before drawing in BeginMode3D.
    void SetCamera(const Camera3D &cam, bool orthographic)
    {
      m_cam = cam;
      m_ortho = orthographic;
      Vector3 sun = SunDirection();
      float view[3] = {cam.position.x, cam.position.y, cam.position.z};
      float fog[3] = {horizon.r / 255.0f, horizon.g / 255.0f, horizon.b / 255.0f};
      float density = orthographic ? 0.0f : 0.00048f;
      SetShaderValue(shader, m_locSun, &sun, SHADER_UNIFORM_VEC3);
      SetShaderValue(shader, m_locView, view, SHADER_UNIFORM_VEC3);
      SetShaderValue(shader, m_locFog, fog, SHADER_UNIFORM_VEC3);
      SetShaderValue(shader, m_locFogDensity, &density, SHADER_UNIFORM_FLOAT);
    }

    void Draw()
    {
      auto pass = [&](ScenePart::Kind kind) {
        for (const Item &i : m_items) {
          if (i.part.kind != kind || i.part.tier > treeLevel || (i.part.optional && !trackside) || !InView(i)) continue;
          DrawModel(i.model, Vector3{0, 0, 0}, 1, WHITE);
        }
      };
      pass(ScenePart::Solid);
      rlDrawRenderBatchActive();
      rlDisableDepthMask();
      pass(ScenePart::Decal);
      if (shadows) pass(ScenePart::Shadow);
      rlDrawRenderBatchActive();
      rlEnableDepthMask();
    }

    // Sky dome around the camera; call first in BeginMode3D, with back-face culling off.
    // Unlike a gradient on the screen its horizon stays put when the camera pitches.
    void DrawSky(Vector3 eye)
    {
      const int around = 32, rings = 10;
      const float r = 100;
      rlDrawRenderBatchActive();
      rlDisableDepthMask();
      rlBegin(RL_TRIANGLES);
      auto put = [&](int i, int j) {
        // rings are closer together near the horizon, where the colour changes fastest
        float el = j < 0 ? -0.5f * PI : 0.5f * PI * powf((float)j / rings, 1.8f), az = 2 * PI * i / around;
        Color c = ColorLerp(horizon, sky, j < 0 ? 0.0f : 1 - expf(-3.2f * sinf(el)));
        rlColor4ub(c.r, c.g, c.b, 255);
        rlVertex3f(eye.x + r * cosf(el) * cosf(az), eye.y + r * sinf(el), eye.z + r * cosf(el) * sinf(az));
      };
      for (int j = -1; j < rings; j++) {
        for (int i = 0; i < around; i++) {
          put(i, j); put(i + 1, j); put(i + 1, j + 1);
          put(i, j); put(i + 1, j + 1); put(i, j + 1);
        }
      }
      rlEnd();
      rlDrawRenderBatchActive();
      rlEnableDepthMask();
    }

  private:
    struct Item
    {
      ScenePart part;
      Model model;
      Vector3 centre;   // bounding sphere
      float radius;
    };
    std::vector<Item> m_items;
    Camera3D m_cam{};
    bool m_ortho = false;
    int m_locSun = -1, m_locView = -1, m_locFog = -1, m_locFogDensity = -1;

    void Add(const ScenePart &part)
    {
      Model m = LoadModelFromMesh(part.mesh);
      m.materials[0].shader = shader;
      BoundingBox b = GetMeshBoundingBox(part.mesh);
      m_items.push_back({part, m, Vector3Scale(Vector3Add(b.min, b.max), 0.5f), Vector3Distance(b.min, b.max) / 2});
    }

    // Sphere against the cone around the picture (top view: against the circle around it).
    bool InView(const Item &s) const
    {
      Vector3 d = Vector3Subtract(s.centre, m_cam.position);
      float aspect = std::max(16.0f / 9, (float)GetScreenWidth() / std::max(1, GetScreenHeight()));
      if (m_ortho) return std::hypot(d.x, d.z) < s.radius + 0.5f * m_cam.fovy * std::hypot(1.0f, aspect);
      float dist = Vector3Length(d);
      if (dist <= s.radius) return true;
      Vector3 view = Vector3Normalize(Vector3Subtract(m_cam.target, m_cam.position));
      float half = atanf(tanf(m_cam.fovy * DEG2RAD / 2) * std::hypot(1.0f, aspect));
      float angle = acosf(std::clamp(Vector3DotProduct(d, view) / dist, -1.0f, 1.0f));
      return angle < half + asinf(s.radius / dist);
    }

    // Hills and mountains: a polar grid over the landscape, finer near the circuit.
    static Mesh BuildMountains(const Landscape &land)
    {
      MeshBuilder mb;
      const int around = 300, rings = 34;
      auto point = [&](int i, int j) {
        i %= around;
        double f = (double)j / rings;
        double r = land.inner + land.depth * (0.35 * f + 0.65 * f * f);
        double a = 2 * kPi * i / around;
        if (j > 0) {   // shift the points about, or the facets line up in rows
          double cell = land.depth / rings * (0.35 + 1.3 * f);
          a += (ValueNoise(i * 1.7, j * 1.3, land.seed + 7) - 0.5) * 2 * kPi / around * 0.8;
          r += (ValueNoise(i * 1.3, j * 1.7, land.seed + 8) - 0.5) * cell * 0.8;
        }
        Vec2 p = land.centre + Vec2(std::cos(a), std::sin(a)) * r;
        return To3(p, land.Height(p) - 0.06);
      };
      auto facet = [&](Vector3 a, Vector3 b, Vector3 c) {
        Vector3 mid = Vector3Scale(Vector3Add(Vector3Add(a, b), c), 1 / 3.0f);
        Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(c, a)));
        float flat = std::fabs(n.y);   // 1: level ground
        double patch = FractalNoise(From3(mid) * (1 / 140.0), 2, false, land.seed + 31) - 0.5;
        double h = mid.y + patch * 90;   // the zones have ragged borders
        const Color grass{103, 160, 77, 255}, meadow{118, 156, 78, 255}, forest{58, 104, 62, 255};
        const Color rock{124, 122, 120, 255}, snow{240, 244, 250, 255};
        auto blend = [&](double from, double to) { return (float)Landscape::Rise(h, from, to); };
        Color col = ColorLerp(grass, meadow, (float)std::clamp(patch + 0.5, 0.0, 1.0));
        col = ColorLerp(col, forest, blend(20, 60));
        col = ColorLerp(col, rock, std::max(blend(210, 300), 0.8f * (float)Landscape::Rise(0.80 - flat, 0, 0.12)));
        if (flat > 0.70f) col = ColorLerp(col, snow, blend(330, 390));   // steep faces stay bare
        mb.Tri(a, b, c, col);
      };
      for (int j = 0; j < rings; j++) {
        for (int i = 0; i < around; i++) {
          Vector3 a = point(i, j), b = point(i + 1, j), c = point(i + 1, j + 1), d = point(i, j + 1);
          if ((i + j) & 1) { facet(a, b, c); facet(a, c, d); }
          else { facet(a, b, d); facet(b, c, d); }
        }
      }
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
  };
}

#endif

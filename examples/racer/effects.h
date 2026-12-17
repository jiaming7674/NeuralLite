#ifndef __RACER_EFFECTS_H__
#define __RACER_EFFECTS_H__

// Visual effects driven by the simulation: skid marks (tires past their grip peak),
// tire smoke (wheelspin and slides), grass dust and sparks (from impact events).

#include <raylib.h>
#include <raymath.h>
#include <rlgl.h>
#include <algorithm>
#include <array>
#include <random>
#include <vector>
#include "render3d.h"
#include "world.h"

namespace Racer
{
  class Effects
  {
  public:
    void Load()
    {
      Image img = GenImageGradientRadial(64, 64, 0.0f, Color{255, 255, 255, 255}, Color{255, 255, 255, 0});
      m_puff = LoadTextureFromImage(img);
      UnloadImage(img);
    }
    void Unload() { UnloadTexture(m_puff); }

    void Clear()
    {
      m_skids.clear();
      m_skidHead = 0;
      m_parts.clear();
      for (auto &t : m_trails) for (auto &w : t) w.active = false;
    }

    // Spawns from the cars' tire state and consumes world.events.
    void Update(World &world, float dt)
    {
      if (m_trails.size() != world.cars.size()) m_trails.assign(world.cars.size(), {});
      std::uniform_real_distribution<float> u(0.0f, 1.0f);
      for (size_t c = 0; c < world.cars.size(); c++) {
        const Vehicle &car = world.cars[c];
        double speed = car.Speed();
        for (int i = 0; i < 4; i++) {
          const Wheel &w = car.GetWheel(i);
          Vec2 p = car.WheelWorld(i);
          Surface surf = world.status[c].wheelSurface[i];
          double spin = std::fabs(w.tire.slipRatio);
          bool sliding = (w.tire.slip > 1.15 && speed > 3) || (spin > 0.35 && (speed > 1 || std::fabs(w.omega) > 5));
          Trail &tr = m_trails[c][i];
          if (sliding && surf != Surface::Grass && w.load > 200) {
            if (!tr.active || (p - tr.last).Length() > 3) {
              tr.active = true;
              tr.last = p;
            }
            else if ((p - tr.last).Length() > 0.3) {
              float a = (float)Clamp(0.25 + 0.25 * (w.tire.slip - 1.15), 0.25, 0.7);
              AddSkid(tr.last, p, (unsigned char)(a * 255));
              tr.last = p;
            }
          }
          else {
            tr.active = false;
          }
          // smoke from sliding rear tires / wheelspin, dust on grass
          bool rear = i >= RL;
          double smoke = std::max(w.tire.slip - 1.5, spin - 0.4);
          if (surf != Surface::Grass && (rear || w.tire.slip > 2.0) && smoke > 0 && u(m_rng) < smoke * 30 * dt) {
            Spawn(p, car.Velocity() * 0.3, Color{225, 225, 228, 120}, 1.6f + u(m_rng), 0.6f, 3.0f + 2 * u(m_rng), false);
          }
          if (surf == Surface::Grass && speed > 4 && u(m_rng) < speed * 0.6 * dt) {
            Spawn(p, car.Velocity() * 0.2, Color{150, 128, 88, 110}, 1.0f + 0.5f * u(m_rng), 0.5f, 2.0f, false);
          }
        }
      }
      // sparks from impacts
      for (const ImpactEvent &e : world.events) {
        double expected = e.impulse / 350.0;
        int n = std::min(8, (int)expected + (u(m_rng) < expected - (int)expected ? 1 : 0));
        for (int k = 0; k < n; k++) {
          float ang = u(m_rng) * 2 * PI, sp = 3 + 7 * u(m_rng);
          Vec2 v = world.cars[e.car].Velocity() * 0.5 + Vec2(cosf(ang), sinf(ang)) * sp;
          Spawn(e.point, v, Color{255, (unsigned char)(170 + 70 * u(m_rng)), 60, 255}, 0.3f + 0.4f * u(m_rng), 0, 0, true);
        }
      }
      world.events.clear();

      // integrate particles
      for (Particle &p : m_parts) {
        p.life -= dt;
        p.pos = Vector3Add(p.pos, Vector3Scale(p.vel, dt));
        if (p.spark) {
          p.vel.y -= 9.8f * dt;
          if (p.pos.y < 0.02f && p.vel.y < 0) { p.pos.y = 0.02f; p.vel.y *= -0.4f; p.vel.x *= 0.7f; p.vel.z *= 0.7f; }
        }
        else {
          p.vel = Vector3Scale(p.vel, expf(-1.5f * dt));
          p.vel.y += 0.4f * dt;
        }
      }
      m_parts.erase(std::remove_if(m_parts.begin(), m_parts.end(), [](const Particle &p) { return p.life <= 0; }),
                    m_parts.end());
    }

    // Call with back-face culling off (as the scene draws).
    void DrawGround()
    {
      rlBegin(RL_TRIANGLES);
      for (const Skid &s : m_skids) {
        rlColor4ub(18, 18, 18, s.alpha);
        rlVertex3f(s.p[0].x, s.p[0].y, s.p[0].z);
        rlVertex3f(s.p[1].x, s.p[1].y, s.p[1].z);
        rlVertex3f(s.p[2].x, s.p[2].y, s.p[2].z);
        rlVertex3f(s.p[0].x, s.p[0].y, s.p[0].z);
        rlVertex3f(s.p[2].x, s.p[2].y, s.p[2].z);
        rlVertex3f(s.p[3].x, s.p[3].y, s.p[3].z);
      }
      rlEnd();
    }

    void DrawParticles(const Camera3D &cam)
    {
      for (const Particle &p : m_parts) {
        if (!p.spark) continue;
        Vector3 tail = Vector3Subtract(p.pos, Vector3Scale(p.vel, 0.025f));
        DrawLine3D(p.pos, tail, p.col);
      }
      rlDisableDepthMask();
      for (const Particle &p : m_parts) {
        if (p.spark) continue;
        float k = p.life / p.maxLife;   // 1 -> 0
        float size = p.size0 + (p.size1 - p.size0) * (1 - k);
        Color c = p.col;
        c.a = (unsigned char)(p.col.a * k);
        DrawBillboard(cam, m_puff, p.pos, size, c);
      }
      rlEnableDepthMask();
    }

  private:
    struct Skid { Vector3 p[4]; unsigned char alpha; };
    struct Trail { bool active = false; Vec2 last; };
    struct Particle
    {
      Vector3 pos, vel;
      float life, maxLife, size0, size1;
      Color col;
      bool spark;
    };
    static constexpr size_t kMaxSkids = 9000, kMaxParticles = 1500;
    std::vector<Skid> m_skids;
    size_t m_skidHead = 0;
    std::vector<std::array<Trail, 4>> m_trails;
    std::vector<Particle> m_parts;
    std::mt19937 m_rng{1234};
    Texture2D m_puff{};

    void AddSkid(Vec2 a, Vec2 b, unsigned char alpha)
    {
      Vec2 d = b - a;
      double l = d.Length();
      Vec2 n = Vec2(-d.y, d.x) * (0.11 / l);
      const double h = 0.02;
      Skid s{{To3(a + n, h), To3(b + n, h), To3(b - n, h), To3(a - n, h)}, alpha};
      if (m_skids.size() < kMaxSkids) m_skids.push_back(s);
      else { m_skids[m_skidHead] = s; m_skidHead = (m_skidHead + 1) % kMaxSkids; }
    }

    void Spawn(Vec2 at, Vec2 vel, Color col, float life, float size0, float size1, bool spark)
    {
      if (m_parts.size() >= kMaxParticles) return;
      std::uniform_real_distribution<float> u(-1.0f, 1.0f);
      Particle p;
      p.pos = To3(at, spark ? 0.4 : 0.3);
      p.vel = To3(vel, spark ? 2.0 + 3.0 * (u(m_rng) + 1) : 0.6 + 0.3 * u(m_rng));
      p.vel.x += u(m_rng) * 0.4f;
      p.vel.z += u(m_rng) * 0.4f;
      p.life = p.maxLife = life;
      p.size0 = size0;
      p.size1 = size1;
      p.col = col;
      p.spark = spark;
      m_parts.push_back(p);
    }
  };
}

#endif

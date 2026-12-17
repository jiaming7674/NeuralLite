#ifndef __RACER_WORLD_H__
#define __RACER_WORLD_H__

// A race: one track, several cars, collisions, surfaces, progress and lap timing
// (header-only, no raylib). Step() advances everything by one kPhysicsDt sub-step.

#include <algorithm>
#include <cmath>
#include <vector>
#include "collision.h"
#include "track.h"
#include "vehicle.h"

namespace Racer
{
  struct SurfaceGrip
  {
    WheelSurface asphalt{1.0, 1.0};
    WheelSurface curb{0.95, 1.5};
    WheelSurface grass{0.6, 6.0};
  };

  struct ImpactEvent
  {
    Vec2 point;
    double impulse = 0;   // N s
    int car = -1, other = -1;   // other = -1: a wall
  };

  struct CarStatus
  {
    int hint = -1;              // track index hint for projections
    int wheelHint[4] = {-1, -1, -1, -1};
    Surface wheelSurface[4] = {Surface::Asphalt, Surface::Asphalt, Surface::Asphalt, Surface::Asphalt};
    double s = 0;               // arc length on the lap
    double lateral = 0;         // offset from the centre line (+ left)
    double headingError = 0;    // heading - track direction (rad)
    double progress = 0;        // distance along the track since the start (can go negative)
    double maxProgress = 0;
    int lap = 0;                // completed laps
    double lapStart = -1, lastLap = 0, bestLap = 0;
    double wallImpulse = 0, carImpulse = 0;   // during the last step
    double wallImpulseTotal = 0, carImpulseTotal = 0;
    double wrongWayTime = 0;
  };

  class World
  {
  public:
    Track track;
    std::vector<Vehicle> cars;
    std::vector<CarStatus> status;
    std::vector<ImpactEvent> events;   // appended by Step(); the caller clears them
    CollisionParams collision;
    SurfaceGrip grip;
    bool carCollisions = true;
    double time = 0;

    explicit World(const Track &t = Track::Standard()) : track(t) {}

    int AddCar(const CarSpec &spec = CarSpec())
    {
      cars.emplace_back(spec);
      status.emplace_back();
      int i = (int)cars.size() - 1;
      PlaceOnGrid(i, i);
      return i;
    }

    void PlaceOnGrid(int i, int slot)
    {
      Vec2 p;
      double h;
      track.GridSlot(slot, p, h);
      cars[i].Reset(p, h);
      status[i] = CarStatus();
      UpdateStatus(i, true);
    }

    // Put a car anywhere (stopped, fresh status: progress counts from here).
    void Place(int i, Vec2 position, double heading)
    {
      cars[i].Reset(position, heading);
      status[i] = CarStatus();
      UpdateStatus(i, true);
    }

    // Put a car back on the centre line where it is, pointing along the track, stopped.
    void Respawn(int i)
    {
      TrackProjection pr = track.Project(cars[i].Position(), status[i].hint);
      Vec2 t;
      Vec2 p = track.PointAt(pr.s, 0, &t);
      CarStatus keep = status[i];
      cars[i].Reset(p, std::atan2(t.y, t.x));
      status[i] = keep;
      status[i].hint = pr.index;
    }

    void Step(const std::vector<Controls> &controls)
    {
      const double dt = kPhysicsDt;
      for (size_t i = 0; i < cars.size(); i++) {
        SetSurfaces((int)i);
        cars[i].Step(dt, i < controls.size() ? controls[i] : Controls());
        status[i].wallImpulse = status[i].carImpulse = 0;
      }
      for (size_t i = 0; i < cars.size(); i++) {
        CollisionResult r = CollideWalls(cars[i], track, collision, m_scratch);
        if (r.contacts) {
          status[i].wallImpulse += r.impulse;
          status[i].wallImpulseTotal += r.impulse;
          events.push_back({r.point, r.impulse, (int)i, -1});
        }
      }
      if (carCollisions) {
        for (size_t i = 0; i < cars.size(); i++) {
          for (size_t j = i + 1; j < cars.size(); j++) {
            CollisionResult r = CollideCars(cars[i], cars[j], collision);
            if (!r.contacts) continue;
            status[i].carImpulse += r.impulse;
            status[j].carImpulse += r.impulse;
            status[i].carImpulseTotal += r.impulse;
            status[j].carImpulseTotal += r.impulse;
            events.push_back({r.point, r.impulse, (int)i, (int)j});
          }
        }
      }
      time += dt;
      for (size_t i = 0; i < cars.size(); i++) UpdateStatus((int)i, false);
    }

    // Race order: car indices sorted by progress, leader first.
    std::vector<int> Standings() const
    {
      std::vector<int> order(cars.size());
      for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return status[a].progress > status[b].progress; });
      return order;
    }

  private:
    std::vector<int> m_scratch;

    void SetSurfaces(int i)
    {
      Vehicle &car = cars[i];
      CarStatus &st = status[i];
      for (int w = 0; w < 4; w++) {
        TrackProjection pr = track.Project(car.WheelWorld(w), st.wheelHint[w] >= 0 ? st.wheelHint[w] : st.hint);
        st.wheelHint[w] = pr.index;
        Surface s = track.SurfaceAt(pr);
        st.wheelSurface[w] = s;
        car.surface[w] = s == Surface::Asphalt ? grip.asphalt : (s == Surface::Curb ? grip.curb : grip.grass);
      }
    }

    void UpdateStatus(int i, bool fresh)
    {
      const Vehicle &car = cars[i];
      CarStatus &st = status[i];
      TrackProjection pr = track.Project(car.Position(), st.hint);
      st.hint = pr.index;
      if (fresh) {
        st.progress = track.Delta(pr.s, 0.0);
        st.maxProgress = st.progress;
      }
      else {
        st.progress += track.Delta(pr.s, st.s);
      }
      st.s = pr.s;
      st.lateral = pr.lateral;
      double trackHeading = std::atan2(pr.tangent.y, pr.tangent.x);
      st.headingError = std::remainder(car.Yaw() - trackHeading, 2 * kPi);

      if (st.progress > st.maxProgress) {
        int before = (int)std::floor(st.maxProgress / track.length);
        st.maxProgress = st.progress;
        int after = (int)std::floor(st.maxProgress / track.length);
        if (after > before) {
          if (after >= 1 && st.lapStart >= 0) {
            st.lastLap = time - st.lapStart;
            if (st.bestLap <= 0 || st.lastLap < st.bestLap) st.bestLap = st.lastLap;
          }
          st.lap = std::max(0, after);
          st.lapStart = time;
        }
      }
      Vec2 v = car.Velocity();
      bool backwards = Dot(v, pr.tangent) < -1.0;
      st.wrongWayTime = backwards ? st.wrongWayTime + kPhysicsDt : 0;
    }
  };
}

#endif

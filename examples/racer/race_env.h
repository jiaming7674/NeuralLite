#ifndef __RACER_RACE_ENV_H__
#define __RACER_RACE_ENV_H__

// Reinforcement-learning environment for the racer (header-only, no raylib).
//
// Action (2 values in [-1, 1], decided every kControlDt = 1/20 s):
//   [0] steer  -1 full right .. +1 full left (target; the steering rack limits its speed)
//   [1] pedal  > 0 throttle, < 0 brake (the pedals ramp towards it like a driver's foot)
// Observation (kObservationSize values, roughly in [-1, 1]): range-finder rays, centre-line
// points ahead, the car's motion, where it is on the track, the surface under each wheel,
// tire slip and its own current inputs. Only things a driver could sense: no world
// coordinates, so a policy carries over to tracks it never saw.
// Reward: metres of progress along the track, minus wall impulses, grass, steering jerk;
// a crash, driving the wrong way or getting stuck ends the episode with a penalty.
// Curriculum: stage 1 = clean laps (any real wall hit ends the episode), stage 2 = fast
// laps (only heavy crashes end it).

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "bot.h"
#include "sensors.h"
#include "world.h"

namespace Racer
{
  constexpr int kAiSubsteps = 12;                          // physics steps per decision
  constexpr double kControlDt = kAiSubsteps * kPhysicsDt;  // 0.05 s
  constexpr int kActionSize = 2;

  // ---- shared by the environment and the GUI's AI driver ----

  inline Controls ActionToControls(const Eigen::RowVectorXd &a)
  {
    Controls c;
    c.steer = Clamp(a(0), -1, 1);
    c.throttle = std::max(0.0, Clamp(a(1), -1, 1));
    c.brake = std::max(0.0, -Clamp(a(1), -1, 1));
    return c;
  }

  inline Eigen::RowVectorXd ControlsToAction(const Controls &c)
  {
    Eigen::RowVectorXd a(kActionSize);
    a(0) = Clamp(c.steer, -1, 1);
    a(1) = c.brake > 0.01 ? -Clamp(c.brake, 0, 1) : Clamp(c.throttle, 0, 1);
    return a;
  }

  // Pedals move towards the requested position at a foot's speed; steering goes straight
  // to the rack (Vehicle::Step limits the road-wheel rate).
  struct PedalRamp
  {
    double throttleUp = 5.0, throttleDown = 10.0, brakeUp = 8.0, brakeDown = 10.0;   // per second
    Controls out;

    void Reset() { out = Controls(); }

    const Controls &Update(const Controls &target, double dt)
    {
      out.steer = target.steer;
      out.throttle = Approach(out.throttle, target.throttle,
                              (target.throttle > out.throttle ? throttleUp : throttleDown) * dt);
      out.brake = Approach(out.brake, target.brake, (target.brake > out.brake ? brakeUp : brakeDown) * dt);
      return out;
    }
  };

  inline SensorConfig AiSensorConfig() { return SensorConfig(); }

  constexpr int kObservationSize = 15 + 16 + 6 + 2 + 4 + 2 + 3 + 2;   // 50

  inline Eigen::RowVectorXd BuildObservation(const World &w, int index, const SensorReading &sr,
                                             const SensorConfig &cfg, const Controls &pedals)
  {
    const Vehicle &car = w.cars[index];
    const CarStatus &st = w.status[index];
    Eigen::RowVectorXd o(kObservationSize);
    int k = 0;
    // rays: square root, so the near range (what matters for not crashing) is spread out
    for (int i = 0; i < 15; i++)
      o(k++) = i < (int)sr.distance.size() ? std::sqrt(sr.distance[i] / cfg.range) : 1.0;
    // centre line ahead, car frame
    for (int i = 0; i < 8; i++) {
      Vec2 p = i < (int)sr.ahead.size() ? sr.ahead[i] : Vec2(0, 0);
      o(k++) = Clamp(p.x / 100.0, -1.5, 1.5);
      o(k++) = Clamp(p.y / 50.0, -2.0, 2.0);
    }
    Vec2 v = car.BodyVelocity();
    o(k++) = v.x / 50.0;
    o(k++) = Clamp(v.y / 10.0, -2, 2);
    o(k++) = Clamp(car.YawRate() / 2.0, -2, 2);
    o(k++) = Clamp(car.BodySlip() / 0.5, -2, 2);
    o(k++) = car.Rpm() / car.spec.engine.redlineRpm;
    o(k++) = car.Gear() / (double)car.spec.gears.size();
    o(k++) = Clamp(st.lateral / w.track.wallOffset, -1.5, 1.5);
    o(k++) = Clamp(st.headingError, -2, 2);
    for (int i = 0; i < 4; i++)
      o(k++) = st.wheelSurface[i] == Surface::Asphalt ? 0.0 : (st.wheelSurface[i] == Surface::Curb ? 0.5 : 1.0);
    double rearSlip = 0.5 * (car.GetWheel(RL).tire.slipRatio + car.GetWheel(RR).tire.slipRatio);
    double frontAngle = 0.5 * (car.GetWheel(FL).tire.slipAngle + car.GetWheel(FR).tire.slipAngle);
    o(k++) = Clamp(rearSlip / 0.3, -2, 2);
    o(k++) = Clamp(frontAngle / 0.3, -2, 2);
    o(k++) = car.SteerAngle() / car.spec.maxSteer;
    o(k++) = pedals.throttle;
    o(k++) = pedals.brake;
    Vec2 acc = car.Acceleration();
    o(k++) = Clamp(acc.x / kGravity, -2, 2);
    o(k++) = Clamp(acc.y / kGravity, -2, 2);
    return o;
  }

  // ---- environment ----

  struct RaceEnvConfig
  {
    int stage = 1;                 // 1 clean laps, 2 fast laps
    int trackPool = 40;            // random training tracks: seeds trackSeed .. trackSeed + pool - 1
    uint32_t trackSeed = 1;
    double standardShare = 0.25;   // share of episodes on the standard circuit
    double episodeTime = 60;       // s, then truncated (not a terminal state)
    bool randomStart = true;       // anywhere on the track at a plausible speed; else the grid
    int lapsToFinish = 0;          // > 0: truncate once this many laps are done (evaluation)

    double progressScale = 0.1;    // reward per metre along the track
    double wallScale = 1e-3;       // penalty per N s of wall impulse
    double grassPenalty = 0.05;    // per decision, all four wheels on grass
    double steerJerk = 0.02;       // per unit change of the steering action
    double stuckTime = 4.0;        // s without 2 m of new progress
    double wrongWayTime = 1.5;     // s driving backwards along the track

    // derived from the stage unless set (> 0)
    double crashImpulse = 0;       // N s of wall impulse within one decision that ends the episode
    double crashPenalty = 0;

    double CrashImpulse() const { return crashImpulse > 0 ? crashImpulse : (stage <= 1 ? 1200.0 : 5000.0); }
    double CrashPenalty() const { return crashPenalty > 0 ? crashPenalty : (stage <= 1 ? 10.0 : 5.0); }
  };

  class RaceEnv
  {
  public:
    struct StepResult
    {
      double reward = 0;
      bool terminal = false, truncated = false;
      const char *reason = "";
    };

    RaceEnvConfig cfg;
    SensorConfig sensors = AiSensorConfig();
    CarSpec spec;
    World world;
    PedalRamp pedals;
    std::vector<std::pair<std::string, double>> terms;   // reward terms of the last step

    explicit RaceEnv(const RaceEnvConfig &c = RaceEnvConfig(), uint32_t seed = 1) : cfg(c), m_rng(seed)
    {
      m_pool.push_back(Track::Standard());
      for (int i = 0; i < cfg.trackPool; i++) m_pool.push_back(Track::Random(cfg.trackSeed + (uint32_t)i));
      Reset();
    }

    // A new episode on a track from the pool.
    void Reset()
    {
      std::uniform_real_distribution<double> u(0, 1);
      int k = (cfg.trackPool == 0 || u(m_rng) < cfg.standardShare) ? 0 : 1 + (int)(u(m_rng) * cfg.trackPool) % cfg.trackPool;
      ResetOn(m_pool[k], cfg.randomStart);
    }

    // A new episode on a given track: on the grid (stopped) or at a random place and speed.
    void ResetOn(const Track &track, bool randomStart)
    {
      world = World(track);
      world.AddCar(spec);
      Vehicle &car = world.cars[0];
      car.allowReverse = false;
      car.tcsAssist = car.absAssist = false;
      if (randomStart) PlaceRandomly();
      pedals.Reset();
      m_prevSteer = 0;
      m_time = 0;
      m_bestProgress = world.status[0].progress;
      m_lastGain = 0;
      terms.clear();
    }

    Eigen::RowVectorXd Observe() const
    {
      SensorReading sr = ReadSensors(world, 0, sensors);
      return BuildObservation(world, 0, sr, sensors, pedals.out);
    }

    StepResult Step(const Eigen::RowVectorXd &action)
    {
      Controls target = ActionToControls(action);
      const CarStatus &st = world.status[0];
      double before = st.progress, wall = 0;
      int grassWheels = 0;
      std::vector<Controls> controls(world.cars.size());
      for (int i = 0; i < kAiSubsteps; i++) {
        controls[0] = pedals.Update(target, kPhysicsDt);
        world.Step(controls);
        wall += st.wallImpulse;
      }
      world.events.clear();
      m_time += kControlDt;
      for (int w = 0; w < 4; w++) grassWheels += st.wheelSurface[w] == Surface::Grass;

      StepResult r;
      double progress = cfg.progressScale * (st.progress - before);
      double wallTerm = -cfg.wallScale * wall;
      double grass = -cfg.grassPenalty * grassWheels / 4.0;
      double jerk = -cfg.steerJerk * std::fabs(target.steer - m_prevSteer);
      m_prevSteer = target.steer;
      double end = 0;

      if (st.progress > m_bestProgress + 2.0) { m_bestProgress = st.progress; m_lastGain = m_time; }
      if (wall > cfg.CrashImpulse()) { r.terminal = true; r.reason = "crash"; end = -cfg.CrashPenalty(); }
      else if (st.wrongWayTime > cfg.wrongWayTime) { r.terminal = true; r.reason = "wrong way"; end = -cfg.CrashPenalty(); }
      else if (m_time - m_lastGain > cfg.stuckTime) { r.terminal = true; r.reason = "stuck"; end = -0.5 * cfg.CrashPenalty(); }
      else if (cfg.lapsToFinish > 0 && st.lap >= cfg.lapsToFinish) { r.truncated = true; r.reason = "finished"; }
      else if (m_time >= cfg.episodeTime) { r.truncated = true; r.reason = "time"; }

      r.reward = progress + wallTerm + grass + jerk + end;
      terms = {{"progress", progress}, {"wall", wallTerm}, {"grass", grass}, {"jerk", jerk}, {"end", end}};
      m_lastWall = wall;
      return r;
    }

    double Time() const { return m_time; }
    double LastWallImpulse() const { return m_lastWall; }
    const Track &PoolTrack(int i) const { return m_pool[i]; }

  private:
    std::vector<Track> m_pool;
    std::mt19937 m_rng;
    double m_prevSteer = 0, m_time = 0, m_bestProgress = 0, m_lastGain = 0, m_lastWall = 0;

    // A speed the car can carry here: the tightest corner within braking distance.
    double SafeSpeed(int index) const
    {
      const Track &t = world.track;
      double mu = 0.78 * kGravity, decel = 6.0, limit = 50.0;
      for (double ds = 0; ds < 150; ds += Track::kSpacing) {
        double k = std::fabs(t.At(index + (int)std::round(ds / Track::kSpacing)).curvature);
        double vc = k > 1e-6 ? std::sqrt(mu / k) : 1e9;
        limit = std::min(limit, std::sqrt(vc * vc + 2 * decel * ds));
      }
      return limit;
    }

    void PlaceRandomly()
    {
      std::uniform_real_distribution<double> u(0, 1);
      const Track &t = world.track;
      int index = (int)(u(m_rng) * t.points.size()) % (int)t.points.size();
      const TrackPoint &tp = t.At(index);
      double lateral = (u(m_rng) * 2 - 1) * 3.0;
      double heading = std::atan2(tp.tangent.y, tp.tangent.x) + (u(m_rng) * 2 - 1) * 0.15;
      world.Place(0, tp.pos + tp.normal * lateral, heading);
      double speed = u(m_rng) < 0.2 ? 0.0 : SafeSpeed(index) * (0.2 + 0.7 * u(m_rng));
      if (speed > 0) {
        Vehicle &car = world.cars[0];
        car.SetVelocity(Rotate(Vec2(1, 0), heading) * speed, speed * tp.curvature);
        car.SelectGear();
      }
    }
  };
}

#endif

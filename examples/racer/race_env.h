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

  // Pedals and steering move towards the requested position at a driver's speed
  // (Vehicle::Step still limits the road-wheel rate).
  struct PedalRamp
  {
    double steerRate = 5.0;   // normalized steer units/s (0 -> full lock in 0.2 s)
    double throttleUp = 8.0, throttleDown = 10.0, brakeUp = 8.0, brakeDown = 10.0;   // per second
    Controls out;

    void Reset() { out = Controls(); }

    const Controls &Update(const Controls &target, double dt)
    {
      out.steer = Approach(out.steer, target.steer, steerRate * dt);
      out.throttle = Approach(out.throttle, target.throttle,
                              (target.throttle > out.throttle ? throttleUp : throttleDown) * dt);
      out.brake = Approach(out.brake, target.brake, (target.brake > out.brake ? brakeUp : brakeDown) * dt);
      return out;
    }
  };

  inline SensorConfig AiSensorConfig() { return SensorConfig(); }

  // The far points come last: a model trained on the first 50 values still loads (its missing
  // input weights become 0, so it drives exactly as before), see Td3Agent::Load().
  constexpr int kFarPoints = 3;
  constexpr int kObservationSize = 15 + 16 + 6 + 2 + 4 + 2 + 3 + 2 + 2 * kFarPoints;   // 56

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
    for (int i = 0; i < kFarPoints; i++) {
      Vec2 p = i < (int)sr.far.size() ? sr.far[i] : Vec2(0, 0);
      o(k++) = Clamp(p.x / 300.0, -1.5, 1.5);
      o(k++) = Clamp(p.y / 150.0, -2.0, 2.0);
    }
    return o;
  }

  // ---- environment ----

  struct RaceEnvConfig
  {
    int stage = 1;                 // 1 clean laps, 2 fast laps
    int trackPool = 40;            // random training tracks: seeds trackSeed .. trackSeed + pool - 1
    uint32_t trackSeed = 1;
    double standardShare = 0.25;   // share of episodes on the standard circuit
    double ovalShare = 0.0;        // share of episodes on ovals (the rest is split as above)
    int ovalPool = 8;              // ovals, half of them clockwise, of random sizes:
    double ovalStraightMin = 300, ovalStraightMax = 1200;   // m
    double ovalRadiusMin = 60, ovalRadiusMax = 120;         // m
    double hairpinShare = 0.0;     // share of those ovals with 15..50 m corners (heavy braking)
    double episodeTime = 60;       // s, then truncated (not a terminal state)
    double startSpeedLimit = 50;   // m/s, fastest random start ...
    double startHorizon = 150;     // m, ... that can brake for every corner this far ahead
    bool randomStart = true;       // anywhere on the track at a plausible speed; else the grid
    double hardStarts = 0.0;       // share of random starts at tight corners: arriving fast, or
                                   // stopped beside one; stopped starts then also begin with a
                                   // pedal already down (a stopped policy can otherwise flip
                                   // between throttle and brake for ever, each triggering the other)
    double midDriftStarts = -1.0;  // >= 0: explicit share of random starts mid-drift in tight corners (< 0: legacy 20% of non-hard)
    int lapsToFinish = 0;          // > 0: truncate once this many laps are done (evaluation)

    double progressScale = 0.1;    // reward per metre along the track
    double wallScale = 1e-3;       // penalty per N s of wall impulse
    double grassPenalty = 0.05;    // per decision, all four wheels on grass
    double steerJerk = -1.0;       // < 0: auto (0.004 in stage 1, 0.10 in stage >= 2; quadratic)
    double pedalJerk = -1.0;       // < 0: auto (0.0 in stage 1, 0.08 in stage >= 2; quadratic)
    double straightSteer = -1.0;   // < 0: auto (0.0 in stage 1, 0.04 in stage >= 2; steer^2 on straights)
    double straightYaw = 0.0;      // yaw rate^2 on straights (swaying body), per decision
    double straightMaxCurvature = 0.005;   // 1/m (radius > 200 m treated as straight)
    double straightLookahead = 24.0;       // m that must be straight too, so turning in is free
    double timePenalty = -1.0;     // < 0: auto (0.0 in stage 1, 0.015 in stage >= 2; per decision)
    double slowPenalty = 0.05;     // per decision when speed < 1 m/s (discourages parking)
    double stuckPenalty = 8.0;     // terminal penalty when stuck
    double stuckTime = 4.0;        // s without 2 m of new progress
    double wrongWayTime = 1.5;     // s driving backwards along the track

    // Drift reward (active in stage >= 2 unless driftScale is set explicitly):
    // rewards controlled body slip in corners, scaled by forward progress along the track.
    double driftScale = -1.0;      // < 0: auto (0.0 in stage 1, 0.20 in stage >= 2)
    double driftMinSpeed = 10.0;   // m/s
    double driftMinCurvature = 0.008;   // 1/m (corner radius < 125 m; blocks straight-line weaving)
    double driftSlipMin = 0.15;    // rad (~8.5 deg)
    double driftSlipOptLo = 0.25;  // rad (~14 deg)
    double driftSlipOptHi = 0.60;  // rad (~34 deg)
    double driftSlipMax = 0.85;    // rad (~49 deg, fades to 0 before spin)

    // derived from the stage unless set (> 0)
    double crashImpulse = 0;       // N s of wall impulse within one decision that ends the episode
    double crashPenalty = 0;

    double CrashImpulse() const { return crashImpulse > 0 ? crashImpulse : (stage <= 1 ? 1200.0 : 5000.0); }
    double CrashPenalty() const { return crashPenalty > 0 ? crashPenalty : (stage <= 1 ? 10.0 : 5.0); }
    double DriftScale() const { return driftScale >= 0.0 ? driftScale : (stage >= 2 ? 0.20 : 0.0); }
    double SteerJerk() const { return steerJerk >= 0.0 ? steerJerk : (stage >= 2 ? 0.10 : 0.004); }
    double PedalJerk() const { return pedalJerk >= 0.0 ? pedalJerk : (stage >= 2 ? 0.08 : 0.0); }
    double StraightSteer() const { return straightSteer >= 0.0 ? straightSteer : (stage >= 2 ? 0.04 : 0.0); }
    double TimePenalty() const { return timePenalty >= 0.0 ? timePenalty : (stage >= 2 ? 0.015 : 0.0); }
  };

  // Straight here and for the next straightLookahead metres.
  inline bool OnStraight(const Track &t, int hint, const RaceEnvConfig &cfg)
  {
    const int step = (int)std::round(12.0 / Track::kSpacing);
    const int end = (int)std::round(cfg.straightLookahead / Track::kSpacing);
    for (int d = 0; d <= end; d += step)
      if (std::fabs(t.At(hint + d).curvature) >= cfg.straightMaxCurvature) return false;
    return true;
  }

  // In or approaching (within lookahead metres) a corner tight enough for drift reward.
  inline bool InDriftZone(const Track &t, int hint, const RaceEnvConfig &cfg, double lookahead = 24.0)
  {
    const int step = (int)std::round(6.0 / Track::kSpacing);
    const int end = (int)std::round(lookahead / Track::kSpacing);
    for (int d = 0; d <= end; d += step)
      if (std::fabs(t.At(hint + d).curvature) >= cfg.driftMinCurvature) return true;
    return false;
  }

  // Quality of a controlled corner drift in [0, 1] (0 on straights, grass, low speed, or wrong-way slip).
  inline double DriftQuality(const Vehicle &car, const CarStatus &st, const Track &t, const RaceEnvConfig &cfg)
  {
    if (car.Speed() < cfg.driftMinSpeed) return 0.0;
    for (int w = 0; w < 4; w++)
      if (st.wheelSurface[w] == Surface::Grass) return 0.0;
    double k0 = t.At(st.hint).curvature;
    int ahead = st.hint + (int)std::round(12.0 / Track::kSpacing);
    double k1 = t.At(ahead).curvature;
    double kappa = std::fabs(k1) > std::fabs(k0) ? k1 : k0;
    if (std::fabs(kappa) < cfg.driftMinCurvature) return 0.0;

    double slip = car.BodySlip();
    // Turning left (kappa > 0): tail swings right -> velocity points right of heading -> BodySlip() < 0.
    if (slip * kappa >= 0.0) return 0.0;
    double a = std::fabs(slip);
    if (a <= cfg.driftSlipMin || a >= cfg.driftSlipMax) return 0.0;
    if (a < cfg.driftSlipOptLo) return (a - cfg.driftSlipMin) / (cfg.driftSlipOptLo - cfg.driftSlipMin);
    if (a <= cfg.driftSlipOptHi) return 1.0;
    return (cfg.driftSlipMax - a) / (cfg.driftSlipMax - cfg.driftSlipOptHi);
  }

  // Per-step reward breakdown shared between RaceEnv::Step and the GUI AI monitor.
  inline std::vector<std::pair<std::string, double>> ComputeStepRewardTerms(
      const Vehicle &car, const CarStatus &st, const Track &track, const RaceEnvConfig &cfg,
      double dp, double wallImpulse, double steer, double steerDelta, double pedalDelta)
  {
    int grassWheels = 0;
    for (int w = 0; w < 4; w++) grassWheels += st.wheelSurface[w] == Surface::Grass;
    double progress = cfg.progressScale * dp;
    double drift = cfg.DriftScale() * DriftQuality(car, st, track, cfg) * std::max(0.0, dp);
    double wallTerm = -cfg.wallScale * wallImpulse;
    double grass = -cfg.grassPenalty * grassWheels / 4.0;
    double steerJerk = -cfg.SteerJerk() * steerDelta * steerDelta;
    double pedalJerk = -cfg.PedalJerk() * pedalDelta * pedalDelta;
    bool onStraight = OnStraight(track, st.hint, cfg);
    double straight = onStraight ? -cfg.StraightSteer() * steer * steer : 0.0;
    double sway = onStraight ? -cfg.straightYaw * car.YawRate() * car.YawRate() : 0.0;
    double timeTerm = -cfg.TimePenalty();
    double slow = car.Speed() < 1.0 ? -cfg.slowPenalty : 0.0;
    return {{"progress", progress}, {"drift", drift}, {"wall", wallTerm}, {"grass", grass},
            {"steerJerk", steerJerk}, {"pedalJerk", pedalJerk}, {"straight", straight},
            {"sway", sway}, {"time", timeTerm}, {"slow", slow}};
  }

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
      if (cfg.ovalShare > 0) {
        std::mt19937 rng(cfg.trackSeed);
        std::uniform_real_distribution<double> u(0, 1);
        for (int i = 0; i < std::max(2, cfg.ovalPool); i++) {
          double straight = cfg.ovalStraightMin + (cfg.ovalStraightMax - cfg.ovalStraightMin) * u(rng);
          double radius = cfg.ovalRadiusMin + (cfg.ovalRadiusMax - cfg.ovalRadiusMin) * u(rng);
          if (i < (int)std::round(cfg.hairpinShare * cfg.ovalPool)) radius = 15 + 35 * (radius - cfg.ovalRadiusMin) / std::max(1e-9, cfg.ovalRadiusMax - cfg.ovalRadiusMin);
          m_ovals.push_back(Track::Oval(straight, radius, i % 2 == 1));
        }
      }
      Reset();
    }

    // A new episode on a track from the pool.
    void Reset()
    {
      std::uniform_real_distribution<double> u(0, 1);
      if (!m_ovals.empty() && u(m_rng) < cfg.ovalShare) {
        ResetOn(m_ovals[(size_t)(u(m_rng) * m_ovals.size()) % m_ovals.size()], cfg.randomStart);
        return;
      }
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
      pedals.Reset();
      if (randomStart) PlaceRandomly();
      m_prevSteer = pedals.out.steer;
      m_prevPedal = pedals.out.brake > 0.01 ? -pedals.out.brake : pedals.out.throttle;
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
      std::vector<Controls> controls(world.cars.size());
      for (int i = 0; i < kAiSubsteps; i++) {
        controls[0] = pedals.Update(target, kPhysicsDt);
        world.Step(controls);
        wall += st.wallImpulse;
      }
      world.events.clear();
      m_time += kControlDt;

      StepResult r;
      double dp = st.progress - before;
      double pedal = target.brake > 0.01 ? -target.brake : target.throttle;
      terms = ComputeStepRewardTerms(world.cars[0], st, world.track, cfg, dp, wall,
                                     target.steer, target.steer - m_prevSteer, pedal - m_prevPedal);
      m_prevSteer = target.steer;
      m_prevPedal = pedal;
      double end = 0;

      if (st.progress > m_bestProgress + 2.0) { m_bestProgress = st.progress; m_lastGain = m_time; }
      if (wall > cfg.CrashImpulse()) { r.terminal = true; r.reason = "crash"; end = -cfg.CrashPenalty(); }
      else if (st.wrongWayTime > cfg.wrongWayTime) { r.terminal = true; r.reason = "wrong way"; end = -cfg.CrashPenalty(); }
      else if (m_time - m_lastGain > cfg.stuckTime) { r.terminal = true; r.reason = "stuck"; end = -cfg.stuckPenalty; }
      else if (cfg.lapsToFinish > 0 && st.lap >= cfg.lapsToFinish) { r.truncated = true; r.reason = "finished"; }
      else if (m_time >= cfg.episodeTime) { r.truncated = true; r.reason = "time"; }

      terms.push_back({"end", end});
      r.reward = 0;
      for (const auto &t : terms) r.reward += t.second;
      m_lastWall = wall;
      return r;
    }

    double Time() const { return m_time; }
    double LastWallImpulse() const { return m_lastWall; }
    const Track &PoolTrack(int i) const { return m_pool[i]; }
    const std::vector<Track> &Ovals() const { return m_ovals; }

  private:
    std::vector<Track> m_pool, m_ovals;
    std::mt19937 m_rng;
    double m_prevSteer = 0, m_prevPedal = 0, m_time = 0, m_bestProgress = 0, m_lastGain = 0, m_lastWall = 0;

    // A speed the car can carry here: the tightest corner within braking distance.
    double SafeSpeed(int index) const
    {
      const Track &t = world.track;
      double mu = 0.78 * kGravity, decel = 6.0, limit = cfg.startSpeedLimit;
      for (double ds = 0; ds < cfg.startHorizon; ds += Track::kSpacing) {
        double k = std::fabs(t.At(index + (int)std::round(ds / Track::kSpacing)).curvature);
        double vc = k > 1e-6 ? std::sqrt(mu / k) : 1e9;
        limit = std::min(limit, std::sqrt(vc * vc + 2 * decel * ds));
      }
      return limit;
    }

    // Throttle or brake (never both) and steering already applied.
    void PreloadPedals()
    {
      std::uniform_real_distribution<double> u(0, 1);
      pedals.out.steer = u(m_rng) * 2 - 1;
      (u(m_rng) < 0.5 ? pedals.out.throttle : pedals.out.brake) = u(m_rng);
    }

    // At one of the track's tight corners (radius < 45 m, else its tightest).
    void PlaceAtTightCorner()
    {
      std::uniform_real_distribution<double> u(0, 1);
      const Track &t = world.track;
      int n = (int)t.points.size(), corner = 0;
      for (int i = 0; i < n; i++)
        if (std::fabs(t.At(i).curvature) > std::fabs(t.At(corner).curvature)) corner = i;
      for (int tries = 0; tries < 60; tries++) {
        int cand = (int)(u(m_rng) * n) % n;
        if (std::fabs(t.At(cand).curvature) > 1.0 / 45) { corner = cand; break; }
      }
      if (u(m_rng) < 0.5) {
        // arriving at (about) the fastest speed it can still brake from
        int index = corner - (int)((30 + 80 * u(m_rng)) / Track::kSpacing);
        const TrackPoint &tp = t.At(index);
        double heading = std::atan2(tp.tangent.y, tp.tangent.x) + (u(m_rng) * 2 - 1) * 0.12;
        world.Place(0, tp.pos + tp.normal * ((u(m_rng) * 2 - 1) * 4.0), heading);
        double speed = SafeSpeed(index) * (0.85 + 0.15 * u(m_rng));
        world.cars[0].SetVelocity(Rotate(Vec2(1, 0), heading) * speed, speed * tp.curvature);
        world.cars[0].SelectGear();
      }
      else {
        // stopped or crawling beside it, at an angle
        int index = corner - (int)((40 * u(m_rng) - 10) / Track::kSpacing);
        const TrackPoint &tp = t.At(index);
        double maxLat = std::max(3.0, t.wallOffset - 3.5);
        double heading = std::atan2(tp.tangent.y, tp.tangent.x) + (u(m_rng) * 2 - 1) * 1.0;
        world.Place(0, tp.pos + tp.normal * ((u(m_rng) * 2 - 1) * maxLat), heading);
        double speed = u(m_rng) < 0.6 ? 0.0 : 3.0 * u(m_rng);
        if (speed > 0) {
          world.cars[0].SetVelocity(Rotate(Vec2(1, 0), heading) * speed, 0.0);
          world.cars[0].SelectGear();
        }
        PreloadPedals();
      }
    }

    // Dynamic mid-drift start: in a corner with an initial body slip so the agent learns to catch and hold slides.
    void PlaceMidDrift()
    {
      std::uniform_real_distribution<double> u(0, 1);
      const Track &t = world.track;
      int n = (int)t.points.size(), index = 0;
      for (int i = 0; i < n; i++)
        if (std::fabs(t.At(i).curvature) > std::fabs(t.At(index).curvature)) index = i;
      for (int tries = 0; tries < 60; tries++) {
        int cand = (int)(u(m_rng) * n) % n;
        if (std::fabs(t.At(cand).curvature) >= cfg.driftMinCurvature) { index = cand; break; }
      }
      const TrackPoint &tp = t.At(index);
      double lateral = (u(m_rng) * 2 - 1) * 3.0;
      double velDir = std::atan2(tp.tangent.y, tp.tangent.x);
      double dir = tp.curvature >= 0 ? 1.0 : -1.0;
      double slipMag = 0.25 + 0.30 * u(m_rng);   // 0.25..0.55 rad
      double heading = velDir + dir * slipMag;   // nose pointed into the corner
      double speed = std::min(SafeSpeed(index), 14.0 + 10.0 * u(m_rng));
      world.Place(0, tp.pos + tp.normal * lateral, heading);
      Vehicle &car = world.cars[0];
      double yawRate = Clamp(speed * tp.curvature, -1.5, 1.5);
      car.SetVelocity(Rotate(Vec2(1, 0), velDir) * speed, yawRate);
      car.SelectGear();
    }

    void PlaceRandomly()
    {
      std::uniform_real_distribution<double> u(0, 1);
      const Track &t = world.track;
      int n = (int)t.points.size();
      if (cfg.midDriftStarts >= 0) {
        double r = u(m_rng);
        if (r < cfg.midDriftStarts) {
          PlaceMidDrift();
          return;
        }
        if (r < cfg.midDriftStarts + cfg.hardStarts) {
          PlaceAtTightCorner();
          return;
        }
      }
      else if (cfg.hardStarts > 0 && u(m_rng) < cfg.hardStarts) {
        PlaceAtTightCorner();
        return;
      }
      double mode = u(m_rng);

      if (mode < 0.15) {
        // Recovery start: stopped or crawling, off-centre (including grass), heading skewed 0.4..1.2 rad.
        int index = (int)(u(m_rng) * n) % n;
        const TrackPoint &tp = t.At(index);
        double maxLat = std::max(3.0, t.wallOffset - 3.5);
        double lateral = (u(m_rng) * 2 - 1) * maxLat;
        double skew = (u(m_rng) < 0.5 ? 1.0 : -1.0) * (0.4 + 0.8 * u(m_rng));
        double heading = std::atan2(tp.tangent.y, tp.tangent.x) + skew;
        world.Place(0, tp.pos + tp.normal * lateral, heading);
        double speed = u(m_rng) < 0.6 ? 0.0 : 3.0 * u(m_rng);
        if (speed > 0) {
          Vehicle &car = world.cars[0];
          car.SetVelocity(Rotate(Vec2(1, 0), heading) * speed, 0.0);
          car.SelectGear();
        }
        if (cfg.hardStarts > 0) PreloadPedals();
        return;
      }

      if (cfg.midDriftStarts < 0 && mode < 0.35) {
        PlaceMidDrift();
        return;
      }

      int index = (int)(u(m_rng) * n) % n;
      const TrackPoint &tp = t.At(index);
      double lateral = (u(m_rng) * 2 - 1) * 3.0;
      double heading = std::atan2(tp.tangent.y, tp.tangent.x) + (u(m_rng) * 2 - 1) * 0.15;
      world.Place(0, tp.pos + tp.normal * lateral, heading);
      double speed = u(m_rng) < 0.15 ? 0.0 : SafeSpeed(index) * (0.2 + 0.7 * u(m_rng));
      if (speed > 0) {
        Vehicle &car = world.cars[0];
        car.SetVelocity(Rotate(Vec2(1, 0), heading) * speed, speed * tp.curvature);
        car.SelectGear();
      }
    }
  };
}

#endif

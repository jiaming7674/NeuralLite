#ifndef __RACER_TRAINER_H__
#define __RACER_TRAINER_H__

// TD3 training and evaluation for the racer (header-only, no raylib).
//
// Training a fresh model:
//   1. demonstrations: the scripted BotDriver drives (varied skill, lane and a little action
//      noise); its transitions go into the replay buffer and the actor is fitted to its
//      actions (behaviour cloning),
//   2. critic warm-up: the cloned actor drives with exploration noise while only the
//      critics learn, so they know its values before they start steering it,
//   3. TD3 proper; a greedy evaluation on held-out tracks every evalEvery steps keeps the
//      best checkpoint.
// Stage 2 starts from the stage 1 model, or any model with --from (no demonstrations; the
// critics still get a warm-up because the reward is not the one they were trained on).

#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "../rl/td3.h"
#include "race_env.h"

namespace Racer
{
  struct TrainOptions
  {
    int stage = 1;
    long steps = 200000;
    bool resume = false;
    long seed = -1;            // >= 0: reproducible run, files named <model>_sN
    int hidden = 256;
    double noise = 0.1;
    long demoSteps = 20000;
    long criticWarmup = -1;    // < 0: auto (30000 fresh, 20000 from another model, 0 with --resume)
    int bcEpochs = 30;
    long evalEvery = 10000;
    std::string model;         // path prefix override
    std::string from;          // start from this model instead of the previous stage's

    // reward / track overrides (< 0: the stage's default)
    double ovalShare = 0, driftScale = -1, straightSteer = -1, straightYaw = -1, timePenalty = -1;
    double crashImpulse = -1, crashPenalty = -1;
    double driftMinSpeed = -1, driftMinCurvature = -1;   // RaceEnvConfig drift gates (m/s, 1/m)
    double hardStarts = 0;     // RaceEnvConfig::hardStarts
    double midDriftStarts = -1; // RaceEnvConfig::midDriftStarts
    double fastCorners = 0;    // RaceEnvConfig::fastCorners
    int trackPool = 0;         // > 0: RaceEnvConfig::trackPool (random training tracks 1..N, N <= 1000)
    double hairpinShare = 0;   // RaceEnvConfig::hairpinShare
    double episodeTime = 0;    // s, 0: the stage's default
    double startSpeed = 0;     // m/s, > 0: fastest random start, looking 300 m ahead
    // fine-tuning close to the starting model (Td3Config::anchorWeight), falling linearly
    double anchor = 0, anchorEnd = -1;   // anchorEnd < 0: constant
    double cornerAnchor = 1.0; // anchorScale multiplier inside drift zones (InDriftZone)
    double cornerNoise = -1;   // >= 0: exploration noise std inside drift zones
    std::string driftDemo;     // optional teacher model prefix for corner-drift demonstrations
    long driftDemoSteps = 30000;
    int driftBcEpochs = 0;     // > 0: supervise actor on clean mixed-teacher demos before critic warm-up
    double actorLr = 0, targetNoise = -1;
    int evalCount = 10;        // tracks per evaluation during training
    long evalSeed = 1001;      // first random track of evaluations (standard + evalSeed ..)

    // DriverSpec of the model, where it differs from the starting model's (or the default)
    std::vector<std::pair<std::string, std::string>> driver;   // {"sensors", "onboard"}, ...
    int trainEvery = 1;        // decisions per network update

    // imitation (TrainDagger)
    std::string teacher;       // imitate this model instead of the scripted bot
    // a second teacher that takes over before tight corners (radius < 1 / driftMinCurvature, from
    // cornerLook metres before them) and while the car slides: a drifting model, for example
    std::string cornerTeacher;
    double cornerLook = 110;   // <= 0: the corner teacher drives everywhere
    // > 0: try every teacher choice in the simulator this many seconds ahead before it is taught,
    // with noise on the controls and a limit on the distance from the centre line (SafeTeacher)
    double safety = 0, safetyNoise = 0.1, safetyLateral = 8.0;
    long daggerSteps = 0;      // decisions recorded per round, 0: 750 s of driving
    double botSkill = 1.0;     // of the bot that is imitated
    double smooth = 0, saturation = 0;   // Td3Config::actorSmooth / actorSaturation

    // The starting point is the DriverSpec saved with `prefix` ("": the default one).
    DriverSpec Driver(const std::string &prefix) const
    {
      DriverSpec d = DriverSpec::Load(prefix);
      for (const auto &kv : driver) d.Set(kv.first, kv.second);
      return d;
    }

    void Apply(RaceEnvConfig &c) const
    {
      c.ovalShare = ovalShare;
      c.hardStarts = hardStarts;
      c.midDriftStarts = midDriftStarts;
      c.hairpinShare = hairpinShare;
      c.fastCorners = fastCorners;
      if (trackPool > 0) c.trackPool = std::min(trackPool, 1000);   // 1001.. are for evaluation
      if (episodeTime > 0) c.episodeTime = episodeTime;
      if (startSpeed > 0) { c.startSpeedLimit = startSpeed; c.startHorizon = 300; }
      if (driftScale >= 0) c.driftScale = driftScale;
      if (straightSteer >= 0) c.straightSteer = straightSteer;
      if (straightYaw >= 0) c.straightYaw = straightYaw;
      if (timePenalty >= 0) c.timePenalty = timePenalty;
      if (crashImpulse > 0) c.crashImpulse = crashImpulse;
      if (crashPenalty > 0) c.crashPenalty = crashPenalty;
      if (driftMinSpeed >= 0) c.driftMinSpeed = driftMinSpeed;
      if (driftMinCurvature >= 0) c.driftMinCurvature = driftMinCurvature;
    }
  };

  inline bool ModelFileExists(const std::string &path) { std::ifstream f(path); return (bool)f; }

  // models/racer_c<stage>[_s<seed>], or --model.
  inline std::string RacerModelPrefix(const TrainOptions &o, int stage)
  {
    if (!o.model.empty() && stage == o.stage) return o.model;
    std::string p = "models/racer_c" + std::to_string(stage);
    if (o.seed >= 0) p += "_s" + std::to_string(o.seed);
    return p;
  }

  // The best model available for driving: --model (strict, no silent fallback), else the best of
  // the handed-over ones, stage 2, stage 1, pretrained.
  inline std::string FindRacerModel(const std::string &preferred = "")
  {
    if (!preferred.empty()) return ModelFileExists(preferred + "_actor") ? preferred : "";
    for (const char *p : {"models/racer_d4_a", "models/racer_fast_e", "models/racer_c2", "models/racer_c2_s3", "models/racer_c2_s2", "models/racer_c2_s1",
                          "models/racer_c1", "models/racer_c1_s1", "models/pretrained/racer_c2", "models/pretrained/racer_c1"})
      if (ModelFileExists(std::string(p) + "_actor")) return p;
    return "";
  }

  inline RL::Td3Config RacerTd3Config(int hidden, double noise, const DriverSpec &driver)
  {
    RL::Td3Config cfg;
    cfg.stateSize = driver.ObservationSize();
    cfg.actionSize = kActionSize;
    cfg.hidden = hidden;
    cfg.gamma = std::pow(0.99, driver.Dt() / kRewardDt);   // the same horizon in seconds at any rate
    cfg.actorLearningRate = 3e-4;
    cfg.criticLearningRate = 3e-4;
    cfg.batchSize = 256;
    cfg.bufferCapacity = 500000;
    cfg.warmup = 5000;
    cfg.explorationNoise = noise;
    return cfg;
  }

  // Loads a model for a car wired up as `driver`. False if missing, or trained with other sensors.
  inline bool LoadRacerAgent(RL::Td3Agent &agent, const std::string &prefix, const DriverSpec &driver)
  {
    if (!agent.Load(prefix)) return false;
    int n = agent.LoadedStateSize();
    if (n == driver.ObservationSize() || (!driver.onboard && n == kMapObservation - 2 * kFarPoints)) return true;
    fprintf(stderr, "%s has %d inputs, not made for %s\n", prefix.c_str(), n, driver.Describe().c_str());
    return false;
  }

  // A trained model that drives with its own sensors and scales, whatever the environment's are.
  struct ModelDriver
  {
    DriverSpec spec;
    std::unique_ptr<RL::Td3Agent> agent;

    bool Load(const std::string &prefix, int hidden)
    {
      spec = DriverSpec::Load(prefix);
      RL::Td3Config cfg = RacerTd3Config(hidden, 0.0, spec);
      cfg.bufferCapacity = 1;
      agent = std::make_unique<RL::Td3Agent>(cfg);
      agent->randomWarmup = false;
      return LoadRacerAgent(*agent, prefix, spec);
    }
    // Its decision, as an action of the environment's own driver.
    Neural::RowVec Act(const RaceEnv &env) const
    {
      return ControlsToAction(ActionToControls(agent->Act(env.ObserveAs(spec), false), spec), env.cfg.driver);
    }
  };

  inline RaceEnvConfig StageConfig(int stage, const DriverSpec &driver = DriverSpec());

  // Two teachers and a look into the future: `corner` before and in tight corners and while
  // sliding, `road` elsewhere. With a horizon, each choice is first driven in a copy of the world;
  // if that ends in a wall, a spin or a stop, one teacher alone is tried instead and the choice
  // that lasts longest is taught. Only for training: the student never sees any of this.
  struct SafeTeacher
  {
    enum Choice { Both, RoadOnly, CornerOnly };
    const ModelDriver &road, &corner;
    double look;                 // m before a corner where `corner` takes over, <= 0: everywhere
    int horizon = 0, every = 8;  // decisions looked ahead, and between two such looks
    double noise = 0.1, lateral = 8.0;
    long decisions = 0, changed = 0, unsafe = 0;   // statistics

    SafeTeacher(const ModelDriver &r, const ModelDriver &c, double lookAhead, const RaceEnvConfig &cfg)
      : road(r), corner(c), look(lookAhead), m_sim(SimConfig(cfg)) {}

    void Restart() { m_count = 0; m_choice = Both; }

    Neural::RowVec Act(const RaceEnv &env)
    {
      if (horizon > 0 && m_count++ % every == 0) {
        int best = -1;
        for (Choice c : {Both, RoadOnly, CornerOnly}) {
          int lasts = Lasts(env, c);
          if (lasts > best) { best = lasts; m_choice = c; }
          if (lasts >= horizon) break;
        }
        unsafe += best < horizon;
      }
      decisions++;
      changed += m_choice != Both;
      return Drive(env, m_choice);
    }

  private:
    RaceEnv m_sim;
    std::mt19937 m_rng{5};
    int m_count = 0;
    Choice m_choice = Both;

    static RaceEnvConfig SimConfig(RaceEnvConfig cfg)
    {
      cfg.trackPool = 0;
      cfg.ovalShare = cfg.fastCorners = 0;
      cfg.episodeTime = 1e9;
      return cfg;
    }

    Neural::RowVec Drive(const RaceEnv &env, Choice c) const
    {
      bool turn = c == CornerOnly || (c == Both && (look <= 0 || std::fabs(env.world.cars[0].BodySlip()) > 0.06 ||
                                                    InDriftZone(env.world.track, env.world.status[0].hint, env.cfg, look)));
      return (turn ? corner : road).Act(env);
    }

    // Decisions until it goes wrong (the horizon if it does not).
    int Lasts(const RaceEnv &env, Choice c)
    {
      std::normal_distribution<double> gauss(0, 1);
      m_sim.CopyStateFrom(env);
      const DriverSpec &driver = m_sim.cfg.driver;
      const double v0 = env.world.cars[0].Speed();
      // already further out than allowed: at least not much further
      const double limit = std::max(lateral, std::min(9.4, std::fabs(env.world.status[0].lateral) + 0.3));
      double steer = 0, pedal = 0;   // noise that lasts for some decisions
      for (int i = 0; i < horizon; i++) {
        Neural::RowVec a = Drive(m_sim, c);
        if (noise > 0) {
          steer = 0.9 * steer + 0.436 * noise * gauss(m_rng);
          pedal = 0.9 * pedal + 0.872 * noise * gauss(m_rng);
          Controls q = ActionToControls(a, driver);
          q.steer = Clamp(q.steer + steer, -1, 1);
          double p = Clamp(a(1) + pedal, -1, 1);
          a = ControlsToAction(q, driver);
          a(1) = p;
        }
        RaceEnv::StepResult r = m_sim.Step(a);
        const CarStatus &st = m_sim.world.status[0];
        bool stopped = i * driver.Dt() > 1.0 && v0 > 6 && m_sim.world.cars[0].Speed() < 3;
        if (r.terminal || stopped || std::fabs(st.lateral) > limit || std::fabs(st.headingError) > 1.6) return i;
      }
      return horizon;
    }
  };

  inline RaceEnvConfig StageConfig(int stage, const DriverSpec &driver)
  {
    RaceEnvConfig c;
    c.driver = driver;
    c.stage = stage;
    c.episodeTime = stage <= 1 ? 60 : 90;
    return c;
  }

  // ---- evaluation: grid start, greedy policy, held-out tracks ----

  struct TrackResult
  {
    std::string name;
    bool finished = false;
    double completion = 0;     // laps done (fractional)
    double lapTime = 0;        // best lap (s), 0 if none
    double time = 0;
    double wallImpulse = 0;    // total N s
    double grassShare = 0;     // share of decisions with a wheel on the grass
    double maxSlip = 0;        // rad
    double driftDistance = 0;  // quality-weighted corner drift distance (m)
    double topSpeed = 0;       // m/s
    double minSpeed = 0;       // m/s, slowest after the launch (first 10 s)
    // steering on straights above 15 m/s (sums over `straightSteps` decisions)
    long straightSteps = 0, saturated = 0;                    // saturated: |steer| > 0.95
    double sumSteer = 0, sumYaw = 0, sumSteerChange = 0;      // |steer|, |yaw rate|, |change of steer|
    double fastTime = 0;       // s on straights above 150 km/h, and how often the steering was
    long fastReversals = 0;    // turned back there (shaking): both changes over 0.005
    const char *end = "";
  };

  struct EvalSummary
  {
    std::vector<TrackResult> tracks;
    int finished = 0, crashes = 0;
    double completion = 0, lapTimeSum = 0, wallImpulse = 0, driftDistance = 0;
    double straightSteer = 0, straightYaw = 0, straightChange = 0, saturation = 0;   // means on straights
    double fastReversals = 0;  // per second, straights above 150 km/h

    // Higher is better: finish everything cleanly first, then lap speed, and corner drifting
    // as far as the reward asks for it (driftScale; 0.20 is worth 0.3 points per metre).
    // Weaving on straights costs up to a few hundred points, so it can't win on lap time.
    double Score(int stage, double driftScale = 0.20) const
    {
      double s = 100.0 * completion - 20.0 * crashes - wallImpulse / 1000.0;
      if (stage >= 2) {
        s -= 100.0 * straightSteer + 100.0 * straightYaw;
        // the bonus must stay positive however many tracks there are, or not finishing would win
        if (finished == (int)tracks.size()) s += (std::max(1000.0, 100.0 * tracks.size()) - lapTimeSum) + 1.5 * driftScale * driftDistance;
      }
      return s;
    }
  };

  inline std::vector<std::pair<std::string, Track>> EvalTracks(int count, long firstSeed = 1001)
  {
    std::vector<std::pair<std::string, Track>> t;
    t.push_back({"standard", Track::Standard()});
    for (int i = 0; i < count - 1; i++) {
      uint32_t seed = (uint32_t)(firstSeed + i);   // never in the training pool (seeds 1..40, at most 1..1000)
      t.push_back({"random " + std::to_string(seed), Track::Random(seed)});
    }
    return t;
  }

  // Fixed ovals, reported apart from the list above so its numbers stay comparable.
  inline std::vector<std::pair<std::string, Track>> OvalTracks()
  {
    return {{"oval ccw", Track::Oval(1200, 80, false)}, {"oval cw", Track::Oval(1200, 80, true)}};
  }

  template <class Policy>
  EvalSummary EvaluateRacer(Policy &&policy, const std::vector<std::pair<std::string, Track>> &tracks, int stage, int laps = 1,
                            double driftMinSpeed = -1, double driftMinCurvature = -1, const DriverSpec &driver = DriverSpec())
  {
    EvalSummary sum;
    RaceEnvConfig cfg = StageConfig(stage, driver);
    if (driftMinSpeed >= 0) cfg.driftMinSpeed = driftMinSpeed;
    if (driftMinCurvature >= 0) cfg.driftMinCurvature = driftMinCurvature;
    cfg.randomStart = false;
    cfg.lapsToFinish = laps;
    cfg.trackPool = 0;
    cfg.episodeTime = 240.0 * laps;
    RaceEnv env(cfg);
    for (const auto &nt : tracks) {
      env.ResetOn(nt.second, false);
      TrackResult tr;
      tr.name = nt.first;
      long n = 0, grass = 0;
      double prevProgress = env.world.status[0].progress, prevSteer = 0, prevChange = 0;
      tr.minSpeed = 1e9;
      while (true) {
        Neural::RowVec action = policy(env);
        const double steer = ActionToControls(action, driver).steer, change = steer - prevSteer;
        RaceEnv::StepResult r = env.Step(action);
        const CarStatus &st = env.world.status[0];
        const Vehicle &car = env.world.cars[0];
        n++;
        bool onGrass = false;
        for (int w = 0; w < 4; w++) onGrass |= st.wheelSurface[w] == Surface::Grass;
        grass += onGrass;
        tr.maxSlip = std::max(tr.maxSlip, std::fabs(car.BodySlip()));
        double dp = std::max(0.0, st.progress - prevProgress);
        prevProgress = st.progress;
        tr.driftDistance += DriftQuality(car, st, env.world.track, env.cfg) * dp;
        tr.topSpeed = std::max(tr.topSpeed, car.Speed());
        if (env.Time() > 10) tr.minSpeed = std::min(tr.minSpeed, car.Speed());
        if (car.Speed() > 15 && OnStraight(env.world.track, st.hint, env.cfg)) {
          tr.straightSteps++;
          tr.saturated += std::fabs(steer) > 0.95;
          tr.sumSteer += std::fabs(steer);
          tr.sumYaw += std::fabs(car.YawRate());
          tr.sumSteerChange += std::fabs(change);
          if (car.Speed() > 150 / 3.6) {
            tr.fastTime += driver.Dt();
            tr.fastReversals += change * prevChange < 0 && std::min(std::fabs(change), std::fabs(prevChange)) > 0.005;
          }
        }
        prevSteer = steer;
        prevChange = change;
        if (r.terminal || r.truncated) {
          tr.end = r.reason;
          tr.finished = st.lap >= laps;
          break;
        }
      }
      const CarStatus &st = env.world.status[0];
      tr.completion = std::min((double)laps, std::max(0.0, st.maxProgress / env.world.track.length)) / laps;
      tr.lapTime = st.bestLap;
      tr.time = env.Time();
      tr.wallImpulse = st.wallImpulseTotal;
      tr.grassShare = n ? (double)grass / n : 0;
      sum.tracks.push_back(tr);
      sum.finished += tr.finished;
      sum.crashes += std::string(tr.end) == "crash";
      sum.completion += tr.completion / tracks.size();
      sum.lapTimeSum += tr.lapTime;
      sum.wallImpulse += tr.wallImpulse;
      sum.driftDistance += tr.driftDistance;
    }
    long n = 0, saturated = 0;
    double fastTime = 0;
    for (const TrackResult &tr : sum.tracks) {
      fastTime += tr.fastTime;
      sum.fastReversals += tr.fastReversals;
      n += tr.straightSteps;
      saturated += tr.saturated;
      sum.straightSteer += tr.sumSteer;
      sum.straightYaw += tr.sumYaw;
      sum.straightChange += tr.sumSteerChange;
    }
    double inv = 1.0 / std::max(1L, n);
    sum.straightSteer *= inv;
    sum.straightYaw *= inv;
    sum.straightChange *= inv;
    sum.saturation = saturated * inv;
    sum.fastReversals /= std::max(1.0, fastTime);
    return sum;
  }

  inline EvalSummary EvaluateAgent(RL::Td3Agent &agent, const std::vector<std::pair<std::string, Track>> &tracks, int stage, const DriverSpec &driver, int laps = 1,
                                   double driftMinSpeed = -1, double driftMinCurvature = -1)
  {
    return EvaluateRacer([&](RaceEnv &env) { return agent.Act(env.Observe(), false); }, tracks, stage, laps, driftMinSpeed,
                         driftMinCurvature, driver);
  }

  inline void PrintEval(const EvalSummary &s)
  {
    for (const TrackResult &t : s.tracks) {
      double inv = 1.0 / std::max(1L, t.straightSteps);
      printf("  %-12s %-9s laps %4.2f  best lap %6.1f s  time %6.1f s  wall %7.0f N s  grass %4.1f%%  slip %4.2f rad  drift %5.0f m"
             "  speed %3.0f..%3.0f km/h  straights: steer %.3f yaw %.3f\n",
             t.name.c_str(), t.end, t.completion, t.lapTime, t.time, t.wallImpulse, 100 * t.grassShare, t.maxSlip,
             t.driftDistance, t.minSpeed < 1e8 ? t.minSpeed * 3.6 : 0.0, t.topSpeed * 3.6, t.sumSteer * inv, t.sumYaw * inv);
    }
    printf("  finished %d/%zu, crashes %d, completion %.0f%%, lap-time sum %.1f s, drift %.0f m, wall impulse %.0f N s\n",
           s.finished, s.tracks.size(), s.crashes, 100 * s.completion, s.lapTimeSum, s.driftDistance, s.wallImpulse);
    printf("  on straights: mean |steer| %.3f, |yaw rate| %.3f rad/s, |steer change| %.3f per decision, steer saturated %.0f%%;"
           " above 150 km/h %.2f reversals/s\n",
           s.straightSteer, s.straightYaw, s.straightChange, 100 * s.saturation, s.fastReversals);
  }

  // ---- training ----

  struct EpisodeLog
  {
    std::deque<double> returns, distances;
    double current = 0;
    long episodes = 0, crashes = 0, stuck = 0, wrongWay = 0;

    void End(double distance, const char *reason)
    {
      returns.push_back(current);
      distances.push_back(distance);
      if (returns.size() > 50) { returns.pop_front(); distances.pop_front(); }
      current = 0;
      episodes++;
      std::string r = reason;
      crashes += r == "crash";
      stuck += r == "stuck";
      wrongWay += r == "wrong way";
    }

    static double Mean(const std::deque<double> &d)
    {
      double s = 0;
      for (double v : d) s += v;
      return d.empty() ? 0 : s / d.size();
    }
  };

  // One decision of the given action; stores the transition, resets at the episode's end.
  inline void EnvStep(RaceEnv &env, RL::Td3Agent &agent, const Neural::RowVec &state,
                      const Neural::RowVec &action, EpisodeLog &log, double &startProgress,
                      double anchorScale = 1.0)
  {
    RaceEnv::StepResult r = env.Step(action);
    agent.Remember({state, action, r.reward, env.Observe(), r.terminal, anchorScale});
    log.current += r.reward;
    if (r.terminal || r.truncated) {
      log.End(env.world.status[0].progress - startProgress, r.reason);
      env.Reset();
      startProgress = env.world.status[0].progress;
    }
  }

  // Mixed-teacher corner-drift demonstrations into the replay buffer: `teacher` drives in
  // tight corners (InDriftZone) or while already sliding, `agent` (starting model) drives
  // everywhere else. Crashed / wrong-way episodes are discarded so only clean trajectories
  // enter the replay buffer and optional BC dataset `(states, actions)`.
  inline long CollectDriftDemonstrations(RaceEnv &env, RL::Td3Agent &agent, const ModelDriver &teacher,
                                         long targetSteps, double cornerAnchor, std::mt19937 &rng,
                                         EpisodeLog &log, Neural::Mat &states, Neural::Mat &actions)
  {
    std::normal_distribution<double> cornerNoise(0, 0.05), baseNoise(0, 0.02);
    states.resize(targetSteps, env.cfg.driver.ObservationSize());
    actions.resize(targetSteps, kActionSize);
    struct PendingStep {
      RL::ContinuousExperience exp;
      Neural::RowVec label;
      double driftDist;
      bool usedTeacher;
    };
    std::vector<PendingStep> epBuf;
    epBuf.reserve(600);

    env.Reset();
    double start = env.world.status[0].progress;
    long kept = 0, teacherSteps = 0, keptEps = 0, discardedEps = 0;
    long totalEnvSteps = 0, maxEnvSteps = std::max(targetSteps * 4, 20000L);
    double driftDist = 0;

    while (kept < targetSteps && totalEnvSteps < maxEnvSteps) {
      Neural::RowVec s = env.Observe();
      const CarStatus &st = env.world.status[0];
      const Vehicle &car = env.world.cars[0];
      bool driftZone = InDriftZone(env.world.track, st.hint, env.cfg);
      bool useTeacher = driftZone || std::fabs(car.BodySlip()) > 0.12;
      Neural::RowVec clean = useTeacher ? teacher.Act(env) : agent.Act(s, false);
      Neural::RowVec a = clean;
      auto &n = useTeacher ? cornerNoise : baseNoise;
      for (int i = 0; i < kActionSize; i++) a(i) = Clamp(a(i) + n(rng), -1, 1);

      double prevProg = st.progress;
      RaceEnv::StepResult r = env.Step(a);
      totalEnvSteps++;
      double dp = std::max(0.0, env.world.status[0].progress - prevProg);
      double stepDrift = dp < 20.0 ? DriftQuality(env.world.cars[0], env.world.status[0], env.world.track, env.cfg) * dp : 0.0;
      epBuf.push_back({{s, a, r.reward, env.Observe(), r.terminal, driftZone ? cornerAnchor : 1.0},
                       clean.cwiseMax(-0.97).cwiseMin(0.97), stepDrift, useTeacher});
      log.current += r.reward;

      if (r.terminal || r.truncated) {
        std::string reason = r.reason;
        bool bad = (reason == "crash" || reason == "wrong way" || reason == "stuck");
        log.End(env.world.status[0].progress - start, r.reason);
        if (!bad) {
          keptEps++;
          for (const auto &ps : epBuf) {
            if (kept >= targetSteps) break;
            agent.Remember(ps.exp);
            states.row(kept) = ps.exp.state;
            actions.row(kept) = ps.label;
            driftDist += ps.driftDist;
            teacherSteps += ps.usedTeacher;
            kept++;
          }
        }
        else {
          discardedEps++;
        }
        epBuf.clear();
        env.Reset();
        start = env.world.status[0].progress;
      }
    }
    if (kept < targetSteps) {
      states.conservativeResize(kept, states.cols());
      actions.conservativeResize(kept, kActionSize);
    }
    printf("  drift demo detail: kept %ld clean steps (%ld eps, discarded %ld crashed/bad eps), teacher %ld (%.0f%%), quality-weighted drift %.0f m\n",
           kept, keptEps, discardedEps, teacherSteps, 100.0 * teacherSteps / std::max(1L, kept), driftDist);
    return kept;
  }

  // Bot demonstrations into the buffer; returns the (state, action) pairs for cloning.
  inline void CollectDemonstrations(RaceEnv &env, RL::Td3Agent &agent, long steps, std::mt19937 &rng,
                                    Neural::Mat &states, Neural::Mat &actions, EpisodeLog &log)
  {
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> noise(0, 0.05);
    states.resize(steps, env.cfg.driver.ObservationSize());
    actions.resize(steps, kActionSize);
    BotDriver bot;
    auto newBot = [&]() {
      bot.skill = 0.85 + 0.17 * u(rng);
      bot.lane = (u(rng) * 2 - 1) * 2.0;
    };
    newBot();
    env.Reset();
    double start = env.world.status[0].progress;
    long episodes = log.episodes;
    for (long t = 0; t < steps; t++) {
      Neural::RowVec s = env.Observe();
      Neural::RowVec a = ControlsToAction(bot.Drive(env.world, 0), env.cfg.driver);
      states.row(t) = s;
      actions.row(t) = a.cwiseMax(-0.97).cwiseMin(0.97);
      for (int i = 0; i < kActionSize; i++) a(i) = Clamp(a(i) + noise(rng), -1, 1);
      EnvStep(env, agent, s, a, log, start);
      if (log.episodes != episodes) { episodes = log.episodes; newBot(); }
    }
  }

  inline int TrainRacer(const TrainOptions &o)
  {
    if (o.seed >= 0) Neural::Core::Seed((unsigned)o.seed);
    uint32_t envSeed = o.seed >= 0 ? 1000 + (uint32_t)o.seed : (uint32_t)std::random_device{}();
    std::mt19937 rng(envSeed + 7);
    std::string prefix = RacerModelPrefix(o, o.stage);
    // where to start from
    std::string from;
    if (o.resume) from = prefix;
    else if (!o.from.empty()) from = o.from;
    else if (o.stage >= 2) from = RacerModelPrefix(o, o.stage - 1);
    bool fresh = from.empty();
    const DriverSpec driver = o.Driver(from);
    RaceEnvConfig envCfg = StageConfig(o.stage, driver);
    o.Apply(envCfg);
    RaceEnv env(envCfg, envSeed);
    RL::Td3Config agentCfg = RacerTd3Config(o.hidden, o.noise, driver);
    agentCfg.actorSmooth = o.smooth;
    agentCfg.actorSaturation = o.saturation;
    agentCfg.anchorWeight = o.anchor;
    if (o.actorLr > 0) agentCfg.actorLearningRate = o.actorLr;
    if (o.targetNoise >= 0) { agentCfg.targetNoise = o.targetNoise; agentCfg.targetNoiseClip = 2.5 * o.targetNoise; }
    RL::Td3Agent agent(agentCfg);
    auto evalTracks = EvalTracks(o.evalCount, o.evalSeed);
    if (o.ovalShare > 0)
      for (auto &t : OvalTracks()) evalTracks.push_back(t);
    EpisodeLog log;
    auto start = std::chrono::steady_clock::now();
    auto minutes = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60; };

    if (!fresh) {
      if (!LoadRacerAgent(agent, from, driver)) {
        fprintf(stderr, "cannot load %s_actor\n", from.c_str());
        return 1;
      }
      printf("starting from %s\n", from.c_str());
      agent.randomWarmup = false;
    }

    printf("racer TD3, stage %d: %ld steps, obs %d, actions %d, hidden %d, noise %.2f -> %s_*\n", o.stage, o.steps,
           driver.ObservationSize(), kActionSize, o.hidden, o.noise, prefix.c_str());
    printf("  driver: %s; one update per %d decision(s)\n", driver.Describe().c_str(), std::max(1, o.trainEvery));

    printf("  rewards: drift %.3f, straight steer %.3f, straight yaw %.3f, time %.3f, crash at %.0f N s costs %.1f;"
           " ovals %.0f%%, hard starts %.0f%%; actor smooth %.3f, saturation %.4f\n",
           envCfg.DriftScale(), envCfg.StraightSteer(), envCfg.straightYaw, envCfg.TimePenalty(), envCfg.CrashImpulse(),
           envCfg.CrashPenalty(), 100 * envCfg.ovalShare, 100 * envCfg.hardStarts, o.smooth, o.saturation);
    printf("  %d random training tracks, fast approaches to tight corners %.0f%% (%d such corners); evaluated on random %ld..\n",
           envCfg.trackPool, 100 * envCfg.fastCorners, env.FastCornerCount(), o.evalSeed);
    if (o.anchor > 0) {
      agent.SetAnchor();
      printf("  anchored to the starting actor: weight %.2f -> %.2f (corner scale %.2f)\n", o.anchor,
             o.anchorEnd >= 0 ? o.anchorEnd : o.anchor, o.cornerAnchor);
    }
    printf("  episodes %.0f s, actor lr %.1e, target noise %.2f, hairpin ovals %.0f%%, starts up to %.0f m/s", envCfg.episodeTime,
           agentCfg.actorLearningRate, agentCfg.targetNoise, 100 * envCfg.hairpinShare, envCfg.startSpeedLimit);
    if (envCfg.midDriftStarts >= 0) printf(", mid-drift starts %.0f%%", 100 * envCfg.midDriftStarts);
    if (o.cornerNoise >= 0) printf(", corner noise %.2f", o.cornerNoise);
    printf("\n");
    if (!fresh) {
      EvalSummary ev = EvaluateAgent(agent, evalTracks, o.stage, driver, 1, o.driftMinSpeed, o.driftMinCurvature);
      printf("start: fin %d/%zu crash %d laps %.1f s drift %.0f m wall %.0f | score %.1f\n", ev.finished, ev.tracks.size(), ev.crashes,
             ev.lapTimeSum, ev.driftDistance, ev.wallImpulse, ev.Score(o.stage, envCfg.DriftScale()));
    }
    fflush(stdout);

    if (!fresh && !o.driftDemo.empty() && o.driftDemoSteps > 0) {
      ModelDriver teacher;
      if (!teacher.Load(o.driftDemo, o.hidden)) {
        fprintf(stderr, "cannot load drift demo teacher %s_actor\n", o.driftDemo.c_str());
        return 1;
      }
      printf("collecting %ld clean mixed corner-drift demo steps from %s...\n", o.driftDemoSteps, o.driftDemo.c_str());
      Neural::Mat demoS, demoA;
      long kept = CollectDriftDemonstrations(env, agent, teacher, o.driftDemoSteps, o.cornerAnchor, rng, log, demoS, demoA);
      printf("drift demos done: %ld clean steps  [%.1f min]\n", kept, minutes());
      if (o.driftBcEpochs > 0 && kept > 0) {
        double bcLoss = agent.PretrainActor(demoS, demoA, o.driftBcEpochs, 5e-4);
        printf("drift BC pretrain: %d epochs, mse %.4f  [%.1f min]\n", o.driftBcEpochs, bcLoss, minutes());
        EvalSummary bcEv = EvaluateAgent(agent, evalTracks, o.stage, driver, 1, o.driftMinSpeed, o.driftMinCurvature);
        printf("after drift BC: fin %d/%zu crash %d compl %3.0f%% laps %.1f s drift %.0f m wall %.0f steer %.3f dSteer %.3f yaw %.3f sat %.0f%% | score %.1f\n",
               bcEv.finished, bcEv.tracks.size(), bcEv.crashes, 100 * bcEv.completion, bcEv.lapTimeSum,
               bcEv.driftDistance, bcEv.wallImpulse, bcEv.straightSteer, bcEv.straightChange,
               bcEv.straightYaw, 100 * bcEv.saturation, bcEv.Score(o.stage, envCfg.DriftScale()));
        EvalSummary bcOvals = EvaluateAgent(agent, OvalTracks(), o.stage, driver, 1, o.driftMinSpeed, o.driftMinCurvature);
        printf("after drift BC (ovals): fin %d/%zu laps %.1f s wall %.0f steer %.3f dSteer %.3f yaw %.3f sat %.0f%%\n",
               bcOvals.finished, bcOvals.tracks.size(), bcOvals.lapTimeSum, bcOvals.wallImpulse,
               bcOvals.straightSteer, bcOvals.straightChange, bcOvals.straightYaw, 100 * bcOvals.saturation);
      }
      fflush(stdout);
    }

    if (fresh && o.demoSteps > 0) {
      Neural::Mat S, A;
      CollectDemonstrations(env, agent, o.demoSteps, rng, S, A, log);
      printf("demonstrations: %ld steps, %ld episodes (%ld crashes), mean distance %.0f m  [%.1f min]\n", o.demoSteps,
             log.episodes, log.crashes, EpisodeLog::Mean(log.distances), minutes());
      double loss = agent.PretrainActor(S, A, o.bcEpochs, 1e-3);
      printf("behaviour cloning: %d epochs, mse %.4f  [%.1f min]\n", o.bcEpochs, loss, minutes());
      EvalSummary ev = EvaluateAgent(agent, evalTracks, o.stage, driver);
      printf("cloned policy:\n");
      PrintEval(ev);
      agent.randomWarmup = false;
      fflush(stdout);
    }

    double best = -1e18;
    double startProgress = env.world.status[0].progress;
    env.Reset();
    startProgress = env.world.status[0].progress;
    long warm = o.criticWarmup >= 0 ? o.criticWarmup : fresh ? 30000 : o.resume ? 0 : 20000;
    if (warm > 0) agent.actorUpdates = false;
    for (long t = 1; t <= o.steps + warm; t++) {
      if (t == warm + 1 && warm > 0) {
        agent.actorUpdates = true;
        printf("critic warm-up done (%ld steps)  [%.1f min]\n", warm, minutes());
        fflush(stdout);
      }
      if (o.anchor > 0 && o.anchorEnd >= 0) {
        double f = Clamp((double)(t - warm) / std::max(1L, o.steps), 0, 1);
        agent.SetAnchorWeight(o.anchor + (o.anchorEnd - o.anchor) * f);
      }
      Neural::RowVec s = env.Observe();
      bool driftZone = InDriftZone(env.world.track, env.world.status[0].hint, env.cfg);
      Neural::RowVec act;
      if (driftZone && o.cornerNoise >= 0) {
        act = agent.Act(s, false);
        std::normal_distribution<double> cn(0.0, o.cornerNoise);
        for (int i = 0; i < kActionSize; i++) act(i) = Clamp(act(i) + cn(rng), -1, 1);
      }
      else {
        act = agent.Act(s, true);
      }
      EnvStep(env, agent, s, act, log, startProgress, driftZone ? o.cornerAnchor : 1.0);
      if (t % std::max(1, o.trainEvery) == 0) agent.Train();

      if (t > warm && (t - warm) % o.evalEvery == 0) {
        EvalSummary ev = EvaluateAgent(agent, evalTracks, o.stage, driver, 1, o.driftMinSpeed, o.driftMinCurvature);
        double score = ev.Score(o.stage, envCfg.DriftScale());
        bool improved = score > best;
        if (improved) { best = score; agent.Save(prefix); driver.Save(prefix); }
        printf("step %7ld | %5.1f min | ep %5ld (crash %ld stuck %ld wrong %ld) | last-50 return %7.1f dist %6.0f m"
               " | eval fin %d/%zu crash %d compl %3.0f%% laps %6.1f s drift %5.0f m wall %6.0f steer %.3f dSteer %.3f yaw %.3f sat %2.0f%% | score %7.1f%s\n",
               t - warm, minutes(), log.episodes, log.crashes, log.stuck, log.wrongWay, EpisodeLog::Mean(log.returns),
               EpisodeLog::Mean(log.distances), ev.finished, ev.tracks.size(), ev.crashes, 100 * ev.completion,
               ev.lapTimeSum, ev.driftDistance, ev.wallImpulse, ev.straightSteer, ev.straightChange, ev.straightYaw,
               100 * ev.saturation, score, improved ? " *" : "");
        fflush(stdout);
      }
    }
    if (best == -1e18) { agent.Save(prefix); driver.Save(prefix); }
    printf("saved best checkpoint to %s_*  [%.1f min]\n", prefix.c_str(), minutes());

    RL::Td3Agent trained(RacerTd3Config(o.hidden, o.noise, driver));
    trained.Load(prefix);
    printf("best checkpoint, 2 laps on 10 held-out tracks:\n");
    PrintEval(EvaluateAgent(trained, EvalTracks(10), o.stage, driver, 2, o.driftMinSpeed, o.driftMinCurvature));
    printf("ovals:\n");
    PrintEval(EvaluateAgent(trained, OvalTracks(), o.stage, driver, 2, o.driftMinSpeed, o.driftMinCurvature));
    return 0;
  }

  // Imitation of the scripted bot or, with --teacher, of a trained model, which keeps its own
  // sensors: a model that only sees what the car can measure can thus learn from one that knows
  // the track. (DAgger, Ross et al. 2011): the network drives, the bot says
  // what it would have done in every state the network gets itself into, and the network is
  // fitted to everything recorded so far. Unlike plain behaviour cloning it sees its own
  // mistakes. Only the actor is trained; the critics need a warm-up before TD3.
  inline int TrainDagger(const TrainOptions &o, int rounds)
  {
    if (o.seed >= 0) Neural::Core::Seed((unsigned)o.seed);
    uint32_t envSeed = o.seed >= 0 ? 1000 + (uint32_t)o.seed : (uint32_t)std::random_device{}();
    std::mt19937 rng(envSeed + 7);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> gauss(0, 1);
    TrainOptions opt = o;
    if (opt.ovalShare <= 0) opt.ovalShare = 0.2;
    if (opt.hardStarts <= 0) opt.hardStarts = 0.2;
    const DriverSpec driver = o.Driver(o.from);
    const long perRound = o.daggerSteps > 0 ? o.daggerSteps : std::lround(750 / driver.Dt());
    RaceEnvConfig cfg = StageConfig(2, driver);
    opt.Apply(cfg);
    cfg.episodeTime = 25;      // short: many different starts
    if (o.crashImpulse <= 0) cfg.crashImpulse = 1200;
    RaceEnv env(cfg, envSeed);
    RL::Td3Config agentCfg = RacerTd3Config(o.hidden, 0.0, driver);
    agentCfg.bufferCapacity = 1;   // not used here
    RL::Td3Agent agent(agentCfg);
    agent.randomWarmup = false;
    std::string prefix = !o.model.empty() ? o.model : "models/racer_base" + (o.seed >= 0 ? "_s" + std::to_string(o.seed) : std::string());
    if (!o.from.empty() && !LoadRacerAgent(agent, o.from, driver)) {
      fprintf(stderr, "cannot load %s_actor\n", o.from.c_str());
      return 1;
    }
    ModelDriver teacher;
    if (!o.teacher.empty() && !teacher.Load(o.teacher, o.hidden)) {
      fprintf(stderr, "cannot load teacher %s_actor\n", o.teacher.c_str());
      return 1;
    }
    ModelDriver cornerTeacher;
    if (!o.cornerTeacher.empty() && (!teacher.agent || !cornerTeacher.Load(o.cornerTeacher, o.hidden))) {
      fprintf(stderr, "cannot load corner teacher %s_actor (it also needs --teacher)\n", o.cornerTeacher.c_str());
      return 1;
    }
    SafeTeacher mixed(teacher, cornerTeacher, o.cornerLook, cfg);
    mixed.horizon = (int)std::lround(o.safety / driver.Dt());
    mixed.noise = o.safetyNoise;
    mixed.lateral = o.safetyLateral;
    BotDriver expert;
    expert.skill = o.botSkill;
    expert.yawDamping = 0.2;   // with these it recovers from every random start (stock: ~8% of
    expert.calmSpeed = 30;     // the moving ones end in a crash), at the same lap times
    auto evalTracks = EvalTracks(o.evalCount, o.evalSeed);
    for (auto &t : OvalTracks()) evalTracks.push_back(t);
    // clean laps count alone, unless a corner teacher is there to be imitated for its drifts
    const double scoreDrift = cornerTeacher.agent ? cfg.DriftScale() : 0.0;
    auto start = std::chrono::steady_clock::now();
    auto minutes = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60; };
    printf("racer DAgger: %d rounds of %ld decisions, obs %d, hidden %d, teacher %s, ovals %.0f%%, hard starts %.0f%% -> %s_*\n  driver: %s\n",
           rounds, perRound, driver.ObservationSize(), o.hidden, o.teacher.empty() ? "bot" : o.teacher.c_str(),
           100 * cfg.ovalShare, 100 * cfg.hardStarts, prefix.c_str(), driver.Describe().c_str());
    if (cornerTeacher.agent)
      printf("  corner teacher %s: from %.0f m before corners of radius < %.0f m; tried %.1f s ahead with noise %.2f, within %.1f m\n",
             o.cornerTeacher.c_str(), o.cornerLook, 1 / cfg.driftMinCurvature, o.safety, o.safetyNoise, o.safetyLateral);

    Neural::Mat S((long)rounds * perRound, driver.ObservationSize()), A((long)rounds * perRound, kActionSize);
    long n = 0;
    double best = -1e18;
    for (int round = 0; round < rounds; round++) {
      // the bot drives whole episodes at first, the network soon takes over
      double botShare = round == 0 ? 1.0 : std::pow(0.5, round);
      long episodes = 0, crashes = 0, stuck = 0;
      bool botDrives = true;
      double noise = 0;
      auto reset = [&]() {
        env.Reset();
        mixed.Restart();
        botDrives = u(rng) < botShare;
        noise = u(rng) < 0.5 ? 0.0 : 0.15 * u(rng);   // leave the usual line now and then
      };
      reset();
      for (long t = 0; t < perRound; t++, n++) {
        Neural::RowVec s = env.Observe();
        Neural::RowVec label = cornerTeacher.agent ? mixed.Act(env) : teacher.agent ? teacher.Act(env) : ControlsToAction(expert.Drive(env.world, 0), driver);
        S.row(n) = s;
        A.row(n) = label.cwiseMax(-0.98).cwiseMin(0.98);
        Neural::RowVec a = botDrives ? label : agent.Act(s, false);
        // on the controls, so it disturbs the car equally whatever the steering scale
        if (noise > 0) {
          Controls c = ActionToControls(a, driver);
          c.steer = Clamp(c.steer + noise * gauss(rng), -1, 1);
          double pedal = a(1) + noise * gauss(rng);
          a = ControlsToAction(c, driver);
          a(1) = Clamp(pedal, -1, 1);
        }
        RaceEnv::StepResult r = env.Step(a);
        if (r.terminal || r.truncated) {
          episodes++;
          crashes += std::string(r.reason) == "crash";
          stuck += std::string(r.reason) == "stuck";
          reset();
        }
      }
      // about the same number of updates every round, with a falling learning rate
      double f = rounds > 1 ? (double)round / (rounds - 1) : 1.0;
      double lr = (o.from.empty() ? 1e-3 : 3e-4) * std::pow(o.from.empty() ? 0.05 : 0.1, f);
      int epochs = std::max(2, (int)std::round(10.0 * perRound / std::max(1L, n) + 2.0));
      double loss = agent.PretrainActor(S.topRows(n), A.topRows(n), epochs, lr);
      EvalSummary ev = EvaluateAgent(agent, evalTracks, 2, driver, 1, o.driftMinSpeed, o.driftMinCurvature);
      double score = ev.Score(2, scoreDrift);
      bool improved = score > best;
      if (improved) { best = score; agent.Save(prefix); driver.Save(prefix); }
      printf("round %2d | %5.1f min | data %7ld ep %4ld (crash %ld stuck %ld) mse %.4f | eval fin %d/%zu crash %d compl %3.0f%% laps %6.1f s"
             " drift %5.0f m wall %6.0f steer %.3f yaw %.3f sat %2.0f%% rev %.2f/s | score %7.1f%s\n",
             round, minutes(), n, episodes, crashes, stuck, loss, ev.finished, ev.tracks.size(), ev.crashes, 100 * ev.completion,
             ev.lapTimeSum, ev.driftDistance, ev.wallImpulse, ev.straightSteer, ev.straightYaw, 100 * ev.saturation, ev.fastReversals, score, improved ? " *" : "");
      if (mixed.horizon > 0)
        printf("          teacher: other choice %.1f%% of the time, no safe one at %.1f%% of the looks\n", 100.0 * mixed.changed / std::max(1L, mixed.decisions),
               100.0 * mixed.unsafe * mixed.every / std::max(1L, mixed.decisions));
      fflush(stdout);
    }
    RL::Td3Agent trained(agentCfg);
    trained.Load(prefix);
    printf("best checkpoint %s_*, 2 laps on 30 held-out tracks:\n", prefix.c_str());
    PrintEval(EvaluateAgent(trained, EvalTracks(30), 2, driver, 2, o.driftMinSpeed, o.driftMinCurvature));
    printf("ovals:\n");
    PrintEval(EvaluateAgent(trained, OvalTracks(), 2, driver, 2));
    return 0;
  }

  inline int EvalRacer(const TrainOptions &o, int count, int laps)
  {
    std::string prefix = o.model.empty() ? FindRacerModel() : o.model;
    const DriverSpec driver = o.Driver(prefix);
    RL::Td3Agent agent(RacerTd3Config(o.hidden, o.noise, driver));
    if (prefix.empty() || !LoadRacerAgent(agent, prefix, driver)) {
      fprintf(stderr, "no racer model found (train one with --train N)\n");
      return 1;
    }
    printf("%s (%s), %d laps on %d tracks (standard + held-out random):\n", prefix.c_str(), driver.Describe().c_str(), laps, count);
    EvalSummary ev = EvaluateAgent(agent, EvalTracks(count, o.evalSeed), o.stage, driver, laps, o.driftMinSpeed, o.driftMinCurvature);
    PrintEval(ev);
    printf("ovals:\n");
    PrintEval(EvaluateAgent(agent, OvalTracks(), o.stage, driver, laps, o.driftMinSpeed, o.driftMinCurvature));
    return 0;
  }

  // The scripted bot through the same environment (baseline for lap times).
  inline void EvalBot(int count, int laps)
  {
    BotDriver bot;
    printf("scripted bot, %d laps on %d tracks, 20 Hz decisions, no assists:\n", laps, count);
    auto drive = [&](RaceEnv &env) { return ControlsToAction(bot.Drive(env.world, 0), env.cfg.driver); };
    PrintEval(EvaluateRacer(drive, EvalTracks(count), 2, laps));
    printf("ovals:\n");
    PrintEval(EvaluateRacer(drive, OvalTracks(), 2, laps));
  }
}

#endif

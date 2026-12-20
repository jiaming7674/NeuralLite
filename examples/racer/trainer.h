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
// Stage 2 starts from the stage 1 model (no demonstrations).

#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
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
    long criticWarmup = 30000;
    int bcEpochs = 30;
    long evalEvery = 10000;
    std::string model;         // path prefix override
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

  // The best model available for driving: --model, then stage 2, stage 1, pretrained.
  inline std::string FindRacerModel(const std::string &preferred = "")
  {
    std::vector<std::string> candidates;
    if (!preferred.empty()) candidates.push_back(preferred);
    for (const char *p : {"models/racer_c2", "models/racer_c2_s3", "models/racer_c2_s2", "models/racer_c2_s1",
                          "models/racer_c1", "models/racer_c1_s1", "models/pretrained/racer_c2", "models/pretrained/racer_c1"})
      candidates.push_back(p);
    for (const std::string &p : candidates)
      if (ModelFileExists(p + "_actor")) return p;
    return "";
  }

  inline RL::Td3Config RacerTd3Config(int hidden, double noise)
  {
    RL::Td3Config cfg;
    cfg.stateSize = kObservationSize;
    cfg.actionSize = kActionSize;
    cfg.hidden = hidden;
    cfg.gamma = 0.99;
    cfg.actorLearningRate = 3e-4;
    cfg.criticLearningRate = 3e-4;
    cfg.batchSize = 256;
    cfg.bufferCapacity = 500000;
    cfg.warmup = 5000;
    cfg.explorationNoise = noise;
    return cfg;
  }

  inline RaceEnvConfig StageConfig(int stage)
  {
    RaceEnvConfig c;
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
    const char *end = "";
  };

  struct EvalSummary
  {
    std::vector<TrackResult> tracks;
    int finished = 0, crashes = 0;
    double completion = 0, lapTimeSum = 0, wallImpulse = 0, driftDistance = 0;

    // Higher is better: finish everything cleanly first, then balance lap speed and corner drifting.
    double Score(int stage) const
    {
      double s = 100.0 * completion - 20.0 * crashes - wallImpulse / 1000.0;
      if (stage >= 2 && finished == (int)tracks.size()) s += (1000.0 - lapTimeSum) + 0.3 * driftDistance;
      return s;
    }
  };

  inline std::vector<std::pair<std::string, Track>> EvalTracks(int count)
  {
    std::vector<std::pair<std::string, Track>> t;
    t.push_back({"standard", Track::Standard()});
    for (int i = 0; i < count - 1; i++) {
      uint32_t seed = 1001 + (uint32_t)i;   // never in the training pool (seeds 1..40)
      t.push_back({"random " + std::to_string(seed), Track::Random(seed)});
    }
    return t;
  }

  template <class Policy>
  EvalSummary EvaluateRacer(Policy &&policy, const std::vector<std::pair<std::string, Track>> &tracks, int stage, int laps = 1)
  {
    EvalSummary sum;
    RaceEnvConfig cfg = StageConfig(stage);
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
      double prevProgress = env.world.status[0].progress;
      while (true) {
        RaceEnv::StepResult r = env.Step(policy(env));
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
    return sum;
  }

  inline EvalSummary EvaluateAgent(RL::Td3Agent &agent, const std::vector<std::pair<std::string, Track>> &tracks, int stage, int laps = 1)
  {
    return EvaluateRacer([&](RaceEnv &env) { return agent.Act(env.Observe(), false); }, tracks, stage, laps);
  }

  inline void PrintEval(const EvalSummary &s)
  {
    for (const TrackResult &t : s.tracks) {
      printf("  %-12s %-9s laps %4.2f  best lap %6.1f s  time %6.1f s  wall %7.0f N s  grass %4.1f%%  slip %4.2f rad  drift %5.0f m  top %5.1f km/h\n",
             t.name.c_str(), t.end, t.completion, t.lapTime, t.time, t.wallImpulse, 100 * t.grassShare, t.maxSlip,
             t.driftDistance, t.topSpeed * 3.6);
    }
    printf("  finished %d/%zu, crashes %d, completion %.0f%%, lap-time sum %.1f s, drift %.0f m, wall impulse %.0f N s\n",
           s.finished, s.tracks.size(), s.crashes, 100 * s.completion, s.lapTimeSum, s.driftDistance, s.wallImpulse);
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
  inline void EnvStep(RaceEnv &env, RL::Td3Agent &agent, const Eigen::RowVectorXd &state,
                      const Eigen::RowVectorXd &action, EpisodeLog &log, double &startProgress)
  {
    RaceEnv::StepResult r = env.Step(action);
    agent.Remember({state, action, r.reward, env.Observe(), r.terminal});
    log.current += r.reward;
    if (r.terminal || r.truncated) {
      log.End(env.world.status[0].progress - startProgress, r.reason);
      env.Reset();
      startProgress = env.world.status[0].progress;
    }
  }

  // Bot demonstrations into the buffer; returns the (state, action) pairs for cloning.
  inline void CollectDemonstrations(RaceEnv &env, RL::Td3Agent &agent, long steps, std::mt19937 &rng,
                                    Eigen::MatrixXd &states, Eigen::MatrixXd &actions, EpisodeLog &log)
  {
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> noise(0, 0.05);
    states.resize(steps, kObservationSize);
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
      Eigen::RowVectorXd s = env.Observe();
      Eigen::RowVectorXd a = ControlsToAction(bot.Drive(env.world, 0));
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
    RaceEnv env(StageConfig(o.stage), envSeed);
    RL::Td3Agent agent(RacerTd3Config(o.hidden, o.noise));
    std::string prefix = RacerModelPrefix(o, o.stage);
    auto evalTracks = EvalTracks(10);
    EpisodeLog log;
    auto start = std::chrono::steady_clock::now();
    auto minutes = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60; };

    // where to start from
    std::string from;
    if (o.resume) from = prefix;
    else if (o.stage >= 2) from = RacerModelPrefix(o, o.stage - 1);
    bool fresh = from.empty();
    if (!fresh) {
      if (!agent.Load(from)) {
        fprintf(stderr, "cannot load %s_actor\n", from.c_str());
        return 1;
      }
      printf("starting from %s\n", from.c_str());
      agent.randomWarmup = false;
    }

    printf("racer TD3, stage %d: %ld steps, obs %d, actions %d, hidden %d, noise %.2f -> %s_*\n", o.stage, o.steps,
           kObservationSize, kActionSize, o.hidden, o.noise, prefix.c_str());

    if (fresh && o.demoSteps > 0) {
      Eigen::MatrixXd S, A;
      CollectDemonstrations(env, agent, o.demoSteps, rng, S, A, log);
      printf("demonstrations: %ld steps, %ld episodes (%ld crashes), mean distance %.0f m  [%.1f min]\n", o.demoSteps,
             log.episodes, log.crashes, EpisodeLog::Mean(log.distances), minutes());
      double loss = agent.PretrainActor(S, A, o.bcEpochs, 1e-3);
      printf("behaviour cloning: %d epochs, mse %.4f  [%.1f min]\n", o.bcEpochs, loss, minutes());
      EvalSummary ev = EvaluateAgent(agent, evalTracks, o.stage);
      printf("cloned policy:\n");
      PrintEval(ev);
      agent.randomWarmup = false;
      fflush(stdout);
    }

    double best = -1e18;
    double startProgress = env.world.status[0].progress;
    env.Reset();
    startProgress = env.world.status[0].progress;
    long warm = fresh ? o.criticWarmup : 0;
    if (warm > 0) agent.actorUpdates = false;
    for (long t = 1; t <= o.steps + warm; t++) {
      if (t == warm + 1 && warm > 0) {
        agent.actorUpdates = true;
        printf("critic warm-up done (%ld steps)  [%.1f min]\n", warm, minutes());
      }
      Eigen::RowVectorXd s = env.Observe();
      EnvStep(env, agent, s, agent.Act(s, true), log, startProgress);
      agent.Train();

      if (t > warm && (t - warm) % o.evalEvery == 0) {
        EvalSummary ev = EvaluateAgent(agent, evalTracks, o.stage);
        double score = ev.Score(o.stage);
        bool improved = score > best;
        if (improved) { best = score; agent.Save(prefix); }
        printf("step %7ld | %5.1f min | ep %5ld (crash %ld stuck %ld wrong %ld) | last-50 return %7.1f dist %6.0f m"
               " | eval fin %d/%zu crash %d compl %3.0f%% laps %6.1f s drift %5.0f m wall %6.0f | score %7.1f%s\n",
               t - warm, minutes(), log.episodes, log.crashes, log.stuck, log.wrongWay, EpisodeLog::Mean(log.returns),
               EpisodeLog::Mean(log.distances), ev.finished, ev.tracks.size(), ev.crashes, 100 * ev.completion,
               ev.lapTimeSum, ev.driftDistance, ev.wallImpulse, score, improved ? " *" : "");
        fflush(stdout);
      }
    }
    if (best == -1e18) agent.Save(prefix);
    printf("saved best checkpoint to %s_*  [%.1f min]\n", prefix.c_str(), minutes());

    RL::Td3Agent trained(RacerTd3Config(o.hidden, o.noise));
    trained.Load(prefix);
    printf("best checkpoint, 2 laps on 10 held-out tracks:\n");
    PrintEval(EvaluateAgent(trained, EvalTracks(10), o.stage, 2));
    return 0;
  }

  inline int EvalRacer(const TrainOptions &o, int count, int laps)
  {
    std::string prefix = o.model.empty() ? FindRacerModel() : o.model;
    RL::Td3Agent agent(RacerTd3Config(o.hidden, o.noise));
    if (prefix.empty() || !agent.Load(prefix)) {
      fprintf(stderr, "no racer model found (train one with --train N)\n");
      return 1;
    }
    printf("%s, %d laps on %d tracks (standard + held-out random):\n", prefix.c_str(), laps, count);
    EvalSummary ev = EvaluateAgent(agent, EvalTracks(count), o.stage, laps);
    PrintEval(ev);
    return 0;
  }

  // The scripted bot through the same environment (baseline for lap times).
  inline void EvalBot(int count, int laps)
  {
    BotDriver bot;
    printf("scripted bot, %d laps on %d tracks, 20 Hz decisions, no assists:\n", laps, count);
    PrintEval(EvaluateRacer([&](RaceEnv &env) { return ControlsToAction(bot.Drive(env.world, 0)); },
                            EvalTracks(count), 2, laps));
  }
}

#endif

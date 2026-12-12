#include <raylib.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include "network.h"
#include "core.h"
#include "rl/td3.h"
#include "walker/walker_env.h"

using namespace Neural;

// 2D legged locomotion with TD3: a humanoid (head, torso, two arms, two legs) or a
// one-legged hopper.
// Usage (add --hopper to any mode for the one-legged version):
//   run                    GUI: plays the saved model if present, otherwise learns live
//                          (hold F to fast-forward learning, R to reset the episode)
//   run --train N          headless: train N steps, keep the best greedy checkpoint
//   run --train N --resume continue from the saved model (replay buffer starts empty)
//   run --eval N           headless: evaluate the saved model over N episodes
//   run --check            physics sanity checks
// Add --stairs H (metres, e.g. 0.15) and/or --slopes D (degrees, e.g. 12) to any mode for
// random stairs and ramps; without them the ground is flat. The humanoid always observes
// the ground ahead.
// Add --ramp [L] (default 30 m) to make each map get harder with distance: flat for 5 m,
// then stairs/ramps growing from 10% to the full --stairs/--slopes size over L metres.
// Keep L within reach of a 20 s episode (~30-40 m at walking speed).
// Add --seed N to make a run reproducible and keep its files apart (<model>_sN_*), so
// several seeds can train side by side and the best one can be kept.

static int g_legs = 2;
static double g_stairs = 0.0;   // max stair rise (m); 0 = no stairs
static double g_slopes = 0.0;   // max ramp angle (degrees); 0 = no ramps
static double g_gait = 0.0;     // --gait W: human-like gait reward weight per step; 0 = off
static double g_ramp = 0.0;     // --ramp [L]: difficulty grows over L metres; 0 = uniform
static int g_hidden = 192;      // --hidden N: TD3 hidden layer width
static double g_noise = 0.1;    // --noise S: TD3 exploration noise std

static long g_seed = -1;        // --seed N: fixed RNG seed and model files named <model>_sN
static std::string g_model;     // --model P: custom model path prefix (default: models/<name>)

const char *ModelPrefix()
{
  static std::string name;
  if (!g_model.empty()) return g_model.c_str();
  name = std::string("models/") + (g_legs == 1 ? "hopper_model" : "humanoid_model") +
         (g_seed >= 0 ? "_s" + std::to_string(g_seed) : "");
  return name.c_str();
}

bool LoadWalkerModel(RL::Td3Agent &agent, const char *prefix)
{
  if (agent.Load(prefix)) return true;
  if (g_model.empty() && g_legs == 2 && g_seed < 0 && g_gait > 0) {
    return agent.Load("models/pretrained/humanoid_model");
  }
  return false;
}

RL::Td3Config WalkerTd3Config(const WalkerEnv &env)
{
  RL::Td3Config cfg;
  cfg.stateSize = env.ObservationSize();
  cfg.actionSize = env.ActionSize();
  cfg.hidden = g_hidden;
  cfg.gamma = 0.99;
  cfg.actorLearningRate = 3e-4;
  cfg.criticLearningRate = 3e-4;
  cfg.batchSize = 128;
  cfg.bufferCapacity = 500000;
  cfg.warmup = 10000;
  cfg.explorationNoise = g_noise;
  return cfg;
}


// ---------------------------------------------------------------- training

struct EpisodeStats
{
  std::deque<double> returns, distances;
  double current = 0;
  long episodes = 0;

  void Add(double r) { current += r; }

  void End(double distance)
  {
    returns.push_back(current);
    distances.push_back(distance);
    if (returns.size() > 20) { returns.pop_front(); distances.pop_front(); }
    current = 0;
    episodes++;
  }

  static double Mean(const std::deque<double> &d)
  {
    if (d.empty()) return 0;
    double s = 0;
    for (double v : d) s += v;
    return s / d.size();
  }
};

void TrainStep(WalkerEnv &env, RL::Td3Agent &agent, EpisodeStats &stats)
{
  Eigen::RowVectorXd state = env.Observe();
  Eigen::RowVectorXd action = agent.Act(state, true);
  WalkerEnv::StepResult r = env.Step(action);
  Eigen::RowVectorXd nextState = env.Observe();

  agent.Remember({state, action, r.reward, nextState, r.terminal});
  if (env.Humanoid()) {
    agent.Remember({env.MirrorObservation(state), env.MirrorAction(action), r.reward,
                    env.MirrorObservation(nextState), r.terminal});
  }
  agent.Train();

  stats.Add(r.reward);
  if (r.terminal || r.truncated) {
    stats.End(env.TorsoX());
    env.Reset();
  }
}

// armAmplitude / legAmplitude: std of the near shoulder / far hip angle over an episode
// (rad), averaged; armMatch / legMatch: mean WalkerEnv::ArmMatch() / LegMatch() over all
// steps (1 = arms swing opposite to the legs / the legs alternate).
struct EvalResult
{
  double meanReturn, meanDistance, fallRate, armAmplitude, armMatch, legAmplitude, legMatch;
  double meanCycles, leftStride, rightStride;
  double nearStancePct, farStancePct, doubleSupportPct, flightPct;
  double armMin, armMax, armMean, armHipCorr, armAntiCorr;
  double meanTorsoH, meanElbow;
};

double PearsonCorr(double sx, double sy, double sxx, double syy, double sxy, long n)
{
  if (n <= 1) return 0.0;
  double vx = sxx - sx * sx / n;
  double vy = syy - sy * sy / n;
  if (vx <= 1e-12 || vy <= 1e-12) return 0.0;
  return (sxy - sx * sy / n) / std::sqrt(vx * vy);
}

EvalResult Evaluate(RL::Td3Agent &agent, int episodes, unsigned seed = 12345)
{
  WalkerEnv env(g_legs, seed, g_stairs, g_slopes, g_ramp);
  env.gaitWeight = g_gait;
  EvalResult res = {};
  res.armMin = 1e9;
  res.armMax = -1e9;
  long totalSteps = 0;
  long nearStance = 0, farStance = 0, doubleSupport = 0, flight = 0;
  double leftStrideSum = 0, rightStrideSum = 0;
  long leftStrideCnt = 0, rightStrideCnt = 0;
  double s0Sum = 0, s1Sum = 0, h0Sum = 0, h1Sum = 0;
  double s0Sq = 0, s1Sq = 0, h0Sq = 0, h1Sq = 0;
  double s0h0 = 0, s1h1 = 0, s0s1 = 0;
  double torsoHSum = 0, elbowSum = 0;
  for (int e = 0; e < episodes; e++) {
    env.Reset();
    double sum = 0, sumSq = 0, hsum = 0, hsumSq = 0;
    int n = 0, cp = 0, cycles = 0;
    while (true) {
      WalkerEnv::StepResult r = env.Step(agent.Act(env.Observe(), false));
      res.meanReturn += r.reward;
      if (env.Humanoid()) {
        double s0 = env.ShoulderAngle(0), s1 = env.ShoulderAngle(1);
        double h0 = env.HipAngle(0), h1 = env.HipAngle(1);
        sum += s0; sumSq += s0 * s0; hsum += h1; hsumSq += h1 * h1; n++;
        res.armMatch += env.ArmMatch();
        res.legMatch += env.LegMatch();

        res.armMin = std::min(res.armMin, std::min(s0, s1));
        res.armMax = std::max(res.armMax, std::max(s0, s1));
        s0Sum += s0; s1Sum += s1; h0Sum += h0; h1Sum += h1;
        s0Sq += s0 * s0; s1Sq += s1 * s1; h0Sq += h0 * h0; h1Sq += h1 * h1;
        s0h0 += s0 * h0; s1h1 += s1 * h1; s0s1 += s0 * s1;
        torsoHSum += env.TorsoClearance();
        elbowSum += 0.5 * (env.ElbowAngle(0) + env.ElbowAngle(1));

        bool c0 = env.FootOnGround(0), c1 = env.FootOnGround(1);
        double x0 = env.FootX(0), x1 = env.FootX(1);
        if (c0 && !c1) nearStance++;
        else if (c1 && !c0) farStance++;
        else if (c0 && c1) doubleSupport++;
        else flight++;

        if (cp == 0 && c0 && !c1 && x1 > x0 + 0.05) cp = 1;
        else if (cp == 1 && c1 && x1 > x0 + 0.05) { rightStrideSum += (x1 - x0); rightStrideCnt++; cp = 2; }
        else if (cp == 2 && c1 && !c0 && x0 > x1 + 0.05) cp = 3;
        else if (cp == 3 && c0 && x0 > x1 + 0.05) { leftStrideSum += (x0 - x1); leftStrideCnt++; cycles++; cp = 0; }

        totalSteps++;
      }
      if (r.terminal) res.fallRate += 1;
      if (r.terminal || r.truncated) break;
    }
    res.meanDistance += env.TorsoX();
    res.meanCycles += cycles;
    if (n > 0) {
      res.armAmplitude += std::sqrt(std::max(0.0, sumSq / n - (sum / n) * (sum / n)));
      res.legAmplitude += std::sqrt(std::max(0.0, hsumSq / n - (hsum / n) * (hsum / n)));
    }
  }
  res.meanReturn /= episodes;
  res.meanDistance /= episodes;
  res.fallRate = 100.0 * res.fallRate / episodes;
  res.armAmplitude /= episodes;
  res.legAmplitude /= episodes;
  res.meanCycles /= episodes;
  res.armMatch = totalSteps ? res.armMatch / totalSteps : 1.0;
  res.legMatch = totalSteps ? res.legMatch / totalSteps : 1.0;
  if (totalSteps > 0) {
    res.nearStancePct = 100.0 * nearStance / totalSteps;
    res.farStancePct = 100.0 * farStance / totalSteps;
    res.doubleSupportPct = 100.0 * doubleSupport / totalSteps;
    res.flightPct = 100.0 * flight / totalSteps;
    res.leftStride = leftStrideCnt ? leftStrideSum / leftStrideCnt : 0.0;
    res.rightStride = rightStrideCnt ? rightStrideSum / rightStrideCnt : 0.0;
    res.armMean = 0.5 * (s0Sum + s1Sum) / totalSteps;
    res.armHipCorr = 0.5 * (PearsonCorr(s0Sum, h0Sum, s0Sq, h0Sq, s0h0, totalSteps) +
                            PearsonCorr(s1Sum, h1Sum, s1Sq, h1Sq, s1h1, totalSteps));
    res.armAntiCorr = PearsonCorr(s0Sum, s1Sum, s0Sq, s1Sq, s0s1, totalSteps);
    res.meanTorsoH = torsoHSum / totalSteps;
    res.meanElbow = elbowSum / totalSteps;
  }
  else {
    res.armMin = res.armMax = 0.0;
  }
  return res;
}

int RunHeadless(bool train, long count, bool resume)
{
  WalkerEnv env(g_legs, g_seed >= 0 ? 1000 + (unsigned)g_seed : 1, g_stairs, g_slopes, g_ramp);
  env.gaitWeight = g_gait;
  RL::Td3Agent agent(WalkerTd3Config(env));
  const char *prefix = ModelPrefix();

  if (train) {
    if (resume && !LoadWalkerModel(agent, prefix)) {
      fprintf(stderr, "cannot load %s_actor to resume\n", prefix);
      return 1;
    }
    if (resume) agent.randomWarmup = false;
    EpisodeStats stats;
    double best = -1e9;
    auto start = std::chrono::steady_clock::now();
    for (long t = 1; t <= count; t++) {
      TrainStep(env, agent, stats);
      if (t % 10000 == 0) {
        EvalResult ev = Evaluate(agent, 5, (unsigned)t);
        // With --gait, rank checkpoints by gait-shaped walking return and zero falls.
        double score;
        if (g_gait > 0) {
          score = ev.meanReturn / 100.0 - 0.5 * ev.fallRate;
        }
        else {
          score = ev.meanDistance - 0.1 * ev.fallRate;
        }
        if (score > best) {
          best = score;
          agent.Save(prefix);
        }
        double mins = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60;
        printf("step %7ld | %5.1f min | episodes %5ld | last-20 return %7.1f dist %6.2f m"
               " | greedy dist %6.2f m falls %3.0f%% | arm %.2f rad %.2f leg %.2f rad %.2f cyc %4.1f | best %6.2f\n",
               t, mins, stats.episodes, EpisodeStats::Mean(stats.returns), EpisodeStats::Mean(stats.distances),
               ev.meanDistance, ev.fallRate, ev.armAmplitude, ev.armMatch, ev.legAmplitude, ev.legMatch, ev.meanCycles, best);
        fflush(stdout);
      }
    }
    printf("saved best checkpoint to %s_*\n", prefix);
    count = 20;
  }

  if (!LoadWalkerModel(agent, prefix)) {
    fprintf(stderr, "cannot load %s_actor\n", prefix);
    return 1;
  }
  EvalResult ev = Evaluate(agent, (int)count);
  printf("greedy evaluation over %ld episodes (%.0f s each): mean distance %.2f m, falls %.0f%%, mean return %.1f\n",
         count, WalkerEnv::maxSteps * WalkerEnv::controlDt, ev.meanDistance, ev.fallRate, ev.meanReturn);
  if (g_legs == 2) {
    printf("gait: arm swing %.3f rad (std of shoulder angle), arm match %.2f | far-leg swing %.3f rad, leg alternation %.2f\n",
           ev.armAmplitude, ev.armMatch, ev.legAmplitude, ev.legMatch);
    double strideRatio = ev.rightStride > 1e-6 ? ev.leftStride / ev.rightStride : 0.0;
    printf("[gait audit]\n");
    printf("  cycles/ep: %.1f | stride L/R: %.2f / %.2f m (ratio %.2f)\n",
           ev.meanCycles, ev.leftStride, ev.rightStride, strideRatio);
    printf("  contact: near %.0f%% | far %.0f%% | double %.0f%% | flight %.0f%%\n",
           ev.nearStancePct, ev.farStancePct, ev.doubleSupportPct, ev.flightPct);
    printf("  arms: range [%.2f, %.2f] rad (mean %.2f) | arm-hip corr %.2f | arm-arm corr %.2f\n",
           ev.armMin, ev.armMax, ev.armMean, ev.armHipCorr, ev.armAntiCorr);
    printf("  posture: torsoH %.2f m | elbow %.2f rad\n", ev.meanTorsoH, ev.meanElbow);
    if (ev.armMax < 0.05) printf("  WARN: arms pinned behind back (armMax < 0.05)\n");
    if (ev.meanCycles < 3.0) printf("  WARN: few full gait cycles (meanCycles < 3.0)\n");
    if (ev.armHipCorr > -0.3) printf("  WARN: weak anti-phase arm swing (arm-hip corr > -0.3)\n");
  }
  return 0;
}


// ---------------------------------------------------------------- physics checks

int RunChecks()
{
  int failed = 0;
  auto check = [&](bool ok, const char *what, double value) {
    printf("  %-4s %-50s %g\n", ok ? "ok" : "FAIL", what, value);
    failed += !ok;
  };

  // 1. A capsule dropped flat comes to rest on the ground.
  {
    Physics::World w;
    int b = w.AddBody({0, 1.0}, M_PI / 2, 0.5, 0.05, 2.0);
    for (int i = 0; i < 1000; i++) w.Step(0.004);
    const Physics::Body &body = w.bodies[b];
    printf("[drop test]\n");
    check(fabs(body.pos.y - 0.05) < 0.005, "resting height error (m)", fabs(body.pos.y - 0.05));
    check(fabs(body.vel.y) < 0.01 && fabs(body.vel.x) < 0.01, "resting speed (m/s)", fabs(body.vel.y) + fabs(body.vel.x));
  }

  // 2. With zero torques the figure collapses, joints stay together and within limits.
  for (int legs = 1; legs <= 2; legs++) {
    WalkerEnv env(legs, 3);
    Eigen::RowVectorXd zero = Eigen::RowVectorXd::Zero(env.ActionSize());
    double maxGap = 0, maxLimit = 0;
    bool fell = false, finite = true;
    auto start = std::chrono::steady_clock::now();
    for (int s = 0; s < 300 && !fell; s++) {
      fell = env.Step(zero).terminal;
      for (size_t j = 0; j < env.world.joints.size(); j++) {
        const Physics::Joint &jt = env.world.joints[j];
        Physics::Vec2 gap = env.world.bodies[jt.a].WorldPoint(jt.localA) - env.world.bodies[jt.b].WorldPoint(jt.localB);
        maxGap = std::max(maxGap, sqrt(Physics::Dot(gap, gap)));
        double q = env.world.JointAngle((int)j);
        maxLimit = std::max(maxLimit, std::max(jt.lower - q, q - jt.upper));
      }
      finite = finite && env.Observe().allFinite();
    }
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / std::max(1, env.steps);
    printf("[passive %s]\n", legs == 1 ? "hopper" : "humanoid");
    check(fell, "falls without control (steps)", env.steps);
    check(maxGap < 0.01, "max joint separation (m)", maxGap);
    check(maxLimit < 0.08, "max joint-limit violation (rad), crash impacts", maxLimit);
    check(finite, "observations finite", finite);
    printf("       physics time per control step: %.1f us\n", us);
  }

  // 3. Holding the initial pose with a simple PD controller keeps the walker up for a while,
  //    i.e. the motors are strong enough to carry the body.
  {
    WalkerEnv env(2, 4);
    std::vector<double> target;
    for (size_t j = 0; j < env.world.joints.size(); j++) target.push_back(env.world.JointAngle((int)j));
    Eigen::RowVectorXd a(env.ActionSize());
    int s = 0;
    for (; s < 100; s++) {
      for (int j = 0; j < a.size(); j++) {
        a(j) = std::clamp(3.0 * (target[j] - env.world.JointAngle(j)) - 0.3 * env.world.JointSpeed(j), -1.0, 1.0);
      }
      if (env.Step(a).terminal) break;
    }
    printf("[PD stand]\n");
    check(s >= 50, "steps standing with a PD controller", s);
  }

  // 4. The mouse spring can lift the humanoid by its head and hold it there.
  {
    WalkerEnv env(2, 5);
    Physics::World &w = env.world;
    w.dragBody = env.head;
    w.dragLocal = {0, 0};
    Physics::Vec2 target = w.bodies[env.head].pos + Physics::Vec2(0.3, 0.5);
    w.dragTarget = target;
    Eigen::RowVectorXd zero = Eigen::RowVectorXd::Zero(env.ActionSize());
    for (int s = 0; s < 150; s++) env.Step(zero);
    Physics::Vec2 d = w.bodies[env.head].pos - target;
    double err = std::sqrt(Physics::Dot(d, d));
    printf("[mouse spring]\n");
    check(err < 0.1 && env.Observe().allFinite(), "head distance from drag target (m)", err);
  }

  // 5. Stairs: a capsule rests on a tread, a sliding foot is stopped by a riser, and a
  //    capsule laid across a step edge rests on the corner instead of sinking through.
  {
    printf("[stairs]\n");
    Physics::Terrain stairs;
    stairs.AddStep(-1e3, 0.0);
    stairs.AddStep(1.0, 0.2);
    stairs.AddStep(1.3, 0.4);

    Physics::World w1;
    w1.terrain = stairs;
    int b = w1.AddBody({1.15, 0.6}, M_PI / 2, 0.2, 0.04, 1.0);
    for (int i = 0; i < 500; i++) w1.Step(0.004);
    check(fabs(w1.bodies[b].pos.y - 0.24) < 0.01, "resting height on a 0.2 m tread error (m)", fabs(w1.bodies[b].pos.y - 0.24));

    Physics::World w2;
    w2.terrain = stairs;
    int f = w2.AddBody({0.5, 0.04}, M_PI / 2, 0.2, 0.04, 1.0);
    w2.bodies[f].vel = {3.0, 0.0};
    for (int i = 0; i < 250; i++) w2.Step(0.004);
    double front = std::max(w2.bodies[f].Top().x, w2.bodies[f].Bottom().x) + 0.04;
    check(front < 1.0 + 0.01, "foot front edge stopped at the riser x=1.0 (m)", front);

    Physics::World w3;
    w3.terrain = stairs;
    int l = w3.AddBody({1.3, 0.5}, M_PI / 2, 0.8, 0.04, 2.0);   // long bar centred over the 0.4 m edge
    w3.bodies[l].angle = M_PI / 2 + 0.3;                         // tilted: one end hangs over the lower step
    for (int i = 0; i < 500; i++) w3.Step(0.004);
    Physics::Vec2 q, n;
    const Physics::Body &bar = w3.bodies[l];
    double clearance = 1e9;
    for (int k = 0; k <= 20; k++) {
      Physics::Vec2 pt = bar.Top() + (bar.Bottom() - bar.Top()) * (k / 20.0);
      clearance = std::min(clearance, w3.terrain.Closest(pt, 0.5, &q, &n) - bar.radius);
    }
    check(clearance > -0.01 && std::isfinite(bar.pos.y), "bar penetration into the stairs (m, >= -0.01)", clearance);

    // Ramps: friction 0.9 holds a foot on a 10 degree slope; on 50 degrees it slides.
    for (double deg : {10.0, 50.0}) {
      Physics::World ws;
      double k = std::tan(deg * M_PI / 180);
      ws.terrain.AddPoint(-10, -10 * k);
      ws.terrain.AddPoint(10, 10 * k);
      int foot = ws.AddBody({0, 0.2}, M_PI / 2 + deg * M_PI / 180, 0.2, 0.04, 1.0);
      for (int i = 0; i < 100; i++) ws.Step(0.004);      // settle
      double x0 = ws.bodies[foot].pos.x;
      for (int i = 0; i < 250; i++) ws.Step(0.004);      // 1 s
      double slid = fabs(ws.bodies[foot].pos.x - x0);
      if (deg < 20) check(slid < 0.01, "foot creep on a 10 deg ramp in 1 s (m)", slid);
      else          check(slid > 0.5, "foot slides on a 50 deg ramp in 1 s (m)", slid);
    }

    // Humanoid on stairs: observations include the steps ahead and stay finite.
    WalkerEnv env(2, 6, 0.17, 15.0);
    Eigen::RowVectorXd zero = Eigen::RowVectorXd::Zero(env.ActionSize());
    bool finite = true;
    for (int i = 0; i < 100; i++) { env.Step(zero); finite = finite && env.Observe().allFinite(); }
    check(finite && !env.world.terrain.Flat(), "humanoid on stairs + ramps: finite observations", finite);
  }

  // 6. Difficulty ramp: flat lead-in, then small stairs near the start and full-size
  //    ones once the ramp is complete (largest riser per region, over several maps).
  {
    printf("[difficulty ramp]\n");
    double leadIn = 0, early = 0, late = 0;
    for (unsigned seed = 0; seed < 10; seed++) {
      WalkerEnv env(2, 100 + seed, 0.15, 0.0, 30.0);
      const std::vector<Physics::Vec2> &pts = env.world.terrain.points;
      for (size_t k = 1; k < pts.size(); k++) {
        if (pts[k].x != pts[k - 1].x) continue;   // risers only
        double rise = fabs(pts[k].y - pts[k - 1].y), x = pts[k].x;
        if (x < WalkerEnv::rampStart) leadIn = std::max(leadIn, rise);
        else if (x < WalkerEnv::rampStart + 10) early = std::max(early, rise);
        else if (x > WalkerEnv::rampStart + 30) late = std::max(late, rise);
      }
    }
    check(leadIn == 0, "flat lead-in: largest riser in the first 5 m (m)", leadIn);
    check(early < 0.4 * 0.15, "first 10 m of the ramp: largest riser (m, < 0.06)", early);
    check(late > 0.6 * 0.15, "after the ramp: largest riser (m, > 0.09)", late);
  }

  // 7. Symmetry mirror helpers are involutions and negate the gait clock when enabled.
  {
    printf("[symmetry]\n");
    for (double gw : {0.0, 1.5}) {
      WalkerEnv env(2, 7);
      env.gaitWeight = gw;
      Eigen::RowVectorXd a(env.ActionSize());
      for (int i = 0; i < a.size(); i++) a(i) = 0.1 * (i + 1) - 0.5;
      env.Step(a);
      Eigen::RowVectorXd s = env.Observe();
      Eigen::RowVectorXd sm = env.MirrorObservation(s);
      double obsRoundTrip = (env.MirrorObservation(sm) - s).norm();
      double actRoundTrip = (env.MirrorAction(env.MirrorAction(a)) - a).norm();
      check(obsRoundTrip < 1e-12, gw > 0 ? "mirror observation round-trip (gait)" : "mirror observation round-trip (base)", obsRoundTrip);
      check(actRoundTrip < 1e-12, gw > 0 ? "mirror action round-trip (gait)" : "mirror action round-trip (base)", actRoundTrip);
      if (gw > 0) {
        double clockSum = (sm.tail(2) + s.tail(2)).norm();
        check(clockSum < 1e-12, "mirror negates gait clock (sin, cos)", clockSum);
      }
    }
  }

  printf("%d physics checks failed\n", failed);
  return failed;
}


// ---------------------------------------------------------------- GUI

const int screenWidth = 1000;
const int screenHeight = 500;
const float pixelsPerMeter = 200.0f;
const float groundY = 420.0f;   // screen y of world height g_camY

static float g_camX = 0, g_camY = 0;   // world point shown at (screen centre, groundY)

Vector2 ToScreen(const Physics::Vec2 &p)
{
  return Vector2{screenWidth / 2.0f + (float)(p.x - g_camX) * pixelsPerMeter, groundY - (float)(p.y - g_camY) * pixelsPerMeter};
}

Physics::Vec2 ToWorld(Vector2 m)
{
  return Physics::Vec2(g_camX + (m.x - screenWidth / 2.0f) / pixelsPerMeter, g_camY + (groundY - m.y) / pixelsPerMeter);
}

void DrawWalker(const WalkerEnv &env)
{
  // Ground: one filled column per screen-pixel strip, then a tick every metre.
  const Physics::Terrain &tr = env.world.terrain;
  const Color soil = {200, 190, 170, 255}, edge = {150, 135, 110, 255};
  for (int x = 0; x < screenWidth; x += 2) {
    double h = tr.Height(ToWorld({(float)x + 1, 0}).x);
    float y = ToScreen({0, h}).y;
    DrawRectangle(x, (int)y, 2, screenHeight - (int)y, soil);
  }
  double left = ToWorld({0, 0}).x, right = ToWorld({(float)screenWidth, 0}).x;
  for (size_t i = 1; i < tr.points.size(); i++) {   // surface outline (risers, slopes)
    const Physics::Vec2 &a = tr.points[i - 1], &b = tr.points[i];
    if (b.x < left || a.x > right) continue;
    DrawLineEx(ToScreen(a), ToScreen(b), 3, edge);
  }
  for (int m = (int)floor(left); m <= (int)ceil(right); m++) {
    Vector2 p = ToScreen({(double)m, tr.Height(m)});
    DrawLineEx(p, {p.x, p.y + 12}, 2, DARKGRAY);
    DrawText(TextFormat("%d m", m), (int)p.x + 4, (int)p.y + 14, 16, DARKGRAY);
  }

  // Far limbs first (greyed), then head and torso, then near limbs on top.
  const Physics::World &w = env.world;
  const WalkerEnv::Side order[3] = {WalkerEnv::FAR, WalkerEnv::CENTER, WalkerEnv::NEAR};
  for (WalkerEnv::Side pass : order) {
    for (size_t i = 0; i < w.bodies.size(); i++) {
      if (env.side[i] != pass) continue;
      const Physics::Body &b = w.bodies[i];
      Color c = (int)i == env.head        ? Color{240, 200, 160, 255}
              : pass == WalkerEnv::CENTER ? Color{60, 90, 160, 255}
              : pass == WalkerEnv::FAR    ? Color{120, 120, 130, 255}
                                          : Color{220, 120, 50, 255};
      float r = (float)b.radius * pixelsPerMeter;
      Vector2 a = ToScreen(b.Top()), z = ToScreen(b.Bottom());
      DrawLineEx(a, z, 2 * r, c);
      DrawCircleV(a, r, c);
      DrawCircleV(z, r, c);
    }
  }
}

int RunGui()
{
  InitWindow(screenWidth, screenHeight, g_legs == 1 ? "Hopper TD3" : "Humanoid TD3");
  SetTargetFPS(50);   // matches the 0.02 s control step

  WalkerEnv env(g_legs, (unsigned)std::random_device{}(), g_stairs, g_slopes, g_ramp);
  env.gaitWeight = g_gait;
  RL::Td3Agent agent(WalkerTd3Config(env));
  bool learning = !LoadWalkerModel(agent, ModelPrefix());
  EpisodeStats stats;
  g_camX = g_camY = 0;

  // Mouse interaction: left-drag grabs a body part with a spring (drag, pull, push);
  // right-drag flicks it: release applies an impulse along the drag.
  int flickBody = -1;
  Physics::Vec2 flickLocal, flickStart;
  int fallenFrames = 0;

  while (!WindowShouldClose()) {
    if (IsKeyPressed(KEY_R)) env.Reset();

    Physics::World &w = env.world;
    Physics::Vec2 mouse = ToWorld(GetMousePosition());
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
      w.dragBody = w.Pick(mouse, 0.15, &w.dragLocal);
    }
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) w.dragBody = -1;
    if (w.dragBody >= 0) w.dragTarget = mouse;

    if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) {
      flickBody = w.Pick(mouse, 0.15, &flickLocal);
      flickStart = mouse;
    }
    if (IsMouseButtonReleased(MOUSE_BUTTON_RIGHT) && flickBody >= 0 && flickBody < (int)w.bodies.size()) {
      Physics::Vec2 impulse = (mouse - flickStart) * 40.0;   // N s per metre of drag
      double mag = std::sqrt(Physics::Dot(impulse, impulse));
      if (mag > 60) impulse = impulse * (60 / mag);
      w.ApplyImpulse(flickBody, w.bodies[flickBody].WorldPoint(flickLocal), impulse);
      flickBody = -1;
    }

    if (learning) {
      int stepsThisFrame = IsKeyDown(KEY_F) ? 100 : 1;
      for (int i = 0; i < stepsThisFrame; i++) TrainStep(env, agent, stats);
    }
    else {
      WalkerEnv::StepResult r = env.Step(agent.Act(env.Observe(), false));
      stats.Add(r.reward);
      // After a fall, wait a second (and never while the figure is held) so the
      // fall is visible and a held figure can be put back on its feet.
      fallenFrames = env.Fallen() ? fallenFrames + 1 : 0;
      bool held = env.world.dragBody >= 0;
      if ((fallenFrames > 50 && !held) || r.truncated) {
        stats.End(env.TorsoX());
        env.Reset();
        fallenFrames = 0;
      }
    }
    // Camera follows the torso along x and the ground height below it.
    g_camX += ((float)env.TorsoX() - g_camX) * 0.1f;
    g_camY += ((float)env.world.terrain.Height(env.TorsoX()) - g_camY) * 0.05f;
    if (env.steps == 0) g_camX = g_camY = 0;

    BeginDrawing();
      ClearBackground(Color{235, 242, 250, 255});
      DrawWalker(env);
      {
        const Physics::World &cw = env.world;
        if (cw.dragBody >= 0) {
          Vector2 grab = ToScreen(cw.bodies[cw.dragBody].WorldPoint(cw.dragLocal));
          DrawLineEx(grab, GetMousePosition(), 3, GOLD);
          DrawCircleV(grab, 5, GOLD);
        }
        if (flickBody >= 0 && flickBody < (int)cw.bodies.size()) {
          Vector2 from = ToScreen(cw.bodies[flickBody].WorldPoint(flickLocal));
          Vector2 drag = {GetMousePosition().x - ToScreen(flickStart).x, GetMousePosition().y - ToScreen(flickStart).y};
          DrawLineEx(from, {from.x + drag.x, from.y + drag.y}, 4, RED);
          DrawCircleV({from.x + drag.x, from.y + drag.y}, 7, RED);
        }
      }
      DrawText(TextFormat("%s | episodes %ld | last-20 distance %.2f m",
                          learning ? "Learning" : "Greedy policy", stats.episodes, EpisodeStats::Mean(stats.distances)),
               10, 10, 20, BLACK);
      DrawText(TextFormat("t = %.1f s   distance %.2f m   speed %.2f m/s", env.steps * WalkerEnv::controlDt,
                          env.TorsoX(), env.Torso().vel.x), 10, 40, 20, DARKGRAY);
      DrawText(learning ? "Hold F to fast-forward, R to restart the episode" : "R to restart the episode",
               10, 70, 18, DARKGRAY);
      DrawText("Left-drag: grab and pull a body part   Right-drag: flick it (release to hit)", 10, 95, 18, DARKGRAY);
    EndDrawing();
  }

  if (learning) agent.Save(ModelPrefix());
  CloseWindow();
  return 0;
}


int main(int argc, char **argv)
{
  bool resume = false;
  int mode = 0;   // 0 GUI, 1 train, 2 eval, 3 check
  long count = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--hopper") == 0) g_legs = 1;
    else if (strcmp(argv[i], "--resume") == 0) resume = true;
    else if (strcmp(argv[i], "--check") == 0) mode = 3;
    else if (strcmp(argv[i], "--stairs") == 0 && i + 1 < argc) g_stairs = atof(argv[++i]);
    else if (strcmp(argv[i], "--slopes") == 0 && i + 1 < argc) g_slopes = atof(argv[++i]);
    else if (strcmp(argv[i], "--ramp") == 0) {
      // Optional length in metres; a bare --ramp uses 30 m.
      char *end = nullptr;
      double v = i + 1 < argc ? strtod(argv[i + 1], &end) : 0.0;
      if (end != nullptr && end != argv[i + 1] && *end == 0 && v > 0) { g_ramp = v; i++; }
      else g_ramp = 30.0;
    }
    else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) g_seed = atol(argv[++i]);
    else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) g_model = argv[++i];
    else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) g_hidden = atoi(argv[++i]);
    else if (strcmp(argv[i], "--noise") == 0 && i + 1 < argc) g_noise = atof(argv[++i]);
    else if (strcmp(argv[i], "--gait") == 0 && i + 1 < argc) g_gait = atof(argv[++i]);
    else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) { mode = 1; count = atol(argv[++i]); }
    else if (strcmp(argv[i], "--eval") == 0 && i + 1 < argc) { mode = 2; count = atol(argv[++i]); }
  }
  if (g_seed >= 0) Core::Seed((unsigned)g_seed);   // weight init, exploration noise, replay sampling
  if (mode == 3) return RunChecks();
  if (mode == 1 || mode == 2) return RunHeadless(mode == 1, count, resume);
  return RunGui();
}

#include <raylib.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include "network.h"
#include "core.h"
#include "rl/td3.h"

using namespace Neural;

// Pendulum swing-up with TD3 (continuous torque).
// Usage:
//   run                  GUI: plays pendulum_model greedily if present, otherwise learns live
//                        (hold F to fast-forward learning, Left/Right to nudge the pendulum)
//   run --train N        headless: train N steps, keep the best greedy checkpoint, save pendulum_model_*
//   run --eval  N        headless: evaluate pendulum_model greedily over N episodes

const char *modelPrefix = "models/pendulum_model";
const int episodeSteps = 200;
const int stateSize = 3;    // cos(theta), sin(theta), thetaDot / maxSpeed
const int actionSize = 1;   // torque, scaled from [-1, 1] to [-maxTorque, maxTorque]


// ---------------------------------------------------------------- environment

// Classic torque-limited pendulum: theta = 0 is upright. The motor is too weak to
// lift it directly, so the policy has to swing it up and then balance it.
class Pendulum
{
public:
  double theta = 0, thetaDot = 0;
  int steps = 0;

  static constexpr double maxSpeed = 8.0;
  static constexpr double maxTorque = 2.0;
  static constexpr double dt = 0.05;
  static constexpr double gravity = 10.0;
  static constexpr double mass = 1.0;
  static constexpr double length = 1.0;

  explicit Pendulum(unsigned seed) : m_rng(seed) { Reset(); }

  void Reset()
  {
    theta = std::uniform_real_distribution<double>(-M_PI, M_PI)(m_rng);
    thetaDot = std::uniform_real_distribution<double>(-1, 1)(m_rng);
    steps = 0;
  }

  Eigen::RowVectorXd Observe() const
  {
    Eigen::RowVectorXd s(stateSize);
    s << cos(theta), sin(theta), thetaDot / maxSpeed;
    return s;
  }

  static double AngleNormalize(double a) { return remainder(a, 2 * M_PI); }

  // action in [-1, 1]; extraTorque is an optional disturbance. Returns the reward.
  double Step(double action, double extraTorque = 0.0)
  {
    double u = std::clamp(action, -1.0, 1.0) * maxTorque;
    double th = AngleNormalize(theta);
    double cost = th * th + 0.1 * thetaDot * thetaDot + 0.001 * u * u;

    double torque = u + extraTorque;
    thetaDot += (3 * gravity / (2 * length) * sin(theta) + 3.0 / (mass * length * length) * torque) * dt;
    thetaDot = std::clamp(thetaDot, -maxSpeed, maxSpeed);
    theta += thetaDot * dt;
    steps++;
    return -cost;
  }

  bool Done() const { return steps >= episodeSteps; }   // time limit only (no terminal state)

private:
  std::mt19937 m_rng;
};


// ---------------------------------------------------------------- agent

RL::Td3Config PendulumTd3Config()
{
  RL::Td3Config cfg;
  cfg.stateSize = stateSize;
  cfg.actionSize = actionSize;
  cfg.hidden = 128;
  cfg.gamma = 0.98;
  cfg.actorLearningRate = 1e-3;
  cfg.criticLearningRate = 1e-3;
  cfg.batchSize = 128;
  cfg.warmup = 2000;
  return cfg;
}

// Rolling mean of the last 20 episode returns.
struct EpisodeStats
{
  std::deque<double> returns;
  double current = 0;
  long episodes = 0;

  void Add(double r) { current += r; }

  void End()
  {
    returns.push_back(current);
    if (returns.size() > 20) returns.pop_front();
    current = 0;
    episodes++;
  }

  double MeanReturn() const
  {
    if (returns.empty()) return 0;
    double s = 0;
    for (double r : returns) s += r;
    return s / returns.size();
  }
};

void TrainStep(Pendulum &env, RL::Td3Agent &agent, EpisodeStats &stats, double extraTorque = 0.0)
{
  Eigen::RowVectorXd state = env.Observe();
  Eigen::RowVectorXd action = agent.Act(state, true);
  double reward = env.Step(action(0), extraTorque);

  // The time limit is not a real terminal state, so always bootstrap.
  agent.Remember({state, action, reward, env.Observe(), false});
  agent.Train();

  stats.Add(reward);
  if (env.Done()) {
    stats.End();
    env.Reset();
  }
}

// Mean greedy return over fresh episodes.
double Evaluate(RL::Td3Agent &agent, int episodes, unsigned seed = 12345)
{
  Pendulum env(seed);
  double total = 0;
  for (int e = 0; e < episodes; e++) {
    env.Reset();
    while (!env.Done()) {
      total += env.Step(agent.Act(env.Observe(), false)(0));
    }
  }
  return total / episodes;
}


int RunHeadless(bool train, long count)
{
  RL::Td3Agent agent(PendulumTd3Config());

  if (train) {
    Pendulum env(1);
    EpisodeStats stats;
    double best = -1e9;
    for (long t = 1; t <= count; t++) {
      TrainStep(env, agent, stats);
      if (t % 2000 == 0) {
        double score = Evaluate(agent, 10, (unsigned)t);
        if (score > best) {
          best = score;
          agent.Save(modelPrefix);
        }
        printf("step %6ld | episodes %4ld | last-20 mean return %8.1f | greedy %8.1f | best %8.1f\n",
               t, stats.episodes, stats.MeanReturn(), score, best);
        fflush(stdout);
      }
    }
    printf("saved best checkpoint to %s_*\n", modelPrefix);
    count = 100;
  }

  if (!agent.Load(modelPrefix)) {
    fprintf(stderr, "cannot load %s_actor\n", modelPrefix);
    return 1;
  }
  printf("greedy evaluation over %ld episodes: mean return %.1f\n", count, Evaluate(agent, (int)count));
  return 0;
}


// ---------------------------------------------------------------- GUI

const int screenSize = 500;

void DrawPendulum(const Pendulum &env, double action, double push)
{
  Vector2 pivot = {screenSize / 2.0f, screenSize / 2.0f};
  float len = 170.0f;
  // theta = 0 points up; positive theta rotates clockwise on screen.
  Vector2 tip = {pivot.x + len * (float)sin(env.theta), pivot.y - len * (float)cos(env.theta)};

  DrawCircleLinesV(pivot, len, LIGHTGRAY);
  DrawLineEx(pivot, tip, 14, MAROON);
  DrawCircleV(tip, 16, MAROON);
  DrawCircleV(pivot, 7, DARKGRAY);

  // Torque arc: length shows magnitude, side shows direction.
  float deg = (float)(action * 90.0);
  if (fabs(deg) > 1) {
    DrawRing(pivot, 34, 40, -90, -90 + deg, 24, ORANGE);
  }
  if (push != 0) {
    DrawText(push > 0 ? "push >" : "< push", (int)pivot.x - 30, (int)pivot.y + 60, 20, BLUE);
  }
}

int RunGui()
{
  InitWindow(screenSize, screenSize, "Pendulum TD3");
  SetTargetFPS(20);   // matches the 0.05 s physics step

  Pendulum env((unsigned)std::random_device{}());
  RL::Td3Agent agent(PendulumTd3Config());
  bool learning = !agent.Load(modelPrefix);
  EpisodeStats stats;
  double action = 0;

  while (!WindowShouldClose()) {
    double push = IsKeyDown(KEY_LEFT) ? -1.0 : IsKeyDown(KEY_RIGHT) ? 1.0 : 0.0;

    if (learning) {
      int stepsThisFrame = IsKeyDown(KEY_F) ? 200 : 1;
      for (int i = 0; i < stepsThisFrame; i++) {
        TrainStep(env, agent, stats, push);
      }
      action = agent.Act(env.Observe(), false)(0);
    }
    else {
      action = agent.Act(env.Observe(), false)(0);
      stats.Add(env.Step(action, push));
      if (env.Done()) {
        stats.End();
        env.Reset();
      }
    }

    BeginDrawing();
      ClearBackground(RAYWHITE);
      DrawPendulum(env, action, push);
      DrawText(learning ? TextFormat("Learning | episodes %ld | last-20 return %.0f", stats.episodes, stats.MeanReturn())
                        : TextFormat("Greedy policy | episodes %ld | last-20 return %.0f", stats.episodes, stats.MeanReturn()),
               10, 10, 20, BLACK);
      DrawText(TextFormat("Step %d / %d   torque %+.2f", env.steps, episodeSteps, action * Pendulum::maxTorque),
               10, 40, 20, DARKGRAY);
      DrawText(learning ? "Hold F to fast-forward, Left/Right to nudge" : "Left/Right to nudge the pendulum",
               10, screenSize - 30, 18, DARKGRAY);
    EndDrawing();
  }

  if (learning) agent.Save(modelPrefix);
  CloseWindow();
  return 0;
}


int main(int argc, char **argv)
{
  if (argc >= 3 && (strcmp(argv[1], "--train") == 0 || strcmp(argv[1], "--eval") == 0)) {
    return RunHeadless(strcmp(argv[1], "--train") == 0, atol(argv[2]));
  }
  return RunGui();
}

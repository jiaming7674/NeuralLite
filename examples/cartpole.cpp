#include <raylib.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include "network.h"
#include "core.h"
#include "rl/dqn.h"

using namespace Neural;

// CartPole balancing with Double DQN.
// Usage:
//   run                  GUI: plays cartpole_model greedily if present, otherwise learns live
//                        (hold F to fast-forward learning, Left/Right to push the cart)
//   run --train N        headless: train N steps, keep the best greedy checkpoint, save cartpole_model
//   run --eval  N        headless: evaluate cartpole_model greedily over N episodes

const char *modelFile = "models/cartpole_model";
const int maxEpisodeSteps = 500;
const int stateSize = 4;
const int actionCount = 2;   // push left, push right


// ---------------------------------------------------------------- environment

struct StepResult
{
  double reward;
  bool terminal;    // pole fell or cart left the track
  bool truncated;   // reached maxEpisodeSteps
};

// Classic cart-pole dynamics (Barto, Sutton & Anderson 1983), explicit Euler, 50 Hz.
class CartPole
{
public:
  double x = 0, xDot = 0, theta = 0, thetaDot = 0;
  int steps = 0;

  static constexpr double gravity = 9.8;
  static constexpr double cartMass = 1.0;
  static constexpr double poleMass = 0.1;
  static constexpr double poleHalfLength = 0.5;
  static constexpr double forceMag = 10.0;
  static constexpr double dt = 0.02;
  static constexpr double thetaLimit = 12 * M_PI / 180;
  static constexpr double xLimit = 2.4;

  explicit CartPole(unsigned seed) : m_rng(seed) { Reset(); }

  void Reset()
  {
    std::uniform_real_distribution<double> u(-0.05, 0.05);
    x = u(m_rng); xDot = u(m_rng); theta = u(m_rng); thetaDot = u(m_rng);
    steps = 0;
  }

  // Network input, roughly in [-1, 1].
  Eigen::RowVectorXd Observe() const
  {
    Eigen::RowVectorXd s(stateSize);
    s << x / xLimit, xDot / 3.0, theta / thetaLimit, thetaDot / 3.5;
    return s;
  }

  // extraForce: optional disturbance (newtons) added to the agent's push.
  StepResult Step(int action, double extraForce = 0.0)
  {
    double force = (action == 1 ? forceMag : -forceMag) + extraForce;
    double totalMass = cartMass + poleMass;
    double poleMassLength = poleMass * poleHalfLength;
    double cosT = cos(theta), sinT = sin(theta);

    double temp = (force + poleMassLength * thetaDot * thetaDot * sinT) / totalMass;
    double thetaAcc = (gravity * sinT - cosT * temp) /
                      (poleHalfLength * (4.0 / 3.0 - poleMass * cosT * cosT / totalMass));
    double xAcc = temp - poleMassLength * thetaAcc * cosT / totalMass;

    x += dt * xDot;
    xDot += dt * xAcc;
    theta += dt * thetaDot;
    thetaDot += dt * thetaAcc;
    steps++;

    StepResult r;
    r.terminal = fabs(x) > xLimit || fabs(theta) > thetaLimit;
    r.truncated = !r.terminal && steps >= maxEpisodeSteps;
    r.reward = 1.0;
    return r;
  }

private:
  std::mt19937 m_rng;
};


// ---------------------------------------------------------------- agent

RL::DqnConfig CartPoleDqnConfig()
{
  RL::DqnConfig cfg;
  cfg.stateSize = stateSize;
  cfg.actionCount = actionCount;
  cfg.gamma = 0.99;
  cfg.learningRate = 5e-4;
  cfg.batchSize = 64;
  cfg.bufferCapacity = 50000;
  cfg.warmup = 1000;
  cfg.epsilonMin = 0.02;
  cfg.epsilonDecaySteps = 20000;
  cfg.targetSyncSteps = 500;
  return cfg;
}

// Rolling mean of the last 100 episode lengths.
struct EpisodeStats
{
  std::deque<int> lengths;
  long episodes = 0;

  void End(int length)
  {
    lengths.push_back(length);
    if (lengths.size() > 100) lengths.pop_front();
    episodes++;
  }

  double MeanLength() const
  {
    if (lengths.empty()) return 0;
    double s = 0;
    for (int l : lengths) s += l;
    return s / lengths.size();
  }
};

// Advances one environment step and learns from it.
void TrainStep(CartPole &env, RL::DqnAgent &agent, EpisodeStats &stats, double extraForce = 0.0)
{
  Eigen::RowVectorXd state = env.Observe();
  int action = agent.Act(state, false);
  StepResult r = env.Step(action, extraForce);

  agent.Remember({state, action, r.reward, env.Observe(), r.terminal});
  agent.Train();

  if (r.terminal || r.truncated) {
    stats.End(env.steps);
    env.Reset();
  }
}

// Mean greedy episode length over fresh episodes (max maxEpisodeSteps).
double Evaluate(RL::DqnAgent &agent, int episodes, unsigned seed = 12345)
{
  CartPole env(seed);
  long total = 0;
  for (int e = 0; e < episodes; e++) {
    env.Reset();
    while (true) {
      StepResult r = env.Step(agent.Act(env.Observe(), true));
      if (r.terminal || r.truncated) break;
    }
    total += env.steps;
  }
  return (double)total / episodes;
}


int RunHeadless(bool train, long count)
{
  RL::DqnAgent agent(CartPoleDqnConfig());

  if (train) {
    // DQN on CartPole tends to oscillate after it first solves the task, so keep
    // the checkpoint with the best greedy score instead of the final weights.
    CartPole env(1);
    EpisodeStats stats;
    double best = -1;
    for (long t = 1; t <= count; t++) {
      TrainStep(env, agent, stats);
      if (t % 5000 == 0) {
        double score = Evaluate(agent, 20, (unsigned)t);   // fresh episodes each check
        if (score > best) {
          best = score;
          agent.Save(modelFile);
        }
        printf("step %7ld | episodes %5ld | epsilon %.3f | last-100 mean length %6.1f | greedy %6.1f | best %6.1f\n",
               t, stats.episodes, agent.epsilon, stats.MeanLength(), score, best);
        fflush(stdout);
      }
    }
    printf("saved best checkpoint to %s\n", modelFile);
    count = 1000;
  }

  if (!agent.Load(modelFile)) {
    fprintf(stderr, "cannot load %s\n", modelFile);
    return 1;
  }
  printf("greedy evaluation over %ld episodes: mean length %.1f / %d\n", count, Evaluate(agent, (int)count), maxEpisodeSteps);
  return 0;
}


// ---------------------------------------------------------------- GUI

const int screenWidth = 800;
const int screenHeight = 450;
const float pixelsPerMeter = 140.0f;
const float trackY = 320.0f;

void DrawCartPole(const CartPole &env, double push)
{
  float cx = screenWidth / 2.0f + (float)env.x * pixelsPerMeter;

  // Track and its limits
  DrawLineEx({0, trackY + 25}, {(float)screenWidth, trackY + 25}, 2, GRAY);
  for (int side = -1; side <= 1; side += 2) {
    float lx = screenWidth / 2.0f + side * (float)CartPole::xLimit * pixelsPerMeter;
    DrawLineEx({lx, trackY - 10}, {lx, trackY + 40}, 3, RED);
  }

  // Cart, wheels and pole
  DrawRectangleRec({cx - 40, trackY - 10, 80, 30}, DARKBLUE);
  DrawCircle((int)cx - 25, (int)trackY + 22, 6, DARKGRAY);
  DrawCircle((int)cx + 25, (int)trackY + 22, 6, DARKGRAY);
  float poleLen = 2 * (float)CartPole::poleHalfLength * pixelsPerMeter;
  Vector2 top = {cx + poleLen * (float)sin(env.theta), trackY - 10 - poleLen * (float)cos(env.theta)};
  DrawLineEx({cx, trackY - 10}, top, 8, ORANGE);
  DrawCircle((int)cx, (int)trackY - 10, 5, BLACK);

  if (push != 0) {   // user disturbance arrow
    float dir = push > 0 ? 1.0f : -1.0f;
    DrawLineEx({cx - dir * 70, trackY + 5}, {cx - dir * 45, trackY + 5}, 4, MAROON);
  }
}

int RunGui()
{
  InitWindow(screenWidth, screenHeight, "CartPole DQN");
  SetTargetFPS(50);   // matches the 0.02 s physics step

  CartPole env((unsigned)std::random_device{}());
  RL::DqnAgent agent(CartPoleDqnConfig());
  bool learning = !agent.Load(modelFile);
  EpisodeStats stats;
  int lastLength = 0;

  while (!WindowShouldClose()) {
    double push = IsKeyDown(KEY_LEFT) ? -5.0 : IsKeyDown(KEY_RIGHT) ? 5.0 : 0.0;

    if (learning) {
      int stepsThisFrame = IsKeyDown(KEY_F) ? 500 : 1;
      for (int i = 0; i < stepsThisFrame; i++) {
        long before = stats.episodes;
        int len = env.steps + 1;
        TrainStep(env, agent, stats, push);
        if (stats.episodes != before) lastLength = len;
      }
    }
    else {
      StepResult r = env.Step(agent.Act(env.Observe(), true), push);
      if (r.terminal || r.truncated) {
        lastLength = env.steps;
        stats.End(env.steps);
        env.Reset();
      }
    }

    BeginDrawing();
      ClearBackground(RAYWHITE);
      DrawCartPole(env, push);
      DrawText(learning ? TextFormat("Learning | episodes %ld | epsilon %.2f | last-100 mean length %.0f",
                                     stats.episodes, agent.epsilon, stats.MeanLength())
                        : TextFormat("Greedy policy (%s) | episodes %ld | mean length %.0f",
                                     modelFile, stats.episodes, stats.MeanLength()),
               10, 10, 20, BLACK);
      DrawText(TextFormat("Step %d / %d   last episode %d", env.steps, maxEpisodeSteps, lastLength), 10, 40, 20, DARKGRAY);
      DrawText(learning ? "Hold F to fast-forward, Left/Right to push the cart" : "Left/Right to push the cart",
               10, 70, 18, DARKGRAY);
    EndDrawing();
  }

  if (learning) agent.Save(modelFile);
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

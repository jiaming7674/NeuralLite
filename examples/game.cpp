#include <raylib.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "network.h"
#include "core.h"
#include "rl/dqn.h"

using namespace Neural;

// Usage:
//   run                  GUI: loads game_model if present and keeps learning live
//                        (hold F to fast-forward training, arrow keys move the goal)
//   run --train N        headless: train N steps from scratch, evaluate, save game_model
//   run --eval  N        headless: evaluate game_model greedily over N episodes

const int screenWidth = 800;
const int screenHeight = 600;
const float playerSize = 20.0f;
const float playerSpeed = 2.0f;
const float playerRotationSpeed = 2.0f;
const float wallThickness = 10.0f;
const float maxDistance = 1000.0f;   // ~ screen diagonal, used to normalise distance
const int maxEpisodeSteps = 1000;
const char *modelFile = "models/game_model";

#define MOVE_LEFT     0x01
#define MOVE_RIGHT    0x02
#define MOVE_FORWARD  0x04
#define MOVE_BACKWORD 0x08

// Turning in place lets the agent reach goals inside its turning circle
// (~57 px when always moving forward), which it otherwise can only orbit.
enum Action { FORWARD, FORWARD_LEFT, FORWARD_RIGHT, TURN_LEFT, TURN_RIGHT, ACTION_COUNT };
const int actionInput[ACTION_COUNT] = {
  MOVE_FORWARD, MOVE_FORWARD | MOVE_LEFT, MOVE_FORWARD | MOVE_RIGHT, MOVE_LEFT, MOVE_RIGHT
};
const int stateSize = 3;   // sin(angle), cos(angle), distance

struct Player
{
  Vector2 position;
  float rotation;   // degrees, kept in [0, 360)
  Vector2 direction;
};

struct Goal
{
  Vector2 position;
  float radius;
};


// ---------------------------------------------------------------- environment

struct StepResult
{
  double reward;
  bool terminal;    // goal reached or wall hit: no bootstrapping from next state
  bool truncated;   // episode hit the step limit: reset, but still bootstrap
  bool reached;
};

class Environment
{
public:
  Player player;
  Goal goal;
  int steps = 0;

  explicit Environment(unsigned int seed) : m_rng(seed) { Reset(); }

  void Reset()
  {
    player.position = (Vector2){screenWidth / 2.0f, screenHeight / 2.0f};
    player.rotation = (float)RandomInt(0, 359);
    player.direction = (Vector2){cosf(player.rotation * DEG2RAD), sinf(player.rotation * DEG2RAD)};

    goal.position = (Vector2){(float)RandomInt(50, screenWidth - 50), (float)RandomInt(50, screenHeight - 50)};
    goal.radius = 10.0f;
    steps = 0;
  }

  // Signed angle from the player's heading to the goal, in [-180, 180].
  float AngleToGoal() const
  {
    float dx = goal.position.x - player.position.x;
    float dy = goal.position.y - player.position.y;
    return remainderf(atan2f(dy, dx) * RAD2DEG - player.rotation, 360.0f);
  }

  float DistanceToGoal() const
  {
    float dx = goal.position.x - player.position.x;
    float dy = goal.position.y - player.position.y;
    return sqrtf(dx * dx + dy * dy);
  }

  // Network input, all features in [-1, 1].
  Eigen::RowVectorXd Observe() const
  {
    float angle = AngleToGoal() * DEG2RAD;
    Eigen::RowVectorXd s(stateSize);
    s << sin(angle), cos(angle), DistanceToGoal() / maxDistance;
    return s;
  }

  StepResult Step(int action)
  {
    float before = DistanceToGoal();
    UpdatePlayer(actionInput[action]);
    steps++;

    StepResult r = {0.0, false, false, false};
    if (GoalReached()) {
      r.reward = 10.0;
      r.terminal = r.reached = true;
    }
    else if (player.position.x <= wallThickness || player.position.x >= screenWidth - wallThickness ||
             player.position.y <= wallThickness || player.position.y >= screenHeight - wallThickness) {
      r.reward = -10.0;
      r.terminal = true;
    }
    else {
      // Progress towards the goal, in [-1, 1] per step, minus a small time cost.
      r.reward = (before - DistanceToGoal()) / playerSpeed - 0.1;
      r.truncated = steps >= maxEpisodeSteps;
    }
    return r;
  }

private:
  std::mt19937 m_rng;

  int RandomInt(int min, int max) { return std::uniform_int_distribution<>(min, max)(m_rng); }

  void UpdatePlayer(int inputAction)
  {
    if (inputAction & MOVE_FORWARD)
    {
      player.position.x += player.direction.x * playerSpeed;
      player.position.y += player.direction.y * playerSpeed;
    }
    else if (inputAction & MOVE_BACKWORD)
    {
      player.position.x -= player.direction.x * playerSpeed;
      player.position.y -= player.direction.y * playerSpeed;
    }

    if (inputAction & MOVE_LEFT)
      player.rotation += playerRotationSpeed;
    if (inputAction & MOVE_RIGHT)
      player.rotation -= playerRotationSpeed;
    player.rotation = fmodf(player.rotation + 360.0f, 360.0f);

    // Update direction
    player.direction.x = cosf(player.rotation * DEG2RAD);
    player.direction.y = sinf(player.rotation * DEG2RAD);

    // Collision Detection
    if (player.position.x < wallThickness)
      player.position.x = wallThickness;
    if (player.position.y < wallThickness)
      player.position.y = wallThickness;
    if (player.position.x > screenWidth - wallThickness)
      player.position.x = screenWidth - wallThickness;
    if (player.position.y > screenHeight - wallThickness)
      player.position.y = screenHeight - wallThickness;
  }

  bool GoalReached() const
  {
    return CheckCollisionCircleRec(goal.position, goal.radius,
                                   (Rectangle){player.position.x - playerSize / 2, player.position.y - playerSize / 2, playerSize, playerSize});
  }
};


// ---------------------------------------------------------------- agent

using RL::DqnAgent;

// Q-network and hyper-parameters for this game (see examples/rl/dqn.h).
RL::DqnConfig GameDqnConfig()
{
  RL::DqnConfig cfg;
  cfg.stateSize = stateSize;
  cfg.actionCount = ACTION_COUNT;
  cfg.buildNetwork = [] {
    Network *net = new Network();
    net->Add(new Fc_Layer(stateSize, 64, ActivationType::TANH));
    net->Add(new Fc_Layer(64, 64, ActivationType::LEAKY_RELU));
    net->Add(new Fc_Layer(64, ACTION_COUNT, ActivationType::NONE));
    return net;
  };
  cfg.gamma = 0.95;
  cfg.learningRate = 1e-3;
  cfg.batchSize = 64;
  cfg.bufferCapacity = 50000;
  cfg.warmup = 1000;
  cfg.epsilonMin = 0.05;
  cfg.epsilonDecaySteps = 30000;
  cfg.targetSyncSteps = 1000;
  return cfg;
}


// ---------------------------------------------------------------- loops

// Rolling statistics over the last 100 episodes.
struct EpisodeStats
{
  std::deque<bool> reached;
  std::deque<double> returns;
  double current = 0;
  long episodes = 0;

  void Add(double reward) { current += reward; }

  void End(bool success)
  {
    reached.push_back(success);
    returns.push_back(current);
    if (reached.size() > 100) { reached.pop_front(); returns.pop_front(); }
    current = 0;
    episodes++;
  }

  double SuccessRate() const
  {
    if (reached.empty()) return 0;
    int n = 0;
    for (bool r : reached) n += r;
    return 100.0 * n / reached.size();
  }

  double MeanReturn() const
  {
    if (returns.empty()) return 0;
    double s = 0;
    for (double r : returns) s += r;
    return s / returns.size();
  }
};

// Advances one environment step and learns from it.
void TrainStep(Environment &env, DqnAgent &agent, EpisodeStats &stats)
{
  Eigen::RowVectorXd state = env.Observe();
  int action = agent.Act(state, false);
  StepResult r = env.Step(action);

  // Observe before any reset so next_state belongs to this episode.
  agent.Remember({state, action, r.reward, env.Observe(), r.terminal});
  agent.Train();

  stats.Add(r.reward);
  if (r.terminal || r.truncated) {
    stats.End(r.reached);
    env.Reset();
  }
}

// Greedy policy over fresh episodes: returns success percentage.
double Evaluate(DqnAgent &agent, int episodes, double *avgSteps)
{
  Environment env(12345);
  int success = 0;
  long steps = 0;
  for (int e = 0; e < episodes; e++) {
    env.Reset();
    while (true) {
      StepResult r = env.Step(agent.Act(env.Observe(), true));
      if (r.reached) { success++; steps += env.steps; }
      if (r.terminal || r.truncated) break;
    }
  }
  if (avgSteps) *avgSteps = success ? (double)steps / success : 0;
  return 100.0 * success / episodes;
}

int RunHeadless(bool train, long count)
{
  DqnAgent agent(GameDqnConfig());

  if (train) {
    Environment env(1);
    EpisodeStats stats;
    for (long t = 1; t <= count; t++) {
      TrainStep(env, agent, stats);
      if (t % 10000 == 0) {
        printf("step %7ld | episodes %6ld | epsilon %.3f | last-100 success %5.1f%% | mean return %7.2f\n",
               t, stats.episodes, agent.epsilon, stats.SuccessRate(), stats.MeanReturn());
        fflush(stdout);
      }
    }
    agent.Save(modelFile);
    printf("saved %s\n", modelFile);
    count = 1000;
  }
  else if (!agent.Load(modelFile)) {
    fprintf(stderr, "cannot load %s\n", modelFile);
    return 1;
  }

  double avgSteps;
  double rate = Evaluate(agent, (int)count, &avgSteps);
  printf("greedy evaluation over %ld episodes: success %.1f%%, avg steps to goal %.0f\n", count, rate, avgSteps);
  return 0;
}


void DrawGame(const Environment &env)
{
  const Player &player = env.player;

  // Draw walls
  DrawRectangle(0, 0, screenWidth, wallThickness, GRAY);
  DrawRectangle(0, screenHeight - wallThickness, screenWidth, wallThickness, GRAY);
  DrawRectangle(0, 0, wallThickness, screenHeight, GRAY);
  DrawRectangle(screenWidth - wallThickness, 0, wallThickness, screenHeight, GRAY);

  // 繪製玩家
  DrawRectanglePro(
      (Rectangle){player.position.x, player.position.y, playerSize, playerSize},
      (Vector2){playerSize / 2, playerSize / 2},
      player.rotation,
      BLUE);

  // 繪製玩家方向
  DrawLineEx(player.position,
             (Vector2){player.position.x + player.direction.x * 30, player.position.y + player.direction.y * 30},
             3, RED);

  // 繪製目標
  DrawCircleV(env.goal.position, env.goal.radius, GREEN);
}

int RunGui()
{
  InitWindow(screenWidth, screenHeight, "AI Training Environment");
  SetTargetFPS(60);

  RenderTexture2D renderTexture = LoadRenderTexture(screenWidth, screenHeight);

  Environment env((unsigned int)std::random_device{}());
  DqnAgent agent(GameDqnConfig());
  if (agent.Load(modelFile)) {
    agent.epsilon = 0.05;
    agent.trainSteps = 30000;   // skip the exploration schedule for a trained model
  }
  EpisodeStats stats;

  while (!WindowShouldClose())
  {
    // Move the goal by hand to test tracking.
    if (IsKeyDown(KEY_LEFT))       env.goal.position.x -= 2;
    else if (IsKeyDown(KEY_RIGHT)) env.goal.position.x += 2;

    if (IsKeyDown(KEY_UP))         env.goal.position.y += 2;
    else if (IsKeyDown(KEY_DOWN))  env.goal.position.y -= 2;

    int stepsThisFrame = IsKeyDown(KEY_F) ? 200 : 1;
    for (int i = 0; i < stepsThisFrame; i++) {
      TrainStep(env, agent, stats);
    }

    BeginTextureMode(renderTexture);
      ClearBackground(RAYWHITE);
      DrawGame(env);
    EndTextureMode();

    BeginDrawing();
      ClearBackground(RAYWHITE);
      DrawTextureEx(renderTexture.texture, (Vector2){0, 0}, 0, 1.0, RAYWHITE);
      DrawText(("Angle to Goal: " + std::to_string(static_cast<int>(env.AngleToGoal())) + "°").c_str(), 10, 10, 20, BLACK);
      DrawText(("Distance to Goal: " + std::to_string(static_cast<int>(env.DistanceToGoal()))).c_str(), 10, 40, 20, BLACK);
      DrawText(TextFormat("Episodes: %ld  Success(last 100): %.0f%%  Epsilon: %.2f",
                          stats.episodes, stats.SuccessRate(), agent.epsilon), 10, 70, 20, RED);
      DrawText("Hold F to fast-forward training", 10, 100, 20, DARKGRAY);
    EndDrawing();
  }

  agent.Save(modelFile);

  UnloadRenderTexture(renderTexture);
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

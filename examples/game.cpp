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
const char *modelFile = "game_model";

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

struct Experience
{
  Eigen::RowVectorXd state;
  int action;
  double reward;
  Eigen::RowVectorXd next_state;
  bool terminal;
};

// Fixed-size ring buffer of transitions.
class ReplayBuffer
{
private:
  std::vector<Experience> m_buffer;
  size_t m_capacity;
  size_t m_next = 0;

public:
  explicit ReplayBuffer(size_t capacity) : m_capacity(capacity) { m_buffer.reserve(capacity); }

  void Add(const Experience &exp)
  {
    if (m_buffer.size() < m_capacity) m_buffer.push_back(exp);
    else m_buffer[m_next] = exp;
    m_next = (m_next + 1) % m_capacity;
  }

  const Experience &Sample() const
  {
    return m_buffer[std::uniform_int_distribution<size_t>(0, m_buffer.size() - 1)(Core::Rng())];
  }

  size_t Size() const { return m_buffer.size(); }
};


// Double DQN with a periodically synced target network.
class DqnAgent
{
public:
  double epsilon = 1.0;
  long trainSteps = 0;

  DqnAgent() : m_online(BuildNetwork()), m_target(BuildNetwork()), m_buffer(50000)
  {
    m_online->UseOptimizer(new Adam());
    m_target->CopyParametersFrom(*m_online);
  }

  static std::unique_ptr<Network> BuildNetwork()
  {
    std::unique_ptr<Network> net(new Network());
    net->Add(new Fc_Layer(stateSize, 64, ActivationType::TANH));
    net->Add(new Fc_Layer(64, 64, ActivationType::LEAKY_RELU));
    net->Add(new Fc_Layer(64, ACTION_COUNT, ActivationType::NONE));
    net->Use(new Mse());
    return net;
  }

  int Act(const Eigen::RowVectorXd &state, bool greedy)
  {
    if (!greedy && std::uniform_real_distribution<>(0, 1)(Core::Rng()) < epsilon) {
      return std::uniform_int_distribution<>(0, ACTION_COUNT - 1)(Core::Rng());
    }
    Eigen::Index best;
    m_online->PredictBatch(state).row(0).maxCoeff(&best);
    return (int)best;
  }

  void Remember(const Experience &exp) { m_buffer.Add(exp); }

  // One gradient step on a replay mini-batch.
  void Train()
  {
    if (m_buffer.Size() < warmup) return;

    std::vector<const Experience*> batch(batchSize);
    Eigen::MatrixXd states(batchSize, stateSize), next_states(batchSize, stateSize);
    for (int i = 0; i < batchSize; i++) {
      batch[i] = &m_buffer.Sample();
      states.row(i) = batch[i]->state;
      next_states.row(i) = batch[i]->next_state;
    }

    // Targets equal current predictions except for the action taken, so only
    // that output receives a gradient.
    Eigen::MatrixXd targets = m_online->PredictBatch(states);
    Eigen::MatrixXd next_online = m_online->PredictBatch(next_states);
    Eigen::MatrixXd next_target = m_target->PredictBatch(next_states);

    for (int i = 0; i < batchSize; i++) {
      double y = batch[i]->reward;
      if (!batch[i]->terminal) {
        Eigen::Index best;
        next_online.row(i).maxCoeff(&best);           // online net picks the action,
        y += gamma * next_target(i, best);            // target net evaluates it
      }
      targets(i, batch[i]->action) = y;
    }

    m_online->Fit(states, targets, 1, learningRate, batchSize, 0);

    trainSteps++;
    epsilon = std::max(epsilonMin, 1.0 - (1.0 - epsilonMin) * trainSteps / epsilonDecaySteps);
    if (trainSteps % targetSyncSteps == 0) {
      m_target->CopyParametersFrom(*m_online);
    }
  }

  void Save() { m_online->SaveModel(modelFile); }

  bool Load()
  {
    std::ifstream probe(modelFile);
    if (!probe) return false;
    probe.close();

    Network *loaded = Network::LoadModel(modelFile);
    if (loaded == nullptr) return false;
    m_online.reset(loaded);
    m_online->UseOptimizer(new Adam());
    m_target->CopyParametersFrom(*m_online);
    return true;
  }

private:
  static constexpr double gamma = 0.95;
  static constexpr double learningRate = 1e-3;
  static constexpr int batchSize = 64;
  static constexpr size_t warmup = 1000;
  static constexpr double epsilonMin = 0.05;
  static constexpr double epsilonDecaySteps = 30000;
  static constexpr long targetSyncSteps = 1000;

  std::unique_ptr<Network> m_online;
  std::unique_ptr<Network> m_target;
  ReplayBuffer m_buffer;
};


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
  DqnAgent agent;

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
    agent.Save();
    printf("saved %s\n", modelFile);
    count = 1000;
  }
  else if (!agent.Load()) {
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
  DqnAgent agent;
  if (agent.Load()) {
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

  agent.Save();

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

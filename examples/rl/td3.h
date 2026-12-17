#ifndef __RL_TD3_H__
#define __RL_TD3_H__

// TD3 (Twin Delayed DDPG, Fujimoto et al. 2018) for continuous actions (header-only).
// Actions are handled in [-1, 1]; scale them to the environment's range yourself.

#include <algorithm>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "network.h"
#include "core.h"
#include "replay_buffer.h"

namespace RL
{
  struct ContinuousExperience
  {
    Eigen::RowVectorXd state;
    Eigen::RowVectorXd action;   // in [-1, 1]
    double reward;
    Eigen::RowVectorXd next_state;
    bool terminal;               // true end of the episode: no bootstrapping
  };

  struct Td3Config
  {
    int stateSize = 0;
    int actionSize = 0;
    int hidden = 128;                 // units in each of the two hidden layers

    double gamma = 0.99;
    double actorLearningRate = 1e-3;
    double criticLearningRate = 1e-3;
    double tau = 0.005;               // target-network Polyak rate
    int batchSize = 128;
    size_t bufferCapacity = 200000;
    size_t warmup = 2000;             // uniform-random actions before the actor takes over
    double explorationNoise = 0.1;    // std of Gaussian noise added to the actor when acting
    double targetNoise = 0.2;         // target policy smoothing noise std ...
    double targetNoiseClip = 0.5;     // ... clipped to this range
    int policyDelay = 2;              // critic updates per actor / target update
  };


  class Td3Agent
  {
  public:
    long trainSteps = 0;
    // Uniform-random actions until the buffer holds `warmup` transitions. Turn off when
    // fine-tuning a trained actor: its own (noisy) actions are far more useful data.
    bool randomWarmup = true;
    // false: Train() only fits the critics (to the current target actor). Use it after
    // PretrainActor() so the critics learn that policy's values before they steer it.
    bool actorUpdates = true;

    explicit Td3Agent(const Td3Config &config)
      : m_cfg(config), m_buffer(config.bufferCapacity)
    {
      m_actor.reset(BuildActor());
      m_actorTarget.reset(BuildActor());
      for (int i = 0; i < 2; i++) {
        m_critic[i].reset(BuildCritic());
        m_criticTarget[i].reset(BuildCritic());
      }
      UseAdam();
      SyncTargets();
    }

    const Td3Config &Config() const { return m_cfg; }

    // Deterministic policy, or with Gaussian exploration noise (uniform random during warm-up).
    Eigen::RowVectorXd Act(const Eigen::RowVectorXd &state, bool explore)
    {
      if (explore && randomWarmup && m_buffer.Size() < m_cfg.warmup) {
        return Eigen::RowVectorXd(Neural::Core::RandomMatrix(1, m_cfg.actionSize, -1, 1));
      }
      Eigen::RowVectorXd a = m_actor->PredictBatch(state).row(0);
      if (explore) {
        std::normal_distribution<double> noise(0.0, m_cfg.explorationNoise);
        for (int i = 0; i < a.size(); i++) a(i) += noise(Neural::Core::Rng());
        a = a.cwiseMax(-1.0).cwiseMin(1.0);
      }
      return a;
    }

    void Remember(const ContinuousExperience &exp) { m_buffer.Add(exp); }

    // One TD3 update on a replay mini-batch.
    void Train()
    {
      if (m_buffer.Size() < m_cfg.warmup) return;

      const int n = m_cfg.batchSize, S = m_cfg.stateSize, A = m_cfg.actionSize;
      Eigen::MatrixXd states(n, S), actions(n, A), next_states(n, S);
      Eigen::VectorXd rewards(n), notDone(n);
      for (int i = 0; i < n; i++) {
        const ContinuousExperience &e = m_buffer.Sample();
        states.row(i) = e.state;
        actions.row(i) = e.action;
        next_states.row(i) = e.next_state;
        rewards(i) = e.reward;
        notDone(i) = e.terminal ? 0.0 : 1.0;
      }

      // Target policy smoothing: clipped noise on the target actor's action.
      Eigen::MatrixXd next_actions = m_actorTarget->PredictBatch(next_states);
      std::normal_distribution<double> noise(0.0, m_cfg.targetNoise);
      for (int i = 0; i < next_actions.size(); i++) {
        double e = std::clamp(noise(Neural::Core::Rng()), -m_cfg.targetNoiseClip, m_cfg.targetNoiseClip);
        next_actions(i) = std::clamp(next_actions(i) + e, -1.0, 1.0);
      }

      // Clipped double-Q target: y = r + gamma * min(Q1', Q2').
      Eigen::MatrixXd next_sa = Concat(next_states, next_actions);
      Eigen::VectorXd q1 = m_criticTarget[0]->PredictBatch(next_sa).col(0);
      Eigen::VectorXd q2 = m_criticTarget[1]->PredictBatch(next_sa).col(0);
      Eigen::MatrixXd y = rewards + m_cfg.gamma * (notDone.array() * q1.cwiseMin(q2).array()).matrix();

      Eigen::MatrixXd sa = Concat(states, actions);
      for (int i = 0; i < 2; i++) {
        m_critic[i]->Fit(sa, y, 1, m_cfg.criticLearningRate, n, 0);
      }

      trainSteps++;
      if (!actorUpdates) {
        for (int i = 0; i < 2; i++) m_criticTarget[i]->SoftUpdateFrom(*m_critic[i], m_cfg.tau);
        return;
      }
      if (trainSteps % m_cfg.policyDelay != 0) return;

      // Deterministic policy gradient: maximise Q1(s, actor(s)).
      // dL/dQ = -1/n for L = -mean(Q); the critic passes it back to its action inputs
      // (without updating itself), and the actor back-propagates that into its weights.
      Eigen::MatrixXd pi = m_actor->PredictBatch(states);
      m_critic[0]->PredictBatch(Concat(states, pi));
      Eigen::MatrixXd dQ = Eigen::MatrixXd::Constant(n, 1, -1.0 / n);
      Eigen::MatrixXd dAction = m_critic[0]->InputGradient(dQ).rightCols(A);
      m_actor->Backward(dAction, m_cfg.actorLearningRate);

      m_actorTarget->SoftUpdateFrom(*m_actor, m_cfg.tau);
      for (int i = 0; i < 2; i++) {
        m_criticTarget[i]->SoftUpdateFrom(*m_critic[i], m_cfg.tau);
      }
    }

    // Behaviour cloning: fit the actor to demonstration actions (rows of `actions` in
    // (-1, 1)) by mean squared error; the target actor is synced to it. Returns the loss.
    double PretrainActor(const Eigen::MatrixXd &states, const Eigen::MatrixXd &actions,
                         int epochs, double learningRate, int batchSize = 256)
    {
      m_actor->Fit(states, actions, epochs, learningRate, batchSize, 0);
      m_actorTarget->CopyParametersFrom(*m_actor);
      return m_actor->Evaluate(states, actions);
    }

    // The first critic's value of an action (for display).
    double Q(const Eigen::RowVectorXd &state, const Eigen::RowVectorXd &action)
    {
      Eigen::MatrixXd sa(1, state.size() + action.size());
      sa << state, action;
      return m_critic[0]->PredictBatch(sa)(0, 0);
    }

    size_t BufferSize() const { return m_buffer.Size(); }

    // Writes <prefix>_actor, <prefix>_critic1, <prefix>_critic2.
    void Save(const std::string &prefix)
    {
      m_actor->SaveModel(prefix + "_actor");
      m_critic[0]->SaveModel(prefix + "_critic1");
      m_critic[1]->SaveModel(prefix + "_critic2");
    }

    // Loads the actor (required) and the critics (optional, needed to keep training well).
    bool Load(const std::string &prefix)
    {
      Neural::Network *actor = LoadIfExists(prefix + "_actor");
      if (actor == nullptr) return false;
      m_actor.reset(actor);
      for (int i = 0; i < 2; i++) {
        Neural::Network *critic = LoadIfExists(prefix + "_critic" + std::to_string(i + 1));
        if (critic) m_critic[i].reset(critic);
      }
      UseAdam();
      SyncTargets();
      return true;
    }

  private:
    Td3Config m_cfg;
    std::unique_ptr<Neural::Network> m_actor, m_actorTarget;
    std::unique_ptr<Neural::Network> m_critic[2], m_criticTarget[2];
    ReplayBuffer<ContinuousExperience> m_buffer;

    static Eigen::MatrixXd Concat(const Eigen::MatrixXd &a, const Eigen::MatrixXd &b)
    {
      Eigen::MatrixXd ab(a.rows(), a.cols() + b.cols());
      ab << a, b;
      return ab;
    }

    static Neural::Network *LoadIfExists(const std::string &path)
    {
      std::ifstream probe(path);
      if (!probe) return nullptr;
      probe.close();
      return Neural::Network::LoadModel(path);
    }

    Neural::Network *BuildActor() const
    {
      using namespace Neural;
      Network *net = new Network();
      net->Add(new Fc_Layer(m_cfg.stateSize, m_cfg.hidden, ActivationType::RELU));
      net->Add(new Fc_Layer(m_cfg.hidden, m_cfg.hidden, ActivationType::RELU));
      net->Add(new Fc_Layer(m_cfg.hidden, m_cfg.actionSize, ActivationType::TANH));
      net->Use(new Mse());
      return net;
    }

    Neural::Network *BuildCritic() const
    {
      using namespace Neural;
      Network *net = new Network();
      net->Add(new Fc_Layer(m_cfg.stateSize + m_cfg.actionSize, m_cfg.hidden, ActivationType::RELU));
      net->Add(new Fc_Layer(m_cfg.hidden, m_cfg.hidden, ActivationType::RELU));
      net->Add(new Fc_Layer(m_cfg.hidden, 1, ActivationType::NONE));
      net->Use(new Mse());
      return net;
    }

    void UseAdam()
    {
      m_actor->UseOptimizer(new Neural::Adam());
      for (int i = 0; i < 2; i++) m_critic[i]->UseOptimizer(new Neural::Adam());
    }

    void SyncTargets()
    {
      m_actorTarget->CopyParametersFrom(*m_actor);
      for (int i = 0; i < 2; i++) m_criticTarget[i]->CopyParametersFrom(*m_critic[i]);
    }
  };
}

#endif

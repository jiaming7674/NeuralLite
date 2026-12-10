#ifndef __RL_DQN_H__
#define __RL_DQN_H__

// Double DQN agent shared by the reinforcement-learning examples (header-only).

#include <algorithm>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "network.h"
#include "core.h"

namespace RL
{
  struct Experience
  {
    Eigen::RowVectorXd state;
    int action;
    double reward;
    Eigen::RowVectorXd next_state;
    bool terminal;   // true end of the episode: no bootstrapping from next_state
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
      return m_buffer[std::uniform_int_distribution<size_t>(0, m_buffer.size() - 1)(Neural::Core::Rng())];
    }

    size_t Size() const { return m_buffer.size(); }
  };


  struct DqnConfig
  {
    int stateSize = 0;
    int actionCount = 0;

    // Builds the Q-network (stateSize -> actionCount, linear output). Leave empty for
    // the default: two 64-unit ReLU hidden layers.
    std::function<Neural::Network*()> buildNetwork;

    double gamma = 0.99;
    double learningRate = 1e-3;
    int batchSize = 64;
    size_t bufferCapacity = 50000;
    size_t warmup = 1000;               // transitions collected before training starts
    double epsilonMin = 0.05;
    double epsilonDecaySteps = 30000;   // training steps for epsilon to fall from 1 to epsilonMin
    long targetSyncSteps = 1000;        // training steps between target-network syncs
  };


  // Double DQN with a periodically synced target network.
  class DqnAgent
  {
  public:
    double epsilon = 1.0;
    long trainSteps = 0;

    explicit DqnAgent(const DqnConfig &config)
      : m_cfg(config), m_online(Build()), m_target(Build()), m_buffer(config.bufferCapacity)
    {
      m_online->UseOptimizer(new Neural::Adam());
      m_target->CopyParametersFrom(*m_online);
    }

    const DqnConfig &Config() const { return m_cfg; }

    int Act(const Eigen::RowVectorXd &state, bool greedy)
    {
      if (!greedy && std::uniform_real_distribution<>(0, 1)(Neural::Core::Rng()) < epsilon) {
        return std::uniform_int_distribution<>(0, m_cfg.actionCount - 1)(Neural::Core::Rng());
      }
      Eigen::Index best;
      m_online->PredictBatch(state).row(0).maxCoeff(&best);
      return (int)best;
    }

    Eigen::RowVectorXd QValues(const Eigen::RowVectorXd &state) { return m_online->PredictBatch(state).row(0); }

    void Remember(const Experience &exp) { m_buffer.Add(exp); }

    // One gradient step on a replay mini-batch.
    void Train()
    {
      if (m_buffer.Size() < m_cfg.warmup) return;

      const int n = m_cfg.batchSize;
      std::vector<const Experience*> batch(n);
      Eigen::MatrixXd states(n, m_cfg.stateSize), next_states(n, m_cfg.stateSize);
      for (int i = 0; i < n; i++) {
        batch[i] = &m_buffer.Sample();
        states.row(i) = batch[i]->state;
        next_states.row(i) = batch[i]->next_state;
      }

      // Targets equal current predictions except for the action taken, so only
      // that output receives a gradient.
      Eigen::MatrixXd targets = m_online->PredictBatch(states);
      Eigen::MatrixXd next_online = m_online->PredictBatch(next_states);
      Eigen::MatrixXd next_target = m_target->PredictBatch(next_states);

      for (int i = 0; i < n; i++) {
        double y = batch[i]->reward;
        if (!batch[i]->terminal) {
          Eigen::Index best;
          next_online.row(i).maxCoeff(&best);           // online net picks the action,
          y += m_cfg.gamma * next_target(i, best);      // target net evaluates it
        }
        targets(i, batch[i]->action) = y;
      }

      m_online->Fit(states, targets, 1, m_cfg.learningRate, n, 0);

      trainSteps++;
      epsilon = std::max(m_cfg.epsilonMin,
                         1.0 - (1.0 - m_cfg.epsilonMin) * trainSteps / m_cfg.epsilonDecaySteps);
      if (trainSteps % m_cfg.targetSyncSteps == 0) {
        m_target->CopyParametersFrom(*m_online);
      }
    }

    void Save(const std::string &path) { m_online->SaveModel(path); }

    bool Load(const std::string &path)
    {
      std::ifstream probe(path);
      if (!probe) return false;
      probe.close();

      Neural::Network *loaded = Neural::Network::LoadModel(path);
      if (loaded == nullptr) return false;
      m_online.reset(loaded);
      m_online->UseOptimizer(new Neural::Adam());
      m_target->CopyParametersFrom(*m_online);
      return true;
    }

  private:
    DqnConfig m_cfg;
    std::unique_ptr<Neural::Network> m_online;
    std::unique_ptr<Neural::Network> m_target;
    ReplayBuffer m_buffer;

    Neural::Network *Build() const
    {
      Neural::Network *net;
      if (m_cfg.buildNetwork) {
        net = m_cfg.buildNetwork();
      }
      else {
        using namespace Neural;
        net = new Network();
        net->Add(new Fc_Layer(m_cfg.stateSize, 64, ActivationType::RELU));
        net->Add(new Fc_Layer(64, 64, ActivationType::RELU));
        net->Add(new Fc_Layer(64, m_cfg.actionCount, ActivationType::NONE));
      }
      net->Use(new Neural::Mse());
      return net;
    }
  };
}

#endif

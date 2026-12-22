#ifndef __RL_TD3_H__
#define __RL_TD3_H__

// TD3 (Twin Delayed DDPG, Fujimoto et al. 2018) for continuous actions (header-only).
// Actions are handled in [-1, 1]; scale them to the environment's range yourself.

#include <algorithm>
#include <cmath>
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
    Neural::RowVec state;
    Neural::RowVec action;   // in [-1, 1]
    double reward;
    Neural::RowVec next_state;
    bool terminal;               // true end of the episode: no bootstrapping
    double anchorScale = 1.0;    // per-transition multiplier on anchorWeight (1 = full, 0 = free)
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

    // Actor regularisation (0 = off, plain TD3). The critic is a poor teacher of smoothness:
    // a policy can settle into chattering between the action limits, where tanh leaves
    // almost no gradient to get out again.
    double actorSmooth = 0.0;         // weight of |actor(s) - actor(s')|^2 (s' = the next state)
    double actorSaturation = 0.0;     // weight of (|z| - saturationLimit)^2, z = input of the tanh
    double saturationLimit = 2.5;     // tanh(2.5) = 0.987

    // Fine-tuning without forgetting: weight of |actor(s) - anchor(s)|^2, where the anchor is
    // a frozen copy of the actor taken by SetAnchor(). The Q term is then divided by the
    // batch's mean |Q| (as in TD3+BC), so the weight means the same whatever the reward scale.
    double anchorWeight = 0.0;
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

    // Freezes the current actor as the anchor (see Td3Config::anchorWeight).
    void SetAnchor()
    {
      m_anchor.reset(BuildActor());
      m_anchor->CopyParametersFrom(*m_actor);
    }
    void SetAnchorWeight(double w) { m_cfg.anchorWeight = w; }

    // Deterministic policy, or with Gaussian exploration noise (uniform random during warm-up).
    Neural::RowVec Act(const Neural::RowVec &state, bool explore)
    {
      if (explore && randomWarmup && m_buffer.Size() < m_cfg.warmup) {
        return Neural::RowVec(Neural::Core::RandomMatrix(1, m_cfg.actionSize, -1, 1));
      }
      Neural::RowVec a = m_actor->PredictBatch(state).row(0);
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
      Neural::Mat states(n, S), actions(n, A), next_states(n, S);
      Neural::ColVec rewards(n), notDone(n), anchorScales(n);
      for (int i = 0; i < n; i++) {
        const ContinuousExperience &e = m_buffer.Sample();
        states.row(i) = e.state;
        actions.row(i) = e.action;
        next_states.row(i) = e.next_state;
        rewards(i) = e.reward;
        notDone(i) = e.terminal ? 0.0 : 1.0;
        anchorScales(i) = e.anchorScale;
      }

      // Target policy smoothing: clipped noise on the target actor's action.
      Neural::Mat next_actions = m_actorTarget->PredictBatch(next_states);
      std::normal_distribution<double> noise(0.0, m_cfg.targetNoise);
      for (int i = 0; i < next_actions.size(); i++) {
        double e = std::clamp(noise(Neural::Core::Rng()), -m_cfg.targetNoiseClip, m_cfg.targetNoiseClip);
        next_actions(i) = std::clamp(next_actions(i) + e, -1.0, 1.0);
      }

      // Clipped double-Q target: y = r + gamma * min(Q1', Q2').
      Neural::Mat next_sa = Concat(next_states, next_actions);
      Neural::ColVec q1 = m_criticTarget[0]->PredictBatch(next_sa).col(0);
      Neural::ColVec q2 = m_criticTarget[1]->PredictBatch(next_sa).col(0);
      Neural::Mat y = rewards + m_cfg.gamma * (notDone.array() * q1.cwiseMin(q2).array()).matrix();

      Neural::Mat sa = Concat(states, actions);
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
      Neural::Mat piNext;
      if (m_cfg.actorSmooth > 0) piNext = m_actor->PredictBatch(next_states);
      Neural::Mat pi = m_actor->PredictBatch(states);   // last: Backward() needs its inputs
      Neural::Mat q = m_critic[0]->PredictBatch(Concat(states, pi));
      const bool anchored = m_anchor && m_cfg.anchorWeight > 0;
      double scale = anchored ? 1.0 / std::max(1e-3, (double)q.cwiseAbs().mean()) : 1.0;
      Neural::Mat dQ = Neural::Mat::Constant(n, 1, -scale / n);
      Neural::Mat dAction = m_critic[0]->InputGradient(dQ).rightCols(A);
      if (anchored) dAction += (2 * m_cfg.anchorWeight / n) * (anchorScales.asDiagonal() * (pi - m_anchor->PredictBatch(states)));
      if (m_cfg.actorSmooth > 0) {
        Neural::ColVec smoothMask = notDone.cwiseProduct(anchorScales);
        dAction += (2 * m_cfg.actorSmooth / n) * (smoothMask.asDiagonal() * (pi - piNext));
      }
      if (m_cfg.actorSaturation > 0) {
        // the output nearest to 1 that Scalar can tell from it (see Tanh::ComputeDerivative)
        const double limit = 1.0 - Eigen::NumTraits<Neural::Scalar>::epsilon();
        for (int i = 0; i < pi.size(); i++) {
          double a = std::clamp((double)pi(i), -limit, limit), z = std::atanh(a);
          double excess = std::fabs(z) - m_cfg.saturationLimit;
          // divided by tanh' = 1 - a^2, which back-propagation multiplies in again: the
          // gradient arrives at z undiminished however saturated the output is
          if (excess > 0) dAction(i) += 2 * m_cfg.actorSaturation / n * std::copysign(excess, z) / (1 - a * a);
        }
      }
      m_actor->Backward(dAction, m_cfg.actorLearningRate);

      m_actorTarget->SoftUpdateFrom(*m_actor, m_cfg.tau);
      for (int i = 0; i < 2; i++) {
        m_criticTarget[i]->SoftUpdateFrom(*m_critic[i], m_cfg.tau);
      }
    }

    // Behaviour cloning: fit the actor to demonstration actions (rows of `actions` in
    // (-1, 1)) by mean squared error; the target actor is synced to it. Returns the loss.
    double PretrainActor(const Neural::Mat &states, const Neural::Mat &actions,
                         int epochs, double learningRate, int batchSize = 256)
    {
      m_actor->Fit(states, actions, epochs, learningRate, batchSize, 0);
      m_actorTarget->CopyParametersFrom(*m_actor);
      return m_actor->Evaluate(states, actions);
    }

    // The first critic's value of an action (for display).
    double Q(const Neural::RowVec &state, const Neural::RowVec &action)
    {
      Neural::Mat sa(1, state.size() + action.size());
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

    // A model saved with a smaller state is widened: the new state values (appended at the
    // end of the state) get zero weights, so it behaves as before until trained further.
    // Loads the actor (required) and the critics (optional, needed to keep training well).
    bool Load(const std::string &prefix)
    {
      Neural::Network *actor = LoadIfExists(prefix + "_actor");
      if (actor == nullptr) return false;
      auto *first = dynamic_cast<Neural::Fc_Layer *>(actor->GetLayer(0));
      m_loadedStateSize = first ? (int)first->Weights().rows() : 0;
      if (!WidenState(actor, 0)) { delete actor; return false; }
      m_actor.reset(actor);
      for (int i = 0; i < 2; i++) {
        Neural::Network *critic = LoadIfExists(prefix + "_critic" + std::to_string(i + 1));
        if (critic && !WidenState(critic, m_cfg.actionSize)) { delete critic; critic = nullptr; }
        if (critic) m_critic[i].reset(critic);
      }
      UseAdam();
      SyncTargets();
      return true;
    }

    // State size of the file last given to Load(), before widening.
    int LoadedStateSize() const { return m_loadedStateSize; }

  private:
    Td3Config m_cfg;
    int m_loadedStateSize = 0;
    std::unique_ptr<Neural::Network> m_actor, m_actorTarget, m_anchor;
    std::unique_ptr<Neural::Network> m_critic[2], m_criticTarget[2];
    ReplayBuffer<ContinuousExperience> m_buffer;

    static Neural::Mat Concat(const Neural::Mat &a, const Neural::Mat &b)
    {
      Neural::Mat ab(a.rows(), a.cols() + b.cols());
      ab << a, b;
      return ab;
    }

    // Input rows are the state followed by `extra` other inputs (the critics' action).
    bool WidenState(Neural::Network *net, int extra) const
    {
      auto *first = dynamic_cast<Neural::Fc_Layer *>(net->GetLayer(0));
      if (!first) return false;
      Neural::Mat w = first->Weights();
      int have = (int)w.rows() - extra, want = m_cfg.stateSize;
      if (have == want) return true;
      if (have <= 0 || have > want) return false;
      Neural::Mat wide = Neural::Mat::Zero(want + extra, w.cols());
      wide.topRows(have) = w.topRows(have);
      wide.bottomRows(extra) = w.bottomRows(extra);
      first->SetWeights(wide);
      return true;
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

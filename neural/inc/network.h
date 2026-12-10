#ifndef __NETWORK_H__
#define __NETWORK_H__

#include <memory>
#include <vector>
#include <string>
#include "layers/fc_layer.h"
#include "layers/activation_layer.h"
#include "loss.h"

namespace Neural
{
  class Network
  {
    private:
      Loss *m_loss;
      std::vector<Layer*> m_layer;
      std::vector<double> m_error;              // mean loss per epoch
      std::unique_ptr<Optimizer> m_optimizer;   // prototype cloned into each layer

    public:
      Network();
      ~Network();

      // Takes ownership of layer / loss / optimizer pointers.
      void Add(Layer *layer);
      void Use(Loss *l);
      // Gives every layer (including ones added later) its own clone.
      void UseOptimizer(Optimizer* optimizer);

      // x_train / y_train: one sample per row. learning_rate is used by every optimizer.
      void Fit(Eigen::MatrixXd x_train, Eigen::MatrixXd y_train, int epochs, double learning_rate, int batch_size, int verbose = 1);
      // Mean loss over a test set (no parameter updates).
      double Evaluate(const Eigen::MatrixXd& x_test, const Eigen::MatrixXd& y_test);

      // Forward pass for a whole matrix at once: returns samples x outputs.
      // Layers keep this pass's inputs, so Backward / InputGradient can follow it.
      Eigen::MatrixXd PredictBatch(const Eigen::MatrixXd& input_data);
      // Same, split into one 1 x outputs matrix per sample.
      std::vector<Eigen::MatrixXd> Predict(const Eigen::MatrixXd& input_data);

      // Back-propagates dL/d(output) for the last PredictBatch, updating every layer's
      // parameters with learning_rate. Returns dL/d(input). Use it to train with a
      // gradient that doesn't come from the attached Loss (e.g. a policy gradient).
      Eigen::MatrixXd Backward(const Eigen::MatrixXd& output_grad, double learning_rate);
      // dL/d(input) for the last PredictBatch; parameters and optimizer state are untouched.
      Eigen::MatrixXd InputGradient(const Eigen::MatrixXd& output_grad);

      const std::vector<double>& History() const { return m_error; }

      size_t LayerCount() const { return m_layer.size(); }
      Layer* GetLayer(size_t i) const { return m_layer.at(i); }

      // Copies all trainable parameters from a network with the same architecture
      // (e.g. syncing a DQN target network). Optimizer state is not copied.
      void CopyParametersFrom(const Network& other);
      // Target-network Polyak update: params = tau * other + (1 - tau) * params.
      void SoftUpdateFrom(const Network& other, double tau);

      void SaveModel(std::string name);
      static Network* LoadModel(std::string name);
  };
}


#endif

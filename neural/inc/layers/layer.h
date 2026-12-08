#ifndef __LAYER_H__
#define __LAYER_H__

#include <iostream>
#include <fstream>
#include <memory>
#include <Eigen/Dense>

#include "activation.h"
#include "../optimizers/optimizer.h"

namespace Neural
{
  // Tag written before each layer in a saved model.
  enum class LayerType : int
  {
    FC = 1,
    ACTIVATION = 2
  };

  class Layer
  {
    public:
      // Used by layers with trainable parameters; defaults to plain SGD.
      std::unique_ptr<Optimizer> m_optimizer = std::make_unique<Sgd>();

    public:
      Layer() {};
      virtual ~Layer() {}

      virtual LayerType Type() const = 0;

      // input: samples x features (one sample per row)
      virtual Eigen::MatrixXd FeedForward(const Eigen::MatrixXd& input) = 0;
      // output_error: dL/d(output). Updates parameters, returns dL/d(input).
      virtual Eigen::MatrixXd BackPropagation(const Eigen::MatrixXd& output_error, double learning_rate) = 0;
      // Writes the layer body (the LayerType tag is written by Network::SaveModel).
      virtual void SaveLayer(std::ofstream &outfile) = 0;
      // Copies trainable parameters from a layer of the same type and shape.
      virtual void CopyParametersFrom(const Layer& /*other*/) {}
  };
}

#endif

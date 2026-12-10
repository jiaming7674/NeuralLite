#ifndef __FC_LAYER_H__
#define __FC_LAYER_H__

#include "layer.h"

namespace Neural
{
  // Fully connected layer: output = f(input * W + b)
  class Fc_Layer : public Layer
  {
    protected:
      Activation *p_activation;
      Eigen::MatrixXd m_input;
      Eigen::MatrixXd m_net_sum;
      Eigen::MatrixXd m_weights;   // input_size x output_size
      Eigen::MatrixXd m_bias;      // 1 x output_size

    public:
      Fc_Layer(int input_size, int output_size, ActivationType activationType);
      ~Fc_Layer();

      LayerType Type() const override { return LayerType::FC; }

      Eigen::MatrixXd FeedForward(const Eigen::MatrixXd& input_data) override;
      Eigen::MatrixXd BackPropagation(const Eigen::MatrixXd& output_error, double learning_rate) override;

      void SaveLayer(std::ofstream &outfile) override;
      Eigen::MatrixXd InputGradient(const Eigen::MatrixXd& output_error) override;
      void CopyParametersFrom(const Layer& other) override;
      void SoftUpdateFrom(const Layer& other, double tau) override;
      static Fc_Layer* LoadLayer(std::ifstream &infile);
      void SetWeights(const Eigen::MatrixXd &weights);
      void SetBias(const Eigen::MatrixXd &bias);
      const Eigen::MatrixXd& Weights() const { return m_weights; }
      const Eigen::MatrixXd& Bias() const { return m_bias; }
  };
}

#endif

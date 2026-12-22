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
      Mat m_input;
      Mat m_net_sum;
      Mat m_weights;   // input_size x output_size
      Mat m_bias;      // 1 x output_size

    public:
      Fc_Layer(int input_size, int output_size, ActivationType activationType);
      ~Fc_Layer();

      LayerType Type() const override { return LayerType::FC; }

      Mat FeedForward(const Mat& input_data) override;
      Mat BackPropagation(const Mat& output_error, double learning_rate) override;

      void SaveLayer(std::ofstream &outfile) override;
      Mat InputGradient(const Mat& output_error) override;
      void CopyParametersFrom(const Layer& other) override;
      void SoftUpdateFrom(const Layer& other, double tau) override;
      static Fc_Layer* LoadLayer(std::ifstream &infile);
      void SetWeights(const Mat &weights);
      void SetBias(const Mat &bias);
      const Mat& Weights() const { return m_weights; }
      const Mat& Bias() const { return m_bias; }
  };
}

#endif

#ifndef __ACTIVATION_LAYER_H__
#define __ACTIVATION_LAYER_H__

#include "layer.h"
#include "activation.h"

namespace Neural
{
  // Stand-alone activation layer (no trainable parameters).
  class Activation_Layer : public Layer
  {
    private:
      Activation *p_activation;
      Mat m_input;

    public:
      explicit Activation_Layer(ActivationType type);
      explicit Activation_Layer(Activation *a);   // takes ownership
      ~Activation_Layer();

      LayerType Type() const override { return LayerType::ACTIVATION; }

      Mat FeedForward(const Mat& input_data) override;
      Mat BackPropagation(const Mat& output_error, double learning_rate) override;

      void SaveLayer(std::ofstream &outfile) override;
      static Activation_Layer* LoadLayer(std::ifstream &infile);
  };
}

#endif

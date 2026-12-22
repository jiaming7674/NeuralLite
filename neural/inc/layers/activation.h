#ifndef __ACTIVATION_H__
#define __ACTIVATION_H__

#include "types.h"
#include <cmath>


namespace Neural
{
  enum class ActivationType
  {
    NONE, SIGMOID, RELU, LEAKY_RELU, ELU, TANH, SOFTMAX
  };

  class Activation {
    public:
      Activation() {};
      virtual ~Activation() {}

      virtual Mat Compute(const Mat& x) = 0;
      // Element-wise derivative f'(x). Only meaningful for element-wise activations.
      virtual Mat ComputeDerivative(const Mat& x) = 0;

      /**
       * Back-propagate through the activation: given x (the pre-activation input)
       * and dL/df(x), return dL/dx. Element-wise activations use f'(x) * grad;
       * activations that mix elements (Softmax) override this with the full Jacobian.
       */
      virtual Mat Backward(const Mat& x, const Mat& grad) {
        return ComputeDerivative(x).array() * grad.array();
      }

      ActivationType getType() {
        return this->m_type;
      }

      protected:
        ActivationType m_type;
  };

  class Sigmoid : public Activation {
    public:
      Sigmoid() {
        m_type = ActivationType::SIGMOID;
      };

      virtual Mat Compute(const Mat& x) {
        return 1.0 / (1.0 + (-x.array()).exp());
      }

      virtual Mat ComputeDerivative(const Mat& x) {
        Mat s = Compute(x);
        return s.array() * (1 - s.array());
      }
  };

  class ReLU : public Activation {
    public:
      ReLU() {
        m_type = ActivationType::RELU;
      };

      virtual Mat Compute(const Mat& x) {
        return x.array().max(0);
      }

      virtual Mat ComputeDerivative(const Mat& x) {
        return (x.array() > 0).cast<Scalar>();
      }
  };

  class LeakyReLU : public Activation {
    private:
      Scalar alpha;

    public:
      LeakyReLU(double alpha = 0.01) : alpha((Scalar)alpha) {
        m_type = ActivationType::LEAKY_RELU;
      };

      virtual Mat Compute(const Mat& x) {
        return (x.array() < 0).select(alpha * x.array(), x.array());
      }

      virtual Mat ComputeDerivative(const Mat& x) {
        return (x.array() < 0).select(Mat::Constant(x.rows(), x.cols(), alpha), Mat::Constant(x.rows(), x.cols(), 1.0));
      }
  };

  class ELU : public Activation {
    private:
      Scalar alpha;

    public:
      ELU(double alpha = 1.0) : alpha((Scalar)alpha) {
        m_type = ActivationType::ELU;
      };

      virtual Mat Compute(const Mat& x) {
        return (x.array() < 0).select(alpha * (x.array().exp() - 1), x.array());
      }

      virtual Mat ComputeDerivative(const Mat& x) {
        return (x.array() < 0).select(alpha * x.array().exp(), Mat::Constant(x.rows(), x.cols(), 1.0));
      }
  };

  class Tanh : public Activation {
    public:
      Tanh() {
        m_type = ActivationType::TANH;
      };

      virtual Mat Compute(const Mat& x) {
        return x.array().tanh();
      }

      virtual Mat ComputeDerivative(const Mat& x) {
        // Not below epsilon: a saturated output rounds to exactly 1, and a slope of 0 would
        // cut it off from every gradient, including one meant to pull it back.
        return (1 - x.array().tanh().square()).max(Eigen::NumTraits<Scalar>::epsilon());
      }
  };

  // Row-wise softmax: each row (sample) is normalised independently.
  class Softmax : public Activation {
    public:
      Softmax() {
        m_type = ActivationType::SOFTMAX;
      };

      virtual Mat Compute(const Mat& x) {
        // Subtract each row's max before exp() to avoid overflow; the result is unchanged.
        Mat exp_x = (x.colwise() - x.rowwise().maxCoeff()).array().exp();
        ColVec sum_exp = exp_x.rowwise().sum();
        return exp_x.array().colwise() / sum_exp.array();
      }

      // Diagonal of the Jacobian only; Backward() below uses the full Jacobian.
      virtual Mat ComputeDerivative(const Mat& x) {
        Mat s = Compute(x);
        return s.array() * (1 - s.array());
      }

      // Full Jacobian-vector product per row: dx = s * (g - sum(g * s)).
      virtual Mat Backward(const Mat& x, const Mat& grad) {
        Arr s = Compute(x).array();
        ColArr dot = (grad.array() * s).rowwise().sum();
        return s * (grad.array().colwise() - dot);
      }
  };

  // Creates the activation for a type; returns nullptr for NONE.
  inline Activation* CreateActivation(ActivationType type) {
    switch (type) {
      case ActivationType::SIGMOID:    return new Sigmoid();
      case ActivationType::RELU:       return new ReLU();
      case ActivationType::LEAKY_RELU: return new LeakyReLU();
      case ActivationType::ELU:        return new ELU();
      case ActivationType::TANH:       return new Tanh();
      case ActivationType::SOFTMAX:    return new Softmax();
      default:                         return nullptr;
    }
  }
}

#endif

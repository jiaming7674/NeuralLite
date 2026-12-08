#ifndef __ACTIVATION_H__
#define __ACTIVATION_H__

#include <Eigen/Dense>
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

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) = 0;
      // Element-wise derivative f'(x). Only meaningful for element-wise activations.
      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) = 0;

      /**
       * Back-propagate through the activation: given x (the pre-activation input)
       * and dL/df(x), return dL/dx. Element-wise activations use f'(x) * grad;
       * activations that mix elements (Softmax) override this with the full Jacobian.
       */
      virtual Eigen::MatrixXd Backward(const Eigen::MatrixXd& x, const Eigen::MatrixXd& grad) {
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

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) {
        return 1.0 / (1.0 + (-x.array()).exp());
      }

      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) {
        Eigen::MatrixXd s = Compute(x);
        return s.array() * (1 - s.array());
      }
  };

  class ReLU : public Activation {
    public:
      ReLU() {
        m_type = ActivationType::RELU;
      };

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) {
        return x.array().max(0);
      }

      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) {
        return (x.array() > 0).cast<double>();
      }
  };

  class LeakyReLU : public Activation {
    private:
      double alpha;

    public:
      LeakyReLU(double alpha = 0.01) : alpha(alpha) {
        m_type = ActivationType::LEAKY_RELU;
      };

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) {
        return (x.array() < 0).select(alpha * x.array(), x.array());
      }

      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) {
        return (x.array() < 0).select(Eigen::MatrixXd::Constant(x.rows(), x.cols(), alpha), Eigen::MatrixXd::Constant(x.rows(), x.cols(), 1.0));
      }
  };

  class ELU : public Activation {
    private:
      double alpha;

    public:
      ELU(double alpha = 1.0) : alpha(alpha) {
        m_type = ActivationType::ELU;
      };

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) {
        return (x.array() < 0).select(alpha * (x.array().exp() - 1), x.array());
      }

      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) {
        return (x.array() < 0).select(alpha * x.array().exp(), Eigen::MatrixXd::Constant(x.rows(), x.cols(), 1.0));
      }
  };

  class Tanh : public Activation {
    public:
      Tanh() {
        m_type = ActivationType::TANH;
      };

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) {
        return x.array().tanh();
      }

      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) {
        return 1-x.array().tanh().pow(2);
      }
  };

  // Row-wise softmax: each row (sample) is normalised independently.
  class Softmax : public Activation {
    public:
      Softmax() {
        m_type = ActivationType::SOFTMAX;
      };

      virtual Eigen::MatrixXd Compute(const Eigen::MatrixXd& x) {
        // Subtract each row's max before exp() to avoid overflow; the result is unchanged.
        Eigen::MatrixXd exp_x = (x.colwise() - x.rowwise().maxCoeff()).array().exp();
        Eigen::VectorXd sum_exp = exp_x.rowwise().sum();
        return exp_x.array().colwise() / sum_exp.array();
      }

      // Diagonal of the Jacobian only; Backward() below uses the full Jacobian.
      virtual Eigen::MatrixXd ComputeDerivative(const Eigen::MatrixXd& x) {
        Eigen::MatrixXd s = Compute(x);
        return s.array() * (1 - s.array());
      }

      // Full Jacobian-vector product per row: dx = s * (g - sum(g * s)).
      virtual Eigen::MatrixXd Backward(const Eigen::MatrixXd& x, const Eigen::MatrixXd& grad) {
        Eigen::ArrayXXd s = Compute(x).array();
        Eigen::ArrayXd dot = (grad.array() * s).rowwise().sum();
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

#ifndef __OPTIMIZER_H__
#define __OPTIMIZER_H__

#include <Eigen/Dense>
#include <cmath>
#include <memory>

namespace Neural
{
  /**
   * Updates one layer's parameters. Each layer owns its own clone, so
   * per-parameter state (e.g. Adam moments) is never shared between layers.
   * The learning rate is supplied by Network::Fit on every step.
   */
  class Optimizer
  {
  public:
    // One optimisation step for a layer's weights and bias.
    virtual void Update(Eigen::MatrixXd &weights, const Eigen::MatrixXd &grad_weights,
                        Eigen::MatrixXd &bias, const Eigen::MatrixXd &grad_bias,
                        double learning_rate) = 0;
    virtual std::unique_ptr<Optimizer> Clone() const = 0;  // fresh instance, no state
    virtual ~Optimizer() {}
  };

  class Sgd : public Optimizer
  {
  public:
    void Update(Eigen::MatrixXd &weights, const Eigen::MatrixXd &grad_weights,
                Eigen::MatrixXd &bias, const Eigen::MatrixXd &grad_bias,
                double learning_rate) override
    {
      weights.noalias() -= learning_rate * grad_weights;
      bias.noalias() -= learning_rate * grad_bias;
    }

    std::unique_ptr<Optimizer> Clone() const override {
      return std::make_unique<Sgd>();
    }
  };

  class Adam : public Optimizer
  {
  private:
    double m_beta1;
    double m_beta2;
    double m_epsilon;
    int m_t;   // step count, incremented once per Update (weights and bias share it)
    Eigen::MatrixXd m_m_weights, m_v_weights;
    Eigen::MatrixXd m_m_bias, m_v_bias;

    void Step(Eigen::MatrixXd &param, const Eigen::MatrixXd &grad,
              Eigen::MatrixXd &m, Eigen::MatrixXd &v, double learning_rate)
    {
      // Initialize momentum and variance
      if (m.size() == 0) {
        m = Eigen::MatrixXd::Zero(param.rows(), param.cols());
        v = Eigen::MatrixXd::Zero(param.rows(), param.cols());
      }

      // Updating momentum and variance
      m = m_beta1 * m + (1 - m_beta1) * grad;
      v = m_beta2 * v + (1 - m_beta2) * grad.array().square().matrix();

      // Bias-corrected momentum and variance
      Eigen::ArrayXXd m_hat = m.array() / (1 - std::pow(m_beta1, m_t));
      Eigen::ArrayXXd v_hat = v.array() / (1 - std::pow(m_beta2, m_t));

      param -= learning_rate * (m_hat / (v_hat.sqrt() + m_epsilon)).matrix();
    }

  public:
    Adam(double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
        : m_beta1(beta1), m_beta2(beta2), m_epsilon(epsilon), m_t(0) {}

    void Update(Eigen::MatrixXd &weights, const Eigen::MatrixXd &grad_weights,
                Eigen::MatrixXd &bias, const Eigen::MatrixXd &grad_bias,
                double learning_rate) override
    {
      m_t++;
      Step(weights, grad_weights, m_m_weights, m_v_weights, learning_rate);
      Step(bias, grad_bias, m_m_bias, m_v_bias, learning_rate);
    }

    std::unique_ptr<Optimizer> Clone() const override {
      return std::make_unique<Adam>(m_beta1, m_beta2, m_epsilon);
    }
  };
}

#endif

#ifndef __OPTIMIZER_H__
#define __OPTIMIZER_H__

#include "types.h"
#include <cmath>
#include <memory>
#ifdef __SSE2__
#include <immintrin.h>
#endif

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
    virtual void Update(Mat &weights, const Mat &grad_weights,
                        Mat &bias, const Mat &grad_bias,
                        double learning_rate) = 0;
    virtual std::unique_ptr<Optimizer> Clone() const = 0;  // fresh instance, no state
    virtual ~Optimizer() {}
  };

  class Sgd : public Optimizer
  {
  public:
    void Update(Mat &weights, const Mat &grad_weights,
                Mat &bias, const Mat &grad_bias,
                double learning_rate) override
    {
      weights.noalias() -= (Scalar)learning_rate * grad_weights;
      bias.noalias() -= (Scalar)learning_rate * grad_bias;
    }

    std::unique_ptr<Optimizer> Clone() const override {
      return std::make_unique<Sgd>();
    }
  };

  /**
   * Treats denormal numbers as zero while in scope. The moments of weights that get no more
   * gradient (dead ReLU units, constant inputs) decay into the denormal range, in single
   * precision within ~1000 steps, where every operation on them is many times slower.
   */
  class FlushDenormals
  {
#ifdef __SSE2__
  private:
    unsigned int m_saved = _mm_getcsr();
  public:
    FlushDenormals() { _mm_setcsr(m_saved | 0x8040); }   // flush-to-zero | denormals-are-zero
    ~FlushDenormals() { _mm_setcsr(m_saved); }
#else
  public:
    FlushDenormals() {}
#endif
    FlushDenormals(const FlushDenormals &) = delete;
    FlushDenormals &operator=(const FlushDenormals &) = delete;
  };

  class Adam : public Optimizer
  {
  private:
    double m_beta1;
    double m_beta2;
    double m_epsilon;
    int m_t;   // step count, incremented once per Update (weights and bias share it)
    Mat m_m_weights, m_v_weights;
    Mat m_m_bias, m_v_bias;

    void Step(Mat &param, const Mat &grad,
              Mat &m, Mat &v, double learning_rate)
    {
      // Initialize momentum and variance
      if (m.size() == 0) {
        m = Mat::Zero(param.rows(), param.cols());
        v = Mat::Zero(param.rows(), param.cols());
      }

      // Updating momentum and variance
      m = (Scalar)m_beta1 * m + (Scalar)(1 - m_beta1) * grad;
      v = (Scalar)m_beta2 * v + (Scalar)(1 - m_beta2) * grad.array().square().matrix();

      // Bias-corrected momentum and variance
      const Scalar mScale = (Scalar)(learning_rate / (1 - std::pow(m_beta1, m_t)));
      const Scalar vScale = (Scalar)(1 / (1 - std::pow(m_beta2, m_t)));
      param.array() -= mScale * m.array() / ((vScale * v.array()).sqrt() + (Scalar)m_epsilon);
    }

  public:
    Adam(double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8)
        : m_beta1(beta1), m_beta2(beta2), m_epsilon(epsilon), m_t(0) {}

    void Update(Mat &weights, const Mat &grad_weights,
                Mat &bias, const Mat &grad_bias,
                double learning_rate) override
    {
      FlushDenormals guard;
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

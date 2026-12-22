#ifndef __LOSS_H__
#define __LOSS_H__

#include "types.h"
#include <algorithm>
#include "layers/activation.h"


namespace Neural
{
  class Loss {
    public:
      Loss() {};
      virtual ~Loss() {}
      virtual double Compute(Mat y_true, Mat y_pred) = 0;
      virtual Mat ComputeDerivative(Mat y_true, Mat y_pred) = 0;
  };

  class Mse : public Loss {
    public:
      Mse() {};
      virtual double Compute(Mat y_true, Mat y_pred) {
        Mat diff = y_true-y_pred;
        return diff.array().pow(2).mean();
      }
      virtual Mat ComputeDerivative(Mat y_true, Mat y_pred) {
        Mat diff = y_pred-y_true;
        return (2*diff)/y_true.size();
      }
  };

  /**
   * Categorical cross-entropy on probabilities (e.g. the output of a Softmax layer).
   * y_true: one-hot rows. Loss is averaged over samples (rows), not over every element.
   */
  class CrossEntropy : public Loss {
    private:
      static constexpr Scalar kEps = Scalar(1e-12);   // keeps log() and 1/p finite

    public:
      CrossEntropy() {};
      virtual double Compute(Mat y_true, Mat y_pred) {
        Arr p = y_pred.array().max(kEps);
        return -(y_true.array() * p.log()).sum() / y_true.rows();
      }
      virtual Mat ComputeDerivative(Mat y_true, Mat y_pred) {
        Arr p = y_pred.array().max(kEps);
        return -(y_true.array() / p) / y_true.rows();
      }
  };

  /**
   * Softmax + cross-entropy fused: y_pred are raw logits (last layer has no activation).
   * The gradient (softmax(z) - y) / N is exact and numerically stable.
   * Apply Softmax yourself when you need probabilities; argmax works on the logits directly.
   */
  class SoftmaxCrossEntropy : public Loss {
    public:
      SoftmaxCrossEntropy() {};
      virtual double Compute(Mat y_true, Mat y_pred) {
        // log-softmax = z - max - log(sum(exp(z - max)))
        Mat shifted = y_pred.colwise() - y_pred.rowwise().maxCoeff();
        ColVec log_sum = shifted.array().exp().rowwise().sum().log();
        Mat log_p = shifted.colwise() - log_sum;
        return -(y_true.array() * log_p.array()).sum() / y_true.rows();
      }
      virtual Mat ComputeDerivative(Mat y_true, Mat y_pred) {
        return (Softmax().Compute(y_pred) - y_true) / y_true.rows();
      }
  };
}

#endif
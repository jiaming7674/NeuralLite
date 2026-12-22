#ifndef __NEURAL_TYPES_H__
#define __NEURAL_TYPES_H__

#include <Eigen/Dense>

namespace Neural
{
  // Number type of every weight, activation and sample. Single precision trains about twice as
  // fast (twice as many values per SIMD instruction, half the memory) and is accurate enough.
  // Build with -DNEURAL_DOUBLE (make PRECISION=double) for finite-difference gradient checks.
  // Learning rates and losses are double in the API; model files always store doubles.
#ifdef NEURAL_DOUBLE
  using Scalar = double;
#else
  using Scalar = float;
#endif

  using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  using RowVec = Eigen::Matrix<Scalar, 1, Eigen::Dynamic>;
  using ColVec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  using Arr = Eigen::Array<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  using ColArr = Eigen::Array<Scalar, Eigen::Dynamic, 1>;
}

#endif

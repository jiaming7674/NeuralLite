#ifndef __CORE_H__
#define __CORE_H__

#include <Eigen/Dense>
#include <random>


namespace Neural
{
  class Core {
    public:
      Core() {};

      // Shared random engine used for weight init and data shuffling.
      // Seeded from std::random_device unless Seed() is called.
      static std::mt19937& Rng();
      static void Seed(unsigned int seed);

      // Matrix with entries uniformly distributed in [min, max].
      static Eigen::MatrixXd RandomMatrix(int rows, int cols, double min, double max);
  };
}

#endif

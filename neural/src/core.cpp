#include "core.h"

using namespace Neural;
using namespace Eigen;


std::mt19937& Core::Rng()
{
  static std::mt19937 rng{std::random_device{}()};
  return rng;
}


void Core::Seed(unsigned int seed)
{
  Rng().seed(seed);
}


MatrixXd Core::RandomMatrix(int rows, int cols, double min, double max)
{
  std::uniform_real_distribution<double> dist(min, max);
  MatrixXd m(rows, cols);
  for (int i = 0; i < m.size(); i++) {
    m.data()[i] = dist(Rng());
  }
  return m;
}

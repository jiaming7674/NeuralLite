#include "layers/activation_layer.h"
#include <stdexcept>

using namespace std;
using namespace Neural;
using namespace Eigen;


Activation_Layer::Activation_Layer(ActivationType type)
  : Activation_Layer(CreateActivation(type))
{
}


Activation_Layer::Activation_Layer(Activation *a)
{
  if (a == nullptr) {
    throw invalid_argument("Activation_Layer needs an activation");
  }
  this->p_activation = a;
}


Activation_Layer::~Activation_Layer()
{
  delete this->p_activation;
}


MatrixXd Activation_Layer::FeedForward(const MatrixXd& input_data)
{
  this->m_input = input_data;
  return this->p_activation->Compute(input_data);
}


MatrixXd Activation_Layer::BackPropagation(const MatrixXd& output_error, double /*learning_rate*/)
{
  return this->p_activation->Backward(this->m_input, output_error);
}


void Activation_Layer::SaveLayer(ofstream &outfile)
{
  ActivationType type = this->p_activation->getType();
  outfile.write(reinterpret_cast<const char*>(&type), sizeof(type));
}


Activation_Layer* Activation_Layer::LoadLayer(ifstream &infile)
{
  ActivationType type;
  infile.read(reinterpret_cast<char*>(&type), sizeof(type));
  return new Activation_Layer(type);
}

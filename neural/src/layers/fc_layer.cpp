#include "layers/fc_layer.h"
#include "core.h"
#include <cmath>
#include <fstream>

using namespace std;
using namespace Neural;
using namespace Eigen;


/**
 * @brief Construct a fully connected layer.
 *
 * Weights use uniform He init (ReLU family) or Xavier/Glorot init (others),
 * biases start at zero.
 */
Fc_Layer::Fc_Layer(int input_size, int output_size, ActivationType activationType)
{
  this->p_activation = CreateActivation(activationType);

  bool relu_like = activationType == ActivationType::RELU ||
                   activationType == ActivationType::LEAKY_RELU ||
                   activationType == ActivationType::ELU;
  double limit = relu_like ? sqrt(6.0 / input_size)
                           : sqrt(6.0 / (input_size + output_size));

  this->m_weights = Core::RandomMatrix(input_size, output_size, -limit, limit);
  this->m_bias = MatrixXd::Zero(1, output_size);
}


Fc_Layer::~Fc_Layer()
{
  delete this->p_activation;
}


MatrixXd Fc_Layer::FeedForward(const MatrixXd& input_data)
{
  this->m_input = input_data;
  this->m_net_sum = (input_data * this->m_weights).rowwise() + this->m_bias.row(0);

  if (p_activation != nullptr)
    return p_activation->Compute(m_net_sum);
  return m_net_sum;
}


/**
 * @brief Back-propagate one batch and update the parameters.
 *
 * output_error is dL/d(output) and already carries the loss's 1/N averaging,
 * so weight and bias gradients are both plain sums over the batch.
 */
MatrixXd Fc_Layer::BackPropagation(const MatrixXd& output_error, double learning_rate)
{
  MatrixXd delta = (this->p_activation != nullptr)
                     ? this->p_activation->Backward(this->m_net_sum, output_error)
                     : output_error;

  MatrixXd input_error = delta * m_weights.transpose();   // before the update
  MatrixXd weight_grad = m_input.transpose() * delta;
  MatrixXd bias_grad = delta.colwise().sum();

  m_optimizer->Update(m_weights, weight_grad, m_bias, bias_grad, learning_rate);

  return input_error;
}


MatrixXd Fc_Layer::InputGradient(const MatrixXd& output_error)
{
  MatrixXd delta = (this->p_activation != nullptr)
                     ? this->p_activation->Backward(this->m_net_sum, output_error)
                     : output_error;
  return delta * m_weights.transpose();
}


void Fc_Layer::SaveLayer(ofstream &outfile)
{
  // write activation type
  ActivationType type = (this->p_activation != nullptr) ? this->p_activation->getType()
                                                        : ActivationType::NONE;
  outfile.write(reinterpret_cast<const char*>(&type), sizeof(type));

  // write the weights of the layer
  int rows = this->m_weights.rows();
  int cols = this->m_weights.cols();
  outfile.write(reinterpret_cast<const char*>(&rows), sizeof(int));
  outfile.write(reinterpret_cast<const char*>(&cols), sizeof(int));
  outfile.write(reinterpret_cast<const char*>(m_weights.data()), rows * cols * sizeof(double));

  // write the bias of the layer
  rows = this->m_bias.rows();
  cols = this->m_bias.cols();
  outfile.write(reinterpret_cast<const char*>(&rows), sizeof(int));
  outfile.write(reinterpret_cast<const char*>(&cols), sizeof(int));
  outfile.write(reinterpret_cast<const char*>(m_bias.data()), rows * cols * sizeof(double));
}


Fc_Layer* Fc_Layer::LoadLayer(ifstream &infile)
{
  ActivationType type;
  infile.read(reinterpret_cast<char*>(&type), sizeof(type));

  int rows, cols;
  infile.read(reinterpret_cast<char*>(&rows), sizeof(int));
  infile.read(reinterpret_cast<char*>(&cols), sizeof(int));

  Fc_Layer *layer = new Fc_Layer(rows, cols, type);

  MatrixXd weights(rows, cols);
  infile.read(reinterpret_cast<char*>(weights.data()), rows * cols * sizeof(double));
  layer->SetWeights(weights);

  infile.read(reinterpret_cast<char*>(&rows), sizeof(int));
  infile.read(reinterpret_cast<char*>(&cols), sizeof(int));

  MatrixXd bias(rows, cols);
  infile.read(reinterpret_cast<char*>(bias.data()), rows * cols * sizeof(double));
  layer->SetBias(bias);

  return layer;
}


void Fc_Layer::CopyParametersFrom(const Layer& other)
{
  const Fc_Layer& o = dynamic_cast<const Fc_Layer&>(other);
  this->m_weights = o.m_weights;
  this->m_bias = o.m_bias;
}


void Fc_Layer::SoftUpdateFrom(const Layer& other, double tau)
{
  const Fc_Layer& o = dynamic_cast<const Fc_Layer&>(other);
  this->m_weights = tau * o.m_weights + (1 - tau) * this->m_weights;
  this->m_bias = tau * o.m_bias + (1 - tau) * this->m_bias;
}


void Fc_Layer::SetWeights(const Eigen::MatrixXd &weights)
{
  this->m_weights = weights;
}


void Fc_Layer::SetBias(const Eigen::MatrixXd &bias)
{
  this->m_bias = bias;
}

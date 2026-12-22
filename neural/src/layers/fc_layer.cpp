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
  this->m_bias = Mat::Zero(1, output_size);
}


Fc_Layer::~Fc_Layer()
{
  delete this->p_activation;
}


Mat Fc_Layer::FeedForward(const Mat& input_data)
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
Mat Fc_Layer::BackPropagation(const Mat& output_error, double learning_rate)
{
  Mat delta = (this->p_activation != nullptr)
                     ? this->p_activation->Backward(this->m_net_sum, output_error)
                     : output_error;

  Mat input_error = delta * m_weights.transpose();   // before the update
  Mat weight_grad = m_input.transpose() * delta;
  Mat bias_grad = delta.colwise().sum();

  m_optimizer->Update(m_weights, weight_grad, m_bias, bias_grad, learning_rate);

  return input_error;
}


Mat Fc_Layer::InputGradient(const Mat& output_error)
{
  Mat delta = (this->p_activation != nullptr)
                     ? this->p_activation->Backward(this->m_net_sum, output_error)
                     : output_error;
  return delta * m_weights.transpose();
}


// Model files hold doubles whatever Scalar is, so either build reads the other's files.
static void WriteDoubles(ofstream &outfile, const Mat &m)
{
  MatrixXd d = m.cast<double>();
  outfile.write(reinterpret_cast<const char*>(d.data()), d.size() * sizeof(double));
}


static Mat ReadDoubles(ifstream &infile, int rows, int cols)
{
  MatrixXd d(rows, cols);
  infile.read(reinterpret_cast<char*>(d.data()), d.size() * sizeof(double));
  return d.cast<Scalar>();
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
  WriteDoubles(outfile, m_weights);

  // write the bias of the layer
  rows = this->m_bias.rows();
  cols = this->m_bias.cols();
  outfile.write(reinterpret_cast<const char*>(&rows), sizeof(int));
  outfile.write(reinterpret_cast<const char*>(&cols), sizeof(int));
  WriteDoubles(outfile, m_bias);
}


Fc_Layer* Fc_Layer::LoadLayer(ifstream &infile)
{
  ActivationType type;
  infile.read(reinterpret_cast<char*>(&type), sizeof(type));

  int rows, cols;
  infile.read(reinterpret_cast<char*>(&rows), sizeof(int));
  infile.read(reinterpret_cast<char*>(&cols), sizeof(int));

  Fc_Layer *layer = new Fc_Layer(rows, cols, type);

  layer->SetWeights(ReadDoubles(infile, rows, cols));

  infile.read(reinterpret_cast<char*>(&rows), sizeof(int));
  infile.read(reinterpret_cast<char*>(&cols), sizeof(int));

  layer->SetBias(ReadDoubles(infile, rows, cols));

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
  const Scalar take = (Scalar)tau, keep = (Scalar)(1 - tau);
  this->m_weights = take * o.m_weights + keep * this->m_weights;
  this->m_bias = take * o.m_bias + keep * this->m_bias;
}


void Fc_Layer::SetWeights(const Mat &weights)
{
  this->m_weights = weights;
}


void Fc_Layer::SetBias(const Mat &bias)
{
  this->m_bias = bias;
}

#include <iostream>
#include <fstream>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include "network.h"
#include "core.h"


using namespace std;
using namespace Neural;
using namespace Eigen;

// "NLM2" — marks the tagged model format. Older files start directly with the layer count.
static const int MODEL_MAGIC = 0x324D4C4E;


Network::Network()
{
  this->m_loss = nullptr;
}


Network::~Network()
{
  for (size_t i = 0; i < m_layer.size(); i++) {
    delete m_layer[i];
  }

  delete m_loss;
}


void Network::Add(Layer *layer)
{
  if (m_optimizer) {
    layer->m_optimizer = m_optimizer->Clone();
  }
  m_layer.push_back(layer);
}


void Network::Use(Loss *l)
{
  delete this->m_loss;
  this->m_loss = l;
}


void Network::UseOptimizer(Optimizer* optimizer)
{
  m_optimizer.reset(optimizer);
  for (auto layer : this->m_layer) {
    layer->m_optimizer = m_optimizer->Clone();
  }
}


/**
 * @brief Mini-batch training.
 *
 * Each epoch shuffles the samples, then for every batch runs forward,
 * computes the loss, and back-propagates (each layer updates itself).
 */
void Network::Fit(Eigen::MatrixXd x_train, Eigen::MatrixXd y_train, int epochs, double learning_rate, int batch_size, int verbose)
{
  int samples = x_train.rows();
  int cols = x_train.cols();
  int batches = (samples + batch_size - 1) / batch_size;

  auto start = chrono::high_resolution_clock::now();

  for (int i = 0; i < epochs; i++) {
    double err = 0.0;
    auto t_start = chrono::high_resolution_clock::now();

    // Shuffle training data
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic> perm(samples);
    perm.setIdentity();
    std::shuffle(perm.indices().data(), perm.indices().data() + perm.indices().size(), Core::Rng());
    x_train = perm * x_train;
    y_train = perm * y_train;

    // Mini-batch training
    for (int b = 0; b < batches; b++) {
      int j = b * batch_size;
      int current_batch_size = std::min(batch_size, samples - j);

      Eigen::MatrixXd output = x_train.block(j, 0, current_batch_size, cols);
      Eigen::MatrixXd y_batch = y_train.block(j, 0, current_batch_size, y_train.cols());

      // Forward pass
      for (auto layer : m_layer) {
        output = layer->FeedForward(output);
      }

      // Compute loss (mean over the batch)
      err += this->m_loss->Compute(y_batch, output);

      // Backward pass
      Backward(this->m_loss->ComputeDerivative(y_batch, output), learning_rate);

      if (verbose >= 2) {
        cout << "\rBatch " << b + 1 << "/" << batches
             << " | Loss: " << err / (b + 1) << flush;
      }
    }

    err /= batches;   // average of the per-batch mean losses

    auto t_end = chrono::high_resolution_clock::now();
    double elapsed_time_s = chrono::duration<double>(t_end - t_start).count();

    if (verbose >= 1) {
      cout << "\rEpoch " << i + 1 << "/" << epochs
           << " | Loss: " << err
           << " | Time: " << elapsed_time_s << "s" << endl;
    }

    m_error.push_back(err);
  }

  auto stop = chrono::high_resolution_clock::now();
  double duration = chrono::duration<double>(stop - start).count();

  if (verbose >= 1) {
    cout << "\nTraining complete in " << duration << " seconds." << endl;
  }
}


double Network::Evaluate(const MatrixXd& x_test, const MatrixXd& y_test)
{
  return this->m_loss->Compute(y_test, PredictBatch(x_test));
}


MatrixXd Network::PredictBatch(const MatrixXd& input_data)
{
  MatrixXd output = input_data;
  for (auto layer : m_layer) {
    output = layer->FeedForward(output);
  }
  return output;
}


vector<MatrixXd> Network::Predict(const MatrixXd& input_data)
{
  MatrixXd output = PredictBatch(input_data);

  vector<MatrixXd> res;
  res.reserve(output.rows());
  for (int i = 0; i < output.rows(); i++) {
    res.push_back(output.row(i));
  }
  return res;
}


MatrixXd Network::Backward(const MatrixXd& output_grad, double learning_rate)
{
  MatrixXd error = output_grad;
  for (int k = (int)m_layer.size() - 1; k >= 0; k--) {
    error = m_layer[k]->BackPropagation(error, learning_rate);
  }
  return error;
}


MatrixXd Network::InputGradient(const MatrixXd& output_grad)
{
  MatrixXd error = output_grad;
  for (int k = (int)m_layer.size() - 1; k >= 0; k--) {
    error = m_layer[k]->InputGradient(error);
  }
  return error;
}


void Network::SoftUpdateFrom(const Network& other, double tau)
{
  if (other.m_layer.size() != m_layer.size()) {
    throw invalid_argument("SoftUpdateFrom: layer count differs");
  }
  for (size_t i = 0; i < m_layer.size(); i++) {
    if (other.m_layer[i]->Type() != m_layer[i]->Type()) {
      throw invalid_argument("SoftUpdateFrom: layer type differs");
    }
    m_layer[i]->SoftUpdateFrom(*other.m_layer[i], tau);
  }
}


void Network::CopyParametersFrom(const Network& other)
{
  if (other.m_layer.size() != m_layer.size()) {
    throw invalid_argument("CopyParametersFrom: layer count differs");
  }
  for (size_t i = 0; i < m_layer.size(); i++) {
    if (other.m_layer[i]->Type() != m_layer[i]->Type()) {
      throw invalid_argument("CopyParametersFrom: layer type differs");
    }
    m_layer[i]->CopyParametersFrom(*other.m_layer[i]);
  }
}


/**
 * Format: MODEL_MAGIC, layer count, then per layer its LayerType tag and body.
 * The loss and optimizer state are not saved.
 */
void Network::SaveModel(string name)
{
  std::filesystem::path p(name);
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  ofstream ofs(name.c_str(), ios::out | ios::binary | ios::trunc);

  int layer_size = m_layer.size();
  ofs.write(reinterpret_cast<const char*>(&MODEL_MAGIC), sizeof(int));
  ofs.write(reinterpret_cast<const char*>(&layer_size), sizeof(int));

  for (auto layer : m_layer) {
    LayerType type = layer->Type();
    ofs.write(reinterpret_cast<const char*>(&type), sizeof(type));
    layer->SaveLayer(ofs);
  }

  ofs.close();
}


Network *Network::LoadModel(string name)
{
  ifstream ifs(name.c_str(), ios::in | ios::binary);

  if (!ifs) {
    cerr << "Can't open file !!" << endl;
    return nullptr;
  }

  Network *network = new Network();

  int header = 0;
  ifs.read(reinterpret_cast<char*>(&header), sizeof(header));
  bool tagged = (header == MODEL_MAGIC);

  int layer_size = header;
  if (tagged) {
    ifs.read(reinterpret_cast<char*>(&layer_size), sizeof(layer_size));
  }

  for (int i = 0; i < layer_size; i++) {
    LayerType type = LayerType::FC;   // legacy files contain only Fc_Layer
    if (tagged) {
      ifs.read(reinterpret_cast<char*>(&type), sizeof(type));
    }

    switch (type) {
      case LayerType::FC:
        network->Add(Fc_Layer::LoadLayer(ifs));
        break;
      case LayerType::ACTIVATION:
        network->Add(Activation_Layer::LoadLayer(ifs));
        break;
      default:
        cerr << "Unknown layer type in model file !!" << endl;
        delete network;
        return nullptr;
    }
  }

  if (!ifs) {
    cerr << "Model file is truncated !!" << endl;
    delete network;
    return nullptr;
  }

  network->Use(new Mse());

  ifs.close();

  return network;
}

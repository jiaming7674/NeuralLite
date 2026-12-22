// Unit tests for the neural/ library.  Build and run: make MAIN=tests && ./run.exe
// This builds the library in double precision, which finite differences need. The programs use
// single precision: make MAIN=tests PRECISION=float runs everything but the gradient checks on it.
// Exit code is the number of failed checks (0 = all passed).
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <functional>
#include <string>
#include "network.h"
#include "core.h"

using namespace std;
using namespace Eigen;
using namespace Neural;

static int g_checks = 0;
static int g_failed = 0;

static const bool kDouble = sizeof(Scalar) == sizeof(double);
static const double kRounding = kDouble ? 1e-12 : 1e-5;   // relative error left by rounding alone

#define CHECK(cond, ...)                                                   \
  do {                                                                     \
    g_checks++;                                                            \
    if (!(cond)) {                                                         \
      g_failed++;                                                          \
      printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond);            \
      printf(__VA_ARGS__);                                                 \
      printf("\n");                                                        \
    }                                                                      \
  } while (0)

// Relative difference between two matrices (scale-aware, safe near zero).
static double RelError(const Mat& a, const Mat& b)
{
  double num = (a - b).cwiseAbs().maxCoeff();
  double den = max(1e-8, (double)max(a.cwiseAbs().maxCoeff(), b.cwiseAbs().maxCoeff()));
  return num / den;
}

// Central-difference gradient of a scalar function f with respect to every entry of x.
static Mat NumericGrad(Mat x, const function<double(const Mat&)>& f, double eps = 1e-6)
{
  Mat grad(x.rows(), x.cols());
  for (int i = 0; i < x.rows(); i++) {
    for (int j = 0; j < x.cols(); j++) {
      double orig = x(i, j);
      x(i, j) = orig + eps; double fp = f(x);
      x(i, j) = orig - eps; double fm = f(x);
      x(i, j) = orig;
      grad(i, j) = (fp - fm) / (2 * eps);
    }
  }
  return grad;
}

// Random matrix whose entries stay away from 0, so ReLU-style kinks don't break finite differences.
static Mat RandomAwayFromZero(int rows, int cols)
{
  Mat m = Core::RandomMatrix(rows, cols, 0.1, 2.0);
  Mat sign = Core::RandomMatrix(rows, cols, -1.0, 1.0);
  return (sign.array() < 0).select(-m, m);
}

static const char* ActivationName(ActivationType t)
{
  switch (t) {
    case ActivationType::SIGMOID:    return "Sigmoid";
    case ActivationType::RELU:       return "ReLU";
    case ActivationType::LEAKY_RELU: return "LeakyReLU";
    case ActivationType::ELU:        return "ELU";
    case ActivationType::TANH:       return "Tanh";
    case ActivationType::SOFTMAX:    return "Softmax";
    default:                         return "None";
  }
}

static const ActivationType kActivations[] = {
  ActivationType::NONE, ActivationType::SIGMOID, ActivationType::RELU, ActivationType::LEAKY_RELU,
  ActivationType::ELU, ActivationType::TANH, ActivationType::SOFTMAX
};


// 1. Activation::Backward matches finite differences of L = sum(g .* f(x)).
static void TestActivationGradients()
{
  printf("[activation gradients]\n");
  for (ActivationType t : kActivations) {
    if (t == ActivationType::NONE) continue;
    Activation *a = CreateActivation(t);
    Mat x = RandomAwayFromZero(3, 4);
    Mat g = Core::RandomMatrix(3, 4, -1, 1);

    Mat analytic = a->Backward(x, g);
    Mat numeric = NumericGrad(x, [&](const Mat& xx) {
      return (a->Compute(xx).array() * g.array()).sum();
    });
    double err = RelError(analytic, numeric);
    CHECK(err < 1e-6, "%s rel error %g", ActivationName(t), err);
    delete a;
  }
}


// 2 + 3. Fc_Layer gradients w.r.t. its input and its parameters.
static void TestFcLayerGradients()
{
  printf("[fc layer gradients]\n");
  for (ActivationType t : kActivations) {
    Fc_Layer layer(4, 3, t);
    layer.SetBias(Core::RandomMatrix(1, 3, -0.5, 0.5));
    Mat x = RandomAwayFromZero(5, 4);
    Mat g = Core::RandomMatrix(5, 3, -1, 1);
    Mat W0 = layer.Weights(), b0 = layer.Bias();

    auto loss_x = [&](const Mat& xx) {
      return (layer.FeedForward(xx).array() * g.array()).sum();
    };
    auto loss_w = [&](const Mat& w) {
      layer.SetWeights(w);
      double l = (layer.FeedForward(x).array() * g.array()).sum();
      layer.SetWeights(W0);
      return l;
    };
    auto loss_b = [&](const Mat& b) {
      layer.SetBias(b);
      double l = (layer.FeedForward(x).array() * g.array()).sum();
      layer.SetBias(b0);
      return l;
    };

    Mat num_x = NumericGrad(x, loss_x);
    Mat num_w = NumericGrad(W0, loss_w);
    Mat num_b = NumericGrad(b0, loss_b);

    // Default optimizer is plain SGD: with lr = 1 the parameter change equals the gradient.
    layer.FeedForward(x);
    Mat ana_x = layer.BackPropagation(g, 1.0);
    Mat ana_w = W0 - layer.Weights();
    Mat ana_b = b0 - layer.Bias();

    const char* name = ActivationName(t);
    CHECK(RelError(ana_x, num_x) < 1e-6, "%s input grad rel error %g", name, RelError(ana_x, num_x));
    CHECK(RelError(ana_w, num_w) < 1e-6, "%s weight grad rel error %g", name, RelError(ana_w, num_w));
    CHECK(RelError(ana_b, num_b) < 1e-6, "%s bias grad rel error %g", name, RelError(ana_b, num_b));
  }

  // lr = 0 must leave the parameters untouched.
  Fc_Layer layer(3, 2, ActivationType::TANH);
  Mat W0 = layer.Weights();
  layer.FeedForward(Core::RandomMatrix(4, 3, -1, 1));
  layer.BackPropagation(Core::RandomMatrix(4, 2, -1, 1), 0.0);
  CHECK(layer.Weights() == W0, "SGD with lr=0 changed the weights");
}


// 4. One Fit() step with SGD on the whole batch matches the numeric gradient of the MSE loss.
static void TestNetworkGradient()
{
  printf("[network gradient through Fit]\n");
  Network net;
  net.Use(new Mse());
  net.Add(new Fc_Layer(3, 6, ActivationType::TANH));
  net.Add(new Activation_Layer(ActivationType::SIGMOID));
  net.Add(new Fc_Layer(6, 2, ActivationType::NONE));

  Mat x = Core::RandomMatrix(8, 3, -1, 1);
  Mat y = Core::RandomMatrix(8, 2, -1, 1);

  Fc_Layer* first = dynamic_cast<Fc_Layer*>(net.GetLayer(0));
  Mat W0 = first->Weights();

  Mat numeric = NumericGrad(W0, [&](const Mat& w) {
    first->SetWeights(w);
    double l = net.Evaluate(x, y);
    first->SetWeights(W0);
    return l;
  });

  // Batch = all samples, so the row shuffle inside Fit doesn't change the gradient.
  net.Fit(x, y, 1, 1.0, (int)x.rows(), 0);
  Mat analytic = W0 - first->Weights();

  double err = RelError(analytic, numeric);
  CHECK(err < 1e-6, "first-layer weight grad rel error %g", err);
}


static Network* BuildNet()
{
  Network* net = new Network();
  net->Use(new Mse());
  net->Add(new Fc_Layer(2, 5, ActivationType::RELU));
  net->Add(new Fc_Layer(5, 3, ActivationType::NONE));
  net->Add(new Activation_Layer(ActivationType::SOFTMAX));
  return net;
}


// Random one-hot labels: rows x classes.
static Mat RandomOneHot(int rows, int classes)
{
  Mat y = Mat::Zero(rows, classes);
  for (int i = 0; i < rows; i++) {
    y(i, std::uniform_int_distribution<int>(0, classes - 1)(Core::Rng())) = 1.0;
  }
  return y;
}


// Loss::ComputeDerivative matches finite differences of Loss::Compute, and the
// fused SoftmaxCrossEntropy equals Softmax + CrossEntropy.
static void TestLossGradients()
{
  printf("[loss gradients]\n");
  Mat y = RandomOneHot(6, 4);
  Mat y_soft = Core::RandomMatrix(6, 4, -1, 1);   // MSE targets need not be one-hot
  Mat logits = Core::RandomMatrix(6, 4, -2, 2);
  Mat probs = Softmax().Compute(logits);

  struct Case { const char* name; Loss* loss; Mat target; Mat pred; };
  Case cases[] = {
    { "Mse", new Mse(), y_soft, logits },
    { "CrossEntropy", new CrossEntropy(), y, probs },
    { "SoftmaxCrossEntropy", new SoftmaxCrossEntropy(), y, logits },
  };
  for (Case& c : cases) {
    Mat analytic = c.loss->ComputeDerivative(c.target, c.pred);
    Mat numeric = NumericGrad(c.pred, [&](const Mat& p) { return c.loss->Compute(c.target, p); });
    double err = RelError(analytic, numeric);
    if (kDouble) CHECK(err < 1e-6, "%s rel error %g", c.name, err);
    delete c.loss;
  }

  CrossEntropy ce;
  SoftmaxCrossEntropy sce;
  double diff = fabs(ce.Compute(y, probs) - sce.Compute(y, logits));
  CHECK(diff < kRounding, "fused loss differs by %g", diff);

  // Back-propagating CrossEntropy through Softmax gives the fused gradient.
  Mat through = Softmax().Backward(logits, ce.ComputeDerivative(y, probs));
  double gerr = RelError(through, sce.ComputeDerivative(y, logits));
  CHECK(gerr < (kDouble ? 1e-9 : 1e-4), "softmax+CE gradient vs fused rel error %g", gerr);

  // Huge logits must not overflow.
  Mat big = logits * 1000;
  double l = sce.Compute(y, big);
  CHECK(std::isfinite(l) && sce.ComputeDerivative(y, big).allFinite(), "fused loss overflowed: %g", l);
}


// 5. SaveModel / LoadModel round-trip gives identical predictions.
static void TestSaveLoad()
{
  printf("[save / load]\n");
  const char* path = "tests_model.tmp";
  Network* net = BuildNet();
  Mat x = Core::RandomMatrix(6, 2, -2, 2);
  Mat before = net->PredictBatch(x);
  net->SaveModel(path);

  Network* loaded = Network::LoadModel(path);
  CHECK(loaded != nullptr, "LoadModel returned null");
  if (loaded) {
    CHECK(loaded->LayerCount() == net->LayerCount(), "layer count %zu vs %zu",
          loaded->LayerCount(), net->LayerCount());
    CHECK(loaded->PredictBatch(x) == before, "predictions differ after reload");
  }
  remove(path);

  const char* nestedPath = "tests_nested_tmp/sub/model.bin";
  net->SaveModel(nestedPath);
  Network* nestedLoaded = Network::LoadModel(nestedPath);
  CHECK(nestedLoaded != nullptr, "nested LoadModel returned null");
  if (nestedLoaded) {
    CHECK(nestedLoaded->PredictBatch(x) == before, "nested predictions differ after reload");
  }
  delete nestedLoaded;
  std::filesystem::remove_all("tests_nested_tmp");
  delete loaded;
  delete net;
}


// Files hold doubles in either build, so models saved before single precision still load:
// magic, layer count, tag, activation, then the shapes and values of weights and bias.
static void TestModelFormat()
{
  printf("[model file format]\n");
  const char* path = "tests_model.tmp";
  Network net;
  net.Add(new Fc_Layer(2, 3, ActivationType::TANH));
  net.SaveModel(path);
  CHECK(std::filesystem::file_size(path) == 4 * sizeof(int) + 4 * sizeof(int) + 9 * sizeof(double),
        "file size %d", (int)std::filesystem::file_size(path));
  remove(path);
}


// A saturated tanh still passes on some gradient, and the moments of a weight without
// gradient end at zero instead of lingering as (slow) denormal numbers.
static void TestSmallNumbers()
{
  printf("[saturation / denormals]\n");
  Mat z(1, 2), g = Mat::Ones(1, 2);
  z << 30, -30;
  CHECK(Tanh().Backward(z, g).minCoeff() > 0, "a saturated tanh blocks the gradient");

  Adam adam;
  Mat w = Mat::Ones(1, 1), b = Mat::Ones(1, 1), one = Mat::Ones(1, 1), zero = Mat::Zero(1, 1);
  adam.Update(w, one, b, one, 0.001);
  for (int i = 0; i < 20000; i++) adam.Update(w, zero, b, zero, 0.001);
  Mat before = w;
  adam.Update(w, zero, b, zero, 0.001);
  CHECK(w == before && std::isfinite(w(0, 0)), "still moving without a gradient");
  volatile double tiny = 1e-310;
  CHECK(tiny * 0.5 > 0, "Adam left flush-to-zero on for the rest of the program");
}


// Trains a small network from a given seed and returns the first layer's weights.
static Mat TrainWithSeed(unsigned seed)
{
  Core::Seed(seed);
  Network* net = BuildNet();
  net->UseOptimizer(new Adam());
  Mat x = Core::RandomMatrix(16, 2, -1, 1);
  Mat y = Core::RandomMatrix(16, 3, 0, 1);
  net->Fit(x, y, 20, 0.01, 4, 0);
  Mat w = dynamic_cast<Fc_Layer*>(net->GetLayer(0))->Weights();
  delete net;
  return w;
}


// 6. Same seed => bit-identical training.
static void TestReproducibility()
{
  printf("[reproducibility]\n");
  Mat a = TrainWithSeed(42);
  Mat b = TrainWithSeed(42);
  Mat c = TrainWithSeed(43);
  CHECK(a == b, "same seed gave different weights");
  CHECK(a != c, "different seeds gave identical weights");
}


// 7. Predict == PredictBatch, and CopyParametersFrom makes two networks agree.
static void TestPredictAndCopy()
{
  printf("[predict / copy parameters]\n");
  Network* a = BuildNet();
  Network* b = BuildNet();
  Mat x = Core::RandomMatrix(5, 2, -1, 1);

  Mat batch = a->PredictBatch(x);
  auto rows = a->Predict(x);
  bool same = rows.size() == (size_t)batch.rows();
  for (size_t i = 0; same && i < rows.size(); i++) {
    same = rows[i] == batch.row(i);
  }
  CHECK(same, "Predict rows differ from PredictBatch");

  CHECK(b->PredictBatch(x) != batch, "two random networks gave identical output");
  b->CopyParametersFrom(*a);
  CHECK(b->PredictBatch(x) == batch, "outputs differ after CopyParametersFrom");
  delete a;
  delete b;
}


// Network::Backward / InputGradient / SoftUpdateFrom (used by actor-critic agents).
static void TestExternalGradientApi()
{
  printf("[backward / input gradient / soft update]\n");
  Mat x = Core::RandomMatrix(6, 2, -1, 1);
  Mat y = Core::RandomMatrix(6, 3, 0, 1);

  // InputGradient matches finite differences of L = sum(g .* net(x)).
  Network* net = BuildNet();
  Mat g = Core::RandomMatrix(6, 3, -1, 1);
  Mat numeric = NumericGrad(x, [&](const Mat& xx) {
    return (net->PredictBatch(xx).array() * g.array()).sum();
  });
  net->PredictBatch(x);
  Mat analytic = net->InputGradient(g);
  if (kDouble) CHECK(RelError(analytic, numeric) < 1e-6, "InputGradient rel error %g", RelError(analytic, numeric));

  // InputGradient leaves parameters and Adam state alone: a twin network that never
  // called it trains identically afterwards.
  Network* a = BuildNet();
  Network* b = BuildNet();
  b->CopyParametersFrom(*a);
  a->UseOptimizer(new Adam());
  b->UseOptimizer(new Adam());
  for (int i = 0; i < 3; i++) {
    a->PredictBatch(x);
    a->InputGradient(g);
  }
  CHECK(a->PredictBatch(x) == b->PredictBatch(x), "InputGradient changed the parameters");
  Core::Seed(7); a->Fit(x, y, 3, 0.01, 6, 0);
  Core::Seed(7); b->Fit(x, y, 3, 0.01, 6, 0);
  CHECK(a->PredictBatch(x) == b->PredictBatch(x), "InputGradient disturbed the optimizer state");

  // Backward with the loss derivative is exactly one Fit step (batch = all rows, no shuffle effect).
  Network* c = BuildNet();
  Network* d = BuildNet();
  d->CopyParametersFrom(*c);
  Mse mse;
  Mat out = c->PredictBatch(x);
  c->Backward(mse.ComputeDerivative(y, out), 0.1);
  d->Fit(x, y, 1, 0.1, 6, 0);
  double err = RelError(c->PredictBatch(x), d->PredictBatch(x));
  CHECK(err < kRounding, "Backward vs Fit rel error %g", err);

  // SoftUpdateFrom: tau = 0 keeps, tau = 1 copies, tau = 0.25 interpolates.
  Network* src = BuildNet();
  Network* dst = BuildNet();
  Mat w_src = dynamic_cast<Fc_Layer*>(src->GetLayer(0))->Weights();
  Mat w_dst = dynamic_cast<Fc_Layer*>(dst->GetLayer(0))->Weights();
  dst->SoftUpdateFrom(*src, 0.0);
  CHECK(dynamic_cast<Fc_Layer*>(dst->GetLayer(0))->Weights() == w_dst, "tau=0 changed weights");
  dst->SoftUpdateFrom(*src, 0.25);
  Mat expect = Scalar(0.25) * w_src + Scalar(0.75) * w_dst;
  CHECK(RelError(dynamic_cast<Fc_Layer*>(dst->GetLayer(0))->Weights(), expect) < kRounding, "tau=0.25 wrong");
  dst->SoftUpdateFrom(*src, 1.0);
  CHECK(dst->PredictBatch(x) == src->PredictBatch(x), "tau=1 did not copy");

  delete net; delete a; delete b; delete c; delete d; delete src; delete dst;
}


// 8. XOR converges with a fixed seed.
static void TestXorConverges()
{
  printf("[xor convergence]\n");
  Core::Seed(1);
  Mat x(4, 2), y(4, 1);
  x << 0, 0, 0, 1, 1, 0, 1, 1;
  y << 0, 1, 1, 0;

  Network net;
  net.Use(new Mse());
  net.Add(new Fc_Layer(2, 5, ActivationType::TANH));
  net.Add(new Fc_Layer(5, 5, ActivationType::LEAKY_RELU));
  net.Add(new Fc_Layer(5, 1, ActivationType::TANH));
  net.UseOptimizer(new Adam());
  net.Fit(x, y, 2000, 0.01, 4, 0);

  double loss = net.Evaluate(x, y);
  CHECK(loss < 0.01, "xor loss %g", loss);
}


int main()
{
  Core::Seed(12345);
  if (kDouble) {
    TestActivationGradients();
    TestFcLayerGradients();
    TestNetworkGradient();
  }
  TestLossGradients();
  TestSaveLoad();
  TestModelFormat();
  TestSmallNumbers();
  TestReproducibility();
  TestPredictAndCopy();
  TestExternalGradientApi();
  TestXorConverges();

  printf("\n%s precision: %d checks, %d failed\n", kDouble ? "double" : "single", g_checks, g_failed);
  return g_failed;
}

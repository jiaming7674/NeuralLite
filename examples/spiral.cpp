#include <raylib.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include "network.h"
#include "core.h"

using namespace Neural;
using namespace Eigen;

// Three-arm spiral classification with a softmax / cross-entropy classifier.
// Usage:
//   run                  GUI: trains live and paints the decision regions
//   run --train N        headless: train N epochs, report train/test accuracy, save spiral_model
//   run --eval           headless: report test accuracy of spiral_model

const int kClasses = 3;
const int kPointsPerClass = 300;
const double kNoise = 0.2;
const int kBatchSize = 32;
const double kLearningRate = 0.005;
const char* kModelFile = "models/spiral_model";

const int screenSize = 600;
const int gridCells = 120;                 // decision-region resolution per axis
const double viewRange = 1.2;              // plot covers [-viewRange, viewRange]^2

const Color classColors[kClasses] = { {230, 80, 80, 255}, {70, 160, 70, 255}, {70, 110, 220, 255} };


struct Dataset {
  MatrixXd x;   // samples x 2
  MatrixXd y;   // samples x kClasses, one-hot
};

// Arm k: radius r in [0, 1], angle grows with r plus Gaussian noise.
Dataset MakeSpiral(std::mt19937& rng)
{
  std::normal_distribution<double> noise(0.0, kNoise);
  int n = kClasses * kPointsPerClass;
  Dataset d{ MatrixXd(n, 2), MatrixXd::Zero(n, kClasses) };
  for (int k = 0; k < kClasses; k++) {
    for (int i = 0; i < kPointsPerClass; i++) {
      int row = k * kPointsPerClass + i;
      double r = (double)i / (kPointsPerClass - 1);
      double t = k * 2.0 * M_PI / kClasses + 3.0 * M_PI * r + noise(rng);   // 1.5 turns per arm
      d.x(row, 0) = r * std::sin(t);
      d.x(row, 1) = r * std::cos(t);
      d.y(row, k) = 1.0;
    }
  }
  return d;
}


Network* BuildClassifier()
{
  Network* net = new Network();
  net->Use(new SoftmaxCrossEntropy());   // last layer outputs logits
  net->Add(new Fc_Layer(2, 64, ActivationType::RELU));
  net->Add(new Fc_Layer(64, 64, ActivationType::RELU));
  net->Add(new Fc_Layer(64, kClasses, ActivationType::NONE));
  net->UseOptimizer(new Adam());
  return net;
}


// Fraction of rows whose argmax prediction matches the one-hot label.
double Accuracy(Network& net, const Dataset& d)
{
  MatrixXd logits = net.PredictBatch(d.x);
  int correct = 0;
  for (int i = 0; i < logits.rows(); i++) {
    Index pred, label;
    logits.row(i).maxCoeff(&pred);
    d.y.row(i).maxCoeff(&label);
    correct += (pred == label);
  }
  return (double)correct / logits.rows();
}


int RunHeadless(bool train, int epochs)
{
  std::mt19937 dataRng(7);
  Dataset trainSet = MakeSpiral(dataRng);
  Dataset testSet = MakeSpiral(dataRng);   // same distribution, fresh noise

  Network* net = nullptr;
  if (train) {
    net = BuildClassifier();
    for (int e = 1; e <= epochs; e++) {
      net->Fit(trainSet.x, trainSet.y, 1, kLearningRate, kBatchSize, 0);
      if (e % 50 == 0 || e == epochs) {
        printf("epoch %4d | loss %.4f | train acc %5.1f%% | test acc %5.1f%%\n", e,
               net->History().back(), 100 * Accuracy(*net, trainSet), 100 * Accuracy(*net, testSet));
        fflush(stdout);
      }
    }
    net->SaveModel(kModelFile);
    printf("saved %s\n", kModelFile);
  }
  else {
    net = Network::LoadModel(kModelFile);
    if (!net) {
      fprintf(stderr, "cannot load %s\n", kModelFile);
      return 1;
    }
  }

  printf("test accuracy: %.1f%%\n", 100 * Accuracy(*net, testSet));
  delete net;
  return 0;
}


::Vector2 ToScreen(double x, double y)
{
  return { (float)((x / viewRange + 1) * 0.5 * screenSize),
           (float)((1 - y / viewRange) * 0.5 * screenSize) };
}


int RunGui()
{
  std::mt19937 dataRng(std::random_device{}());
  Dataset data = MakeSpiral(dataRng);
  Network* net = BuildClassifier();

  // Centres of the background grid cells, evaluated in one batch.
  MatrixXd grid(gridCells * gridCells, 2);
  for (int gy = 0; gy < gridCells; gy++) {
    for (int gx = 0; gx < gridCells; gx++) {
      grid(gy * gridCells + gx, 0) = ((gx + 0.5) / gridCells * 2 - 1) * viewRange;
      grid(gy * gridCells + gx, 1) = (1 - (gy + 0.5) / gridCells * 2) * viewRange;
    }
  }

  InitWindow(screenSize, screenSize, "Spiral classification");
  SetTargetFPS(60);
  Image regions = GenImageColor(gridCells, gridCells, BLACK);
  Texture2D regionTex = LoadTextureFromImage(regions);
  SetTextureFilter(regionTex, TEXTURE_FILTER_BILINEAR);

  int epoch = 0;
  bool paused = false;
  while (!WindowShouldClose()) {
    if (IsKeyPressed(KEY_SPACE)) paused = !paused;
    if (IsKeyPressed(KEY_R)) {             // restart with fresh weights
      delete net;
      net = BuildClassifier();
      epoch = 0;
    }

    if (!paused) {
      net->Fit(data.x, data.y, 1, kLearningRate, kBatchSize, 0);
      epoch++;
    }

    // Repaint decision regions: pale class colour, darker where the model is confident.
    MatrixXd probs = Softmax().Compute(net->PredictBatch(grid));
    Color* pixels = (Color*)regions.data;
    for (int i = 0; i < probs.rows(); i++) {
      Index k;
      double p = probs.row(i).maxCoeff(&k);
      double a = 0.25 + 0.35 * (p - 1.0 / kClasses) / (1 - 1.0 / kClasses);
      Color c = classColors[k];
      pixels[i] = { (unsigned char)(255 + (c.r - 255) * a), (unsigned char)(255 + (c.g - 255) * a),
                    (unsigned char)(255 + (c.b - 255) * a), 255 };
    }
    UpdateTexture(regionTex, regions.data);

    BeginDrawing();
      ClearBackground(RAYWHITE);
      DrawTexturePro(regionTex, { 0, 0, (float)gridCells, (float)gridCells },
                     { 0, 0, (float)screenSize, (float)screenSize }, { 0, 0 }, 0, WHITE);
      for (int i = 0; i < data.x.rows(); i++) {
        Index k;
        data.y.row(i).maxCoeff(&k);
        ::Vector2 p = ToScreen(data.x(i, 0), data.x(i, 1));
        DrawCircleV(p, 3.5f, classColors[k]);
        DrawCircleLinesV(p, 3.5f, DARKGRAY);
      }
      DrawText(TextFormat("Epoch %d  Loss %.3f  Accuracy %.1f%%", epoch,
                          net->History().empty() ? 0.0 : net->History().back(), 100 * Accuracy(*net, data)),
               10, 10, 20, BLACK);
      DrawText("Space: pause   R: reset weights", 10, 35, 18, DARKGRAY);
    EndDrawing();
  }

  UnloadTexture(regionTex);
  UnloadImage(regions);
  CloseWindow();
  delete net;
  return 0;
}


int main(int argc, char** argv)
{
  if (argc >= 3 && strcmp(argv[1], "--train") == 0) return RunHeadless(true, atoi(argv[2]));
  if (argc >= 2 && strcmp(argv[1], "--eval") == 0) return RunHeadless(false, 0);
  return RunGui();
}

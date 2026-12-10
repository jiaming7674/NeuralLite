# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

NeuralLite is a small C++ neural-network library built on Eigen, with two example programs: `examples/xor.cpp` (XOR training + save/load) `examples/game.cpp` (reinforcement-learning game using Raylib) and `examples/spiral.cpp` (3-class spiral classifier with live decision-region plot; `--train N` / `--eval`) and `examples/cartpole.cpp` (CartPole balancing with DQN). The RL examples share a header-only Double DQN agent in `examples/rl/dqn.h` (`RL::DqnAgent`, configured by `RL::DqnConfig`). Everything lives in `namespace Neural`. Unit tests live in `examples/tests.cpp` (`make MAIN=tests && ./run.exe`; exit code = number of failed checks): finite-difference gradient checks for every activation, `Fc_Layer` and a whole `Fit` step, save/load round-trip, seed reproducibility, `Predict`/`CopyParametersFrom`, and XOR convergence. Run them after any change to `neural/`.

## Build

Windows + MSYS2 UCRT64 is the target environment. Dependencies: `pacman -S mingw-w64-ucrt-x86_64-{gcc,eigen3,raylib,make} make`. Run from an MSYS2 UCRT64 shell (both `make` and `mingw32-make` work):

```
make            # builds examples/$(MAIN).cpp (default MAIN=game) -> run.exe
make MAIN=xor   # switch example; relinks automatically
make MAIN=tests # unit tests
make clean
```

From Claude's Git Bash tool, wrap it: `MSYSTEM=UCRT64 CHERE_INVOKING=1 /c/msys64/usr/bin/bash.exe -lc 'cd <repo> && make MAIN=xor && ./run.exe'`.

- The Makefile finds Eigen via the compiler's own prefix (`g++ -print-file-name=libstdc++.a` → `../include/eigen3`); override with `EIGEN_INC=...` if needed. Avoid hardcoding `/ucrt64/...` paths — native g++ can't resolve them.
- `bin/` is created automatically; header dependencies are tracked via `-MMD` `.d` files. `bin/main-<MAIN>.stamp` forces a relink when `MAIN` changes.
- Raylib libs are always linked, even for `xor`.
- Adding a new library source file requires adding it to `SRCS`.
- The xor example writes a model file `test`; the game writes `game_model`, spiral writes `spiral_model`, cartpole writes `cartpole_model` (all git-ignored).
- Game modes: `./run.exe` (GUI, loads `game_model` if present and keeps learning; hold F to fast-forward), `./run.exe --train N` (headless DQN training + 1000-episode greedy evaluation + save), `./run.exe --eval N` (evaluate saved model). Use `--train`/`--eval` to measure changes to the game's learning — training-time success (with epsilon exploration) can hide greedy-policy failures such as turning in place forever. `cartpole --train N` evaluates the greedy policy every 5000 steps and saves the best checkpoint, because DQN on CartPole oscillates after first solving it.

## Architecture

- `Network` (`neural/inc/network.h`, `neural/src/network.cpp`) owns its layers, loss and optimizer (it deletes them) — pass heap-allocated objects to `Add()` / `Use()` / `UseOptimizer()`.
- `UseOptimizer()` keeps a prototype and `Clone()`s it into every layer (including layers added later), so each layer has its own Adam state. Layers default to `Sgd`. The learning rate always comes from `Fit(...)`; `Adam`'s constructor only takes betas/epsilon.
- Data layout: samples are **rows**. `Fit()` shuffles (via `Core::Rng()`) and trains in mini-batches; the MSE derivative already averages over the batch, so layer gradients are plain sums (`Xᵀδ`, `δ.colwise().sum()`).
- `Layer` (`layers/layer.h`) is abstract: `Type()`, `FeedForward`, `BackPropagation(output_error, lr)` (updates params, returns dL/d(input)), `SaveLayer`. Implementations: `Fc_Layer` (dense, with optional built-in activation; He init for ReLU-family, Xavier otherwise, zero bias) and `Activation_Layer` (stand-alone activation, no params).
- Activations (`layers/activation.h`) back-propagate through `Activation::Backward(x, grad)`; element-wise ones use `f'(x)*grad`, `Softmax` overrides it with the full Jacobian. Use `CreateActivation(type)` to construct by enum.
- `Core::Seed(n)` makes weight init and shuffling reproducible; otherwise the RNG is seeded from `std::random_device`.
- Model files: magic `NLM2`, layer count, then per layer a `LayerType` tag + `SaveLayer` body. `LoadModel` still reads the old untagged format (Fc layers only). Adding a layer type means a new `LayerType` value, `SaveLayer`/`LoadLayer`, and a case in `Network::LoadModel`. Loss and optimizer state are not saved (`LoadModel` attaches `Mse`).
- Losses (`loss.h`): `Mse`, `CrossEntropy` (on probabilities, e.g. after a Softmax layer; averaged over rows), `SoftmaxCrossEntropy` (fused, on raw logits — preferred for classifiers; argmax the logits or apply `Softmax` for probabilities).
- `Network::CopyParametersFrom()` copies weights between identically shaped networks (used for the DQN target network).
- `Predict()` runs one batched forward pass (`PredictBatch()`) and splits rows; `Evaluate(x, y)` returns the loss.
- Some source comments are in Traditional Chinese.

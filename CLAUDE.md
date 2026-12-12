# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

NeuralLite is a small C++ neural-network library built on Eigen, with two example programs: `examples/xor.cpp` (XOR training + save/load) `examples/game.cpp` (reinforcement-learning game using Raylib) and `examples/spiral.cpp` (3-class spiral classifier with live decision-region plot; `--train N` / `--eval`) `examples/cartpole.cpp` (CartPole balancing with DQN) `examples/pendulum.cpp` (pendulum swing-up with TD3, continuous torque) and `examples/walker.cpp` (2D humanoid / one-legged hopper locomotion with TD3, optional stairs, mouse interaction in the GUI). The RL examples share header-only code in `examples/rl/`: `replay_buffer.h` (`RL::ReplayBuffer<T>`), `dqn.h` (`RL::DqnAgent` / `RL::DqnConfig`) and `td3.h` (`RL::Td3Agent` / `RL::Td3Config`, actions in [-1, 1]). Everything lives in `namespace Neural`. Unit tests live in `examples/tests.cpp` (`make MAIN=tests && ./run.exe`; exit code = number of failed checks): finite-difference gradient checks for every activation, `Fc_Layer` and a whole `Fit` step, save/load round-trip, seed reproducibility, `Predict`/`CopyParametersFrom`, and XOR convergence. Run them after any change to `neural/`.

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
- Example model files live under `models/` (auto-created by `Network::SaveModel`): `models/test` (`xor`), `models/game_model`, `models/spiral_model`, `models/cartpole_model`, `models/pendulum_model_{actor,critic1,critic2}`, and `models/humanoid_model_*` / `models/hopper_model_*` (all git-ignored except `models/pretrained/`, which holds the committed humanoid baseline).
- Game modes: `./run.exe` (GUI, loads `game_model` if present and keeps learning; hold F to fast-forward), `./run.exe --train N` (headless DQN training + 1000-episode greedy evaluation + save), `./run.exe --eval N` (evaluate saved model). Use `--train`/`--eval` to measure changes to the game's learning — training-time success (with epsilon exploration) can hide greedy-policy failures such as turning in place forever. `cartpole --train N` / `pendulum --train N` evaluate the greedy policy periodically and save the best checkpoint, because DQN on CartPole oscillates after first solving it.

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
- Training with an external gradient (actor-critic): `PredictBatch(x)` caches each layer's input, then `Backward(dL/dout, lr)` updates parameters and returns dL/d(input), while `InputGradient(dL/dout)` only returns dL/d(input) — no parameter or optimizer-state change (Fc_Layer overrides `Layer::InputGradient` for this). `SoftUpdateFrom(other, tau)` does Polyak target updates.
- `Predict()` runs one batched forward pass (`PredictBatch()`) and splits rows; `Evaluate(x, y)` returns the loss.
- Some source comments are in Traditional Chinese.

## Walker example (`examples/walker/`)

- `physics.h`: self-written 2D rigid-body engine — capsule bodies, revolute joints with speculative angle limits, motors and damping, ground contact with friction against `Physics::Terrain` (a polyline: flat, stairs via `AddStep`, ramps via `AddPoint`; capsule sides also collide with convex corners). Sequential impulses with warm starting (joint, limit and contact impulses carried between steps) — without warm starting joints drift apart by >1 cm. Also a mouse spring (`dragBody`/`dragTarget`) and `ApplyImpulse` for the GUI.
- `walker_env.h`: `WalkerEnv(legs, seed, stairHeight, slopeDegrees, rampLength)`. `legs = 2` is the humanoid (head on a passive neck, torso, arms with shoulder/elbow, legs with hip/knee/ankle; 10 actions); `legs = 1` the hopper (original proportions, 3 actions — keep `HopperSpec()` unchanged or saved hopper models break). The humanoid observes 10 ground-height samples ahead, so stairs/ramps can be added by fine-tuning a flat-ground model. Without a style term the humanoid learns to hop on one leg with the other trailing at its hip limit and both arms pinned back as counterweights; `--gait W` adds a gait clock (`sin`/`cos` added to observation, so gait models require `--gait` to load), alternating foot-contact + hip-swing phase (`ContactMatch()`/`LegMatch()`), zero-mean anti-phase arm tracking (`ArmMatch()`), bell-shaped target walking speed (`1.3 m/s`), and upright/flight/bounce/crouch/elbow/smoothness shaping, plus left-right mirror replay augmentation (`MirrorObservation()`/`MirrorAction()`) in `walker.cpp`. `--eval` prints `[gait audit]` (4-checkpoint gait cycles, L/R stride symmetry, contact split, arm range & correlations, `torsoH`, and `elbow`).
- `walker.cpp` modes: `--train N [--resume]`, `--eval N`, `--check` (physics sanity checks, run after any physics change), GUI by default; add `--hopper` for the hopper, `--stairs H` for stairs with rises up to H metres and `--slopes D` for ramps up to D degrees; `--ramp [L]` (default 30 m) makes each map get harder with distance — 5 m flat, then rises/angles grow from 10% to the full `--stairs`/`--slopes` size over L metres (`WalkerEnv::Difficulty(x)`); `--hidden N` (default 192) and `--noise S` (default 0.1) configure TD3 network width and exploration noise; `--model P` overrides the model path prefix (default `models/<name>`, falling back to `models/pretrained/humanoid_model` for playback/eval when `--gait > 0`); `--seed N` makes a run reproducible and names its files `models/<name>_sN_*`, so several seeds can train side by side (RL results vary a lot between seeds — train a few and keep the best; independently trained networks can't be averaged). Build with `make MAIN=walker CFLAGS="-O3 -march=native"` for ~2x faster training (`make clean` first when changing CFLAGS — objects don't track flags).

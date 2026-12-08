# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

NeuralLite is a small C++ neural-network library built on Eigen, with two example programs: `examples/xor.cpp` (XOR training + save/load) and `examples/game.cpp` (reinforcement-learning game using Raylib). Everything lives in `namespace Neural`. There is no test suite; the examples serve as the smoke tests.

## Build

Windows + MSYS2 UCRT64 is the target environment. Dependencies: `pacman -S mingw-w64-ucrt-x86_64-{gcc,eigen3,raylib,make} make`. Run from an MSYS2 UCRT64 shell (both `make` and `mingw32-make` work):

```
make            # builds examples/$(MAIN).cpp (default MAIN=game) -> run.exe
make MAIN=xor   # switch example; relinks automatically
make clean
```

From Claude's Git Bash tool, wrap it: `MSYSTEM=UCRT64 CHERE_INVOKING=1 /c/msys64/usr/bin/bash.exe -lc 'cd <repo> && make MAIN=xor && ./run.exe'`.

- The Makefile finds Eigen via the compiler's own prefix (`g++ -print-file-name=libstdc++.a` → `../include/eigen3`); override with `EIGEN_INC=...` if needed. Avoid hardcoding `/ucrt64/...` paths — native g++ can't resolve them.
- `bin/` is created automatically; header dependencies are tracked via `-MMD` `.d` files. `bin/main-<MAIN>.stamp` forces a relink when `MAIN` changes.
- Raylib libs are always linked, even for `xor`.
- Adding a new library source file requires adding it to `SRCS`.
- The xor example writes a model file named `test` in the repo root (untracked).

## Architecture

- `Network` (`neural/inc/network.h`, `neural/src/network.cpp`) owns a `std::vector<Layer*>` and a `Loss*`, and deletes both in its destructor — pass heap-allocated objects via `Add()` / `Use()` and don't free them yourself.
- `UseOptimizer(Optimizer*)` calls `Clone()` to give **each layer its own optimizer instance** (Adam keeps per-layer moment state). Call it after all layers are added.
- Data layout: samples are **rows** (`x_train` is `samples × features`). `Fit()` does mini-batch training by slicing row blocks, so bias must broadcast across the batch dimension.
- `Layer` (`layers/layer.h`) is the abstract base: `FeedForward`, `BackPropagation(output_error, lr)` (returns the error for the previous layer), plus `SaveLayer`/`SetWeights`/`SetBias` for serialization. Implementations: `Fc_Layer` (dense) and `Activation_Layer` (wraps an `Activation` from `layers/activation.h` — Sigmoid, ReLU, LeakyReLU, ELU, Tanh, Softmax; no weights, `m_as_weight` distinguishes them).
- `Loss` (`loss.h`, currently only `Mse`) and `Optimizer` (`optimizers/optimizer.h`, currently only `Adam`) are header-only.
- `SaveModel` / `LoadModel` use a custom binary format (layer count, then each layer via `SaveLayer`). `LoadModel` reconstructs **every** layer with `Fc_Layer::LoadLayer` and always attaches `Mse`, and does not restore an optimizer — supporting other layer types or losses in saved models means adding a type tag to the format.
- Some source comments are in Traditional Chinese.

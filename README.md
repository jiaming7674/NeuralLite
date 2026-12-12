# NeuralLite

NeuralLite is a lightweight C++ neural network framework supporting basic forward/backward propagation, model saving/loading, and includes XOR and reinforcement learning game examples.

## Requirements

- **OS**: Windows 10/11
- **Compiler**: g++ (recommended: MSYS2 or MinGW-w64)
- **Libraries**:
  - [Eigen](https://eigen.tuxfamily.org/) (matrix operations)
  - [Raylib](https://www.raylib.com/) (for game example)
  - Windows system libraries: `opengl32`, `winmm`, `gdi32`
  - pthread (multithreading)

> **Note**: Make sure Eigen and Raylib are installed and available in `/ucrt64/include` and `/ucrt64/lib`.

## Project Structure

```
NeuralLite/
├── neural/
│   ├── inc/         # Header files
│   └── src/         # Source files
├── examples/        # Example programs (xor.cpp, game.cpp, spiral.cpp, cartpole.cpp, pendulum.cpp, walker.cpp; shared DQN/TD3 agents in rl/, 2D physics in walker/) and unit tests (tests.cpp)
├── models/          # Saved model weights (models/pretrained/ holds the committed humanoid baseline)
├── doc/             # Detailed guides in Traditional Chinese (build, models, walker training)
├── bin/             # Compiled object files
├── Makefile         # Build script
└── README.md
```

## Build & Run

### 1. Build the project

Open terminal (MSYS2 or MinGW-w64) in the project root and run:

```
make
```

By default, this compiles `examples/game.cpp` and produces the `run` executable. Both MSYS2 `make` and `mingw32-make` work; Eigen is located automatically from the compiler.

### 2. Run the example

```
./run
```

The game example (a DQN agent that learns to steer to the green goal) also has headless modes:

```
./run --train 60000   # train without a window, evaluate 1000 episodes, save game_model
./run --eval 1000     # evaluate the saved game_model
./run                 # GUI: loads game_model if present; hold F to fast-forward, arrow keys move the goal
```

### 3. Build other examples (e.g. XOR)

Pass `MAIN` on the command line:

```
make MAIN=xor
make MAIN=tests   # run the unit tests
make MAIN=spiral  # spiral classification demo (./run.exe --train 300 for headless)
make MAIN=cartpole  # CartPole DQN (./run.exe --train 100000, then ./run.exe for the GUI)
make MAIN=pendulum  # Pendulum swing-up TD3 (./run.exe --train 30000, then ./run.exe)
make MAIN=walker    # 2D humanoid walking with TD3 (./run.exe --eval 20 --gait 2.0 --stairs 0.12 --slopes 10)
./run
```

## Documentation (`doc/`)

Detailed guides (in Traditional Chinese) are available in `doc/`:
- [編譯與執行指南](doc/build-and-run.md)
- [範例程式與模型載入說明](doc/examples-and-models.md)
- [Walker 人形角色訓練與測試指南](doc/walker-training.md)

### 4. Clean build files

```
make clean
```

## FAQ

- If Eigen or Raylib are not found, please check your include/library paths.
- If you encounter build errors on Windows, ensure MinGW-w64/MSYS2 and required libraries are installed.

## Contributing

Feel free to open issues or submit pull requests
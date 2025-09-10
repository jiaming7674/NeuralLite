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
├── examples/        # Example programs (xor.cpp, game.cpp)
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

By default, this compiles `examples/game.cpp` and produces the `run` executable.

### 2. Run the example

```
./run
```

### 3. Build other examples (e.g. XOR)

Edit the `Makefile`, change `MAIN=game` to `MAIN=xor`, then rebuild:

```
make clean
make
./run
```

### 4. Clean build files

```
make clean
```

## FAQ

- If Eigen or Raylib are not found, please check your include/library paths.
- If you encounter build errors on Windows, ensure MinGW-w64/MSYS2 and required libraries are installed.

## Contributing

Feel free to open issues or submit pull requests
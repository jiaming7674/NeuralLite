# 編譯與執行指南

本文件說明如何在 Windows（MSYS2 UCRT64 / PowerShell）環境下安裝相依套件、選擇不同範例進行編譯，以及如何執行程式。

---

## 1. 環境需求

目標開發環境為 **Windows 10/11 + MSYS2 UCRT64**。請在 **MSYS2 UCRT64** 終端機中安裝編譯器與函式庫：

```bash
pacman -S mingw-w64-ucrt-x86_64-{gcc,eigen3,raylib,make} make
```

- **Eigen 路徑**：[Makefile](file:///c:/Users/jiami/Documents/Workspace/NeuralLite/Makefile) 會自動由 `g++ -print-file-name=libstdc++.a` 推算 `../include/eigen3`，不需手動寫死路徑；若有自訂需求可傳入 `EIGEN_INC=...`。
- **Raylib 連結**：所有範例都會連結 `-lraylib -lopengl32 -lwinmm -lgdi32`。

---

## 2. 選擇範例進行編譯

專案使用 `MAIN` 變數指定要編譯 `examples/<MAIN>.cpp`，輸出執行檔固定為 `run.exe`（`Makefile` 會透過 `bin/main-<MAIN>.stamp` 在切換 `MAIN` 時自動重新連結）。

### 可用的 `MAIN` 選項

| `MAIN` 名稱 | 對應原始碼 | 說明 |
|---|---|---|
| `game`（預設） | `examples/game.cpp` | Raylib 2D 導航小遊戲（Double DQN） |
| `walker` | `examples/walker.cpp` | 2D 人形雙足／單腳機器人走路與上下階梯（TD3） |
| `pendulum` | `examples/pendulum.cpp` | 單擺連續力矩控制擺盪（TD3） |
| `cartpole` | `examples/cartpole.cpp` | 倒立擺平衡（DQN） |
| `spiral` | `examples/spiral.cpp` | 三分類螺旋資料視覺化（SoftmaxCrossEntropy） |
| `xor` | `examples/xor.cpp` | XOR 訓練與模型存檔／讀檔驗證 |
| `tests` | `examples/tests.cpp` | `neural/` 單元測試（梯度檢查、存讀檔、種子重現） |

### 編譯指令範例（MSYS2 UCRT64）

```bash
# 編譯預設範例 (game)
make

# 編譯指定範例，例如人形角色 walker
make MAIN=walker

# 開啟針對本機 CPU 最佳化的編譯旗標（訓練速度約可快 ~2 倍）
# 注意：修改 CFLAGS 前請先執行 make clean，因為 .o 檔不會追蹤編譯旗標變更
make clean
make MAIN=walker CFLAGS="-O3 -march=native"

# 編譯並執行單元測試（結束碼 0 代表全部通過）
make MAIN=tests && ./run.exe
```

> 若使用 `mingw32-make`，命令列用法完全相同。

---

## 3. 執行方式（MSYS2 vs PowerShell）

### 在 MSYS2 UCRT64 終端機執行

```bash
./run.exe
```

### 在 Windows PowerShell 執行

若直接從 PowerShell 開啟執行檔（特別是 GUI 視窗），請確保 `C:\msys64\ucrt64\bin` 在 `PATH` 中（以便載入 MSYS2/MinGW 執行期 DLL）：

```powershell
cd C:\Users\jiami\Documents\Workspace\NeuralLite
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
.\run.exe --gait 2.0 --stairs 0.12 --slopes 10
```

若想切換回其他範例，只需先重新 `make MAIN=<名稱>` 再執行 `./run.exe` 即可。

---

## 4. 延伸閱讀

- 範例與模型載入方式：[examples-and-models.md](examples-and-models.md)
- 人形走路／上下階梯訓練與測試指南：[walker-training.md](walker-training.md)

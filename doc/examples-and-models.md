# 範例程式與模型載入說明

本文件說明 `models/` 目錄的用途、各範例的預設模型檔案，以及如何載入定版模型或自行訓練測試。

---

## 1. `models/` 目錄結構與版本控管

所有範例產生的權重檔案統一保存於專案根目錄下的 `models/` 資料夾中（程式呼叫 `Network::SaveModel()` 時會自動建立父目錄）：

```text
models/
├── pretrained/                  # 隨 Git 保留的定版預訓練模型
│   ├── humanoid_model_actor
│   ├── humanoid_model_critic1
│   └── humanoid_model_critic2
│
├── humanoid_model_*             # 本地訓練或覆蓋產生的模型（.gitignore 忽略）
├── pendulum_model_*             # 單擺模型（.gitignore 忽略）
├── cartpole_model               # 倒立擺模型（.gitignore 忽略）
├── game_model                   # 2D 導航遊戲模型（.gitignore 忽略）
├── spiral_model                 # 螺旋分類模型（.gitignore 忽略）
└── test                         # XOR 測試模型（.gitignore 忽略）
```

- **定版預訓練模型**：`models/pretrained/` 內保存已訓練完成的人形雙足步行＋上下階梯／斜坡模型（支援 `--gait 2.0`，在平地、滿難度 `0.12 m` 階梯與 `10°` 斜坡皆經過 20 回合測試 0% 跌倒）。
- **本地訓練隔離**：所有 `--train` 指令預設寫入 `models/<name>`（已被 `.gitignore` 忽略），不會覆蓋或弄髒 `models/pretrained/`。

---

## 2. 快速載入定版人形模型測試

編譯 `walker` 後即可直接載入隨專案附帶的定版模型（當本地 `models/humanoid_model_actor` 不存在且開啟 `--gait` 時，`walker` 會自動 fallback 讀取 `models/pretrained/humanoid_model_*`，也可用 `--model` 顯式指定）：

### 無頭數值評估（`--eval`）

```bash
make MAIN=walker CFLAGS="-O3 -march=native"

# 測試滿難度階梯 (12 cm) + 斜坡 (10 度)
./run.exe --eval 20 --gait 2.0 --stairs 0.12 --slopes 10

# 測試純平地步行
./run.exe --eval 20 --gait 2.0

# 顯式指定模型前綴（不加 _actor 後綴）
./run.exe --eval 20 --gait 2.0 --stairs 0.12 --slopes 10 --model models/pretrained/humanoid_model
```

### 開啟 GUI 互動檢視

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
.\run.exe --gait 2.0 --stairs 0.12 --slopes 10
```

> **注意**：`models/pretrained/humanoid_model_*` 是在開啟 `--gait` 時訓練的（觀測維度包含 2 維步態時鐘 `sin/cos`），載入評估或續訓時**必須加上 `--gait`（例如 `--gait 2.0`）**，否則觀測維度會不符。

---

## 3. 其他範例的編譯、訓練與測試對照表

| 範例 (`MAIN`) | 預設模型路徑 | 無頭訓練指令 | 評估 / 載入測試指令 | GUI 模式說明 |
|---|---|---|---|---|
| `walker` | `models/humanoid_model_*`（或 `models/hopper_model_*`） | `./run.exe --train 300000 --gait 2.0` | `./run.exe --eval 20 --gait 2.0` | 載入模型播放，若無模型則即時學習；可滑鼠拖拽／彈飛 |
| `pendulum` | `models/pendulum_model_{actor,critic1,critic2}` | `./run.exe --train 30000` | `./run.exe --eval 20` | 載入模型演示倒立擺起擺；無模型則即時學習 |
| `cartpole` | `models/cartpole_model` | `./run.exe --train 100000` | `./run.exe --eval 20` | 載入模型維持車桿平衡；無模型則即時學習 |
| `game` | `models/game_model` | `./run.exe --train 60000` | `./run.exe --eval 1000` | 載入模型並持續學習；按住 `F` 加速、方向鍵移動目標 |
| `spiral` | `models/spiral_model` | `./run.exe --train 300` | `./run.exe --eval` | 視窗顯示即時訓練與三分類決策邊界 |
| `xor` | `models/test` | `./run.exe`（訓練 10000 epoch 並存讀驗證） | — | 純終端機輸出 |
| `tests` | 暫存檔（自動刪除） | — | `./run.exe` | 執行全部單元測試（exit code 0 = 全部通過） |

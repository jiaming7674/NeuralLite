# Racer 訓練交接文件（2026-12-22）

接手者：Gemini（或任何後續代理）。請先讀本文件，再讀 `doc/racer-oval-training-plan.md`（§7–§9 為前期實測結果）與 `CLAUDE.md` 的 Racer 一節。

## 1. 最終目標（使用者已確認）
在**沒看過的隨機賽道**上，AI 能在短時間內完賽，並在「需要重煞的小彎」甩尾過彎；大彎維持抓地。甩尾版本的圈速最多比階段 2 慢 **5%**（以 30 條驗收賽道的最佳單圈總和比較）。目標動作：直線高速 → 重煞 → 小彎甩尾。不是只跑橢圓。

## 2. 目前狀態
> 下表是地圖感測器、20 Hz 的舊結果。**最新結果（車上感測器、40 Hz）見第 8 節**：不甩尾用 `racer_ob_s3_d`，甩尾用 `racer_ob_ds_a`。

| 階段 | 狀態 | 最佳模型 |
|---|---|---|
| 1 DAgger 模仿 bot | 通過 | `models/racer_base_s2` |
| 2 加速（不甩尾） | **通過** | `models/racer_fast_e`：30/30，1,203.6 s（`racer_s4.exe` 實測 1,203.7 s，門檻 < 1,211.8 s），直線 \|steer\| 0.015，橢圓極速 206 km/h |
| 3 甩尾 | **部分突破（尚未完全通過）** | **`models/racer_d4_a`**（BC 12 + TD3）：前 30 條 **28/30（93.3%）**、小彎甩尾 **339 m**（90 條 **84/90**、**783 m**）；共同 28 條圈速 **1,055.5 s**（快於 `racer_fast_e` 同 28 條 1,065.2 s 約 0.9%）；橢圓 208 km/h 直線 \|steer\| **0.003** / \|Δsteer\| **0.002**（無微抖）。未達完美原因：`standard`（第 1 圈 0.19 處）與 `1018` 撞牆，未達 30/30，且僅約 1/3 賽道有顯著甩尾 |

階段 3 的通過條件：30 條驗收賽道 ≥ 9/10（建議 30/30）完賽、小彎有穩定甩尾（甩尾距離明顯 > 0）、直線不晃動（含高速無微抖）、圈速總和 ≤ 1,203.6 × 1.05 ≈ **1,263.8 s**。

## 3. 階段 3 實測結果與下一步方向

### 3.1 已驗證有效的做法
1. **跨過 `0.15 rad` 門檻必須靠「混合老師 BC 預訓練」**：
   - 僅把 `racer_c2_s3` 軌跡放進 replay buffer 而不做 BC（`racer_d3_a..d`），跑 40k 步後評估甩尾仍是 `0 m`（TD3 局部梯度被困在抓地局部最佳解）。
   - 改在 critic warm-up 前執行**乾淨回合混合老師 BC**（直線／大彎用 `racer_fast_e`、小彎 `InDriftZone` 或 `|BodySlip| > 0.12` 用 `racer_c2_s3`，濾除 crash / wrong way / stuck 回合，**12–15 epochs**），第 0 步就能穩定產出 `219–409 m` 小彎甩尾（30 epochs 會過擬合、完賽率掉到 12/22）。
2. **高速方向盤高頻微抖已由訓練端 `--smooth` 徹底解決**：
   - 使用者明確要求**不要改 `PedalRamp`**（不加推論端濾波或車速限速）。
   - 將 `td3.h` 的 `actorSmooth` 乘上 per-sample `anchorScale`（直線／大彎 = `1.0`、小彎 = `0.0`）並開 `--smooth 0.2~0.3` 後，橢圓 208 km/h 高速直線每步轉向變化量 `|Δsteer|` 由 `0.016–0.037` 降至 **`0.002`**（`racer_d4_a`），且不影響小彎反打。
3. **本輪 4 組完整比較（`racer_s4.exe`，`--drift-min-speed 5.5 --drift-curvature 0.0167`，各 2 圈）**：
   - `racer_d4_a`（BC 12, drift 0.15, smooth 0.2）：前 30 條 **28/30 / 339 m**，90 條 **84/90 / 783 m**，橢圓 145.3 s（`steer 0.003 / dSteer 0.002`）。
   - `racer_d4_c`（BC 15, drift 0.20, smooth 0.3）：前 30 條 **28/30 / 76 m**，90 條 **82/90 / 266 m**，橢圓 146.1 s（`steer 0.005 / dSteer 0.007`）。
   - `racer_d4_b`（BC 15, drift 0.20, smooth 0.2）：90 條 59/90 / 70 m（多條起跑線卡住）。
   - `racer_d4_d`（BC 15, drift 0.25, smooth 0.3）：90 條 58/90 / 258 m。

### 3.2 剩餘瓶頸與建議下一步
- **瓶頸**：BC 後原本有 `219–409 m` 甩尾，但進入 TD3 後大幅回落。研判主因是本輪仍用嚴格的 `--crash-impulse 1200 --crash-penalty 10`（輕微擦牆就終止回合、損失 `-10` 加後續前進分），而一個小彎甩尾僅賺約 `+2~+3` 分，critic 因而把策略拉回保守抓地（過去學出 4,351 m 甩尾的 `c2_s3` 用的是 Stage 2 預設 `5000 / 5`）。
- **建議下一步**：
  1. 請先確認使用者用 GUI 觀看 `models/racer_d4_a`（`oval`、`random 1002`、`random 1015`、`standard`）後的實際回饋。
  2. 若需補強至 `30/30` 完賽＋更高小彎甩尾覆蓋率：從 `models/racer_d4_a`（或重新 BC 12 epochs）出發，將 `--crash-impulse` 放寬至 **`3000`**、`--crash-penalty 5`（保留 `wallScale` 漸進扣分但避免輕擦就截斷），維持 `--smooth 0.2`、`--anchor 1.0 -> 0.5`、`--corner-anchor 0.0`，並針對 `standard` 0.19 處撞牆做補強微調。

## 4. 環境與指令
建置（Windows PowerShell 呼叫 MSYS2 UCRT64；**務必用環境變數傳 `CFLAGS`，避免 PowerShell 吃掉雙引號導致漏編 `-march=native`**）：
```powershell
$env:MSYSTEM='UCRT64'; $env:CHERE_INVOKING='1'; $env:CFLAGS='-O3 -march=native'; C:\msys64\usr\bin\bash.exe -lc 'cd /c/Users/jiami/Documents/Workspace/NeuralLite && make clean && make MAIN=racer && ./run.exe --check && cp run.exe racer_s4.exe'
```
- 改 CFLAGS 前先 `make clean`。建置後把 `run.exe` 複製成獨立檔（目前固定執行檔為 **`racer_s4.exe`**）再跑訓練與評估，避免重建時被鎖住。
- 在 PowerShell 直接跑 `.exe` 時需先補 `PATH`：`$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH`。
- 同一模型用不同編譯旗標，30 條中會有 ±2 條完賽差異，**差 1–2 條屬雜訊**。評估請固定同一個執行檔。
- 機器 8 個邏輯核心；同時最多跑 5 組訓練（實測 4 組並行跑 150k 步約 3 小時）。
- 每次改程式後必跑：`racer --check`（應 `PASSED: 0 failed`），改到 `neural/` 或 `rl/td3.h` 再跑 `make MAIN=tests`（53 項）。

驗收評估（務必帶小彎門檻，才能對齊訓練指標）：
```powershell
.\racer_s4.exe --eval 90 --laps 2 --stage 2 --drift-min-speed 5.5 --drift-curvature 0.0167 --model models/racer_d4_a
```
前 30 條（標準 + 1001..1029）為驗收集，其餘 60 條確認泛化。（1047、1048 失敗的原因見 8.5。）

本輪最佳模型 `racer_d4_a` 的訓練指令：
```powershell
.\racer_s4.exe --train 150000 --stage 2 --seed 1 --from models/racer_fast_e --drift-demo models/racer_c2_s3 --drift-demo-steps 50000 --drift-bc-epochs 12 --critic-warmup 20000 --episode-time 25 --start-speed 60 --oval-share 0.25 --hairpin-share 0.5 --hard-starts 0.25 --mid-drift-starts 0.25 --time-penalty 0 --straight-steer 0.2 --straight-yaw 0.2 --crash-impulse 1200 --crash-penalty 10 --noise 0.05 --corner-noise 0.10 --target-noise 0.05 --actor-lr 1e-4 --eval-tracks 20 --drift-min-speed 5.5 --drift-curvature 0.0167 --anchor 1.0 --anchor-end 0.5 --corner-anchor 0.0 --smooth 0.2 --drift-scale 0.15 --model models/racer_d4_a
```
已新增的階段 3 CLI：`--drift-min-speed`（m/s）、`--drift-curvature`（1/m）、`--drift-demo`（教師模型前綴）、`--drift-demo-steps`、`--drift-bc-epochs`、`--corner-anchor`（小彎 anchor 權重倍率）、`--corner-noise`（小彎探索噪音）、`--mid-drift-starts`（獨立彎中側滑起點比例）。

## 5. 程式結構速覽
- `examples/racer/race_env.h`：環境、觀測 56 維、獎勵（`DriftQuality()` 側滑視窗 0.15/0.25–0.60/0.85 rad）、`InDriftZone()`（前看 24 m 判定小彎區段）、`midDriftStarts` 獨立起點比例。
- `examples/racer/trainer.h`：`TrainOptions`、`CollectDriftDemonstrations()`（乾淨回合混合老師收集＋可選 BC 預訓練）、`EvaluateRacer()`（已修正套用 `driftMinSpeed` / `driftMinCurvature`）、`FindRacerModel()`（已修正：明確傳 `--model` 且檔案不存在時不再靜默 fallback 成 `racer_c2_s3`）、`TrainDagger()` 與 `EvalSummary::Score()`。
- `examples/racer/bot.h`：腳本 bot（DAgger 老師用 `yawDamping 0.2 / calmSpeed 30`）。
- `examples/rl/td3.h`：TD3 + per-sample `anchorScale`（`SetAnchor` 與直線限定 `actorSmooth` 共用）、舊 50 維模型載入時自動加寬。
- 模型檔：`models/racer_<name>_{actor,critic1,critic2}`。

## 6. 規則與注意事項
- 8.5 以前的改動已提交（`ea56942`）；8.6 以後的改動（`examples/racer.cpp`、`examples/racer/race_env.h`、`examples/racer/trainer.h`、`CLAUDE.md`、本文件）**還沒提交**。使用者未要求就不要 commit / push。
- **不要改 `PedalRamp`**（使用者明確要求不加推論端濾波或車速限速，方向盤平滑由訓練端 `--smooth` 處理）。
- 不要覆寫既有模型（`racer_c2_s3_*`、`racer_base_s2`、`racer_fast_*`、`racer_drift_*`、`racer_d3_*`、`racer_d4_*`）；新模型用新名稱。
- 不要改 GUI 對手 bot 的預設行為（老師設定是 opt-in）。
- 只停止自己啟動的行程。
- 回報要誠實：沒達標就說沒達標，不要把階段 3 說成通過。
- 使用者慣用繁體中文。
- 同一問題修兩次仍無效就停下來記錄原因，不要無限重試。

## 7. 已知結論（避免重做）
- 更快的 bot 設定只賺約 0.6%，煞車更重會大量撞牆；速度必須由 RL 學 racing line。
- 把直線晃動訓練掉可行，但曾損失過彎可靠度；anchor + 小噪音 + 暖機 critic + 直線限定 `--smooth` 是有效配方。
- 起點的 critic 未訓練（DAgger 模型），微調前必須 `--critic-warmup`。
- 純靠 replay buffer 放示範不做 BC 無法跨過 `0.15 rad` 側滑門檻；必須先做短輪次乾淨混合老師 BC（12–15 epochs）。
- 評分函式 bonus 為 `max(1000, 100·賽道數) − 圈速總和`，否則未完賽者會勝出。
- 完成階段 3 後請更新 `doc/racer-oval-training-plan.md` 並視需要更新 `CLAUDE.md`。

## 8. 車上感測器、40 Hz、單精度（2026-12-23）

使用者的目標：看看**只靠車上感測器**能把車控制到什麼程度（不必模擬真人的反應延遲）。

### 8.1 改了什麼
- **單精度**：網路改用 `float`（`neural/inc/types.h`），模型檔格式不變。同種子的 DAgger 442 → 258 秒，TD3 359 → 191 秒（各 2 組並行），成績相同等級。
- **`DriverSpec`**（`race_env.h`）：`--sensors map|onboard`、`--rate 20|40`、`--steer linear|fine`，存在 `<模型>_spec`。沒有這個檔的舊模型照舊（地圖感測器、20 Hz、線性），成績與改動前逐條相同。**搬移模型時要連 `_spec` 一起搬。**
- `onboard`：44 個輸入，沒有中心線點，也不加曲率（使用者認為那是作弊）。
- `--teacher P`：DAgger 可以用現有模型當老師，老師用自己的感測器。
- `--train-every N`：每 N 次決策更新一次網路。
- GUI 沒指定模型時，預設改為 `racer_d4_a`（原本會載入直線打滿舵的 `racer_c2_s3`）。`--ai --shot` 截圖時由 AI 駕駛。

### 8.2 模仿訓練（老師 `racer_fast_e`、40 Hz、16 輪，4 組並行約 11 分鐘）
評估：`--eval 90 --laps 2 --stage 2`。「來回」= 橢圓直線 150 km/h 以上，每秒方向盤來回修正次數。

| 模型 | 感測器 / 方向盤 | 前 30 條 | 圈速總和 | 後 60 條 | 橢圓來回 |
|---|---|---|---|---|---|
| `racer_fast_e` 直接改 40 Hz | 地圖 / 線性 | 30/30 | 1,201.3 s | 58 | 0.66 |
| `racer_ob_a` | 地圖 / 線性 | 30/30 | 1,199.4 s | 58 | 0.36 |
| `racer_ob_b` | 車上 / 線性 | 30/30 | 1,194.2 s | 59 | 1.25 |
| `racer_ob_c` | 車上 / 細刻度 | 30/30 | 1,196.7 s | 59 | 6.85 |
| `racer_ob_c2`（種子 2） | 車上 / 細刻度 | 29/30 | （少 1 條） | 59 | 9.34 |

- **拿掉中心線點沒有變差**，差距在雜訊範圍內。
- **細刻度本身沒有減少抖動**，模仿訓練中各輪的抖動起伏很大（0.3–9.7 次/秒）。

### 8.3 短強化學習（2 萬步，只有 1 萬次更新，`--smooth 0.2`）
| 起點 | 前 30 條 | 圈速總和 | 後 60 條 | 橢圓來回 |
|---|---|---|---|---|
| b（線性） | 30/30 | 1,187.9 s | 58 | 1.25 → 3.17 |
| **c（細刻度）→ `racer_ob_fast1`** | 30/30 | **1,184.9 s** | 57 | 6.85 → **0.19** |
| c2（細刻度） | 28/30 | （少 2 條） | 58 | 9.34 → 1.64 |
| c2，`--smooth 1.0` | 28/30 | （少 2 條） | 58 | 9.34 → 0.65 |

- 細刻度的三組在加上 `--smooth` 後抖動都大幅下降，線性的那一組沒有。每種只有 1–2 顆種子，還不能算定論。
- 圈速變快，但其他賽道多出撞牆或卡住，2 萬步不夠，也還沒練甩尾。

`racer_ob_fast1` 的指令：
```powershell
.\run.exe --train 20000 --stage 2 --seed 1 --critic-warmup 10000 --train-every 2 --episode-time 25 --start-speed 60 --oval-share 0.25 --hairpin-share 0.5 --hard-starts 0.25 --time-penalty 0 --straight-steer 0.2 --straight-yaw 0.2 --crash-impulse 1200 --crash-penalty 10 --noise 0.05 --target-noise 0.05 --actor-lr 1e-4 --anchor 1.0 --anchor-end 0.5 --drift-scale 0 --smooth 0.2 --from models/racer_ob_c --model models/racer_ob_fast1
```

### 8.4 完整階段 2（2026-12-23，30 萬步，4 組並行約 63 分鐘）
共同設定：`--train 300000 --stage 2 --critic-warmup 40000 --train-every 2 --episode-time 25 --start-speed 60 --oval-share 0.25 --hairpin-share 0.5 --hard-starts 0.3 --time-penalty 0 --straight-steer 0.2 --straight-yaw 0.2 --crash-impulse 1200 --crash-penalty 10 --noise 0.05 --target-noise 0.05 --actor-lr 1e-4 --drift-scale 0 --smooth 0.2 --eval-tracks 20`

| 模型 | 起點 / 種子 / `--anchor` → `--anchor-end` | 前 30 條 | 後 60 條 | 共同 29 條圈速 | 共同 55 條圈速 | 來回：橢圓 / 其他賽道 |
|---|---|---|---|---|---|---|
| `racer_ob_c`（起點） | — | 30 | 59 | 1,159.0 s | 2,107.1 s | 6.85 / 4.83 |
| `racer_ob_fast1` | c / 1 / 1.0 → 0.5（2 萬步） | 30 | 57 | 1,147.4 s | 2,089.0 s | 0.19 / 1.61 |
| **`racer_ob_s2_a`** | c / 1 / 1.0 → 0.3 | **30** | **59** | 1,137.7 s | 2,075.9 s | 0.31 / 1.71 |
| `racer_ob_s2_b` | c / 2 / 1.0 → 0.3 | 30 | 59 | 1,138.9 s | 2,075.4 s | 0.21 / 2.45 |
| `racer_ob_s2_c` | c / 1 / 0.5 → 0.05 | 29 | 58 | 1,128.3 s | 2,062.7 s | 0.44 / 0.55 |
| `racer_ob_s2_d` | c2 / 2 / 0.5 → 0.05 | 29 | 58 | 1,122.0 s | 2,047.9 s | 0.24 / 1.01 |

- 圈速只加總 7 個模型（上表 6 個加 `racer_fast_e` 40 Hz）都完賽的賽道，左右兩欄分別取自前 30 條與後 60 條。
- **採用 `racer_ob_s2_a`**：前 30 條總和 1,174.8 s（`racer_ob_c` 1,196.7、`racer_fast_e` 20 Hz 1,203.6）。完賽的賽道中只有 random 1031 撞牆。b 的速度相同，但有 4 條完賽賽道撞牆。
- 存檔是依前 20 條隨機賽道加橢圓的成績挑選，所以前 30 條的數字略為偏樂觀。後 60 條沒有參與挑選，也快了約 1.5%。
- 放寬 anchor（c、d）更快，但各多撞 2 條，且訓練末段完賽數下降（c 最後 19/22、d 最後 20/22）。a、b 每次評估都是 22/22。
- **random 1048**：機器人、`racer_fast_e` 和所有新模型都沒跑完 2 圈，原因見 8.5。
- 甩尾幾乎是 0（這階段沒有給獎勵）。

### 8.5 random 1048 為什麼撞（2026-12-23）
撞車點在一圈的 0.43–0.48 處（評估表的 `laps` 是完成比例，2 圈時要乘 2）。這段是長下來的全油門路段（約 157 km/h）→ 緩左彎 → 右小折（半徑約 210 m，s 488–508）→ 急左彎（半徑 17 m，s 562，約 45 km/h）。煞車區正好在小折上。

對照實驗（每種條件 41 個起步位置，看能否通過這個彎）：

| 模型 | 原樣 | 開 ABS | 煞車 ≤ 0.5 | 彎前先降到約 130 km/h | s 480 的車速 |
|---|---|---|---|---|---|
| `racer_ob_s2_a` | 0 | 0 | 0 | **41** | 156 km/h |
| `racer_ob_s2_b` | 0 | 0 | 0 | **41** | 151 km/h |
| `racer_ob_s2_d` | 41 | 41 | 41 | 41 | 146 km/h |
| `racer_fast_e`（20 Hz） | 1 | **41** | **41** | **41** | 132 km/h |

- **a、b：煞車太晚**。從 156 km/h 降到 45 km/h 約需 100 m，它們在彎前約 50 m 才重踩。後輪鎖死會更糟，但不是主因（開 ABS 仍全撞）。
- **`racer_fast_e`：後輪煞到鎖死而打滑**。bot 則是在前面的緩彎就擺尾失控，與這個彎無關。
- **不是感測器不足**：沿車道看，192 m 前就看得到這個彎；同樣感測器的 d 能通過。d 第 2 圈來得更快，仍會撞。
- **訓練時沒遇過**：以 > 135 km/h 到達半徑 < 25 m 的彎，訓練的 41 條賽道有 11 個，但煞車區內有反向小折的是 0 個；評估的 90 條有 4 個（1010、1025、1038、1048）。常撞的 1001、1025、1047、1048、1060 都有「高速接急彎」。

### 8.6 擴大賽道池補訓（2026-12-23，30 萬步，4 組並行約 65 分鐘）
新選項：`--track-pool N`（訓練用隨機賽道 1..N，最多 1000）、`--fast-corners X`（有 X 的回合從「高速接急彎」前 120–260 m 出發）、`--eval-seed S`（評估賽道從 S 開始，至少 1001）。

從這裡開始，訓練中挑存檔用標準賽道 + 2001..2039，1001..1089 與 2040..2090 不參與挑選。設定：8.4 的共同設定改為 `--critic-warmup 30000 --track-pool 200 --eval-tracks 40 --eval-seed 2001`。

| 模型 | 起點 / `--fast-corners` / anchor | 前 30 | 後 60 | 2040–2090（51 條） | 來回：橢圓 / 其他賽道 |
|---|---|---|---|---|---|
| `racer_ob_s2_a`（起點） | — | 30 | 59 | 50 | 0.31 / 1.71 |
| `racer_ob_s3_a` | s2_a / 0.25 / 0.5 → 0.15 | 28 | 57 | 48 | 0.24 / 1.43 |
| `racer_ob_s3_c` | s2_a / 0.4 / 0.3 → 0.1 | 30 | 59 | 49 | 0.19 / 0.19 |
| **`racer_ob_s3_d`** | s2_d / 0.3 / 0.5 → 0.15 | 29 | 60 | 51 | 0.20 / 0.37 |

- **不甩尾採用 `racer_ob_s3_d`**：141 條完賽 140 條（只撞 1025），1048 通過，共同賽道比 s2_a 快約 2.7%。之後再用全新的 3001..3100 驗證：**100/100**。
- `racer_ob_s3_b` 訓練中退步，沒有評估。

### 8.7 小彎甩尾（階段 3，2026-12-23）
所有甩尾工作都加 `--drift-min-speed 5.5 --drift-curvature 0.0167`。甩尾距離是 2 圈合計。

做法依序：
1. **雙老師 DAgger**（`--corner-teacher P --corner-look M`）：平常學 `racer_ob_s3_d`，小彎前 M 公尺起和側滑時學 `racer_c2_s3`。接手點要早（80–140 m）；24 m 太晚，甩尾少很多。→ `racer_ob_db_a..d`，最好的是 b（110 m）。
2. **TD3 微調**（20 萬步，嚴格撞牆 1200 / 10）→ `racer_ob_d6_a..d`。甩尾保住了（3.2 的瓶頸已解除），圈速變快、抖動變少，但**完賽率沒有提高**。失敗原因是煞太晚，或滑出去後救不回來。
3. **會先試開的老師**（`--safety 4`，`SafeTeacher`）：每 8 個決策把世界複製一份，加雜訊往前開 4 秒；會撞牆、打滑、停住或離中心線超過 8 m 時，改試單一老師，教撐得最久的那個。老師自己開 2001..2039 + 標準賽道是 40/40。只在訓練時使用，學生仍只靠車上感測器。→ `racer_ob_ds_a..d`。

| 模型 | 前 30 | 後 60 | 2040–2090 | 3001–3100 | 前 30 條甩尾 | 來回：橢圓 / 其他賽道 |
|---|---|---|---|---|---|---|
| `racer_ob_s3_d`（不甩尾） | 29 | 60 | 51/51 | 100/100 | 0 m | 0.20 / 0.37 |
| `racer_ob_db_b`（步驟 1） | 29 | 54 | 44/51 | — | 3,835 m | 1.25 / 6.81 |
| `racer_ob_d6_b`（步驟 2） | 29 | 54 | 45/51 | — | 4,534 m | 0.29 / 1.70 |
| **`racer_ob_ds_a`（步驟 3）** | **30** | 56 | 45/51 | 94/100 | 4,279 m | 0.30 / 1.18 |
| `racer_ob_ds_b` | 28 | 53 | 46/51 | — | 4,244 m | 0.37 / 1.00 |
| `racer_ob_ds_c` | 28 | 56 | 47/51 | 92/100 | 4,258 m | 0.13 / 0.98 |
| `racer_ob_ds_d` | 29 | 49 | 47/51 | 95/100 | 4,347 m | 0.20 / 0.97 |

**`racer_ob_ds_a` 對照通過條件：**
- 完賽：驗收 30/30。但它是從 4 個候選中看過成績才挑的，這個 30/30 偏樂觀；較可信的是全新賽道的 **94/100**，全部 241 條合計 225（93%）。
- 甩尾：前 30 條有 28 條、全新 100 條有 92 條出現甩尾（> 10 m）。
- 圈速：前 30 條總和 **1,137.6 s**（門檻 1,263.8 s）；共同賽道與 s3_d 相差不到 0.5%。
- 直線：**乾淨直線**（前方 80 m 無小彎、1 秒內沒有側滑）與 s3_d 同級（每次決策變化 0.0014 / 0.0024，s3_d 是 0.0014 / 0.0016；54–120 / > 120 km/h）。**但甩尾收尾與接近小彎時仍抖**：每秒來回約 12 次與 6–9 次（s3_d 約 0.4）。

結論：數字條件達到，但可靠度仍明顯低於不甩尾的版本（93% 對 99.6%），小彎前後的方向盤也還會抖。是否算通過由使用者看過 GUI 後決定。

`racer_ob_ds_a` 的指令（4 組並行約 33 分鐘）：
```powershell
.\run.exe --dagger 20 --sensors onboard --rate 40 --steer fine --teacher models/racer_ob_s3_d --corner-teacher models/racer_ob_d6_b --corner-look 80 --safety 4 --drift-min-speed 5.5 --drift-curvature 0.0167 --drift-scale 0.1 --track-pool 200 --fast-corners 0.25 --eval-tracks 40 --eval-seed 2001 --seed 1 --from models/racer_ob_d6_b --model models/racer_ob_ds_a
```

觀看：
```powershell
.\run.exe --track 1002 --ai --bots 0 --model models/racer_ob_ds_a
```

### 8.8 建議下一步
1. 使用者先用 GUI 看 `racer_ob_ds_a`（訓練時沒有對手車，建議 `--bots 0`）。
2. 若要減少小彎前後的抖動：可能的方向是讓 `--smooth` 在小彎也有作用（目前小彎內是 0），或讓老師的動作先平滑再教。都還沒試。
3. 若要提高完賽率：1–3 步各試過一次強化學習與安全教師，後者只有小幅進步。剩下的失敗集中在 1047、1061、1083、2069、2073 等常失敗的賽道。
4. `racer_ob_db_*`、`racer_ob_ds_*` 的 critic 沒訓練過，微調前要 `--critic-warmup`。

## 9. 搖桿與差速器修正（2026-12-24）
- **Xbox 搖桿**：`input.h`（轉向曲線、依車速限制、反打放寬、`GamepadTuning`）、`gamepad.h`（讀取與按鍵表）。震動在 `rumble.h`（直接呼叫 XInput，因為 raylib 在 Windows 不支援）：撞擊、草地、路緣用低頻馬達，輪胎打滑用高頻馬達；G 選單可選 off / weak / full。只送給 XInput 的第一支搖桿。
- **差速器計算錯誤已修正**（`vehicle.h`）：原本只對車輪慣量求解，漏了輪胎剛性，低速時強約 10 倍，打到底起步卡在 2–5 km/h；修正後 3 秒約 12–15 km/h，與細 16 倍的步距一致（`--check` 的 `[pulling away on full lock]`）。
- **第二步：低速差速器只對打滑出力**（`lsdFreeBelow` / `lsdFullAbove` = 6 / 12 m/s）：上一項修正後仍卡在約 15 km/h，因為差速器抗拒轉彎本來就有的內外輪轉速差，拖滑內側輪，TCS 又因此砍動力。現在打到底 5 秒約 34–36 km/h（搖桿轉向、六成以上油門）；43 km/h 以上行為不變。`--eval 90`：`racer_ob_s3_d` 88、`racer_ob_ds_a` 81、`racer_d4_a` 75，bot 30/30。
- 搖桿推到底的角度放寬約三成（`GamepadTuning::slipReserve` 1.3）；高速推到底會超過前輪抓地極限，轉得不會更急，但較穩。
- **現有模型不必重練**（第一步修正前 → 後，`--eval 90`，階段 1 的撞牆判定）：`racer_ob_s3_d` 88 → 88、`racer_ob_ds_a` 83 → 82、`racer_d4_a` 74 → 75；bot 30/30 → 30/30。第 8 節的數字是修正前、`--stage 2` 量的，不能直接對照。
- **煞車有同類誤差，刻意沒改**：25% 踏板、約 100 km/h 時減速度 5.4 m/s²，細步距是 3.7。AI 是照現在的煞車訓練的，修正後很可能要重練。
- DRIVER 面板有 TCS / ABS 燈號（綠 = 開）。
- 引擎蓋視角（`CamMode::Hood`）：C 鍵／搖桿 Y 依序為追車 → 引擎蓋 → 俯視 → 上帝；只在玩家手動開車時出現，AI 接手會跳回追車；這個視角不畫自己的車。

## 10. 音效（2026-12-24）
- **全部即時合成，沒有音檔**：`audio.h` 的 `SoundDirector`（遊戲執行緒：從鏡頭位置聽得到什麼、都卜勒、撞擊或刮擦）和 `Synth`（音效執行緒：產生波形）；`speaker.h` 用 raylib 播放。不影響物理和 AI（`vehicle.h` 只加兩個讀取函式）。
- 內容：直列六缸引擎（自己和其他車）、換檔、斷油、撞牆、車對車、沿牆刮擦、輪胎尖叫（前輪音較高、後輪較低）、草地、路緣、風切與路噪。
- 操作：G 選單的 Sound（off / low / medium / high，預設 medium），M 靜音；暫停、開選單、視窗在背景時安靜；`--shot` 和訓練不開音效裝置。
- 起步時聲音的轉速和轉速表不同：模型的離合器在 1200 rpm 瞬間接合，聲音改成持續滑動到車速跟上，否則音高會突然掉下來。
- 檢查：`--check` 的 `[sound]`；`--sound-demo 檔名.wav` 輸出約 30 秒試聽。音色調整在 `Synth::RunEngine`（共鳴頻率、`uneven[]` 各缸差異）、`Squeal`、`RunHit`。

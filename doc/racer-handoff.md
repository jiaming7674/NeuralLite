# Racer 訓練交接文件（2026-12-22）

接手者：Gemini（或任何後續代理）。請先讀本文件，再讀 `doc/racer-oval-training-plan.md`（§7–§9 為前期實測結果）與 `CLAUDE.md` 的 Racer 一節。

## 1. 最終目標（使用者已確認）
在**沒看過的隨機賽道**上，AI 能在短時間內完賽，並在「需要重煞的小彎」甩尾過彎；大彎維持抓地。甩尾版本的圈速最多比階段 2 慢 **5%**（以 30 條驗收賽道的最佳單圈總和比較）。目標動作：直線高速 → 重煞 → 小彎甩尾。不是只跑橢圓。

## 2. 目前狀態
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
前 30 條（標準 + 1001..1029）為驗收集，其餘 60 條確認泛化。（1047、1048 連 bot 都失敗，視為賽道難度。）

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
- **目前所有改動都未提交**（`CLAUDE.md`、`examples/racer.cpp`、`examples/racer/*.h`、`examples/rl/td3.h`、`doc/racer-oval-training-plan.md`、本文件）。使用者未要求就不要 commit / push。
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

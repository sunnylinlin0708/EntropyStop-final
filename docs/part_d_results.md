# 改良一實驗與全組結果表

## 平滑化設定

在每個 optimizer update 後，以當下與過去的熵更新平滑值，再用原本的 EntropyStop 規則判斷。EMA 用第一筆熵初始化。MA 在視窗尚未填滿時平均已取得的值。三種方法共用 AE、資料集、seed、評估子集與訓練設定。停止判斷不讀標籤，AUC 和 AP 僅用於事後評估。沿用專題的 `k=100`、`R_down=0.01`、`n_eval=1024`、batch size 1024 與 250 epochs 上限。

主比較事先固定 EMA `α=0.3`、MA `w=5`。學習率敏感度固定同一組平滑參數，對照 `0.001、0.01、0.1`。平滑參數敏感度固定 `lr=0.001`，比較 EMA `α=0.1、0.3、0.5` 和 MA `w=3、5、10`。三組實驗各使用 12 個資料集和 seed 0–4。所有參數設定都保留在結果表中。

## 平滑化結果

| 學習率 | 原版平均 AUC | EMA 平均 AUC | MA 平均 AUC |
|---|---:|---:|---:|
| 0.001 | 0.733651 | 0.732070 | 0.732131 |
| 0.01 | 0.719069 | 0.722938 | 0.722300 |
| 0.1 | 0.677856 | 0.709785 | 0.712609 |

在 `lr=0.001` 的主設定下，EMA 和 MA 的平均 AUC 都略低於原版，各在 3/12 個資料集提高。EMA 在 Glass 提高 0.49 個百分點，MA 在 Pendigits 提高 0.80 個百分點，兩種方法在 Yeast 都下降約 1.4 個百分點。

在 `lr=0.1`，EMA 和 MA 的平均 AUC 分別增加 3.19、3.48 個百分點，平均 AP 分別增加 1.98、2.58 個百分點。EMA 在 6/12 個資料集提高 AUC，MA 在 4/12 個資料集提高。Letter 的平均 AUC 提升最大，分別增加 24.04、24.56 個百分點。Pendigits 則分別下降 8.54、2.36 個百分點。兩種平滑平均都比原版多跑約 12 個 optimizer updates。這組結果支持特定資料集的高學習率改善，也顯示停止點可能延後。

| 平滑設定（lr=0.001） | 平均 AUC | 平均 AP | 平均更新步數 |
|---|---:|---:|---:|
| 原版 | 0.733651 | 0.319257 | 203.52 |
| EMA α=0.1 | 0.727008 | 0.318144 | 202.43 |
| EMA α=0.3 | 0.732070 | 0.318555 | 202.77 |
| EMA α=0.5 | 0.733946 | 0.319575 | 203.42 |
| MA w=3 | 0.733701 | 0.318488 | 203.28 |
| MA w=5 | 0.732131 | 0.318983 | 202.40 |
| MA w=10 | 0.731002 | 0.319266 | 198.48 |

主比較仍使用事先固定的 α=0.3 和 w=5。參數表中的結果用於描述敏感度。

## 全組表格與檢定口徑

- [combined_results.csv](../results/final/combined_results.csv) 合併 A、C、D 的主實驗，每個資料集、seed、方法只有一筆，`source` 標記來源。EntropyAE 在這張表使用 A 的正式基準。時間欄保留各組原始資料。
- [benchmark_results.csv](../results/final/benchmark_results.csv) 是六個方法在同一台 Windows 主機的 RTX 5060 Laptop GPU 重測的 360 筆配對結果。環境為 Python 3.14.10、PyTorch 2.14.1+cu130、PyG 2.6.1。停用逐步紀錄，並在計時區間的前後同步 CUDA。區間包含更新、停止指標和最佳模型快照，從資料準備與初始化後開始，到最終 checkpoint 評估前結束。
- [dataset_summary.csv](../results/final/dataset_summary.csv) 提供資料集層級的五個 seed 平均與樣本標準差。[method_summary.csv](../results/final/method_summary.csv) 根據同機重測，把 12 個資料集等權平均並報告資料集間樣本標準差。另附先按 seed 平均各資料集後計算的 seed 間樣本標準差。排名先在每個資料集內依五個 seed 的平均 AUC 或 AP 計算，同分取平均名次，再跨資料集平均。
- 相對訓練時間先在每個資料集內把五個 seed 的平均時間除以 VanillaAE 的平均時間，再跨資料集平均。總時間比則求兩種方法跨資料集的訓練時間總和之比。兩項的 VanillaAE 都是 1。
- [wilcoxon.csv](../results/final/wilcoxon.csv) 在同機重測的 AUC 和 AP 上分開檢定四種改良方法。配對單位是資料集，每個資料集先平均五個 seed。單尾假設為改良方法優於 EntropyAE。表格列出 12 個配對的勝負、平均差和各檢定的原始 p 值。
- [lr_by_dataset.csv](../results/final/lr_by_dataset.csv) 和 [parameter_by_dataset.csv](../results/final/parameter_by_dataset.csv) 提供各資料集的 AUC、AP、更新步數及相對於同學習率 EntropyAE 的差值。對應的 [學習率摘要](../results/final/lr_summary.csv) 和 [平滑參數摘要](../results/final/parameter_summary.csv) 等權平均 12 個資料集。

同機主比較中，EntropyAE 的平均 AUC 為 0.733651，平均 AP 為 0.319257，兩項皆為六種方法中最高。平均相對訓練時間約為 VanillaAE 的 0.50 倍。EMA 與 MA 分別為 0.48 與 0.49 倍，SilhouetteAE 為 1.56 倍。在 `lr=0.001` 的八項單尾檢定中，最小 p 值為 0.689，沒有證據支持四種改良方法在主設定下優於 EntropyAE。高學習率的改善是敏感度實驗中的描述性結果。

## 最終圖表

| 圖表 | 讀圖重點 |
|---|---|
| [各資料集 AUC](../figures/final/auc_by_dataset.png) | 同機主比較的六個方法，每個資料集取五個 seed 的平均。 |
| [平均排名](../figures/final/average_rank.png) | 分別依 AUC 與 AP 排名。1 為最佳，同分取平均名次。 |
| [相對訓練時間](../figures/final/training_time.png) | 各資料集先除以 VanillaAE 的時間，再做等權平均。 |
| [學習率敏感度](../figures/final/lr_sensitivity.png) | 三條方法曲線各自對應同一組學習率，AUC 和 AP 分開顯示。 |

B 的原始熵和 AUC 曲線見 [B 分析圖](../figures/analysis/)。C 的分群曲線和相關性比較見 [C 實作說明](part_c_alt_metrics.md)。

## 平滑化預想問答

**為什麼用 EMA 與 MA？** EMA 讓最近的熵有較高權重，MA 平均最近固定步數。兩種方法都可以在線上訓練中逐步更新，適合接入早停。

**平滑會不會延後停止？** 會因資料集與設定而異。主比較的三個方法平均更新步數相近。在 `lr=0.1` 時，兩種平滑平均多跑約 12 步，也觀察到較高的平均 AUC 和 AP。

**為什麼主比較維持 α=0.3、w=5？** 這是事先固定的設定。其餘設定的結果完整列在敏感度表，可以看結果對參數的依賴程度。

**可以說平滑普遍有效嗎？** 主比較中原版平均 AUC 和 AP 最高。高學習率的平均改善受部分資料集帶動，適合描述為特定情境下的收益。

## 重跑指令

以下指令供全新輸出目錄使用。若目前目錄已存在，為新跑法指定新的 `--out`。重新彙整正式 CSV 前，先把核對過的輸出放到各指令對應的預設位置。

```powershell
.\.venv\Scripts\python.exe scripts/run_smooth.py
.\.venv\Scripts\python.exe scripts/run_smooth.py --lrs 0.01 0.1 --out results/smooth/lr_sensitivity
.\.venv\Scripts\python.exe scripts/run_smooth.py --alphas 0.1 0.5 --windows 3 10 --out results/smooth/parameter_sensitivity
.\.venv\Scripts\python.exe scripts/benchmark_final.py
.\.venv\Scripts\python.exe scripts/summarize_final.py
.\.venv\Scripts\python.exe scripts/plot_final.py
```

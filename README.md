# EntropyStop 期末專題

重現 KDD 2024 論文 *EntropyStop: Unsupervised Deep Outlier Detection with Loss Entropy* 的 Autoencoder（AE）基準，並比較兩種改良方向：用其他指標取代 loss entropy，以及先平滑 loss entropy 再判斷何時停止訓練。

實作改自[作者原始程式碼](https://github.com/goldenNormal/EntropyStop-KDD2024)，原始說明見 [AUTHOR_README.md](AUTHOR_README.md)。

## 環境與資料

在 PowerShell 執行，實測環境為 Python 3.14.10、RTX 5060 Laptop GPU、PyTorch 2.14.1+cu130 和 PyG 2.6.1，套件版本在 [requirements.txt](requirements.txt)。

```powershell
git clone https://github.com/sunnylinlin0708/EntropyStop-final.git
cd EntropyStop-final
$base = "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe"
& $base -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -c "import torch, torch_geometric, scipy; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
```

Python 3.14 若安裝在其他位置，請修改 `$base` 路徑，後續會透過 `$python` 直接執行虛擬環境中的 Python，可省略啟用步驟。

資料來自作者 repo 隨附的 ADBench `.npz`，涵蓋 [configs/datasets.txt](configs/datasets.txt) 指定的 12 個資料集和 seed 0–4，其中 6 個是論文 Table 6 的失敗案例。主要比較實驗的 learning rate 為 0.001，batch size 為 1024，評估子集最多取 1,024 筆，訓練上限為 250 epochs，停止條件參數設為 `k=100`、`R_down=0.01`，資料標籤只用於事後評估 AUC／AP。

## 先驗證一個資料集

```powershell
$out = Join-Path $env:TEMP ("entropy-stop-check-" + [guid]::NewGuid())
& $python scripts/run_smooth.py --datasets 18_Ionosphere.npz --seeds 0 --out $out
```

完成後會在暫存目錄產生三筆結果，分別對應 EntropyAE、SmoothAE-EMA 和 SmoothAE-MA。

## A 基準重現

```powershell
& $python run_baseline.py --out results/repro/A/baseline_results.csv
```

VanillaAE 訓練至預設上限，EntropyAE 則根據重建誤差的 entropy 判斷停止點。

正式結果見 [基準表](results/baseline/baseline_results.csv) 和 [論文對照表](results/baseline/compare_with_paper.csv)。

## B 共用框架與熵／AUC 分析

```powershell
& $python scripts/b_curves.py --seeds 0 1 2 3 4 --epochs 500
```

[src/common.py](src/common.py) 的 `run_experiment()` 提供共用 AE 訓練和可替換的停止規則，[src/logger.py](src/logger.py) 逐步紀錄訓練過程的指標，`iter` 是從 0 開始算的 optimizer update 索引，`stop_iter` 是最佳 checkpoint 對應的索引，`total_iter` 是實際更新步數。

為了觀察 entropy 和模型表現如何隨訓練變化，B 會跑滿 500 epochs 並在每個 epoch 結束時計算 AUC／AP，執行後會更新 `results/analysis/` 和 `figures/analysis/` 的 B 結果。

操作細節跟分析結論見 [B_README.md](B_README.md) 和 [B 分析報告](docs/EntropyStop_B_Analysis.docx)。

## C 改良二的替代停止指標

```powershell
& $python scripts/run_alt_metric.py --out results/repro/C/main
& $python scripts/analyze_alt_metric.py --out results/repro/C/full
& $python scripts/compare_correlation.py --analysis results/repro/C/full --figures figures/repro/C
```

BSSAE 和 SilhouetteAE 都會把評估子集的重建誤差分成兩群，再分別以 BSS/TSS 和平均 silhouette 取代 entropy，作為判斷停止訓練的依據。三行指令依序執行主要比較、分析 500 epochs 的曲線及產生相關性比較表跟圖。

正式結果見 [C 主結果](results/altmetric/altmetric_results.csv) 和 [Pearson 比較](results/altmetric/analysis/correlation_comparison.csv)。

方法和限制見 [C 實作說明](docs/part_c_alt_metrics.md)。

## D 改良一的熵平滑化與統計

```powershell
& $python scripts/run_smooth.py --out results/repro/D/main
& $python scripts/run_smooth.py --lrs 0.01 0.1 --out results/repro/D/lr_sensitivity
& $python scripts/run_smooth.py --alphas 0.1 0.5 --windows 3 10 --out results/repro/D/parameter_sensitivity
& $python scripts/benchmark_final.py --out results/repro/D/benchmark_results.csv
& $python scripts/summarize_final.py
& $python scripts/plot_final.py
```

SmoothAE-EMA 和 SmoothAE-MA 分別用 EMA 和 MA 平滑 entropy，再把平滑後的數據交給原停止規則，主要比較使用 EMA `α=0.3`、MA `w=5`，敏感度分析則連同主要設定一起比較三種 learning rate，以及 EMA 和 MA 各三種參數設定。

前四行將重跑結果存到 `results/repro/D/`，最後兩行則使用 repo 內既有的正式 CSV 產生 [方法總表](results/final/method_summary.csv)、[Wilcoxon 檢定](results/final/wilcoxon.csv) 跟 [最終圖表](figures/final/)。

各圖的輸入、實驗設定與統計方式見 [D 實驗說明](docs/part_d_results.md)。

# EntropyStop 期末專題

重現 KDD 2024 論文 *EntropyStop: Unsupervised Deep Outlier Detection with Loss Entropy* 的 AE 基準，並比較替代停止指標與熵平滑化。實作改自[作者原始程式碼](https://github.com/goldenNormal/EntropyStop-KDD2024)，原始說明見 [AUTHOR_README.md](AUTHOR_README.md)。

## 環境與資料

在 Windows PowerShell 執行。實測環境為 Python 3.14.10、RTX 5060 Laptop GPU、PyTorch 2.14.1+cu130 和 PyG 2.6.1，套件鎖定在 [requirements.txt](requirements.txt)。

```powershell
git clone https://github.com/sunnylinlin0708/EntropyStop-final.git
cd EntropyStop-final
$base = "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe"
& $base -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -c "import torch, torch_geometric, scipy; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
```

Python 3.14 若裝在其他位置，請調整 `$base`。後續直接使用 `$python`，可跳過 PowerShell 的虛擬環境啟用腳本。

資料來自作者 repo 隨附的 ADBench `.npz`。全組使用 [configs/datasets.txt](configs/datasets.txt) 指定的 12 個資料集和 seed 0–4，其中 6 個是論文 Table 6 的失敗案例。主比較的學習率為 0.001，batch size 和評估子集上限為 1,024，最多 250 epochs。早停方法使用 `k=100`、`R_down=0.01`。標籤只用於事後評估 AUC／AP。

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

VanillaAE 訓練至上限，EntropyAE 以重建誤差的熵選擇停止點。正式結果見 [基準表](results/baseline/baseline_results.csv)與[論文對照表](results/baseline/compare_with_paper.csv)。

## B 共用框架與熵／AUC 分析

```powershell
& $python scripts/b_curves.py --seeds 0 1 2 3 4 --epochs 500
```

[src/common.py](src/common.py) 的 `run_experiment()` 提供共用 AE 訓練和可替換的停止規則，[src/logger.py](src/logger.py) 紀錄逐步指標。`iter` 從第 0 個 optimizer update 起算，`stop_iter` 是最佳 checkpoint 的索引，`total_iter` 是實際更新步數。B 跑滿 500 epochs，於每個 epoch 結束時計算 AUC／AP。這個指令會更新 `results/analysis/` 和 `figures/analysis/` 的 B 產出。

詳細介面與驗收見 [B_README.md](B_README.md)，分析結論見 [B 分析報告](docs/EntropyStop_B_Analysis.docx)。

## C 改良二的替代停止指標

```powershell
& $python scripts/run_alt_metric.py --out results/repro/C/main
& $python scripts/analyze_alt_metric.py --out results/repro/C/full
& $python scripts/compare_correlation.py --analysis results/repro/C/full --figures figures/repro/C
```

BSSAE 和 SilhouetteAE 把評估子集的重建誤差分成兩群，以 BSS/TSS 或平均 silhouette 取代熵。三行依序產生主比較、500 epochs 曲線、相關性表與圖。正式結果見 [C 主結果](results/altmetric/altmetric_results.csv)和 [Pearson 比較](results/altmetric/analysis/correlation_comparison.csv)。方法和限制見 [C 實作說明](docs/part_c_alt_metrics.md)。

## D 改良一的熵平滑化與統計

```powershell
& $python scripts/run_smooth.py --out results/repro/D/main
& $python scripts/run_smooth.py --lrs 0.01 0.1 --out results/repro/D/lr_sensitivity
& $python scripts/run_smooth.py --alphas 0.1 0.5 --windows 3 10 --out results/repro/D/parameter_sensitivity
& $python scripts/benchmark_final.py --out results/repro/D/benchmark_results.csv
& $python scripts/summarize_final.py
& $python scripts/plot_final.py
```

SmoothAE-EMA 和 SmoothAE-MA 平滑熵後沿用原停止規則。主比較固定 EMA `α=0.3`、MA `w=5`，另比較三種學習率與各三種平滑參數。C、D 的重跑目錄須尚未存在。同機重測需要 CUDA。

彙整使用 repo 內的正式 CSV，產生 [方法總表](results/final/method_summary.csv)與 [Wilcoxon 檢定](results/final/wilcoxon.csv)。最後一行從總表重建 [最終圖表](figures/final/)。各圖的輸入、實驗設定與統計口徑見 [D 實驗說明](docs/part_d_results.md)。

# EntropyStop 實作組交接給報告組

原論文研究如何在沒有標籤的情況下決定 AE 何時停訓。我們先重現 VanillaAE 與 EntropyAE，再檢查兩種修改是否有幫助。C 以分群指標取代熵，D 先平滑熵再交給原停止規則。三個停止方案都只讀取無標籤的重建誤差資訊，AUC 和 AP 用於事後評估。

## 圖檔在哪裡

下表連結直接指向 repo 裡的 PNG。在 GitHub 開啟本文後，可點進圖檔下載原圖。若已 clone，從專案根目錄找 `figures/analysis/`、`figures/altmetric/` 或 `figures/final/`。

| 要講什麼 | 可直接下載的圖 | 圖上怎麼讀 |
|---|---|---|
| B 的成功與失敗案例 | [Ionosphere 的熵與 AUC](../figures/analysis/18_Ionosphere_seed0_entropy_auc.png) · [Glass 的熵與 AUC](../figures/analysis/14_glass_seed0_entropy_auc.png) | 兩張圖都展示 seed 0。跨五個 seed 的平均 Pearson r 分別約為 −0.678、+0.167。 |
| C 的替代停止指標 | [Pearson 相關性比較](../figures/altmetric/correlation_comparison.png) · [Glass 三種指標與 AUC 曲線](../figures/altmetric/14_glass_seed0_metric_auc.png) | 相關性圖把熵的方向反轉，使三種指標都是越高越好。曲線圖保留各方法自己的指標與 AUC。 |
| D 的學習率敏感度 | [學習率對 AUC 和 AP 的影響](../figures/final/lr_sensitivity.png) | 左圖是平均 AUC，右圖是平均 AP。比較同一個學習率下的三種方法。 |
| 六種方法在各資料集的表現 | [各資料集 AUC](../figures/final/auc_by_dataset.png) | 每根柱是同一資料集上五個 seed 的平均。 |
| 六種方法的整體排名 | [AUC 與 AP 平均排名](../figures/final/average_rank.png) | 先在每個資料集排名再平均，越接近 1 越好。 |
| 六種方法的訓練速度 | [相對訓練時間](../figures/final/training_time.png) | 每個資料集先把平均時間除以 VanillaAE，再跨資料集平均。VanillaAE 為 1。 |

## 建議的實作組簡報順序

1. **原論文與我們的重現。** 原論文 Table 1 在 47 個資料集上，VanillaAE 到 EntropyAE 的平均 AUC 為 0.741 → 0.768，AP 為 0.299 → 0.364。本組的 12 個資料集 × 5 個 seed 同機重測中，AUC 為 0.7175 → 0.7337，AP 為 0.2996 → 0.3193。投影片把原文和本組結果各標上資料集數。 [原論文](https://arxiv.org/abs/2405.12502) · [本組方法總表](../results/final/method_summary.csv)
2. **B 用曲線說明為何要改。** Ionosphere 的熵與 AUC 多呈反向變動，Glass 的平均相關方向相反。對照這兩張圖即可說明，同一個指標在不同資料集上指引停止點的能力有差異。 [B 分析報告](EntropyStop_B_Analysis.docx) · [相關性原表](../results/analysis/correlation_summary.csv)
3. **C 改用 BSS/TSS 和 Silhouette。** 兩個方法都先依重建誤差做一維二分群，再將群間分離程度交給早停規則。方向對齊後，EntropyAE、BSSAE、SilhouetteAE 的平均 Pearson r 分別為 0.2167、0.0316、0.1028。部分資料集有改善，整體相關性仍以原版較高。 [C 方法、限制與問答](part_c_alt_metrics.md) · [Pearson 比較表](../results/altmetric/analysis/correlation_comparison.csv)
4. **D 用 EMA 和 MA 平滑熵。** 主比較固定 EMA α=0.3、MA w=5。兩種平滑在 `lr=0.001` 的平均 AUC／AP 都略低於原版，在 `lr=0.1` 則比同學習率的原版高。EMA 和 MA 的平均 AUC 各提高 **3.19、3.48 個百分點**，平均 AP 各提高 **1.98、2.58 個百分點**。 [學習率摘要](../results/final/lr_summary.csv) · [D 方法、限制與問答](part_d_results.md)
5. **總結主比較與統計。** 主設定 `lr=0.001` 下，EntropyAE 的平均 AUC 和 AP 在六種方法中最高，平均相對訓練時間約為 VanillaAE 的 0.50 倍。四種改良對 EntropyAE 分別檢定 AUC 和 AP，共八項單尾配對 Wilcoxon 檢定，最小 p 值為 0.689。每項以 12 個資料集配對，五個 seed 先在資料集內平均。 [方法總表](../results/final/method_summary.csv) · [檢定表](../results/final/wilcoxon.csv)

如果版面有限，主投影片優先留 **B 的案例對照、C 的 Pearson 圖、D 的學習率圖和六方法總表**。完整的各資料集 AUC、平均排名和相對時間圖可放在附錄。

## 容易被問到的兩點

**平均 AP 為什麼有 V 字？** 三個受測學習率中，平均 AP 在 0.01 較低，到 0.1 部分回升，三種方法的最高平均 AP 都出現在 0.001。Cardio 和 Shuttle 是主要回升來源。重跑診斷中，兩個資料集在各自早停選出的 checkpoint 有回升，但把步數對齊後，優勢大幅縮小或反轉。口頭報告可說這是三個受測設定的觀察，用於描述早停選點對結果的影響。 [逐資料集學習率結果](../results/final/lr_by_dataset.csv)

**為什麼原論文有效，我們的改良卻未達顯著？** 原論文比較 EntropyAE 與 VanillaAE。本組的檢定比較四個改良版本與 EntropyAE，假設和對照組不同。高學習率的提升是敏感度實驗的描述性結果。 [原論文](https://arxiv.org/abs/2405.12502) · [檢定表](../results/final/wilcoxon.csv)

快速查數字可開 [最終結果資料夾](../results/final/)。環境、資料來源與重跑指令見 [專案 README](../README.md)。

# EntropyStop 實作組交接給報告組

原論文研究如何在沒有標籤的情況下決定 AE 何時停訓。我們先重現 VanillaAE 與 EntropyAE，再檢查兩種修改是否有幫助。C 以分群指標取代熵，D 先平滑熵再交給原停止規則。這些早停方法都只讀取無標籤的重建誤差資訊，AUC 和 AP 用於事後評估。

## 實驗與改良結論

**復現了原論文的主要趨勢。** 原文 Table 1 在 47 個資料集上，VanillaAE → EntropyAE 的平均 AUC 為 0.741 → 0.768，AP 為 0.299 → 0.364。本組選了 12 個資料集，每組跑 5 個 seed。同機重測的平均 AUC 從 **0.7175 升到 0.7337**，AP 從 **0.2996 升到 0.3193**。EntropyAE 的平均相對訓練時間約為 VanillaAE 的 **0.50 倍**。PPT 標註兩組各自的資料集數，將本組結論限於這次測試的設定。 [原論文](https://arxiv.org/abs/2405.12502) · [本組方法總表](../results/final/method_summary.csv)

**在主設定下，四個改良版本都沒有顯著優於原版。** `lr=0.001` 時，EntropyAE 的平均 AUC 和 AP 都是六種方法中最高。C 的 BSSAE 平均下降較多，SilhouetteAE 較接近原版。D 的 EMA 和 MA 只略低於原版。四個版本各比較 AUC 和 AP，共八項單尾配對 Wilcoxon，最小 `p=0.689`。每項以 12 個資料集配對，先在每個資料集內平均五個 seed。 [方法總表](../results/final/method_summary.csv) · [檢定表](../results/final/wilcoxon.csv)

**D 的平滑化在高學習率下有條件地改善表現。** `lr=0.1` 時，固定 EMA α=0.3、MA w=5，對照同學習率的 EntropyAE，平均 AUC 分別提高 **3.19、3.48 個百分點**，平均 AP 分別提高 **1.98、2.58 個百分點**。改善幅度因資料集而異，三個方法的最高平均 AUC 和 AP 都仍出現在 `lr=0.001`。這些數字是敏感度實驗的描述結果。 [學習率摘要](../results/final/lr_summary.csv) · [逐資料集結果](../results/final/lr_by_dataset.csv)

> 口頭總結可說「我們在 12 個資料集上重現了熵早停的效益。換指標或平滑熵，在主設定下沒有顯著優勢。不過高學習率時，平滑讓部分資料集的早停選點更有利，帶動平均分數回升。」

## 八張圖的用途、讀法與講法

各節都附原始 PNG 連結。從 GitHub 開啟本文後可以直接點圖下載。已 clone 的話，圖檔在專案根目錄的 `figures/analysis/`、`figures/altmetric/` 和 `figures/final/`。

### 1. B 的 Ionosphere 熵與 AUC 曲線

- 展示原版熵在某些資料集上為什麼能作為停止訊號。橫軸是從 0 起算的 optimizer update，橘線是左軸的熵，藍線是右軸的 AUC，綠虛線是選出的最佳 checkpoint，紅點線是早停觸發位置。這是 seed 0 的完整訓練軌跡，便於看模擬觸發之後還會怎麼變。
- **口頭可說**「這個例子的熵和 AUC 多呈反向變動。Ionosphere 五個 seed 的平均 Pearson r 約為 −0.678，所以熵在這裡有機會幫我們找到較好的停止點。」 [下載 Ionosphere 曲線圖](../figures/analysis/18_Ionosphere_seed0_entropy_auc.png)

### 2. B 的 Glass 熵與 AUC 曲線

- 與圖 1 使用同一套雙軸和停止線，展示 seed 0 的另一種情況。先看綠線選中的 checkpoint，再看藍色 AUC 線在後續訓練如何變化。
- **口頭可說**「Glass 的熵波動較明顯，選中的 checkpoint 之後還能看到更高的 AUC。五個 seed 的平均 Pearson r 約為 +0.167，顯示熵的指引效果會隨資料集而變。」 [下載 Glass 曲線圖](../figures/analysis/14_glass_seed0_entropy_auc.png)

### 3. C 的 Pearson 相關性比較

- 比較三種指標能否跟上 AUC 的變化。橫軸是資料集，縱軸是五個 seed 的平均 Pearson r。計算時將熵取負號，讓正值都代表指標提升時 AUC 傾向提升。柱高反映相關性，最後選點的偵測表現另看圖 6。
- **口頭可說**「方向對齊後，EntropyAE、BSSAE、SilhouetteAE 的整體平均 r 分別為 0.2167、0.0316、0.1028。替代指標在個別資料集有較高相關性，整體仍以原版最高。」 [下載 Pearson 比較圖](../figures/altmetric/correlation_comparison.png) · [Pearson 比較表](../results/altmetric/analysis/correlation_comparison.csv)

### 4. C 的 Glass 三種指標與 AUC 曲線

- 用同一個資料集和 seed 0，讓觀眾看到三種指標隨訓練變化的樣子。三個小圖依序是原始熵、BSS/TSS、Silhouette，各自左軸是指標，右軸是該次訓練的 AUC。熵以低為佳，兩種分群指標以高為佳。
- **口頭可說**「兩種改良各自先把重建誤差分成兩群。即使群與群看起來分得比較開，AUC 仍可能走不同方向，所以要用正式早停結果確認替代指標有沒有幫助。」 [下載 Glass 三種指標曲線](../figures/altmetric/14_glass_seed0_metric_auc.png) · [C 方法、限制與問答](part_c_alt_metrics.md)

### 5. D 的學習率敏感度

- 對照同一學習率下的原版、EMA 和 MA。左圖是平均 AUC，右圖是平均 AP，兩邊每個點都來自 12 個資料集 × 5 個 seed。折線連接三個實測設定。
- **口頭可說**「在 0.001 時，兩種平滑略低於原版。在 0.1 時，EMA 和 MA 的 AUC 分別比同學習率原版高 3.19、3.48 個百分點，顯示平滑的收益與學習率有關。」 [下載學習率敏感度圖](../figures/final/lr_sensitivity.png) · [D 方法、限制與問答](part_d_results.md)

### 6. 六種方法的各資料集 AUC

- 看同一資料集上誰比較好。每組柱是一個資料集，每根柱是該方法五個 seed 的平均 AUC，使用 `lr=0.001` 的同機重測。
- **口頭可說**「方法的優劣會隨資料集改變。例如 BSSAE 在 Pendigits 的 AUC 約為 0.876，高於 EntropyAE 的 0.810。在 Letter 則是 0.635 對 0.851。這也說明為什麼要看各資料集與整體總表。」 [下載各資料集 AUC 圖](../figures/final/auc_by_dataset.png) · [逐資料集總表](../results/final/dataset_summary.csv)

### 7. 六種方法的 AUC 與 AP 平均排名

- 看方法在不同資料集的相對名次。先在每個資料集分別按 AUC、AP 排名，同分取平均名次，再平均 12 個資料集。越靠左、越接近 1 越好。
- **口頭可說**「EntropyAE 的平均 AUC 排名是 2.83，AP 排名是 2.67，兩項都在六個方法中最前面。名次是跨資料集的摘要，顯著性請看 Wilcoxon 表。」 [下載平均排名圖](../figures/final/average_rank.png)

### 8. 六種方法的相對訓練時間

- 看速度與偵測表現的取捨。每個資料集先用方法的平均時間除以該資料集的 VanillaAE 平均時間，再跨資料集等權平均。虛線的 1.00 就是 VanillaAE。
- **口頭可說**「EntropyAE 平均約用 VanillaAE 一半的訓練時間。BSSAE 約 0.45 倍，整體 AUC 較低。SilhouetteAE 雖有早停，算上分群指標後，平均相對時間是 1.56 倍。」 [下載相對訓練時間圖](../figures/final/training_time.png)

## 建議的簡報順序

先講原論文與本組復現，再放 **圖 1 和圖 2** 說明為什麼要改。C 用 **圖 3** 講整體相關性，D 用 **圖 5** 講學習率，最後用方法總表和檢定結果收尾。版面有限時，**圖 4、6、7、8** 可放附錄。B 的完整分析見 [B 分析報告](EntropyStop_B_Analysis.docx)與[相關性原表](../results/analysis/correlation_summary.csv)。

## 容易被問到的兩點

**平均 AP 為什麼有 V 字？** 三個受測學習率中，平均 AP 在 0.01 較低，到 0.1 部分回升，Cardio 和 Shuttle 是主要回升來源。重新彙總 540 筆結果後，圖上的平均值一致。以 Shuttle 的 EMA 為例，從 0.01 調到 0.1 時，採用各自選出的 checkpoint，AP 高 10.97 個百分點。對齊兩邊選中的更新步數比較後，AP 則平均低 1.71 個百分點。這支持早停選點是回升的主要因素之一。投影片把三個學習率標成實測點即可。 [逐資料集學習率結果](../results/final/lr_by_dataset.csv)

**為什麼原論文有效，我們的改良卻未達顯著？** 原論文比較 EntropyAE 與 VanillaAE。本組的檢定比較四個改良版本與 EntropyAE，假設和對照組不同。高學習率的提升是敏感度實驗的描述性結果。 [原論文](https://arxiv.org/abs/2405.12502) · [檢定表](../results/final/wilcoxon.csv)

快速查數字可開 [最終結果資料夾](../results/final/)。環境、資料來源與重跑指令見 [專案 README](../README.md)。

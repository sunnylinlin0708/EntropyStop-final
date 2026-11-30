# 改良二的分群停止指標

## 動機與實作

當 AE 將正常點重建得比離群點好時，兩者的重建誤差可能較容易分開。課堂的分群內部指標可直接量化分離程度。每個 optimizer update 後，從固定評估子集（最多 1,024 筆）取得一維重建誤差，依序做以下處理。

1. 排序誤差，用前綴和找出總群內平方和最小的二分切點。相同的誤差不拆開。
2. `BSSAE` 用 BSS/TSS 衡量整體變異中由群間差異解釋的比例。`SilhouetteAE` 用平均 silhouette 衡量各點和自己群及另一群的距離差異。
3. 兩個指標都取負號送入共用的 EntropyStop 規則，沿用 `k=100` 和 `R_down=0.01`。AUC、AP 和標籤只供事後評估。

## 實驗結果與限制

| 方法 | 主比較平均 AUC | 主比較平均 AP | 平均對齊方向 Pearson r |
|---|---:|---:|---:|
| EntropyAE | 0.7337 | 0.3193 | 0.2167 |
| BSSAE | 0.6932 | 0.2919 | 0.0316 |
| SilhouetteAE | 0.7340 | 0.3075 | 0.1028 |

主比較使用 A、C 各自的交接結果，涵蓋 12 個資料集及 seed 0–4。Pearson r 則使用 B、C 的 500 epochs 完整曲線，在有 AUC 的 epoch 末取樣。熵的方向以 `−entropy` 對齊，BSS/TSS 和 silhouette 保持越高越好的原始方向。

SilhouetteAE 的平均 AUC 接近 EntropyAE，平均 AP 較低。在 Pendigits 與 Vertebral，SilhouetteAE 的平均 AUC 分別比原版高 8.89 與 3.11 個百分點，在 Cardio 則低 6.34 個百分點。BSSAE 在 Pendigits 提高 7.87 個百分點，但在 Letter 與 Vowels 各下降 25.13 與 18.03 個百分點。兩個替代指標的平均方向對齊 Pearson r 均低於原版，替代有沒有幫助取決於資料集。Pendigits 的 SilhouetteAE 就同時出現 AUC 改善與負相關，整段曲線的相關性和實際選到的 checkpoint 回答的是兩個問題。

曲線選 Ionosphere 作為對照，並展示 B 報告指出有失敗跡象的 Glass、Vertebral 和 Optdigits。各圖的 AUC 線來自對應方法自身的訓練紀錄。

另以 seed 0 檢查 BSSAE 在被選 checkpoint 的分群大小。Ionosphere、Glass、Vertebral、Optdigits 的高誤差群分別占評估子集 17.95%、3.27%、0.42%、0.29%。Vertebral 的高誤差群只有一筆，Optdigits 只有三筆，顯示切點有時會被少數高誤差資料主導。此檢查只用重建誤差，主實驗保留原先固定的切分規則。

## 交接輸出與資料修復

- [主結果](../results/altmetric/altmetric_results.csv)包含 120 個唯一組合。原檔有 15 筆重複，非時間欄位完全相同。整理時保留每個組合的第一筆，跨方法速度比較採用統一重測。
- [完整曲線的相關性表](../results/altmetric/analysis/correlation.csv)從 120 條完整曲線重建。Ionosphere 的 BSSAE、seed 2 原本只存了 320 步，使用目前同一專題環境重跑補為 500 步，其餘 119 條原始曲線沿用。該筆 Pearson r 更新為 0.890963。
- 重建的最佳步與觸發步使用已記錄的指標重播。AUC、AP 取該曲線在最佳步的紀錄，若最佳步不在 epoch 末評估點則留空。正式早停 AUC、AP 仍可查主結果 CSV。
- [相關性比較表](../results/altmetric/analysis/correlation_comparison.csv)包含 60 個資料集、seed 配對。[相關性圖](../figures/altmetric/correlation_comparison.png)及[各方法曲線](../figures/altmetric/)可直接供報告使用。
- D 在本機對 Ionosphere、seed 0 重跑兩次，BSSAE 的 AUC 都是 0.927407，SilhouetteAE 都是 0.932451。兩次本機結果一致，與 C 原始主結果的 0.914039 和 0.920494 有差異。現有紀錄不足以確認差異來源。

## 預想問答

**為什麼改用分群指標？** 熵反映整體誤差分布。BSS/TSS 和 silhouette 則顯式衡量按誤差分成兩群後的分離程度，可以檢驗分群觀點對停止點選擇是否有幫助。

**離群點很少時，兩群會剛好是正常點與離群點嗎？** 一維 k-means 最小化群內平方和，可能把正常點切成兩群，或讓少數極大誤差主導切點。實驗固定使用同一種切法。若未來比較最高誤差前 q% 的固定切法，應事先定好 q 並以無標籤條件驗證。

**計算成本如何？** 精確一維切分的排序約為 O(n log n)，切點搜尋與 BSS/TSS 為 O(n)。目前的平均 silhouette 需要成對距離，約為 O(n²)。固定評估子集上限可控制額外成本。公平時間比較將每種方法的指標計算納入，採相同硬體重測。

**為什麼完整曲線跑滿 500 epochs，主比較卻可能很早停止？** 完整曲線用於事後分析指標和 AUC 的關係。主比較則在首次觸發時停止，載回最佳 checkpoint，再計算結果。

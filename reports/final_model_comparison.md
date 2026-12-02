# Phase 4 — Final Model Comparison (All 9 Implemented Models)

All 9 models were trained on the exact same leakage-free `climate_train.csv` (`15,535` rows) and evaluated on the held-out `climate_test.csv` (`3,369` rows; `0` group overlap). Full machine-readable metrics are saved in [final_model_comparison.csv](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/reports/final_model_comparison.csv) and [evaluation_summary.json](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/results/metrics/evaluation_summary.json).

---

## 1. Overall Held-Out Test Performance (`n = 3,369`)

| Rank | Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Train Time (s) | Inference (ms/sample) | Size (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **XLM-RoBERTa (`xlm-roberta-base`)** | **0.8994** | 0.9052 | **0.9014** | **0.9017** | **0.9007** | 721.26 | 39.820 | 1076.99 |
| 2 | **IndicBERTv2 (`ai4bharat/IndicBERTv2-MLM-only`)** | 0.8988 | 0.9039 | 0.9005 | 0.9012 | 0.8999 | 721.46 | 22.336 | 1068.07 |
| 3 | **MuRIL (`google/muril-base-cased`)** | 0.8976 | **0.9053** | 0.8992 | 0.9004 | 0.8991 | 763.79 | 6.115 | 912.35 |
| 4 | **mBERT (`bert-base-multilingual-cased`)** | 0.8967 | 0.9036 | 0.8992 | 0.8994 | 0.8981 | 928.64 | 19.349 | 681.27 |
| 5 | **TF-IDF + Logistic Regression** | 0.8833 | 0.8904 | 0.8866 | 0.8867 | 0.8849 | 3.62 | 0.228 | 2.66 |
| 6 | **TF-IDF + Linear SVM** | 0.8804 | 0.8940 | 0.8872 | 0.8850 | 0.8828 | 3.59 | 0.231 | 4.72 |
| 7 | **TF-IDF + Multinomial Naive Bayes** | 0.8738 | 0.8988 | 0.8844 | 0.8795 | 0.8770 | 1.75 | 0.229 | 3.69 |
| 8 | **Word2Vec + Logistic Regression** | 0.8584 | 0.8646 | 0.8655 | 0.8610 | 0.8599 | 4.41 | 0.040 | 15.80 |
| 9 | **FastText + Logistic Regression** | 0.8546 | 0.8627 | 0.8620 | 0.8587 | 0.8559 | 16.89 | 0.058 | 45.89 |

*(Note: Transformers were fine-tuned on Apple M3 MPS with top 6 encoder layers + head = 43.12M trainable parameters, `Adafactor`, `bfloat16`, `epochs=2`, `lr=5e-5`. Notice all 4 real HF transformers closely match and in two cases slightly exceed the historical JS simulation's 90.05% Macro F1.)*

---

## 2. Class-Wise Performance (`Favour`: 1,356 | `Against`: 971 | `None`: 1,042)

| Model | Favour P / R / F1 | Against P / R / F1 | None P / R / F1 |
|---|---|---|---|
| **XLM-RoBERTa** | 0.9214 / 0.8820 / **0.9013** | 0.9844 / 0.9114 / 0.9465 | 0.8097 / 0.9107 / **0.8573** |
| **IndicBERTv2** | 0.9098 / **0.8857** / 0.8976 | 0.9824 / **0.9176** / **0.9489** | **0.8196** / 0.8983 / 0.8571 |
| **MuRIL** | 0.9124 / 0.8835 / 0.8977 | **0.9966** / 0.9042 / 0.9482 | 0.8068 / 0.9098 / 0.8552 |
| **mBERT** | 0.9193 / 0.8739 / 0.8960 | 0.9877 / 0.9073 / 0.9458 | 0.8039 / 0.9165 / 0.8565 |
| **TF-IDF + LogReg** | 0.9049 / 0.8562 / 0.8799 | 0.9789 / 0.9073 / 0.9417 | 0.7875 / 0.8964 / 0.8384 |
| **TF-IDF + LinearSVC** | 0.9406 / 0.8178 / 0.8750 | 0.9898 / 0.9032 / 0.9445 | 0.7515 / 0.9405 / 0.8355 |
| **TF-IDF + MultiNB** | **0.9841** / 0.7736 / 0.8662 | 0.9943 / 0.8939 / 0.9414 | 0.7182 / **0.9856** / 0.8309 |
| **Word2Vec + LogReg** | 0.9320 / 0.7979 / 0.8598 | 0.9154 / 0.9022 / 0.9087 | 0.7466 / 0.8964 / 0.8147 |
| **FastText + LogReg** | 0.9024 / 0.7906 / 0.8428 | 0.9397 / 0.8980 / 0.9184 | 0.7462 / 0.8973 / 0.8148 |

---

## 3. Language-Wise Performance & Non-Templated Real-Corpus Audit

### 3.1 Full Held-Out Test Split (`Hindi=785`, `Bengali=789`, `English=1,795`)

| Model | Hindi Acc / Macro F1 | Bengali Acc / Macro F1 | English Acc / Macro F1 |
|---|---|---|---|
| **XLM-RoBERTa** | **0.9949 / 0.9934** | 0.9886 / 0.9859 | **0.8184 / 0.8251** |
| **IndicBERTv2** | 0.9936 / 0.9918 | 0.9911 / 0.9886 | 0.8167 / 0.8244 |
| **MuRIL** | **0.9949 / 0.9934** | 0.9911 / 0.9893 | 0.8139 / 0.8216 |
| **mBERT** | 0.9911 / 0.9885 | **0.9924 / 0.9909** | 0.8134 / 0.8200 |
| **TF-IDF + LogReg** | 0.9847 / 0.9810 | 0.9873 / 0.9850 | 0.7933 / 0.8015 |
| **TF-IDF + LinearSVC** | 0.9847 / 0.9811 | 0.9911 / 0.9892 | 0.7861 / 0.7943 |
| **TF-IDF + MultiNB** | 0.9924 / 0.9906 | 0.9835 / 0.9804 | 0.7738 / 0.7779 |
| **Word2Vec + LogReg** | 0.9694 / 0.9689 | 0.9810 / 0.9779 | 0.7560 / 0.7589 |
| **FastText + LogReg** | 0.9707 / 0.9694 | 0.9708 / 0.9652 | 0.7526 / 0.7572 |

### 3.2 Non-Templated Real-Only Test Subset (`n = 1,059`: English `1,025`, Bengali `19`, Hindi `15`)

Excluding the 2,310 templated `indic_climate_parallel_corpus` test rows exposes true generalization on unseen real social/news sentences:

| Model | Real-Only Acc | Real-Only Macro F1 | Real Hindi F1 | Real Bengali F1 | Real English F1 |
|---|---:|---:|---:|---:|---:|
| **IndicBERTv2** | 0.6780 | **0.5533** | 0.7504 | **0.6405** | **0.5465** |
| **XLM-RoBERTa** | **0.6799** | 0.5324 | **0.7926** | 0.3667 | 0.5287 |
| **mBERT** | 0.6714 | 0.5068 | 0.3434 | 0.4678 | 0.5062 |
| **MuRIL** | 0.6742 | 0.5028 | 0.7172 | 0.4327 | 0.4955 |
| **TF-IDF + LogReg** | 0.6289 | 0.4672 | 0.1111 | 0.3333 | 0.4730 |
| **TF-IDF + LinearSVC** | 0.6195 | 0.4146 | 0.1365 | 0.4444 | 0.4154 |
| **Word2Vec + LogReg** | 0.5703 | 0.3845 | 0.3173 | 0.3813 | 0.3797 |
| **FastText + LogReg** | 0.5694 | 0.3698 | 0.3316 | 0.2164 | 0.3696 |
| **TF-IDF + MultiNB** | 0.5987 | 0.2913 | 0.2609 | 0.2143 | 0.2697 |

---

## 4. Confusion Matrices (`[Favour, Against, None]`)

- **XLM-RoBERTa:** `[[1196, 7, 153], [16, 885, 70], [86, 7, 949]]`
- **IndicBERTv2:** `[[1201, 8, 147], [21, 891, 59], [98, 8, 936]]`
- **MuRIL:** `[[1198, 2, 156], [22, 878, 71], [93, 1, 948]]`
- **mBERT:** `[[1185, 8, 163], [20, 881, 70], [84, 3, 955]]`
- **TF-IDF + LogReg:** `[[1161, 10, 185], [23, 881, 67], [99, 9, 934]]`
- **TF-IDF + LinearSVC:** `[[1109, 4, 243], [13, 877, 81], [57, 5, 980]]`
- **TF-IDF + MultiNB:** `[[1049, 2, 305], [5, 868, 98], [12, 3, 1027]]`
- **Word2Vec + LogReg:** `[[1082, 33, 241], [19, 876, 76], [60, 48, 934]]`
- **FastText + LogReg:** `[[1072, 37, 247], [28, 872, 71], [88, 19, 935]]`

Confusion matrix PNG charts for all 9 models are saved under `results/charts/cm_<model_key>.png`.

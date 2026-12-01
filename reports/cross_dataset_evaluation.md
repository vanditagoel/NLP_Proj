# Phase 3 — Cross-Dataset Generalization Evaluation

**External Benchmark:** `AlanYky/climaBench-climateStance` (`evaluation` split = `900` real tweets: `300` Favour, `300` Against, `300` None; `0` overlap with all `22,202` rows of `climate_stance_dataset.csv`).
**Held-Out External Splits (`seed=42`, stratified):** `external_train.csv` (`540` rows) | `external_val.csv` (`180` rows) | `external_test.csv` (`180` rows, strictly untouched during all training).
**Full CSV:** [cross_dataset_evaluation.csv](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/reports/cross_dataset_evaluation.csv)

---

## 1. Experiment A — Zero-Shot Transfer (`climate_train` 15,535 → External ClimaBench)

Models trained **exclusively** on the primary dataset (`climate_train.csv`) were evaluated directly on the unseen external tweets (`external_full_900` and `external_test_180`):

| Model | `external_full_900` Acc | `external_full_900` Macro F1 | `external_test_180` Acc | `external_test_180` Macro F1 | Favour / Against / None F1 (900) |
|---|---:|---:|---:|---:|---|
| **XLM-RoBERTa** | **0.4767** | **0.4647** | **0.4833** | **0.4641** | 0.5323 / 0.4252 / 0.4366 |
| **IndicBERTv2** | 0.4511 | 0.4282 | 0.4611 | 0.4352 | 0.5240 / 0.4038 / 0.3568 |
| **mBERT** | 0.4189 | 0.3908 | 0.3944 | 0.3644 | 0.5062 / 0.3511 / 0.3151 |
| **TF-IDF + LogReg** | 0.4122 | 0.3859 | 0.3833 | 0.3556 | 0.4245 / 0.2606 / 0.4726 |
| **TF-IDF + LinearSVC** | 0.3800 | 0.3222 | 0.4056 | 0.3430 | 0.3019 / 0.1754 / 0.4893 |
| **MuRIL** | 0.3722 | 0.3058 | 0.3389 | 0.2826 | 0.4760 / 0.0703 / 0.3713 |
| **Word2Vec + LogReg** | 0.3289 | 0.2793 | 0.2722 | 0.2256 | 0.1834 / 0.2087 / 0.4458 |
| **FastText + LogReg** | 0.3222 | 0.2352 | 0.3111 | 0.2023 | 0.1496 / 0.0925 / 0.4634 |
| **TF-IDF + MultiNB** | 0.3256 | 0.1715 | 0.3222 | 0.1632 | 0.0190 / 0.0066 / 0.4890 |

### Key Observation (Domain Shift)
Zero-shot performance drops from ~90% in-domain to `30.6%–46.5%` Macro F1 on independent 2019 climate tweets. Because 67.9% of the primary corpus consists of structured parallel templates (`indic_climate_parallel_corpus`) and formal Wikipedia/news claims (`Climate-FEVER`, `Pol_NLI`), models face real lexical/pragmatic domain shift on informal sarcastic/hashtag tweets (especially climate-skeptic `Against` tweets, where `MuRIL` drops to `0.0703` `Against` F1 while `XLM-R` and `IndicBERTv2` retain `0.4252` and `0.4038`).

---

## 2. Experiment B — External-Only Training (`external_train` 540 → `external_test_180`)

All 9 models trained strictly on `external_train.csv` (`540` rows) + `external_val.csv` (`180` rows, early stopping) and evaluated on held-out `external_test_180`:

| Model | `external_test_180` Acc | `external_test_180` Macro F1 | Favour / Against / None F1 |
|---|---:|---:|---|
| **TF-IDF + LogReg** | **0.5500** | **0.5404** | 0.6190 / 0.5778 / 0.4242 |
| **TF-IDF + LinearSVC** | **0.5500** | 0.5398 | 0.5920 / 0.6074 / 0.4200 |
| **IndicBERTv2** | **0.5500** | 0.5391 | 0.6290 / 0.5882 / 0.4000 |
| **mBERT** | 0.5389 | 0.5378 | 0.6116 / 0.5197 / 0.4821 |
| **XLM-RoBERTa** | 0.5444 | 0.5137 | 0.6423 / 0.5816 / 0.3171 |
| **TF-IDF + MultiNB** | 0.5278 | 0.5033 | 0.5968 / 0.5986 / 0.3146 |
| **FastText + LogReg** | 0.4944 | 0.4925 | 0.5512 / 0.4677 / 0.4587 |
| **MuRIL** | 0.4389 | 0.3987 | 0.5349 / 0.4587 / 0.2025 |
| **Word2Vec + LogReg** | 0.4056 | 0.3874 | 0.4182 / 0.4967 / 0.2474 |

---

## 3. Experiment C — Combined Domain Adaptation (`16,075` Train → Untouched `external_test_180` & `primary_test_3369`)

Training on `climate_train` (`15,535`) + `external_train` (`540`) while keeping both `external_test_180` and `primary_test_3369` strictly untouched:

| Model | `external_test_180` Acc | `external_test_180` Macro F1 (Δ vs Exp A) | `primary_test_3369` Acc | `primary_test_3369` Macro F1 |
|---|---:|---:|---:|---:|
| **XLM-RoBERTa** | **0.5889** | **0.5846 (+0.1205)** | **0.9029** | **0.9051** |
| **IndicBERTv2** | 0.5611 | 0.5603 (+0.1251) | 0.9012 | 0.9038 |
| **TF-IDF + LogReg** | 0.4833 | 0.4849 (+0.1293) | 0.8845 | 0.8874 |
| **TF-IDF + LinearSVC** | 0.4500 | 0.4272 (+0.0842) | 0.8825 | 0.8870 |
| **Word2Vec + LogReg** | 0.3222 | 0.2675 (+0.0419) | 0.8504 | 0.8527 |
| **FastText + LogReg** | 0.3056 | 0.2531 (+0.0508) | 0.8549 | 0.8586 |
| **TF-IDF + MultiNB** | 0.3278 | 0.1741 (+0.0109) | 0.8744 | 0.8802 |

### Conclusions
1. Adding just `540` real social-media tweets (`3.4%` of training volume) boosts external generalization by **+12.05 to +12.51 Macro F1** for transformers without degrading (in fact slightly improving: `+0.26%` to `+0.34%`) primary benchmark performance.
2. **MuRIL** is consistently the weakest transformer on informal social-media generalization (`30.58%` Exp A, `39.87%` Exp B), whereas **IndicBERTv2** and **XLM-RoBERTa** generalize substantially better.
3. **Indic Gap:** As documented in [external_dataset_provenance.md](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/reports/external_dataset_provenance.md), no public human-annotated 3-class Hindi/Bengali climate-concern stance dataset currently exists (`Dhoroni` uses event-polarity labels incompatible with climate skepticism); human-annotated Indic social-media validation remains an explicit priority for future work.

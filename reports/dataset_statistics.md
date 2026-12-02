# Phase 2 — Recalculated Dataset Statistics

All statistics below were recalculated directly from the actual CSV files in `data/` on **2026-12-01** (not copied from historical metadata). Machine-readable output is saved in [dataset_statistics.json](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/reports/dataset_statistics.json).

---

## 1. Primary Prepared Dataset (`data/processed/climate_stance_dataset.csv`)

- **Total Samples:** `22,202`
- **Unique Group IDs (`group_id`):** `11,952`
- **Missing Values:** `0` across all 14 columns
- **Empty Texts:** `0`
- **Exact Duplicate `text` Rows:** `0` (`0` lowercased duplicates; `0` duplicate `id`s)

### 1.1 Language Distribution

| Language | Code | Count | Share (%) |
|---|---:|---:|---:|
| English | `en` | 11,952 | 53.83% |
| Hindi | `hi` | 5,125 | 23.08% |
| Bengali | `bn` | 5,125 | 23.08% |
| **Total** | | **22,202** | **100.00%** |

![Dataset Language Distribution](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/reports/dataset_language_distribution.png)

### 1.2 Class Distribution

| Stance Label | Count | Share (%) |
|---|---:|---:|
| `Favour` | 8,896 | 40.07% |
| `None` | 6,939 | 31.25% |
| `Against` | 6,367 | 28.68% |
| **Total** | **22,202** | **100.00%** |

![Dataset Class Distribution](file:///Users/yaditiarora/.gemini/antigravity/scratch/NLP_Proj-main/reports/dataset_class_distribution.png)

### 1.3 Language × Class Distribution

| Language | Favour | Against | None | Total |
|---|---:|---:|---:|---:|
| English | 4,334 | 2,598 | 5,020 | 11,952 |
| Hindi | 2,283 | 1,882 | 960 | 5,125 |
| Bengali | 2,279 | 1,887 | 959 | 5,125 |
| **Total** | **8,896** | **6,367** | **6,939** | **22,202** |

### 1.4 Split Distribution & Leakage Verification (`data/splits/climate_*.csv`)

| Split | File | Rows | Share (%) | English | Hindi | Bengali | Favour | Against | None |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | `climate_train.csv` | 15,535 | 69.97% | 8,365 | 3,587 | 3,583 | 6,215 | 4,452 | 4,868 |
| Validation | `climate_validation.csv` | 3,298 | 14.85% | 1,792 | 753 | 753 | 1,325 | 944 | 1,029 |
| Test | `climate_test.csv` | 3,369 | 15.17% | 1,795 | 785 | 789 | 1,356 | 971 | 1,042 |
| **Sum** | | **22,202** | **100.00%** | **11,952** | **5,125** | **5,125** | **8,896** | **6,367** | **6,939** |

- **Group ID Overlap (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`):** `0`, `0`, `0` (verified leak-free).
- **Lowercased Text Overlap (`Train ∩ Val`, `Train ∩ Test`, `Val ∩ Test`):** `0`, `0`, `0`.

### 1.5 Translation Status & Real vs. Templated Corpus Breakdown

| Metric / Field | Value | Count | Notes |
|---|---:|---:|---|
| `translation_status` | `Original` | 11,952 | All English rows |
| `translation_status` | `Translated` | 10,250 | 5,125 Hindi + 5,125 Bengali |
| `is_machine_translated` | `True` | 200 | 100 Hindi + 100 Bengali (MarianMT from `Pol_NLI`) |
| `is_machine_translated` | `False` | 22,002 | 11,952 English Originals + 10,050 templated HI/BN rows |

### 1.6 Source Breakdown (`original_source`)

| Source (`original_source`) | Total | English | Hindi | Bengali | Favour | Against | None | Train | Val | Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `indic_climate_parallel_corpus` | 15,075 | 5,025 | 5,025 | 5,025 | 6,723 | 5,616 | 2,736 | 10,539 | 2,226 | 2,310 |
| `tdiggelm/climate_fever` | 4,995 | 4,995 | 0 | 0 | 1,188 | 439 | 3,368 | 3,503 | 755 | 737 |
| `mlburnham/Pol_NLI::global_warming_stance_entailment` | 1,569 | 1,369 | 100 | 100 | 651 | 286 | 632 | 1,105 | 230 | 234 |
| `cardiffnlp/tweet_eval::stance_climate` | 563 | 563 | 0 | 0 | 334 | 26 | 203 | 388 | 87 | 88 |
| **Total** | **22,202** | **11,952** | **5,125** | **5,125** | **8,896** | **6,367** | **6,939** | **15,535** | **3,298** | **3,369** |

- **Real external corpus samples:** `7,127` (`6,927` English, `100` Hindi MT, `100` Bengali MT) — **32.10%** of dataset.
- **Combinatorial parallel template samples (`indic_climate_parallel_corpus`):** `15,075` (`5,025` per language) — **67.90%** of dataset (**98.05%** of all Hindi/Bengali rows).

### 1.7 Text Length Statistics

- **Characters:** Mean `162.13`, Median `160.0`, Min `17`, Max `1,979`
- **Words (whitespace-split):** Mean `24.93`, Median `24.0`, Min `3`, Max `288`

---

## 2. Auxiliary & Intermediate CSV Files

| File | Rows | Unique Groups | Languages | Labels |
|---|---:|---:|---|---|
| `data/processed/climate_stance_source.csv` | 1,369 | 1,369 | English: 1,369 | Favour: 571, None: 537, Against: 261 |
| `data/translated/climate_stance_translated.csv` | 400 | 200 | English: 200, Hindi: 100, Bengali: 100 | None: 190, Favour: 160, Against: 50 |
| `data/processed/pol_nli_auxiliary.csv` | 6,000 | — | English: 6,000 | `not_entailment`: 3,342, `entailment`: 2,658 |

- `data/splits/pol_nli_{train,validation,test}.csv`: `4,000` / `1,000` / `1,000` (`6,000` total, preserving native binary NLI task).

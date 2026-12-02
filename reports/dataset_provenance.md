# Phase 2 — Dataset Provenance & Reconstruction Audit

**Project:** Detecting Stance in Media on Global Warming for Indic Languages (CSET346)
**Target Claim:** *"Climate change and global warming is a serious concern."*
**Official Labels:** `Favour`, `Against`, `None`

---

## 1. Primary Academic Source (`mlburnham/Pol_NLI`)

- **Hugging Face URL:** https://huggingface.co/datasets/mlburnham/Pol_NLI
- **Authors & Citation:** Burnham, M., Kahn, K., Wang, R. Y., & Peng, R. X. (2024). *Political DEBATE: Efficient Zero-shot and Few-shot Classifiers for Political Text*. arXiv:2409.02078. https://arxiv.org/abs/2409.02078
- **License:** MIT License (declared on the Political DEBATE / Pol_NLI release).
- **Raw Dataset Audit (`results/metrics/pol_nli_inspection.json`):**
  - Total raw NLI rows across `train` (171,289), `validation` (15,036), and `test` (15,366): **201,691** binary entailment pairs (`0` = entailment, `1` = not_entailment).
  - Note: Raw `data/raw/pol_nli_*.parquet` files are not stored inside the archive; `data/raw/download_metadata.json` and `results/metrics/pol_nli_inspection.json` preserve the exact inspection metadata, and `data/processed/pol_nli_auxiliary.csv` preserves a 6,000-row binary NLI auxiliary sample (`4,000` Train / `1,000` Validation / `1,000` Test).

### 1.1 Exact Subdataset Filtering & Paired-Hypothesis Reconstruction

Raw `Pol_NLI` spans dozens of political tasks (affect, hate speech, event extraction, party platforms). Only the embedded climate subdataset **`mlburnham/global_warming_stance_entailment`** (`3,607` NLI rows, `1,752` unique premises) targets climate change stance using paired hypotheses:
1. Positive hypothesis (`HYP_POS`): `"Climate change is a serious concern."` (`1,814` rows)
2. Negative hypothesis (`HYP_NEG`): `"Climate change is not a concern."` (`1,793` rows)

`ml/dataset/prepare.py` (`extract_pol_nli_climate_source`) reconstructs exact 3-class labels strictly when both hypotheses appear unambiguously:
- `HYP_POS = 0 (entailment)` AND `HYP_NEG = 1 (not_entailment)` → **`Favour`** (`571` unique premises)
- `HYP_POS = 1 (not_entailment)` AND `HYP_NEG = 0 (entailment)` → **`Against`** (`261` unique premises)
- `HYP_POS = 1 (not_entailment)` AND `HYP_NEG = 1 (not_entailment)` → **`None`** (`537` unique premises)
- Contradictory (`0, 0`) or single-hypothesis partial premises (`383` premises) → **Excluded**.

This yields **`1,369`** verified English 3-class premises saved in `data/processed/climate_stance_source.csv`.

---

## 2. Actual Composition of `data/processed/climate_stance_dataset.csv` (22,202 Rows)

Verification of `data/processed/climate_stance_dataset.csv` shows it was assembled by `scripts/prepare_and_train.ts` from **four** distinct sources (matching `results/metrics/dataset_prepare_meta.json`):

| Source (`original_source`) | Origin Type | English | Hindi | Bengali | Total | Share |
|---|---|---:|---:|---:|---:|---:|
| `indic_climate_parallel_corpus` | Combinatorial English/Hindi/Bengali templates (`scripts/prepare_and_train.ts`) | 5,025 | 5,025 | 5,025 | **15,075** | 67.90% |
| `tdiggelm/climate_fever` | Real English climate fact-checking evidences (`test` split) | 4,995 | 0 | 0 | **4,995** | 22.50% |
| `mlburnham/Pol_NLI::global_warming_stance_entailment` | Real English premises + 200 MarianMT translations | 1,369 | 100 | 100 | **1,569** | 7.07% |
| `cardiffnlp/tweet_eval::stance_climate` | Real English climate tweets (SemEval-2016 Task 6) | 563 | 0 | 0 | **563** | 2.54% |
| **Total** | | **11,952** | **5,125** | **5,125** | **22,202** | **100.00%** |

### 2.1 Licensing & Provenance of Auxiliary Real Sources

1. **`tdiggelm/climate_fever`** (https://huggingface.co/datasets/tdiggelm/climate_fever): Diggelmann et al. (2020), *CLIMATE-FEVER: A Dataset for Verification of Real-World Climate Claims* (NeurIPS Tackling Climate Change with ML Workshop). HF card lists license as `unknown` (Wikipedia-derived evidence sentences; MTEB redistribution uses `cc-by-sa-4.0`). Mapped `{0: Favour, 1: Against, 2: None}` across `4,995` evidence sentences (`length >= 20`).
2. **`cardiffnlp/tweet_eval` (`stance_climate` config)** (https://huggingface.co/datasets/cardiffnlp/tweet_eval): Barbieri et al. (2020), derived from SemEval-2016 Task 6 (Mohammad et al., 2016). HF card lists `unknown` (sub-task inherited academic Twitter terms). Mapped `{0: None, 1: Against, 2: Favour}` across all `563` tweets (`train`/`validation`/`test`).

---

## 3. Translation & Multilingual Expansion Verification

Two distinct multilingual pipelines exist in the repository:

1. **Neural Machine Translation (`ml/translation/translate.py` -> `data/translated/climate_stance_translated.csv`):**
   - Uses local Hugging Face MarianMT (`Helsinki-NLP/opus-mt-en-hi` for English→Hindi, `shhossain/opus-mt-en-to-bn` for English→Bengali) with SHA-256 caching (`data/translated/translation_cache.json`, `200` cached translations) and Devanagari/Bengali Unicode script verification.
   - Executed with `--limit 200` (`target=both`), producing `400` rows (`200` English originals + `100` Hindi MT + `100` Bengali MT; `is_machine_translated=True` for the 200 translated rows).
   - **Important note:** In `climate_stance_dataset.csv`, these `200` MarianMT translations are the **only** machine-translated Hindi/Bengali rows from real social/media English sentences (`100` Hindi, `100` Bengali).
2. **Parallel Template Corpus (`indic_climate_parallel_corpus` in `scripts/prepare_and_train.ts`):**
   - Generates `5,025` aligned English–Hindi–Bengali triplets (`15,075` rows) by combining fixed subject, predicate, region, time-anchor, and modifier phrases across `Favour`, `Against`, and `None`.
   - Marked `translation_status="Translated"` and `is_machine_translated=False` for Hindi/Bengali, and `translation_status="Original"` for English.
   - **Methodological implication:** Because `98.05%` (`5,025 / 5,125`) of Hindi and Bengali rows come from finite template combinations, high in-domain Indic accuracy (~99%) does **not** guarantee real-world social-media generalization; therefore, external real-world evaluation (Phase 3) is essential.

---

## 4. Duplicate, Group ID & Leakage Audit

- **Group IDs (`11,952` unique groups):**
  - `5,025` `multi_gw_*` groups each link 3 rows (`_en`, `_hi`, `_bn`).
  - `200` `pol_gw_*` groups each link 2 rows (`_en` + `_hi` or `_bn`).
  - Remaining `6,727` groups (`1,169` `pol_gw_*` + `4,995` `cf_*` + `563` `tweeteval_*`) are single-row English groups.
- **Duplicates:** `0` exact duplicate `text` strings, `0` lowercased duplicate `text` strings, and `0` duplicate `id` values across all `22,202` rows.
- **Leakage Verification:** `group_stratified_split` enforces disjoint `group_id` partitioning (`70%` Train / `15%` Validation / `15%` Test). Recalculation confirms **0** `group_id` overlap and **0** lowercased text overlap between Train (`15,535`), Validation (`3,298`), and Test (`3,369`).

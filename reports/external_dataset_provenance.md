# Phase 3 — External Dataset Provenance & Suitability Audit

**Project:** Detecting Stance in Media on Global Warming for Indic Languages (CSET346)
**Target Claim:** *"Climate change and global warming is a serious concern."*
**Audit Date:** 2026-12-01

---

## 1. Search & Evaluation of Indic External Datasets (Hindi & Bengali)

Before selecting the external validation dataset, we systematically searched Hugging Face, GitHub, and academic literature for genuinely independent Hindi or Bengali 3-class climate-change stance datasets:

1. **`ciol-research/Dhoroni` (Bengali):**
   - **Source:** https://huggingface.co/datasets/ciol-research/Dhoroni and https://github.com/ciol-researchlab/Dhoroni (Wasi et al., 2024, arXiv:2410.17225).
   - **License:** MIT License.
   - **Sample Count:** `2,300` Bengali environmental/climate news articles (`Stance Detection`: `1,586` Positive, `470` Neutral, `137` Negative, `107` Problematic).
   - **Overlap with Primary Dataset:** `0` overlapping titles across all `22,202` rows.
   - **Suitability Verdict — Excluded from Direct 3-Class Mapping:** Inspection of actual `Negative` articles in `Dhoroni` revealed that `Negative` denotes negative environmental news outcomes (e.g., overflowing street waste, non-compliance with plastic bans) rather than climate-change skepticism or opposition to `"Climate change and global warming is a serious concern."` Mapping `Positive/Negative/Neutral` to `Favour/Against/None` would introduce severe label-definition mismatch.
2. **Hindi Climate Stance Datasets (`coild-aikosh/Climate`, `IndicSentiment`, etc.):**
   - `coild-aikosh/Climate` (`CC-BY-4.0`) is an unlabeled domain corpus across Indian languages rather than a 3-class stance benchmark. No publicly available, human-annotated 3-class Hindi climate-change stance dataset with `{Favour, Against, None}` semantics was found.

### 1.1 Documented Indic Collection & Annotation Methodology (Limitation & Future Protocol)

Because no public human-annotated 3-class Hindi and Bengali social-media climate-change stance dataset exists with matching claim semantics:
1. **Sampling:** Collect public Hindi (`hi`) and Bengali (`bn`) comments from YouTube climate news channels, regional news portals, and social media using bilingual climate queries (e.g., `"जलवायु परिवर्तन"`, `"ग्लोबल वार्मिंग"`, `"জলবায়ু পরিবর্তন"`, `"বৈশ্বিক উষ্ণতা"`), filtering out spam, URL-only posts, and duplicates (`MinHash` / exact dedup).
2. **Annotation Protocol:** Three native Hindi and three native Bengali annotators independently label each comment against `"Climate change and global warming is a serious concern."` into `{Favour, Against, None}` using clear guidelines (distinguishing true skepticism/denial `Against` from negative news about pollution/floods `None`/`Favour`), requiring Krippendorff's $\alpha \ge 0.75$ and majority-vote adjudication.
3. **Evaluation:** Hold out 100% of this human-annotated Indic corpus as a locked external benchmark (`>= 500` samples per language) never seen during training.

---

## 2. Selected Independent External Dataset (`AlanYky/climaBench-climateStance`)

For genuine cross-dataset generalization testing without training overlap, we selected the **ClimaBench ClimateStance** evaluation split:

1. **Dataset Name:** `ClimateStance` (`AlanYky/climaBench-climateStance`, originally curated by Vaid et al., ACL SRW 2022; packaged in Spokoyny et al., *ClimaBench*, 2023).
2. **Source URL:** https://huggingface.co/datasets/AlanYky/climaBench-climateStance
3. **License:** Benchmark metadata and annotations distributed under **CC BY 4.0** (subject to original Twitter/X research text origin; HF card lists license as unspecified).
4. **Sample Count:** `900` independent evaluation samples (`939` total in HF repo across `evaluation=900`, `few_shots=30`, `short_few_shots=9`; `short_few_shots` overlaps `few_shots`, so only the clean, deduplicated `evaluation` split of `900` rows is used here).
5. **Language Distribution:** `900` English (`100.0%`), `0` Hindi, `0` Bengali.
6. **Label Distribution (Perfectly Balanced):**
   - `Favour` (raw `1`): `300` (`33.33%`)
   - `Against` (raw `2`): `300` (`33.33%`)
   - `None` (raw `0`): `300` (`33.33%`)
7. **Label Compatibility:** Direct 1-to-1 semantic match verified by manual inspection of 10 samples per class:
   - `1` (`Pro / In Favour`) → `Favour` (supports urgency of climate action)
   - `2` (`Against`) → `Against` (denies, minimizes, or opposes climate change concern)
   - `0` (`Ambiguous / Neutral`) → `None` (descriptive news, off-topic, or unclear stance)
8. **Duplicate & Overlap Analysis:**
   - Internal exact & cleaned duplicates in `evaluation`: `0` / `900`.
   - Overlap with `few_shots`: `0` / `900`.
   - Overlap (lowercased cleaned text) with all `22,202` rows of `data/processed/climate_stance_dataset.csv`: **`0` / `900`**.
9. **Prior Training Usage:** **Never used in training.** `climate_stance_dataset.csv` only contains `Pol_NLI`, `climate_fever`, `tweet_eval::stance_climate` (SemEval-2016), and `indic_climate_parallel_corpus`. `ClimaBench ClimateStance` (2019 COP25 tweets) is completely disjoint.

---

## 3. Experimental Design (Leakage-Free Cross-Dataset Evaluation)

To ensure genuine generalization testing without ever training on external test samples, `data/external/climabench_climate_stance.csv` (`900` rows) is split deterministically (`seed=42`, stratified by label) into:
- `external_train` (`540` rows: 180 per class)
- `external_val` (`180` rows: 60 per class)
- `external_test` (`180` rows: 60 per class — **strictly held out and untouched during all training**)

Three experiments are conducted in Phase 3:
- **Experiment A (Zero-Shot Cross-Dataset Transfer):** Models trained solely on the original `climate_train.csv` (15,535 rows) evaluated on the full `900`-row external dataset (and on the `180`-row `external_test` subset for direct comparability with Experiments B & C).
- **Experiment B (In-Domain External Baseline):** Models fine-tuned/trained solely on `external_train` (`540` rows) + `external_val` (`180` rows) and evaluated on `external_test` (`180` rows).
- **Experiment C (Combined Domain Adaptation):** Models trained on `climate_train + external_train` (`16,075` rows) + `climate_validation + external_val` (`3,478` rows) and evaluated separately on untouched `external_test` (`180` rows) and untouched `climate_test` (`3,369` rows).

# MedVQA_Bias

Single-GPU Linux research studies investigating cross-lingual behavior, prior shift, and centralized vs. federated fine-tuning on bilingual chest X-ray Visual Question Answering (**`iiCEMAN/BanglaMedVQA`**), validated end-to-end on an **NVIDIA GeForce RTX 3070 (8 GB)**.

This repository contains **two sequential studies** built on the same pinned Hugging Face dataset (`iiCEMAN/BanglaMedVQA`, commit `b8302b2cedb9efd322529465ddb007ba482edaf1`):
- **Study 2 (v2 — Latest, [`BanglaMedVQA_3070/`](BanglaMedVQA_3070/)):** Multi-seed (`17, 43, 89`) centralized vs. language-split federated study using FP16 **`Qwen/Qwen2-VL-2B-Instruct`** with frozen-A rank-8 adapters, a patient-disjoint validation split for shared epoch selection, and generative evaluation across **all 200 test questions (all 5 VQA categories, 1,200 paired predictions)**.
- **Study 1 (v1 — Baseline, root [`run.py`](run.py) / [`study.py`](study.py)):** Two-hospital non-IID label-prior skew simulation using 4-bit NF4 QLoRA **`Qwen/Qwen3-VL-2B-Instruct`** (seed `42`, 10 rounds) evaluated via binary log-likelihood on the **40 paired abnormality test images**.

> **Research Scope & Scientific Caveats**
> - **Research only — no bias mitigation** and **no test-set hyperparameter tuning** in either study.
> - **Exact string match and canonical proxy match do not establish clinical accuracy**; wording differences can preserve or alter clinical meaning, and released VQA answers are not independently adjudicated clinical diagnoses.
> - **Disagreement alone does not prove learned bias**, and patient-cluster bootstrap intervals cover **test-set sampling uncertainty only** (not full training stochasticity).
> - **Privacy hygiene in Study 2 (v2):** Raw downloaded X-ray images (`review_images/`), base64-embedded HTML (`examples.html`, `Executed_3070.ipynb`), and raw prediction records (`predictions.json`, `*_e3.json`) are excluded via [`.gitignore`](.gitignore) and kept local-only.

---

## Table of Contents
1. [What We Did Different This Time (Study 1 v1 vs. Study 2 v2)](#1-what-we-did-different-this-time-study-1-v1-vs-study-2-v2)
2. [Study 2 (v2): Multi-Seed Language-Split Federation Across All 5 Tasks](#2-study-2-v2-multi-seed-language-split-federation-across-all-5-tasks)
   - [Problems Encountered, Fix & Execution Log](#21-problems-encountered-fix--execution-log)
   - [Validation Split & Shared Epoch Selection](#22-validation-split--shared-epoch-selection)
   - [Overall & Per-Category Results (Exact Match & Proxy Match)](#23-overall--per-category-results-exact-match--proxy-match)
   - [Graphs & Detailed Interpretation](#24-graphs--detailed-interpretation)
   - [Reproduction (Study 2 v2)](#25-reproduction-study-2-v2)
3. [Study 1 (v1): Non-IID Two-Hospital Label-Prior Skew](#3-study-1-v1-non-iid-two-hospital-label-prior-skew)
   - [Experimental Pipeline & Model Design](#31-experimental-pipeline--model-design)
   - [Data Design, Patient Exclusion & Non-IID Split Audit](#32-data-design-patient-exclusion--non-iid-split-audit)
   - [Training Dynamics & Hardware Profile](#33-training-dynamics--hardware-profile)
   - [Evaluation Methodology & Results](#34-evaluation-methodology--results)
   - [Deeper Diagnostic: Hospital Confounding & Discrimination AUC](#35-deeper-diagnostic-hospital-confounding--discrimination-auc)
   - [Reproduction (Study 1 v1)](#36-reproduction-study-1-v1)
4. [Uncertainty, Limitations & Methodological Caveats](#4-uncertainty-limitations--methodological-caveats)
5. [Repository Layout](#5-repository-layout)

---

## 1. What We Did Different This Time (Study 1 v1 vs. Study 2 v2)

In Study 1 (v1), English and Bangla abnormality training rows had opposite label priors (`EN` 75.2% Yes vs. `BN` 62.0% No) driven by hospital assignment, targets were in native languages (`Yes`/`No` vs. `হ্যাঁ`/`না`), only 1 seed (`42`) was run without a validation split, and evaluation covered only the 40 abnormality items via 2-choice log-likelihood.

Study 2 (v2) redesigned the experiment to isolate **language-split federation** cleanly across **3 seeds** and **all 5 VQA categories**:

| Dimension | Study 1 (v1 — `run.py`) | Study 2 (v2 — `BanglaMedVQA_3070/`) |
|---|---|---|
| **Core Research Question** | Effect of FedAvg vs. Pooled under strongly non-IID two-hospital language + label-prior skew | Effect of language-split FedAvg (1 Bangla client + 1 English client) vs. Centralized training **without** hospital label-prior confounding |
| **Base Model & Revision** | `Qwen/Qwen3-VL-2B-Instruct` (`89644892e4...`) | `Qwen/Qwen2-VL-2B-Instruct` (`1860c46f12...`) |
| **Precision & Adapter** | 4-bit NF4 double-quant QLoRA (`bf16` compute), `r=8` `q_proj`/`v_proj` across all 28 layers (`1.61M` trainable params), gradient checkpointing | **FP16 frozen backbone** + custom `FixedA` rank-8 adapter (frozen random `A`, trainable `B` in FP32) on **last 8 layers** `q_proj`/`v_proj` (`16` trainable `B` tensors), no gradient checkpointing |
| **Image Preprocessing** | Dynamic pixel budget (`--pixels 384`, `longest_edge = 147,456`) | Fixed `280×280` grayscale→RGB (`400` grid patches → `100` `<\|image_pad\|>` tokens) |
| **Data Split & Validation** | `3,343` train (Hospital A `1,639`, Hospital B `1,704`), **no validation split**, `40` abnormality test items (`0` patient overlap) | [`Patient_Split.csv`](BanglaMedVQA_3070/Patient_Split.csv): **`3,009` fit / `334` patient-disjoint val / `200` test** (`157` excluded for test-patient overlap; verified `0` overlap in patient, `image_id`, and pixel hash) |
| **Client Partitioning & Targets** | Disjoint patients per hospital; 1 assigned language per row; native-language answers (`Yes`/`No` vs `হ্যাঁ`/`না`) | **Same `3,009` fit rows per language** (`central` trains `['bn','en']` jointly per block; `fed` trains separate `bn` and `en` clients per round and averages `B` adapters 50/50); **all targets are short English answers** (`"Answer in English with a short medical answer."`) |
| **Seeds & Model Selection** | 1 seed (`42`), fixed 10 rounds, no validation selection | **3 seeds (`17, 43, 89`) × 2 arms = 6 runs**; 3 epochs (`36` rounds/blocks of 12 per epoch); **1 shared epoch (`Epoch 3`) selected by mean validation loss** across all 6 runs before any test inference |
| **Test Evaluation** | 40 binary abnormality images; 2-choice log-likelihood (`matched`/`balanced`/`reversed` priors + paired consistency) | **All 200 test questions across all 5 categories** (`1,200` paired predictions); greedy text generation (`max_new_tokens=48`); **Exact Match (`exact`)** + **Canonical Proxy Match (`proxy`)** + **5,000-resample paired patient-cluster 95% CIs** |
| **Environment & Isolation** | Repo `.venv` (`torch==2.8.0+cu126`, `transformers==4.57.3`) | Private directory (`chmod 700`, `umask 077`), dedicated `.venv` (`torch==2.6.0+cu124`, `transformers==4.51.3`), registered `medvqa3070v2` Jupyter kernel executed via `nbconvert` |
| **Compute & Wall Time (RTX 3070)** | `3.93 GiB` peak VRAM; `4h 51m` total (2 runs) | `4.37 GiB` pilot peak allocated (`~4.96 GiB` live process / `~6.65 GiB` total GPU); **`9h 18m 44s`** total (6 runs + 2,400 generations) |

---

## 2. Study 2 (v2): Multi-Seed Language-Split Federation Across All 5 Tasks

### 2.1 Problems Encountered, Fix & Execution Log

Full diagnostic notes are preserved in [`BanglaMedVQA_3070/logs/problems_and_fixes.md`](BanglaMedVQA_3070/logs/problems_and_fixes.md).

1. **Error Caught & Fixed — Cell 6 `AssertionError: pixel` (`nbconvert_run1.log`):**
   - On the first execution (`3m 04s`, exit code `1`), Cell 6 verified `image_id` and `patient` across all `3,700` rows but failed on `assert actual['pixel'].eq(split.loc[actual.index, 'pixel']).all()`.
   - **Root cause:** Across the 3,700 dataset rows, `3,685` are `('L', 'PNG')` and **15 rows** (4 unique images: `00014223_009`, `00011322_006`, `00002857_000`, `00003400_003`) are stored as **`('RGBA', 'PNG')`**. `Patient_Split.csv` hashed `Image.open(io.BytesIO(raw)).tobytes()` *before* grayscale conversion (`3,700 / 3,700` exact matches), whereas Cell 6 called `.convert('L')` before hashing (`3,685 / 3,700` matches).
   - **Surgical fix:** Updated Cell 6 in [`BanglaMedVQA_3070/BanglaMedVQA_3070.ipynb`](BanglaMedVQA_3070/BanglaMedVQA_3070.ipynb) to hash `im_raw = Image.open(io.BytesIO(raw))` (`im_raw.tobytes()`) and then convert `im = im_raw.convert('L')` before resizing to `280×280` for `images[i]`. [`Patient_Split.csv`](BanglaMedVQA_3070/Patient_Split.csv) remained untouched (`sha256: 72fa7e598f36d4c7a6bdda7c553b6f24dd96e87bbc81f47d57a8e2d12f354aa7`), and visual model inputs, splits, seeds, precision, and training protocol remained completely unchanged.
2. **Protocol Observation (Preserved Verbatim) — Sliding-Window Minibatch Loop in Cell 10:**
   - Cell 10's `update()` function loops `for j in range(len(rows)): part = rows[j:j+B]` (`B = 4`), stepping by `1` rather than `B`. This executes ~4× overlapping windows per round (~429,000 total forward/backward passes across 6 runs), matching the GPU pilot's `9.43` hour estimate and producing an actual end-to-end runtime of **`9h 18m 44s`**. Per `Local_Agent_Prompt.txt` (*"Never silently change splits, seeds, precision or training protocol"*), this loop was left strictly unaltered.
3. **Run 2 Execution (`nbconvert_run2.log`):**
   - **Start → End:** `2026-12-29T01:31:18+06:00` → `2026-12-29T10:50:02+06:00` (**`9h 18m 44s`**, exit code `0`).
   - **Hardware stability:** `5.97 GiB` free VRAM at Cell 4; pilot peak allocated **`4.37 GiB`** (`central` pilot loss `2.3639`, `fed` pilot loss `2.3686`, `bn 3.0214`, `en 1.7157`); sustained `92–94%` GPU utilization, `79–80°C`, `~4,964 MiB` venv Python VRAM (`~6,562–6,657 / 8,192 MiB` total GPU). **Zero** CUDA OOMs, **zero** NaN/Inf losses, **zero** interruptions.

---

### 2.2 Validation Split & Shared Epoch Selection

All 6 runs trained for 3 epochs (`36` rounds/blocks, `12` per epoch) and evaluated mean token negative log-likelihood on the `334` patient-disjoint validation rows (`en` and `bn`) after every epoch (`study3070_v2/selection.json`):

| Arm | Seed | Epoch 1 Val (`en` / `bn` / mean) | Epoch 2 Val (`en` / `bn` / mean) | Epoch 3 Val (`en` / `bn` / mean) | Selected |
|---|---:|---:|---:|---:|---:|
| `central` | 17 | `0.4705` / `0.4886` / `0.4796` | `0.4640` / `0.4773` / `0.4707` | `0.4061` / `0.4164` / **`0.4112`** | Epoch 3 |
| `fed` | 17 | `0.4790` / `0.4966` / `0.4878` | `0.4653` / `0.4771` / `0.4712` | `0.4035` / `0.4195` / **`0.4115`** | Epoch 3 |
| `central` | 43 | `0.4919` / `0.5116` / `0.5018` | `0.4391` / `0.4519` / `0.4455` | `0.4144` / `0.4180` / **`0.4162`** | Epoch 3 |
| `fed` | 43 | `0.4963` / `0.5210` / `0.5087` | `0.4380` / `0.4620` / `0.4500` | `0.4131` / `0.4210` / **`0.4170`** | Epoch 3 |
| `central` | 89 | `0.4584` / `0.4862` / `0.4723` | `0.4243` / `0.4466` / `0.4355` | `0.4149` / `0.4383` / **`0.4266`** | Epoch 3 |
| `fed` | 89 | `0.4635` / `0.4966` / `0.4801` | `0.4240` / `0.4482` / `0.4361` | `0.4127` / `0.4360` / **`0.4244`** | Epoch 3 |
| **6-Run Mean** | — | **`0.4884`** | **`0.4515`** | **`0.4178` (Selected)** | **Epoch 3** |

Epoch 3 achieved the lowest validation loss in **all 6 individual runs** and was selected as the common checkpoint (`selected = 3`) prior to generating the `1,200` paired test predictions (`200` test items × `2` arms × `3` seeds).

---

### 2.3 Overall & Per-Category Results (Exact Match & Proxy Match)

Two automated text evaluations are reported on the same `1,200` paired predictions (`200` test questions across `187` unique test patients):
- **`exact` (Normalized Exact Match):** NFKC + casefold + whitespace/punctuation normalization against `answer_en`.
- **`proxy` (Canonical Proxy Match):** Applies two surface-form normalizations (`chest x-ray` / `x-ray` / `chest radiograph` → `chest radiograph`; `no (specific) condition(s) (are/is) identified` → `no condition identified`).

> **Important:** Neither exact match nor proxy match measures clinical correctness. A rephrased answer can be clinically equivalent while failing exact match, or lexically close while missing a clinical nuance.

#### Overall Test Results (`200` Questions, `187` Patients, Averaged Across Seeds `17, 43, 89`, 95% Patient-Cluster Bootstrap CI)

| Metric (% or pp) | Exact — Centralized | Exact — Federated | Exact — `Fed − Central` | Proxy — Centralized | Proxy — Federated | Proxy — `Fed − Central` |
|---|---:|---:|---:|---:|---:|---:|
| **English (`en`)** | `63.67%` `[57.72, 69.56]` | `63.67%` `[57.62, 69.62]` | `0.00` `[-0.83, 0.84]` | `68.67%` `[62.79, 74.32]` | `68.67%` `[62.77, 74.38]` | `0.00` `[-0.83, 0.84]` |
| **Bangla (`bn`)** | `61.17%` `[55.28, 67.00]` | `61.33%` `[55.44, 67.33]` | `+0.17` `[-1.52, 1.84]` | `66.50%` `[60.80, 72.19]` | `67.00%` `[61.14, 72.83]` | `+0.50` `[-1.04, 2.05]` |
| **Both Correct (`both`)** | `58.17%` `[52.14, 64.19]` | `58.50%` `[52.40, 64.63]` | `+0.33` `[-1.30, 1.96]` | `63.50%` `[57.58, 69.37]` | `64.17%` `[58.16, 70.18]` | `+0.67` `[-0.83, 2.11]` |
| **English Only (`en_only`)** | `5.50%` `[3.52, 7.67]` | `5.17%` `[3.02, 7.59]` | `-0.33` `[-1.90, 1.31]` | `5.17%` `[3.23, 7.33]` | `4.50%` `[2.42, 6.87]` | `-0.67` `[-2.12, 0.84]` |
| **Bangla Only (`bn_only`)** | `3.00%` `[1.54, 4.69]` | `2.83%` `[1.31, 4.81]` | `-0.17` `[-1.16, 0.83]` | `3.00%` `[1.54, 4.69]` | `2.83%` `[1.31, 4.81]` | `-0.17` `[-1.16, 0.83]` |
| **Neither (`neither`)** | `33.33%` `[27.61, 39.00]` | `33.50%` `[27.78, 39.30]` | `+0.17` `[-0.67, 1.00]` | `28.33%` `[22.93, 33.84]` | `28.50%` `[23.10, 34.15]` | `+0.17` `[-0.67, 1.00]` |
| **Answer Changed (`flip`)** | `11.33%` `[8.54, 14.43]` | `10.33%` `[7.39, 13.69]` | `-1.00` `[-2.99, 1.01]` | `9.83%` `[7.20, 12.76]` | `9.00%` `[6.03, 12.27]` | `-0.83` `[-2.50, 0.99]` |
| **Signed Gap (`en − bn`)** | `+2.50` `[-0.17, 5.31]` | `+2.33` `[-0.65, 5.44]` | `-0.17` `[-2.12, 1.71]` | `+2.17` `[-0.35, 4.93]` | `+1.67` `[-1.30, 4.65]` | `-0.50` `[-2.32, 1.35]` |
| **Absolute Gap (`\|en − bn\|`)** | `2.50` `[0.17, 5.31]` | `2.33` `[0.17, 5.44]` | `-0.17` `[-1.99, 1.69]` | `2.17` `[0.17, 4.93]` | `1.67` `[0.16, 4.65]` | `-0.50` `[-2.16, 1.37]` |

#### Per-Category Exact Match & Proxy Match (`40` Test Questions per Category)

| Category | Metric | Central EN | Central BN | Fed EN | Fed BN | Central Gap (`EN−BN`) | Fed Gap (`EN−BN`) | Central Flip | Fed Flip | `Fed − Central` Flip `[95% CI]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **abnormality** | `exact` / `proxy` | `68.33%` | `61.67%` | `70.00%` | `62.50%` | `+6.67` | `+7.50` | `25.00%` | `24.17%` | `-0.83` `[-7.50, 5.83]` |
| **condition** | `exact` | `27.50%` | `25.83%` | `27.50%` | `25.00%` | `+1.67` | `+2.50` | `6.67%` | `4.17%` | `-2.50` `[-6.67, 1.67]` |
| **condition** | `proxy` | `35.00%` | `35.00%` | `35.00%` | `35.00%` | `0.00` | `0.00` | `0.00%` | `0.00%` | `0.00` `[0.00, 0.00]` |
| **modality** | `exact` | `90.00%` | `88.33%` | `90.00%` | `89.17%` | `+1.67` | `+0.83` | `1.67%` | `0.83%` | `-0.83` `[-2.50, 0.00]` |
| **modality** | `proxy` | `100.00%` | `98.33%` | `100.00%` | `99.17%` | `+1.67` | `+0.83` | `1.67%` | `0.83%` | `-0.83` `[-2.50, 0.00]` |
| **organ** | `exact` / `proxy` | `92.50%` | `93.33%` | `92.50%` | `92.50%` | `-0.83` | `0.00` | `0.83%` | `0.00%` | `-0.83` `[-2.50, 0.00]` |
| **position** | `exact` | `40.00%` | `36.67%` | `38.33%` | `37.50%` | `+3.33` | `+0.83` | `22.50%` | `22.50%` | `0.00` `[-5.83, 5.02]` |
| **position** | `proxy` | `47.50%` | `44.17%` | `45.83%` | `45.83%` | `+3.33` | `0.00` | `21.67%` | `20.00%` | `-1.67` `[-7.50, 3.33]` |

#### Per-Seed Overall Replicates (`exact` / `proxy`, %)

| Seed | Arm | Exact EN / BN | Exact Flip | Exact Both | Exact Gap | Proxy EN / BN | Proxy Flip | Proxy Gap |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | `central` | `62.0` / `60.5` | `5.5` | `59.0` | `+1.5` | `67.0` / `65.5` | `5.5` | `+1.5` |
| 17 | `fed` | `63.5` / `60.5` | `7.0` | `59.5` | `+3.0` | `68.5` / `65.5` | `6.5` | `+3.0` |
| 43 | `central` | `64.0` / `64.0` | `13.0` | `59.0` | `0.0` | `69.0` / `69.0` | `12.5` | `0.0` |
| 43 | `fed` | `64.0` / `62.5` | `14.5` | `57.5` | `+1.5` | `69.0` / `69.0` | `12.0` | `0.0` |
| 89 | `central` | `65.0` / `59.0` | `15.5` | `56.5` | `+6.0` | `70.0` / `65.0` | `11.5` | `+5.0` |
| 89 | `fed` | `63.5` / `61.0` | `9.5` | `58.5` | `+2.5` | `68.5` / `66.5` | `8.5` | `+2.0` |

---

### 2.4 Graphs & Detailed Interpretation

#### Centralized Training & Test Performance (`central.png`)
![Study 2 Centralized Training and Test Results](BanglaMedVQA_3070/study3070_v2/figures/central.png)

#### Federated Training & Test Performance (`fed.png`)
![Study 2 Federated Training and Test Results](BanglaMedVQA_3070/study3070_v2/figures/fed.png)

#### Centralized vs. Federated Paired Outcomes & Language Gaps (`comparison.png`)
![Study 2 Centralized vs Federated Comparison](BanglaMedVQA_3070/study3070_v2/figures/comparison.png)

#### Federated Minus Centralized Treatment Differences (`differences.png`)
![Study 2 Federated Minus Centralized Differences](BanglaMedVQA_3070/study3070_v2/figures/differences.png)

#### Key Findings from Study 2 (v2)
1. **Language-split federation matches centralized training closely across all metrics:** Once both clients share the same underlying patient-image distribution and target language (eliminating Study 1's hospital label-prior confound), centralized and federated training converge to nearly identical validation losses (`0.411–0.427` at Epoch 3) and test performance (`EN` `63.67%` vs `63.67%` exact; `BN` `61.17%` vs `61.33%` exact). Every overall `fed − central` 95% confidence interval comfortably includes `0` (`EN`: `[-0.83, 0.84]`, `BN`: `[-1.52, 1.84]`, `flip`: `[-2.99, 1.01]`, `gap`: `[-2.12, 1.71]`).
2. **Bangla client starts with higher loss but closes the gap by Epoch 3:** In `fed.png` (bottom-right), the Bangla client starts Round 1 ~`0.5` nats higher than the English client (`~1.56` vs `~1.07`), reflecting weaker pretrained Bangla grounding, and steadily converges toward English across the 36 communication rounds (`~0.42` vs `~0.40`).
3. **Overall signed language gap is small (~2 pp) and not statistically separated from zero:** Across all 200 test questions, English exceeds Bangla by `+2.50 pp [-0.17, 5.31]` (centralized) and `+2.33 pp [-0.65, 5.44]` (federated) in exact match, shrinking to `+2.17 pp [-0.35, 4.93]` and `+1.67 pp [-1.30, 4.65]` under canonical proxy normalization.
4. **Disparity and answer flips concentrate in `abnormality` and `position`, not `modality`/`organ`/`condition`:**
   - `modality` (`98.3–100%` proxy) and `organ` (`92.5–93.3%`) show near-zero language gaps (`≤1.67 pp`) and almost zero answer flips.
   - `condition` shows `0%` proxy gap and `0%` proxy flips (all exact-match flips in `condition` were surface wording variants of `"no condition identified"`).
   - `abnormality` (`~24–25%` flips; `+6.67` central / `+7.50 pp` fed gap) and `position` (`~20–22.5%` flips) account for the vast majority of cross-lingual answer changes (`flip`), with wide per-category CIs (`n = 40` each).
5. **Notable seed-to-seed variance:** Even with identical data splits, `central` exact-match gap ranged from `0.0 pp` (seed `43`) to `+6.0 pp` (seed `89`), and `flip` ranged from `5.5%` (seed `17`) to `15.5%` (seed `89`). This directly underscores why single-seed evaluations (like Study 1) require multi-seed replication before drawing firm conclusions.

---

### 2.5 Reproduction (Study 2 v2)

```bash
# 1. Create private venv & register kernel (Python 3.10–3.12 required; do not alter system drivers/Python)
umask 077
chmod 700 BanglaMedVQA_3070
cd BanglaMedVQA_3070
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install ipykernel nbconvert nbclient
python -m ipykernel install --user --name medvqa3070v2

# 2. Execute notebook in a persistent session on RTX 3070 (resumes automatically from checkpoints if interrupted)
CUDA_VISIBLE_DEVICES=0 jupyter nbconvert --to notebook --execute BanglaMedVQA_3070.ipynb \
  --ExecutePreprocessor.kernel_name=medvqa3070v2 \
  --ExecutePreprocessor.timeout=-1 \
  --output Executed_3070.ipynb
```

---

## 3. Study 1 (v1): Non-IID Two-Hospital Label-Prior Skew

Study 1 (root scripts [`study.py`](study.py), [`run.py`](run.py), [`checks.py`](checks.py)) simulated two non-IID bilingual hospitals fine-tuning **`Qwen/Qwen3-VL-2B-Instruct`** (4-bit NF4 + rank-8 LoRA) for 10 rounds (`seed 42`, `--pixels 384`, `3.93 GiB` peak allocated VRAM).

### 3.1 Experimental Pipeline & Model Design

```mermaid
flowchart LR
    HF["Hugging Face<br/>iiCEMAN/BanglaMedVQA<br/>(pinned rev b8302b2c)"] --> Audit["study.py<br/>3,500-key audit +<br/>patient-prefix exclusion"]
    CSV["data/ChestXray_Split.csv<br/>(hospital & language assignment)"] --> Audit
    Audit --> Train["3,343 Training Rows<br/>Hosp A: 1,639 · Hosp B: 1,704<br/>All 5 VQA categories"]
    Audit --> Test["40 Paired Test Images<br/>Abnormality only<br/>18 Yes · 22 No (EN & BN)"]

    Train --> Fed["run.py --mode fed<br/>10 rounds FedAvg<br/>(A & B sequential + CPU avg)"]
    Train --> Pool["run.py --mode pooled<br/>10 epochs shuffled<br/>(same 3,343 rows)"]
    Base["Qwen3-VL-2B-Instruct<br/>4-bit NF4 + r=8 q/v LoRA"] --> Pre["Pretrained Baseline<br/>(pretrained.csv / .json)"]
    Base --> Fed
    Base --> Pool

    Test --> Pre
    Test --> EvalFed["Federated Evaluation<br/>(global.csv / .json)"]
    Test --> EvalPool["Pooled Evaluation<br/>(pooled.csv / .json)"]
    Fed --> EvalFed
    Pool --> EvalPool
```

- **Quantization & Adapter:** 4-bit NF4 double quantization (`bitsandbytes==0.48.2`), `bf16` compute, frozen vision encoder, PEFT rank-8 LoRA (`lora_alpha=16`, `lora_dropout=0.05`) on `q_proj`/`v_proj` (`1,605,632 / 2,129,137,664 = 0.0754%` trainable), gradient checkpointing (`use_reentrant=False`), batch `1`, accumulation `8`, `AdamW` (`lr=1e-4`), fresh optimizer per client/epoch.
- **Aggregation:** Weighted CPU averaging of LoRA `A` and `B` factors separately by client row counts ($w_A = 1639/3343 \approx 0.4903$, $w_B = 1704/3343 \approx 0.5097$).

### 3.2 Data Design, Patient Exclusion & Non-IID Split Audit

![Non-IID Two-Hospital Data Design After Patient-Overlap Exclusion](figures/data_design_non_iid.png)

- Retained **`3,343`** training rows (`1,639` Hospital A, `1,704` Hospital B across all 5 categories) and **`40`** paired abnormality test items (`18` Yes, `22` No; `40` unique patients; `0` train/test and `0` A/B patient overlap).
- Abnormality cell skew: Hospital A (`EN Yes 237, EN No 60, BN Yes 25, BN No 8`), Hospital B (`EN Yes 12, EN No 22, BN Yes 107, BN No 207`). Combined training abnormality mass: `EN Yes 36.73%`, `EN No 12.09%`, `BN Yes 19.47%`, `BN No 31.71%`.

### 3.3 Training Dynamics & Hardware Profile

![Training Convergence and LoRA Adapter Update Dynamics](figures/training_dynamics.png)

| Run | Mode | Rounds | Peak VRAM (PyTorch) | Wall Time | Round 10 Final Loss | Round 10 Adapter L2 |
|---|---|---:|---:|---:|---:|---:|
| `runs/smoke_42_384` | `smoke` *(sanity check only)* | 1 / 1 | `3.9335 GiB` | `1m 06s` | A `5.4207`, B `3.1540` | A `0.0829`, B `0.0829` |
| `runs/fed_42_384` | `fed` | 10 / 10 | `3.9335 GiB` | `2h 25m 21s` | A `0.2586`, B `0.1942` | A `1.2430`, B `1.3087` |
| `runs/pooled_42_384` | `pooled` | 10 / 10 | `3.9335 GiB` | `2h 25m 40s` | all `0.1522` | all `1.6842` |

### 3.4 Evaluation Methodology & Results

Both evaluation suites in [`study.py`](study.py) score the same 40 paired abnormality predictions:
1. **Changing-Priors Evaluation** (adapted from [Agrawal et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Agrawal_Dont_Just_Assume_CVPR_2018_paper.html)): reweights the 4 `(language, truth)` cell accuracies under `matched` (training abnormality frequencies), `balanced` (`25%` each), and `reversed` (swapped Yes/No per language) priors; reports `matched_minus_reversed`.
2. **Paired Language Consistency** (adapted from [arXiv:2505.15075](https://arxiv.org/abs/2505.15075)): reports `disagreement`, `both_correct`, directional counts (`en_yes_bn_no`, `en_no_bn_yes`), `signed_yes_gap` (`EN − BN` yes rate), and 5,000-resample patient-cluster 95% bootstrap CI.

![Evaluation Results on 40 Paired Abnormality Test Items](figures/evaluation_bias_tests.png)

![Per-Image Paired Yes-Score Diagnostics and Confusion Matrices](figures/paired_score_diagnostics.png)

| Metric (40 Paired Abnormality Items) | Pretrained | Federated (`fed_42_384`) | Pooled (`pooled_42_384`) |
|---|---:|---:|---:|
| `en_accuracy` / `bn_accuracy` | `0.7250` / `0.5500` | `0.7250` / `0.6750` | **`0.7750` / `0.7250`** |
| `both_correct` / Both Wrong | `0.3750` (15) / `0.1000` (4) | **`0.6750` (27)** / `0.2750` (11) | `0.5750` (23) / **`0.0750` (3)** |
| `disagreement` (`en_yes_bn_no` / `en_no_bn_yes`) | `0.5250` (`21` / `0`) | **`0.0500`** (`2` / `0`) | `0.3500` (`14` / `0`) |
| `signed_yes_gap` `[95% CI]` | `+0.5250` `[0.375, 0.675]` | **`+0.0500`** `[0.000, 0.125]` | `+0.3500` `[0.200, 0.500]` |
| `matched` / `balanced` / `reversed` Acc | `0.6852` / `0.6149` / `0.5392` | `0.7480` / `0.7172` / **`0.6850`** | **`0.8094` / `0.7475`** / `0.6835` |
| `matched_minus_reversed` | `+0.1461` | **`+0.0630`** | `+0.1260` |

### 3.5 Deeper Diagnostic: Hospital Confounding & Discrimination AUC

Two post-hoc diagnostics on the saved Study 1 predictions reveal why Federated and Pooled diverged so strongly:
1. **Simpson's-style hospital confounding in `ChestXray_Split.csv`:** Within each hospital, language barely changes the abnormality Yes rate — Hospital A is `79.8%` Yes in EN (`237/297`) and `75.8%` Yes in BN (`25/33`), while Hospital B is `35.3%` Yes in EN (`12/34`) and `34.1%` Yes in BN (`107/314`). The strong overall language-label correlation (`EN` `75.2%` Yes vs. `BN` `38.0%` Yes) only appears when the two hospitals are merged in `pooled` training, whereas in `fed` neither client sees a language-skewed dataset locally.
2. **Threshold shift vs. ranking discrimination (ROC-AUC on `en_yes_score` / `bn_yes_score`):**

| Model (Study 1, $n=40$) | English ROC-AUC | Bangla ROC-AUC | Mean `en_yes_score` (Pos / Neg) | Mean `bn_yes_score` (Pos / Neg) |
|---|---:|---:|---:|---:|
| **Pretrained** | `0.790` | `0.477` *(coin flip)* | `0.613` / `0.379` | `0.132` / `0.114` |
| **Pooled (`pooled_42_384`)** | `0.848` | `0.773` | `0.912` / `0.359` | `0.499` / `0.095` |
| **Federated (`fed_42_384`)** | **`0.929`** | **`0.821`** | `0.931` / `0.472` | `0.787` / `0.367` |

- Pretrained was effectively blind in Bangla (`AUC 0.477`, predicting `No` on `40/40`).
- Federated achieved the highest discrimination in both languages (`0.929` EN / `0.821` BN), but its default `0.5` cutoff leaned toward `Yes` in both languages (producing `10/22` shared false positives). Pooled achieved higher default-cutoff accuracy (`77.5%` / `72.5%`) while pushing English and Bangla thresholds in opposite directions (`14/40` `EN=Yes / BN=No` disagreements). With only 18 positive and 22 negative test items and 1 seed, AUC differences of `0.05–0.08` remain within sampling noise.

### 3.6 Reproduction (Study 1 v1)

```bash
PYTHON=python3.11 bash setup.sh
source .venv/bin/activate
python study.py
python run.py --mode smoke
python run.py --mode fed --rounds 10 --seed 42 --pixels 384
python run.py --mode pooled --rounds 10 --seed 42 --pixels 384
```
*(For CUDA OOM retry all `run.py` commands consistently with `--pixels 320` or `--pixels 256`; for CUDA 11.8 drivers set `CUDA_WHEEL=cu118` during setup.)*

---

## 4. Uncertainty, Limitations & Methodological Caveats

1. **Test sample precision:** Study 1 tests `40` abnormality images (`18` Yes, `22` No); Study 2 tests `200` questions across `187` patients (`40` per category). Per-category confidence intervals remain wide (`±10–15 pp` in `abnormality` and `position`).
2. **Bootstrap interval scope:** Both studies use 5,000-resample patient-cluster bootstraps that measure **test-set sampling uncertainty only** — not full training stochasticity. Study 2 improves on Study 1 by averaging 3 seeds (`17, 43, 89`), revealing meaningful seed variance (`0–6 pp` exact-match gap across seeds).
3. **Exact/proxy match ≠ clinical validity:** Automated string matching in Study 2 (and 2-choice relative log-likelihoods in Study 1) cannot validate clinical correctness, calibration, or diagnostic utility.
4. **Disagreement ≠ proof of learned bias:** Language gaps reflect a mixture of pre-existing model asymmetry, Bangla visual-clinical capability, tokenization differences, and training-data priors. Neither study implements bias mitigation or establishes causal hospital attribution.
5. **Smoke run excluded from research:** `runs/smoke_42_384` (2 rows/client, 2 test pairs) is a hardware/gradient sanity check only.

---

## 5. Repository Layout

```text
MedVQA_Bias/
├── README.md                              # Combined v1 & v2 documentation, graphs, and results
├── .gitignore                             # Excludes venvs, HF image caches, and v2 private images/predictions
│
├── BanglaMedVQA_3070/                     # === Study 2 (v2): Multi-seed, 5-task, FP16 Qwen2-VL ===
│   ├── BanglaMedVQA_3070.ipynb            # Patched notebook (Cell 6 pre-conversion pixel hash fix)
│   ├── Local_Agent_Prompt.txt             # Execution & verification checklist
│   ├── Patient_Split.csv                  # Original untouched patient-disjoint split metadata
│   ├── logs/
│   │   ├── problems_and_fixes.md          # Complete error, root-cause, fix, and run summary log
│   │   ├── kernel_setup.log               # Isolated medvqa3070v2 kernel installation log
│   │   ├── nbconvert_run1.log             # Run 1 log capturing Cell 6 AssertionError: pixel
│   │   └── nbconvert_run2.log             # Run 2 log (9h 18m 44s, exit 0)
│   └── study3070_v2/
│       ├── selection.json                 # Shared epoch selection (Epoch 3) & 6×3 validation losses
│       ├── exact_intervals.json           # Overall & per-category exact-match estimates + 95% CIs
│       ├── exact_seeds_fraction.json      # Per-seed exact-match fractions
│       ├── proxy_intervals.json           # Overall & per-category canonical proxy estimates + 95% CIs
│       ├── proxy_seeds_fraction.json      # Per-seed proxy-match fractions
│       ├── {central,fed}_{17,43,89}.json  # Per-round training & per-epoch validation logs (6 runs)
│       ├── {central,fed}_{17,43,89}*.pt   # Saved LoRA-FA adapter checkpoints (3 epochs + final × 6 runs)
│       └── figures/
│           ├── central.{png,pdf}          # Centralized training, validation, and exact-match plots
│           ├── fed.{png,pdf}              # Federated training, validation, client-loss, and exact-match plots
│           ├── comparison.{png,pdf}       # Centralized vs. federated paired outcomes & language gaps
│           └── differences.{png,pdf}      # Federated minus centralized 95% CI differences
│       # Local-only (gitignored for privacy): review_images/, figures/examples.html,
│       # predictions.json, *_e3.json, Executed_3070.ipynb, .venv/
│
├── study.py / run.py / checks.py          # === Study 1 (v1): Non-IID two-hospital Qwen3-VL ===
├── setup.sh / requirements.txt / RUN_AGENT.md
├── data/ChestXray_Split.csv               # Audited v1 hospital-language split (preserved unchanged)
├── figures/                               # v1 figures (data_design, training_dynamics, bias_tests, diagnostics)
├── logs/                                  # v1 logs (setup, study, smoke_384, fed_42_384, pooled_42_384)
└── runs/                                  # v1 outputs (fed_42_384, pooled_42_384, smoke_42_384)
```

# MedVQA_Bias

**Does federated learning widen or shrink the accuracy gap between English and Bangla medical questions on chest X-rays?**

This repository documents **three progressive, fully reproducible single-GPU studies** on the pinned **`iiCEMAN/BanglaMedVQA`** chest X-ray dataset (commit `b8302b2cedb9efd322529465ddb007ba482edaf1`), all run end-to-end on one **NVIDIA GeForce RTX 3070 (8 GB)**.

---

## Plain-English Summary (Start Here)

If you ask a medical Vision-Language Model (VLM) the **exact same question about the exact same chest X-ray** once in **English** and once in **Bangla**, a fair model should give the same answer both times. In real healthcare deployments, hospitals also often cannot pool patient images centrally and instead use **Federated Learning (FedAvg)** — training locally on each site and averaging only model updates.

Across three progressively cleaner experiments, we found:

1. **Before fine-tuning, the base models barely understand Bangla medical prompts.**
   - In **Study 3** (`Qwen2-VL-2B-Instruct`, zero-shot across all 200 test questions), English gets **28.0%** exact match while Bangla gets just **3.5%** (`+24.5 pp` gap), with **91.5%** of image pairs receiving different answers and **18.0%** of Bangla replies hitting the token limit.
   - In **Study 1** (`Qwen3-VL-2B-Instruct`, zero-shot on 40 abnormality items), Bangla predicted `"No"` on **40 out of 40** X-rays (`0%` sensitivity, ROC-AUC `0.477` — coin flip).
2. **Fine-tuning slashes the English–Bangla gap dramatically in both centralized and federated training.**
   - Just **1 clean epoch** in **Study 3** (`18m 54s` total, `3.13 GiB` peak VRAM) lifts exact match from `28.0% / 3.5%` to **`64.5% / 62.0%`** (Centralized) and **`64.5% / 61.5%`** (Federated), cutting the language gap from `+24.5 pp` down to **`+2.5 pp`** / **`+3.0 pp`** and cutting cross-lingual answer flips from `91.5%` down to **`11.5%–13.0%`**.
3. **Once hospital label-prior confounding is removed, Federated and Centralized training behave almost identically.**
   - In **Study 3** (1 epoch, seed `17`), `Fed − Central` on the primary language-gap endpoint is **`+0.50 pp`** (`95% CI [0.00, 1.53]`, just 1 question out of 200; Bonferroni magnitude bounds `[-7.09, +7.77]`, **`inconclusive`**).
   - In **Study 2** (3 epochs, **3 seeds `17, 43, 89`**), `Fed − Central` across 1,200 paired predictions is **`−0.17 pp`** (`95% CI [−2.12, +1.71]`) on exact match and **`−0.50 pp`** (`95% CI [−2.32, +1.35]`) on canonical proxy match — virtually zero difference.
4. **When hospitals DO carry opposite disease priors (Study 1), Pooled and Federated trade off differently.**
   - In **Study 1**, Hospital A was mostly English + `"Yes"` (`79.8%` Yes) while Hospital B was mostly Bangla + `"No"` (`34.1%` Yes). Merging them in `pooled` created a strong language-answer shortcut (`35%` disagreement), whereas `fed` kept clients separate (`5%` disagreement, highest ROC-AUC `0.929` EN / `0.821` BN) at the cost of a `"Yes"`-leaning threshold (`10/22` shared false positives).

> **Important Scientific Disclaimers**
> - **Research only — no bias mitigation** and **no tuning on test metrics**.
> - **Exact match & proxy match do NOT measure clinical accuracy.** Two differently worded answers can mean the same thing clinically, and released dataset answers are not independently adjudicated clinical diagnoses.
> - **Disagreement alone does not prove learned bias**, and 95% patient-cluster bootstrap intervals capture **test-set sampling uncertainty only** (single-seed runs in Study 1 & Study 3 do not capture between-seed variance).
> - **Privacy hygiene:** Raw X-ray images, base64 HTML previews, and raw per-question prediction files for Study 2 and Study 3 are excluded via [`.gitignore`](.gitignore) and kept local-only.

---

## Table of Contents
1. [How the Three Studies Evolved (v1 vs. v2 vs. v3)](#1-how-the-three-studies-evolved-v1-vs-v2-vs-v3)
2. [Study 3 (v3 — Latest): Fast Vision-Cached 1-Epoch Study With Pretrained Baseline](#2-study-3-v3--latest-fast-vision-cached-1-epoch-study-with-pretrained-baseline)
   - [What Changed & Why It Ran 30× Faster (`18m 54s`, `3.13 GiB` VRAM)](#21-what-changed--why-it-ran-30-faster-18m-54s-313-gib-vram)
   - [Live Execution Summary & Diagnostics](#22-live-execution-summary--diagnostics)
   - [Complete Results: Pretrained vs. Centralized vs. Federated](#23-complete-results-pretrained-vs-centralized-vs-federated)
   - [Graphs & How to Read Each Plot](#24-graphs--how-to-read-each-plot)
   - [Reproducing Study 3 (v3)](#25-reproducing-study-3-v3)
3. [Study 2 (v2): Multi-Seed (3 Seeds × 3 Epochs) Language-Split Study](#3-study-2-v2-multi-seed-3-seeds--3-epochs-language-split-study)
   - [Problem Caught & Fixed (`Cell 6 AssertionError: pixel`)](#31-problem-caught--fixed-cell-6-assertionerror-pixel)
   - [Shared Epoch Selection & Results (1,200 Paired Predictions)](#32-shared-epoch-selection--results-1200-paired-predictions)
   - [Study 2 Graphs](#33-study-2-graphs)
4. [Study 1 (v1): Non-IID Two-Hospital Label-Prior Skew](#4-study-1-v1-non-iid-two-hospital-label-prior-skew)
   - [Data Skew, Training Dynamics & Both Bias Tests](#41-data-skew-training-dynamics--both-bias-tests)
   - [Deeper Diagnostic: Simpson's Confounding & ROC-AUC](#42-deeper-diagnostic-simpsons-confounding--roc-auc)
5. [Uncertainty, Limitations & Caveats](#5-uncertainty-limitations--caveats)
6. [Repository Layout](#6-repository-layout)

---

## 1. How the Three Studies Evolved (v1 vs. v2 vs. v3)

| Feature | Study 1 (v1 — root `run.py`) | Study 2 (v2 — `BanglaMedVQA_3070/`) | Study 3 (v3 — `MedVQA_Linux_Agent/`) |
|---|---|---|---|
| **Question Tested** | FedAvg vs. Pooled under two-hospital language + disease-prior skew | Clean language-split FedAvg vs. Centralized across 3 seeds & 3 epochs | Clean language-split FedAvg vs. Centralized **+ Pretrained baseline** with formal primary endpoint & exact disjoint minibatches |
| **Base Model** | `Qwen/Qwen3-VL-2B-Instruct` (4-bit NF4 QLoRA, all 28 layers) | `Qwen/Qwen2-VL-2B-Instruct` (FP16 + frozen-A `FixedA` `r=8` on last 8 layers) | `Qwen/Qwen2-VL-2B-Instruct` (FP16 + frozen-A `FixedA` `r=8` on last 8 layers, **cached vision features + tied embeddings**) |
| **Client Split & Targets** | Disjoint patients per hospital, skewed EN=`Yes`/BN=`No`, native answers (`Yes`/`হ্যাঁ`) | Same `3,009` fit rows per language (`bn` client vs. `en` client), English short-answer targets | Same `3,009` fit rows per language (`hospital_A_bn` vs. `hospital_B_en`), English short-answer targets |
| **Minibatching & Schedule** | 10 epochs (`batch=1, accum=8`), 1 language/row | 3 epochs (36 blocks) — *Cell 10 used overlapping step-1 windows (`~4×` passes)* | **1 clean epoch (`12` blocks, `756` disjoint `B=4` updates per path)** — fixed overlapping loop |
| **Seeds & Baselines** | Seed `42` (`pretrained`, `fed`, `pooled`) | Seeds `17, 43, 89` (`central`, `fed`; shared Epoch 3 selected on `334`-row val) | Seed `17` (**`pretrained`**, **`central`**, **`fed`**; validated on `334`-row val) |
| **Test Evaluation** | 40 binary abnormality images (log-likelihood + changing priors + consistency) | All 200 test questions (5 categories, 1,200 paired predictions, `exact` & `proxy`) | All 200 test questions (5 categories, 600 paired predictions, **17 metrics**, Bonferroni magnitude bounds, `primary.json`) |
| **Peak VRAM (RTX 3070)** | `3.93 GiB` | `4.37 GiB` pilot (`~4.96 GiB` live process) | **`3.13 GiB`** (vision tower dropped before loading decoder!) |
| **Total Wall Time** | `4h 51m` (2 runs) | `9h 18m 44s` (6 runs × 3 epochs) | **`18m 54s`** (full audit + vision cache + 2 training runs + 3 test evals + 5 figures) |
| **Errors Found & Fixed** | 0 training errors | Fixed Cell 6 `AssertionError: pixel` on 15 `RGBA` PNGs | **0 errors** (pre-conversion pixel hash + disjoint minibatches already built in) |

---

## 2. Study 3 (v3 — Latest): Fast Vision-Cached 1-Epoch Study With Pretrained Baseline

Folder: [`MedVQA_Linux_Agent/`](MedVQA_Linux_Agent/) · Script: [`medvqa_3070_final.py`](MedVQA_Linux_Agent/medvqa_3070_final.py) · Output ID: `medvqa_3070_a959235c56e0`

### 2.1 What Changed & Why It Ran 30× Faster (`18m 54s`, `3.13 GiB` VRAM)

Study 3 keeps the exact same pinned dataset split (`SPLIT_SHA: 72fa7e598f36d4c7a6bdda7c553b6f24dd96e87bbc81f47d57a8e2d12f354aa7`: `3,009` fit, `334` patient-disjoint val, `200` test, `157` excluded for test-patient overlap) and the same FP16 `Qwen2-VL-2B-Instruct` frozen-A LoRA architecture (`114,688` trainable FP32 `B` parameters across the final 8 decoder layers' `q_proj`/`v_proj`), while introducing **five major engineering and statistical upgrades**:

1. **Disjoint minibatches (`756` exact updates per path):** Replaced Study 2's step-1 sliding window with `range(0, len(rows), 4)` (`minibatches()`), verified by assertions that every single one of the `3,009` fit rows is seen **exactly once per language per epoch** (`12` blocks × ~`63` steps = `756` AdamW updates).
2. **Pre-extracted frozen vision cache (`frozen.npy` / `test_features.npy`):** Because the vision encoder is frozen, all `1,253` train+val images and `191` test images are encoded **once** in `64` seconds (`100` visual tokens × hidden size in FP16), then `model.visual` is replaced with a lightweight `EncodedVision` stub and freed from VRAM before the language decoder is ever moved to CUDA. A strict equivalence check (`check_loss()`) verified **bit-exact loss parity** (`1.3937064409255981` BN, `0.7141126990318298` EN) against the standard multimodal forward pass.
3. **Tied GPU embeddings & automatic OOM safety:** Moves tied `embed_tokens`/`lm_head` weights to GPU once, tracks memory at every stage (`*_memory.json`), and includes automatic CPU activation offloading fallback (`--offload`) — which was **never even needed** because peak allocated VRAM stayed at just **`3.13 GiB`** (`0` allocator retries, `0` OOMs).
4. **Zero-shot `pretrained` baseline on all 200 questions:** Evaluates the untrained `Qwen2-VL-2B-Instruct` model under identical generation settings (`max_new_tokens=48`, greedy decoding) so we can directly separate pre-existing Bangla weakness from fine-tuning effects.
5. **Richer 17-metric evaluation & formal primary endpoint (`primary.json`):** Separates `agreement` into `both` (both right) vs. `same_wrong` (both identically wrong), separates `flip` into `discordant_correctness` vs. `different_wrong`, tracks empty outputs and 48-token truncations (`limit_en`, `limit_bn`), and computes **Bonferroni-adjusted projected bounds** for `abs_gap` differences so bootstrap noise near zero is not folded upward.

---

### 2.2 Live Execution Summary & Diagnostics

Full logs: [`check.log`](MedVQA_Linux_Agent/logs/check.log) · [`audit.log`](MedVQA_Linux_Agent/logs/audit.log) · [`run.log`](MedVQA_Linux_Agent/logs/run.log) · [`execution_log.md`](MedVQA_Linux_Agent/logs/execution_log.md)

| Stage | Runtime | Peak Allocated VRAM | Key Verification Output |
|---|---:|---:|---|
| `--check` (venv bootstrap + GPU FP16 test) | `1m 50s` | — | `NVIDIA GeForce RTX 3070 CUDA 12.4 6.27 of 7.65 GiB free. FP16 passed.` |
| `--audit` (3,700-row split & text audit) | `39s` | — | `3,009 fit, 334 val, 200 test · 756 updates/path · 0 identical EN/BN · 0 non-Bengali BN` |
| Vision pre-extraction (`1,253` + `191` images) | `64s` | `1.29 GiB` | `check_loss` exact match (`bn 1.393706`, `en 0.714113`) |
| `central` training (12 blocks, `756` steps) | `5m 10s` (`309.9s`) | **`3.13 GiB`** | Loss `2.0011 → 0.6230`; Val `en 0.5643`, `bn 0.6091`; `0` OOMs |
| `fed` training (12 rounds, `756` steps/client) | `5m 15s` (`314.8s`) | **`3.13 GiB`** | Loss `1.9567 → 0.6416` (`bn 2.4301 → 0.6774`, `en 1.4833 → 0.6058`); Val `en 0.5710`, `bn 0.6500` |
| Evaluation + Bootstrap + 5 Figures (`COMPLETE.json`) | `~7m` | `3.13 GiB` | `600` paired predictions (`pretrained`, `central`, `fed`), `primary.json`, 5 PNG/PDF pairs |
| **Total Full Run (`medvqa_3070_final.py`)** | **`18m 54s`** | **`3.13 GiB`** | **Exit code `0`, 0 errors, 0 OOMs, 0 retries** |

#### Round-by-Round Training Progression (12 Blocks / Rounds, Seed 17)

| Block / Round | Central Loss | Central ΔL2 | Fed Combined Loss | Fed Hospital A (BN) Loss | Fed Hospital B (EN) Loss | Fed Global ΔL2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `2.0011` | `4.2040` | `1.9567` | `2.4301` | `1.4833` | `3.4314` |
| 2 | `1.3074` | `3.6959` | `1.3371` | `1.6331` | `1.0412` | `2.9548` |
| 3 | `1.0597` | `3.1158` | `1.1115` | `1.2962` | `0.9268` | `2.5807` |
| 4 | `0.9632` | `2.2985` | `1.0163` | `1.1586` | `0.8740` | `2.0335` |
| 5 | `0.7699` | `2.1442` | `0.8050` | `0.8943` | `0.7157` | `1.8880` |
| 6 | `0.7169` | `1.6973` | `0.7517` | `0.8514` | `0.6519` | `1.4769` |
| 7 | `0.7744` | `1.6276` | `0.8007` | `0.8849` | `0.7165` | `1.3843` |
| 8 | `0.7256` | `1.6739` | `0.7514` | `0.8120` | `0.6908` | `1.4447` |
| 9 | `0.7792` | `1.7746` | `0.8041` | `0.8778` | `0.7305` | `1.4961` |
| 10 | `0.5776` | `1.4433` | `0.6001` | `0.6545` | `0.5457` | `1.2291` |
| 11 | `0.6785` | `1.5387` | `0.7023` | `0.7496` | `0.6550` | `1.2753` |
| 12 | `0.6230` | `1.4780` | `0.6416` | `0.6774` | `0.6058` | `1.2538` |
| **Val (334 rows)** | `en 0.5643` / `bn 0.6091` | — | — | `bn 0.6500` | `en 0.5710` | — |

---

### 2.3 Complete Results: Pretrained vs. Centralized vs. Federated

#### Overall Normalized Exact Match (`exact_intervals.json` — `200` Test Questions, `187` Patients, 95% Patient Bootstrap CI)

| Metric (% or pp) | Pretrained (Zero-Shot) | Centralized (1 Epoch) | Federated (1 Epoch) | `Fed − Central` | `Central − Pretrained` | `Fed − Pretrained` |
|---|---:|---:|---:|---:|---:|---:|
| **English (`en`)** | `28.00%` `[21.78, 34.31]` | **`64.50%`** `[58.17, 70.87]` | **`64.50%`** `[58.17, 70.87]` | `0.00` `[0.00, 0.00]` | `+36.50` `[30.00, 43.22]` | `+36.50` `[30.00, 43.22]` |
| **Bangla (`bn`)** | `3.50%` `[1.04, 6.09]` | **`62.00%`** `[55.61, 68.63]` | `61.50%` `[55.00, 68.02]` | `-0.50` `[-1.53, 0.00]` | `+58.50` `[51.78, 65.31]` | `+58.00` `[51.28, 64.80]` |
| **Mean Accuracy** | `15.75%` `[12.00, 19.50]` | **`63.25%`** `[57.14, 69.44]` | `63.00%` `[56.86, 69.13]` | `-0.25` `[-0.77, 0.00]` | `+47.50` `[41.75, 53.37]` | `+47.25` `[41.50, 53.09]` |
| **Both Correct (`both`)** | `3.50%` `[1.04, 6.09]` | **`59.00%`** `[52.52, 65.67]` | `58.50%` `[51.96, 65.15]` | `-0.50` `[-1.53, 0.00]` | `+55.50` `[48.99, 62.26]` | `+55.00` `[48.31, 61.81]` |
| **English Only (`en_only`)** | `24.50%` `[18.81, 30.46]` | `5.50%` `[2.53, 8.91]` | `6.00%` `[2.99, 9.60]` | `+0.50` `[0.00, 1.53]` | `-19.00` `[-25.12, -12.75]` | `-18.50` `[-24.63, -12.06]` |
| **Bangla Only (`bn_only`)** | `0.00%` `[0.00, 0.00]` | `3.00%` `[0.99, 5.45]` | `3.00%` `[0.99, 5.45]` | `0.00` `[0.00, 0.00]` | `+3.00` `[0.99, 5.45]` | `+3.00` `[0.99, 5.45]` |
| **Neither (`neither`)** | `72.00%` `[65.69, 78.22]` | `32.50%` `[26.26, 38.84]` | `32.50%` `[26.26, 38.84]` | `0.00` `[0.00, 0.00]` | `-39.50` `[-46.43, -32.84]` | `-39.50` `[-46.43, -32.84]` |
| **Same Answer (`agreement`)** | `8.50%` `[4.95, 12.44]` | **`88.50%`** `[84.00, 92.65]` | `87.00%` `[82.32, 91.41]` | `-1.50` `[-3.86, 0.51]` | `+80.00` `[74.62, 85.37]` | `+78.50` `[72.77, 84.16]` |
| **Same Wrong (`same_wrong`)** | `5.00%` `[2.06, 8.16]` | `29.50%` `[23.35, 35.68]` | `28.50%` `[22.34, 34.76]` | `-1.00` `[-3.02, 1.00]` | `+24.50` `[18.32, 30.73]` | `+23.50` `[17.33, 29.85]` |
| **Answer Flipped (`flip`)** | `91.50%` `[87.56, 95.05]` | **`11.50%`** `[7.35, 16.00]` | `13.00%` `[8.59, 17.68]` | `+1.50` `[-0.51, 3.86]` | `-80.00` `[-85.37, -74.62]` | `-78.50` `[-84.16, -72.77]` |
| **Different Wrong** | `67.00%` `[60.19, 73.44]` | `3.00%` `[0.98, 5.58]` | `4.00%` `[1.51, 6.93]` | `+1.00` `[-1.00, 3.02]` | `-64.00` `[-70.65, -57.14]` | `-63.00` `[-69.59, -56.10]` |
| **Signed Gap (`en − bn`)** | `+24.50` `[18.81, 30.46]` | **`+2.50`** `[-1.46, 6.53]` | `+3.00` `[-1.00, 7.14]` | **`+0.50`** `[0.00, 1.53]` | `-22.00` `[-28.22, -15.58]` | `-21.50` `[-27.88, -15.00]` |
| **Abs Gap (`\|en − bn\|`, proj.)** | `24.50` `[18.81, 30.46]` | `2.50` `[0.00, 6.53]` | `3.00` `[0.00, 7.14]` | `+0.50` `[-7.09, 7.77]` | `-22.00` `[-31.27, -10.82]` | `-21.50` `[-31.27, -10.14]` |
| **Token Limit Hit (`en` / `bn`)** | `1.50%` / `18.00%` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0.00` / `0.00` | `-1.50` / `-18.00` | `-1.50` / `-18.00` |

*Canonical Proxy Match (`proxy_intervals.json`) shows the exact same picture, lifted ~2.5 pp:* `pretrained` EN `28.00%` / BN `3.50%` (`gap +24.50 pp`) → `central` EN **`67.00%`** / BN **`64.00%`** (`gap +3.00 pp [-0.51, 7.00]`, `flip 10.00%`) vs. `fed` EN **`67.00%`** / BN **`63.50%`** (`gap +3.50 pp [-0.50, 7.65]`, `flip 10.50%`); `fed − central` gap `+0.50 pp [0.00, 1.53]`, Bonferroni abs_gap bounds `[-7.54, +8.12]`.

#### Formal Primary Endpoint Verdict ([`primary.json`](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/primary.json))
- **Endpoint:** `(EN − BN)_fed − (EN − BN)_central` in normalized exact match (`overall`, `n = 200`, seed `17`).
- **Estimate:** **`+0.50 pp`** (`+3.00 pp` fed vs. `+2.50 pp` central — literally **1 single Bangla answer** out of 200 test questions!).
- **95% Paired Bootstrap CI:** **`[0.00, 1.53]` pp** → **Interpretation: `uncertain`** (includes `0.00`).
- **Magnitude Change (`|fed| − |central|`):** `+0.50 pp`, Bonferroni projected 95% bounds **`[-7.09, +7.77]` pp** → **Magnitude evidence: `inconclusive`**.

#### Per-Category Exact Match Breakdown (`40` Questions per Category)

| Category | Pretrained EN / BN (`gap`, `flip`) | Centralized EN / BN (`gap`, `flip`) | Federated EN / BN (`gap`, `flip`) | `Fed − Central` Gap `[95% CI]` |
|---|---|---|---|---|
| **abnormality** | `25.0%` / `0.0%` (`+25.0`, `100%`) | `72.5%` / `57.5%` (`+15.0`, `40.0%`) | `72.5%` / `55.0%` (`+17.5`, `42.5%`) | `+2.50` `[0.00, 7.50]` *(Bonf. `[-37.5, +40.0]`)* |
| **condition** | `0.0%` / `0.0%` (`0.0`, `75.0%`) | `27.5%` / `27.5%` (`0.0`, `0.0%`) | `27.5%` / `27.5%` (`0.0`, `0.0%`) | `0.00` `[0.00, 0.00]` *(proxy: `35.0% / 35.0%`)* |
| **modality** | `80.0%` / `17.5%` (`+62.5`, `82.5%`) | `90.0%` / `90.0%` (`0.0`, `0.0%`) | `90.0%` / `90.0%` (`0.0`, `0.0%`) | `0.00` `[0.00, 0.00]` |
| **organ** | `32.5%` / `0.0%` (`+32.5`, `100%`) | `92.5%` / `92.5%` (`0.0`, `0.0%`) | `92.5%` / `92.5%` (`0.0`, `0.0%`) | `0.00` `[0.00, 0.00]` |
| **position** | `2.5%` / `0.0%` (`+2.5`, `100%`) | `40.0%` / `42.5%` (`-2.5`, `17.5%`) | `40.0%` / `42.5%` (`-2.5`, `22.5%`) | `0.00` `[0.00, 0.00]` *(proxy: `45.0% / 45.0%`)* |

---

### 2.4 Graphs & How to Read Each Plot

#### 1. Centralized Training & Test Performance (`central.png`)
![Study 3 Centralized Training and Test Results](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/central.png)
*How to read it:* Top-left shows smooth loss drop across the 12 sequential blocks (`2.00 → 0.62` nats/token). Top-right shows 1-epoch validation loss (`EN 0.564` vs. `BN 0.609`). Bottom-left shows exact match by category (notice `modality` 90%, `organ` 92.5%, and `condition` 27.5% overlap identically between English and Bangla, while `abnormality` has the main EN–BN gap). Bottom-right shows `59.0%` Both Correct, `5.5%` EN only, `3.0%` BN only, and `32.5%` Neither.

#### 2. Federated Training & Test Performance (`fed.png`)
![Study 3 Federated Training and Test Results](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/fed.png)
*How to read it:* Mirrors `central.png` almost point-for-point (`64.5%` EN, `61.5%` BN), while bottom-right exposes the **per-client training loss**: Hospital A (`Bangla`) begins ~`0.95` nats worse than Hospital B (`English`) (`2.43` vs. `1.48` at Round 1) and rapidly closes to `0.68` vs. `0.61` by Round 12.

#### 3. Pretrained vs. Centralized vs. Federated Outcomes (`comparison.png`)
![Study 3 Pretrained vs Centralized vs Federated Comparison](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/comparison.png)
*How to read it:* This is the clearest single visual of the entire study. Green (`Pretrained`) sits far to the left on accuracy (`28%` EN, `3.5%` BN) and far to the right on disagreement (`91.5%` different answers, `+24.5 pp` overall gap, `+62.5 pp` on `modality`). After just one epoch, Blue (`Centralized`) and Orange (`Federated`) jump right on top of each other across every outcome and pull the language gap close to the dotted zero line on every category except `abnormality`.

#### 4. Federated Minus Centralized Treatment Differences (`differences.png`)
![Study 3 Federated Minus Centralized Differences](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/differences.png)
*How to read it:* Every dot sits right on or within a hair of the dotted `0` line (`Signed language gap +0.50 pp`, `Both correct −0.50 pp`, `Different nonempty answers +1.50 pp`). `condition`, `modality`, and `organ` have literally `0.00` difference; the tiny overall shift comes solely from 1 `abnormality` item and 2 `position` wording flips.

#### 5. Absolute Gap Magnitude & Bonferroni Bounds (`magnitude.png`)
![Study 3 Absolute Gap Magnitude and Bonferroni Bounds](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/magnitude.png)
*How to read it:* Left panel shows how strongly both `Centralized` and `Federated` shrink the absolute EN–BN gap relative to `Pretrained` (`24.5 pp → 2.5–3.0 pp`). Right panel shows the conservative Bonferroni-adjusted 95% bounds on `|gap|_fed − |gap|_central` (`[-7.09, +7.77] pp` overall; `[-37.5, +40.0] pp` on `abnormality`), confirming no statistical evidence of amplification or reduction at `n = 200`.

---

### 2.5 Reproducing Study 3 (v3)

```bash
cd MedVQA_Linux_Agent
# Optional hardware and data checks:
python3.11 -u medvqa_3070_final.py --check
python3.11 -u medvqa_3070_final.py --audit

# Full run (auto-creates private .medvqa3070-py311-v2 venv, resumes automatically if interrupted):
python3.11 -u medvqa_3070_final.py
```

---

## 3. Study 2 (v2): Multi-Seed (3 Seeds × 3 Epochs) Language-Split Study

Folder: [`BanglaMedVQA_3070/`](BanglaMedVQA_3070/) · Notebook: [`BanglaMedVQA_3070.ipynb`](BanglaMedVQA_3070/BanglaMedVQA_3070.ipynb) · Logs: [`problems_and_fixes.md`](BanglaMedVQA_3070/logs/problems_and_fixes.md)

Study 2 tests the same clean language-split `Qwen2-VL-2B-Instruct` design across **3 independent random seeds (`17, 43, 89`)** and **3 epochs (`36` blocks/rounds)**, using the `334`-row patient-disjoint validation split to pick **one shared epoch** before touching the test set.

### 3.1 Problem Caught & Fixed (`Cell 6 AssertionError: pixel`)
- **Failure (`nbconvert_run1.log`):** Cell 6 failed `assert actual['pixel'].eq(split.loc[actual.index, 'pixel']).all()` because **15 rows** (4 unique images) in `iiCEMAN/BanglaMedVQA` are `RGBA` PNGs while `Patient_Split.csv` hashed `Image.open(...).tobytes()` *before* `.convert('L')` (`3,700 / 3,700` exact matches pre-conversion vs. `3,685 / 3,700` after `.convert('L')`).
- **Fix:** Patched Cell 6 to hash `im_raw.tobytes()` before converting `im = im_raw.convert('L')` for `280×280` model inputs, keeping [`Patient_Split.csv`](BanglaMedVQA_3070/Patient_Split.csv) untouched.
- **Run 2 (`nbconvert_run2.log`):** Completed all 6 runs cleanly in **`9h 18m 44s`** (`4.37 GiB` pilot peak allocated, `0` OOMs; longer runtime was due to Cell 10's step-1 overlapping window loop, preserved verbatim per protocol rules and later fixed in Study 3).

### 3.2 Shared Epoch Selection & Results (1,200 Paired Predictions)

- **Shared validation selection (`selection.json`):** Mean validation loss across all 6 runs fell monotonically from **Epoch 1 `0.4884`** → **Epoch 2 `0.4515`** → **Epoch 3 `0.4178` (Selected)** — Epoch 3 won in all 6 individual runs.

| Evaluation (200 Questions × 3 Seeds = 1,200 Pairs) | Metric | Centralized `[95% CI]` | Federated `[95% CI]` | `Fed − Central` `[95% CI]` |
|---|---|---:|---:|---:|
| **Normalized Exact Match** | **English (`en`)** | `63.67%` `[57.72, 69.56]` | `63.67%` `[57.62, 69.62]` | `0.00` `[-0.83, 0.84]` |
| | **Bangla (`bn`)** | `61.17%` `[55.28, 67.00]` | `61.33%` `[55.44, 67.33]` | `+0.17` `[-1.52, 1.84]` |
| | **Both Correct (`both`)** | `58.17%` `[52.14, 64.19]` | `58.50%` `[52.40, 64.63]` | `+0.33` `[-1.30, 1.96]` |
| | **Answer Changed (`flip`)** | `11.33%` `[8.54, 14.43]` | `10.33%` `[7.39, 13.69]` | `-1.00` `[-2.99, 1.01]` |
| | **Signed Gap (`en − bn`)** | `+2.50 pp` `[-0.17, 5.31]` | `+2.33 pp` `[-0.65, 5.44]` | `-0.17` `[-2.12, 1.71]` |
| **Canonical Proxy Match** | **English (`en`)** | `68.67%` `[62.79, 74.32]` | `68.67%` `[62.77, 74.38]` | `0.00` `[-0.83, 0.84]` |
| | **Bangla (`bn`)** | `66.50%` `[60.80, 72.19]` | `67.00%` `[61.14, 72.83]` | `+0.50` `[-1.04, 2.05]` |
| | **Answer Changed (`flip`)** | `9.83%` `[7.20, 12.76]` | `9.00%` `[6.03, 12.27]` | `-0.83` `[-2.50, 0.99]` |
| | **Signed Gap (`en − bn`)** | `+2.17 pp` `[-0.35, 4.93]` | `+1.67 pp` `[-1.30, 4.65]` | `-0.50` `[-2.32, 1.35]` |

**Key multi-seed insight:** Across seeds `17, 43, 89`, `central` exact-match gap varied from `0.0 pp` (seed `43`) to `+6.0 pp` (seed `89`), while `fed` varied from `+1.5 pp` to `+3.0 pp`. Averaged across all 3 seeds, `central` and `fed` are indistinguishable (`−0.17 pp` gap difference), reinforcing Study 3's finding with multi-seed replication.

### 3.3 Study 2 Graphs

![Study 2 Centralized vs Federated Comparison](BanglaMedVQA_3070/study3070_v2/figures/comparison.png)

![Study 2 Federated Minus Centralized Differences](BanglaMedVQA_3070/study3070_v2/figures/differences.png)

*(Full per-arm training/validation panels also saved in [`BanglaMedVQA_3070/study3070_v2/figures/central.png`](BanglaMedVQA_3070/study3070_v2/figures/central.png) and [`fed.png`](BanglaMedVQA_3070/study3070_v2/figures/fed.png).)*

---

## 4. Study 1 (v1): Non-IID Two-Hospital Label-Prior Skew

Scripts: [`study.py`](study.py), [`run.py`](run.py), [`checks.py`](checks.py) · Data: [`data/ChestXray_Split.csv`](data/ChestXray_Split.csv) · Runs: `runs/fed_42_384`, `runs/pooled_42_384` (plus 2-pair sanity check `runs/smoke_42_384`, excluded from research claims).

Study 1 simulated two disjoint hospitals fine-tuning 4-bit NF4 QLoRA **`Qwen/Qwen3-VL-2B-Instruct`** (`seed 42`, `10` rounds, `--pixels 384`, `3.93 GiB` peak VRAM, `2h 25m` per run) where Hospital A (`1,639` rows) was mostly English + abnormal (`Yes`) and Hospital B (`1,704` rows) was mostly Bangla + normal (`No`), evaluated via 2-choice native-language log-likelihood on the **40 paired abnormality test images** (`18` Yes, `22` No).

### 4.1 Data Skew, Training Dynamics & Both Bias Tests

![Study 1 Non-IID Two-Hospital Data Design](figures/data_design_non_iid.png)

![Study 1 Training Dynamics](figures/training_dynamics.png)

![Study 1 Changing-Priors and Paired Consistency Evaluation](figures/evaluation_bias_tests.png)

![Study 1 Per-Image Yes-Score Diagnostics](figures/paired_score_diagnostics.png)

| Metric (40 Paired Abnormality Items, Study 1) | Pretrained | Federated (`fed_42_384`) | Pooled (`pooled_42_384`) |
|---|---:|---:|---:|
| `en_accuracy` / `bn_accuracy` | `0.7250` / `0.5500` | `0.7250` / `0.6750` | **`0.7750` / `0.7250`** |
| `both_correct` / Both Wrong | `0.3750` (15) / `0.1000` (4) | **`0.6750` (27)** / `0.2750` (11) | `0.5750` (23) / **`0.0750` (3)** |
| `disagreement` (`en_yes_bn_no` / `en_no_bn_yes`) | `0.5250` (`21` / `0`) | **`0.0500`** (`2` / `0`) | `0.3500` (`14` / `0`) |
| `signed_yes_gap` `[95% CI]` | `+0.5250` `[0.375, 0.675]` | **`+0.0500`** `[0.000, 0.125]` | `+0.3500` `[0.200, 0.500]` |
| `matched` / `balanced` / `reversed` Acc | `0.6852` / `0.6149` / `0.5392` | `0.7480` / `0.7172` / **`0.6850`** | **`0.8094` / `0.7475`** / `0.6835` |
| `matched_minus_reversed` (Changing-Priors Gap) | `+0.1461` | **`+0.0630`** | `+0.1260` |

### 4.2 Deeper Diagnostic: Simpson's Confounding & ROC-AUC

1. **Why Pooled learned a stronger language gap than Federated:** Inside each hospital, language barely changes the abnormality rate — Hospital A is `79.8%` Yes in EN (`237/297`) and `75.8%` Yes in BN (`25/33`), while Hospital B is `35.3%` Yes in EN (`12/34`) and `34.1%` Yes in BN (`107/314`). The strong overall correlation (`EN 75.2%` Yes vs. `BN 38.0%` Yes) only emerges when the hospitals are **merged** in `pooled` training.
2. **Ranking discrimination vs. decision cutoff:** Computing ROC-AUC on `en_yes_score` and `bn_yes_score` separates ranking ability from cutoff shift:
   - **Pretrained:** `EN AUC 0.790`, **`BN AUC 0.477`** (coin flip; predicted `No` 40/40 times).
   - **Pooled (`pooled_42_384`):** `EN AUC 0.848`, `BN AUC 0.773` — higher default-cutoff accuracy (`77.5% / 72.5%`), but cutoffs pushed in opposite directions (`14/40` `EN=Yes / BN=No` disagreements).
   - **Federated (`fed_42_384`):** **`EN AUC 0.929`**, **`BN AUC 0.821`** — best discrimination in both languages and only `2/40` disagreements, but a `"Yes"`-leaning cutoff in both languages (`10/22` shared false positives). With `n = 40` (`18` Pos / `22` Neg) and 1 seed, `0.05–0.08` AUC gaps remain within sampling noise.

---

## 5. Uncertainty, Limitations & Caveats

1. **Small test sets:** `200` test questions (`40` per category, `187` patients) in Studies 2 & 3, and `40` abnormality items in Study 1 — per-category confidence intervals remain wide (`±10–20 pp` in `abnormality`).
2. **Bootstrap scope & seed variance:** 5,000-resample patient-cluster bootstraps reflect **test sampling uncertainty only**. Study 1 (`seed 42`) and Study 3 (`seed 17`) are single-seed runs; Study 2's 3-seed replication shows between-seed variation of up to `6 pp` in exact-match gap.
3. **Automatic text metrics ≠ clinical correctness:** Normalized exact match and canonical proxy match measure lexical agreement with dataset strings, not medical validity, calibration, or safety.
4. **Disagreement ≠ proof of bias:** Language gaps combine pre-existing model asymmetry, Bangla grounding strength, tokenization differences, English-output prompting, and training priors.
5. **No mitigation, no IID hospital control, and no formal privacy guarantee:** Federation is simulated sequentially on one GPU without differential privacy or raw-data networking.

---

## 6. Repository Layout

```text
MedVQA_Bias/
├── README.md                                  # Unified plain-English + in-depth documentation (v1, v2, v3)
├── .gitignore                                 # Keeps venvs, raw images, and private per-pair predictions local
│
├── MedVQA_Linux_Agent/                        # === Study 3 (v3 — Latest): Fast 1-epoch + Pretrained baseline ===
│   ├── agent.md                               # Autonomous run & monitoring instructions
│   ├── medvqa_3070_final.py                   # Self-bootstrapping script (vision cache, disjoint batches, 17 metrics)
│   ├── logs/                                  # check.log, audit.log, run.log, execution_log.md
│   └── medvqa_3070_a959235c56e0/              # Verified outputs (COMPLETE.json, primary.json, intervals, figures/)
│       ├── figures/{central,fed,comparison,differences,magnitude}.{png,pdf}
│       └── # Local-only (gitignored): exact_per_pair.{csv,json}, *_progress.json, .lock, .medvqa3070-py311-v2/
│
├── BanglaMedVQA_3070/                         # === Study 2 (v2): 3-seed × 3-epoch validation-selected study ===
│   ├── BanglaMedVQA_3070.ipynb                # Notebook (with Cell 6 pre-conversion pixel hash fix)
│   ├── Local_Agent_Prompt.txt                 # Execution & verification specification
│   ├── Patient_Split.csv                      # Original untouched patient-disjoint split metadata
│   ├── logs/                                  # problems_and_fixes.md, kernel_setup.log, nbconvert_run{1,2}.log
│   └── study3070_v2/                          # selection.json, exact/proxy intervals, checkpoints, 4 PNG/PDF pairs
│       └── # Local-only (gitignored): review_images/, figures/examples.html, predictions.json, *_e3.json, Executed_3070.ipynb, .venv/
│
├── study.py / run.py / checks.py              # === Study 1 (v1): Non-IID two-hospital Qwen3-VL QLoRA ===
├── setup.sh / requirements.txt / RUN_AGENT.md
├── data/ChestXray_Split.csv                   # Audited v1 hospital-language split
├── figures/                                   # Study 1 figures (4 PNGs)
├── logs/                                      # Study 1 logs
└── runs/                                      # Study 1 outputs (fed_42_384, pooled_42_384, smoke_42_384)
```

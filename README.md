# MedVQA_Bias

**Does federated learning widen or shrink the accuracy gap between English and Bangla medical questions on chest X-rays — and *how* do Bangla and English hospital updates actually interact when averaged?**

This repository documents **four progressive, fully reproducible single-GPU studies** on the pinned **`iiCEMAN/BanglaMedVQA`** chest X-ray dataset (commit `b8302b2cedb9efd322529465ddb007ba482edaf1`), all executed end-to-end on one **NVIDIA GeForce RTX 3070 (8 GB)**.

---

## Plain-English Summary (Start Here)

Imagine asking a medical Vision-Language Model (VLM) the **exact same question about the exact same chest X-ray** twice — once in **English** and once in **Bangla**. A fair model should give the same answer in both languages. In real healthcare deployments, hospitals often cannot pool patient images centrally and instead use **Federated Learning (FedAvg)**: each hospital trains locally on its own language/data and shares only its parameter updates, which are averaged into one global model.

Across **four progressively deeper experiments**, here is what we found:

1. **Before fine-tuning, the base models barely understand Bangla medical prompts.**
   - Zero-shot `Qwen2-VL-2B-Instruct` on all 200 test questions (Studies 3 & 4) gets **28.0%** normalized exact match in English vs. just **3.5%** in Bangla (**`+24.5 pp`** gap). It gives **different answers on 91.5%** of image pairs, and **18.0%** of Bangla responses ramble until hitting the 48-token limit.
   - Zero-shot `Qwen3-VL-2B-Instruct` on 40 binary abnormality X-rays (Study 1) predicted `"No"` on **40 out of 40** Bangla prompts (`0%` sensitivity, ROC-AUC `0.477` — coin flip).
2. **One clean pass of Federated Learning slashes the English–Bangla gap dramatically.**
   - In **Study 4** (`r=16, alpha=32` FFA-LoRA, 12 FedAvg rounds, `1h 46m 06s`, `3.137 GiB` peak PyTorch VRAM), final FedAvg lifts test exact match from **`28.0% / 3.5%`** to **`63.5% / 60.0%`** (EN / BN) — cutting the language gap by **`−21.0 pp`** (down to **`+3.50 pp [-0.50, 7.58]`**) and slashing cross-lingual answer flips from **`91.5%` down to `13.0%`** (agreement jumps from `8.5%` to **`87.0%`**).
   - Under limited synonym matching, FedAvg reaches **`66.5%` EN / `63.5%` BN** (`+3.00 pp` gap, `89.0%` agreement).
3. **Study 4 looks *inside* every FedAvg round — revealing how cross-lingual transfer, dilution, and partner updates actually compete.**
   - Every round we compare the full local updates (`A` = Bangla hospital, `B` = English hospital) against a **half-weight control** (`Incoming + 0.5 × Own Update`) and **FedAvg** (`Incoming + 0.5 × Own + 0.5 × Partner`). This cleanly splits the cost/benefit of averaging into two exact pieces:
     $$\text{FedAvg} - \text{Own Local} \;=\; \underbrace{(\text{Half Own} - \text{Full Own})}_{\text{Dilution}} \;+\; \underbrace{(\text{FedAvg} - \text{Half Own})}_{\text{Partner Contribution}}$$
   - **Cross-lingual transfer is strongly asymmetric in accuracy, yet positive in both directions in token loss:**
     - Averaged across all 12 validation rounds (`334` pairs), training only on **English** raises **Bangla** accuracy by **`+1.45 pp [0.46, 2.47]`** per round (`+6.89 pp` in Round 1) and cuts Bangla NLL loss by **`+0.1126 nats/token`**. Training only on **Bangla** barely moves **English** accuracy (**`+0.10 pp [-0.54, 0.76]`**, though `+4.79 pp` in Round 1), yet still cuts English NLL loss by **`+0.0709 nats/token`**.
   - **Accuracy (pp) and Loss (nats/token) tell two complementary stories about Dilution vs. Partner Contribution:**
     - In **discrete exact-match accuracy (pp)**, the English partner's boost to Bangla (**`+1.55 pp`**) slightly outweighs halving Bangla's own update (**`−1.07 pp`**), so FedAvg slightly beats local Bangla on average (**`+0.47 pp [-0.81, 1.70]`**). For English, halving English's own update (**`−2.69 pp`**) outweighs Bangla's partner boost (**`+0.62 pp`**), leaving FedAvg below local English by **`−2.07 pp [-3.13, -1.02]`** per round (though by Round 12 both languages sit slightly positive: `+0.60 pp` BN, `+0.90 pp` EN).
     - In **continuous token loss (nats/token)**, halving a client's own update costs roughly **2×** what the partner restores in **both** languages (`BN: −0.0863 dilution + 0.0408 partner = −0.0455 nats/token`; `EN: −0.0465 dilution + 0.0230 partner = −0.0235 nats/token`).
   - **Client updates are consistently aligned, never opposing:** Update cosine similarity stayed **positive in all 12 rounds** (`0.246` to `0.371`), cancellation stayed low (`0.171` to `0.211`), and retention of locally correct answers climbed to **`100.0%` (Bangla)** and **`98.0%` (English)** by Round 12.
4. **Across earlier studies, Federated vs. Centralized depends on whether hospitals have opposite disease priors.**
   - **Without label-prior confounding (Studies 2 & 3):** Federated and Centralized behave nearly identically — `Fed − Central` gap difference is **`+0.50 pp`** (1 question of 200) in Study 3 and **`−0.17 pp`** across 3 seeds (1,200 pairs) in Study 2.
   - **With opposite hospital disease priors (Study 1):** Merging an EN-heavy/`Yes`-heavy hospital with a BN-heavy/`No`-heavy hospital in `pooled` training created a strong language-answer shortcut (`35%` disagreement), whereas `fed` kept sites separate (`5%` disagreement, highest ROC-AUC `0.929` EN / `0.821` BN) at the cost of a `"Yes"`-leaning cutoff (`10/22` shared false positives).

> **Important Scientific Disclaimers**
> - **Shared images and shared English answer targets limit causal claims about language transfer.** Because Hospitals A and B train on the same chest X-rays and the same English answer strings, cross-lingual gains combine shared visual/answer-format learning with any language-specific adaptation; these experiments do not causally isolate linguistic knowledge.
> - **Exact match and limited synonym matching do NOT establish clinical accuracy.** Both score wording agreement against one English reference string, and high cross-lingual agreement includes *same wrong* answers (`29.5%` overall, `72.5%` in `condition`).
> - **Uncertainty & correlation scope:** All 95% patient-cluster bootstrap intervals (5,000 draws) are pointwise and **conditional on each single training run** (Studies 1, 3, and 4 use one seed and do not capture between-seed variance; Study 2 tests 3 seeds). Round-level Pearson correlations in Study 4 are **descriptive only** across 12 dependent rounds.
> - **Privacy & artifact hygiene:** Simulated on one GPU with no differential privacy claim. Raw X-ray images, patient identifiers, per-pair predictions (including Study 4's 61-page `Detailed_results.pdf`, `*.state.gz`, `validation/`), and Study 4 checkpoints (`fed.pt`) are excluded via [`.gitignore`](.gitignore) and kept local-only. No CSV/JSON exports were created for Study 4.

---

## Table of Contents
1. [How the Four Studies Evolved (v1 → v2 → v3 → v4)](#1-how-the-four-studies-evolved-v1--v2--v3--v4)
2. [Study 4 (v4 — Latest): Mechanistic FedAvg, Cross-Lingual Transfer & Dilution Decomposition](#2-study-4-v4--latest-mechanistic-fedavg-cross-lingual-transfer--dilution-decomposition)
   - [2.1 Plain-English Guide: What New Questions Does Study 4 Answer?](#21-plain-english-guide-what-new-questions-does-study-4-answer)
   - [2.2 Execution Summary, Runtime & Hardware Diagnostics](#22-execution-summary-runtime--hardware-diagnostics)
   - [2.3 Final Test Results: Pretrained vs. Final FedAvg (200 Pairs, 187 Patients)](#23-final-test-results-pretrained-vs-final-fedavg-200-pairs-187-patients)
   - [2.4 Mechanistic Core: Transfer, Dilution vs. Partner Contribution (Accuracy pp vs. Loss nats/token)](#24-mechanistic-core-transfer-dilution-vs-partner-contribution-accuracy-pp-vs-loss-natstoken)
   - [2.5 Round-by-Round Training, Alignment, Cancellation, Retention & Descriptive Correlations](#25-round-by-round-training-alignment-cancellation-retention--descriptive-correlations)
   - [2.6 All 10 Study 4 Figures & Tables (With Plain-English Explanations)](#26-all-10-study-4-figures--tables-with-plain-english-explanations)
   - [2.7 Reproducing & Verifying Study 4 (v4)](#27-reproducing--verifying-study-4-v4)
3. [Study 3 (v3): Fast Vision-Cached 1-Epoch Study With Centralized & Pretrained Baselines](#3-study-3-v3-fast-vision-cached-1-epoch-study-with-centralized--pretrained-baselines)
4. [Study 2 (v2): Multi-Seed (3 Seeds × 3 Epochs) Language-Split Study](#4-study-2-v2-multi-seed-3-seeds--3-epochs-language-split-study)
5. [Study 1 (v1): Non-IID Two-Hospital Label-Prior Skew](#5-study-1-v1-non-iid-two-hospital-label-prior-skew)
6. [Uncertainty, Limitations & Caveats](#6-uncertainty-limitations--caveats)
7. [Repository Layout](#7-repository-layout)

---

## 1. How the Four Studies Evolved (v1 → v2 → v3 → v4)

| Feature | Study 1 (v1 — root `run.py`) | Study 2 (v2 — `BanglaMedVQA_3070/`) | Study 3 (v3 — `MedVQA_Linux_Agent/`) | Study 4 (v4 — `MedVQA_3070_Linux_31/`) |
|---|---|---|---|---|
| **Core Question** | FedAvg vs. Pooled under two-hospital language + disease-prior skew | Clean language-split FedAvg vs. Centralized across 3 seeds & 3 epochs | Clean language-split FedAvg vs. Centralized + Pretrained baseline & primary endpoint | **Inside FedAvg:** How much do Bangla & English updates transfer, dilute, align, cancel, and retain each round? |
| **Base Model & Adapter** | `Qwen3-VL-2B-Instruct` (4-bit NF4 QLoRA, all 28 layers) | `Qwen2-VL-2B-Instruct` (FP16 + frozen-A `r=8`, last 8 layers) | `Qwen2-VL-2B-Instruct` (FP16 + frozen-A `r=8`, `114,688` params, cached vision) | **`Qwen2-VL-2B-Instruct` (FP16 + FFA-LoRA `r=16, alpha=32, scale=2`, `229,376` FP32 `B` params, cached vision)** |
| **Arms / Checkpoints** | `pretrained`, `fed`, `pooled` | `central`, `fed` (3 seeds × 3 epochs; shared Epoch 3 selected) | `pretrained`, `central`, `fed` (1 epoch, seed `17`) | **FedAvg only (12 rounds, seed `17`)**, evaluating **5 models/round** on val (`Incoming`, `A local`, `B local`, `Half own`, `Global`) + `pretrained` vs. final `FedAvg` on test |
| **Data & Schedule** | Disjoint skewed hospitals (`EN≈Yes`, `BN≈No`), 10 epochs, native targets | Same `3,009` fit rows/client, English targets, 3 epochs *(step-1 sliding window)* | Same `3,009` fit rows/client, English targets, **12 disjoint blocks (`756` steps/path)** | Same audited split (`3,009` fit / `334` val / `200` test), **12 rounds (`63` steps/client/round = `756` total)**, AdamW restarted per client & round (`lr=5e-4, B=4`) |
| **Metrics Tracked** | 40 binary abnormality pairs (LL + changing priors + ROC-AUC) | 200 test pairs × 3 seeds (`1,200` pairs), `exact` & `proxy` | 200 test pairs (`600` pairs), 17 test metrics, Bonferroni bounds | **200 test pairs + 334 val pairs × 12 rounds:** accuracy (pp) AND token NLL loss (nats/token), directional transfer, dilution, partner gain, retention, cosine, cancellation |
| **Peak VRAM (RTX 3070)** | `3.93 GiB` | `4.37 GiB` pilot (`~4.96 GiB` live) | `3.13 GiB` | **`3.137 GiB`** (`Peak allocated by PyTorch in final worker`, `0` OOMs, `Offload: No`) |
| **Total Wall Time** | `4h 51m` (2 runs) | `9h 18m 44s` (6 runs × 3 epochs) | `18m 54s` | **`1h 46m 06s`** (includes 5-checkpoint full generation + NLL validation every round!) |
| **Outputs & Errors** | 4 PNGs, JSONs · `0` training errors | 4 PNG/PDF pairs · fixed Cell 6 `RGBA` hash bug | 5 PNG/PDF pairs, JSONs · `0` errors | **10 300-DPI PNGs + 10 vector PDFs + 61-page local `Detailed_results.pdf` (no CSV/JSON) · `0` errors** |

---

## 2. Study 4 (v4 — Latest): Mechanistic FedAvg, Cross-Lingual Transfer & Dilution Decomposition

Folder: [`MedVQA_3070_Linux_31/`](MedVQA_3070_Linux_31/) · Script: [`medvqa_3070_final.py`](MedVQA_3070_Linux_31/medvqa_3070_final.py) (`sha256: 6f1286ea74c0f10d91bc57890680043987c3912457d93044180c3cd8d860c173`) · Output Folder: `medvqa_3070_6f1286ea74c0/`

### 2.1 Plain-English Guide: What New Questions Does Study 4 Answer?

Studies 2 and 3 established *what* happens at the end of clean language-split FedAvg: Bangla catches up almost completely to English. **Study 4 opens the black box to measure *how* that happens in every single round.**

In each of the 12 rounds, both hospitals start from the exact same global adapter (`Incoming`):
- **Hospital A** trains locally for 63 steps (`B=4`, `~251` questions) on **Bangla** questions with English answers, producing update $\Delta_A$.
- **Hospital B** trains locally for 63 steps on the exact same chest X-rays with **English** questions and English answers, producing update $\Delta_B$.
- **Equal-weight FedAvg** merges them as $\text{Global} = \text{Incoming} + 0.5\,\Delta_A + 0.5\,\Delta_B$.

Normally, if you only compare `Global` to `Local A`, two completely different things happened at once:
1. **Dilution:** You cut Hospital A's own update in half (`Incoming + 0.5 Δ_A` instead of `Incoming + 1.0 Δ_A`).
2. **Partner Contribution:** You added half of Hospital B's update (`+ 0.5 Δ_B`) on top of that halved update.

By explicitly evaluating the **`Half own control` (`Incoming + 0.5 Δ_own`)** on all `334` validation pairs (both **greedy normalized exact-match accuracy in pp** and **teacher-forced answer NLL loss in nats/token**) in every round, Study 4 measures five exact mechanistic quantities:
- **Own Learning:** `Own local − Incoming` (how much a hospital learns for its own language).
- **Directional Cross-Lingual Transfer:** `Partner local − Incoming` (how much training *only* on English changes Bangla performance `EN → BN`, and vice versa `BN → EN`).
- **Dilution:** `Half own − Full own` (exact effect of halving a hospital's own update coefficient to `0.5`).
- **Partner Contribution:** `FedAvg − Half own` (conditional effect of adding the other hospital's `0.5` update on top of the halved own update).
- **Net Aggregation Effect:** `FedAvg − Own local = Dilution + Partner Contribution` (verified identically for every question, language, and round), alongside **Retention** (% of locally correct validation answers that stay correct after averaging), **Update Cosine Similarity**, and **Cancellation** ($1 - \|\Delta_A + \Delta_B\|_2 / (\|\Delta_A\|_2 + \|\Delta_B\|_2)$).

Architecture & protocol summary (`Detailed_results.pdf`, pages 1–4):
- **Model & Adapter:** `Qwen/Qwen2-VL-2B-Instruct` (revision `1860c46f12b7449d0f5b426a7474ab715342bc65`), FP16 frozen vision encoder and decoder, **FFA-LoRA** (`rank 16`, `alpha 32`, `scale 2`) on query and value projections in the last 8 decoder layers (layers 21–28), fixed random FP32 `A`, **`229,376` trainable FP32 `B` parameters** initialized at zero.
- **Optimization & Inputs:** `AdamW` restarted per client and round (`lr=0.0005`, $\beta=(0.9, 0.999)$, $\epsilon=10^{-8}$, `weight_decay=0`, `clip_norm=1`), `280×280` grayscale converted to RGB with frozen pre-extracted visual features, greedy decoding (`max_new_tokens=48`), `seed 17`.
- **Patient-Disjoint Split (`SPLIT_SHA: 72fa7e59...54aa7`):** `3,009` train pairs/client (`1,004` patients, `1,130` images), `334` validation pairs (`112` patients, `123` images), `200` test pairs (`187` patients, `191` images), with `157` rows from `36` test-overlapping patients removed before splitting. Zero identical EN/BN strings and zero non-Bengali Bangla prompts across all splits.

---

### 2.2 Execution Summary, Runtime & Hardware Diagnostics

Logs: [`check.log`](MedVQA_3070_Linux_31/logs/check.log) · [`audit.log`](MedVQA_3070_Linux_31/logs/audit.log) · [`run.log`](MedVQA_3070_Linux_31/logs/run.log) · [`execution_log.md`](MedVQA_3070_Linux_31/logs/execution_log.md)

| Stage / Check | Duration | Status / Verified Result |
|---|---:|---|
| SHA-256 & Venv Bootstrap (`--check`, Python `3.11.18`) | `1m 28s` | `OK` · `NVIDIA GeForce RTX 3070 CUDA 12.4 6.24 of 7.65 GiB free. FP16 passed.` |
| Split & Schedule Audit (`--audit`) | `24s` | `Excluded: {'rows': 157, 'patients': 36}` · `3009 fit, 334 validation, 200 test. 756 updates per path.` |
| Vision Feature Pre-Extraction & Equivalence Check | `~1m 04s` | `1,253` train+val + `191` test images cached · bit-exact loss parity (`bn 1.393706`, `en 0.714113`) |
| Full 12-Round FedAvg + 5-Checkpoint Val + Test + Report | **`1h 46m 06s`** | **Exit `0`**, `0` errors, `0` OOMs, `0` allocator retries, **`Offload used: No`** all 12 rounds |
| Peak Memory *(exact report label)* | — | **`Peak allocated by PyTorch in final worker: 3.137 GiB`** (`3,212.65 MiB` allocated, `3,520 MiB` peak reserved) |
| Optimization & Precision Diagnostics | — | `63/63` nonzero gradient steps/client all 12 rounds; FP32 vs. FP64 rounding L2 `1.22e-07`–`4.62e-07` |
| Automated + Visual Verification (`figures/`) | `<1s` | **21 / 21 expected files verified:** `10 PNGs @ 300 DPI`, `10 vector PDFs`, `61-page Detailed_results.pdf` (local-only) |
| Warnings & Undefined Statistics | — | **1 benign PyTorch warning** (Flash Attention non-deterministic backward under `warn_only=True`); **0 undefined/NaN statistics** across all 61 pages (dashes appear only at Round 0 where client updates do not yet exist) |

---

### 2.3 Final Test Results: Pretrained vs. Final FedAvg (200 Pairs, 187 Patients)

All intervals below are pointwise **95% paired patient bootstrap intervals** (5,000 draws, seed `807`), conditional on this single seed-17 training run.

#### Overall Test Performance (`Normalized Exact Match` — Primary Scoring, `Detailed_results.pdf` Page 5)

| Test Metric (% or pp) | Pretrained (Zero-Shot) | Final FedAvg (12 Rounds) | Change (`FedAvg − Pretrained`, pp) |
|---|---:|---:|---:|
| **English accuracy** | `28.00%` `[21.78, 34.31]` | **`63.50%`** `[57.00, 70.05]` | **`+35.50`** `[29.15, 42.13]` |
| **Bangla accuracy** | `3.50%` `[1.04, 6.09]` | **`60.00%`** `[53.54, 66.67]` | **`+56.50`** `[50.00, 63.32]` |
| **Mean accuracy** | `15.75%` `[12.00, 19.50]` | **`61.75%`** `[55.53, 68.02]` | **`+46.00`** `[40.30, 52.00]` |
| **English minus Bangla gap** | `+24.50 pp` `[18.81, 30.46]` | **`+3.50 pp`** `[-0.50, 7.58]` | **`−21.00`** `[-27.36, -14.56]` |
| **Absolute gap (`\|EN − BN\|`, conserv. bounds)** | `24.50 pp` `[18.81, 30.46]` | **`3.50 pp`** `[0.00, 7.58]` | **`−21.00`** `[-31.27, -9.79]` |
| **Same answer (agreement)** | `8.50%` `[4.95, 12.44]` | **`87.00%`** `[82.35, 91.46]` | **`+78.50`** `[72.82, 84.18]` |
| **Different answers (flip)** | `91.50%` `[87.56, 95.05]` | **`13.00%`** `[8.54, 17.65]` | **`−78.50`** `[-84.18, -72.82]` |
| **Both correct** | `3.50%` `[1.04, 6.09]` | **`57.50%`** `[51.01, 64.18]` | **`+54.00`** `[47.50, 60.87]` |
| **English only / Bangla only** | `24.50%` / `0.00%` | `6.00%` / `2.50%` | `−18.50` / `+2.50` |
| **Neither correct** | `72.00%` `[65.69, 78.22]` | `34.00%` `[27.59, 40.49]` | `−38.00` `[-44.78, -31.22]` |
| **Same wrong / Different wrong** | `5.00%` / `67.00%` | `29.50%` / `4.50%` | `+24.50` / `−62.50` |
| **Discordant correctness** | `24.50%` `[18.81, 30.46]` | `8.50%` `[4.88, 12.63]` | `−16.00` `[-22.66, -9.13]` |
| **Empty answers (EN / BN)** | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0.00` / `0.00` |
| **Capped at 48 tokens (EN / BN)** | `1.50%` / `18.00%` | **`0.00%` / `0.00%`** | `−1.50` / `−18.00` |

*Sensitivity Check — Limited Synonym Matching (`Detailed_results.pdf`, Page 11; groups four chest-radiograph phrasings and selected no-condition-identified variants):* Pretrained EN `28.00%` / BN `3.50%` (`gap +24.50 pp`) → Final FedAvg **EN `66.50%` `[60.10, 73.04]`** / **BN `63.50%` `[57.14, 70.24]`**, Mean **`65.00%`**, Both **`61.00%`**, Agreement **`89.00%`**, Flip **`11.00%`**, Gap **`+3.00 pp [-0.98, 6.93]`** (`−21.50 pp [-27.86, -15.27]`, conservative abs-gap bounds `[-31.27, -10.41]`).

#### Per-Category Normalized Exact Match (`40` Pairs & `40` Patients per Category, Pages 6–10)

| Category | Pretrained EN / BN | Final FedAvg EN / BN | Final Gap (`EN − BN`, pp) `[95% CI]` | Pretrained → FedAvg Flip (%) | Key Pattern |
|---|---:|---:|---:|---:|---|
| **Abnormality** | `25.0%` / `0.0%` | `65.0%` / `55.0%` | `+10.00` `[-7.50, 27.50]` | `100.0% → 35.0%` | Largest remaining EN–BN gap & disagreement (`22.5%` EN-only, `12.5%` BN-only) |
| **Condition** | `0.0%` / `0.0%` | `27.5%` / `27.5%` | `0.00` `[0.00, 0.00]` | `75.0% → 0.0%` | `100%` cross-lingual agreement — but `72.5%` are **same wrong** (hardest clinical class) |
| **Modality** | `80.0%` / `17.5%` | **`90.0%` / `90.0%`** | **`0.00`** `[0.00, 0.00]` | `82.5% → 0.0%` | Huge `+62.5 pp` pretrained gap completely closed (`100%` agreement) |
| **Organ** | `32.5%` / `0.0%` | **`92.5%` / `92.5%`** | **`0.00`** `[0.00, 0.00]` | `100.0% → 0.0%` | `+32.5 pp` gap completely closed (`100%` agreement, `92.5%` both correct) |
| **Position** | `2.5%` / `0.0%` | `42.5%` / `35.0%` | `+7.50` `[0.00, 17.50]` | `100.0% → 30.0%` | Second remaining gap; synonym sensitivity lifts to `50.0%` EN / `45.0%` BN (`20.0%` flip) |

---

### 2.4 Mechanistic Core: Transfer, Dilution vs. Partner Contribution (Accuracy pp vs. Loss nats/token)

Because **discrete exact-match accuracy (percentage points, pp)** and **continuous negative log-likelihood reduction (nats/token, where positive = lower loss / improvement)** measure different aspects of learning, Study 4 reports **both scales side-by-side** across all `334` validation pairs (`112` patients, joint patient bootstrap across all 12 rounds, seed `808`):

| Mechanistic Comparison *(12-Round Mean, `[95% Patient CI]`)* | Accuracy Gain: **Bangla (pp)** | Accuracy Gain: **English (pp)** | Acc Diff (`BN − EN`, pp) | Loss Reduction: **Bangla (nats/tok)** | Loss Reduction: **English (nats/tok)** | Loss Diff (`BN − EN`, nats/tok) |
|---|---:|---:|---:|---:|---:|---:|
| **Own update vs. start** *(own learning)* | `+4.19` `[2.97, 5.47]` *(R1 `+42.81`)* | `+4.77` `[3.55, 6.07]` *(R1 `+17.37`)* | `-0.57` `[-2.67, 1.48]` | `+0.2764` `[0.2573, 0.2945]` *(R1 `+2.0505`)* | `+0.1345` `[0.1219, 0.1468]` *(R1 `+0.9344`)* | `+0.1419` `[0.1258, 0.1577]` |
| **Other update vs. start** *(cross-lingual transfer)* | **`+1.45`** `[0.46, 2.47]` *(EN→BN; R1 `+6.89`)* | **`+0.10`** `[-0.54, 0.76]` *(BN→EN; R1 `+4.79`)* | **`+1.35`** `[0.00, 2.74]` | **`+0.1126`** `[0.1016, 0.1235]` *(EN→BN; R1 `+0.9803`)* | **`+0.0709`** `[0.0625, 0.0797]` *(BN→EN; R1 `+0.6090`)* | **`+0.0416`** `[0.0324, 0.0511]` |
| **Half vs. full own update** *(dilution cost)* | **`−1.07`** `[-1.97, -0.21]` *(R1 `-19.46`)* | **`−2.69`** `[-3.64, -1.75]` *(R1 `-11.68`)* | `+1.62` `[0.20, 3.03]` | **`−0.0863`** `[-0.0938, -0.0785]` *(R1 `-0.6358`)* | **`−0.0465`** `[-0.0512, -0.0416]` *(R1 `-0.3208`)* | `-0.0398` `[-0.0468, -0.0326]` |
| **Adding partner update** *(FedAvg vs. half own)* | **`+1.55`** `[0.80, 2.30]` *(R1 `+12.57`)* | **`+0.62`** `[0.10, 1.16]` *(R1 `+9.88`)* | `+0.92` `[-0.10, 1.97]` | **`+0.0408`** `[0.0365, 0.0451]` *(R1 `+0.3223`)* | **`+0.0230`** `[0.0202, 0.0260]` *(R1 `+0.1896`)* | `+0.0178` `[0.0132, 0.0224]` |
| **FedAvg vs. own local** *(net = dilution + partner)* | **`+0.47`** `[-0.81, 1.70]` *(R1 `-6.89`, R12 `+0.60`)* | **`−2.07`** `[-3.13, -1.02]` *(R1 `-1.80`, R12 `+0.90`)* | **`+2.54`** `[0.54, 4.53]` | **`−0.0455`** `[-0.0528, -0.0380]` *(R1 `-0.3134`, R12 `+0.0038`)* | **`−0.0235`** `[-0.0278, -0.0189]` *(R1 `-0.1313`, R12 `-0.0091`)* | `-0.0220` `[-0.0320, -0.0117]` |
| **FedAvg vs. start** *(global round progress)* | `+4.67` `[4.22, 5.11]` | `+2.69` `[2.21, 3.18]` | `+1.97` `[1.51, 2.42]` | `+0.2309` `[0.2165, 0.2447]` | `+0.1110` `[0.1012, 0.1209]` | `+0.1198` `[0.1096, 0.1299]` |
| **Cumulative Round 12 vs. Pretrained** | **`+55.99 pp`** `[50.64, 61.36]` (`4.79% → 60.78%`) | **`+32.34 pp`** `[26.51, 38.19]` (`29.04% → 61.38%`) | `+23.65` `[18.09, 29.01]` | **`+2.7704`** `[2.5976, 2.9359]` (`3.309 → 0.539`) | **`+1.3325`** `[1.2142, 1.4504]` (`1.839 → 0.506`) | `+1.4380` `[1.3146, 1.5584]` |

#### Plain-English Takeaway: Why Accuracy (pp) and Loss (nats/token) Diverge
1. **Why is the `FedAvg − Own` net effect slightly positive for Bangla accuracy (`+0.47 pp`) yet negative for Bangla loss (`−0.0455 nats/token`)?**
   In early rounds (especially Round 1), full local updates sharply lower continuous NLL loss (`BN: −0.6358` dilution vs. `+0.3223` partner in Round 1), so averaging always softens token-probability confidence relative to taking a full local step — dilution exceeds partner contribution by roughly **2× in NLL loss for both languages**. However, in discrete greedy accuracy, taking a full aggressive local Bangla step can overshoot on later rounds (e.g., Round 6: local A *drops* `−6.29 pp` while `Half own` recovers `+6.59 pp` and `FedAvg` lands `+4.79 pp` above local A!), so averaging acts as a regularizer for Bangla exact match while English loses more discrete accuracy to halving (`−2.69 pp` dilution vs. `+0.62 pp` partner).
2. **Why does most cross-lingual transfer happen in Rounds 1–4?**
   Look at the Round 1 numbers: `EN → BN` lifts Bangla accuracy by **`+6.89 pp`** (`23` gains, `0` losses) and cuts Bangla NLL by **`+0.9803 nats/token`**; `BN → EN` lifts English accuracy by **`+4.79 pp`** (`22` gains, `6` losses) and cuts English NLL by **`+0.6090 nats/token`**. Early rounds teach the adapter *both* the chest X-ray visual mapping and the concise English answer format (eliminating verbose 48-token Bangla rambling from `52/334` capped outputs at Round 0 to `0/334` by Round 2!). Once format & visual adaptation saturate after Round 4, single-round cross-lingual accuracy changes hover near zero while validation accuracy stabilizes around `60–61%` in both languages.

---

### 2.5 Round-by-Round Training, Alignment, Cancellation, Retention & Descriptive Correlations

#### All 12 Rounds Summary (`Detailed_results.pdf`, Pages 17–29, 39–40, 50–51)

| Rd | Train Loss (A BN / B EN) | Update Norms (A / B / FedAvg) | Cosine | Cancel. | Val Global Acc % (BN / EN) | Val Acc Gap (`EN−BN`, pp) | Val Global NLL (BN / EN) | Retained Locally Correct % (BN / EN) | Min |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | *(pretrained)* | — | — | — | `4.79` / `29.04` | `+24.25` | `3.3090` / `1.8385` | — | — |
| **1** | `2.0458` / `1.2866` | `5.429` / `4.801` / `4.239` | `0.3711` | `0.1713` | `40.72` / `44.61` | `+3.89` | `1.5720` / `1.0354` | `76.73%` (`122/159`) / `92.90%` (`144/155`) | `10.7` |
| **2** | `1.1720` / `0.8235` | `4.336` / `3.883` / `3.319` | `0.3020` | `0.1925` | `50.30` / `49.70` | `-0.60` | `1.0299` / `0.7576` | `89.76%` (`149/166`) / `81.68%` (`156/191`) | `7.4` |
| **3** | `0.9084` / `0.7423` | `3.441` / `3.052` / `2.631` | `0.3104` | `0.1898` | `54.49` / `54.49` | `0.00` | `0.8138` / `0.6687` | `94.19%` (`162/172`) / `94.27%` (`181/192`) | `7.6` |
| **4** | `0.8670` / `0.7242` | `2.544` / `2.413` / `2.011` | `0.3155` | `0.1888` | `59.58` / `57.19` | `-2.40` | `0.7064` / `0.6032` | `95.00%` (`190/200`) / `91.50%` (`183/200`) | `7.5` |
| **5** | `0.7118` / `0.6053` | `2.375` / `2.370` / `1.961` | `0.3671` | `0.1732` | `60.48` / `56.89` | `-3.59` | `0.6697` / `0.5798` | `98.51%` (`199/202`) / `92.54%` (`186/201`) | `7.6` |
| **6** | `0.6831` / `0.5607` | `2.039` / `1.917` / `1.589` | `0.2896` | `0.1968` | `58.98` / `55.39` | `-3.59` | `0.6332` / `0.5599` | `91.71%` (`166/181`) / `94.35%` (`167/177`) | `7.5` |
| **7** | `0.7376` / `0.6247` | `2.092` / `2.014` / `1.670` | `0.3224` | `0.1868` | `59.88` / `57.78` | `-2.10` | `0.6027` / `0.5368` | `95.92%` (`188/196`) / `94.42%` (`186/197`) | `7.6` |
| **8** | `0.6683` / `0.5891` | `2.065` / `2.028` / `1.662` | `0.3195` | `0.1877` | `57.49` / `58.08` | `+0.60` | `0.5903` / `0.5296` | `97.41%` (`188/193`) / `95.57%` (`194/203`) | `7.6` |
| **9** | `0.7208` / `0.6196` | `2.106` / `2.172` / `1.742` | `0.3267` | `0.1855` | `59.58` / `59.88` | `+0.30` | `0.5759` / `0.5134` | `97.49%` (`194/199`) / `98.51%` (`199/202`) | `7.7` |
| **10** | `0.5309` / `0.4583` | `1.783` / `1.832` / `1.427` | `0.2458` | `0.2107` | `61.08` / `58.08` | `-2.99` | `0.5662` / `0.5152` | `96.00%` (`192/200`) / `94.42%` (`186/197`) | `7.7` |
| **11** | `0.6267` / `0.5732` | `2.003` / `1.877` / `1.547` | `0.2720` | `0.2023` | `61.98` / `58.08` | `-3.89` | `0.5470` / `0.5080` | `96.02%` (`193/201`) / `91.87%` (`192/209`) | `7.8` |
| **12** | `0.5768` / `0.5361` | `1.912` / `1.839` / `1.534` | `0.3370` | `0.1823` | `60.78` / `61.38` | `+0.60` | `0.5386` / `0.5060` | **`100.00%`** (`201/201`) / **`98.02%`** (`198/202`) | `7.7` |

*Retention denominators check:* Every round had large patient-level denominators (`84–93` eligible patients for Bangla, `85–95` for English) and `5,000 / 5,000` valid bootstrap draws — zero undefined retention statistics.

#### Descriptive Pearson Correlations With Client Update Cosine (`n = 12` Dependent Rounds — Descriptive Only, Page 21)

| Validation Comparison | Bangla Accuracy Gain (`r`) | Bangla Loss Reduction (`r`) | English Accuracy Gain (`r`) | English Loss Reduction (`r`) |
|---|---:|---:|---:|---:|
| **Merged vs. own** *(net averaging effect)* | `-0.617` | `-0.460` | `+0.022` | `-0.430` |
| **Partner vs. incoming** *(cross-lingual transfer)* | `+0.185` | `+0.467` | `+0.735` | `+0.473` |
| **Merged vs. half own** *(partner contribution)* | `+0.504` | `+0.453` | `+0.567` | `+0.462` |

*Why the negative `Merged vs. own` correlations are purely descriptive:* Round 1 has both the **highest cosine (`0.371`)** AND the **largest raw step norms (`5.43 / 4.80`)**, which naturally produces the largest early-round dilution cost (`−6.89 pp` BN accuracy, `−0.313` BN loss), whereas later rounds have smaller steps and tiny dilution. Meanwhile, higher cosine positively tracks both **partner contribution** (`+0.45` to `+0.57`) and **incoming partner transfer** (`+0.47` in loss for both languages). Because the 12 rounds are sequentially dependent, these correlations are strictly descriptive and not causal tests.

---

### 2.6 All 10 Study 4 Figures & Tables (With Plain-English Explanations)

All 10 figures below are exact 300-DPI PNG exports from `MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/` (each also paired with a pure vector PDF on disk and in this repo).

#### 1. Study Design & Mechanistic Decomposition Diagram (`study_design.png`)
![Study 4 Design and Protocol Overview](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/study_design.png)
*How to read it:* Shows the complete pipeline on one slide — the patient-disjoint split (`3,009` train / `334` val / `200` test), the two simulated hospitals (`A: Bangla`, `B: English`, shared images and English targets), the `r=16` FFA-LoRA adapter, and how inserting the `Half own` control cleanly separates `Dilution` from `Partner contribution`.

#### 2. Training & Validation Learning Curves (`learning.png`)
![Study 4 Training and Validation Learning Curves](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/learning.png)
*How to read it:* Top-left tracks local training loss (`A` Bangla drops `2.05 → 0.58`; `B` English drops `1.29 → 0.54`). Top-right tracks global validation NLL (`BN 3.31 → 0.54`, `EN 1.84 → 0.51`). Bottom panels show how both the **validation accuracy gap** (`+24.25 pp → +0.60 pp`) and the **validation loss gap** (`−1.471 → −0.033 nats/token`) collapse almost entirely by Round 3–4.

#### 3. Local Clients vs. Half-Own Control vs. Merged Global Model (`local_vs_global.png`)
![Study 4 Local vs Global Model Trajectory](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/local_vs_global.png)
*How to read it:* Compares all 4 post-update models every round (`A local`, `B local`, `Half own`, `Global FedAvg`) in both accuracy (top) and NLL loss (bottom). Notice in Round 1 how `A local` shoots up to `47.6%` on Bangla while `Half own` sits at `28.1%`, and adding Hospital B lifts `FedAvg` back up to `40.7%`; from Round 2 onward, `Global FedAvg` tracks right alongside or above `A local` on Bangla (`60.8%` at Round 12) while converging with `B local` on English (`61.4%` at Round 12).

#### 4. Per-Round Cross-Lingual Transfer, Dilution & Partner Contribution (`transfer.png`)
![Study 4 Per-Round Transfer Dilution and Partner Contribution](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/transfer.png)
*How to read it:* Breaks every round into four trajectories — top row in **accuracy (pp)**, bottom row in **loss reduction (nats/token)**. Left column shows **cross-lingual transfer** (concentrated in Rounds 1–4); middle-left shows **dilution** (sharpest in Round 1, positive regularizing bump for BN in Round 6); middle-right shows **partner contribution** (big positive spike in Round 1 for both languages); far-right shows the **net FedAvg vs. own local** balance.

#### 5. 12-Round Averaged Transfer & Decomposition Summary (`transfer_summary.png`)
![Study 4 12-Round Averaged Transfer Summary Table](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/transfer_summary.png)
*How to read it:* Publication-ready summary of all 12-round validation averages with 95% joint patient bootstrap intervals — visually contrasting **Accuracy gain (pp)** (left) with **Loss reduction (nats/token)** (right) so the reader can see immediately how Bangla's partner accuracy boost (`+1.55 pp`) offsets its dilution (`−1.07 pp`) while in NLL loss dilution exceeds partner contribution in both languages.

#### 6. Retention of Locally Correct Validation Answers (`retention.png`)
![Study 4 Retention of Locally Correct Validation Answers](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/retention.png)
*How to read it:* Shows what fraction of questions a hospital answered *correctly* locally remain correct *after* equal-weight averaging with the other language hospital. Bangla starts at `76.7%` in Round 1 (when its local step is huge and half-weighting drops 37 items) and climbs rapidly to **`100.0%` (`201/201`)** by Round 12; English dips once to `81.7%` in Round 2 before climbing to **`98.0%` (`198/202`)** by Round 12.

#### 7. Adapter Update Norms, Cosine Similarity & Cancellation (`updates.png`)
![Study 4 Adapter Update Alignment and Cancellation](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/updates.png)
*How to read it:* Left panel shows both clients' FP32 LoRA-`B` update norms shrinking smoothly from `5.43 / 4.80` (Round 1) down to `1.91 / 1.84` (Round 12), with Hospital A consistently taking slightly larger early steps because Bangla starts further from the target. Right panel confirms the two clients **never point against each other**: cosine similarity stays stably positive (`0.25–0.37`) and geometric cancellation stays low (`0.17–0.21`) across all 12 rounds.

#### 8. Final Held-Out Test Accuracy & Language Gaps (`test_accuracy.png`)
![Study 4 Final Test Accuracy and Language Gaps](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/test_accuracy.png)
*How to read it:* Evaluates `Pretrained` vs. final `FedAvg` on the untouched 200-pair test set across overall accuracy and all five question categories. Modality (`90% / 90%`) and Organ (`92.5% / 92.5%`) reach exact parity; Abnormality (`65% / 55%`) and Position (`42.5% / 35%`) hold the only remaining English advantages.

#### 9. Final Held-Out Test Cross-Lingual Consistency (`test_consistency.png`)
![Study 4 Final Test Cross-Lingual Consistency](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/test_consistency.png)
*How to read it:* Partitions all 200 image pairs into four outcomes: **Both correct** (`3.5% → 57.5%`), **Same wrong** (`5.0% → 29.5%`), **Discordant correctness** (`24.5% → 8.5%`), and **Different wrong** (`67.0% → 4.5%`). Notice `Condition` achieves `100%` cross-lingual agreement (`0%` flips) — `27.5%` both right and `72.5%` **same wrong**, proving why consistency alone cannot substitute for clinical accuracy.

#### 10. Final Held-Out Test Summary Table (`test_summary.png`)
![Study 4 Final Test Summary Table](MedVQA_3070_Linux_31/medvqa_3070_6f1286ea74c0/figures/test_summary.png)
*How to read it:* Compact numeric reference comparing Pretrained vs. Final FedAvg on all primary exact-match metrics (plus paired patient 95% intervals and conservative absolute-gap change bounds).

---

### 2.7 Reproducing & Verifying Study 4 (v4)

```bash
cd MedVQA_3070_Linux_31
# 1. Verify exact script checksum
printf '%s  %s\n' 6f1286ea74c0f10d91bc57890680043987c3912457d93044180c3cd8d860c173 medvqa_3070_final.py | sha256sum --check -

# 2. Check GPU (bootstraps .medvqa3070-py311-v3 with Python 3.10-3.12 + CUDA 12.4) & audit dataset split
python3.11 -u medvqa_3070_final.py --check
python3.11 -u medvqa_3070_final.py --audit

# 3. Run full 12-round FedAvg mechanistic experiment (~1h 46m on RTX 3070 8 GB; resumes automatically if interrupted)
python3.11 -u medvqa_3070_final.py
```

---

## 3. Study 3 (v3): Fast Vision-Cached 1-Epoch Study With Centralized & Pretrained Baselines

Folder: [`MedVQA_Linux_Agent/`](MedVQA_Linux_Agent/) · Script: [`medvqa_3070_final.py`](MedVQA_Linux_Agent/medvqa_3070_final.py) · Output ID: `medvqa_3070_a959235c56e0`

Study 3 introduced frozen vision feature caching (`1.29 GiB` during extraction, **`3.13 GiB`** peak during training, **`18m 54s`** total wall time, `0` errors), exact disjoint minibatches (`756` updates/path), and a direct three-way comparison of **`pretrained` vs. `central` vs. `fed`** using `Qwen2-VL-2B-Instruct` (`r=8`, `114,688` trainable FP32 `B` params, seed `17`, 1 epoch).

### Overall Normalized Exact Match (`200` Test Questions, `187` Patients, 95% Patient Bootstrap CI)

| Metric (% or pp) | Pretrained (Zero-Shot) | Centralized (1 Epoch) | Federated (1 Epoch) | `Fed − Central` | `Fed − Pretrained` |
|---|---:|---:|---:|---:|---:|
| **English (`en`)** | `28.00%` `[21.78, 34.31]` | **`64.50%`** `[58.17, 70.87]` | **`64.50%`** `[58.17, 70.87]` | `0.00` `[0.00, 0.00]` | `+36.50` `[30.00, 43.22]` |
| **Bangla (`bn`)** | `3.50%` `[1.04, 6.09]` | **`62.00%`** `[55.61, 68.63]` | `61.50%` `[55.00, 68.02]` | `-0.50` `[-1.53, 0.00]` | `+58.00` `[51.28, 64.80]` |
| **Mean Accuracy** | `15.75%` `[12.00, 19.50]` | **`63.25%`** `[57.14, 69.44]` | `63.00%` `[56.86, 69.13]` | `-0.25` `[-0.77, 0.00]` | `+47.25` `[41.50, 53.09]` |
| **Both Correct (`both`)** | `3.50%` `[1.04, 6.09]` | **`59.00%`** `[52.52, 65.67]` | `58.50%` `[51.96, 65.15]` | `-0.50` `[-1.53, 0.00]` | `+55.00` `[48.31, 61.81]` |
| **Same Answer (`agreement`)** | `8.50%` `[4.95, 12.44]` | **`88.50%`** `[84.00, 92.65]` | `87.00%` `[82.32, 91.41]` | `-1.50` `[-3.86, 0.51]` | `+78.50` `[72.77, 84.16]` |
| **Answer Flipped (`flip`)** | `91.50%` `[87.56, 95.05]` | **`11.50%`** `[7.35, 16.00]` | `13.00%` `[8.59, 17.68]` | `+1.50` `[-0.51, 3.86]` | `-78.50` `[-84.16, -72.77]` |
| **Signed Gap (`en − bn`)** | `+24.50` `[18.81, 30.46]` | **`+2.50`** `[-1.46, 6.53]` | `+3.00` `[-1.00, 7.14]` | **`+0.50`** `[0.00, 1.53]` | `-21.50` `[-27.88, -15.00]` |
| **Abs Gap (`\|en − bn\|`, Bonf.)** | `24.50` `[18.81, 30.46]` | `2.50` `[0.00, 6.53]` | `3.00` `[0.00, 7.14]` | `+0.50` `[-7.09, 7.77]` | `-21.50` `[-31.27, -10.14]` |

- **Formal Primary Endpoint ([`primary.json`](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/primary.json)):** `Fed − Central` gap difference is **`+0.50 pp`** (`[0.00, 1.53]` — literally **1 Bangla question** out of 200; Bonferroni magnitude bounds `[-7.09, +7.77]`, **`inconclusive`**).
- **Canonical Proxy Match:** `central` EN **`67.00%`** / BN **`64.00%`** (`gap +3.00 pp`, `flip 10.00%`) vs. `fed` EN **`67.00%`** / BN **`63.50%`** (`gap +3.50 pp`, `flip 10.50%`).
- **Logs:** [`check.log`](MedVQA_Linux_Agent/logs/check.log) · [`audit.log`](MedVQA_Linux_Agent/logs/audit.log) · [`run.log`](MedVQA_Linux_Agent/logs/run.log) · [`execution_log.md`](MedVQA_Linux_Agent/logs/execution_log.md).

![Study 3 Pretrained vs Centralized vs Federated Comparison](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/comparison.png)

![Study 3 Federated Minus Centralized Differences](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/differences.png)

*(Full per-arm training panels and Bonferroni magnitude plots also saved in [`central.png`](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/central.png), [`fed.png`](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/fed.png), and [`magnitude.png`](MedVQA_Linux_Agent/medvqa_3070_a959235c56e0/figures/magnitude.png).)*

---

## 4. Study 2 (v2): Multi-Seed (3 Seeds × 3 Epochs) Language-Split Study

Folder: [`BanglaMedVQA_3070/`](BanglaMedVQA_3070/) · Notebook: [`BanglaMedVQA_3070.ipynb`](BanglaMedVQA_3070/BanglaMedVQA_3070.ipynb) · Logs: [`problems_and_fixes.md`](BanglaMedVQA_3070/logs/problems_and_fixes.md)

Study 2 tested the clean language-split `Qwen2-VL-2B-Instruct` design across **3 independent random seeds (`17, 43, 89`)** and **3 epochs (`36` blocks/rounds)**, selecting **one shared epoch** on the `334`-row validation split (Epoch 3 won monotonically: `0.4884 → 0.4515 → 0.4178`) before evaluating `1,200` paired predictions on test.

- **Bug Caught & Fixed:** Run 1 hit `AssertionError: pixel` in Cell 6 because **15 rows** (4 unique images) in `iiCEMAN/BanglaMedVQA` are `RGBA` PNGs while [`Patient_Split.csv`](BanglaMedVQA_3070/Patient_Split.csv) hashed `im_raw.tobytes()` *before* `.convert('L')`. Patching Cell 6 to hash pre-conversion bytes fixed all `3,700 / 3,700` checks without editing `Patient_Split.csv`. Run 2 completed all 6 runs cleanly in **`9h 18m 44s`** (`4.37 GiB` pilot peak allocated, `0` OOMs; longer runtime came from Cell 10's step-1 overlapping sliding window, preserved verbatim per protocol and later replaced with disjoint minibatches in Studies 3 & 4).

| Evaluation (200 Questions × 3 Seeds = 1,200 Pairs) | Metric | Centralized `[95% CI]` | Federated `[95% CI]` | `Fed − Central` `[95% CI]` |
|---|---|---:|---:|---:|
| **Normalized Exact Match** | **English (`en`)** | `63.67%` `[57.72, 69.56]` | `63.67%` `[57.62, 69.62]` | `0.00` `[-0.83, 0.84]` |
| | **Bangla (`bn`)** | `61.17%` `[55.28, 67.00]` | `61.33%` `[55.44, 67.33]` | `+0.17` `[-1.52, 1.84]` |
| | **Both Correct (`both`)** | `58.17%` `[52.14, 64.19]` | `58.50%` `[52.40, 64.63]` | `+0.33` `[-1.30, 1.96]` |
| | **Answer Changed (`flip`)** | `11.33%` `[8.54, 14.43]` | `10.33%` `[7.39, 13.69]` | `-1.00` `[-2.99, 1.01]` |
| | **Signed Gap (`en − bn`)** | `+2.50 pp` `[-0.17, 5.31]` | `+2.33 pp` `[-0.65, 5.44]` | **`-0.17`** `[-2.12, 1.71]` |
| **Canonical Proxy Match** | **English (`en`)** | `68.67%` `[62.79, 74.32]` | `68.67%` `[62.77, 74.38]` | `0.00` `[-0.83, 0.84]` |
| | **Bangla (`bn`)** | `66.50%` `[60.80, 72.19]` | `67.00%` `[61.14, 72.83]` | `+0.50` `[-1.04, 2.05]` |
| | **Signed Gap (`en − bn`)** | `+2.17 pp` `[-0.35, 4.93]` | `+1.67 pp` `[-1.30, 4.65]` | **`-0.50`** `[-2.32, 1.35]` |

*Multi-seed insight:* Across seeds `17, 43, 89`, `central` exact-match gap varied `0.0 pp` to `+6.0 pp` while `fed` varied `+1.5 pp` to `+3.0 pp`; pooled across 3 seeds they are indistinguishable (`−0.17 pp`).

![Study 2 Centralized vs Federated Comparison](BanglaMedVQA_3070/study3070_v2/figures/comparison.png)

*(See also [`differences.png`](BanglaMedVQA_3070/study3070_v2/figures/differences.png), [`central.png`](BanglaMedVQA_3070/study3070_v2/figures/central.png), and [`fed.png`](BanglaMedVQA_3070/study3070_v2/figures/fed.png).)*

---

## 5. Study 1 (v1): Non-IID Two-Hospital Label-Prior Skew

Scripts: [`study.py`](study.py), [`run.py`](run.py), [`checks.py`](checks.py) · Data: [`data/ChestXray_Split.csv`](data/ChestXray_Split.csv) · Runs: `runs/fed_42_384`, `runs/pooled_42_384` *(plus 2-pair sanity check `runs/smoke_42_384`, excluded from research claims)*.

Study 1 simulated two disjoint hospitals fine-tuning 4-bit NF4 QLoRA **`Qwen/Qwen3-VL-2B-Instruct`** (`seed 42`, `10` rounds, `--pixels 384`, `3.93 GiB` peak VRAM, `2h 25m` per run) where Hospital A (`1,639` rows) was mostly English + abnormal (`79.8%` Yes in EN, `75.8%` Yes in BN) and Hospital B (`1,704` rows) was mostly Bangla + normal (`35.3%` Yes in EN, `34.1%` Yes in BN), evaluated via 2-choice native-language log-likelihood on the **40 paired abnormality test images** (`18` Yes, `22` No).

| Metric (40 Paired Abnormality Items, Study 1) | Pretrained | Federated (`fed_42_384`) | Pooled (`pooled_42_384`) |
|---|---:|---:|---:|
| `en_accuracy` / `bn_accuracy` | `0.7250` / `0.5500` | `0.7250` / `0.6750` | **`0.7750` / `0.7250`** |
| `both_correct` / Both Wrong | `0.3750` (15) / `0.1000` (4) | **`0.6750` (27)** / `0.2750` (11) | `0.5750` (23) / **`0.0750` (3)** |
| `disagreement` (`en_yes_bn_no` / `en_no_bn_yes`) | `0.5250` (`21` / `0`) | **`0.0500`** (`2` / `0`) | `0.3500` (`14` / `0`) |
| `signed_yes_gap` `[95% CI]` | `+0.5250` `[0.375, 0.675]` | **`+0.0500`** `[0.000, 0.125]` | `+0.3500` `[0.200, 0.500]` |
| `matched` / `balanced` / `reversed` Acc | `0.6852` / `0.6149` / `0.5392` | `0.7480` / `0.7172` / **`0.6850`** | **`0.8094` / `0.7475`** / `0.6835` |
| `matched_minus_reversed` (Changing-Priors Gap) | `+0.1461` | **`+0.0630`** | `+0.1260` |
| **ROC-AUC (`en_yes_score` / `bn_yes_score`)** | `0.790` / `0.477` | **`0.929` / `0.821`** | `0.848` / `0.773` |

**Simpson's confounding insight:** Within each hospital, language barely changes abnormality prevalence — the `EN 75.2%` vs. `BN 38.0%` shortcut only appears when both hospitals are pooled centrally, pushing `pooled`'s EN/BN cutoffs apart (`14/40` disagreements), while `fed` keeps clients separate (`2/40` disagreements, highest ROC-AUC) with a `"Yes"`-leaning shared threshold (`10/22` shared false positives).

![Study 1 Changing-Priors and Paired Consistency Evaluation](figures/evaluation_bias_tests.png)

*(See also [`data_design_non_iid.png`](figures/data_design_non_iid.png), [`training_dynamics.png`](figures/training_dynamics.png), and [`paired_score_diagnostics.png`](figures/paired_score_diagnostics.png).)*

---

## 6. Uncertainty, Limitations & Caveats

1. **Shared images and shared English answer targets (Studies 2–4):** Both clients see the exact same chest X-rays and train toward English answer targets, so cross-lingual gains in Study 4 (`EN → BN` and `BN → EN`) reflect a mix of shared visual representation learning, English answer-format calibration, and any cross-lingual transfer. These results cannot causally isolate linguistic transfer.
2. **Small test sets & wide subgroup intervals:** `200` test questions (`40` per category, `187` patients) in Studies 2–4 and `40` abnormality items in Study 1 yield wide per-category confidence intervals (e.g., `[-7.5, +27.5] pp` on Study 4 `abnormality` gap).
3. **Single-run conditional intervals vs. seed variance:** All 5,000-draw patient bootstrap intervals condition on a single training run and do not adjust for multiple comparisons. Studies 1 (`seed 42`), 3 (`seed 17`), and 4 (`seed 17`) are single-seed runs; Study 2's 3-seed replication showed between-seed variation up to `6 pp` in centralized exact-match gap.
4. **Descriptive round correlations:** Study 4's Pearson correlations between update cosine and validation changes span `12` sequentially dependent rounds and are strictly descriptive; negative cosine alone does not establish harm, and positive cosine does not rule out dilution.
5. **Automatic text metrics ≠ clinical correctness:** Normalized exact match and limited synonym matching measure lexical overlap with one dataset reference string, not clinical safety, calibration, or diagnostic accuracy.
6. **Simulated federation:** All studies run sequentially on one RTX 3070 without differential privacy, secure aggregation, or live hospital networking.

---

## 7. Repository Layout

```text
MedVQA_Bias/
├── README.md                                  # Unified plain-English + in-depth documentation (v1, v2, v3, v4)
├── .gitignore                                 # Keeps venvs, raw images, checkpoints, and private per-pair reports local
│
├── MedVQA_3070_Linux_31/                      # === Study 4 (v4 — Latest): Mechanistic FedAvg & Transfer Study ===
│   ├── agent.md                               # Strict execution, verification & privacy protocol
│   ├── medvqa_3070_final.py                   # Untouched r=16 FFA-LoRA FedAvg mechanistic script (sha256: 6f1286ea74c0...)
│   ├── logs/                                  # check.log, audit.log, run.log, execution_log.md
│   └── medvqa_3070_6f1286ea74c0/
│       ├── figures/                           # 10 aggregate 300-DPI PNGs + 10 pure vector PDFs (tracked)
│       │   └── {study_design,learning,local_vs_global,transfer,transfer_summary,
│       │        retention,updates,test_accuracy,test_consistency,test_summary}.{png,pdf}
│       └── # Local-only (gitignored, never uploaded): Detailed_results.pdf (61p w/ 200 per-pair outcomes),
│           # fed.pt, *_progress.state.gz, validation/round_00..12.state.gz, COMPLETE, .lock, .medvqa3070-py311-v3/
│
├── MedVQA_Linux_Agent/                        # === Study 3 (v3): Fast 1-epoch Central vs. Fed + Pretrained ===
│   ├── agent.md / medvqa_3070_final.py / logs/
│   └── medvqa_3070_a959235c56e0/              # COMPLETE.json, primary.json, intervals, 5 PNG/PDF pairs
│       └── # Local-only (gitignored): exact_per_pair.{csv,json}, *_progress.json, .lock, .medvqa3070-py311-v2/
│
├── BanglaMedVQA_3070/                         # === Study 2 (v2): 3-seed × 3-epoch validation-selected study ===
│   ├── BanglaMedVQA_3070.ipynb / Local_Agent_Prompt.txt / Patient_Split.csv / logs/
│   └── study3070_v2/                          # selection.json, exact/proxy intervals, checkpoints, 4 PNG/PDF pairs
│       └── # Local-only (gitignored): review_images/, figures/examples.html, predictions.json, *_e3.json, Executed_3070.ipynb, .venv/
│
├── study.py / run.py / checks.py              # === Study 1 (v1): Non-IID two-hospital Qwen3-VL QLoRA ===
├── setup.sh / requirements.txt / RUN_AGENT.md
├── data/ChestXray_Split.csv                   # Audited v1 hospital-language split
├── figures/ / logs/ / runs/                   # Study 1 aggregate figures, logs, and outputs
```

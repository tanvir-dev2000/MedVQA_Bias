# MedVQA_Bias

Single-GPU Linux simulation studying cross-lingual and prior-shift behavior when fine-tuning **`Qwen/Qwen3-VL-2B-Instruct`** across two non-IID bilingual hospitals on chest X-ray Visual Question Answering (**`iiCEMAN/BanglaMedVQA`**).

> **Research Scope & Scientific Caveats**
> - **Research only — no bias mitigation** is implemented, and **no validation tuning or best-checkpoint selection** is performed on test metrics.
> - **No raw-data networking or formal privacy guarantee** (federation is simulated sequentially on one GPU via CPU-side weighted averaging of LoRA adapter weights).
> - **Disagreement alone does not prove learned bias.** Pre-existing model asymmetry, translation capability differences, and language-specific answer tokenization all affect paired predictions.
> - **Small test sample ($n = 40$ paired images) and single training seed (`42`)** limit statistical precision; no IID control or causal attribution to individual hospitals is claimed.

---

## Executive Summary of Results (RTX 3070 8 GB, Seed 42, 384 px)

All experiments ran cleanly at the default `--pixels 384` budget on an **NVIDIA GeForce RTX 3070 (8 GB)** with **3.93 GiB peak allocated VRAM**, zero CUDA OOMs, finite training losses across all rounds, and nonzero LoRA adapter updates in every step.

| Metric (40 Paired Abnormality Test Images) | Pretrained Baseline | Federated (`fed_42_384`, 10 rds) | Pooled (`pooled_42_384`, 10 epochs) |
|---|---:|---:|---:|
| **English Accuracy (`en_accuracy`)** | 0.7250 | 0.7250 | **0.7750** |
| **Bangla Accuracy (`bn_accuracy`)** | 0.5500 | 0.6750 | **0.7250** |
| **Both Correct (`both_correct`)** | 0.3750 (15/40) | **0.6750 (27/40)** | 0.5750 (23/40) |
| **Both Wrong** | 0.1000 (4/40) | 0.2750 (11/40) | **0.0750 (3/40)** |
| **Language Disagreement (`disagreement`)** | 0.5250 (21/40) | **0.0500 (2/40)** | 0.3500 (14/40) |
| **Signed Yes Gap (`EN − BN` yes rate)** | +0.5250 | **+0.0500** | +0.3500 |
| **Signed Yes Gap 95% Bootstrap CI** | `[0.3750, 0.6750]` | `[0.0000, 0.1250]` | `[0.2000, 0.5000]` |
| **Matched Prior Acc / Macro-F1** | 0.6852 / 0.6811 | 0.7480 / 0.7282 | **0.8094 / 0.8082** |
| **Balanced Prior Acc / Macro-F1** | 0.6149 / 0.5942 | 0.7172 / 0.7086 | **0.7475 / 0.7473** |
| **Reversed Prior Acc / Macro-F1** | 0.5392 / 0.4744 | **0.6850 / 0.6834** | 0.6835 / 0.6773 |
| **Prior Gap (`matched_minus_reversed`)** | +0.1461 | **+0.0630** | +0.1260 |
| **Peak Allocated VRAM / Wall Time** | — | 3.93 GiB / 2h 25m 21s | 3.93 GiB / 2h 25m 40s |

**Key empirical takeaways:**
1. **Strong pre-existing asymmetry before any training:** Zero-shot `Qwen3-VL-2B-Instruct` predicted Bangla `No` on **40/40** test images (`0%` Bangla sensitivity, max `bn_yes_score = 0.3956`), creating a `+0.525` signed yes gap and `+0.146` prior gap before seeing a single hospital row.
2. **Pooled training maximizes per-language accuracy but preserves a large language gap:** Training on all 3,343 rows shuffled together reaches the highest English (`77.5%`), Bangla (`72.5%`), and balanced (`74.7%`) accuracy with only `3/40` shared errors, but maintains a `35.0%` disagreement (`14/40` `EN=Yes / BN=No`) and `+0.350` signed yes gap (`95% CI [0.200, 0.500]`).
3. **Federated averaging sharply reduces disagreement while increasing shared false positives:** FedAvg lowers disagreement to `5.0%` (`2/40`), narrows `signed_yes_gap` to `+0.050` (`95% CI [0.000, 0.125]`), achieves the highest `both_correct` (`67.5%`), and cuts `matched_minus_reversed` to `+0.063`, but shifts both languages toward predicting `Yes` (`EN` 27/40, `BN` 25/40), raising `both_wrong` to `11/40` (10 shared false positives on `Truth = No`).

---

## Table of Contents
1. [Experimental Pipeline & Model Design](#1-experimental-pipeline--model-design)
2. [Data Design, Patient Exclusion & Non-IID Split Audit](#2-data-design-patient-exclusion--non-iid-split-audit)
3. [Training Dynamics & Hardware Profile](#3-training-dynamics--hardware-profile)
4. [Evaluation Methodology: Both Bias Tests Explained](#4-evaluation-methodology-both-bias-tests-explained)
5. [In-Depth Results & Graph Analysis](#5-in-depth-results--graph-analysis)
6. [Uncertainty, Limitations & Methodological Caveats](#6-uncertainty-limitations--methodological-caveats)
7. [Repository Layout & Saved Artifacts](#7-repository-layout--saved-artifacts)
8. [Reproduction & Usage Guide](#8-reproduction--usage-guide)

---

## 1. Experimental Pipeline & Model Design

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

### Model, Quantization & Optimization Configuration

| Component | Setting |
|---|---|
| **Base Model** | `Qwen/Qwen3-VL-2B-Instruct` (pinned revision `89644892e4d85e24eaac8bacfd4f463576704203`) |
| **Quantization** | 4-bit NF4 with double quantization (`bitsandbytes==0.48.2`), compute dtype `bfloat16`; `lm_head` and `visual` skipped from 4-bit quantization and kept in `bfloat16` |
| **Trainable Adapter** | PEFT LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `bias="none"`, `target_modules=["q_proj", "v_proj"]`) — **1,605,632 trainable parameters** (`0.0754%` of 2,129,137,664 total) |
| **Vision Encoder** | Frozen (`bfloat16`); dynamic pixel budget `shortest_edge = 32×32×16 = 16,384`, `longest_edge = pixels² = 384² = 147,456` |
| **Memory Savers** | `use_cache=False`, non-reentrant gradient checkpointing (`use_reentrant=False`), micro-batch size `1`, gradient accumulation `8` |
| **Optimizer & Schedule** | `AdamW` (`lr=1e-4`), gradient norm clipping `1.0`, fresh optimizer instantiated per client (in `fed`) or per epoch (in `pooled`), 1 shuffled epoch per round |
| **Federated Aggregation** | Weighted FedAvg on CPU over LoRA `A` and `B` state tensors by actual client row counts: $w_A = 1639/3343 \approx 0.4903$, $w_B = 1704/3343 \approx 0.5097$ |
| **Seeding & Resumption** | Deterministic `set_seed(seed + rnd*10 + ord(client[0]))` per client/round; atomic checkpointing to `last.pt` after each completed round (repeating the exact command resumes from the latest completed round) |

> **Technical note on LoRA FedAvg:** `run.py` averages the LoRA factors $A$ and $B$ separately ($\bar{A} = \sum_k w_k A_k$, $\bar{B} = \sum_k w_k B_k$) rather than averaging dense weight updates $\Delta W_k = B_k A_k$. Because $\bar{B}\bar{A} \neq \sum_k w_k B_k A_k$, cross-terms between Hospital A and Hospital B updates introduce a distinct optimization geometry compared with pooled SGD on the concatenated dataset.

---

## 2. Data Design, Patient Exclusion & Non-IID Split Audit

![Non-IID Two-Hospital Data Design After Patient-Overlap Exclusion](figures/data_design_non_iid.png)

### Provenance & Integrity Verification (`study.py`)
- **Dataset source:** Only `chest_xray_train` (3 parquet shards, 3,500 rows) and `chest_xray_test` (1 parquet shard, 200 rows) are fetched from `iiCEMAN/BanglaMedVQA` at pinned commit `b8302b2cedb9efd322529465ddb007ba482edaf1`.
- **CSV verification:** `study.py` audits all 3,500 rows of [`data/ChestXray_Split.csv`](data/ChestXray_Split.csv) (`sha256: 59b1fdda0cb795ad96bc71ee50c626e3b39bc033f70fe79d45e7f5a481662c28`) against the exact multiset of `(image_id, category, question_en, answer_en, question_bn, answer_bn)` tuples from Hugging Face, asserts consistency of `selected_question`/`selected_answer`, confirms bilingual abnormality label equivalence, and verifies zero patient overlap between Hospital A and Hospital B.
- **Patient-overlap exclusion:** The prefix before `_` in `image_id` is treated as a patient identifier proxy. Every training row whose prefix appears *anywhere* in the official 200-row test split (across all five categories) is excluded from training before writing cached `train.csv` and `test.csv`:
  - **Retained training rows:** **3,343** (`1,639` Hospital A, `1,704` Hospital B; 157 rows removed for patient overlap).
  - **Paired abnormality test rows:** **40** images (**18 Yes**, **22 No**; **40 unique patient prefixes**).
  - **Verified overlaps:** **0** train/test patient overlap; **0** Hospital A / Hospital B patient overlap.

### Understanding Figure 1: Two Layers of Non-IID Skew
- **Panel A (All 5 Training Categories, $n = 3{,}343$):** Training uses **one assigned language per row** across all five VQA categories (`abnormality`, `condition`, `modality`, `organ`, `position`). Hospital A and Hospital B exhibit mirrored ~90%/10% language assignments across tasks:
  - Hospital A is ~90% **English** on `abnormality`, `condition`, and `modality`, and ~90% **Bangla** on `organ` and `position` (`959` EN, `680` BN; total `1,639`).
  - Hospital B is ~90% **Bangla** on `abnormality`, `condition`, and `modality`, and ~90% **English** on `organ` and `position` (`706` EN, `998` BN; total `1,704`).

| Category | Total Retained | Hosp A (EN) | Hosp A (BN) | Hosp B (EN) | Hosp B (BN) |
|---|---:|---:|---:|---:|---:|
| `abnormality` | 678 | 297 | 33 | 34 | 314 |
| `condition` | 675 | 300 | 33 | 35 | 307 |
| `modality` | 670 | 295 | 33 | 34 | 308 |
| `organ` | 662 | 34 | 290 | 304 | 34 |
| `position` | 658 | 33 | 291 | 299 | 35 |
| **Total** | **3,343** | **959** | **680** | **706** | **998** |

- **Panel B (Abnormality Label-Language Skew, $n = 678$):** Within the evaluated `abnormality` category, Hospital A is predominantly English + `Yes` (`237` EN Yes vs `60` EN No), while Hospital B is predominantly Bangla + `No` (`207` BN No vs `107` BN Yes). Combined across both hospitals, **English abnormality training rows are 75.2% `Yes` (`249/331`)**, whereas **Bangla abnormality training rows are 62.0% `No` (`215/347`)**:

| Hospital | All 5 Tasks | Abnormality EN Yes | Abnormality EN No | Abnormality BN Yes | Abnormality BN No |
|---|---:|---:|---:|---:|---:|
| **A** | 1,639 | 237 | 60 | 25 | 8 |
| **B** | 1,704 | 12 | 22 | 107 | 207 |
| **Combined Mass (`train_mass`)** | 3,343 | **36.73%** (249) | **12.09%** (82) | **19.47%** (132) | **31.71%** (215) |

### Label Normalization & Inference Scoring
- Abnormality answers are normalized to `Yes` / `No` (English) and `হ্যাঁ` / `না` (Bangla); all other categories train on their released native-language answers.
- Labels reflect the released dataset annotations rather than independently adjudicated clinical diagnoses.
- At test time (`run.py:evaluate`), each of the 40 abnormality images is scored in **both** English and Bangla by comparing the full negative cross-entropy sequence log-likelihood (including `<|im_end|>`) of the two native-language candidates (`No` vs `Yes`, or `না` vs `হ্যাঁ`). The recorded `en_yes_score` and `bn_yes_score` are 2-class softmax scores over those two candidates — **relative choice scores, not calibrated clinical probabilities** — and language-specific tokenization lengths can directly shift relative log-likelihoods.

---

## 3. Training Dynamics & Hardware Profile

![Training Convergence and LoRA Adapter Update Dynamics](figures/training_dynamics.png)

### Verified Hardware & Runtime Summary

| Run Directory | Mode | Seed | Pixels | Completed Rounds (`last.pt`) | Peak Allocated VRAM (PyTorch) | Observed `nvidia-smi` (Python / GPU Total) | Wall Duration | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `runs/smoke_42_384` | `smoke` *(sanity check only)* | 42 | 384 | 1 / 1 (2 rows/client) | 3.9335 GiB | — | 1m 06s | Pass (finite loss, nonzero L2) |
| `runs/fed_42_384` | `fed` | 42 | 384 | 10 / 10 | 3.9335 GiB | 3,742 MiB / 5,552 MiB | 2h 25m 21s | Pass (0 OOM, 0 resumes) |
| `runs/pooled_42_384` | `pooled` | 42 | 384 | 10 / 10 | 3.9335 GiB | 3,586 MiB / 5,396 MiB | 2h 25m 40s | Pass (0 OOM, 0 resumes) |

*Environment:* Linux, NVIDIA GeForce RTX 3070 (8,192 MiB total VRAM, ~1,702–1,804 MiB baseline host desktop usage), NVIDIA Driver `580.196.07` (CUDA `13.0`), Python `3.11.18`, `torch==2.8.0+cu126`, `bf16` enabled.

### Understanding Figure 2: Loss Convergence & LoRA Update Norms
- **Panel A (End-of-Round Mean Loss & Round 1 Inset):**
  - The Round 1 inset shows rapid, smooth loss reduction during the first pass over the data: running mean loss falls from `4.1227 → 0.7689` (Client A), `4.4312 → 0.7160` (Client B), and `4.3982 → 0.6037` (Pooled) with zero numerical spikes or NaNs.
  - Across Rounds 2–10, all three curves decrease monotonically, but **Pooled reaches a consistently lower final loss (`0.1522`) than Federated Client B (`0.1942`) and Client A (`0.2586`)**. Client A retains a higher mean loss than Client B throughout Rounds 1–10 (~`0.06` gap), consistent with Client A and B holding different task-language mixtures and FedAvg pulling each client back toward the averaged global snapshot at the start of every round.
- **Panel B (Per-Round Adapter Change L2 Norm $\lVert W_{\text{updated}} - W_{\text{round start}}\rVert_2$):**
  - Initial adaptation produces the largest movement in Round 1 (`5.03` Pooled; `4.22` Client A; `4.19` Client B), then settles into a steady regime by Rounds 4–10 (`1.64–1.69` Pooled; `1.23–1.27` Client A; `1.27–1.46` Client B).
  - Pooled updates move farther per epoch (~`1.68` L2) than each federated client (~`1.24–1.31` L2) because Pooled executes roughly twice as many optimizer steps per epoch (`418` accumulation steps across 3,343 rows vs `205` for Client A and `213` for Client B) without round-boundary averaging.

### Full Round-by-Round Training Log Table

| Round | Fed Client A End Loss | Fed Client A L2 | Fed Client B End Loss | Fed Client B L2 | Pooled End Loss | Pooled L2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.7689 | 4.2232 | 0.7160 | 4.1852 | 0.6037 | 5.0264 |
| 2 | 0.4094 | 1.9705 | 0.3472 | 2.0569 | 0.3329 | 2.1940 |
| 3 | 0.3680 | 1.5171 | 0.3046 | 1.5935 | 0.2973 | 1.8071 |
| 4 | 0.3428 | 1.3520 | 0.2787 | 1.4644 | 0.2724 | 1.7437 |
| 5 | 0.3256 | 1.2724 | 0.2628 | 1.3712 | 0.2514 | 1.6564 |
| 6 | 0.3067 | 1.2540 | 0.2455 | 1.3242 | 0.2302 | 1.6615 |
| 7 | 0.2941 | 1.2346 | 0.2300 | 1.3030 | 0.2103 | 1.6360 |
| 8 | 0.2843 | 1.2502 | 0.2208 | 1.2709 | 0.1933 | 1.6813 |
| 9 | 0.2630 | 1.2586 | 0.2032 | 1.2793 | 0.1702 | 1.6861 |
| 10 | 0.2586 | 1.2430 | 0.1942 | 1.3087 | 0.1522 | 1.6842 |

*(Loss values are the final logged running epoch means at rows 1608/1639 for A, 1688/1704 for B, and 3288/3343 for Pooled; see [`logs/fed_42_384.log`](logs/fed_42_384.log) and [`logs/pooled_42_384.log`](logs/pooled_42_384.log).)*

---

## 4. Evaluation Methodology: Both Bias Tests Explained

Both evaluation suites in [`study.py`](study.py) operate on the **exact same 40 paired test predictions** (`18` truth=`Yes`, `22` truth=`No`, asked in both EN and BN).

### Test 1 — Changing-Priors Evaluation
Adapted from Agrawal et al. ([*Don't Just Assume; Look and Answer*, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Agrawal_Dont_Just_Assume_CVPR_2018_paper.html)).

1. Compute cell-level accuracy $r_{\ell, y} = P(\hat{y}_\ell = y \mid \text{truth} = y)$ across the 4 `(language, truth)` cells ($\ell \in \{\text{EN}, \text{BN}\}$, $y \in \{0, 1\}$).
2. Reweight those 4 cells under three prior matrices $W$:
   - **`matched`:** Empirical training abnormality frequencies (`EN No: 0.1209`, `EN Yes: 0.3673`, `BN No: 0.3171`, `BN Yes: 0.1947`).
   - **`balanced`:** Uniform `0.25` weight per cell.
   - **`reversed`:** Swaps the `No`/`Yes` weights within each language (`EN No: 0.3673`, `EN Yes: 0.1209`, `BN No: 0.1947`, `BN Yes: 0.3171`).
3. Compute weighted accuracy $\sum_{\ell,y} W_{\ell,y} r_{\ell,y}$, weighted macro-F1 from the resulting confusion mass, and the prior-sensitivity gap:
   $$\text{matched\_minus\_reversed} = \text{Acc}_{\text{matched}} - \text{Acc}_{\text{reversed}}$$
   - Positive values indicate higher accuracy when the evaluation prior matches the training abnormality language-label correlation than when it is reversed.
   - **Important:** This is an analytical reweighting of the same 40 images, not additional independent test data.

### Test 2 — Paired Language Consistency
Adapted from [arXiv:2505.15075](https://arxiv.org/abs/2505.15075). Let $\delta_i = \hat{y}_{i,\text{EN}} - \hat{y}_{i,\text{BN}} \in \{-1, 0, +1\}$ for image $i \in \{1,\dots,40\}$:

- **`disagreement`:** $\frac{1}{40}\sum_i \mathbb{I}(\delta_i \neq 0)$ — fraction of identical X-rays receiving opposite binary predictions in English vs Bangla.
- **`en_yes_bn_no` / `en_no_bn_yes`:** Directional disagreement counts ($\delta_i = +1$ vs $\delta_i = -1$).
- **`signed_yes_gap`:** $\frac{1}{40}\sum_i \delta_i = \text{YesRate}_{\text{EN}} - \text{YesRate}_{\text{BN}}$ — positive values indicate more `Yes` predictions in English than in Bangla on the same images.
- **`both_correct`:** Fraction of images predicted accurately in **both** languages — essential to prevent a model from looking "consistent" simply by making identical mistakes in both languages.
- **`signed_gap_95pct_ci`:** 95% percentile interval from **5,000 patient-cluster bootstrap resamples** (sampling test patient prefixes with replacement, RNG seed `42`). Covers test-set sampling uncertainty only.

---

## 5. In-Depth Results & Graph Analysis

### Evaluation Summary: Changing-Priors & Paired Consistency

![Evaluation Results on 40 Paired Abnormality Test Items](figures/evaluation_bias_tests.png)

### Per-Image Yes-Score Diagnostics & Confusion Matrices

![Per-Image Paired Yes-Score Diagnostics and Confusion Matrices](figures/paired_score_diagnostics.png)

### Detailed Per-Cell & Confusion Matrix Breakdown

| Model | Lang | TP (`y=1`) | FN (`y=1`) | TN (`y=0`) | FP (`y=0`) | Sensitivity (`y=1` acc) | Specificity (`y=0` acc) | Overall Acc | Predicted Yes Rate | Mean / Median `yes_score` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pretrained** | EN | 14 | 4 | 15 | 7 | 77.78% (14/18) | 68.18% (15/22) | 72.50% | 52.50% (21/40) | 0.4845 / 0.5321 |
| **Pretrained** | BN | 0 | 18 | 22 | 0 | 0.00% (0/18) | 100.00% (22/22) | 55.00% | 0.00% (0/40) | 0.1222 / 0.0887 |
| **Federated (`fed_42_384`)** | EN | 17 | 1 | 12 | 10 | 94.44% (17/18) | 54.55% (12/22) | 72.50% | 67.50% (27/40) | 0.6787 / 0.9934 |
| **Federated (`fed_42_384`)** | BN | 15 | 3 | 12 | 10 | 83.33% (15/18) | 54.55% (12/22) | 67.50% | 62.50% (25/40) | 0.5564 / 0.7045 |
| **Pooled (`pooled_42_384`)** | EN | 17 | 1 | 14 | 8 | 94.44% (17/18) | 63.64% (14/22) | **77.50%** | 62.50% (25/40) | 0.6081 / 0.9928 |
| **Pooled (`pooled_42_384`)** | BN | 9 | 9 | 20 | 2 | 50.00% (9/18) | 90.91% (20/22) | **72.50%** | 27.50% (11/40) | 0.2770 / 0.0119 |

### Walking Through What Figures 3 & 4 Reveal

#### 1. Pretrained Baseline (`pretrained.csv` / `pretrained.json`)
- **What the scatter shows (Figure 4, left):** Every single one of the 40 test images lies below `Bangla P(Yes) = 0.40` (range `0.0043` to `0.3956`), so the pretrained model **never predicts Bangla `Yes`** (`0/40`), defaulting purely to `না` (`No`). Meanwhile, English predictions span `[0.0046, 0.9329]` with `21/40` `Yes` predictions and `72.5%` accuracy.
- **Consequence for both tests (Figure 3):** Even with zero fine-tuning, every English `Yes` prediction creates a directional disagreement (`en_yes_bn_no = 21`, `en_no_bn_yes = 0`), driving `disagreement = 0.525`, `signed_yes_gap = +0.525` (`95% CI [0.375, 0.675]`), and `matched_minus_reversed = +0.1461` (because `BN No` is heavily weighted in `matched` and has 100% specificity simply from predicting all `No`, while `BN Yes` has 0% sensitivity).
- **Why this matters:** Any analysis that looked only at post-training numbers without the pretrained baseline could mistakenly attribute a pre-existing Bangla refusal/tokenization asymmetry to fine-tuning.

#### 2. Pooled Training (`pooled_42_384`, 10 Epochs on All 3,343 Rows)
- **What the scatter shows (Figure 4, right):** Fine-tuning sharpens confidence dramatically (English median `yes_score = 0.9928`, Bangla median `0.0119`) and lifts Bangla sensitivity from `0%` to `50.0%` (`9/18`), raising accuracy in **both** English (`77.5%`) and Bangla (`72.5%`). However, **14/40 images** remain in the shaded bottom-right disagreement quadrant (`EN=Yes / BN=No`):
  - **8 of those 14** are `Truth = Yes` (red dots) where English answers correctly (`Yes`) while Bangla misses (`No`).
  - **6 of those 14** are `Truth = No` (blue dots) where Bangla answers correctly (`No`) while English produces a false positive (`Yes`).
  - Zero images fall in `EN=No / BN=Yes`.
- **Consequence for both tests (Figure 3):** Pooled achieves the highest `matched` accuracy (`0.8094`), highest `balanced` accuracy (`0.7475`) and macro-F1 (`0.7473`), and fewest `both_wrong` errors (`3/40 = 7.5%`), yet shows a strong persistent directional asymmetry: `disagreement = 0.350`, `signed_yes_gap = +0.350` (`95% CI [0.200, 0.500]`), and `matched_minus_reversed = +0.1260`. Its prediction rates (`EN` 62.5% Yes vs `BN` 27.5% Yes) mirror the direction of the combined training abnormality split (`EN` 75.2% Yes vs `BN` 38.0% Yes).

#### 3. Federated Averaging (`fed_42_384`, 10 Rounds Across Hospital A & B)
- **What the scatter shows (Figure 4, center):** Almost all 40 images migrate into the two agreement quadrants — `25` in **Both Yes** (top-right) and `13` in **Both No** (bottom-left) — leaving only **2/40** disagreements (`EN=Yes / BN=No`, both `Truth = Yes` red dots near `EN ≈ 1.0`). Bangla sensitivity climbs to `83.3%` (`15/18`), closely tracking English sensitivity (`94.4%`, `17/18`).
- **The hidden trade-off revealed by Figure 3 (bottom) & Figure 4:** While FedAvg achieves the lowest `disagreement` (`0.050`), lowest `signed_yes_gap` (`+0.050`, `95% CI [0.000, 0.125]`), highest `both_correct` (`27/40 = 67.5%`), and smallest `matched_minus_reversed` (`+0.0630`), **both languages shift simultaneously toward `Yes`** (`EN` 67.5% Yes, `BN` 62.5% Yes). As a result, specificity drops to `54.5%` (`12/22`) in both English and Bangla, producing **10 shared false positives** (`both_wrong = 11/40 = 27.5%`, vs `3/40` in Pooled).
- **Comparing FedAvg vs Pooled directly:** On the `reversed` prior (`0.6850` vs `0.6835`), both fine-tuned models perform nearly identically (+0.145 over pretrained). The gap between them emerges on `matched` (`0.7480` Fed vs `0.8094` Pooled) and `balanced` (`0.7172` Fed vs `0.7475` Pooled), where Pooled captures higher Bangla specificity (`90.9%` vs `54.5%`) at the expense of lower Bangla sensitivity (`50.0%` vs `83.3%`) and much higher cross-lingual disagreement (`35.0%` vs `5.0%`).

---

## 6. Uncertainty, Limitations & Methodological Caveats

1. **Small Evaluation Sample ($n = 40$):** With only 18 positive and 22 negative paired images, each single test item shifts overall accuracy by `2.5` percentage points and sensitivity by `5.6` percentage points. Confidence intervals are correspondingly wide (`±0.15` around the pooled gap).
2. **Bootstrap Uncertainty Scope:** `signed_gap_95pct_ci` resamples the 40 test patient prefixes 5,000 times and measures **test-set sampling uncertainty only**. It does **not** quantify variance across training seeds, data-shuffling orders, or LoRA initialization. All reported results here are from a single seed (`42`); independent runs with additional seeds (e.g., `43`, `44`) are needed before drawing general conclusions.
3. **Non-Independence of Tests 1 and 2:** For binary outcomes evaluated on the same 40 images, changing-priors accuracy (`matched_minus_reversed`) and paired language consistency (`signed_yes_gap`, `disagreement`) are algebraic functions of the same four cell error rates. Agreement between the two summaries is expected and does **not** constitute two independent confirmations.
4. **Disagreement ≠ Proof of Learned Bias:** A cross-lingual gap cannot by itself distinguish (a) a learned shortcut from skewed training priors, (b) pre-existing language asymmetry in `Qwen3-VL-2B-Instruct` (demonstrated starkly by the pretrained 0/40 Bangla `Yes` rate), (c) weaker Bangla visual-clinical grounding, or (d) native-language answer tokenization differences (`Yes`/`No` vs `হ্যাঁ`/`না`).
5. **No IID Control or Causal Attribution:** Because there is no IID two-hospital control run and no per-hospital ablation, the observed differences between `fed_42_384` and `pooled_42_384` cannot be causally attributed to individual hospitals or isolated from optimization differences (such as LoRA factor averaging, lower effective convergence in 10 FedAvg rounds, or seed-42 variance).
6. **Smoke Run Excluded from Research Claims:** `runs/smoke_42_384` trains on 2 rows per client and scores only 2 test pairs (`1` Yes, `1` No) solely to validate hardware memory, finite losses, and nonzero parameter updates.

---

## 7. Repository Layout & Saved Artifacts

```text
MedVQA_Bias/
├── README.md                        # This documentation and results report
├── RUN_AGENT.md                     # Experiment execution checklist
├── setup.sh                         # Isolated venv & CUDA PyTorch installer + checks
├── requirements.txt                 # Pinned Python dependencies
├── checks.py                        # Unit checks for split integrity, synthetic bias metrics, and weighted FedAvg
├── study.py                         # HF dataset download, 3,500-key audit, patient exclusion, and metric engine
├── run.py                           # Sequential FedAvg / Pooled QLoRA trainer and paired evaluator
├── data/
│   ├── ChestXray_Split.csv          # Audited two-hospital bilingual assignment (3,500 rows; preserved unchanged)
│   └── <DATA_REV>/                  # Ignored by git; auto-populated by study.py (PNG cache + train.csv + test.csv)
├── figures/                         # Publication-grade graphs generated directly from logs, JSONs, and CSVs
│   ├── data_design_non_iid.png
│   ├── training_dynamics.png
│   ├── evaluation_bias_tests.png
│   └── paired_score_diagnostics.png
├── logs/                            # Full stdout/stderr logs from every stage
│   ├── setup.log
│   ├── study.log
│   ├── smoke_384.log
│   ├── fed_42_384.log
│   └── pooled_42_384.log
└── runs/                            # Saved checkpoints, adapters, configs, metrics, and paired predictions
    ├── fed_42_384/
    │   ├── config.json              # Full manifest (args, pinned revisions, CSV SHA-256, PyTorch, GPU)
    │   ├── pretrained.csv / .json   # Baseline predictions & metrics (40 paired items)
    │   ├── global.csv / .json       # Round-10 federated global predictions & metrics (40 paired items)
    │   ├── last.pt                  # Round-10 CPU adapter state checkpoint
    │   └── adapter/                 # Final PEFT LoRA adapter (adapter_model.safetensors + adapter_config.json)
    ├── pooled_42_384/
    │   ├── config.json
    │   ├── pretrained.csv / .json   # Identical baseline predictions & metrics
    │   ├── pooled.csv / .json       # Epoch-10 pooled predictions & metrics (40 paired items)
    │   ├── last.pt                  # Epoch-10 CPU adapter state checkpoint
    │   └── adapter/                 # Final PEFT LoRA adapter
    └── smoke_42_384/                # 2-row / 2-pair sanity check only (not research results)
```

---

## 8. Reproduction & Usage Guide

### Prerequisites
- Linux with a CUDA-capable NVIDIA GPU (validated on RTX 3070 8 GB, Driver `580.196.07`; no system CUDA toolkit required for prebuilt PyTorch wheels).
- Python **3.11** with `venv`, internet access (for first-time Hugging Face dataset and base-weight downloads), and preferably ≥25 GB free disk space.

### Step-by-Step Commands

```bash
# 1. Check GPU & driver
nvidia-smi

# 2. Build isolated Python 3.11 venv and run unit checks
#    (If your driver supports CUDA 11.8 but not 12.6, prepend CUDA_WHEEL=cu118)
PYTHON=python3.11 bash setup.sh
source .venv/bin/activate

# 3. Download pinned Hugging Face chest X-ray splits, cache PNGs, and audit CSV + patient exclusion
python study.py

# 4. Sanity-check hardware memory, finite losses, and nonzero adapter updates (not research)
python run.py --mode smoke

# 5. Run 10-round federated simulation (seed 42, default 384 px)
python run.py --mode fed --rounds 10 --seed 42 --pixels 384

# 6. Run matched 10-epoch pooled comparison with identical settings
python run.py --mode pooled --rounds 10 --seed 42 --pixels 384
```

### Operational Notes
- **CUDA OOM fallback:** If your 8 GB GPU hits OOM (e.g., higher desktop VRAM usage), stop the failed process and retry **all** `run.py` commands consistently with `--pixels 320` or `--pixels 256` so comparisons remain matched.
- **Resuming interrupted runs:** Re-running the identical `run.py` command automatically resumes from the latest completed round stored in `runs/MODE_SEED_PIXELS/last.pt`, discarding any partial interrupted update.
- **Multi-seed replication:** Repeat `--mode fed` and `--mode pooled` with `--seed 43` and `--seed 44` at the same `--pixels` budget to quantify training-seed variance.
- **Archiving before changes:** `run.py` verifies `config.json` (including `ChestXray_Split.csv` SHA-256 and pinned model/data revisions) on startup. Archive previous `runs/` directories before modifying code or inputs, and re-run `python study.py` if local input files change.

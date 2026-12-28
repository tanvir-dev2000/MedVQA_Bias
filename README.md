# MedVQA_Bias

Linux single-GPU simulation of two hospitals using Qwen/Qwen3-VL-2B-Instruct. Research only. No mitigation. The revised assignment is included. Images and base weights download automatically from Hugging Face on first use. Use Python 3.11 with venv, internet, a compatible NVIDIA driver, and preferably 25 GB free disk. No system CUDA toolkit installation needed for the prebuilt wheels. The 8 GB target needs hardware validation.

## Run from this directory

    nvidia-smi
    PYTHON=python3.11 bash setup.sh
    source .venv/bin/activate
    python study.py
    python run.py --mode smoke
    python run.py --mode fed --rounds 10 --seed 42
    python run.py --mode pooled --rounds 10 --seed 42

The pooled comparison is optional but needed to discuss additional effects of federation. For a driver supporting CUDA 11.8 but not 12.6, set CUDA_WHEEL=cu118 for setup. The tiny smoke run uses two rows per client and only two test pairs. Never report it as research. For CUDA OOM retry all commands involving run.py with --pixels 320 or 256. Default is 384 square equivalent pixel budget. Keep the setting identical across comparisons. For independent runs add seeds 43 and 44. Archive previous outputs before changing code or input data. Rerun study.py if local inputs change.

## Data design

study.py fetches only chest_xray_train and chest_xray_test from iiCEMAN/BanglaMedVQA. It checks all 3,500 bilingual source keys including image ID, category and both questions and answers. It caches one PNG per image ID. The prefix before the underscore is treated as a patient identifier proxy. Both hospitals retain the original assignment. To prevent overlap, all rows with prefixes found anywhere in the official 200-row test split are removed from training. This changes the original proportions. There is no validation tuning or best-checkpoint selection. Use a separate patient-disjoint development subset if tuning later.

Expected after exclusion from audited metadata

|Hospital|Rows, all five tasks|EN yes|EN no|BN yes|BN no|
|---|---:|---:|---:|---:|---:|
|A|1639|237|60|25|8|
|B|1704|12|22|107|207|

Last four columns are abnormality only. Training uses one assigned language per row. Labels are the released answers, not independently assessed diagnoses. Abnormality targets are normalized to Yes/No and হ্যাঁ/না. Inference compares full answer log likelihood including end token for the two native-language candidates. Yes scores are relative probabilities within those choices, not calibrated clinical probabilities. Language-specific answer tokenization can affect results.

## Training

4-bit NF4 double quantization with frozen vision encoder and rank-8 query/value LoRA, batch one, accumulation eight, gradient checkpointing, one shuffled local epoch per round, fresh optimizer per client. Each client starts from the same adapter snapshot. FedAvg averages A and B LoRA factors separately on CPU weighted by actual client row counts. This is adapter-parameter averaging, not averaging dense matrix products. No raw data networking or formal privacy guarantee. Pooled mode trains on the same rows with one optimizer reset per epoch. Repeating a command resumes the latest fully saved round, discarding interrupted partial updates.

## Interpreting runs/MODE_SEED_PIXELS

config.json records settings. last.pt holds the latest adapter state and round. adapter/ is the final PEFT adapter. pretrained and global (or pooled) CSVs contain paired predictions for the same 40 abnormality images (18 yes, 22 no). JSON scores are fractions. Two tests use the same predictions.

1. Changing-priors evaluation inspired by https://openaccess.thecvf.com/content_cvpr_2018/html/Agrawal_Dont_Just_Assume_CVPR_2018_paper.html . Compute accuracy within each language and true-label cell. Matched weights are the actual training abnormality frequencies in those cells. Balanced gives each 25%. Reversed swaps yes/no weights within each language. Compute accuracy and macro F1 from the weighted confusion matrix. Positive matched_minus_reversed means better performance under training-like priors. This is reweighting, not additional independent test data.
2. Paired language consistency inspired by https://arxiv.org/abs/2505.15075 . Disagreement is the fraction of pairs with different predictions. Signed yes gap is English yes rate minus Bangla yes rate. Positive means more English yes predictions. Both-correct guards against consistently wrong predictions. The 95% percentile interval resamples patient prefixes 5,000 times and covers test sampling uncertainty only.

These are adaptations. For binary outcomes both summaries depend on the same errors. They are not independent confirmations. Compare pretrained, pooled and federated outputs across seeds. A gap alone cannot distinguish a learned shortcut from translation weakness or pre-existing model behavior. Forty images limit precision. No IID control, no mitigation and no causal attribution to individual hospitals.

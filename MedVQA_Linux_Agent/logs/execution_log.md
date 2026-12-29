# MedVQA_Linux_Agent (`medvqa_3070_final.py`) — Execution & Diagnostics Log

## 1. Execution Summary
- **Script:** `MedVQA_Linux_Agent/medvqa_3070_final.py` (`RUN_ID = a959235c56e0`)
- **Output directory:** `MedVQA_Linux_Agent/medvqa_3070_a959235c56e0`
- **Hardware:** NVIDIA GeForce RTX 3070 (8 GB), Driver `580.196.07` (CUDA `13.0`), 31 GiB system RAM, 176 GB free disk
- **Python & Private Venv:** Python `3.11.18` → auto-bootstrapped `.medvqa3070-py311-v2` (`torch==2.6.0+cu124`, `transformers==4.51.3`, `tokenizers==0.21.4`, `huggingface-hub==0.34.4`, `accelerate==1.6.0`, `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==19.0.1`, `pillow==11.3.0`, `matplotlib==3.10.3`, `psutil==7.0.0`, `safetensors==0.5.3`, `pip check` clean)

## 2. Commands Run & Timings
1. **GPU & Environment Check (`--check`):**
   - Log: `MedVQA_Linux_Agent/logs/check.log`
   - Result: Exit `0` in `1m 50s` — `NVIDIA GeForce RTX 3070 CUDA 12.4 6.27 of 7.65 GiB free. FP16 passed.`
2. **Dataset & Schedule Audit (`--audit`):**
   - Log: `MedVQA_Linux_Agent/logs/audit.log`
   - Result: Exit `0` in `39s` — Exact `SPLIT_SHA` verified (`72fa7e598f36d4c7a6bdda7c553b6f24dd96e87bbc81f47d57a8e2d12f354aa7`), `3,009` fit / `334` val / `200` test, `756` disjoint minibatch updates per path.
3. **Full Training, Evaluation & Figure Generation:**
   - Log: `MedVQA_Linux_Agent/logs/run.log`
   - Start → End: `2026-12-30T00:59:51+06:00` → `2026-12-30T01:18:45+06:00` (**`18m 54s`**, exit `0`)
   - Vision pre-extraction: `1,253` train+val + `191` test images encoded in `64s` (`peak 1.29 GiB`).
   - Loss parity assertion (`check_loss`): exact match (`bn: 1.3937064409255981`, `en: 0.7141126990318298`).
   - `central` training: 12/12 blocks (`309.91s`), val loss `en 0.5643`, `bn 0.6091`, peak allocated **`3.1331 GiB`**.
   - `fed` training: 12/12 rounds (`314.83s`), val loss `en 0.5710`, `bn 0.6500`, peak allocated **`3.1331 GiB`**.
   - Evaluation: `600` paired predictions (`pretrained`, `central`, `fed` × 200 test questions), `COMPLETE.json` written, 5 PNG/PDF figure pairs generated.

## 3. Problems / Warnings Log
- **Errors encountered:** **0** (zero crashes, zero CUDA OOMs, zero allocator retries, zero activation offload triggers, zero NaN/Inf losses, zero code edits required to `medvqa_3070_final.py`).
- **System Python selection:** Host default `python3` is `3.14.4`, so `medvqa_3070_final.py` was invoked with local Python `3.11.18` (`/home/tanvi/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11`) as required by its Python `3.10–3.12` guard.
- **Benign PyTorch notice:** `UserWarning: Flash Attention defaults to a non-deterministic algorithm` under `torch.use_deterministic_algorithms(True, warn_only=True)` during SDPA backward — expected and harmless.

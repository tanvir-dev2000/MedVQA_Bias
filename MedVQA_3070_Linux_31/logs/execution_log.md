# Execution Log — Study 4 (`MedVQA_3070_Linux_31`)

## Environment & Integrity Verification

- **Date:** `2026-12-31` (`+06:00` local / `2026-12-30` UTC)
- **Script:** `medvqa_3070_final.py`
- **SHA-256 Verified:** `6f1286ea74c0f10d91bc57890680043987c3912457d93044180c3cd8d860c173` (`OK`, untouched)
- **Run Folder:** `medvqa_3070_6f1286ea74c0/`
- **GPU:** `NVIDIA GeForce RTX 3070` (8 GB VRAM, Driver `580.196.07`, CUDA `12.4` wheel / CUDA `13.0` driver)
- **Python Environment:** Host default `/usr/bin/python3` was `3.14.4`, so uv-managed 64-bit CPython `3.11.18` was placed first in `PATH` to bootstrap `.medvqa3070-py311-v3` with `torch==2.6.0+cu124`, `transformers==4.51.3`, `numpy==1.26.4`, `pandas==2.2.3`, `matplotlib==3.10.3`, and `pypdf==6.1.1` (`No broken requirements found.`).

## Stage Timings & Exit Codes

| Stage | Command | Duration | Exit Code | Key Output / Verification |
|---|---|---:|---:|---|
| 1. Check & Venv Bootstrap | `python3.11 -u medvqa_3070_final.py --check` | `1m 28s` | `0` | `NVIDIA GeForce RTX 3070 CUDA 12.4 6.24 of 7.65 GiB free. FP16 passed.` (`logs/check.log`) |
| 2. Split & Schedule Audit | `python3.11 -u medvqa_3070_final.py --audit` | `24s` | `0` | `Excluded: {'rows': 157, 'patients': 36}` · `3009 fit, 334 validation, 200 test. 756 updates per path.` (`logs/audit.log`) |
| 3. Full 12-Round Run | `python3.11 -u medvqa_3070_final.py` | **`1h 46m 06s`** | `0` | 12 rounds FedAvg + 5-checkpoint per-round validation + 200-pair Pretrained & FedAvg test eval + 21 output files (`logs/run.log`) |
| 4. Output Verification | `agent.md` verification block | `<1s` | `0` | `Verified 10 PNGs at 300 DPI, 10 vector PDFs and the 61-page detailed report.` |

## Problems, Warnings & Memory Diagnostics

- **Errors encountered:** **0** (no source patches, no retries, no restarts required).
- **Peak memory (exact label from `Detailed_results.pdf`, page 1):** `Peak allocated by PyTorch in final worker: 3.137 GiB` (`3,212.65 MiB` allocated, `3,520.0 MiB` peak reserved, `8,602.91 MiB` peak host RSS).
- **OOMs / Allocator Retries / Activation Offload:** `0` OOMs, `0` allocator retries, `Offload used: No` across all 12 rounds.
- **Gradient & Aggregation Checks:** `63 / 63` nonzero gradient steps per client in all 12 rounds; FP32-vs-FP64 averaging rounding L2 ranged from `1.22e-07` (Round 1) to `4.62e-07` (Round 12).
- **Warnings logged:** One benign PyTorch warning on initial SDPA backward under `torch.use_deterministic_algorithms(True, warn_only=True)`:
  `UserWarning: Flash Attention defaults to a non-deterministic algorithm. To explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False).`
- **Undefined statistics check (`Detailed_results.pdf`, all 61 pages):** Zero `undefined`, `NaN`, or `Inf` statistics. Every round (Rounds 1–12) had finite update cosines (`0.2458`–`0.3711`), finite cancellation (`0.1713`–`0.2107`), `12/12` valid rounds for descriptive Pearson correlations, and `5,000/5,000` valid bootstrap draws for retention (`159–202` BN eligible pairs across `84–93` patients; `155–209` EN eligible pairs across `85–95` patients). Em-dashes (`—`) appear only at Round 0 (pretrained) for client-specific columns (`A local`, `B local`, `Half own`) where no client update exists yet.
- **Visual & Content Audit:** All 10 300-DPI PNG figures (`study_design`, `test_accuracy`, `test_consistency`, `local_vs_global`, `transfer`, `retention`, `updates`, `learning`, `test_summary`, `transfer_summary`) were inspected directly for clipping, missing labels, illegible text, and unexplained gaps — all 10 rendered cleanly. All 200 test-pair outcomes were verified across pages 52–61 of `Detailed_results.pdf`.

## Local-Only / Privacy Exclusions

Per `agent.md`, no CSV or JSON result exports were created, `medvqa_3070_6f1286ea74c0/figures/` remains limited to the exact 21 expected files on disk, and all private/local artifacts (`fed.pt`, `*.state.gz`, `validation/`, `Detailed_results.pdf`, `COMPLETE`, `.lock`, `.medvqa3070-py311-v3/`) are excluded from Git via the root `.gitignore`.

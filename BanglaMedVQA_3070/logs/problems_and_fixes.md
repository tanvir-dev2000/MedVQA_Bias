# BanglaMedVQA_3070 — Problem, Fix & Execution Log

## 1. Error Encountered & Resolved

### Issue 1: Cell 6 (`AssertionError: pixel`) during `Patient_Split.csv` verification
- **Timestamp:** `2026-12-29T01:29:08+06:00` (Run 1, duration `3m 04s`, exit code `1`)
- **Run log:** `BanglaMedVQA_3070/logs/nbconvert_run1.log`
- **Failing cell:** Cell 6 (`In[3]`, line 54):
  ```python
  for col in ['image_id','patient','pixel','category']:
      assert actual[col].eq(split.loc[actual.index,col]).all(),col
  # AssertionError: pixel
  ```
- **Diagnostics:**
  - `image_id` and `patient` matched `3,700 / 3,700` rows.
  - Across all 3,700 rows of `iiCEMAN/BanglaMedVQA` (pinned revision `b8302b2cedb9efd322529465ddb007ba482edaf1`), `3,685` rows are stored as `('L', 'PNG')` and **15 rows** (4 unique images, including `00014223_009`, `00011322_006`, `00002857_000`, `00003400_003`) are stored as `('RGBA', 'PNG')`.
  - Hashing `Image.open(io.BytesIO(raw)).tobytes()` (before `.convert('L')`) matched **`3,700 / 3,700`** rows in `Patient_Split.csv` (`orig_match = 3700`), whereas hashing after `.convert('L')` matched only `3,685 / 3,700` (`mismatches = 15`, all `RGBA` PNGs).
- **Fix applied:**
  - Patched Cell 6 in `BanglaMedVQA_3070/BanglaMedVQA_3070.ipynb` to hash `im_raw = Image.open(io.BytesIO(raw))` via `im_raw.tobytes()` and then convert `im = im_raw.convert('L')` before resizing to `280×280` for `images[i]`.
  - **Zero protocol changes:** `Patient_Split.csv` was NOT edited (`sha256: 72fa7e598f36d4c7a6bdda7c553b6f24dd96e87bbc81f47d57a8e2d12f354aa7`), and model visual inputs (`280×280` grayscale converted to RGB), splits, seeds, precision, and training loop were preserved identically.

---

## 2. Notable Observations (Non-Fatal, Left Unaltered)

### Observation A: Overlapping Sliding-Window Loop in Cell 10 (`update`)
- Cell 10 iterates `for j in range(len(rows)): part = rows[j:j+B]` (`B = 4`) rather than stepping by `B` (`range(0, len(rows), B)`).
- This processes ~4× overlapping windows per round (~429,000 total forward/backward passes across 6 runs), explaining why the pilot estimated `9.43` hours and the full run took **`9h 18m 44s`**.
- **Action taken:** Left strictly untouched to obey `Local_Agent_Prompt.txt` (*"Never silently change splits, seeds, precision or training protocol"*). Documented transparently for reproducibility.

### Observation B: Benign Headless Warnings
- `TqdmWarning: IProgress not found` in Cell 6 (standard under headless `nbconvert` without `ipywidgets`).
- `hf_xet` not installed in Cell 8; `huggingface_hub` fell back cleanly to regular HTTP and downloaded `Qwen/Qwen2-VL-2B-Instruct` in `45s`.

---

## 3. Verified Successful Run Summary (Run 2)
- **Command:**
  ```bash
  umask 077 && cd /home/tanvi/repos/MedVQA_Bias/BanglaMedVQA_3070 && source .venv/bin/activate && export CUDA_VISIBLE_DEVICES=0 && jupyter nbconvert --to notebook --execute BanglaMedVQA_3070.ipynb --ExecutePreprocessor.kernel_name=medvqa3070v2 --ExecutePreprocessor.timeout=-1 --output Executed_3070.ipynb
  ```
- **Log:** `BanglaMedVQA_3070/logs/nbconvert_run2.log`
- **Wall-clock time:** `2026-12-29T01:31:18+06:00` → `2026-12-29T10:50:02+06:00` (**`9h 18m 44s`**, exit code `0`)
- **GPU & VRAM:** NVIDIA GeForce RTX 3070 8 GB (Driver `580.196.07`, CUDA `13.0`), `5.97 GiB` free at Cell 4 start, pilot peak allocated **`4.37 GiB`** (`nvidia-smi` live Python process ~`4,964 MiB`, total GPU ~`6,562–6,657 / 8,192 MiB`, `92–94%` utilization, `79–80°C`).
- **Errors during training/eval:** **0** (no CUDA OOMs, no NaN/Inf losses, no interrupted rounds or resumes required).
- **Verified artifacts in `study3070_v2/`:**
  - 6 completed runs × 36 rounds × 3 validation epochs (`central_{17,43,89}`, `fed_{17,43,89}`)
  - Shared selected epoch: **Epoch 3** (`selection.json`: mean val loss E1 `0.4884` → E2 `0.4515` → E3 `0.4178`)
  - `predictions.json`: `1,200` paired records (`200` unique `uid`s × 2 arms × 3 seeds, `0` duplicates) — kept local/private per notebook policy
  - Aggregate JSONs: `exact_intervals.json`, `exact_seeds_fraction.json`, `proxy_intervals.json`, `proxy_seeds_fraction.json`, `selection.json`, plus 6 per-run train logs
  - Figures: `central.{png,pdf}`, `fed.{png,pdf}`, `comparison.{png,pdf}`, `differences.{png,pdf}`, plus `examples.html` (kept local/private per notebook policy)

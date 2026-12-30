# Run the BanglaMedVQA experiment on Linux

Run the included `medvqa_3070_final.py` on one NVIDIA RTX 3070 with 8 GB VRAM. Stay with the job through the final report checks. Run the full experiment once. If interrupted, resume the same run. Do not change the source, evaluation rules, split, seed, or hyperparameters.

## Prepare the machine

Work from the writable directory containing both extracted files. Use Bash as the current user. Keep the session alive for a long GPU job. Use an existing persistent terminal such as tmux when working remotely. Check free RAM, disk space and temporary storage before starting. The first run needs network access for the pinned packages, model and dataset. The model and dataset alone total roughly 6 GB. Allow additional space for the CUDA wheels, virtual environment, caches and temporary images.

Use 64-bit Python 3.11 if available. The script also accepts Python 3.10 and 3.12. It creates a private virtual environment in the current directory and installs PyTorch 2.6.0 with CUDA 12.4 and its other dependencies. Do not install global packages, replace drivers, use sudo or stop other users' processes. Keep the same Python version and GPU when resuming.

## Start or resume

Run this block in Bash from the extracted directory. It verifies the exact script, selects Python, checks CUDA, audits the patient split, and launches training only after both checks pass. If the matching run is already complete, proceed to verification without retraining.

```bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1
script=medvqa_3070_final.py
expected=6f1286ea74c0f10d91bc57890680043987c3912457d93044180c3cd8d860c173
printf '%s  %s\n' "$expected" "$script" | sha256sum --check -
run="medvqa_3070_${expected:0:12}"
test -w .
df -h . "${TMPDIR:-/tmp}" "${HF_HOME:-$HOME}" 2>/dev/null || df -h .
free -h
py=""
candidates=(python3.11 python3.10 python3.12 python3)
for existing in .medvqa3070-py{311,310,312}-v3; do
    if [[ -f "$existing/installed-${expected:0:12}" && -x "$existing/bin/python" ]]; then
        candidates=("$existing/bin/python")
        break
    fi
done
for candidate in "${candidates[@]}"; do
    if command -v "$candidate" >/dev/null && "$candidate" -c '
import sys, venv, ensurepip
sys.exit(0 if sys.maxsize > 2**32 and (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)
' 2>/dev/null; then
        py="$candidate"
        break
    fi
done
if [[ -z "$py" ]]; then
    echo "Need 64-bit Python 3.10–3.12 with venv and ensurepip." >&2
    exit 1
fi
"$py" --version
if [[ -f "$run/COMPLETE" ]]; then
    echo "Existing completion marker found. Verify the outputs."
else
    gpu_check=$("$py" -u "$script" --check) || { printf '%s\n' "$gpu_check"; exit 1; }
    printf '%s\n' "$gpu_check"
    if [[ "$gpu_check" != *"RTX 3070"* || "$gpu_check" != *"FP16 passed"* ]]; then
        echo "Check the assigned GPU and CUDA support before training." >&2
        exit 1
    fi
    "$py" -u "$script" --audit
    "$py" -u "$script"
fi
```

Confirm that the GPU check identifies the intended card and prints `FP16 passed`. If another card is visible as GPU 0, select the correct device through the existing Linux GPU allocation before training. Respect any scheduler restrictions. The audit must show 3,009 training pairs, 334 validation pairs, 200 test pairs and 756 optimizer steps per client across the entire run. Stop on any failure.

## Preserve the study design

- Use Qwen2-VL-2B-Instruct with FFA-LoRA, rank 16, alpha 32 and scale 2. Freeze the FP16 backbone, vision encoder and random A matrices. Train only the 229,376 FP32 B parameters in the last eight decoder layers' query and value projections.
- Hospital A uses Bangla and Hospital B uses English. The clients see the same images and English answer targets. Both start each round from the same global adapter. Keep equal-weight FedAvg, seed 17, learning rate 0.0005 and effective local batch size 4.
- Each client makes one pass through 3,009 pairs divided across 12 rounds. Exclude centralized training and independent full-epoch client baselines.
- Monitor both local paths, the half-weight controls, and the merged model. The preceding global validation scores supply the next incoming scores. Evaluate only pretrained and final FedAvg on the test set. Never tune from test results.

## Recover safely

- If interrupted, confirm the previous process has stopped and repeat the launch block from the same directory. Preserve the virtual environment, `fed.pt`, validation states, test progress and lock file. Incomplete work may repeat from the last committed round.
- The script already attempts activation offloading on CUDA memory failure. If memory is still insufficient, check available GPU and system memory. After resolving contention, use `"$py" -u "$script" --offload` from the same Bash session. Offloading uses more system RAM. It cannot move the decoder weights off the GPU.
- For connection errors, restore connectivity and retry with the existing caches. If a lock is held, wait for the existing run. Never start a second worker manually.
- For a checksum mismatch, unexplained nonfinite value, persistent memory error or failed assertion, preserve all state and report the command, last completed round, error and traceback. Do not bypass checks, silently patch the experiment or fabricate missing results.

## Verify the finished run

From the same directory, run the following block. It reads the results without launching the experiment. Keep the result folder limited to the 21 expected files.

```bash
set -euo pipefail
run=medvqa_3070_6f1286ea74c0
test -f "$run/COMPLETE"
test -s "$run/fed.pt"
for r in {00..12}; do
    test -s "$run/validation/round_$r.state.gz"
done
for mode in pretrained fed; do
    test -s "$run/${mode}_progress.state.gz"
done
checker=""
for venv in .medvqa3070-py{311,310,312}-v3; do
    if [[ -f "$venv/installed-6f1286ea74c0" && -x "$venv/bin/python" ]]; then
        checker="$venv/bin/python"
        break
    fi
done
test -n "$checker"
"$checker" -I - "$run/figures" <<'PY'
import sys
from pathlib import Path
from PIL import Image
from pypdf import PdfReader

folder = Path(sys.argv[1])
stems = """study_design test_accuracy test_consistency local_vs_global
transfer retention updates learning test_summary transfer_summary""".split()
expected = {f"{stem}.{ext}" for stem in stems for ext in ("png", "pdf")}
expected.add("Detailed_results.pdf")
found = {p.name for p in folder.iterdir()}
assert found == expected, (sorted(expected - found), sorted(found - expected))
for name in sorted(expected):
    path = folder / name
    assert path.is_file() and path.stat().st_size > 0, name
    if path.suffix == ".png":
        with Image.open(path) as image:
            assert image.format == "PNG" and all(abs(d - 300) < 0.1 for d in image.info["dpi"]), name
            image.verify()
    else:
        with path.open("rb") as stream:
            pdf = PdfReader(stream)
            assert len(pdf.pages) == (61 if name == "Detailed_results.pdf" else 1), name
            for page in pdf.pages:
                assert page.extract_text().strip(), name
                objects = page["/Resources"].get("/XObject")
                if objects is not None:
                    assert all(obj.get_object().get("/Subtype") != "/Image"
                               for obj in objects.get_object().values()), name
print("Verified 10 PNGs at 300 DPI, 10 vector PDFs and the 61-page detailed report.")
print(folder.resolve())
PY
```

Inspect all ten figures and tables for clipping, missing labels, illegible text and unexplained gaps. Check the detailed report for all 12 rounds, directional transfer, validation loss, retention denominators, update alignment, language gaps, patient intervals and the 200 test-pair outcomes. If visual inspection is unavailable, state that limitation separately from the automated checks.

## Report back

Give the absolute results path, completion status, GPU, elapsed time if measured, peak memory as labeled in the report, verified file counts and any warnings. Summarize actual pretrained and final test performance, both transfer directions, and how dilution and partner contributions compare. Distinguish accuracy percentage points from loss reductions. Mention undefined statistics. Treat correlations as descriptive and patient intervals as conditional on this single run. Shared images and answer targets limit causal claims about language transfer.

Keep the experiment local. Do not upload images, patient information, predictions or checkpoints. Do not create CSV or JSON result exports. If the run fails, report what remains incomplete.

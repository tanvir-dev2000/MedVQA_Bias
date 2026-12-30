"""BanglaMedVQA for one NVIDIA RTX 3070 8 GB. One federated epoch, seed 17.

Linux: python3.11 -u medvqa_3070_final.py
Windows PowerShell: py -3.11 medvqa_3070_final.py
Run from a writable folder with a current NVIDIA driver, Python 3.10-3.12 and internet.
The first run creates a local virtual environment. No global pip changes.
Use --audit to check the data only, --check to test CUDA without downloading the data.
Re-run the same file in the same folder to continue at completed block boundaries.
Keep all outputs private. Cached images and embeddings are in a temporary directory.
The two logical clients see paired translations of the SAME images and English targets.
Each client restarts AdamW every round. This is block-streaming FedAvg
with local AdamW, fixed random A and trainable B (FFA-LoRA),
alpha=32, rank=16, final eight decoder Q/V projections. No differential privacy.
Measure paired validation performance before and after merging and against
half-weight client controls. The previous global is the next round's start.
Test only pretrained and final FedAvg. Exact match measures answer wording.
Question language is assigned by client. Shared images and answers, translation
quality and prompt lengths can all influence apparent transfer. This is a simulation.
After a successful run, figures/ contains 10 PNGs, 10 vector PDFs and Detailed_results.pdf.
Internal recovery files can contain model answers. Do not publish them.
The Hugging Face download cache persists separately. No CSV or JSON result exports.
A single seed measures no between-training uncertainty. Never use test scores for tuning.
"""

import argparse
import gc
import gzip
import hashlib
import importlib.metadata as metadata
import io
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import unicodedata
import zlib
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path


def alignment(delta_a, delta_b, global_delta):
    """FP64 diagnostics for actual displacements from the same global adapter."""
    import numpy as np

    a, b, g = (np.asarray(x, dtype=np.float64) for x in (delta_a, delta_b, global_delta))
    if not (a.ndim == 1 and a.size and a.shape == b.shape == g.shape):
        raise ValueError("Update vectors must be nonempty and aligned")
    if not all(np.isfinite(v).all() for v in (a, b, g)):
        raise FloatingPointError("Nonfinite adapter displacement")
    na, nb, ng, combined = (float(np.linalg.norm(v)) for v in (a, b, g, a + b))
    if not all(math.isfinite(v) for v in (na, nb, ng, combined)):
        raise FloatingPointError("Nonfinite update norm")
    cosine = None
    if na and nb:
        raw = float(np.dot(a, b) / (na * nb))
        if not math.isfinite(raw) or abs(raw) > 1 + 1e-10:
            raise FloatingPointError("Invalid update cosine")
        cosine = max(-1.0, min(raw, 1.0))
    cancellation = None
    if na + nb:
        raw = 1.0 - combined / (na + nb)
        if not -1e-10 <= raw <= 1 + 1e-10:
            raise FloatingPointError("Invalid cancellation fraction")
        cancellation = max(0.0, min(raw, 1.0))
    return dict(
        hospital_A_bn_delta_l2=na,
        hospital_B_en_delta_l2=nb,
        global_delta_l2=ng,
        update_cosine=cosine,
        cancellation=cancellation,
        rounding_l2=float(np.linalg.norm(g - 0.5 * (a + b))),
    )


def effect_vectors(incoming, own, other, half, merged, pretrained, *, loss):
    """Apply the same paired contrasts to accuracy and negative NLL."""
    import numpy as np

    x, a, b, h, g, p = [
        np.asarray(v, dtype=np.float64) for v in (incoming, own, other, half, merged, pretrained)
    ]
    if (
        x.ndim != 1
        or x.size == 0
        or any(v.shape != x.shape or not np.isfinite(v).all() for v in (x, a, b, h, g, p))
    ):
        raise ValueError("Expected aligned finite per-question scores")
    sign = -1.0 if loss else 1.0
    effects = dict(
        own_learning=a - x,
        cross_local=b - x,
        retention=g - a,
        partner_added=g - h,
        dilution=h - a,
        net=g - x,
        vs_pretrained=g - p,
        own_vs_pretrained=a - p,
        other_vs_pretrained=b - p,
    )
    effects = {name: sign * v for name, v in effects.items()}
    np.testing.assert_allclose(
        effects["retention"], effects["dilution"] + effects["partner_added"], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        effects["net"], effects["own_learning"] + effects["retention"], rtol=1e-10, atol=1e-10
    )
    return effects


def transitions(before, after):
    """Counts from aligned 0/100 correctness vectors. Undefined retention stays missing."""
    import numpy as np

    a, b = np.asarray(before), np.asarray(after)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not a.size
        or not (np.isin(a, [0, 100]).all() and np.isin(b, [0, 100]).all())
    ):
        raise ValueError("Expected two equally sized binary percentage vectors")
    old, new = a == 100, b == 100
    kept, lost, gained, wrong = [int(v.sum()) for v in (old & new, old & ~new, ~old & new, ~old & ~new)]
    denominator = kept + lost
    assert denominator == int(old.sum()) and kept + gained == int(new.sum())
    assert kept + lost + gained + wrong == len(a)
    change = 100 * (gained - lost) / len(a)
    assert math.isclose(change, float(b.mean() - a.mean()), abs_tol=1e-10)
    return dict(
        kept_correct=kept,
        lost_correct=lost,
        newly_correct=gained,
        stayed_incorrect=wrong,
        retained_pct=100 * kept / denominator if denominator else None,
        local_pct=float(a.mean()),
        merged_pct=float(b.mean()),
        change_pp=change,
    )


def retention_ci(before, after, codes, weights):
    """Resample patients, then form the ratio. Never impute a zero denominator."""
    import numpy as np

    def by_patient(mask):
        return np.bincount(codes, weights=mask.astype(float), minlength=weights.shape[1])

    old = before == 100
    denominator = weights @ by_patient(old)
    numerator = weights @ by_patient(old & (after == 100))
    valid = denominator > 0
    n = int(valid.sum())
    support = int(np.count_nonzero(by_patient(old)))
    # Sparse support makes conditional percentile limits misleading.
    if support < 2 or n < 0.975 * len(weights):
        return dict(ret_low=None, ret_high=None, valid_draws=n, eligible_patients=support)
    lo, hi = np.percentile(100 * numerator[valid] / denominator[valid], [2.5, 97.5])
    return dict(ret_low=float(lo), ret_high=float(hi), valid_draws=n, eligible_patients=support)


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    os.umask(0o077)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    ROOT = Path.cwd()
    if sys.maxsize <= 2**32:
        raise SystemExit("Use 64-bit Python 3.11.")
    if "__file__" not in globals():
        raise SystemExit("Save the script and run it from a terminal.")
    SCRIPT = Path(__file__).resolve()
    RUN_ID = hashlib.sha256(SCRIPT.read_text(encoding="utf-8-sig").encode()).hexdigest()[:12]

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Verify real data and training schedule only"
    )
    parser.add_argument("--check", action="store_true", help="Install dependencies and test GPU access")
    parser.add_argument("--arm", choices=["fed"], help=argparse.SUPPRESS)
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Save backward tensors in system RAM from the start",
    )
    args = parser.parse_args()
    if args.audit and args.check:
        parser.error("Choose either --audit or --check.")
    if args.arm and "MEDVQA_DATA" not in os.environ:
        parser.error("--arm is reserved for worker processes.")
    OUT = ROOT / ("medvqa_3070_" + RUN_ID)
    OUT.mkdir(exist_ok=True, parents=True)
    if not __debug__:
        raise RuntimeError("Run without Python -O to keep research assertions enabled.")

    # Keep the local machine's main Python and any other CUDA projects untouched.
    def bootstrap():
        import venv

        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise SystemExit("Use 64-bit Python 3.11 (or 3.10 / 3.12) for these pinned wheels.")
        environment = ROOT / f".medvqa3070-py{sys.version_info.major}{sys.version_info.minor}-v3"
        exe = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        inside = Path(sys.prefix).resolve() == environment.resolve()
        if not exe.is_file():
            print("Creating private Python environment", environment, flush=True)
            venv.EnvBuilder(with_pip=True).create(environment)
        pip = [
            str(exe),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--timeout",
            "150",
            "--retries",
            "4",
        ]
        marker = environment / ("installed-" + RUN_ID)
        if inside and marker.is_file():
            return
        if not marker.exists():
            print("Installing PyTorch CUDA 12.4 and dependencies. First run only.", flush=True)
            subprocess.run(
                pip + ["torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu124"],
                check=True,
            )
            subprocess.run(
                pip
                + [
                    "transformers==4.51.3",
                    "tokenizers==0.21.4",
                    "huggingface-hub==0.34.4",
                    "accelerate==1.6.0",
                    "numpy==1.26.4",
                    "pandas==2.2.3",
                    "pyarrow==19.0.1",
                    "pillow==11.3.0",
                    "matplotlib==3.10.3",
                    "pypdf==6.1.1",
                    "psutil==7.0.0",
                    "jinja2==3.1.6",
                    "safetensors==0.5.3",
                ],
                check=True,
            )
            subprocess.run(
                [
                    str(exe),
                    "-c",
                    "import torch, pandas, pyarrow, matplotlib, accelerate, pypdf; from transformers import AutoProcessor, Qwen2VLForConditionalGeneration",
                ],
                check=True,
            )
            subprocess.run([str(exe), "-m", "pip", "check"], check=True)
            marker.touch()
        raise SystemExit(subprocess.call([str(exe), "-u", str(SCRIPT), *sys.argv[1:]]))

    bootstrap()

    # Keep simultaneous invocations from replacing each other's checkpoints.
    if not args.arm and not args.check:
        guard = (OUT / ".lock").open("a+b")
        guard.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("Output directory is in use or cannot be locked.") from exc
        if not args.audit:
            (OUT / "COMPLETE").unlink(missing_ok=True)

    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from PIL import Image

    torch.set_num_threads(2)
    SEED = 17
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.__version__.split("+")[0] != "2.6.0" or metadata.version("transformers") != "4.51.3":
        raise RuntimeError("Unexpected private environment versions. Recreate the private venv.")
    if not args.audit and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. Check nvidia-smi, update your NVIDIA display driver, restart, and run with --check."
        )
    if args.check:
        x = torch.ones((64, 64), device="cuda", dtype=torch.float16)
        assert (x @ x).mean().item() == 64
        free, total = torch.cuda.mem_get_info()
        print(
            torch.cuda.get_device_name(0),
            "CUDA",
            torch.version.cuda,
            f"{free / 2**30:.2f} of {total / 2**30:.2f} GiB free. FP16 passed.",
        )
        sys.exit(0)
    if not args.arm:
        print("Output directory", OUT)
        print("Reading pinned BanglaMedVQA chest X-ray shards. The first run downloads about 1.5 GB.")

    B = 4
    ROUNDS = 12
    LR = 0.0005
    RANK = 16
    ALPHA = 32
    LIMIT = 48
    SPLIT_SHA = "72fa7e598f36d4c7a6bdda7c553b6f24dd96e87bbc81f47d57a8e2d12f354aa7"
    VAL_IDS = set(
        """00000038 00000067 00000798 00000808 00001039 00001170 00001320 00001772 00002515 00002622
    00002640 00002784 00002878 00003509 00003920 00003945 00004006 00004053 00005827 00005982
    00006321 00006868 00006991 00007143 00007328 00008547 00008707 00008846 00009218 00009241
    00009342 00009691 00009779 00009953 00009968 00009985 00011023 00011124 00011255 00011338
    00011513 00011583 00011994 00012267 00012288 00012414 00012622 00012706 00012829 00012892
    00013118 00013187 00013774 00014125 00014145 00014208 00014351 00014663 00014731 00015003
    00015141 00015279 00015321 00015520 00015649 00015770 00015968 00016267 00016490 00017199
    00017631 00017747 00017981 00018032 00018253 00018360 00018421 00018458 00019373 00020564
    00020819 00020978 00021000 00021063 00021201 00021835 00021926 00022021 00022048 00022192
    00022267 00022458 00023162 00024236 00025212 00025662 00025935 00026132 00026199 00026285
    00026469 00026848 00026886 00027294 00027474 00027628 00028122 00028816 00029150 00029861
    00030111 00030636""".split()
    )

    # Private compressed state for resuming work and passing data between processes.
    def write_state(path, obj):
        tmp = path.with_suffix(".partial")
        payload = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        with tmp.open("wb") as stream:
            stream.write(gzip.compress(payload, compresslevel=1))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)

    def read_state(path):
        return json.loads(gzip.decompress(path.read_bytes()))

    def norm(a):
        return " ".join(unicodedata.normalize("NFKC", a).casefold().split()).strip(" .!?")

    def validation_file(r):
        return OUT / "validation" / f"round_{r:02d}.state.gz"

    def read_measurements(r):
        saved = read_state(validation_file(r))
        assert saved["protocol"] == protocol and saved["round"] == r
        assert saved["checksum"] == digest([protocol, r, saved["states"]])
        return saved

    def download(fn, *a, **kw):
        for delay in (5, 10):
            try:
                return fn(*a, **kw)
            except Exception as exc:
                print(
                    f"Download failed ({type(exc).__name__}). Retrying in {delay} seconds.", flush=True
                )
                time.sleep(delay)
        return fn(*a, **kw)

    DS = "iiCEMAN/BanglaMedVQA"
    REV = "b8302b2cedb9efd322529465ddb007ba482edaf1"
    MODEL = "Qwen/Qwen2-VL-2B-Instruct"
    MR = "1860c46f12b7449d0f5b426a7474ab715342bc65"
    cats = ["abnormality", "condition", "modality", "organ", "position"]
    cols = "image image_id sub_dataset category category_bn modality organ question_en answer_en question_bn answer_bn".split()

    def digest(obj):
        data = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()

    images = {}
    if not args.arm:
        temporary = tempfile.TemporaryDirectory(prefix="medvqa_")
        os.environ["MEDVQA_DATA"] = temporary.name
    cache = Path(os.environ["MEDVQA_DATA"])

    # Shared radiographs recur across questions. Reuse pixel digests only for
    # byte-identical payloads. A changed payload still undergoes the pixel audit.
    decoded_pixels = {}

    def read(split, n):
        if args.arm:
            return pd.DataFrame(read_state(cache / (split + ".state.gz")))
        records = []
        for k in range(n):
            name = f"data/chest_xray_{split}-{k:05d}-of-{n:05d}.parquet"
            f = download(hf_hub_download, DS, name, revision=REV, repo_type="dataset")
            pf = pq.ParquetFile(f)
            assert pf.schema_arrow.names == cols
            for batch in pf.iter_batches(8):
                for row in batch.to_pylist():
                    raw = row.pop("image")["bytes"]
                    if not raw:
                        raise ValueError(f"Missing image bytes in {name}")
                    i = row["image_id"]
                    assert re.fullmatch(r"\d{8}_\d{3}", i)
                    encoded_key = hashlib.sha256(raw).digest()
                    if encoded_key not in decoded_pixels or i not in images:
                        with Image.open(io.BytesIO(raw)) as im_raw:
                            decoded_pixels[encoded_key] = hashlib.sha256(im_raw.tobytes()).hexdigest()
                            if i not in images:
                                with im_raw.convert("L").resize(
                                    (280, 280), Image.Resampling.LANCZOS
                                ) as im:
                                    images[i] = hashlib.sha256(im.tobytes()).hexdigest()
                                    if not args.audit:
                                        im.save(cache / (i + ".png"))
                    row.update(
                        patient=i[:8],
                        pixel=decoded_pixels[encoded_key],
                        uid=split + str(len(records)),
                        split=split,
                        input_hash=images[i],
                    )
                    records.append(row)
            pf.close()
        write_state(cache / (split + ".state.gz"), records)
        d = pd.DataFrame(records)
        assert all(
            d[c].fillna("").str.strip().ne("").all()
            for c in ["question_en", "question_bn", "answer_en", "answer_bn"]
        )
        return d

    train, test = read("train", 3), read("test", 1)
    decoded_pixels.clear()
    assert train.category.value_counts()[cats].tolist() == [710, 707, 707, 695, 681]
    assert test.category.value_counts()[cats].tolist() == [40] * 5
    allrows = pd.concat([train, test], ignore_index=True)
    print(pd.crosstab(allrows.category, allrows.split))
    print(allrows.groupby("split")[["patient", "image_id", "pixel"]].nunique())
    assert allrows.groupby("pixel").patient.nunique().max() == 1
    assert allrows.groupby("image_id").pixel.nunique().max() == 1
    pool = train[~train.patient.isin(test.patient)].copy()
    assert len(set(train.patient) & set(test.patient)) == 36
    assert len(pool) == 3343 and len(test) == 200
    # Original validation patients embedded as metadata. Reconstruct the precise
    # manifest from the pinned shards without downloading a CSV from GitHub.
    val = pool[pool.patient.isin(VAL_IDS)].copy()
    fit = pool[~pool.patient.isin(VAL_IDS)].copy()
    assert len(fit) == 3009 and len(val) == 334
    manifest = pd.concat(
        [
            x.assign(role=role)
            for x, role in [
                (fit, "fit"),
                (val, "val"),
                (test, "test"),
                (train[train.patient.isin(test.patient)], "excluded"),
            ]
        ]
    )
    manifest = manifest[["uid", "image_id", "patient", "pixel", "category", "role"]]
    assert (
        hashlib.sha256(manifest.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
        == SPLIT_SHA
    ), "Patient split or pixel hashes changed"
    for key in ["patient", "image_id", "pixel", "input_hash"]:
        a, b, c = [set(x[key]) for x in (fit, val, test)]
        assert not (a & b or a & c or b & c)

    assert allrows.uid.is_unique
    assert allrows.category.isin(cats).all()
    text_cols = [
        "uid",
        "image_id",
        "input_hash",
        "category",
        "question_en",
        "question_bn",
        "answer_en",
        "answer_bn",
    ]
    for column in text_cols[4:]:
        assert (
            allrows[column]
            .map(
                lambda s: (
                    isinstance(s, str) and bool(s.strip()) and "<|" not in s and "<image>" not in s
                )
            )
            .all()
        ), column
    assert set(val.patient) == VAL_IDS
    assert len(train) == 3500 and len(train) - len(pool) == 157
    if not args.arm:
        audit = {}
        for role, df in (("fit", fit), ("val", val), ("test", test)):
            audit[role] = dict(
                rows=len(df),
                patients=int(df.patient.nunique()),
                images=int(df.image_id.nunique()),
                categories=df.category.value_counts().to_dict(),
            )
            audit[role]["identical_questions"] = int(df.question_bn.eq(df.question_en).sum())
            audit[role]["no_bengali_script"] = int(
                (~df.question_bn.str.contains(r"[\u0980-\u09ff]")).sum()
            )
            audit[role]["repeated_pairs"] = int(
                df.duplicated(["input_hash", "question_en", "question_bn"]).sum()
            )
            for lang in ("en", "bn"):
                key = ["image_id", "question_" + lang]
                audit[role]["repeated_" + lang] = int(df.duplicated(key).sum())
                q = df[key[1]].str.normalize("NFKC").str.strip().str.casefold()
                answers = df.answer_en.map(norm)
                assert answers.ne("").all()
                assert answers.groupby([df.input_hash, q]).nunique().max() == 1, (
                    f"Conflicting targets for identical image/question in {role}, {lang}"
                )
        print(audit)
        audit["excluded"] = dict(
            rows=len(train) - len(pool),
            patients=len(set(train.patient) & set(test.patient)),
        )
        print("Excluded:", audit["excluded"])

    def minibatches(rows):
        for start in range(0, len(rows), B):
            yield rows[start : start + B]

    def schedule():
        order = np.random.default_rng(SEED).permutation(len(fit))
        return [fit.iloc[idx].to_dict("records") for idx in np.array_split(order, ROUNDS)]

    chunks = schedule()
    protocol = digest(
        [
            RUN_ID,
            REV,
            MR,
            SPLIT_SHA,
            allrows[text_cols].values.tolist(),
            [[r["uid"] for r in block] for block in chunks],
            platform.python_version(),
            str(torch.__version__),
            # Prevent a resume mixing numerical environments across client stages.
            None
            if args.audit
            else [torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)],
            [SEED, ROUNDS, B, LR, ALPHA, RANK, LIMIT],
            torch.version.cuda,
            [
                metadata.version(k)
                for k in (
                    "transformers",
                    "tokenizers",
                    "pillow",
                    "numpy",
                    "pandas",
                    "accelerate",
                    "pyarrow",
                )
            ],
        ]
    )
    expected = Counter(fit.uid)
    assert (
        Counter(row["uid"] for block in chunks for group in minibatches(block) for row in group)
        == expected
    )
    assert sum(1 for block in chunks for group in minibatches(block)) == 756
    print("Verified split and schedule: 3009 fit, 334 validation, 200 test. 756 updates per path.")
    if args.audit:
        temporary.cleanup()
        sys.exit(0)

    if not args.arm:
        os.environ["MEDVQA_PROTOCOL"] = protocol
        print("Downloading or checking Qwen2-VL weights (about 4.4 GB).")
        download(
            snapshot_download,
            MODEL,
            revision=MR,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
            max_workers=2,
        )
        images.clear()
        gc.collect()

        def command(arm):
            return [
                sys.executable,
                "-u",
                str(SCRIPT),
                "--arm",
                arm,
                *(["--offload"] if args.offload else []),
            ]

        arm = "fed"
        print("Starting", arm, "on GPU 0", flush=True)
        job = subprocess.run(command(arm), check=False)
        if job.returncode == 86 and not args.offload:
            print("Restarting once in a fresh worker with activation offload.")
            job = subprocess.run(command(arm) + ["--offload"], check=False)
        if job.returncode:
            if job.returncode == 86:
                sys.exit(
                    "CUDA ran out of memory. Close other GPU programs and retry. Offloading cannot move decoder weights. Completed blocks remain saved."
                )
            sys.exit(f"{arm} stopped with exit code {job.returncode}. See the worker error above.")

    if args.arm:
        assert protocol == os.environ["MEDVQA_PROTOCOL"], "Worker inputs changed"
        import traceback

        import psutil

        def report_error(kind, exc, tb):
            if issubclass(kind, torch.cuda.OutOfMemoryError):
                traceback.print_exception(kind, exc, tb)
                print(
                    "GPU memory exhausted. Last completed checkpoint is unchanged.",
                    file=sys.stderr,
                    flush=True,
                )
                sys.stdout.flush()
                os._exit(86)
            sys.__excepthook__(kind, exc, tb)

        sys.excepthook = report_error
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        torch.set_num_threads(2)
        processor = AutoProcessor.from_pretrained(
            MODEL, revision=MR, local_files_only=True, use_fast=False
        )
        tok = processor.tokenizer
        assert tok.chat_template and tok.pad_token_id is not None
        image_token = tok.convert_tokens_to_ids("<|image_pad|>")
        end = tok.convert_tokens_to_ids("<|im_end|>")
        stops = sorted({end, tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")})

        assert all(isinstance(t, int) for t in [*stops, image_token])

        def rgb_image(i):
            with Image.open(cache / (i + ".png")) as src:
                return src.convert("RGB")

        # Validate explicit image token expansion against the pinned processor.
        @lru_cache(maxsize=2)
        def visual(i):
            # Only two processed images per worker. Retain the small grayscale originals.
            with rgb_image(i) as rgb:
                enc = processor.image_processor(images=[rgb], return_tensors="pt")
            assert enc.image_grid_thw.tolist() == [[1, 20, 20]]
            return enc.pixel_values.half(), enc.image_grid_thw

        @lru_cache(maxsize=4096)
        def tokenize_prompt(prompt):
            return tok.encode(
                prompt.replace("<|image_pad|>", "<|image_pad|>" * 100),
                add_special_tokens=False,
            )

        prompts = {}
        targets = {}
        for r in pd.concat([fit, val, test]).to_dict("records"):
            i = r["image_id"]
            for lang in ("en", "bn"):
                msg = [
                    dict(
                        role="user",
                        content=[
                            dict(type="image"),
                            dict(
                                type="text",
                                text="Answer in English with a short medical answer.\n"
                                + r["question_" + lang].strip(),
                            ),
                        ],
                    )
                ]
                prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                if len(prompts) < 2:
                    with rgb_image(i) as image:
                        enc = processor(text=[prompt], images=[image], return_tensors="pt")
                    assert torch.equal(visual(i)[0], enc.pixel_values.half())
                    assert enc.image_grid_thw.tolist() == [[1, 20, 20]]
                ids = tokenize_prompt(prompt)
                if len(prompts) < 2:
                    assert ids == enc.input_ids[0].tolist()
                offset = ids.index(image_token)
                assert (
                    ids.count(image_token) == 100 and ids[offset : offset + 100] == [image_token] * 100
                )
                prompts[r["uid"], lang] = ids
            if r["split"] == "train":  # Includes the held-out validation rows.
                targets[r["uid"]] = tok.encode(r["answer_en"].strip(), add_special_tokens=False) + [end]
                assert len(targets[r["uid"]]) > 1
                assert not set(targets[r["uid"]][:-1]).intersection(tok.all_special_ids)
        print(
            "Max prompt and target",
            max(map(len, prompts.values())),
            max(map(len, targets.values())),
        )

        tokenize_prompt.cache_clear()
        if max(map(len, targets.values())) > LIMIT:
            print(
                "Warning: some supervised targets exceed the generation budget. Training uses full targets."
            )

        def inputs(ids, device):
            tokens = torch.tensor([ids], device=device, dtype=torch.long)
            return dict(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens),
                image_grid_thw=torch.tensor([[1, 20, 20]], device=device),
            )

        class FixedA(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base
                self.register_buffer(
                    "A",
                    torch.empty(RANK, base.in_features, device=base.weight.device, dtype=torch.float32),
                )
                self.B = nn.Parameter(
                    torch.zeros(base.out_features, RANK, device=base.weight.device, dtype=torch.float32)
                )

            def forward(self, x):
                return self.base(x) + (
                    (ALPHA / RANK) * F.linear(F.linear(x.float(), self.A), self.B)
                ).to(x.dtype)

        def build():
            m = (
                Qwen2VLForConditionalGeneration.from_pretrained(
                    MODEL,
                    revision=MR,
                    local_files_only=True,
                    torch_dtype=torch.float16,
                    use_safetensors=True,
                    attn_implementation="sdpa",
                    low_cpu_mem_usage=True,
                )
                .eval()
                .requires_grad_(False)
            )
            assert len(m.model.layers) == 28 and m.config.hidden_size == 1536
            assert all(
                not p.is_meta and not p.requires_grad and p.dtype == torch.float16
                for p in m.parameters()
            ), "Expected a frozen FP16 backbone and visual encoder"
            for layer in m.model.layers[-8:]:
                att = layer.self_attn
                for name in ["q_proj", "v_proj"]:
                    base = getattr(att, name)
                    assert (base.in_features, base.out_features) == (
                        1536,
                        1536 if name == "q_proj" else 256,
                    )
                    setattr(att, name, FixedA(base))
            trainable = {k for k, p in m.named_parameters() if p.requires_grad}
            expected_names = {
                f"model.layers.{idx}.self_attn.{name}.B"
                for idx in range(len(m.model.layers) - 8, len(m.model.layers))
                for name in ("q_proj", "v_proj")
            }
            assert trainable == expected_names and len(trainable) == 16
            assert all(
                mod.A.dtype == torch.float32 and not mod.A.requires_grad
                for mod in m.modules()
                if isinstance(mod, FixedA)
            )
            assert all(p.dtype == torch.float32 for p in m.parameters() if p.requires_grad)
            return m

        gpu = torch.device("cuda:0")
        free, total = torch.cuda.mem_get_info()
        print(
            torch.cuda.get_device_name(0),
            f"{free / 2**30:.2f} of {total / 2**30:.2f} GiB free before model load",
        )
        if free < 4.5 * 2**30:
            print("Low free GPU memory. Close other GPU applications to leave room for the decoder.")
        model = build()
        assert (
            max(len(p) + max(len(targets.get(u, ())), LIMIT) for (u, lang), p in prompts.items())
            <= model.config.max_position_embeddings
        )
        args.offload = args.offload or free < 4.5 * 2**30
        model.eval()
        assert model.config.image_token_id == image_token
        assert tok.pad_token_id in stops
        assert ALPHA / RANK == 2 and RANK == 16 and ALPHA == 32
        assert (
            sum(p.numel() for p in model.parameters() if p.requires_grad)
            == 8 * (1536 + 256) * RANK
            == 229_376
        )

        def pars(m):
            return [a.B for a in m.modules() if isinstance(a, FixedA)]

        @torch.no_grad()
        def reset(m, seed):
            gen = torch.Generator().manual_seed(seed)
            for a in m.modules():
                if isinstance(a, FixedA):
                    h = a.A.shape[1] ** -0.5
                    a.A.copy_(torch.empty(a.A.shape).uniform_(-h, h, generator=gen))
                    a.B.zero_()

        def adapter_stamp(m):
            values = torch.cat([p.detach().flatten() for p in pars(m)]).cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite LoRA B")
            return hashlib.sha256(values.tobytes()).hexdigest()

        def check_fixed(m):
            matrices = [a.A for a in m.modules() if isinstance(a, FixedA)]
            assert all(torch.equal(x, y) for x, y in zip(matrices, fixed_a, strict=True))
            assert {id(p) for p in m.parameters() if p.requires_grad} == {id(p) for p in pars(m)}

        @contextmanager
        def evaluating(m):
            # Keep optimizer, parameter versions, train/eval flags and all RNG streams isolated.
            modules = [(layer, layer.training) for layer in m.modules()]
            versions = [(id(p), p._version) for p in m.parameters()]
            stamp = adapter_stamp(m)
            assert all(p.grad is None for p in m.parameters())
            py_rng, np_rng = random.getstate(), np.random.get_state()
            previous_rope = m.rope_deltas
            try:
                m.eval()
                with torch.no_grad(), torch.random.fork_rng(devices=[0]):
                    yield
            finally:
                for layer, mode in modules:
                    layer.training = mode
                m.rope_deltas = previous_rope
                random.setstate(py_rng)
                np.random.set_state(np_rng)
            assert versions == [(id(p), p._version) for p in m.parameters()]
            assert adapter_stamp(m) == stamp and all(p.grad is None for p in m.parameters())
            check_fixed(m)

        def snap(m):
            return [p.detach().clone() for p in pars(m)]

        @torch.no_grad()
        def put(m, values):
            for p, v in zip(pars(m), values, strict=True):
                p.copy_(v)

        # Extract each image independently with the frozen encoder. The two stores
        # are disjoint, with test features opened only during final evaluation.
        train_keys = sorted(set(fit.image_id) | set(val.image_id))
        test_keys = sorted(set(test.image_id))
        assert not set(train_keys).intersection(test_keys)
        slots = {key: i for i, key in enumerate(train_keys)}
        feature_path = cache / "frozen.npy"
        test_path = cache / "test_features.npy"

        @torch.no_grad()
        def encode_images(image_keys, path):
            if path.exists():
                return
            pending = path.with_suffix(".tmp")
            matrix = np.lib.format.open_memmap(
                pending,
                mode="w+",
                dtype=np.float16,
                shape=(len(image_keys), 100, model.config.hidden_size),
            )
            for idx, key in enumerate(image_keys):
                px, g = visual(key)
                result = model.visual(px.to(gpu), grid_thw=g.to(gpu)).cpu()
                if result.shape != matrix.shape[1:] or not torch.isfinite(result).all():
                    raise FloatingPointError("Invalid image features for " + str(key))
                matrix[idx] = result.numpy()
                if (idx + 1) % 100 == 0 or idx + 1 == len(image_keys):
                    print(path.name, idx + 1, "/", len(image_keys), flush=True)
            matrix.flush()
            del matrix
            os.replace(pending, path)

        def open_features(path, image_keys):
            matrix = np.load(path, mmap_mode="c", allow_pickle=False)
            assert (
                matrix.shape == (len(image_keys), 100, model.config.hidden_size)
                and matrix.dtype == np.float16
            )
            return matrix

        class EncodedVision(nn.Module):
            # Pinned Qwen2-VL 4.51.3 invokes this module once on the prefill.
            # pixel_values now carries the exact output of the original visual module.
            dtype = torch.float16

            def get_dtype(self):
                return torch.float16

            def forward(self, values, grid_thw):
                assert grid_thw.shape == (1, 3) and values.shape[0] == 400
                return values.reshape(100, model.config.hidden_size)

        def features(i):
            return torch.from_numpy(feature_matrix[slots[i]])

        def encoded_input(row, lang, supervised):
            uid = row["uid"]
            prompt = prompts[uid, lang]
            target = targets[uid] if supervised else []
            x = inputs(prompt + target, gpu)
            # Generation helpers can split on the unmerged 1 x 20 x 20 grid.
            # This view changes no values. EncodedVision restores the merged shape.
            x["pixel_values"] = features(row["image_id"]).reshape(400, -1).to(gpu)
            return x, len(prompt)

        @lru_cache(maxsize=2048)
        def positions(ids):
            # The pinned implementation uses Python lists internally. Keep this on CPU.
            x = inputs(ids, "cpu")
            return model.get_rope_index(**x, video_grid_thw=None)[0]

        def loss(m, row, lang):
            u = row["uid"]
            prompt, target = prompts[u, lang], targets[u]
            seq = prompt + target
            pos = positions(tuple(seq)).to(gpu)
            ids = torch.tensor([seq], device=gpu)
            emb = m.model.embed_tokens(ids)
            start = prompt.index(image_token)
            emb[0, start : start + 100].copy_(features(row["image_id"]))
            # Single, unpadded sequence. The decoder supplies its causal mask.
            h = m.model(
                inputs_embeds=emb, position_ids=pos, use_cache=False, return_dict=True
            ).last_hidden_state
            # Each token including EOS is predicted by its immediate predecessor.
            logits = m.lm_head(h[0, len(prompt) - 1 : -1]).float()
            assert logits.size(0) == len(target)
            return F.cross_entropy(logits, ids[0, len(prompt) :])

        class CheckScores:
            def __call__(self, input_ids, scores):
                if not torch.isfinite(scores).all():
                    raise FloatingPointError("Nonfinite generation logits")
                return scores

        @torch.no_grad()
        def predict(m, row, lang):
            x, _ = encoded_input(row, lang, False)
            m.rope_deltas = None
            out = m.generate(
                **x,
                max_new_tokens=LIMIT,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                return_dict_in_generate=False,
                repetition_penalty=1.0,
                use_cache=True,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=stops,
                pad_token_id=tok.pad_token_id,
                remove_invalid_values=False,
                logits_processor=[CheckScores()],
            )
            ids = out[0, x["input_ids"].shape[1] :].tolist()
            return tok.decode(ids, skip_special_tokens=True).strip(), not any(t in stops for t in ids)

        # Frozen weights and their transposes share storage. Moving these on every
        # backward pass wastes PCIe bandwidth and cannot release their GPU storage.
        def pack_saved(t):
            value = t.detach()
            if (
                t.is_cuda
                and t.numel() * t.element_size() >= 65536
                and t.untyped_storage().data_ptr() not in resident
            ):
                return (t.device, value.cpu())
            return value

        def unpack_saved(item):
            if isinstance(item, tuple):
                device, value = item
                return value.to(device)
            return item

        def accumulate(m, part, languages, scale):
            stats = []
            for lang in languages:
                for row in part:
                    with (
                        torch.autograd.graph.saved_tensors_hooks(pack_saved, unpack_saved)
                        if args.offload
                        else nullcontext()
                    ):
                        value = loss(m, row, lang)
                    (value * (scale / (len(part) * len(languages)))).backward()
                    stats.append(value.detach())
            return torch.stack(stats).sum() / len(languages)

        # Only complete blocks are durable. Retry overflow before stepping.
        def update(m, rows, languages, record, round_number):
            ps = pars(m)
            opt = torch.optim.AdamW(ps, lr=LR, weight_decay=0.0, foreach=False)
            assert not opt.state and all(p.grad is None for p in ps)
            completed = nonzero = 0
            m.eval()
            # eval() disables stochastic layers. Autograd remains enabled for B.
            assert torch.is_grad_enabled() and len(languages) == 1
            scale = 128.0
            tick = time.monotonic()
            for step, part in enumerate(minibatches(rows), 1):
                while True:
                    opt.zero_grad(set_to_none=True)
                    retry = False
                    try:
                        total = accumulate(m, part, languages, scale)
                    except torch.cuda.OutOfMemoryError:
                        if args.offload:
                            raise
                        retry = True
                    if retry:
                        # Leave the exception scope first so traceback tensors are released.
                        opt.zero_grad(set_to_none=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                        args.offload = True
                        print(
                            args.arm,
                            "retrying the same step with saved tensors on CPU",
                            flush=True,
                        )
                        continue
                    for p in ps:
                        if p.grad is None:
                            raise RuntimeError("Disconnected adapter")
                        p.grad.div_(scale)
                    norm = torch.nn.utils.clip_grad_norm_(ps, 1.0)
                    avg, gn = torch.stack([total / len(part), norm]).tolist()
                    if not math.isfinite(avg):
                        raise FloatingPointError("Nonfinite forward loss")
                    if math.isfinite(gn):
                        if gn == 0:
                            print(
                                args.arm,
                                "zero gradient norm at step",
                                step,
                                "check saturation or FP16 underflow",
                            )
                        break
                    scale /= 2
                    if scale < 1 / 256:
                        raise FloatingPointError("Persistent gradient overflow")
                    print(args.arm, "retrying batch with scale", scale)
                opt.step()
                completed += 1
                nonzero += int(gn > 0)
                opt.zero_grad(set_to_none=True)
                del total, norm
                record.append((avg, len(part)))
                if step % 10 == 0 or step * B >= len(rows):
                    print(
                        f"{args.arm} {round_number}/{ROUNDS} {'+'.join(languages)} | step {step}/{math.ceil(len(rows) / B)} | loss {avg:.4f} | local ETA {(time.monotonic() - tick) * (math.ceil(len(rows) / B) - step) / step:.0f}s | live {torch.cuda.memory_allocated() / 2**30:.2f} GiB | peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                        flush=True,
                    )
                for lang in languages:
                    seen[lang].update(r["uid"] for r in part)
            opt.zero_grad(set_to_none=True)
            assert all(torch.isfinite(p).all() for p in ps)
            assert completed == math.ceil(len(rows) / B)
            assert all(opt.state[p]["step"].item() == completed for p in ps)
            if not nonzero:
                print(f"WARNING: all gradient norms were zero for round {round_number}, {languages}")
            return completed, nonzero

        def midpoint(left, right):
            # Average in FP64, then round once to deployed FP32, including the controls.
            return [((u.double() + v.double()) * 0.5).float() for u, v in zip(left, right, strict=True)]

        def verify_midpoint(left, right, result):
            # Check the alternative displacement formula independently of averaging.
            for x, y, z in zip(left, right, result, strict=True):
                expected = x.double() + 0.5 * (y.double() - x.double())
                torch.testing.assert_close(
                    z.double(), expected, rtol=torch.finfo(torch.float32).eps, atol=1e-45
                )

        def update_vectors(start, a, b, merged):
            # Promote BEFORE subtracting. Cosine is on completed B updates, never gradients.
            def vector(state):
                return torch.cat([v.detach().flatten() for v in state]).cpu().double().numpy()

            base = vector(start)
            return alignment(vector(a) - base, vector(b) - base, vector(merged) - base)

        validation_rows = val.to_dict("records")
        validation_file(0).parent.mkdir(exist_ok=True)

        @torch.no_grad()
        def measure(r, stage, langs=("bn", "en")):
            with evaluating(model):
                return measure_frozen(r, stage, langs)

        def measure_frozen(r, stage, langs):
            # Partial measurements are usable only for the same exact adapter and row order.
            model.eval()
            path_v = validation_file(r)
            states = read_measurements(r)["states"] if path_v.exists() else {}
            stamp = adapter_stamp(model)
            if states.get(stage, {}).get("adapter") != stamp:
                states[stage] = dict(adapter=stamp, scores={})
            scores = states[stage]["scores"]
            for lang in langs:
                items = scores.setdefault(lang, [])
                assert [item["uid"] for item in items] == val.uid.tolist()[: len(items)]
                start_at = len(items)
                tick = time.monotonic()
                # A repeated prompt with identical image and target needs no second
                # inference within this fixed stage. Keep each original UID in the scores.
                local_cache = {}
                for i in range(start_at, len(validation_rows)):
                    row = validation_rows[i]
                    # Generate from the prompt alone. Score reference tokens separately.
                    u = row["uid"]
                    key = (row["input_hash"], tuple(prompts[u, lang]), tuple(targets[u]))
                    if key not in local_cache:
                        answer, capped = predict(model, row, lang)
                        nll = float(loss(model, row, lang))
                        local_cache[key] = (answer, capped, nll)
                    else:
                        answer, capped, nll = local_cache[key]
                    if not math.isfinite(nll):
                        raise FloatingPointError("Nonfinite validation loss")
                    ref = norm(row["answer_en"])
                    assert ref
                    items.append(
                        dict(
                            uid=row["uid"],
                            prediction=answer,
                            limited=capped,
                            correct=int(norm(answer) == ref),
                            nll=nll,
                        )
                    )
                    if len(items) % 32 == 0 or len(items) == len(validation_rows):
                        checksum = digest([protocol, r, states])
                        write_state(
                            path_v, dict(protocol=protocol, round=r, states=states, checksum=checksum)
                        )
                        eta = (
                            (time.monotonic() - tick)
                            * (len(validation_rows) - len(items))
                            / (len(items) - start_at)
                        )
                        print(
                            f"Validation {r}/{ROUNDS} {stage} {lang} {len(items)}/{len(validation_rows)} | ETA {eta:.0f}s",
                            flush=True,
                        )
                assert len(items) == len(validation_rows)
                assert all(
                    isinstance(x["prediction"], str)
                    and isinstance(x["limited"], bool)
                    and x["correct"] == int(norm(x["prediction"]) == norm(row["answer_en"]))
                    and math.isfinite(x["nll"])
                    and x["nll"] >= 0
                    for x, row in zip(items, validation_rows, strict=True)
                )
                print(
                    f"Round {r} {stage} {lang}: exact {100 * np.mean([x['correct'] for x in items]):.2f}% | NLL {np.mean([x['nll'] for x in items]):.4f}"
                )
            model.rope_deltas = None
            return read_measurements(r)["checksum"]

        def train_round(m, rows, round_number):
            start = snap(m)
            check_fixed(m)
            incoming = read_measurements(round_number - 1)
            assert incoming["checksum"] == (log[-1]["validation_sha"] if log else baseline_sha)
            assert incoming["states"]["global"]["adapter"] == adapter_stamp(m)
            audit = {"incoming": incoming["states"]["global"]["adapter"]}

            def train_path(label, lang):
                assert all(torch.equal(p, v) for p, v in zip(pars(m), start, strict=True))
                losses = []
                steps, nonzero = update(m, rows, [lang], losses, round_number)
                result = snap(m)
                assert sum(size for _, size in losses) == len(rows)
                audit[lang] = math.fsum(avg * size for avg, size in losses) / len(rows)
                audit[label + "_steps"] = steps
                audit[label + "_nonzero_steps"] = nonzero
                if all(torch.equal(x, y) for x, y in zip(start, result, strict=True)):
                    print(f"WARNING: round {round_number} {label} update is zero. Cosine is undefined.")
                measure(round_number, label)
                # Keep this client's FedAvg coefficient fixed and omit the other update.
                put(m, midpoint(start, result))
                verify_midpoint(start, result, pars(m))
                measure(round_number, "half_" + lang, (lang,))
                put(m, start)
                return result

            a = train_path("hospital_A_bn", "bn")
            b = train_path("hospital_B_en", "en")
            audit["loss"] = (audit["bn"] + audit["en"]) / 2
            # Each client sees exactly the same number of paired questions.
            merged = midpoint(a, b)
            put(m, merged)
            verify_midpoint(a, b, pars(m))
            audit.update(update_vectors(start, a, b, pars(m)))
            check_fixed(m)
            audit["outgoing"] = adapter_stamp(m)
            audit["validation_sha"] = measure(round_number, "global")
            return audit

        arm = args.arm
        print(arm, torch.cuda.get_device_name(0))
        memory_log = []

        def peak_rss_mib():
            if sys.platform.startswith("linux"):
                import resource

                return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return round(peak / 2**20, 2) if peak is not None else None

        def monitor(stage):
            torch.cuda.synchronize()
            reading = dict(
                stage=stage,
                pid=os.getpid(),
                time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                offload=args.offload,
                allocator_retries=int(torch.cuda.memory_stats().get("num_alloc_retries", 0)),
                allocator_ooms=int(torch.cuda.memory_stats().get("num_ooms", 0)),
                rss_MiB=round(psutil.Process().memory_info().rss / 2**20, 2),
                allocated_MiB=round(torch.cuda.memory_allocated() / 2**20, 2),
                reserved_MiB=round(torch.cuda.memory_reserved() / 2**20, 2),
                peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 2),
                peak_rss_MiB=peak_rss_mib(),
                cached_images=visual.cache_info().currsize,
                feature_cache=len(slots) if feature_path.exists() else 0,
                peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2**20, 2),
                free_MiB=round(torch.cuda.mem_get_info()[0] / 2**20, 2),
            )
            memory_log.append(reading)
            print(arm, reading, flush=True)

        monitor("model_on_cpu")
        write_state(
            cache / "environment.state.gz",
            dict(
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0),
                run=RUN_ID,
                protocol=protocol,
                python=platform.python_version(),
                os=platform.platform(),
                model=MODEL,
                revision=MR,
                dataset=DS,
                data_revision=REV,
                split=SPLIT_SHA,
                seed=SEED,
                lr=LR,
                lora_rank=RANK,
                lora_alpha=ALPHA,
                trainable_parameters=sum(p.numel() for p in pars(model)),
                rounds=ROUNDS,
                batch=B,
                micro=1,
                packages={
                    n: metadata.version(n)
                    for n in (
                        "transformers",
                        "tokenizers",
                        "accelerate",
                        "huggingface-hub",
                        "numpy",
                        "pandas",
                        "pillow",
                        "pyarrow",
                    )
                },
            ),
        )

        def checkpoint_digest(state):
            meta = {k: v for k, v in state.items() if k not in ("adapters", "checksum")}
            h = hashlib.sha256(digest(meta).encode())
            for name, t in sorted(state["adapters"].items()):
                h.update(name.encode())
                h.update(t.contiguous().numpy().tobytes())
            return h.hexdigest()

        def commit_checkpoint():
            state = dict(
                run=RUN_ID,
                protocol=protocol,
                arm=arm,
                seed=SEED,
                log=log,
                baseline_sha=baseline_sha,
                adapters={
                    k: v.cpu() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))
                },
            )
            state["checksum"] = checkpoint_digest(state)
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)

        path = OUT / (arm + ".pt")
        reset(model, SEED)
        log = []
        if path.exists():
            saved = torch.load(path, weights_only=True, map_location="cpu")
            assert saved.get("protocol") == protocol, "Checkpoint protocol mismatch"
            checkpoint_id = saved["checksum"]
            assert checkpoint_digest(saved) == checkpoint_id, "Damaged checkpoint"
            assert saved["run"] == RUN_ID and saved["arm"] == arm and saved["seed"] == SEED
            assert set(saved["adapters"]) == {k for k in model.state_dict() if k.endswith((".A", ".B"))}
            for key, t in saved["adapters"].items():
                assert t.shape == model.state_dict()[key].shape
                assert torch.isfinite(t).all() and t.dtype == torch.float32
                if key.endswith(".A"):
                    assert torch.equal(t, model.state_dict()[key].cpu())
            model.load_state_dict(saved["adapters"], strict=False)
            log = saved["log"]
            assert len(log) <= ROUNDS
            baseline_sha = saved["baseline_sha"]
            assert read_measurements(0)["checksum"] == baseline_sha
            for idx, entry in enumerate(log, 1):
                entry_state = read_measurements(idx)
                assert entry_state["checksum"] == entry["validation_sha"], (
                    "Validation files do not match checkpoint"
                )
                assert entry_state["states"]["global"]["adapter"] == entry["outgoing"]
                assert entry["incoming"] == (
                    log[idx - 2]["outgoing"]
                    if idx > 1
                    else read_measurements(0)["states"]["global"]["adapter"]
                )
            if log:
                assert adapter_stamp(model) == log[-1]["outgoing"]
            del saved
            assert [x["round"] for x in log] == list(range(1, len(log) + 1)) and len(log) <= ROUNDS
            assert all(
                x["rows"] == len(chunks[i])
                and x["uids"] == digest([r["uid"] for r in chunks[i]])
                and all(
                    (x[k] is None and k in ("update_cosine", "cancellation")) or math.isfinite(x[k])
                    for k in ["seconds", "loss", "bn", "en", "update_cosine", "cancellation"]
                )
                for i, x in enumerate(log)
            )
            if log and log[-1]["offload"]:
                args.offload = True
            print(arm, "resuming after", len(log), "blocks, activation offload:", args.offload)

        # Compare the optimized loss with the pinned model's standard multimodal logits.
        @torch.no_grad()
        def check_loss():
            probe = chunks[0][0]
            for lang in ("bn", "en"):
                x, first = encoded_input(probe, lang, True)
                model.rope_deltas = None
                logits = model(**x, use_cache=False).logits
                ref = F.cross_entropy(logits[0, first - 1 : -1].float(), x["input_ids"][0, first:])
                del logits, x
                actual = loss(model, probe, lang)
                print(arm, lang, "reference and optimized loss", ref.item(), actual.item())
                torch.testing.assert_close(ref, actual, atol=0.02, rtol=0.01)

        if not feature_path.exists() or not test_path.exists():
            model.visual.to(gpu)
            encode_images(train_keys, feature_path)
            encode_images(test_keys, test_path)
            monitor("vision_finished")
        # Drop the entire vision network before allocating any decoder weights on CUDA.
        model.visual = EncodedVision()
        visual.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        # Move the tied embedding only once, then point the output layer to it.
        assert model.config.tie_word_embeddings and model.lm_head.bias is None
        model.model.to(gpu)
        model.tie_weights()
        resident = {
            t.untyped_storage().data_ptr() for t in (*model.parameters(), *model.buffers()) if t.is_cuda
        }
        model.eval()
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        feature_matrix = open_features(feature_path, train_keys)
        fixed_a = [a.A.detach().clone() for a in model.modules() if isinstance(a, FixedA)]
        with evaluating(model):
            check_loss()
        monitor("training_ready")
        if not log:
            assert all(torch.count_nonzero(p).item() == 0 for p in pars(model))
            baseline_sha = measure(0, "global")
        for j in range(len(log), len(chunks)):
            start = time.monotonic()
            rows = chunks[j]
            seen = {"en": Counter(), "bn": Counter()}
            rec = train_round(model, rows, j + 1)
            for lang in seen:
                assert seen[lang] == Counter(r["uid"] for r in rows), (
                    "Duplicate or missing training example"
                )
            rec.update(round=j + 1, rows=len(rows), seconds=time.monotonic() - start)
            rec.update(uids=digest([r["uid"] for r in rows]), offload=args.offload)
            log.append(rec)
            commit_checkpoint()
            monitor(f"round_{j + 1}")
            print(
                arm,
                rec,
                "training + validation minutes remaining (rough)",
                round(np.mean([v["seconds"] for v in log[-3:]]) * (ROUNDS - len(log)) / 60, 1),
                flush=True,
            )
        assert sum(x["rows"] for x in log) == len(fit)
        for label in ["hospital_A_bn", "hospital_B_en"]:
            assert sum(x[label + "_steps"] for x in log) == 756
            assert all(
                0 <= x[label + "_nonzero_steps"] <= x[label + "_steps"]
                and 0 <= x[label + "_delta_l2"] < math.inf
                for x in log
            )
        if not any(torch.count_nonzero(p).item() for p in pars(model)):
            print(
                "WARNING: final B is zero. Inspect the training diagnostics before interpreting results."
            )
        summary = cache / (arm + ".state.gz")
        write_state(summary, dict(train=log, baseline_sha=baseline_sha, protocol=protocol))

        def evaluate(label):
            output = cache / (label + "_predictions.state.gz")
            signature = hashlib.sha256()
            signature.update((protocol + label).encode())
            for p in pars(model):
                signature.update(p.detach().cpu().numpy().tobytes())
            stamp = signature.hexdigest()
            progress = OUT / (label + "_progress.state.gz")
            done = {}
            if progress.exists():
                try:
                    old = read_state(progress)
                    candidate = old["done"]
                    if (
                        old["stamp"] == stamp
                        and isinstance(candidate, dict)
                        and old["checksum"] == digest([stamp, candidate])
                    ):
                        done = candidate
                    else:
                        print("Rebuilding stale evaluation progress for", label)
                except (ValueError, KeyError, TypeError, EOFError, OSError, zlib.error):
                    print("Rebuilding unreadable evaluation progress for", label)
            d = test[
                [
                    "uid",
                    "image_id",
                    "patient",
                    "category",
                    "question_en",
                    "question_bn",
                    "answer_en",
                    "answer_bn",
                ]
            ].copy()
            d["arm"] = label
            d["seed"] = SEED
            for lang in ("en", "bn"):
                rows = d.to_dict("records")
                values = done.setdefault(lang, [])
                assert len(values) <= len(rows)
                assert [v[0] for v in values] == d.uid.tolist()[: len(values)]
                tick, initial = time.monotonic(), len(values)
                while len(values) < len(rows):
                    i = len(values)
                    answer, limited = predict(model, rows[i], lang)
                    values.append([rows[i]["uid"], answer, limited])
                    write_state(
                        progress,
                        dict(stamp=stamp, done=done, checksum=digest([stamp, done])),
                    )
                    if len(values) % 20 == 0 or len(values) == len(rows):
                        eta = (
                            (time.monotonic() - tick)
                            * (len(rows) - len(values))
                            / (len(values) - initial)
                        )
                        print(
                            label,
                            lang,
                            "test predictions",
                            len(values),
                            "/",
                            len(rows),
                            "ETA seconds",
                            round(eta),
                            flush=True,
                        )
                assert all(isinstance(v[1], str) and isinstance(v[2], bool) for v in values)
                d["pred_" + lang] = [v[1] for v in values]
                d["limit_" + lang] = [v[2] for v in values]
            write_state(output, d.to_dict("records"))
            monitor(label + "_evaluated")

        del feature_matrix
        torch.cuda.empty_cache()
        slots = {key: i for i, key in enumerate(test_keys)}
        feature_matrix = open_features(test_path, test_keys)
        monitor("generation_ready")
        assert adapter_stamp(model) == log[-1]["outgoing"]
        with evaluating(model):
            evaluate(arm)
        put(model, [torch.zeros_like(p) for p in pars(model)])
        assert adapter_stamp(model) == read_measurements(0)["states"]["global"]["adapter"]
        with evaluating(model):
            evaluate("pretrained")
        monitor("finished")
        doc = read_state(summary)
        doc["peak_GiB"] = max(x["peak_MiB"] for x in memory_log) / 1024
        write_state(summary, doc)
        sys.exit(0)

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcdefaults()
    import matplotlib.pyplot as plt

    models = ["pretrained", "fed"]
    pred = pd.concat(
        [pd.DataFrame(read_state(cache / (m + "_predictions.state.gz"))) for m in models],
        ignore_index=True,
    )
    assert len(pred) == 400 and not pred.duplicated(["uid", "arm"]).any()
    for m in models:
        sub = pred[pred.arm == m]
        assert (
            sub.uid.tolist() == test.uid.tolist()
            and sub.seed.eq(SEED).all()
            and all(
                sub[key].tolist() == test[key].tolist()
                for key in (
                    "patient",
                    "image_id",
                    "category",
                    "question_en",
                    "question_bn",
                    "answer_en",
                    "answer_bn",
                )
            )
        )

    def canon(a):
        a = norm(a)
        if a in [
            "chest x-ray",
            "x-ray chest",
            "chest x ray",
            "chest radiograph",
        ]:
            return "chest radiograph"
        if re.fullmatch("no (specific )?conditions? (are |is )?identified", a):
            return "no condition identified"
        return a

    def automatic(fn):
        d = pred.copy()
        e, b, y = [d[k].map(fn) for k in ["pred_en", "pred_bn", "answer_en"]]
        d["en"] = e.eq(y) & e.ne("")
        d["bn"] = b.eq(y) & b.ne("")
        valid = e.ne("") & b.ne("")
        assert y.ne("").all()
        d["flip"] = valid & e.ne(b)
        d["invalid_pair"] = ~valid
        d["different_wrong"] = d.flip & ~d.en & ~d.bn
        d["agreement"] = valid & e.eq(b)
        d["same_wrong"] = d.agreement & ~d.en & ~d.bn
        d["empty_en"] = e.eq("")
        d["empty_bn"] = b.eq("")
        d["discordant_correctness"] = d.en.ne(d.bn)
        return d

    def report(d, name):
        d = d.copy()
        assert not d.duplicated(["arm", "seed", "uid"]).any()
        assert d.groupby("uid").size().eq(2).all()
        d["mean_accuracy"] = (d.en.astype(float) + d.bn.astype(float)) / 2
        d["both"] = d.en & d.bn
        d["en_only"] = d.en & ~d.bn
        d["bn_only"] = d.bn & ~d.en
        d["neither"] = ~d.en & ~d.bn
        assert d[["both", "en_only", "bn_only", "neither"]].sum(axis=1).eq(1).all()
        assert d[["flip", "agreement", "invalid_pair"]].sum(axis=1).eq(1).all()
        assert d.agreement.eq(d.both | d.same_wrong).all()
        assert d.en.eq(d.both | d.en_only).all() and d.bn.eq(d.both | d.bn_only).all()
        metrics = [
            "en",
            "bn",
            "flip",
            "both",
            "en_only",
            "bn_only",
            "neither",
            "mean_accuracy",
            "agreement",
            "same_wrong",
            "different_wrong",
            "invalid_pair",
            "empty_en",
            "empty_bn",
            "limit_en",
            "limit_bn",
            "discordant_correctness",
        ]
        rng = np.random.default_rng(807)
        tables = []
        for cat, sub in [("overall", d), *list(d.groupby("category"))]:
            # One cluster draw is shared by both languages and both models.
            a = sub.groupby(["patient", "uid", "arm"])[metrics].mean().unstack("arm")
            cluster = a.groupby(level=0).sum()
            size = a.groupby(level=0).size().values
            n = len(size)
            assert n > 1 and len(a) * 2 == len(sub) and not a.isna().any().any()
            w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=5000)])
            values = {}
            for arm in models:
                z = (w @ cluster.xs(arm, axis=1, level=1)[metrics].values) / (w @ size)[:, None]
                gap = z[:, 0] - z[:, 1]
                values[arm] = np.column_stack([z, gap, np.abs(gap)])
            values["fed_minus_pretrained"] = values["fed"] - values["pretrained"]
            for arm in models:
                for key in ("en", "bn", "both", "agreement"):
                    estimate = sub.loc[sub.arm == arm, key].mean()
                    assert np.isclose(values[arm][0, metrics.index(key)], estimate)

            # Project signed intervals through absolute value. For a difference, use
            # two 97.5% intervals (Bonferroni). Avoid folding bootstrap noise at zero.
            def magnitude_interval(label, alpha, values=values):
                lbound, ubound = np.quantile(values[label][1:, -2], [alpha / 2, 1 - alpha / 2])
                lower = 0.0 if lbound <= 0 <= ubound else min(abs(lbound), abs(ubound))
                return lower, max(abs(lbound), abs(ubound))

            for arm, z in values.items():
                for k, key in enumerate(metrics + ["gap", "abs_gap"]):
                    lo, hi = np.percentile(z[1:, k], [2.5, 97.5])
                    if key == "abs_gap":
                        if arm in models:
                            lo, hi = magnitude_interval(arm, 0.05)
                        else:
                            left, right = arm.split("_minus_")
                            ll, lh = magnitude_interval(left, 0.025)
                            rl, rh = magnitude_interval(right, 0.025)
                            lo, hi = ll - rh, lh - rl
                    tables.append([cat, len(a), n, arm, key, 100 * z[0, k], 100 * lo, 100 * hi])
        out = pd.DataFrame(
            tables,
            columns=[
                "category",
                "questions",
                "patients",
                "arm",
                "metric",
                "estimate",
                "low",
                "high",
            ],
        )
        print(
            name,
            out.query("category=='overall'")
            .pivot(index="metric", columns="arm", values="estimate")
            .round(2),
        )
        print(
            out.query("arm=='fed_minus_pretrained' and metric in ['gap','abs_gap','flip']")
            .round(2)
            .to_string(index=False)
        )

        assert len(out) == (len(cats) + 1) * 3 * (len(metrics) + 2)
        assert np.isfinite(out[["estimate", "low", "high"]]).all().all() and (out.low <= out.high).all()
        return out

    pairs = automatic(norm)
    exact_results = report(pairs, "exact")
    proxy_results = report(automatic(canon), "proxy")

    def validation_report():
        doc = read_state(cache / "fed.state.gz")
        train = pd.DataFrame(doc["train"])
        assert doc["protocol"] == protocol and train["round"].tolist() == list(range(1, ROUNDS + 1))
        for k in ["update_cosine", "cancellation"]:
            train[k] = train[k].astype(float)
        na = train.hospital_A_bn_delta_l2
        nb = train.hospital_B_en_delta_l2
        assert train.update_cosine.isna().equals((na == 0) | (nb == 0))
        assert train.cancellation.isna().equals((na + nb) == 0)
        assert train.update_cosine.dropna().between(-1, 1).all()
        assert train.cancellation.dropna().between(0, 1).all()
        obs = {}
        retention_rows = []
        diagnostics = []
        transfer_rows = []
        clients = {"bn": "hospital_A_bn", "en": "hospital_B_en"}
        metrics = ("accuracy", "nll")
        langs = ("bn", "en")
        codes, ids = pd.factorize(val.patient, sort=True)
        n = len(ids)
        assert n > 1 and codes.min() >= 0
        weights = np.random.default_rng(808).multinomial(n, np.full(n, 1 / n), size=5000).astype(float)
        uid_order = val.uid.tolist()
        targets = val.answer_en.map(norm).tolist()
        previous_stamp = None
        for r, signature in enumerate([doc["baseline_sha"], *train.validation_sha]):
            record = read_measurements(r)
            assert record["checksum"] == signature
            states = record["states"]
            required = {"global": langs}
            if r:
                required.update({clients[k]: langs for k in langs})
                required.update({"half_" + k: (k,) for k in langs})
                assert train.iloc[r - 1]["incoming"] == previous_stamp
                assert train.iloc[r - 1]["outgoing"] == states["global"]["adapter"]
            previous_stamp = states["global"]["adapter"]
            assert set(states) == set(required)
            for stage, wanted in required.items():
                scores = states[stage]["scores"]
                assert set(scores) == set(wanted)
                for lang, items in scores.items():
                    assert [t["uid"] for t in items] == uid_order
                    actual = np.array(
                        [int(norm(t["prediction"]) == y) for t, y in zip(items, targets, strict=True)]
                    )
                    assert np.array_equal(actual, [t["correct"] for t in items])
                    obs[r, stage, lang, "accuracy"] = 100.0 * actual
                    nll = np.array([t["nll"] for t in items], dtype=float)
                    assert np.isfinite(nll).all() and (nll >= 0).all()
                    obs[r, stage, lang, "nll"] = nll
                    diagnostics.append(
                        dict(
                            round=r,
                            stage=stage,
                            language=lang,
                            empty=sum(not norm(t["prediction"]) for t in items),
                            capped=sum(t["limited"] for t in items),
                        )
                    )
                if len(scores) == 2:
                    for metric in metrics:
                        obs[r, stage, "en_minus_bn", metric] = (
                            obs[r, stage, "en", metric] - obs[r, stage, "bn", metric]
                        )
            if not r:
                continue
            for metric in metrics:
                for lang, partner in [("bn", "en"), ("en", "bn")]:
                    merged = obs[r, "global", lang, metric]
                    prior = obs[r - 1, "global", lang, metric]
                    own = obs[r, clients[lang], lang, metric]
                    other = obs[r, clients[partner], lang, metric]
                    half = obs[r, "half_" + lang, lang, metric]
                    obs[r, "incoming", lang, metric] = prior
                    values = effect_vectors(
                        prior,
                        own,
                        other,
                        half,
                        merged,
                        obs[0, "global", lang, metric],
                        loss=metric == "nll",
                    )
                    for name, v in values.items():
                        obs[r, name, lang, metric] = v
                    if metric == "accuracy":
                        retention_rows.append(
                            dict(
                                round=r,
                                language=lang,
                                update_cosine=train.iloc[r - 1]["update_cosine"],
                                **transitions(own, merged),
                                **retention_ci(own, merged, codes, weights),
                            )
                        )
                        for label, left, right in [
                            ("cross_local", prior, other),
                            ("partner_added", half, merged),
                        ]:
                            counts = transitions(left, right)
                            assert np.isclose(counts["change_pp"], values[label].mean())
                            transfer_rows.append(dict(round=r, language=lang, effect=label, **counts))
                for name in values:
                    obs[r, name, "bn_minus_en", metric] = (
                        obs[r, name, "bn", metric] - obs[r, name, "en", metric]
                    )
        assert len(diagnostics) == 2 + 8 * ROUNDS and len(retention_rows) == 2 * ROUNDS
        # For means, average the effects within each question before the patient draw.
        # The same 5,000 draws are reused across stages, rounds and languages.
        for name in values:
            for lang in (*langs, "bn_minus_en"):
                for metric in metrics:
                    seq = [obs[r, name, lang, metric] for r in range(1, ROUNDS + 1)]
                    obs[-1, name, lang, metric] = np.mean(seq, axis=0)
        for lang in langs:
            for metric in metrics:
                np.testing.assert_allclose(
                    obs[-1, "net", lang, metric] * ROUNDS,
                    obs[ROUNDS, "vs_pretrained", lang, metric],
                    rtol=1e-10,
                    atol=1e-10,
                )
        matrix = np.column_stack(list(obs.values()))
        assert np.isfinite(matrix).all()
        sums = np.zeros((n, matrix.shape[1]))
        np.add.at(sums, codes, matrix)
        size = (weights @ np.bincount(codes))[:, None]
        table = pd.DataFrame(list(obs), columns=["round", "measure", "language", "metric"])
        table["estimate"] = matrix.mean(axis=0)
        # Bound the peak RAM used by bootstrap draws and percentile work arrays.
        bounds = []
        for j in range(0, sums.shape[1], 96):
            draws = (weights @ sums[:, j : j + 96]) / size
            bounds.append(np.percentile(draws, [2.5, 97.5], axis=0))
        table["low"], table["high"] = np.hstack(bounds)
        assert np.isfinite(table[["estimate", "low", "high"]]).all().all()
        assert not table.duplicated(["round", "measure", "language", "metric"]).any()
        return (
            train,
            table,
            pd.DataFrame(retention_rows),
            pd.DataFrame(transfer_rows),
            pd.DataFrame(diagnostics),
        )

    training, validation, changes, transfer_counts, quality = validation_report()
    environment = read_state(cache / "environment.state.gz")
    peak_gib = read_state(cache / "fed.state.gz")["peak_GiB"]
    temporary.cleanup()

    def render(out):
        from pypdf import PdfReader

        folder = out
        stems = (
            "study_design",
            "test_accuracy",
            "test_consistency",
            "local_vs_global",
            "transfer",
            "retention",
            "updates",
            "learning",
            "test_summary",
            "transfer_summary",
        )
        produced = set()

        def verify_pdf(file, page_count):
            with file.open("rb") as stream:
                report_pdf = PdfReader(stream)
                if len(report_pdf.pages) != page_count:
                    raise RuntimeError(f"Unexpected page count for {file.name}")
                for page_obj in report_pdf.pages:
                    if not page_obj.get("/Contents") or not page_obj.extract_text().strip():
                        raise RuntimeError(f"Empty or unreadable page in {file.name}")
                    resources = page_obj["/Resources"]
                    if "/XObject" in resources and any(
                        x.get_object().get("/Subtype") == "/Image"
                        for x in resources["/XObject"].values()
                    ):
                        raise RuntimeError(f"Unexpected raster content in {file.name}")

        def fit_cells(fig, grid):
            # All table entries are one line. Fit fonts after final axis placement.
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for cell in grid.get_celld().values():
                text_obj = cell.get_text()
                bounds = cell.get_window_extent(renderer)
                ink = text_obj.get_window_extent(renderer)
                ratio = min(
                    1,
                    0.78 * bounds.width / max(ink.width, 1),
                    0.86 * bounds.height / max(ink.height, 1),
                )
                if ratio < 1:
                    text_obj.set_fontsize(text_obj.get_fontsize() * ratio * 0.99)

        def fmt(v, digits=4):
            return f"{float(v):.{digits}f}" if pd.notna(v) else "N/A"

        data = exact_results
        colors = ["#1262A3", "#B54C20"]
        names = ["Pretrained", "FedAvg"]
        cats = ["overall"] + sorted(set(data.category) - {"overall"})
        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#ccd5df",
                "axes.titlelocation": "left",
                "axes.titleweight": "bold",
                "font.size": 10,
                "pdf.fonttype": 42,
                "text.usetex": False,
                "font.family": "DejaVu Sans",
                "axes.unicode_minus": True,
            }
        )

        def save(f, name, title, note):
            assert name in stems and name not in produced
            produced.add(name)
            f.suptitle(title, x=0.04, ha="left", fontsize=17, weight="bold", color="#142D46")

            f.text(
                0.04,
                0.025,
                textwrap.fill(note, width=int(f.get_figwidth() * 13)),
                color="#435267",
                fontsize=9,
            )
            f.tight_layout(rect=(0.02, 0.10, 0.99, 0.93), pad=1.5)
            for axis in f.axes:
                for grid in axis.tables:
                    fit_cells(f, grid)
            for ext in ["pdf", "png"]:
                f.savefig(folder / (name + "." + ext), dpi=300, bbox_inches="tight")
            plt.close(f)
            verify_pdf(folder / (name + ".pdf"), 1)
            with Image.open(folder / (name + ".png")) as image:
                assert image.format == "PNG" and min(image.size) > 900
                assert all(abs(dpi - 300) < 0.1 for dpi in image.info["dpi"])
                image.verify()

        def rows(a, k):
            return data[(data.arm == a) & (data.metric == k)].set_index("category").loc[cats]

        def dots(ax, d, y, c, label):
            ax.hlines(y, d.low, d.high, color=c, lw=1.7)
            ax.scatter(d.estimate, y, color=c, s=34, label=label, zorder=3)

        for filename, title, panels in [
            (
                "test_accuracy",
                "Test accuracy by question category",
                [("bn", "Bangla (%)"), ("en", "English (%)"), ("gap", "English minus Bangla (pp)")],
            ),
            (
                "test_consistency",
                "Paired test answers",
                [
                    ("agreement", "Same answer (%)"),
                    ("both", "Both correct (%)"),
                    ("same_wrong", "Same wrong answer (%)"),
                ],
            ),
        ]:
            f, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
            y = np.arange(len(cats))
            for ax, (key, label) in zip(axes, panels, strict=True):
                for i, a in enumerate(models):
                    dots(ax, rows(a, key), y + (i - 0.5) * 0.29, colors[i], names[i])
                if key == "gap":
                    ax.axvline(0, color="gray", ls=":")
                else:
                    ax.set_xlim(-3, 103)
                ax.set_title(label)
                ax.set_yticks(y, cats)
                ax.grid(axis="x", alpha=0.18)
            axes[0].invert_yaxis()
            axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
            save(
                f,
                filename,
                title,
                "Normalized exact match on paired questions. Bars show pointwise 95% patient bootstrap intervals.",
            )

        def series(ax, stage, lang, key, c, label, style="-", ci=False):
            d = validation[
                (validation.measure == stage)
                & (validation.language == lang)
                & (validation.metric == key)
                & (validation["round"] >= 0)
            ]
            x = d["round"].to_numpy()
            assert np.array_equal(x, np.arange(0 if stage == "global" else 1, ROUNDS + 1))
            ax.plot(x, d.estimate, style, marker="o", ms=3, color=c, label=label)
            if ci:
                ax.fill_between(x, d.low.to_numpy(), d.high.to_numpy(), color=c, alpha=0.13)

        def finish(ax, title, zero=False):
            ax.set_title(title)
            if zero:
                ax.axhline(0, ls=":", color="gray")
            ax.grid(alpha=0.2)
            ax.set_xlabel("Federated round")
            ax.set_xticks(range(0 if ax.get_xlim()[0] <= 0 else 1, ROUNDS + 1))
            ax.legend(
                frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22)
            )

        f, axes = plt.subplots(1, 3, figsize=(16, 5))
        for i, (lang, label, stage) in enumerate(
            [("bn", "A · Bangla", "hospital_A_bn"), ("en", "B · English", "hospital_B_en")]
        ):
            axes[0].plot(training["round"], training[lang], color=colors[i], marker=".", label=label)
            series(axes[1], stage, "en_minus_bn", "accuracy", colors[i], label, "--")
            series(
                axes[2], "vs_pretrained", lang, "accuracy", colors[i], ["Bangla", "English"][i], ci=True
            )
        series(axes[1], "global", "en_minus_bn", "accuracy", "#157052", "Global", ci=True)
        finish(axes[0], "Local training loss (nats/token)")
        finish(axes[1], "English minus Bangla (pp)", True)
        finish(axes[2], "FedAvg vs. pretrained (pp)", True)
        save(
            f,
            "learning",
            "Training loss, validation gaps and progress since initialization",
            "Positive gaps favor English. Round 0 is pretrained. Shading shows pointwise 95% patient bootstrap intervals. Loss averages each answer equally.",
        )
        f, axes = plt.subplots(2, 4, figsize=(17, 8.8))
        for col, (key, title) in enumerate(
            [
                ("cross_local", "Partner local vs. start"),
                ("dilution", "Half vs. full own update"),
                ("partner_added", "FedAvg vs. half own"),
                ("retention", "FedAvg vs. own local"),
            ]
        ):
            for row, (metric, unit) in enumerate(
                [("accuracy", "Accuracy change (pp)"), ("nll", "Loss reduction (nats/token)")]
            ):
                ax = axes[row, col]
                for i, (lang, label) in enumerate([("bn", "Bangla"), ("en", "English")]):
                    series(ax, key, lang, metric, colors[i], label, ci=True)
                finish(ax, title, True)
                ax.set_ylabel(unit)
        save(
            f,
            "transfer",
            "Cross-language changes and the two parts of averaging",
            "Curves identify the evaluation language. The partner trains in the other language. Positive values indicate improvement. Bands give pointwise 95% paired patient intervals.",
        )
        f, axes = plt.subplots(1, 3, figsize=(15, 5))
        for key, label in [("update_cosine", "Cosine"), ("cancellation", "Cancellation")]:
            axes[0].plot(training["round"], training[key], marker=".", label=label)
        for key, label in [
            ("hospital_A_bn", "A · Bangla"),
            ("hospital_B_en", "B · English"),
            ("global", "FedAvg"),
        ]:
            axes[1].plot(training["round"], training[key + "_delta_l2"], marker=".", label=label)
        axes[0].set_ylim(-1.06, 1.06)
        finish(axes[0], "Alignment and cancellation", True)
        finish(axes[1], "Update magnitude (L2 norm)")
        for i, (lang, label) in enumerate([("bn", "Bangla"), ("en", "English")]):
            part = changes[changes.language == lang]
            axes[2].scatter(
                part.update_cosine,
                part.change_pp,
                color=colors[i],
                marker=["o", "^"][i],
                alpha=0.8,
                label=label,
            )
        axes[2].axhline(0, color="gray", ls=":")
        axes[2].set(xlabel="Client update cosine", ylabel="Merged minus local (pp)")
        axes[2].set_title("Alignment and accuracy change")
        axes[2].legend(frameon=False)
        save(
            f,
            "updates",
            "Federated adapter updates",
            "Cosine compares LoRA B updates from a shared start. Undefined values are omitted. Rounds are dependent. Negative cosine alone does not establish harm.",
        )

        # Static experiment diagram. Populate the sample counts from the verified split.
        f, ax = plt.subplots(figsize=(13, 6))
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()

        def node(x, y, title, line, color):
            ax.text(
                x,
                y,
                title + "\n" + line,
                ha="center",
                va="center",
                fontsize=12,
                color="white",
                linespacing=1.6,
                bbox=dict(boxstyle="round,pad=.8", fc=color, ec="none"),
            )

        def arrow(start, end):
            ax.annotate(
                "", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", lw=1.7, color="#5B7087")
            )

        for y in (0.76, 0.28):
            arrow((0.23, 0.52), (0.365, y))
            arrow((0.635, y), (0.77, 0.52))
        node(0.13, 0.52, "Shared start", "Qwen2-VL-2B-Instruct", "#163650")
        node(0.50, 0.76, "Hospital A · Bangla", "Local update and bilingual check", colors[0])
        node(0.50, 0.28, "Hospital B · English", "Local update and bilingual check", colors[1])
        node(0.87, 0.52, "FedAvg · equal weights", "Bilingual global check", "#157052")
        ax.text(
            0.5,
            0.015,
            "Only LoRA B is averaged. Both hospitals receive the same merged adapter in the next round.",
            ha="center",
            color="#163650",
            fontsize=12,
        )
        save(
            f,
            "study_design",
            f"Federated fine-tuning across {ROUNDS} rounds",
            f"Simulated clients share {len(fit):,} paired examples and English targets. One pass per client. Validation uses {len(val)} pairs. Final testing uses {len(test)} pairs.",
        )

        # Compare both local models on the same questions, including the other language.
        f, axes = plt.subplots(2, 2, figsize=(12, 7.5))
        for col, (lang, title) in enumerate([("bn", "Bangla"), ("en", "English")]):
            for stage, label, color, style in [
                ("hospital_A_bn", "A · Bangla", colors[0], "--"),
                ("hospital_B_en", "B · English", colors[1], ":"),
                ("global", "Global", "#157052", "-"),
            ]:
                series(axes[0, col], stage, lang, "accuracy", color, label, style)
                series(axes[1, col], stage, lang, "nll", color, label, style)
            finish(axes[0, col], title + " accuracy (%)")
            finish(axes[1, col], title + " loss (nats/token)")
        save(
            f,
            "local_vs_global",
            "Before and after FedAvg on the same validation questions",
            "Round 0 is the pretrained starting point. In each later round both clients start from the preceding global model.",
        )

        f, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, (lang, label) in zip(axes, [("bn", "A · Bangla"), ("en", "B · English")], strict=True):
            part = changes[changes.language == lang]
            ax.bar(part["round"], part.newly_correct, color="#157052", label="Newly correct")
            ax.bar(part["round"], -part.lost_correct, color="#B54C20", label="Lost")
            ax.plot(
                part["round"],
                part.newly_correct - part.lost_correct,
                "o-",
                color="#142D46",
                ms=4,
                label="Net change",
            )
            ax.set_xticks(range(1, ROUNDS + 1))
            finish(ax, label, True)
        axes[0].set_ylabel("Change in number of correct answers")
        save(
            f,
            "retention",
            "Which answers changed after averaging?",
            f"Each local model is compared with FedAvg on {len(val)} validation pairs in its own language. Losses are plotted below zero.",
        )

        def slide_table(name, title, headers, body, note):
            f, ax = plt.subplots(figsize=(13, 6.6))
            ax.set_axis_off()
            grid = ax.table(
                cellText=body,
                colLabels=headers,
                cellLoc="center",
                colWidths=[0.31, 0.23, 0.23, 0.23],
                bbox=[0, 0.04, 1, 0.93],
            )
            grid.auto_set_font_size(False)
            grid.set_fontsize(12)
            for (row, col), cell in grid.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor("#163650" if row == 0 else ("#EAF2F8" if row % 2 else "#F6F9FC"))
                cell.set_text_props(
                    color="white" if row == 0 else "#163650",
                    weight="bold" if row == 0 or col == 0 else "normal",
                )
                if col == 0:
                    cell.get_text().set_ha("left")
            save(f, name, title, note)

        def interval(row):
            return f"{row.estimate:.2f}  [{row.low:.2f}, {row.high:.2f}]"

        test_stats = data[data.category == "overall"].set_index(["arm", "metric"])
        display_metrics = [
            ("bn", "Bangla accuracy (%)"),
            ("en", "English accuracy (%)"),
            ("gap", "English minus Bangla (pp)"),
            ("abs_gap", "Absolute gap (pp)"),
            ("agreement", "Same answer (%)"),
            ("both", "Both correct (%)"),
            ("same_wrong", "Same wrong answer (%)"),
            ("invalid_pair", "At least one empty answer (%)"),
        ]
        body = [
            [label]
            + [
                interval(test_stats.loc[(arm, key)])
                for arm in ("pretrained", "fed", "fed_minus_pretrained")
            ]
            for key, label in display_metrics
        ]
        slide_table(
            "test_summary",
            "Final test results on paired questions",
            ["Metric", "Pretrained", "FedAvg", "Change (pp)"],
            body,
            f"{len(test)} question pairs from {test.patient.nunique()} patients. Normalized exact match. Brackets show 95% patient bootstrap intervals with conservative bounds for absolute gap changes.",
        )

        means = validation[(validation["round"] == -1) & (validation.metric == "accuracy")]
        means = means.set_index(["measure", "language"])
        display_effects = [
            ("own_learning", "Own update vs. start"),
            ("cross_local", "Other update vs. start"),
            ("dilution", "Half vs. full own update"),
            ("partner_added", "Adding the partner update"),
            ("retention", "FedAvg vs. own model"),
            ("net", "FedAvg vs. start"),
            ("vs_pretrained", "FedAvg vs. pretrained"),
            ("own_vs_pretrained", "Own local vs. pretrained"),
            ("other_vs_pretrained", "Partner local vs. pretrained"),
        ]
        body = [
            [title] + [interval(means.loc[(key, lang)]) for lang in ("bn", "en", "bn_minus_en")]
            for key, title in display_effects
        ]
        slide_table(
            "transfer_summary",
            "Validation accuracy differences averaged over 12 rounds (pp)",
            ["Comparison", "Bangla questions", "English questions", "Bangla minus English"],
            body,
            "The partner is the English client for Bangla questions and vice versa. Brackets show paired 95% patient bootstrap intervals for this run.",
        )

        from matplotlib.backends.backend_pdf import PdfPages

        destination = folder / "Detailed_results.pdf"
        pending = destination.with_suffix(".partial")
        # Configuration, test, optimization, transitions, diagnostics, validation, gaps, test pairs.
        expected_pages = (
            4
            + 2 * len(cats)
            + 1
            + 2
            + 8
            + 2 * (2 + len(display_effects))
            + 2
            + sum(math.ceil(int((test.category == cat).sum()) / 20) for cat in cats[1:])
        )
        with PdfPages(pending) as pdf:

            def page(title, headers, body, note, widths=None):
                fig, ax = plt.subplots(figsize=(15, 8.5))
                ax.axis("off")
                fig.subplots_adjust(left=0.035, right=0.965, bottom=0.10, top=0.88)
                fig.text(0.035, 0.93, title, fontsize=19, weight="bold", color="#163650")

                fig.text(
                    0.035,
                    0.035,
                    textwrap.fill(note, width=166),
                    fontsize=10,
                    color="#163650",
                    va="center",
                )
                fig.text(0.965, 0.04, str(pdf.get_pagecount() + 1), ha="right")
                grid = ax.table(
                    cellText=body,
                    colLabels=headers,
                    cellLoc="center",
                    colWidths=widths,
                    bbox=[0, 0, 1, 1],
                )
                grid.auto_set_font_size(False)
                grid.set_fontsize(10 if len(body) > 15 else 11)
                for (row, _col), cell in grid.get_celld().items():
                    cell.set_edgecolor("white")
                    cell.set_facecolor("#163650" if row == 0 else ("#EAF2F8" if row % 2 else "#F6F9FC"))
                    cell.set_text_props(
                        color="white" if row == 0 else "#163650",
                        weight="bold" if row == 0 else "normal",
                    )
                assert body and all(len(row) == len(headers) for row in body)
                fit_cells(fig, grid)
                pdf.savefig(fig)
                plt.close(fig)

            page(
                "Experiment and patient separation",
                ["Setting", "Value"],
                [
                    ["Model", MODEL],
                    ["Adaptation", f"Fixed A, rank {RANK}, alpha {ALPHA}, last eight Q/V layers"],
                    ["Trainable parameters", f"{environment['trainable_parameters']:,}"],
                    [
                        "Training",
                        f"{ROUNDS} rounds, one pass per client, seed {SEED}, batch {B}, learning rate {LR}",
                    ],
                    [
                        "Clients",
                        "A: Bangla questions     B: English questions     Both: English answers",
                    ],
                    *[
                        [
                            name,
                            f"{len(df)} questions, {df.patient.nunique()} patients, {df.image_id.nunique()} images",
                        ]
                        for name, df in [
                            ("Training per client", fit),
                            ("Validation", val),
                            ("Test", test),
                        ]
                    ],
                    [
                        "Removed before splitting",
                        f"{len(train) - len(pool)} rows from {audit['excluded']['patients']} overlapping patients",
                    ],
                    ["GPU", environment["device"]],
                    ["Peak allocated by PyTorch in final worker", f"{peak_gib:.3f} GiB"],
                    [
                        "Software",
                        f"Python {environment['python']}   PyTorch {environment['torch']}   Transformers {environment['packages']['transformers']}",
                    ],
                    ["Run", RUN_ID],
                ],
                "Clients share images and English answers. These comparisons cannot isolate language learning from visual and answer learning.",
                [0.36, 0.64],
            )
            page(
                "Reproducibility and scoring",
                ["Item", "Protocol"],
                [
                    ["Dataset", DS + " @ " + REV],
                    ["Model revision", MR],
                    ["Patient split SHA-256", SPLIT_SHA],
                    ["Protocol SHA-256", protocol],
                    [
                        "Precision",
                        "FP16 frozen vision and decoder. FP32 fixed random A and trainable B. B starts at zero.",
                    ],
                    [
                        "FFA-LoRA",
                        "Rank 16, alpha 32, scale 2. Query and value projections in decoder layers 21–28 (one-based).",
                    ],
                    [
                        "Optimizer",
                        "AdamW restarted per client and round. Betas 0.9 / 0.999, epsilon 1e-8, weight decay 0, clip norm 1.",
                    ],
                    [
                        "Schedule",
                        "One shared permutation split into 12 blocks. Microbatch 1. Batch 4 with one short final batch per block.",
                    ],
                    [
                        "Inputs",
                        "280 × 280 grayscale converted to RGB. Frozen visual features. English instruction and target in both arms.",
                    ],
                    [
                        "Generation",
                        f"Greedy, maximum {LIMIT} new tokens. EOS or end-of-text stops. No reference in the generation prompt.",
                    ],
                    [
                        "Primary metric",
                        "Normalized exact match against one English reference. Empty outputs are incorrect.",
                    ],
                    [
                        "Normalization",
                        "Unicode NFKC, case folding, whitespace collapse and removal of outer spaces, periods, ! and ?.",
                    ],
                    [
                        "Consistency",
                        "Same nonempty normalized answers divided by all pairs. Both correct and same wrong partition agreement.",
                    ],
                    [
                        "Loss",
                        "Mean of per-answer token NLLs including EOS. Training averages pre-step losses by question.",
                    ],
                    [
                        "Environment",
                        f"CUDA {environment['cuda']}   NumPy {environment['packages']['numpy']}   pandas {environment['packages']['pandas']}   Matplotlib {matplotlib.__version__}",
                    ],
                    [
                        "Repeatability",
                        "Seed 17. PyTorch deterministic algorithms in warning mode. Hardware and kernels can affect reproducibility.",
                    ],
                ],
                "The two hospitals are simulated. No patient privacy guarantee or clinical validation follows from this experiment.",
                [0.23, 0.77],
            )
            page(
                "Reading the paired comparisons",
                ["Quantity", "Interpretation"],
                [
                    [
                        "Incoming model",
                        "Pretrained in round 1. Each later round reuses the preceding global scores after checking its adapter identity.",
                    ],
                    [
                        "Own / partner",
                        "For Bangla evaluation, A is own and B is partner. English evaluation reverses these roles.",
                    ],
                    [
                        "Own learning",
                        "Own local minus incoming performance. Each client starts with a fresh optimizer.",
                    ],
                    [
                        "Cross-language change",
                        "Partner local minus incoming. Positive means improvement on the other language, negative means deterioration.",
                    ],
                    [
                        "Half own control",
                        "Incoming + 0.5 × own update. This holds the own coefficient at its FedAvg value and omits the partner.",
                    ],
                    [
                        "Dilution",
                        "Performance with half the own update minus performance with the full own update.",
                    ],
                    [
                        "Partner contribution",
                        "FedAvg minus half own. This conditional difference includes interactions with the half-weight own update.",
                    ],
                    [
                        "Aggregation",
                        "FedAvg minus own local = dilution + partner contribution. Checked for each question, language and round.",
                    ],
                    [
                        "Direction",
                        "Accuracy changes are in percentage points (pp). Loss reductions are earlier NLL minus later NLL.",
                    ],
                    [
                        "Patient intervals",
                        "5,000 paired patient bootstrap draws per split or test category. Seeds 807 (test) and 808 (validation).",
                    ],
                    [
                        "Estimand",
                        "Question-weighted estimates. All questions for a drawn patient stay together. Round means use joint patient draws.",
                    ],
                    [
                        "Uncertainty",
                        "Pointwise percentile intervals condition on this run. They omit seed variation and do not adjust for multiple comparisons.",
                    ],
                    [
                        "Absolute gap",
                        "Project the signed interval through absolute value. Change uses the difference bounds of two 97.5% intervals.",
                    ],
                    [
                        "Limits",
                        "Images, answer targets and content overlap across clients. Translation quality and prompt lengths can affect changes.",
                    ],
                    [
                        "Sensitivity only",
                        "Secondary scoring groups four chest radiograph phrasings and selected no-condition-identified variants.",
                    ],
                    [
                        "Scope",
                        "No causal isolation of linguistic knowledge. Agreement can be wrong. Exact wording is not clinical correctness.",
                    ],
                ],
                "All 12 rounds use the same validation pairs. Test comparisons use only the pretrained model and the final aggregate.",
                [0.22, 0.78],
            )
            page(
                "Dataset composition and paired prompts",
                ["Category", "Training per client", "Validation", "Test"],
                [
                    [k.title()] + [int((df.category == k).sum()) for df in (fit, val, test)]
                    for k in cats[1:]
                ]
                + [
                    [title] + [audit[role][key] for role in ("fit", "val", "test")]
                    for key, title in [
                        ("rows", "Total pairs"),
                        ("patients", "Patients"),
                        ("images", "Distinct images"),
                        ("identical_questions", "Identical question strings"),
                        ("no_bengali_script", "No Bengali script"),
                        ("repeated_pairs", "Repeated prompt pairs"),
                        ("repeated_bn", "Repeated Bangla prompts"),
                        ("repeated_en", "Repeated English prompts"),
                    ]
                ],
                "Repeated prompts count rows beyond the first for the same image and wording. Automated checks do not establish translation equivalence.",
                [0.34, 0.22, 0.22, 0.22],
            )
            for mode, results in [
                ("Normalized exact match", exact_results),
                ("Sensitivity only · limited synonym matching", proxy_results),
            ]:
                for cat in cats:
                    part = results[results.category == cat]
                    lookup = part.set_index(["arm", "metric"])
                    body = [
                        [
                            {
                                "bn": "Bangla accuracy",
                                "en": "English accuracy",
                                "gap": "English minus Bangla",
                                "abs_gap": "Absolute gap",
                                "flip": "Different answers",
                                "limit_en": "English capped",
                                "limit_bn": "Bangla capped",
                                "invalid_pair": "Any empty answer",
                            }.get(key, key.replace("_", " ").capitalize())
                        ]
                        + [
                            interval(lookup.loc[(arm, key)])
                            for arm in (*models, "fed_minus_pretrained")
                        ]
                        for key in part.metric.unique()
                    ]
                    page(
                        f"{mode}  /  {cat.title()}  /  {int(part.questions.iloc[0])} pairs, {int(part.patients.iloc[0])} patients",
                        ["Test metric", "Pretrained", "FedAvg", "Change (pp)"],
                        body,
                        "Percentages with 95% patient intervals. Gap = English minus Bangla (pp). Different answers require two nonempty outputs. Absolute gap changes use conservative bounds.",
                    )
            page(
                "Training and adapter updates",
                [
                    "Round",
                    "A loss",
                    "B loss",
                    "A steps",
                    "B steps",
                    "A norm",
                    "B norm",
                    "FedAvg norm",
                    "Cosine",
                    "Cancellation",
                    "Minutes",
                ],
                [
                    [
                        x["round"],
                        f"{x['bn']:.4f}",
                        f"{x['en']:.4f}",
                        x["hospital_A_bn_steps"],
                        x["hospital_B_en_steps"],
                        *[
                            fmt(x[k], 5)
                            for k in (
                                "hospital_A_bn_delta_l2",
                                "hospital_B_en_delta_l2",
                                "global_delta_l2",
                                "update_cosine",
                                "cancellation",
                            )
                        ],
                        f"{x['seconds'] / 60:.1f}",
                    ]
                    for x in training.to_dict("records")
                ],
                "Loss in nats/token. Norms and cosine use LoRA B changes from the shared start. Cancellation = 1 minus the norm of the sum divided by the sum of norms. Time includes validation.",
            )
            for lang, label in [("bn", "Bangla"), ("en", "English")]:
                part = changes[changes.language == lang]
                page(
                    f"{label}  /  Local versus merged answers",
                    [
                        "Round",
                        "Local %",
                        "FedAvg %",
                        "Net pp",
                        "Kept",
                        "Lost",
                        "Gained",
                        "Still wrong",
                        "Retained %",
                        "Cosine",
                    ],
                    [
                        [
                            x["round"],
                            f"{x['local_pct']:.2f}",
                            f"{x['merged_pct']:.2f}",
                            f"{x['change_pp']:+.2f}",
                            x["kept_correct"],
                            x["lost_correct"],
                            x["newly_correct"],
                            x["stayed_incorrect"],
                            f"{x['retained_pct']:.2f}" if pd.notna(x["retained_pct"]) else "Undefined",
                            fmt(x["update_cosine"]),
                        ]
                        for x in part.to_dict("records")
                    ],
                    "Retained = percentage of locally correct answers still correct after FedAvg. Counts refer to validation questions in the client’s training language.",
                )
            page(
                "Local optimization checks",
                [
                    "Round",
                    "Pairs each",
                    "Mean loss",
                    "A nonzero steps",
                    "B nonzero steps",
                    "Offload used¹",
                    "Rounding L2",
                ],
                [
                    [
                        x["round"],
                        x["rows"],
                        fmt(x["loss"]),
                        x["hospital_A_bn_nonzero_steps"],
                        x["hospital_B_en_nonzero_steps"],
                        "Yes" if x["offload"] else "No",
                        f"{x['rounding_l2']:.2e}",
                    ]
                    for x in training.to_dict("records")
                ],
                "¹ Offload active by the end of the round. Nonzero counts refer to gradients before clipping. Rounding L2 compares the deployed FP32 displacement with the FP64 mean of both updates.",
            )

            def association(left, right):
                x, y = np.array(left, dtype=float), np.array(right, dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                x, y = x[mask], y[mask]
                if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
                    return [len(x), "N/A"]
                return [len(x), fmt(np.corrcoef(x, y)[0, 1], 3)]

            body = []
            for language in ("bn", "en"):
                for effect, title in [
                    ("retention", "Merged vs. own"),
                    ("cross_local", "Partner vs. incoming"),
                    ("partner_added", "Merged vs. half own"),
                ]:
                    for metric, metric_label in [
                        ("accuracy", "Accuracy gain"),
                        ("nll", "Loss reduction"),
                    ]:
                        selection = validation[
                            (validation.measure == effect)
                            & (validation.language == language)
                            & (validation.metric == metric)
                            & (validation["round"] > 0)
                        ].sort_values("round")
                        assert selection["round"].tolist() == training["round"].tolist()
                        body.append(
                            [
                                language.upper(),
                                title,
                                metric_label,
                                *association(training.update_cosine, selection.estimate),
                            ]
                        )
            page(
                "Client update cosine and validation changes",
                ["Language", "Comparison", "Measure", "Valid rounds", "Pearson r"],
                body,
                "Descriptive only. Rounds are dependent. Negative cosine alone cannot establish harm. Cosine is undefined if either update is zero. Cancellation is undefined if both are zero. Constant series have no correlation.",
            )
            for lang, label in [("bn", "Bangla"), ("en", "English")]:
                part = changes[changes.language == lang]
                page(
                    f"{label}  /  Retention among locally correct answers",
                    [
                        "Round",
                        "Eligible pairs",
                        "Kept",
                        "Patients¹",
                        "Retained %",
                        "95% interval",
                        "Valid draws",
                    ],
                    [
                        [
                            x["round"],
                            x["kept_correct"] + x["lost_correct"],
                            x["kept_correct"],
                            x["eligible_patients"],
                            fmt(x["retained_pct"], 2),
                            f"[{x['ret_low']:.2f}, {x['ret_high']:.2f}]"
                            if pd.notna(x["ret_low"])
                            else "N/A",
                            x["valid_draws"],
                        ]
                        for x in part.to_dict("records")
                    ],
                    "¹ Patients with a local correct answer. Retention = kept / (kept + lost), undefined at zero denominator. Intervals require at least two eligible patients and 97.5% of 5,000 draws with nonzero denominators.",
                )
                t = transfer_counts[transfer_counts.language == lang].set_index(["round", "effect"])
                body = []
                for r in range(1, ROUNDS + 1):
                    row = [r]
                    for effect in ("cross_local", "partner_added"):
                        item = t.loc[(r, effect)]
                        row.extend(
                            [int(item.newly_correct), int(item.lost_correct), fmt(item.change_pp, 2)]
                        )
                    body.append(row)
                direction = (
                    "English training on Bangla questions"
                    if lang == "bn"
                    else "Bangla training on English questions"
                )
                page(
                    direction,
                    [
                        "Round",
                        "Local gains",
                        "Local losses",
                        "Local net pp",
                        "Partner gains",
                        "Partner losses",
                        "Partner net pp",
                    ],
                    body,
                    "Local compares the other hospital’s full update with the incoming model. Partner compares FedAvg with the half-own control. Gains and losses count questions becoming correct and incorrect, respectively.",
                )
                q = quality[quality.language == lang].set_index(["round", "stage"])

                def quality_cell(r, stage, q=q):
                    if r == 0 and stage != "global":
                        return "—"
                    item = q.loc[(r, stage)]
                    return f"{int(item['empty'])} / {int(item['capped'])}"

                page(
                    f"{label}  /  Validation generation checks",
                    ["Round", "A local", "B local", "Half own", "FedAvg"],
                    [
                        [r]
                        + [
                            quality_cell(r, k)
                            for k in ("hospital_A_bn", "hospital_B_en", "half_" + lang, "global")
                        ]
                        for r in range(ROUNDS + 1)
                    ],
                    f"Each cell gives empty / capped counts among {len(val)} questions. Capped means no stop token within {LIMIT} new tokens. A capped output is scored as generated. Round 0 is pretrained.",
                )

            lookup = validation.set_index(["round", "measure", "language", "metric"])

            def cell(r, stage, lang, metric):
                key = (r, stage, lang, metric)
                if r == 0 and stage != "global":
                    return "—"
                assert key in lookup.index, f"Missing result: {key}"
                point = lookup.loc[key]
                if metric == "nll":
                    return f"{point.estimate:.4f} [{point.low:.4f}, {point.high:.4f}]"
                return interval(point)

            for metric, unit in [("accuracy", "accuracy (%)"), ("nll", "loss (nats/token)")]:
                for lang, label in [("bn", "Bangla"), ("en", "English")]:
                    page(
                        f"{label} validation {unit}",
                        ["Round", "Incoming", "A local", "B local", "Half own update", "Global"],
                        [
                            [r]
                            + [
                                cell(r, stage, lang, metric)
                                for stage in (
                                    "incoming",
                                    "hospital_A_bn",
                                    "hospital_B_en",
                                    "half_" + lang,
                                    "global",
                                )
                            ]
                            for r in range(ROUNDS + 1)
                        ],
                        "Round 0 = pretrained. The previous global is the next starting model. Brackets give pointwise 95% patient bootstrap intervals.",
                        [0.06, 0.188, 0.188, 0.188, 0.188, 0.188],
                    )
                for key, title in display_effects:
                    change = (
                        "accuracy gain (pp)" if metric == "accuracy" else "loss reduction (nats/token)"
                    )
                    page(
                        f"{title}  /  {change}",
                        ["Round", "Bangla questions", "English questions", "Bangla minus English"],
                        [
                            [r if r != -1 else "Mean"]
                            + [cell(r, key, lang, metric) for lang in ("bn", "en", "bn_minus_en")]
                            for r in [*range(1, ROUNDS + 1), -1]
                        ],
                        "Positive changes indicate improvement. The last column compares effects. Mean intervals resample patients jointly across rounds.",
                        [0.10, 0.3, 0.3, 0.3],
                    )
            page(
                "Validation accuracy gaps (percentage points)",
                ["Round", "A local", "B local", "Global"],
                [
                    [r]
                    + [
                        cell(r, stage, "en_minus_bn", "accuracy")
                        for stage in ("hospital_A_bn", "hospital_B_en", "global")
                    ]
                    for r in range(ROUNDS + 1)
                ],
                "English minus Bangla. Positive values favor English. Intervals describe patient uncertainty for this training run.",
                [0.1, 0.3, 0.3, 0.3],
            )
            page(
                "Validation loss gaps (nats/token)",
                ["Round", "A local", "B local", "Global"],
                [
                    [r]
                    + [
                        cell(r, stage, "en_minus_bn", "nll")
                        for stage in ("hospital_A_bn", "hospital_B_en", "global")
                    ]
                    for r in range(ROUNDS + 1)
                ],
                "English NLL minus Bangla NLL. Positive values mean lower loss for Bangla questions. Brackets show paired patient intervals.",
                [0.1, 0.3, 0.3, 0.3],
            )
            # No patient identifiers in the presentation. Show both languages per test pair.
            by_arm = {arm: pairs[pairs.arm == arm].set_index("uid") for arm in models}

            def outcome(row):
                if row.bn and row.en:
                    return "Both correct"
                if row.bn:
                    return "Bangla only"
                if row.en:
                    return "English only"
                if row.invalid_pair:
                    return "Neither / empty"
                return "Same wrong" if row.same_wrong else "Different wrong"

            reported_uids = []
            for cat in cats[1:]:
                rows = test.loc[test.category == cat, "uid"].tolist()
                for start in range(0, len(rows), 20):
                    body = []
                    for uid in rows[start : start + 20]:
                        reported_uids.append(uid)
                        body.append([uid] + [outcome(by_arm[arm].loc[uid]) for arm in models])
                    page(
                        f"Test pair outcomes  /  {cat.title()}  /  {start + 1}–{start + len(body)}",
                        ["Pair ID", "Pretrained", "FedAvg"],
                        body,
                        "Normalized exact match. Language names identify which question received a correct answer. Empty means at least one answer was empty and neither was correct.",
                    )
            assert Counter(reported_uids) == Counter(test.uid)
            pages = pdf.get_pagecount()
            assert pages == expected_pages, f"Expected {expected_pages} detailed pages, got {pages}"
        verify_pdf(pending, pages)
        os.replace(pending, destination)
        expected = {f"{stem}.{ext}" for stem in stems for ext in ("png", "pdf")} | {destination.name}
        assert produced == set(stems) and len(expected) == 21
        assert {f.name for f in folder.iterdir()} == expected
        return expected

    # Stage all results privately. A COMPLETE marker requires all 21 files to pass checks.
    destination_dir = OUT / "figures"
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".render-") as staging:
        prepared = Path(staging)
        outputs = render(prepared)
        destination_dir.mkdir(exist_ok=True)
        extra_files = {p.name for p in destination_dir.iterdir()} - outputs
        if extra_files:
            raise RuntimeError(
                f"Move unrelated files out of the results folder and retry: {sorted(extra_files)}"
            )
        for filename in sorted(outputs):
            os.replace(prepared / filename, destination_dir / filename)
        assert {p.name for p in destination_dir.iterdir()} == outputs
    (OUT / "COMPLETE").touch()
    print(
        "Complete. Verified 10 PNGs, 10 vector PDFs and Detailed_results.pdf in",
        destination_dir,
        flush=True,
    )


if __name__ == "__main__":
    main()

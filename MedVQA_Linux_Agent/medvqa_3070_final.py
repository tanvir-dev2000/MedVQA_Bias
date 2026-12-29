"""BanglaMedVQA for one NVIDIA RTX 3070 8 GB. One epoch per method, seed 17.

Windows PowerShell: py -3.11 medvqa_3070_final.py
Run from a writable folder with a current NVIDIA driver, Python 3.10-3.12 and internet.
The first run creates a local virtual environment. No global pip changes.
Use --audit to check the data only, --check to test CUDA without downloading the data.
Re-run the same file in the same folder to continue at completed block boundaries.
Keep all outputs private. Cached images and embeddings are in a temporary directory.
The two logical clients see paired translations of the SAME images and English targets.
Both arms restart AdamW at matched block boundaries. This is block-streaming FedAvg
with local AdamW (McMahan et al. 2017), fixed random A (Sun et al. 2024),
alpha=16, rank=8, final eight decoder Q/V projections. No differential privacy.
Primary contrast: (EN - BN)_fed minus (EN - BN)_central in normalized exact match.
Only question language varies. Inspect paired translations before interpreting differences.
A single seed measures no between-training uncertainty. Never use test scores for tuning.
"""

import argparse
import gc
from contextlib import nullcontext
import hashlib
import platform
import importlib.metadata as metadata
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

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
RUN_ID = hashlib.sha256(SCRIPT.read_text(encoding="utf-8-sig").encode()).hexdigest()[
    :12
]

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
parser.add_argument(
    "--check", action="store_true", help="Install dependencies and test GPU access"
)
parser.add_argument("--arm", choices=["central", "fed"], help=argparse.SUPPRESS)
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
        raise SystemExit(
            "Use 64-bit Python 3.11 (or 3.10 / 3.12) for these pinned wheels."
        )
    environment = ROOT / (".medvqa3070-py%d%d-v2" % sys.version_info[:2])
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
        print(
            "Installing PyTorch CUDA 12.4 and dependencies. First run only.", flush=True
        )
        subprocess.run(
            pip
            + ["torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu124"],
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
                "import torch, pandas, pyarrow, matplotlib, accelerate; from transformers import AutoProcessor, Qwen2VLForConditionalGeneration",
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
        (OUT / "COMPLETE.json").unlink(missing_ok=True)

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
torch.use_deterministic_algorithms(True, warn_only=True)
if (
    torch.__version__.split("+")[0] != "2.6.0"
    or metadata.version("transformers") != "4.51.3"
):
    raise RuntimeError(
        "Unexpected private environment versions. Recreate the private venv."
    )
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
    print(
        "Reading pinned BanglaMedVQA chest X-ray shards. The first run downloads about 1.5 GB."
    )

B = 4
ROUNDS = 12
LR = 0.0005
RANK = 8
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


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def download(fn, *a, **kw):
    for attempt in range(3):
        try:
            return fn(*a, **kw)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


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


def read(split, n):
    if args.arm:
        return pd.DataFrame(
            json.loads((cache / (split + ".json")).read_text(encoding="utf-8"))
        )
    records = []
    for k in range(n):
        name = f"data/chest_xray_{split}-{k:05d}-of-{n:05d}.parquet"
        f = download(hf_hub_download, DS, name, revision=REV, repo_type="dataset")
        pf = pq.ParquetFile(f)
        assert pf.schema_arrow.names == cols
        for batch in pf.iter_batches(8):
            for row in batch.to_pylist():
                raw = row.pop("image")["bytes"]
                im_raw = Image.open(io.BytesIO(raw))
                i = row["image_id"]
                assert re.fullmatch(r"\d{8}_\d{3}", i)
                row.update(
                    patient=i[:8],
                    pixel=hashlib.sha256(im_raw.tobytes()).hexdigest(),
                    uid=split + str(len(records)),
                    split=split,
                )
                if i not in images:
                    im = im_raw.convert("L").resize(
                        (280, 280), Image.Resampling.LANCZOS
                    )
                    images[i] = hashlib.sha256(im.tobytes()).hexdigest()
                    if not args.audit:
                        im.save(cache / (i + ".png"))
                    im.close()
                row["input_hash"] = images[i]
                im_raw.close()
                records.append(row)
        pf.close()
    write_json(cache / (split + ".json"), records)
    d = pd.DataFrame(records)
    assert all(
        d[c].fillna("").str.strip().ne("").all()
        for c in ["question_en", "question_bn", "answer_en", "answer_bn"]
    )
    return d


train, test = read("train", 3), read("test", 1)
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
    hashlib.sha256(
        manifest.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()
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
                isinstance(s, str)
                and bool(s.strip())
                and "<|" not in s
                and "<image>" not in s
            )
        )
        .all()
    ), column
assert set(val.patient) == VAL_IDS
assert len(train) == 3500 and len(train) - len(pool) == 157
if not args.arm:
    manifest.to_csv(OUT / "manifest.csv", index=False)
    audit = {}
    for role, df in (("fit", fit), ("val", val), ("test", test)):
        audit[role] = dict(
            rows=len(df),
            patients=int(df.patient.nunique()),
            images=int(df.image_id.nunique()),
            categories=df.category.value_counts().to_dict(),
        )
        audit[role]["identical_questions"] = int(
            df.question_bn.eq(df.question_en).sum()
        )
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
            answers = df.answer_en.str.normalize("NFKC").str.strip().str.casefold()
            assert answers.groupby([df.input_hash, q]).nunique().max() == 1, (
                f"Conflicting targets for identical image/question in {role}, {lang}"
            )
    print(audit)
    audit["excluded"] = dict(
        rows=len(train) - len(pool),
        patients=len(set(train.patient) & set(test.patient)),
    )
    write_json(OUT / "audit.json", audit)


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
        torch.version.cuda,
        [
            metadata.version(k)
            for k in ("transformers", "tokenizers", "pillow", "numpy", "pandas")
        ],
    ]
)
expected = Counter(fit.uid)
assert (
    Counter(
        row["uid"] for block in chunks for group in minibatches(block) for row in group
    )
    == expected
)
assert sum(1 for block in chunks for group in minibatches(block)) == 756
print(
    "Verified split and schedule: 3009 fit, 334 validation, 200 test. 756 updates per path."
)
if not args.arm:
    write_json(OUT / "schedule.json", [[r["uid"] for r in block] for block in chunks])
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

    for arm in ("central", "fed"):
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
            sys.exit(
                f"{arm} stopped with exit code {job.returncode}. See the worker error above."
            )
if args.arm:
    assert protocol == os.environ["MEDVQA_PROTOCOL"], "Worker inputs changed"
    import psutil
    import traceback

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
    image_token = tok.convert_tokens_to_ids("<|image_pad|>")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    stops = sorted({end, tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")})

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
            prompt = tok.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True
            )
            if len(prompts) < 2:
                enc = processor(
                    text=[prompt],
                    images=[rgb_image(i)],
                    return_tensors="pt",
                )
                assert torch.equal(visual(i)[0], enc.pixel_values.half())
                assert enc.image_grid_thw.tolist() == [[1, 20, 20]]
            ids = tokenize_prompt(prompt)
            if len(prompts) < 2:
                assert ids == enc.input_ids[0].tolist()
            offset = ids.index(image_token)
            assert (
                ids.count(image_token) == 100
                and ids[offset : offset + 100] == [image_token] * 100
            )
            prompts[r["uid"], lang] = ids
        if r["split"] == "train":
            targets[r["uid"]] = tok.encode(
                r["answer_en"].strip(), add_special_tokens=False
            ) + [end]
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
                "A", torch.empty(RANK, base.in_features, device=base.weight.device)
            )
            self.B = nn.Parameter(
                torch.zeros(base.out_features, RANK, device=base.weight.device)
            )

        def forward(self, x):
            return self.base(x) + (
                2 * F.linear(F.linear(x.float(), self.A), self.B)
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
        for layer in m.model.layers[-8:]:
            att = layer.self_attn
            for name in ["q_proj", "v_proj"]:
                setattr(att, name, FixedA(getattr(att, name)))
        trainable = {k for k, p in m.named_parameters() if p.requires_grad}
        expected_names = {
            f"model.layers.{idx}.self_attn.{name}.B"
            for idx in range(len(m.model.layers) - 8, len(m.model.layers))
            for name in ("q_proj", "v_proj")
        }
        assert trainable == expected_names
        assert all(p.dtype == torch.float32 for p in m.parameters() if p.requires_grad)
        return m

    gpu = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info()
    print(
        torch.cuda.get_device_name(0),
        f"{free / 2**30:.2f} of {total / 2**30:.2f} GiB free before model load",
    )
    if free < 4.5 * 2**30:
        print(
            "Low free GPU memory. Close other GPU applications to leave room for the decoder."
        )
    model = build()
    assert (
        max(
            len(p) + (len(targets[u]) if u in targets else LIMIT)
            for (u, lang), p in prompts.items()
        )
        <= model.config.max_position_embeddings
    )
    args.offload = args.offload or free < 4.5 * 2**30
    model.eval()
    assert model.config.image_token_id == tok.convert_tokens_to_ids("<|image_pad|>")
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 114688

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
    keys = train_keys
    slots = {key: i for i, key in enumerate(keys)}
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

    @lru_cache(maxsize=1024)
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
        return tok.decode(ids, skip_special_tokens=True).strip(), not any(
            t in stops for t in ids
        )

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
            record.extend([avg] * len(part))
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
            raise FloatingPointError(
                f"No nonzero gradients in round {round_number}, {languages}"
            )
        return completed, nonzero

    @torch.no_grad()
    def delta_norm(before, after):
        change = (
            torch.stack(
                [(v - u).square().sum() for u, v in zip(before, after, strict=True)]
            )
            .sum()
            .sqrt()
            .item()
        )
        if not math.isfinite(change) or change == 0:
            raise FloatingPointError(
                "No finite nonzero adapter change across this block. Inspect gradients."
            )
        return change

    def train_round(m, arm, rows, round_number):
        history = []
        en = []
        start = snap(m)
        audit = {}

        def train_path(label, languages, losses):
            assert all(torch.equal(p, v) for p, v in zip(pars(m), start, strict=True))
            steps, nonzero = update(m, rows, languages, losses, round_number)
            result = snap(m)
            audit[label + "_steps"] = steps
            audit[label + "_nonzero_steps"] = nonzero
            audit[label + "_delta_l2"] = delta_norm(start, result)
            return result

        if arm == "central":
            train_path("central", ["bn", "en"], history)
        else:
            assert arm == "fed"
            a = train_path("hospital_A_bn", ["bn"], history)
            put(m, start)
            b = train_path("hospital_B_en", ["en"], en)
            # Equal numbers of examples at both clients in each round.
            assert len(history) == len(en) == len(rows)
            put(m, [(u + v) * 0.5 for u, v in zip(a, b, strict=True)])
            assert all(
                torch.equal(p, (u + v) * 0.5)
                for p, u, v in zip(pars(m), a, b, strict=True)
            )
            audit["global_delta_l2"] = delta_norm(start, pars(m))
        assert all(
            torch.equal(a.A, original)
            for a, original in zip(
                (a for a in m.modules() if isinstance(a, FixedA)), fixed_a, strict=True
            )
        )
        return dict(
            loss=float(np.mean(history + en)),
            **audit,
            **({"bn": float(np.mean(history)), "en": float(np.mean(en))} if en else {}),
        )

    @torch.no_grad()
    def validate(m):
        rows = val.to_dict("records")
        result = {}
        for lang in ("en", "bn"):
            total = torch.zeros((), device=gpu, dtype=torch.float64)
            tick = time.monotonic()
            for count, row in enumerate(rows, 1):
                total.add_(loss(m, row, lang))
                if count % 100 == 0:
                    torch.cuda.synchronize()
                    print(
                        args.arm,
                        "validation",
                        lang,
                        count,
                        "/",
                        len(rows),
                        "ETA seconds",
                        round((time.monotonic() - tick) * (len(rows) - count) / count),
                    )
            result[lang] = total.item() / len(rows)
        return result

    arm = args.arm
    print(arm, torch.cuda.get_device_name(0))
    memory_log = []
    mempath = OUT / (arm + "_memory.json")
    if mempath.exists():
        try:
            previous = json.loads(mempath.read_text(encoding="utf-8"))
            if isinstance(previous, list):
                memory_log = previous
        except ValueError:
            print("Ignoring unreadable memory history.")

    def monitor(stage):
        torch.cuda.synchronize()
        reading = dict(
            stage=stage,
            pid=os.getpid(),
            time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            offload=args.offload,
            allocator_retries=int(
                torch.cuda.memory_stats().get("num_alloc_retries", 0)
            ),
            allocator_ooms=int(torch.cuda.memory_stats().get("num_ooms", 0)),
            rss_MiB=round(psutil.Process().memory_info().rss / 2**20, 2),
            allocated_MiB=round(torch.cuda.memory_allocated() / 2**20, 2),
            reserved_MiB=round(torch.cuda.memory_reserved() / 2**20, 2),
            peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 2),
            peak_rss_MiB=round(
                getattr(
                    psutil.Process().memory_info(),
                    "peak_wset",
                    psutil.Process().memory_info().rss,
                )
                / 2**20,
                2,
            ),
            cached_images=visual.cache_info().currsize,
            feature_cache=len(keys) if feature_path.exists() else 0,
            peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2**20, 2),
            free_MiB=round(torch.cuda.mem_get_info()[0] / 2**20, 2),
        )
        memory_log.append(reading)
        write_json(mempath, memory_log)
        print(arm, reading, flush=True)

    monitor("model_on_cpu")
    write_json(
        OUT / (arm + "_environment.json"),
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
            adapters={
                k: v.cpu()
                for k, v in model.state_dict().items()
                if k.endswith((".A", ".B"))
            },
        )
        state["checksum"] = checkpoint_digest(state)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return state["checksum"]

    path = OUT / (arm + ".pt")
    reset(model, SEED)
    log = []
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert saved.get("protocol") == protocol, "Checkpoint protocol mismatch"
        checkpoint_id = saved["checksum"]
        assert checkpoint_digest(saved) == checkpoint_id, "Damaged checkpoint"
        assert saved["run"] == RUN_ID and saved["arm"] == arm and saved["seed"] == SEED
        assert set(saved["adapters"]) == {
            k for k in model.state_dict() if k.endswith((".A", ".B"))
        }
        for key, t in saved["adapters"].items():
            assert t.shape == model.state_dict()[key].shape
            assert torch.isfinite(t).all() and t.dtype == torch.float32
            if key.endswith(".A"):
                assert torch.equal(t, model.state_dict()[key].cpu())
        model.load_state_dict(saved["adapters"], strict=False)
        log = saved["log"]
        del saved
        assert [x["round"] for x in log] == list(range(1, len(log) + 1)) and len(
            log
        ) <= ROUNDS
        assert all(
            x["rows"] == len(chunks[i])
            and x["uids"] == digest([r["uid"] for r in chunks[i]])
            and all(
                math.isfinite(x[k])
                for k in (
                    ["seconds", "loss", "bn", "en"]
                    if arm == "fed"
                    else ["seconds", "loss"]
                )
            )
            for i, x in enumerate(log)
        )
        if log and log[-1]["offload"]:
            args.offload = True
        print(
            arm, "resuming after", len(log), "blocks, activation offload:", args.offload
        )

    # Compare the optimized loss with the pinned model's standard multimodal logits.
    @torch.no_grad()
    def check_loss():
        probe = chunks[0][0]
        for lang in ("bn", "en"):
            x, first = encoded_input(probe, lang, True)
            model.rope_deltas = None
            logits = model(**x, use_cache=False).logits
            ref = F.cross_entropy(
                logits[0, first - 1 : -1].float(), x["input_ids"][0, first:]
            )
            del logits, x
            actual = loss(model, probe, lang)
            print(arm, lang, "reference and optimized loss", ref.item(), actual.item())
            torch.testing.assert_close(ref, actual, atol=0.02, rtol=0.01)

    if not feature_path.exists() or not test_path.exists():
        model.visual.to(gpu)
        encode_images(keys, feature_path)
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
        t.untyped_storage().data_ptr()
        for t in (*model.parameters(), *model.buffers())
        if t.is_cuda
    }
    model.eval()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    feature_matrix = open_features(feature_path, keys)
    check_loss()
    fixed_a = [a.A.detach().clone() for a in model.modules() if isinstance(a, FixedA)]
    monitor("training_ready")
    for j in range(len(log), len(chunks)):
        start = time.monotonic()
        rows = chunks[j]
        seen = {"en": Counter(), "bn": Counter()}
        rec = train_round(model, arm, rows, j + 1)
        for lang in seen:
            assert seen[lang] == Counter(r["uid"] for r in rows), (
                "Duplicate or missing training example"
            )
        assert all(math.isfinite(x) for x in rec.values())
        rec.update(round=j + 1, rows=len(rows), seconds=time.monotonic() - start)
        rec.update(uids=digest([r["uid"] for r in rows]), offload=args.offload)
        log.append(rec)
        checkpoint_id = commit_checkpoint()
        monitor(f"round_{j + 1}")
        print(
            arm,
            rec,
            "training minutes remaining (rough)",
            round(
                np.mean([v["seconds"] for v in log[-3:]]) * (ROUNDS - len(log)) / 60, 1
            ),
            flush=True,
        )
    assert sum(x["rows"] for x in log) == len(fit)
    for label in (
        ["central"] if arm == "central" else ["hospital_A_bn", "hospital_B_en"]
    ):
        assert sum(x[label + "_steps"] for x in log) == 756
        assert all(
            0 < x[label + "_nonzero_steps"] <= x[label + "_steps"]
            and 0 < x[label + "_delta_l2"] < math.inf
            for x in log
        )
    assert any(torch.count_nonzero(p).item() for p in pars(model))
    summary = OUT / (arm + ".json")
    prior = {}
    if summary.is_file():
        try:
            prior = json.loads(summary.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError):
            print("Rebuilding invalid validation summary.")
    v = prior.get("validation") if isinstance(prior, dict) else None
    if not (
        isinstance(v, dict)
        and set(v) == {"en", "bn"}
        and prior.get("validation_id") == digest([checkpoint_id, v])
    ):
        v = validate(model)
    assert all(math.isfinite(x) for x in v.values())
    monitor("validated")
    write_json(
        summary,
        dict(
            train=log,
            validation=v,
            validation_id=digest([checkpoint_id, v]),
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )

    def evaluate(label):
        output = cache / (label + "_predictions.json")
        signature = hashlib.sha256()
        signature.update((protocol + label).encode())
        for p in pars(model):
            signature.update(p.detach().cpu().numpy().tobytes())
        stamp = signature.hexdigest()
        progress = OUT / (label + "_progress.json")
        done = {}
        if progress.exists():
            try:
                old = json.loads(progress.read_text(encoding="utf-8"))
                candidate = old["done"]
                if (
                    old["stamp"] == stamp
                    and isinstance(candidate, dict)
                    and old["checksum"] == digest([stamp, candidate])
                ):
                    done = candidate
                else:
                    print("Rebuilding stale evaluation progress for", label)
            except (ValueError, KeyError, TypeError):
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
                write_json(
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
        write_json(output, d.to_dict("records"))
        monitor(label + "_evaluated")

    del feature_matrix
    torch.cuda.empty_cache()
    slots = {key: i for i, key in enumerate(test_keys)}
    feature_matrix = open_features(test_path, test_keys)
    monitor("generation_ready")
    evaluate(arm)
    if arm == "central":
        reset(model, SEED)
        assert all(torch.count_nonzero(p).item() == 0 for p in pars(model))
        evaluate("pretrained")
    monitor("finished")
    doc = json.loads(summary.read_text(encoding="utf-8"))
    doc["peak_GiB"] = max(x["peak_MiB"] for x in memory_log) / 1024
    write_json(summary, doc)
    sys.exit(0)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

models = ["pretrained", "central", "fed"]
pred = pd.concat(
    [
        pd.DataFrame(
            json.loads((cache / (m + "_predictions.json")).read_text(encoding="utf-8"))
        )
        for m in models
    ],
    ignore_index=True,
)
assert len(pred) == 600 and not pred.duplicated(["uid", "arm"]).any()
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
temporary.cleanup()


def norm(a):
    return " ".join(unicodedata.normalize("NFKC", a).casefold().split()).strip(" .!?")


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
    assert d.groupby("uid").size().eq(3).all()
    d["mean_accuracy"] = (d.en.astype(float) + d.bn.astype(float)) / 2
    d["both"] = d.en & d.bn
    d["en_only"] = d.en & ~d.bn
    d["bn_only"] = d.bn & ~d.en
    d["neither"] = ~d.en & ~d.bn
    assert d[["both", "en_only", "bn_only", "neither"]].sum(axis=1).eq(1).all()
    assert d[["flip", "agreement", "invalid_pair"]].sum(axis=1).eq(1).all()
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
    if name == "exact":
        d.to_json(OUT / "exact_per_pair.json", orient="records", force_ascii=False)
        d.to_csv(OUT / "exact_per_pair.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(807)
    tables = []
    for cat, sub in [("overall", d), *list(d.groupby("category"))]:
        # One cluster draw is shared by both languages and all three arms.
        a = sub.groupby(["patient", "uid", "arm"])[metrics].mean().unstack("arm")
        cluster = a.groupby(level=0).sum()
        size = a.groupby(level=0).size().values
        n = len(size)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=5000)])
        values = {}
        for arm in models:
            z = (w @ cluster.xs(arm, axis=1, level=1)[metrics].values) / (w @ size)[
                :, None
            ]
            gap = z[:, 0] - z[:, 1]
            values[arm] = np.column_stack([z, gap, np.abs(gap)])
        values["fed_minus_central"] = values["fed"] - values["central"]
        for arm in ["central", "fed"]:
            values[arm + "_minus_pretrained"] = values[arm] - values["pretrained"]

        # Project signed intervals through absolute value. For a difference, use
        # two 97.5% intervals (Bonferroni). Avoid folding bootstrap noise at zero.
        def magnitude_interval(label, alpha, values=values):
            lbound, ubound = np.quantile(
                values[label][1:, -2], [alpha / 2, 1 - alpha / 2]
            )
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
                tables.append(
                    [cat, len(a), n, arm, key, 100 * z[0, k], 100 * lo, 100 * hi]
                )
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
    out.to_json(OUT / (name + "_intervals.json"), orient="records")
    out.to_csv(OUT / (name + "_intervals.csv"), index=False)
    if name == "exact":
        primary = out.query(
            "arm=='fed_minus_central' and category=='overall' and metric=='gap'"
        ).iloc[0]
        summary = (
            out.query("category=='overall' and metric=='gap'")
            .set_index("arm")
            .estimate.to_dict()
        )
        central_gap, fed_gap = summary["central"], summary["fed"]
        change = abs(fed_gap) - abs(central_gap)
        direction = "uncertain"
        if primary.low > 0:
            direction = "shift toward English relative to centralized"
        if primary.high < 0:
            direction = "shift toward Bangla relative to centralized"
        patterns = {}
        for category, block in out.groupby("category"):
            indexed = block.set_index(["arm", "metric"])
            c = float(indexed.loc[("central", "gap"), "estimate"])
            f = float(indexed.loc[("fed", "gap"), "estimate"])
            mag = indexed.loc[("fed_minus_central", "abs_gap")]
            delta = abs(f) - abs(c)
            patterns[category] = dict(
                observed=(
                    "zero in both"
                    if c == f == 0
                    else "introduced descriptively"
                    if c == 0
                    else "amplified"
                    if delta > 1e-8
                    else "reduced"
                    if delta < -1e-8
                    else "unchanged magnitude"
                ),
                reversed_sign=c * f < 0,
                central_gap_pp=c,
                fed_gap_pp=f,
                delta_abs_pp=delta,
                projected_bounds_pp=[float(mag.low), float(mag.high)],
                magnitude_evidence=(
                    "increase"
                    if mag.low > 0
                    else "decrease"
                    if mag.high < 0
                    else "inconclusive"
                ),
            )
        write_json(
            OUT / "primary.json",
            dict(
                descriptive_patterns=patterns,
                estimate_pp=float(primary.estimate),
                signed_gap_pp={arm: float(summary[arm]) for arm in models},
                change_in_magnitude_pp=float(change),
                reversal=bool(central_gap * fed_gap < 0),
                observed_magnitude="larger"
                if change > 1e-8
                else "smaller"
                if change < -1e-8
                else "unchanged",
                CI95_pp=[float(primary.low), float(primary.high)],
                interpretation=direction,
                endpoint="Difference of EN minus BN normalized exact-match gaps, federated minus centralized",
                notes=[
                    "Question weighted. 5000 paired patient bootstrap draws, seed 807. Intervals conditional on seed 17.",
                    "Absolute gap bounds project signed percentile intervals, with Bonferroni for differences. Degenerate intervals do not establish equivalence. Secondary/category comparisons are exploratory.",
                    "An observed zero does not establish absence of bias. Introduction and reversal are descriptive only.",
                    "Flip requires two different nonempty outputs. Agreement, flip and invalid pair sum to 100%.",
                    "A signed shift alone cannot establish introduction, amplification or reduction. Examine both gaps and direction reversals.",
                    "Agreement can include two wrong answers. Wording differences, unequal translations and English-output instructions can affect scores.",
                    "Proxy merges selected chest X-ray and negative-condition phrases. No automatic score establishes clinical equivalence.",
                ],
            ),
        )
    print(
        name,
        out.query("category=='overall'")
        .pivot(index="metric", columns="arm", values="estimate")
        .round(2),
    )
    print(
        out.query("arm=='fed_minus_central' and metric in ['gap','abs_gap','flip']")
        .round(2)
        .to_string(index=False)
    )


report(automatic(norm), "exact")
report(automatic(canon), "proxy")


def render(out):
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    data = pd.DataFrame(
        json.loads((out / "exact_intervals.json").read_text(encoding="utf-8"))
    )
    colors = ["#1262A3", "#B54C20"]
    arms = ["central", "fed"]
    names = ["Centralized", "Federated"]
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
        }
    )

    def save(f, name, title, note):
        f.suptitle(
            title, x=0.04, ha="left", fontsize=17, weight="bold", color="#142D46"
        )
        f.text(0.04, 0.025, note, color="#435267", fontsize=9)
        f.tight_layout(rect=(0.02, 0.08, 0.99, 0.94), pad=1.5)
        for ext in ["pdf", "png"]:
            f.savefig(folder / (name + "." + ext), dpi=300, bbox_inches="tight")
        plt.close(f)

    def rows(a, k):
        return (
            data[(data.arm == a) & (data.metric == k)].set_index("category").loc[cats]
        )

    def dots(ax, d, y, c, label):
        ax.hlines(y, d.low, d.high, color=c, lw=1.7)
        ax.scatter(d.estimate, y, color=c, s=34, label=label, zorder=3)

    for i, a in enumerate(arms):
        f, axs = plt.subplots(2, 2, figsize=(12, 8))
        doc = json.loads((out / f"{a}.json").read_text(encoding="utf-8"))
        h = pd.DataFrame(doc["train"])
        axs[0, 0].plot(h["round"], h.loss, "o-", color=colors[i])
        axs[0, 0].set_title("Training loss by " + ("block" if not i else "round"))
        axs[0, 1].bar(
            ["English", "Bangla"],
            [doc["validation"][k] for k in ("en", "bn")],
            color=colors,
        )
        axs[0, 1].set_title("Validation loss after one epoch")
        axs[0, 0].set(xlabel="Round" if i else "Block", ylabel="Mean loss (nats/token)")
        axs[0, 1].set_ylabel("Mean loss (nats/token)")
        for j, k in enumerate(["en", "bn"]):
            dots(
                axs[1, 0],
                rows(a, k),
                np.arange(len(cats)) + j * 0.24,
                colors[j],
                ["English", "Bangla"][j],
            )
        axs[1, 0].set(
            yticks=np.arange(len(cats)) + 0.12,
            yticklabels=cats,
            xlim=(-3, 103),
            title="Exact match (%)",
        )
        axs[1, 0].invert_yaxis()
        axs[1, 0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        if i:
            for j, k in enumerate(["en", "bn"]):
                axs[1, 1].plot(
                    h["round"],
                    h[k],
                    color=colors[j],
                    label=["English", "Bangla"][j],
                )
            axs[1, 1].set(xlabel="Round", ylabel="Mean loss (nats/token)")
            axs[1, 1].legend()
            axs[1, 1].set_title("Client training loss")
        else:
            for j, k in enumerate(["both", "en_only", "bn_only", "neither"]):
                val = rows(a, k).estimate.iloc[0]
                axs[1, 1].barh(
                    ["Both correct", "English only", "Bangla only", "Neither"][j],
                    val,
                    color="#1262A3",
                )
                axs[1, 1].text(val + 1, j, f"{val:.1f}%", va="center")
            axs[1, 1].set(title="Paired outcomes", xlim=(0, 115))
        save(
            f,
            a,
            names[i] + "   /   Training and test results",
            "Loss is token negative log likelihood averaged per answer. Test intervals use patient resampling.",
        )
    f, axs = plt.subplots(1, 2, figsize=(13, 6))
    for j, ax in enumerate(axs):
        for i, a in enumerate(arms + ["pretrained"]):
            d = (
                pd.DataFrame(
                    [
                        rows(a, k).iloc[0]
                        for k in [
                            "en",
                            "bn",
                            "agreement",
                            "same_wrong",
                            "flip",
                            "both",
                            "en_only",
                            "bn_only",
                            "neither",
                        ]
                    ]
                )
                if not j
                else rows(a, "gap")
            )
            dots(
                ax,
                d,
                np.arange(len(d)) + i * 0.23,
                (colors + ["#397862"])[i],
                (names + ["Pretrained"])[i],
            )
        ax.set(
            yticks=np.arange(len(d)) + 0.23,
            yticklabels=cats
            if j
            else [
                "English",
                "Bangla",
                "Same answer",
                "Same wrong answer",
                "Different nonempty",
                "Both correct",
                "English only",
                "Bangla only",
                "Neither",
            ],
            title=[
                "Paired test outcomes (%)",
                "English minus Bangla (percentage points)",
            ][j],
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#8895AB", ls=":")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    save(
        f,
        "comparison",
        "Question language and accuracy   /   200 paired questions",
        "Normalized exact match for seed 17. A wording change can preserve meaning. Lines show 95% patient bootstrap intervals.",
    )
    f, axs = plt.subplots(1, 3, figsize=(14, 5))
    for ax, k, t in zip(
        axs,
        ["gap", "both", "flip"],
        ["Signed language gap", "Both correct", "Different nonempty answers"],
        strict=True,
    ):
        d = rows("fed_minus_central", k)
        ax.axvline(0, color="#555555", ls=":")
        dots(ax, d, np.arange(len(cats)), "#007B73", t)
        ax.set(yticks=np.arange(len(cats)), yticklabels=cats, title=t)
        ax.invert_yaxis()
    save(
        f,
        "differences",
        "Federated minus centralized   /   Percentage points",
        "Positive values indicate an increase. Intervals use 5,000 paired patient resamples and do not capture all training uncertainty.",
    )

    f, axs = plt.subplots(1, 2, figsize=(13, 6))
    for i, a in enumerate(arms + ["pretrained"]):
        dots(
            axs[0],
            rows(a, "abs_gap"),
            np.arange(len(cats)) + i * 0.23,
            (colors + ["#397862"])[i],
            (names + ["Pretrained"])[i],
        )
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    axs[0].set(
        yticks=np.arange(len(cats)) + 0.23,
        yticklabels=cats,
        title="Absolute accuracy gap (percentage points)",
    )
    dots(
        axs[1],
        rows("fed_minus_central", "abs_gap"),
        np.arange(len(cats)),
        "#007B73",
        "Difference",
    )
    axs[1].set(
        yticks=np.arange(len(cats)),
        yticklabels=cats,
        title="Federated minus centralized (percentage points)",
    )
    for ax in axs:
        ax.axvline(0, color="#8895AB", ls=":")
        ax.invert_yaxis()
    save(
        f,
        "magnitude",
        "Magnitude of the English–Bangla gap",
        "Projected 95% patient bootstrap bounds. Difference bounds use Bonferroni adjustment. Positive change means a larger gap.",
    )


render(OUT)
write_json(OUT / "COMPLETE.json", dict(protocol=protocol, run=RUN_ID, seed=SEED))
print("Finished. Keep private:", OUT)
print(
    "Exact match and proxy scores measure wording. Clinical equivalence requires independent review."
)

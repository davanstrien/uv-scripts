# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate[hf]==0.3.7",
#     "pillow>=10",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.30.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
Decoupled two-stage PaddleOCR-VL-1.8 batch OCR via saturate (PP-DocLayoutV4 + vLLM).

Companion to `paddleocr-vl-1.8.py` built for large datasets and Storage Buckets:
- Runs `PP-DocLayoutV4` in a persistent GPU worker (batched at ~22-33 pages/s) and
  drives all detected region crops through an in-job `vllm serve` instance via
  `saturate`'s adaptive concurrency (`Auto()`), streaming pages in bounded waves so
  disk stays flat at any archive size.
- Measured on 50 dense 1768-1929 Encyclopaedia Britannica pages (745 crops):
  1.14 pages/s (18.6 crops/s, 7,083 tok/s, ~$0.24/1k pages) on `a10g-small` (+65%
  faster than sequential `paddleocr-vl-1.8.py`), and 2.32 pages/s (40.1 crops/s,
  15,283 tok/s) on `rtx-pro-6000` with 4 API servers.
- Outputs one row per page with BOTH flat reading text (`markdown`, `search_text` with
  long-s `ſ` -> `s` normalized) AND full structured `layout_blocks` JSON (pixel bboxes,
  scores, semantic labels such as `header`, `paragraph_title`, `aside_text`, `footnote`,
  `table`, `figure_title`, and per-block text).
- Supports Hub datasets (`org/dataset`) and Bucket/local image globs
  (`hf://buckets/org/bucket/pages/**/*.jp2`), `--shard rank/world` fan-out, page-level
  crash-safe resume, and fail-closed `--private`.

Run on HF Jobs (smoke test first with `--max-samples 10 --private`):

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py \\
      uv-scripts/ocr-demo your-username/ocr-out --max-samples 10 --private

Bucket-to-bucket fan-out (e.g. 4 shards over JP2/PNG/JPG pages):

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py \\
      "hf://buckets/your-org/scans/pages/**/*.jp2" \\
      "hf://buckets/your-org/scans/predictions/paddleocr-vl-1.8" \\
      --shard 0/4 --private

Model: PaddlePaddle/PaddleOCR-VL-1.8 (0.9B VLM) + PaddlePaddle/PP-DocLayoutV4 (Apache-2.0).
The SERVING dict below is the per-model tuning prior. Agents can `ast.literal_eval` it
without running the script; the script itself consumes it.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py"
DEFAULT_MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"
PADDLE_PYTHON = "/opt/paddle/bin/python"

# Serving starting values for decoupled PP-DocLayoutV4 + PaddleOCR-VL-1.8 (0.9B).
# - gpu_memory_utilization 0.80 leaves ~4.8 GB headroom on 24 GB GPUs for the
#   persistent PP-DocLayoutV4 layout worker (~1.1 GB VRAM) while giving vLLM ~17 GB KV.
# - api_servers 4 when CPU_CORES >= 12 feeds large GPUs (rtx-pro-6000) without CPU stalls.
SERVING: dict[str, Any] = {
    "model": DEFAULT_MODEL,
    "revision": "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f",
    "layout_model": "PaddlePaddle/PP-DocLayoutV4",
    "image": "cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.30.0",
    "context": 8192,
    "gpu_memory_utilization": 0.80,
    "serve_args": [
        "--max-num-batched-tokens", "16384",
        "--limit-mm-per-prompt", '{"image": 1}',
        "--mm-processor-cache-gb", "0",
        "--no-enable-prefix-caching",
    ],
    "api_servers": 4,
    "api_servers_min_cores": 12,
    "max_tokens": 1536,
    "temperature": 0.0,
    "repetition_penalty": 1.05,
    "longest_edge": 2400,
    "layout_batch_size": 8,
    "wave_size": 256,
}

IMAGE_ONLY_LABELS = frozenset({"image", "figure", "seal", "chart"})
DEFAULT_BODY_IGNORE = frozenset({"header", "footer", "number", "header_image", "footer_image"})
HUB_URI_PREFIXES = ("hf://datasets/", "hf://buckets/")

# Persistent GPU layout worker running inside the image's /opt/paddle venv.
# Reads one JSON request line (`{"paths": [...], "batch_size": 8}`) from stdin
# and writes one JSON response line (`{"predict_s": ..., "pages": [...]}`) to stdout.
_LAYOUT_WORKER_CODE = r"""
import json, sys, time
from paddlex import create_model

device = sys.argv[1]
model = create_model(model_name="PP-DocLayoutV4", device=device)
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("quit"):
        break
    paths = req["paths"]
    bs = int(req.get("batch_size", 8))
    t0 = time.time()
    preds = list(model.predict(paths, batch_size=bs))
    dt = time.time() - t0
    pages_out = []
    for p, res in zip(paths, preds):
        raw = res.json if isinstance(res.json, dict) else {}
        boxes = (raw.get("res") or raw).get("boxes") or []
        clean = []
        for idx, b in enumerate(boxes):
            coord = b.get("coordinate") or b.get("bbox")
            if coord and len(coord) >= 4:
                score = float(b.get("score", 1.0)) if b.get("score") is not None else 1.0
                clean.append({
                    "label": str(b.get("label") or "text").strip().lower(),
                    "bbox": [round(float(x), 1) for x in coord[:4]],
                    "score": round(score, 4),
                    "order": int(b.get("order", idx)) if b.get("order") is not None else idx,
                })
        pages_out.append({"path": p, "boxes": clean})
    sys.stdout.write(json.dumps({"predict_s": round(dt, 3), "pages": pages_out}) + "\n")
    sys.stdout.flush()
"""


def _paddle_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
    if sys.prefix != sys.base_prefix:
        own = os.path.realpath(os.path.join(sys.prefix, "bin"))
        env["PATH"] = os.pathsep.join(
            p for p in env.get("PATH", "").split(os.pathsep) if p and os.path.realpath(p) != own
        )
    pb = os.path.dirname(os.path.abspath(PADDLE_PYTHON))
    env["VIRTUAL_ENV"] = os.path.dirname(pb)
    env["PATH"] = os.pathsep.join([pb, env.get("PATH", "")])
    env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    env.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    return env


class LayoutWorker:
    """Persistent PP-DocLayoutV4 worker in `/opt/paddle/bin/python` so the model loads once."""

    def __init__(self, device: str = "gpu:0") -> None:
        self.device = device
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> LayoutWorker:
        if not Path(PADDLE_PYTHON).exists():
            sys.exit(
                f"Expected Paddle layout Python at {PADDLE_PYTHON}; run inside {SERVING['image']}"
            )
        self.proc = subprocess.Popen(
            [PADDLE_PYTHON, "-u", "-c", _LAYOUT_WORKER_CODE, self.device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            env=_paddle_env(),
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            rc = self.proc.poll()
            raise RuntimeError(f"PP-DocLayoutV4 worker failed to start (exit={rc})")
        return self

    def predict(self, paths: list[str], batch_size: int) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"paths": paths, "batch_size": batch_size}) + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            rc = self.proc.poll()
            raise RuntimeError(f"PP-DocLayoutV4 worker exited unexpectedly (exit={rc})")
        return json.loads(resp)

    def __exit__(self, *args: object) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write('{"quit": true}\n')
                self.proc.stdin.flush()
                self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)


def is_hub_repo_id(value: str) -> bool:
    return bool(re.fullmatch(r"[\w-][\w.-]*/[\w.-]*[\w-]", value) and not os.path.exists(value))


def hub_target(uri: str) -> tuple[str, str] | None:
    for prefix, kind in (("hf://datasets/", "dataset"), ("hf://buckets/", "bucket")):
        if uri.startswith(prefix):
            parts = [p for p in uri[len(prefix):].split("/") if p]
            if len(parts) >= 2:
                return kind, f"{parts[0]}/{parts[1]}"
    return None


def ensure_private_output(output_uri: str) -> None:
    """Fail closed: create missing Hub dataset/bucket private and refuse existing public targets."""
    target = hub_target(output_uri)
    if target is None:
        sys.exit(
            f"refusing --private: {output_uri!r} is not a Hub dataset or bucket output; "
            "local paths have no Hub visibility"
        )
    kind, repo = target
    from huggingface_hub import HfApi
    from huggingface_hub.errors import BucketNotFoundError, GatedRepoError, RepositoryNotFoundError

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if kind == "dataset":
        try:
            info = api.dataset_info(repo)
        except GatedRepoError:
            raise
        except RepositoryNotFoundError:
            api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
            info = api.dataset_info(repo)
    else:
        try:
            info = api.bucket_info(repo)
        except BucketNotFoundError:
            api.create_bucket(repo, private=True, exist_ok=True)
            info = api.bucket_info(repo)
    if info.private is not True:
        sys.exit(f"refusing --private: {kind} {repo!r} exists and is not private")


def enter_compile_cache(stack: contextlib.ExitStack, cache_uri: str, model: str, image: str) -> None:
    """Opt-in read-only vLLM compile_cache restore; fails open on setup/restore errors."""
    cache_uri = cache_uri.strip()
    if not cache_uri:
        return
    # compile_cache restores compiled kernels and code: point this only at a bucket you trust.
    try:
        location = None if cache_uri.lower() in ("1", "true") else cache_uri
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            from saturate.labs.compile_cache import compile_cache, default_key

            key = default_key("vllm", model, image=image)
        cache = stack.enter_context(compile_cache(location, engine="vllm", key=key, save=False))
        print(f"compile_cache: restore={cache.report.restore} archive={cache.report.archive}", file=sys.stderr)
    except Exception as exc:  # fail open: the run works without the cache
        print(f"compile_cache: skipped ({type(exc).__name__}: {exc})", file=sys.stderr)


def parse_shard(spec: str) -> tuple[int, int]:
    parts = spec.split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected RANK/WORLD, e.g. 0/4")
    rank, world = int(parts[0]), int(parts[1])
    if world < 1 or not (0 <= rank < world):
        raise argparse.ArgumentTypeError(f"invalid shard {spec!r}")
    return rank, world


def prompt_for_label(label: str) -> str:
    if label == "table":
        return "Table Recognition:"
    if "formula" in label:
        return "Formula Recognition:"
    return "OCR:"


def to_rgb_pil(value: Any, longest_edge: int) -> Any:
    from PIL import Image

    if isinstance(value, Image.Image):
        im = value
    elif isinstance(value, dict) and value.get("bytes"):
        im = Image.open(io.BytesIO(value["bytes"]))
    elif isinstance(value, (bytes, bytearray)):
        im = Image.open(io.BytesIO(value))
    elif isinstance(value, (str, Path)):
        im = Image.open(value)
    else:
        raise ValueError(f"unsupported image value: {type(value)}")
    im = im.convert("RGB")
    if longest_edge > 0 and max(im.size) > longest_edge:
        scale = longest_edge / max(im.size)
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
    return im


def write_card(args: argparse.Namespace) -> None:
    from huggingface_hub import DatasetCard, DatasetCardData

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    flavor = os.environ.get("HF_JOB_FLAVOR")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{flavor}`)" if flavor else "")
    ) if on_jobs else "Generated"
    argv = list(sys.argv[1:])
    if args.output in argv:
        idx_out = argv.index(args.output, argv.index(args.input) + 1) if args.input in argv else argv.index(args.output)
        argv[idx_out] = "<output>"
    command = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", shlex.join(argv))
    src_ds = [args.input] if is_hub_repo_id(args.input) else None
    data = DatasetCardData(
        tags=["ocr", "document-processing", "paddleocr-vl-1.8", "uv-script", "generated"]
        + (["hf_jobs"] if on_jobs else []),
        task_categories=["image-to-text"],
        source_datasets=src_ds,
    )
    card = DatasetCard(
        f"---\n{data.to_yaml()}\n---\n\n"
        f"# {args.output}\n\n"
        f"{origin} with [`paddleocr-vl-1.8-saturate.py`]({SCRIPT_URL}) from [uv-scripts](https://huggingface.co/uv-scripts).\n\n"
        f"Each page row carries flat body `markdown`, long-s normalized `search_text`, and structured `layout_blocks` JSON (`PP-DocLayoutV4` bboxes + semantic labels + text).\n\n"
        f"```bash\nhf jobs uv run{' --flavor ' + flavor if flavor else ''} {SCRIPT_URL} -- {command}\n```\n"
    )
    card.push_to_hub(args.output, token=os.environ.get("HF_TOKEN"))


def iter_input_pages(args: argparse.Namespace, rank: int, world: int):
    """Yield `(page_id, raw_image_value)` from a Hub dataset or Bucket/local glob."""
    from saturate import bucket_rows, dataset_rows, shard_select

    if is_hub_repo_id(args.input):
        if args.id_column is None:
            ids: Any = "index"
        elif args.id_column in ("index", "content"):
            ids = lambda example: example[args.id_column]  # noqa: E731
        else:
            ids = args.id_column
        rows = dataset_rows(
            args.input,
            config=args.config,
            split=args.split,
            columns=[args.image_column],
            ids=ids,
            limit=args.limit,
        )
        if world > 1:
            rows = shard_select(rows, rank=rank, world=world)
        for row_id, row in rows:
            yield str(row_id), row[args.image_column]
    else:
        rows = bucket_rows(args.input, ids="path", limit=args.limit, read=True)
        if world > 1:
            rows = shard_select(rows, rank=rank, world=world)
        for row_id, row in rows:
            pid = Path(str(row_id)).stem if args.stem_ids else str(row_id)
            yield pid, row["bytes"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Decoupled PP-DocLayoutV4 + saturate(PaddleOCR-VL-1.8) batch OCR")
    ap.add_argument("input", help="Input Hub dataset id (org/name) or bucket/local image glob (hf://buckets/.../*.jp2)")
    ap.add_argument("output", help="Output Hub dataset id (org/name) or fsspec URI (hf://buckets/...)")
    ap.add_argument("--image-column", default="image", help="Image column name for Hub dataset inputs (default: image)")
    ap.add_argument("--config", default=None, help="Input dataset config name")
    ap.add_argument("--split", default="train", help="Input dataset split (default: train)")
    ap.add_argument("--id-column", default=None, help="Row id column for Hub dataset inputs (default: split-index)")
    ap.add_argument("--stem-ids", action="store_true", help="Use filename stem as page id for bucket/file inputs")
    ap.add_argument("--max-samples", "--limit", dest="limit", type=int, default=None,
                    help="Process only the first N pages (smoke test)")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="RANK/WORLD",
                    help="Process only shard RANK of WORLD for multi-Job fan-out (default: 0/1)")
    ap.add_argument("--wave-size", type=int, default=SERVING["wave_size"],
                    help="Pages per streaming layout->OCR->flush wave (default: %(default)s)")
    ap.add_argument("--layout-batch-size", type=int, default=SERVING["layout_batch_size"],
                    help="PP-DocLayoutV4 batch size (default: %(default)s)")
    ap.add_argument("--layout-device", default="gpu:0", help="PP-DocLayoutV4 device: gpu:0 or cpu (default: gpu:0)")
    ap.add_argument("--longest-edge", type=int, default=SERVING["longest_edge"],
                    help="Downscale pages above this pixel size (0 disables; default: %(default)s)")
    ap.add_argument("--keep-labels", nargs="+", default=[],
                    help="Labels normally omitted from flat markdown to keep (e.g. header footer number)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=SERVING["gpu_memory_utilization"],
                    help="vLLM --gpu-memory-utilization (default: %(default)s)")
    ap.add_argument("--max-tokens", type=int, default=SERVING["max_tokens"],
                    help="Max tokens per cropped block (default: %(default)s)")
    ap.add_argument("--max-window", type=int, default=128,
                    help="Upper bound for saturate Auto() crop concurrency (default: %(default)s)")
    ap.add_argument("--private", action="store_true",
                    help="Require a private Hub output dataset or bucket (refuses existing public outputs)")
    ap.add_argument("--retry-errors", action="store_true",
                    help="Re-process pages previously recorded as error rows")
    args = ap.parse_args()

    if args.wave_size < 1:
        ap.error("--wave-size must be at least 1")
    if args.layout_batch_size < 1:
        ap.error("--layout-batch-size must be at least 1")
    if not (0.1 <= args.gpu_memory_utilization <= 0.95):
        ap.error("--gpu-memory-utilization must be between 0.1 and 0.95")

    out_is_repo = is_hub_repo_id(args.output)
    output_uri = f"hf://datasets/{args.output}/data" if out_is_repo else args.output
    if args.private:
        ensure_private_output(output_uri)

    import pyarrow as pa
    from PIL import Image
    from saturate import Auto, Engine, ParquetSink, existing_ids, pump, read_output

    body_ignore = DEFAULT_BODY_IGNORE - set(args.keep_labels)
    done_ids = existing_ids(output_uri, retry_errors=args.retry_errors)
    if done_ids:
        print(f"resume: skipping {len(done_ids)} already completed page(s) in {output_uri}", file=sys.stderr)

    rank, world = args.shard
    page_schema = pa.schema([
        ("id", pa.string()),
        ("error", pa.string()),
        ("markdown", pa.string()),
        ("search_text", pa.string()),
        ("layout_blocks", pa.string()),
        ("n_blocks", pa.int32()),
        ("model", pa.string()),
        ("prompt_tokens", pa.int64()),
        ("completion_tokens", pa.int64()),
    ])
    crop_schema = pa.schema([
        ("id", pa.string()),
        ("error", pa.string()),
        ("page_id", pa.string()),
        ("block_id", pa.int32()),
        ("text", pa.string()),
        ("finish_reason", pa.string()),
        ("prompt_tokens", pa.int64()),
        ("completion_tokens", pa.int64()),
    ])

    cores = int(float(os.environ.get("CPU_CORES") or "4"))
    extra = [
        "--revision", SERVING["revision"],
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", str(SERVING["context"]),
        *SERVING["serve_args"],
    ]
    if cores >= SERVING["api_servers_min_cores"]:
        extra += ["--api-server-count", str(SERVING["api_servers"])]

    def to_request(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": SERVING["model"],
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{row['b64']}"}},
                    {"type": "text", "text": row["prompt"]},
                ],
            }],
            "temperature": SERVING["temperature"],
            "max_tokens": args.max_tokens,
            "repetition_penalty": SERVING["repetition_penalty"],
        }

    def parse_crop(row: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        ch = body["choices"][0]
        usage = body.get("usage") or {}
        return {
            "page_id": row["page_id"],
            "block_id": row["block_id"],
            "text": (ch["message"]["content"] or "").strip(),
            "finish_reason": ch.get("finish_reason") or "",
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }

    # Check if there is any pending work before booting GPU servers
    pending_iter = ((pid, img) for pid, img in iter_input_pages(args, rank, world) if pid not in done_ids)
    first_item = next(pending_iter, None)
    if first_item is None:
        print("All pages already completed; nothing to do.", file=sys.stderr)
        return

    def chained_pending():
        yield first_item
        yield from pending_iter

    total_pages_ok = 0
    total_pages_err = 0
    total_crops = 0
    total_layout_s = 0.0
    total_ocr_s = 0.0
    t_run0 = time.monotonic()

    with contextlib.ExitStack() as stack:
        enter_compile_cache(stack, os.environ.get("UV_SCRIPTS_COMPILE_CACHE", ""), SERVING["model"], SERVING["image"])
        endpoint = stack.enter_context(Engine(SERVING["model"], engine="vllm", extra_args=extra, boot_timeout=600))
        layout_worker = stack.enter_context(LayoutWorker(device=args.layout_device))
        page_sink = ParquetSink(output_uri, flush_every=args.wave_size, schema=page_schema)

        wave_idx = 0
        wave_buf: list[tuple[str, Any]] = []

        def flush_wave(items: list[tuple[str, Any]]) -> None:
            nonlocal wave_idx, total_pages_ok, total_pages_err, total_crops, total_layout_s, total_ocr_s
            wave_idx += 1
            wave_dir = Path(tempfile.mkdtemp(prefix=f"pvl18-wave{wave_idx}-"))
            try:
                jpg_paths: list[str] = []
                page_meta: dict[str, tuple[str, int, int]] = {}
                for idx_i, (pid, raw_img) in enumerate(items):
                    im = to_rgb_pil(raw_img, args.longest_edge)
                    jp = wave_dir / f"p{idx_i:05d}.jpg"
                    im.save(jp, format="JPEG", quality=92)
                    jpg_paths.append(str(jp))
                    page_meta[str(jp)] = (pid, im.width, im.height)

                lay = layout_worker.predict(jpg_paths, batch_size=args.layout_batch_size)
                total_layout_s += float(lay["predict_s"])

                crop_rows: list[tuple[str, dict[str, Any]]] = []
                page_skels: dict[str, list[dict[str, Any]]] = {}
                for pg in lay["pages"]:
                    pid, w, h = page_meta[pg["path"]]
                    boxes = sorted(pg["boxes"], key=lambda b: b["order"])
                    skel: list[dict[str, Any]] = []
                    with Image.open(pg["path"]) as im:
                        rgb = im.convert("RGB")
                        for b in boxes:
                            lbl = b["label"]
                            x0, y0, x1, y1 = b["bbox"]
                            ix0, iy0 = max(0, int(x0)), max(0, int(y0))
                            ix1, iy1 = min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
                            if ix1 - ix0 < 8 or iy1 - iy0 < 6:
                                continue
                            bid = len(skel)
                            skel.append({
                                "block_id": bid,
                                "label": lbl,
                                "bbox": [ix0, iy0, ix1, iy1],
                                "score": b["score"],
                                "text": "",
                                "finish_reason": "",
                            })
                            if lbl not in IMAGE_ONLY_LABELS:
                                buf = io.BytesIO()
                                rgb.crop((ix0, iy0, ix1, iy1)).save(buf, format="JPEG", quality=90)
                                crop_rows.append((
                                    f"{pid}__b{bid:03d}",
                                    {
                                        "page_id": pid,
                                        "block_id": bid,
                                        "prompt": prompt_for_label(lbl),
                                        "b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                                    },
                                ))
                    page_skels[pid] = skel

                total_crops += len(crop_rows)
                crop_results: dict[tuple[str, int], dict[str, Any]] = {}
                if crop_rows:
                    crop_sink_dir = wave_dir / "crops_out"
                    t_c0 = time.monotonic()
                    pump(
                        crop_rows,
                        to_request,
                        parse_crop,
                        endpoint,
                        str(crop_sink_dir),
                        window=Auto(initial=32, max_limit=args.max_window),
                        prepare_workers=min(8, max(2, cores)),
                        schema=crop_schema,
                    )
                    total_ocr_s += time.monotonic() - t_c0
                    for _cid, rec in read_output(str(crop_sink_dir)):
                        if rec.get("page_id") is not None and rec.get("block_id") is not None:
                            crop_results[(str(rec["page_id"]), int(rec["block_id"]))] = rec

                for pid, _ in items:
                    skel = page_skels.get(pid, [])
                    body_parts: list[str] = []
                    p_tok = 0
                    c_tok = 0
                    failed_blocks: list[int] = []
                    for b in skel:
                        if b["label"] in IMAGE_ONLY_LABELS:
                            continue
                        cr = crop_results.get((pid, b["block_id"]))
                        if cr is None or cr.get("error"):
                            failed_blocks.append(b["block_id"])
                            continue
                        txt = cr.get("text") or ""
                        b["text"] = txt
                        b["finish_reason"] = cr.get("finish_reason") or ""
                        p_tok += int(cr.get("prompt_tokens") or 0)
                        c_tok += int(cr.get("completion_tokens") or 0)
                        if b["label"] not in body_ignore and txt:
                            body_parts.append(txt)
                    md = "\n\n".join(body_parts)
                    err_msg = f"{len(failed_blocks)} block(s) failed OCR: {failed_blocks[:5]}" if failed_blocks else None
                    page_sink.append({
                        "id": pid,
                        "error": err_msg,
                        "markdown": md,
                        "search_text": md.replace("ſ", "s"),
                        "layout_blocks": json.dumps(skel, ensure_ascii=False),
                        "n_blocks": len(skel),
                        "model": SERVING["model"],
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                    })
                    if err_msg:
                        total_pages_err += 1
                    else:
                        total_pages_ok += 1
                page_sink.flush()
            finally:
                shutil.rmtree(wave_dir, ignore_errors=True)

        for item in chained_pending():
            wave_buf.append(item)
            if len(wave_buf) >= args.wave_size:
                flush_wave(wave_buf)
                wave_buf = []
        if wave_buf:
            flush_wave(wave_buf)

    elapsed_s = time.monotonic() - t_run0
    if out_is_repo and rank == 0 and total_pages_ok > 0:
        write_card(args)

    summary = {
        "pages_ok": total_pages_ok,
        "pages_failed": total_pages_err,
        "pages_skipped_prior": len(done_ids),
        "total_crops": total_crops,
        "layout_s": round(total_layout_s, 2),
        "ocr_s": round(total_ocr_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "steady_pg_s": round((total_pages_ok + total_pages_err) / max(0.01, total_layout_s + total_ocr_s), 2),
    }
    print("PADDLEOCR_VL_18_SATURATE " + json.dumps(summary), flush=True)
    if total_pages_err:
        sys.exit(1)


if __name__ == "__main__":
    main()

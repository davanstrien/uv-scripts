# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate[hf]==0.3.7",
#     "pillow>=10",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.34.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
Decoupled two-stage PaddleOCR-VL-1.8 batch OCR via saturate (PP-DocLayoutV4 + vLLM).

Companion to `paddleocr-vl-1.8.py` built for large datasets and Storage Buckets:
- Runs `PP-DocLayoutV4` in a persistent GPU worker (batched) and drives all detected
  region crops through an in-job `vllm serve` instance via `saturate`'s adaptive
  concurrency (`Auto()`), double-buffering BMP page waves (`--wave-size 64`) in a
  background thread so CPU/network staging overlaps GPU OCR while `/tmp` disk stays
  bounded to at most 2 active waves (in-memory resume ID sets still scale linearly
  with completed page count).
- Automatically converts native OTSL table tokens (`<fcel>`, `<ecel>`, `<lcel>`,
  `<ucel>`, `<xcel>`, `<ched>`, `<rhed>`, `<nl>`) emitted by `Table Recognition:` into
  bounded HTML `<table>` markup.
- Measured on 256 dense 1768-1929 Encyclopaedia Britannica pages (4,221 crops,
  `1.8-vllm-0.34.0`, 2026-12-18): 1.11 pages/s compute (19.2 crops/s, 7,737 tok/s,
  ~$0.25/1k compute) on `a10g-small`, and 2.95 pages/s compute (61.8 crops/s,
  25,047 tok/s, ~$0.25/1k compute) on a single `rtx-pro-6000` with 4 API servers.

Output contract (`data/part-*.parquet` for Hub dataset repos, or `<output>/part-*.parquet`
for bucket/local URIs): one row per page with schema:
  `{id, error, markdown, layout_blocks, page_width, page_height, n_blocks, truncated_blocks, empty_blocks, model, prompt_tokens, completion_tokens}`
- `markdown`: body-only Markdown (default omits `header`/`footer`/`number`; keep any text
  label with `--keep-labels` — `image`/`figure`/`seal`/`chart` regions are layout-only and
  not OCR'd).
- `layout_blocks`: JSON list of `{block_id, label, bbox, score, text, finish_reason}` where
  `bbox` (`[x0, y0, x1, y1]`) is in the processed page's pixel space (`page_width × page_height`,
  bounded by `--longest-edge`). Downstream pipelines needing role-separated or normalized
  search views should derive them directly from `layout_blocks`.
- `truncated_blocks`: count of OCR crops on that page that hit `--max-tokens` (`finish_reason == "length"`).
- `empty_blocks`: count of OCR'd non-image crops on that page that returned empty text.
- `error`: non-null if image decode, layout, or any OCR crop failed on that page.
  `saturate.read_output` yields `(id, record)` for non-error rows only (preferring the
  latest success after `--retry-errors` and omitting `id`/`error` from the record dict);
  `datasets.load_dataset(<output>, data_dir="data")` returns all raw records including prior
  error rows (filter `error is None` before joining).
- Exits nonzero (`1`) if any page failed so automated pipelines catch partial failures;
  re-run with `--retry-errors` to re-admit failed pages only.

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
import html
import io
import json
import math
import os
import queue
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Disable vLLM's FlashInfer sampler: it JIT-compiles a CUDA kernel needing nvcc, which the
# default uv-script image lacks (engine init then crashes). Greedy OCR doesn't use it; on the
# vllm/vllm-openai image it's a harmless no-op.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py"
PADDLE_PYTHON = "/opt/paddle/bin/python"

# Serving starting values for decoupled PP-DocLayoutV4 + PaddleOCR-VL-1.8 (0.9B).
# - gpu_memory_utilization 0.80 leaves ~4.8 GB headroom on 24 GB GPUs for the
#   persistent PP-DocLayoutV4 layout worker (~1.1 GB VRAM) while giving vLLM ~17 GB KV.
# - api_servers 4 when CPU_CORES >= 12 feeds large GPUs (rtx-pro-6000) without CPU stalls.
SERVING: dict[str, Any] = {
    "model": "PaddlePaddle/PaddleOCR-VL-1.8",
    "revision": "ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f",
    "layout_model": "PaddlePaddle/PP-DocLayoutV4",
    "image": "cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.34.0",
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
    "max_tokens": 2048,
    "temperature": 0.0,
    "repetition_penalty": 1.05,
    "longest_edge": 2400,
    "layout_batch_size": 8,
    "wave_size": 64,
}
DEFAULT_MODEL = SERVING["model"]

IMAGE_ONLY_LABELS = frozenset({"image", "figure", "seal", "chart"})
DEFAULT_BODY_IGNORE = frozenset({"header", "footer", "number", "header_image", "footer_image"})
MAX_TABLE_ROWS = 120
MAX_TABLE_COLS = 40
MAX_TABLE_SPAN = 20
_OTSL_CELL_RE = re.compile(
    r"<(?:fcel|ecel|lcel|ucel|xcel|ched|rhed|corn|srow)\s*/?>",
    re.IGNORECASE,
)
_OTSL_TOKEN_RE = re.compile(
    r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|corn|srow|nl)\s*/?>",
    re.IGNORECASE,
)
_HTML_TABLE_RE = re.compile(r"^\s*<(?:table|tbody|thead|tr)(?:\s|>)", re.IGNORECASE)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Persistent GPU layout worker running inside the image's /opt/paddle venv.
# Duplicates fd 1 into a private protocol stream and redirects fd 1 -> stderr so stray
# Paddle/C++ logs on stdout can never corrupt or desynchronise the JSON-lines channel.
_LAYOUT_WORKER_CODE = r"""
import json, os, sys, time

proto_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr
proto = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")

from paddlex import create_model

model_name = sys.argv[1]
device = sys.argv[2]
model = create_model(model_name=model_name, device=device)
proto.write(json.dumps({"ready": True}) + "\n")
proto.flush()

def _extract_boxes(res):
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
    return clean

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
    pages_out = []
    try:
        preds = list(model.predict(paths, batch_size=bs))
        if len(preds) != len(paths):
            raise RuntimeError(f"layout returned {len(preds)} results for {len(paths)} pages")
        for p, res in zip(paths, preds):
            pages_out.append({"path": p, "boxes": _extract_boxes(res), "error": None})
    except Exception:
        # Per-page fallback so one unreadable image does not fail the whole wave.
        pages_out = []
        for p in paths:
            try:
                single = list(model.predict([p], batch_size=1))
                if len(single) != 1:
                    raise RuntimeError(f"layout returned {len(single)} results for 1 page")
                pages_out.append({"path": p, "boxes": _extract_boxes(single[0]), "error": None})
            except Exception as exc:
                pages_out.append({"path": p, "boxes": [], "error": f"{type(exc).__name__}: {exc}"})
    dt = time.time() - t0
    proto.write(json.dumps({"predict_s": round(dt, 3), "pages": pages_out}) + "\n")
    proto.flush()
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

    def __init__(self, model_name: str, device: str = "gpu:0", startup_timeout_s: float = 180.0) -> None:
        self.model_name = model_name
        self.device = device
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = bytearray()

    def _read_line(self, timeout_s: float) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line.decode("utf-8")
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"PP-DocLayoutV4 worker timed out after {int(timeout_s)}s")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                raise TimeoutError(f"PP-DocLayoutV4 worker timed out after {int(timeout_s)}s")
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._buf:
                    tail = bytes(self._buf)
                    self._buf.clear()
                    return tail.decode("utf-8")
                return ""
            self._buf.extend(chunk)

    def _terminate(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write(b'{"quit": true}\n')
                self.proc.stdin.flush()
                self.proc.stdin.close()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)
        finally:
            self._buf.clear()
            self.proc = None

    def __enter__(self) -> LayoutWorker:
        self._buf.clear()
        self.proc = subprocess.Popen(
            [PADDLE_PYTHON, "-u", "-c", _LAYOUT_WORKER_CODE, self.model_name, self.device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            bufsize=0,
            env=_paddle_env(),
        )
        try:
            ready = self._read_line(self.startup_timeout_s)
            if not ready or not json.loads(ready).get("ready"):
                rc = self.proc.poll()
                raise RuntimeError(f"PP-DocLayoutV4 worker failed to start (exit={rc})")
        except BaseException:
            self._terminate()
            raise
        return self

    def predict(self, paths: list[str], batch_size: int, timeout_s: float = 300.0) -> dict[str, Any]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        payload = (json.dumps({"paths": paths, "batch_size": batch_size}) + "\n").encode("utf-8")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        resp = self._read_line(timeout_s)
        if not resp:
            rc = self.proc.poll()
            raise RuntimeError(f"PP-DocLayoutV4 worker exited unexpectedly (exit={rc})")
        return json.loads(resp)

    def __exit__(self, *args: object) -> None:
        self._terminate()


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


def otsl_to_html(text: str) -> str:
    """Convert native OTSL table markup (`<fcel>...<nl>`) to bounded HTML `<table>`.

    Leaves non-OTSL strings (including already-rendered leading HTML `<table>`/`<tr>`) unchanged.
    Requires at least one structural OTSL cell token so bare `<nl>` in prose is never dropped.
    Enforces `MAX_TABLE_ROWS`/`MAX_TABLE_COLS`/`MAX_TABLE_SPAN` so runaway grids stay bounded.
    """
    raw = text or ""
    if _HTML_TABLE_RE.match(raw):
        return raw
    if not _OTSL_CELL_RE.search(raw):
        return raw

    toks = list(_OTSL_TOKEN_RE.finditer(raw))
    rows: list[list[tuple[str, str]]] = []
    cur_row: list[tuple[str, str]] = []
    for idx, match in enumerate(toks):
        tag = match.group(1).lower()
        end = toks[idx + 1].start() if (idx + 1) < len(toks) else len(raw)
        if tag == "nl":
            if cur_row:
                rows.append(cur_row)
                cur_row = []
                if len(rows) >= MAX_TABLE_ROWS:
                    break
            continue
        val = _CTRL_RE.sub("", " ".join(raw[match.end() : end].split()))
        cur_row.append((tag, val))
    if cur_row and len(rows) < MAX_TABLE_ROWS:
        rows.append(cur_row)
    if not rows:
        return ""

    n_rows = len(rows)
    n_cols = max(1, min(max(len(r) for r in rows), MAX_TABLE_COLS))
    grid: list[list[tuple[str, str]]] = []
    v_run = [0] * n_cols
    for r_idx, row in enumerate(rows):
        padded = row[:n_cols] + [("ecel", "")] * max(0, n_cols - len(row))
        clean_row: list[tuple[str, str]] = []
        h_run = 0
        for c_idx, (tag, val) in enumerate(padded):
            if (
                (tag == "lcel" and c_idx == 0)
                or (tag == "ucel" and r_idx == 0)
                or (tag == "xcel" and (r_idx == 0 or c_idx == 0))
            ):
                tag, val = "ecel", ""
            h_run = h_run + 1 if tag in ("lcel", "xcel") else 0
            v_run[c_idx] = v_run[c_idx] + 1 if tag in ("ucel", "xcel") else 0
            if h_run >= MAX_TABLE_SPAN or v_run[c_idx] >= MAX_TABLE_SPAN:
                tag, val = "ecel", ""
                if h_run >= MAX_TABLE_SPAN:
                    h_run = 0
                if v_run[c_idx] >= MAX_TABLE_SPAN:
                    v_run[c_idx] = 0
            clean_row.append((tag, val))
        grid.append(clean_row)

    covered = [[False] * n_cols for _ in range(n_rows)]
    out_rows: list[str] = []
    for r_idx in range(n_rows):
        cells: list[str] = []
        for c_idx in range(n_cols):
            if covered[r_idx][c_idx]:
                continue
            tag, val = grid[r_idx][c_idx]
            if tag in ("lcel", "ucel", "xcel"):
                # Orphan continuation token not attached to an origin cell -> render empty cell.
                covered[r_idx][c_idx] = True
                cells.append("<td></td>")
                continue

            cspan = 1
            while (
                c_idx + cspan < n_cols
                and cspan < MAX_TABLE_SPAN
                and not covered[r_idx][c_idx + cspan]
                and grid[r_idx][c_idx + cspan][0] == "lcel"
            ):
                cspan += 1

            rspan = 1
            while r_idx + rspan < n_rows and rspan < MAX_TABLE_SPAN:
                next_row = grid[r_idx + rspan]
                if covered[r_idx + rspan][c_idx] or next_row[c_idx][0] != "ucel":
                    break
                if any(
                    covered[r_idx + rspan][c_idx + dc] or next_row[c_idx + dc][0] != "xcel"
                    for dc in range(1, cspan)
                ):
                    break
                rspan += 1

            for dr in range(rspan):
                for dc in range(cspan):
                    covered[r_idx + dr][c_idx + dc] = True

            el = "th" if tag in ("ched", "rhed", "corn") else "td"
            attrs = ""
            if cspan > 1:
                attrs += f' colspan="{cspan}"'
            if rspan > 1:
                attrs += f' rowspan="{rspan}"'
            body = "" if tag == "ecel" else html.escape(val, quote=False)
            cells.append(f"<{el}{attrs}>{body}</{el}>")
        out_rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table><tbody>" + "".join(out_rows) + "</tbody></table>"


def postprocess_block_text(label: str, text: str) -> str:
    if label == "table":
        return otsl_to_html(text)
    return text


def to_rgb_pil(value: Any, longest_edge: int) -> Any:
    """Decode an image to an EXIF-upright 8-bit RGB PIL Image safely (16-bit, RGBA, large scans)."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None
    opened_locally = False
    if isinstance(value, Image.Image):
        img = value
    elif isinstance(value, dict) and value.get("bytes"):
        img = Image.open(io.BytesIO(value["bytes"]))
        opened_locally = True
    elif isinstance(value, dict) and value.get("path"):
        path_val = str(value["path"])
        if "://" in path_val:
            from datasets import Image as DsImage

            img = DsImage(decode=True).decode_example(value)
        else:
            img = Image.open(path_val)
            opened_locally = True
    elif isinstance(value, (bytes, bytearray)):
        img = Image.open(io.BytesIO(value))
        opened_locally = True
    elif isinstance(value, (str, Path)):
        img = Image.open(value)
        opened_locally = True
    else:
        raise ValueError(f"unsupported image value: {type(value)}")

    try:
        img = ImageOps.exif_transpose(img)
        # Preserve 16-bit/float archival scans instead of Pillow's >255 white clamp.
        if img.mode.startswith("I;16"):
            img = img.convert("I").point(lambda i: i * (1.0 / 256.0)).convert("L")
        elif img.mode in ("I", "F"):
            lo, hi = img.getextrema()
            if hi > lo:
                scale = 255.0 / float(hi - lo)
                offset = -float(lo) * scale
                img = img.point(lambda i: i * scale + offset).convert("L")
            else:
                img = img.convert("L")

        # Composite transparent images onto white instead of dropping alpha onto black.
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")

        if longest_edge > 0 and max(rgb.size) > longest_edge:
            scale = longest_edge / max(rgb.size)
            rgb = rgb.resize(
                (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
                Image.Resampling.LANCZOS,
            )
        return rgb
    finally:
        if opened_locally:
            try:
                img.close()
            except Exception:
                pass


def build_card_markdown(args: argparse.Namespace, argv: list[str] | None = None) -> str:
    on_jobs = os.environ.get("HF_JOB_ID") is not None
    flavor = os.environ.get("HF_JOB_FLAVOR")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{flavor}`)" if flavor else "")
    ) if on_jobs else "Generated"
    cmd_args = list(sys.argv[1:] if argv is None else argv)
    if args.output in cmd_args:
        start_from = cmd_args.index(args.input) + 1 if args.input in cmd_args else 0
        if args.output in cmd_args[start_from:]:
            idx_out = cmd_args.index(args.output, start_from)
            cmd_args[idx_out] = "<output>"
    command = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", shlex.join(cmd_args))
    return (
        f"# {args.output}\n\n"
        f"{origin} with [`paddleocr-vl-1.8-saturate.py`]({SCRIPT_URL}) from [uv-scripts](https://huggingface.co/uv-scripts).\n\n"
        f"- **OCR model:** [`{SERVING['model']}`](https://huggingface.co/{SERVING['model']}) (`{SERVING['revision'][:12]}`)\n"
        f"- **Layout model:** [`{SERVING['layout_model']}`](https://huggingface.co/{SERVING['layout_model']})\n"
        f"- **Image:** `{SERVING['image']}`\n"
        f"- **Columns:** `markdown` (body), `layout_blocks` (bboxes in `--longest-edge` pixel space; OTSL tables converted to HTML `<table>`)\n\n"
        f"## Reproduction\n\n"
        f"```bash\nhf jobs uv run{' --flavor ' + flavor if flavor else ''} {SCRIPT_URL} {command}\n```\n"
    )


def write_card(args: argparse.Namespace) -> None:
    from huggingface_hub import DatasetCard, DatasetCardData

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    src_ds = [args.input] if is_hub_repo_id(args.input) else None
    data = DatasetCardData(
        tags=["ocr", "document-processing", "paddleocr-vl-1.8", "uv-script", "generated"]
        + (["hf_jobs"] if on_jobs else []),
        task_categories=["image-to-text"],
        source_datasets=src_ds,
    )
    body = build_card_markdown(args)
    card = DatasetCard(f"---\n{data.to_yaml()}\n---\n\n{body}")
    try:
        card.push_to_hub(args.output, token=os.environ.get("HF_TOKEN"))
    except Exception as exc:
        print(f"warning: failed to push dataset card to {args.output}: {exc}", file=sys.stderr)


def iter_input_pages(
    args: argparse.Namespace,
    rank: int,
    world: int,
    skip_ids: set[str],
    prior_err_ids: set[str],
    unresolved_counter: list[int],
    skipped_counter: list[int] | None = None,
):
    """Yield `(page_id, raw_image_value)` with undecoded Hub images, pre-download sharding, and resume skipping.

    Increments `unresolved_counter[0]` for each selected input ID in `prior_err_ids` (skipped without `--retry-errors`)
    and `skipped_counter[0]` (when supplied) for each selected input ID skipped from `skip_ids`.
    """
    from saturate import bucket_rows, shard_of

    shard_arg = (rank, world) if world > 1 else None
    seen_ids: set[str] = set()

    if is_hub_repo_id(args.input):
        from datasets import Image as DsImage, load_dataset

        ds = load_dataset(args.input, name=args.config, split=args.split, streaming=True)
        # Keep the image column undecoded so corrupt image bytes reach our per-page try/except
        # instead of crashing inside `datasets` iteration and aborting the whole wave.
        if getattr(ds, "features", None) and args.image_column in ds.features:
            if isinstance(ds.features[args.image_column], DsImage):
                ds = ds.cast_column(args.image_column, DsImage(decode=False))
        cfg_name = args.config or getattr(getattr(ds, "info", None), "config_name", None) or "default"
        prefix = f"{args.input}:{cfg_name}:{args.split}"
        for idx, example in enumerate(ds):
            if args.limit is not None and idx >= args.limit:
                break
            if args.id_column is None:
                pid = f"{prefix}:{idx:09d}"
            else:
                raw_id = example[args.id_column]
                if raw_id is None or str(raw_id) == "":
                    sys.exit(f"empty id in --id-column {args.id_column!r} at row {idx}")
                pid = str(raw_id)
            if world > 1 and shard_of(pid, world) != rank:
                continue
            if pid in seen_ids:
                sys.exit(f"duplicate page id {pid!r}; choose a unique --id-column")
            seen_ids.add(pid)
            if pid in prior_err_ids:
                unresolved_counter[0] += 1
            if pid in skip_ids:
                if skipped_counter is not None:
                    skipped_counter[0] += 1
                continue
            yield pid, example[args.image_column]
    else:
        bucket_ids: Any = (lambda p: Path(p).stem) if args.stem_ids else "path"
        if args.stem_ids or prior_err_ids or (skip_ids and skipped_counter is not None):
            pre_seen: set[str] = set()
            for rid, meta in bucket_rows(
                args.input, ids=bucket_ids, limit=args.limit, read=False, shard=shard_arg
            ):
                pid_pre = str(rid)
                if args.stem_ids:
                    if pid_pre in pre_seen:
                        sys.exit(
                            f"duplicate page id {pid_pre!r} (from {meta.get('path')!r}); "
                            "omit --stem-ids on nested directories or mixed extensions"
                        )
                    pre_seen.add(pid_pre)
                if pid_pre in prior_err_ids:
                    unresolved_counter[0] += 1
                if skipped_counter is not None and pid_pre in skip_ids:
                    skipped_counter[0] += 1
        rows = bucket_rows(
            args.input,
            ids=bucket_ids,
            skip=skip_ids or None,
            limit=args.limit,
            read=True,
            shard=shard_arg,
        )
        for row_id, row in rows:
            pid = str(row_id)
            if pid in seen_ids:
                sys.exit(
                    f"duplicate page id {pid!r} (from {row.get('path')!r}); omit --stem-ids on nested directories"
                )
            seen_ids.add(pid)
            yield pid, row["bytes"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Decoupled PP-DocLayoutV4 + saturate(PaddleOCR-VL-1.8) batch OCR")
    ap.add_argument("input", help="Input Hub dataset id (org/name) or bucket/local image glob (hf://buckets/.../*.jp2)")
    ap.add_argument("output", help="Output Hub dataset id (org/name) or fsspec URI (hf://buckets/...)")
    ap.add_argument("--image-column", default="image", help="Image column name for Hub dataset inputs (default: image)")
    ap.add_argument("--config", default=None, help="Input dataset config name")
    ap.add_argument("--split", default="train", help="Input dataset split (default: train)")
    ap.add_argument("--id-column", default=None, help="Row id column for Hub dataset inputs (default: split-index)")
    ap.add_argument("--stem-ids", action="store_true", help="Use filename stem as page id (flat folders only)")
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
                    help="Text labels normally omitted from flat markdown to keep (e.g. header footer number; image/figure/seal/chart blocks are not OCR'd)")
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
    if args.longest_edge < 0:
        ap.error("--longest-edge must be 0 or greater")
    if args.max_window < 2:
        ap.error("--max-window must be at least 2")
    if not (1 <= args.max_tokens < SERVING["context"]):
        ap.error(f"--max-tokens must be between 1 and {SERVING['context'] - 1}")
    if not (0.1 <= args.gpu_memory_utilization <= 0.95):
        ap.error("--gpu-memory-utilization must be between 0.1 and 0.95")
    if not Path(PADDLE_PYTHON).exists():
        sys.exit(f"Expected Paddle layout Python at {PADDLE_PYTHON}; run inside {SERVING['image']}")

    out_is_repo = is_hub_repo_id(args.output)
    output_uri = f"hf://datasets/{args.output}/data" if out_is_repo else args.output
    if args.private:
        ensure_private_output(output_uri)

    import pyarrow as pa
    from PIL import Image
    from saturate import Auto, Engine, ParquetSink, existing_ids, pump, read_output

    body_ignore = DEFAULT_BODY_IGNORE - set(args.keep_labels)
    done_ok_ids = existing_ids(output_uri, retry_errors=True)
    skip_ids = existing_ids(output_uri, retry_errors=args.retry_errors)
    prior_err_ids = skip_ids - done_ok_ids
    if skip_ids:
        print(
            f"resume: skipping {len(done_ok_ids)} succeeded and {len(prior_err_ids)} prior error page(s) in {output_uri}",
            file=sys.stderr,
        )

    rank, world = args.shard
    page_schema = pa.schema([
        ("id", pa.string()),
        ("error", pa.string()),
        ("markdown", pa.string()),
        ("layout_blocks", pa.string()),
        ("page_width", pa.int32()),
        ("page_height", pa.int32()),
        ("n_blocks", pa.int32()),
        ("truncated_blocks", pa.int32()),
        ("empty_blocks", pa.int32()),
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

    unresolved_prior_counter = [0]
    skipped_counter = [0]
    pending_iter = iter_input_pages(
        args, rank, world, skip_ids, prior_err_ids, unresolved_prior_counter, skipped_counter
    )
    first_item = next(pending_iter, None)
    if first_item is None:
        unresolved_prior = unresolved_prior_counter[0]
        if unresolved_prior:
            print(
                f"No pending pages, but {unresolved_prior} page(s) in this input/shard have unresolved prior errors "
                "(re-run with --retry-errors).",
                file=sys.stderr,
            )
            sys.exit(1)
        print("No pending pages to process (empty input/shard or all already completed).", file=sys.stderr)
        return

    def chained_pending():
        yield first_item
        yield from pending_iter

    total_pages_ok = 0
    total_pages_err = 0
    total_crops = 0
    total_truncated_crops = 0
    total_empty_crops = 0
    total_zero_block_pages = 0
    total_layout_s = 0.0
    total_crop_s = 0.0
    total_ocr_s = 0.0
    total_wait_wave_s = 0.0
    prep_workers = min(8, max(2, cores))
    t_run0 = time.monotonic()

    def stage_one_page(idx: int, pid: str, raw_img: Any, stage_dir: Path) -> tuple[str, str | None, int, int, str | None]:
        try:
            im = to_rgb_pil(raw_img, args.longest_edge)
            bp = stage_dir / f"p{idx:05d}.bmp"
            im.save(bp, format="BMP")
            return (pid, str(bp), im.width, im.height, None)
        except Exception as exc:
            return (pid, None, 0, 0, f"decode failed: {type(exc).__name__}: {exc}")

    def crop_one_page(
        pg: dict[str, Any], page_meta: dict[str, tuple[str, int, int]]
    ) -> tuple[str, list[dict[str, Any]], list[tuple[str, dict[str, Any]]], str | None]:
        pid, w, h = page_meta[pg["path"]]
        if pg.get("error"):
            return pid, [], [], f"layout failed: {pg['error']}"
        try:
            boxes = sorted(pg["boxes"], key=lambda b: b["order"])
            skel: list[dict[str, Any]] = []
            crops: list[tuple[str, dict[str, Any]]] = []
            with Image.open(pg["path"]) as im:
                rgb = im.convert("RGB")
                for b in boxes:
                    lbl = b["label"]
                    x0, y0, x1, y1 = b["bbox"]
                    ix0, iy0 = max(0, int(x0)), max(0, int(y0))
                    ix1, iy1 = min(w, math.ceil(x1)), min(h, math.ceil(y1))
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
                        crops.append((
                            f"{pid}__b{bid:03d}",
                            {
                                "page_id": pid,
                                "block_id": bid,
                                "prompt": prompt_for_label(lbl),
                                "b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                            },
                        ))
            return pid, skel, crops, None
        except Exception as exc:
            return pid, [], [], f"crop failed: {type(exc).__name__}: {exc}"

    with contextlib.ExitStack() as stack:
        enter_compile_cache(stack, os.environ.get("UV_SCRIPTS_COMPILE_CACHE", ""), SERVING["model"], SERVING["image"])
        endpoint = stack.enter_context(Engine(SERVING["model"], engine="vllm", extra_args=extra, boot_timeout=600))
        layout_worker = stack.enter_context(
            LayoutWorker(SERVING["layout_model"].split("/")[-1], device=args.layout_device)
        )
        waves_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pvl18-waves-")))
        page_sink = ParquetSink(output_uri, flush_every=args.wave_size, schema=page_schema)
        crop_pool = stack.enter_context(ThreadPoolExecutor(max_workers=prep_workers))

        wave_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
        stop_event = threading.Event()

        def put_item(item: tuple[str, Any]) -> bool:
            while not stop_event.is_set():
                try:
                    wave_q.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    continue
            return False

        def stage_producer() -> None:
            wave_idx = 0
            pending_dir: Path | None = None
            try:
                with ThreadPoolExecutor(max_workers=prep_workers) as stage_pool:
                    raw_batch: list[tuple[str, Any]] = []

                    def emit_batch() -> bool:
                        nonlocal wave_idx, pending_dir, raw_batch
                        if not raw_batch:
                            return True
                        wave_idx += 1
                        stage_dir = waves_root / f"wave{wave_idx}"
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        pending_dir = stage_dir
                        batch = raw_batch
                        raw_batch = []
                        futs = [
                            stage_pool.submit(stage_one_page, i, pid, raw_img, stage_dir)
                            for i, (pid, raw_img) in enumerate(batch)
                        ]
                        staged_items = [f.result() for f in futs]
                        if not put_item(("WAVE", (stage_dir, staged_items))):
                            shutil.rmtree(stage_dir, ignore_errors=True)
                            pending_dir = None
                            return False
                        pending_dir = None
                        return True

                    for pid, raw_img in chained_pending():
                        if stop_event.is_set():
                            break
                        raw_batch.append((pid, raw_img))
                        if len(raw_batch) >= args.wave_size and not emit_batch():
                            return
                    if not stop_event.is_set():
                        if not emit_batch():
                            return
                        put_item(("DONE", None))
            except BaseException as exc:
                if pending_dir is not None:
                    shutil.rmtree(pending_dir, ignore_errors=True)
                put_item(("ERROR", exc))

        def process_wave(cur_dir: Path, cur_items: list[tuple[str, str | None, int, int, str | None]]) -> None:
            nonlocal total_pages_ok, total_pages_err, total_crops
            nonlocal total_truncated_crops, total_empty_crops, total_zero_block_pages
            nonlocal total_layout_s, total_crop_s, total_ocr_s
            try:
                try:
                    bmp_paths = [jp for _, jp, _, _, err in cur_items if jp is not None and err is None]
                    page_meta = {jp: (pid, w, h) for pid, jp, w, h, err in cur_items if jp is not None and err is None}
                    page_errors: dict[str, str] = {pid: err for pid, _, _, _, err in cur_items if err is not None}

                    crop_rows: list[tuple[str, dict[str, Any]]] = []
                    page_skels: dict[str, list[dict[str, Any]]] = {}

                    if bmp_paths:
                        lay = layout_worker.predict(bmp_paths, batch_size=args.layout_batch_size)
                        total_layout_s += float(lay["predict_s"])
                        t_cr0 = time.monotonic()
                        futs = [crop_pool.submit(crop_one_page, pg, page_meta) for pg in lay["pages"]]
                        for fut in futs:
                            pid, skel, crops, err = fut.result()
                            if err is not None:
                                page_errors[pid] = err
                            else:
                                page_skels[pid] = skel
                                crop_rows.extend(crops)
                        total_crop_s += time.monotonic() - t_cr0

                    total_crops += len(crop_rows)
                    crop_results: dict[tuple[str, int], dict[str, Any]] = {}
                    if crop_rows:
                        crop_sink_dir = cur_dir / "crops_out"
                        t_c0 = time.monotonic()
                        pump(
                            crop_rows,
                            to_request,
                            parse_crop,
                            endpoint,
                            str(crop_sink_dir),
                            window=Auto(initial=min(32, args.max_window), max_limit=args.max_window),
                            prepare_workers=prep_workers,
                            fail_fast=0,
                            schema=crop_schema,
                        )
                        total_ocr_s += time.monotonic() - t_c0
                        for _cid, rec in read_output(str(crop_sink_dir)):
                            if rec.get("page_id") is not None and rec.get("block_id") is not None:
                                crop_results[(str(rec["page_id"]), int(rec["block_id"]))] = rec

                    for pid, _, pw, ph, _ in cur_items:
                        if pid in page_errors:
                            page_sink.append({
                                "id": pid,
                                "error": page_errors[pid],
                                "markdown": "",
                                "layout_blocks": "[]",
                                "page_width": pw,
                                "page_height": ph,
                                "n_blocks": 0,
                                "truncated_blocks": 0,
                                "empty_blocks": 0,
                                "model": SERVING["model"],
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                            })
                            total_pages_err += 1
                            continue
                        skel = page_skels.get(pid, [])
                        if not skel:
                            total_zero_block_pages += 1
                        body_parts: list[str] = []
                        p_tok = 0
                        c_tok = 0
                        trunc_n = 0
                        empty_n = 0
                        failed_blocks: list[int] = []
                        for b in skel:
                            if b["label"] in IMAGE_ONLY_LABELS:
                                continue
                            cr = crop_results.get((pid, b["block_id"]))
                            if cr is None or cr.get("error"):
                                failed_blocks.append(b["block_id"])
                                continue
                            raw_txt = cr.get("text") or ""
                            txt = postprocess_block_text(b["label"], raw_txt)
                            fr = cr.get("finish_reason") or ""
                            b["text"] = txt
                            b["finish_reason"] = fr
                            if fr == "length":
                                trunc_n += 1
                                total_truncated_crops += 1
                            if not txt:
                                empty_n += 1
                                total_empty_crops += 1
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
                            "layout_blocks": json.dumps(skel, ensure_ascii=False),
                            "page_width": pw,
                            "page_height": ph,
                            "n_blocks": len(skel),
                            "truncated_blocks": trunc_n,
                            "empty_blocks": empty_n,
                            "model": SERVING["model"],
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                        })
                        if err_msg:
                            total_pages_err += 1
                        else:
                            total_pages_ok += 1
                finally:
                    page_sink.flush()
            finally:
                shutil.rmtree(cur_dir, ignore_errors=True)

        producer = threading.Thread(target=stage_producer, name="pvl18-wave-prefetch", daemon=True)
        producer.start()
        try:
            while True:
                t_w0 = time.monotonic()
                kind, payload = wave_q.get()
                total_wait_wave_s += time.monotonic() - t_w0
                if kind == "DONE":
                    break
                if kind == "ERROR":
                    raise payload
                cur_dir, cur_items = payload
                process_wave(cur_dir, cur_items)
        finally:
            stop_event.set()
            shutdown_deadline = time.monotonic() + 15.0
            while producer.is_alive() and time.monotonic() < shutdown_deadline:
                try:
                    kind, payload = wave_q.get_nowait()
                    if kind == "WAVE":
                        shutil.rmtree(payload[0], ignore_errors=True)
                except queue.Empty:
                    producer.join(timeout=0.1)
            while True:
                try:
                    kind, payload = wave_q.get_nowait()
                    if kind == "WAVE":
                        shutil.rmtree(payload[0], ignore_errors=True)
                except queue.Empty:
                    break

    elapsed_s = time.monotonic() - t_run0
    if out_is_repo and rank == 0 and total_pages_ok > 0:
        write_card(args)

    unresolved_prior = unresolved_prior_counter[0]
    summary = {
        "pages_ok": total_pages_ok,
        "pages_failed": total_pages_err,
        "pages_skipped_prior": skipped_counter[0],
        "unresolved_prior_errors": unresolved_prior,
        "zero_block_pages": total_zero_block_pages,
        "total_crops": total_crops,
        "truncated_crops": total_truncated_crops,
        "empty_crops": total_empty_crops,
        "layout_s": round(total_layout_s, 2),
        "crop_s": round(total_crop_s, 2),
        "ocr_s": round(total_ocr_s, 2),
        "wait_wave_s": round(total_wait_wave_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "compute_pg_s": round(total_pages_ok / max(0.01, total_layout_s + total_ocr_s), 2),
        "wall_pg_s": round(total_pages_ok / max(0.01, elapsed_s), 2),
    }
    print("PADDLEOCR_VL_18_SATURATE " + json.dumps(summary), flush=True)
    if total_pages_err or unresolved_prior:
        sys.exit(1)


if __name__ == "__main__":
    main()

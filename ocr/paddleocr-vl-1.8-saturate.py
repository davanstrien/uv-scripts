# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate[hf]==0.3.4",
#     "pillow>=10",
# ]
#
# [tool.hf-jobs]
# image = "vllm/vllm-openai:v0.30.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
Convert document images to markdown, tables, or formulas using PaddleOCR-VL-1.8 via saturate.

Runs the 0.9B PaddleOCR-VL-1.8 recognition model on an in-job `vllm serve` backend driven
by the `saturate` library: adaptive concurrency, resumable parquet output, and durable
error rows. Supports six task modes (`ocr`, `table`, `formula`, `chart`, `spotting`, `seal`).

Run on HF Jobs. The script starts the server itself; its [tool.hf-jobs] header declares
the image that provides `vllm`, the hardware, and the HF_TOKEN secret (`hf` CLI 1.32+).
Flags on the command line override the header:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py \\
      <input-dataset> <output-dataset>

Smoke test first with --max-samples 10. Extract tables or formulas:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py \\
      <input-dataset> <output-dataset> --task-mode table

Output: the output dataset (`data/part-*.parquet`) or fsspec/bucket URI (`hf://buckets/...`)
holds `part-*.parquet` with rows
`{id, error, markdown, raw, task_mode, finish_reason, model, prompt_tokens, completion_tokens}`
keyed by the input row id (`--id-column`, or `<repo>:<config>:<split>:<000000000>` by
default). Read it with `saturate.read_output`, which keeps one row per id (a success
over an earlier error). `datasets.load_dataset(<output>, data_dir="data")` returns every
record, so after a `--retry-errors` run drop rows where `error` is not null before joining
on id. Re-running the same command skips finished rows; `--retry-errors` re-admits failed
ones. `finish_reason` = "length" marks a page that hit `--max-tokens`.

Model: PaddlePaddle/PaddleOCR-VL-1.8 (0.9B; NaViT dynamic-res encoder + ERNIE-4.5-0.3B; Apache-2.0)
- Card scores (OmniDocBench v1.6 97.44, Real5-OmniDocBench 94.67, MDPBench 91.02,
  Wild-OmniDocBench 91.18) come from PaddlePaddle's TWO-STAGE pipeline (`PP-DocLayoutV4`
  layout + rectification, then per-region recognition — run via `paddleocr-vl-1.8.py`).
  This recipe runs the 0.9B recognition VLM directly on each input image (whole page or
  crop) without `PP-DocLayoutV4`, so do not quote those pipeline scores for bare whole-page runs.
- Same recognition architecture as PaddleOCR-VL-1.5/1.6 (`PaddleOCRVLForConditionalGeneration`)
  with updated weights rebuilt for rare characters, minority scripts, complex tables, and
  formulas.

Upstream settings kept (from PaddlePaddle/PaddleOCR-VL-1.8 model card & preprocessor_config.json):
- Serve flags: `--trust-remote-code`, `--max-num-batched-tokens 16384`,
  `--no-enable-prefix-caching`, `--mm-processor-cache-gb 0`, plus house
  `--limit-mm-per-prompt '{"image": 1}'` and `--max-model-len 16384`.
- Task prompts: `"OCR:"`, `"Table Recognition:"`, `"Formula Recognition:"`,
  `"Chart Recognition:"`, `"Spotting:"`, `"Seal Recognition:"` (verbatim from the card).
- Image sizing: client-side smart-resized to multiples of 28 within `[112896, 1003520]`
  pixels (`1280 * 28 * 28`; matching `preprocessor_config.json`, which vLLM's image
  processor also enforces server-side, including for `spotting`). In `spotting` mode,
  images under 1500x1500 are upscaled 2x before `smart_resize` (per card). Encoded as
  lossless PNG (`compress_level=1`). `--no-smart-resize` skips client-side resizing
  (vLLM still resizes server-side to `[112896, 1003520]`).
- Sampling: greedy (`temperature=0.0`; card specifies no non-greedy sampling params) and
  `max_tokens=4096` (bounded to limit runaway loops; override with `--max-tokens`).
- Observed limit (2026-12-03 smoke on `uv-scripts/ocr-demo`, `a10g-small`): 6 of 7 pages
  finished cleanly (`finish_reason="stop"`), while 1 wide multi-column menu table hit
  `finish_reason="length"` with trailing spaces (a bare whole-page VLM failure mode
  without `PP-DocLayoutV4`). Filter on `finish_reason == "stop"` or crop tables first.

The SERVING dict below is the per-model tuning prior. Agents can `ast.literal_eval` it
without running the script; the script itself consumes it.
"""

from __future__ import annotations

import argparse
import base64
import io
import math
import os
import re
import shlex
import shutil
import sys

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8-saturate.py"

# Task prompts verbatim from the PaddlePaddle/PaddleOCR-VL-1.8 model card.
TASK_MODES = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

# Serving starting values for PaddlePaddle/PaddleOCR-VL-1.8. Per-value provenance:
# - image: vllm/vllm-openai:v0.30.0 (active pin matching other saturate recipes; advance once
#   a newer vllm/vllm-openai release tag passes smoke on PaddleOCR-VL-1.8).
# - serve_args: PaddlePaddle/PaddleOCR-VL-1.8 README vLLM serve section verbatim
#   (--trust-remote-code, --max-num-batched-tokens 16384, --no-enable-prefix-caching,
#   --mm-processor-cache-gb 0) plus house --limit-mm-per-prompt '{"image": 1}'.
# - context 16384: matches training max_length (args.json) and fits comfortably on 24 GB GPUs
#   (model max_position_embeddings is 131072).
# - max_tokens 4096: matches paddleocr-vl-1.6.py and lighton-ocr3-saturate.py; keeps runaway
#   repetition bounded.
# - temperature 0.0: greedy; card specifies no sampling parameters (args.json temperature 0.0).
# - min_pixels 112896, max_pixels 1003520 (1280 * 28 * 28), factor 28: preprocessor_config.json.
# - pages_per_gib / api_servers: house saturate sizing (see lighton-ocr3-saturate.py and
#   SERVING.md); use 4 API server processes only when CPU_CORES >= 12.
SERVING = {
    "model": "PaddlePaddle/PaddleOCR-VL-1.8",
    "image": "vllm/vllm-openai:v0.30.0",
    "context": 16384,
    "serve_args": [
        "--trust-remote-code",
        "--limit-mm-per-prompt", '{"image": 1}',
        "--mm-processor-cache-gb", "0",
        "--no-enable-prefix-caching",
        "--max-num-batched-tokens", "16384",
    ],
    "pages_per_gib": 6,
    "api_servers": 4,
    "api_servers_min_cores": 12,
    "max_tokens": 4096,
    "temperature": 0.0,
    "factor": 28,
    "min_pixels": 112896,
    "max_pixels": 1003520,
}

DEFAULT_MODEL = SERVING["model"]


def window_cap() -> int:
    """Most pages in flight that this machine's memory allows (reads cgroup v2 or MEMORY)."""
    limit_gib = None
    try:
        with open("/sys/fs/cgroup/memory.max") as handle:
            value = handle.read().strip()
        if value != "max":
            limit_gib = int(value) / 2**30
    except (OSError, ValueError):
        pass
    if limit_gib is None and os.environ.get("MEMORY"):
        try:  # e.g. "16.0G" (decimal gigabytes)
            limit_gib = float(os.environ["MEMORY"].upper().rstrip("GIB ")) * 1e9 / 2**30
        except ValueError:
            pass
    if limit_gib is None:
        return 512
    return max(8, min(512, int((limit_gib - 10) * SERVING["pages_per_gib"])))


def container_cpus() -> int:
    """Return the container's CPU count: HF Jobs CPU_CORES, else cgroup v2 cpu.max, else 4."""
    if os.environ.get("CPU_CORES"):
        try:
            return max(1, int(float(os.environ["CPU_CORES"])))
        except ValueError:
            pass
    try:
        with open("/sys/fs/cgroup/cpu.max") as handle:
            quota, period = handle.read().strip().split()
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    return max(1, min(8, os.cpu_count() or 4))


def flag_value(tokens: list[str], name: str) -> str | None:
    """Last value given for `name` in a `vllm serve` argument list (`--x v` or `--x=v`), else None."""
    value = None
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            value = tokens[index + 1]
        elif token.startswith(name + "="):
            value = token.split("=", 1)[1]
    return value


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse RANK/WORLD shard spec (e.g. '0/4') with 0 <= rank < world."""
    rank_s, sep, world_s = spec.partition("/")
    if not sep:
        raise argparse.ArgumentTypeError(f"--shard must be RANK/WORLD (e.g. 0/4), got {spec!r}")
    try:
        rank, world = int(rank_s), int(world_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--shard must be integer RANK/WORLD, got {spec!r}") from exc
    if world < 1 or not 0 <= rank < world:
        raise argparse.ArgumentTypeError(f"--shard must satisfy 0 <= rank < world, got {spec!r}")
    return rank, world


def smart_resize(
    height: int,
    width: int,
    factor: int = SERVING["factor"],
    min_pixels: int = SERVING["min_pixels"],
    max_pixels: int = SERVING["max_pixels"],
) -> tuple[int, int]:
    """PaddleOCR-VL dynamic resize (multiples of factor within [min_pixels, max_pixels])."""
    if height <= 0 or width <= 0:
        raise ValueError(f"image dimensions must be positive, got {height}x{width}")
    if height < factor:
        width = max(1, round((width * factor) / height))
        height = factor
    if width < factor:
        height = max(1, round((height * factor) / width))
        width = factor
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width):.1f}"
        )

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return h_bar, w_bar


def to_pil(value):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes"):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, dict) and value.get("path"):
        return Image.open(value["path"])
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    raise ValueError(f"unsupported image value: {type(value)}")


def page_png(value, task_mode: str, apply_smart_resize: bool) -> bytes:
    """RGB page prepared per PaddleOCR-VL-1.8 card rules, encoded as fast lossless PNG."""
    from PIL import Image

    image = to_pil(value).convert("RGB")
    if apply_smart_resize:
        if task_mode == "spotting" and image.width < 1500 and image.height < 1500:
            image = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
        new_h, new_w = smart_resize(image.height, image.width)
        if (new_w, new_h) != image.size:
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def chat_request(model: str, png: bytes, task_mode: str, max_tokens: int, temperature: float) -> dict:
    """One page in PaddleOCR-VL chat format: image first, then the task prompt."""
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": TASK_MODES[task_mode]},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }


def _reproduce_args(args: argparse.Namespace) -> list[str]:
    """Reconstruct a clean, shard-free CLI invocation from parsed args."""
    cmd = [args.input_dataset, "<output-dataset>"]
    if args.model != DEFAULT_MODEL:
        cmd += ["--model", args.model]
    if args.model_revision:
        cmd += ["--model-revision", args.model_revision]
    if args.task_mode != "ocr":
        cmd += ["--task-mode", args.task_mode]
    if args.image_column != "image":
        cmd += ["--image-column", args.image_column]
    if args.config:
        cmd += ["--config", args.config]
    if args.split != "train":
        cmd += ["--split", args.split]
    if args.revision:
        cmd += ["--revision", args.revision]
    if args.id_column:
        cmd += ["--id-column", args.id_column]
    if args.limit is not None:
        cmd += ["--max-samples", str(args.limit)]
    if args.max_tokens != SERVING["max_tokens"]:
        cmd += ["--max-tokens", str(args.max_tokens)]
    if args.temperature != SERVING["temperature"]:
        cmd += ["--temperature", str(args.temperature)]
    if args.no_smart_resize:
        cmd += ["--no-smart-resize"]
    if args.window != "auto":
        cmd += ["--window", str(args.window)]
    if args.prepare_workers is not None:
        cmd += ["--prepare-workers", str(args.prepare_workers)]
    if args.serve_args:
        cmd += ["--serve-args", args.serve_args]
    return cmd


def write_card(args: argparse.Namespace) -> None:
    """Push a minimal card: the uv-script / hf_jobs tags and the command that made this dataset."""
    from huggingface_hub import DatasetCard, DatasetCardData

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    flavor = os.environ.get("HF_JOB_FLAVOR")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{flavor}`)" if flavor else "")
    ) if on_jobs else "Generated"
    command = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", shlex.join(_reproduce_args(args)))
    data = DatasetCardData(
        tags=list(
            dict.fromkeys(
                [
                    "ocr",
                    "document-processing",
                    "paddleocr-vl",
                    "paddleocr-vl-1.8",
                    args.task_mode,
                    "uv-script",
                    "generated",
                ]
                + (["hf_jobs"] if on_jobs else [])
            )
        ),
        task_categories=["image-to-text"],
        source_datasets=[args.input_dataset],
    )
    card = DatasetCard(
        f"---\n{data.to_yaml()}\n---\n\n"
        f"# {args.output_dataset}\n\n"
        f"## Reproduction\n\n"
        f"{origin} with the [`paddleocr-vl-1.8-saturate.py`]({SCRIPT_URL}) recipe "
        f"from [uv-scripts](https://huggingface.co/uv-scripts). Run it yourself:\n\n"
        f"```bash\nhf jobs uv run{' --flavor ' + flavor if flavor else ''} {SCRIPT_URL} {command}\n```\n"
    )
    card.push_to_hub(args.output_dataset)


def main() -> None:
    ap = argparse.ArgumentParser(description="PaddleOCR-VL-1.8 batch OCR via saturate")
    ap.add_argument("input_dataset", help="Input dataset repo id (rows with an image column)")
    ap.add_argument(
        "output_dataset",
        help="Output dataset repo id (created private if missing) or fsspec/bucket URI (e.g. hf://buckets/...)",
    )
    ap.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model repo id (default: %(default)s)",
    )
    ap.add_argument(
        "--model-revision",
        default=None,
        help="Pin the model revision served by vLLM (passed as vllm serve --revision)",
    )
    ap.add_argument(
        "--task-mode",
        choices=list(TASK_MODES.keys()),
        default="ocr",
        help="Task prompt: ocr (default), table, formula, chart, spotting, or seal",
    )
    ap.add_argument("--image-column", default="image", help="Column that holds the page image (default: image)")
    ap.add_argument("--config", default=None, help="Dataset config name")
    ap.add_argument("--split", default="train", help="Dataset split to read (default: train)")
    ap.add_argument(
        "--revision",
        default=None,
        help="Pin the input dataset revision (commit SHA, tag, or branch)",
    )
    ap.add_argument(
        "--id-column",
        default=None,
        help="Column to use as row id (default: split-index ids)",
    )
    ap.add_argument(
        "--shard",
        type=parse_shard,
        default=(0, 1),
        metavar="RANK/WORLD",
        help="Strided shard selection (e.g. 0/4) for multi-Job fan-out",
    )
    ap.add_argument(
        "--max-samples",
        "--limit",
        dest="limit",
        type=int,
        default=None,
        help="Process only the first N rows (smoke test)",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=SERVING["max_tokens"],
        help="Output token cap per page (default: %(default)s)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=SERVING["temperature"],
        help="Sampling temperature (default: %(default)s for greedy decoding)",
    )
    ap.add_argument(
        "--no-smart-resize",
        action="store_true",
        help="Skip client-side smart resize and spotting 2x upscale (vLLM still resizes server-side to [112896, 1003520] px)",
    )
    ap.add_argument(
        "--window",
        default="auto",
        help="Pages in flight: 'auto' (default, capped by host memory) or a positive integer",
    )
    ap.add_argument(
        "--prepare-workers",
        type=int,
        default=None,
        help="Threads preparing PNG requests (default: container CPU count)",
    )
    ap.add_argument(
        "--serve-args",
        default="",
        help="Extra flags appended to `vllm serve` (shell-split)",
    )
    ap.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-admit rows whose only record is an error row",
    )
    args = ap.parse_args()

    try:
        user_serve_args = shlex.split(args.serve_args) if args.serve_args else []
    except ValueError as exc:
        ap.error(f"invalid --serve-args: {exc}")
    raw_ctx = flag_value(user_serve_args, "--max-model-len")
    try:
        context = int(raw_ctx) if raw_ctx is not None else SERVING["context"]
    except ValueError:
        ap.error("--max-model-len in --serve-args must be a whole number of tokens")
    if context < 1:
        ap.error("--max-model-len in --serve-args must be 1 or more")
    if context > 131072:
        ap.error("--max-model-len exceeds PaddleOCR-VL-1.8's max_position_embeddings (131072)")
    max_img_tokens = SERVING["max_pixels"] // (SERVING["factor"] ** 2)
    prompt_overhead = 64
    room = context - max_img_tokens - prompt_overhead
    if room < 1:
        ap.error(
            f"--max-model-len {context} is too small for {max_img_tokens} max image tokens "
            f"and {prompt_overhead} prompt tokens"
        )
    if args.max_tokens < 1 or args.max_tokens > room:
        ap.error(
            f"--max-tokens {args.max_tokens} must be between 1 and {room} "
            f"(context {context} minus {max_img_tokens} max image tokens and {prompt_overhead} prompt tokens)"
        )
    if not math.isfinite(args.temperature) or args.temperature < 0:
        ap.error("--temperature must be a finite number >= 0")
    if args.limit is not None and args.limit < 1:
        ap.error("--max-samples / --limit must be 1 or more")
    if args.prepare_workers is not None and args.prepare_workers < 1:
        ap.error("--prepare-workers must be 1 or more")
    if args.window != "auto":
        try:
            if int(args.window) < 1:
                ap.error("--window must be 'auto' or a positive integer")
        except ValueError:
            ap.error("--window must be 'auto' or a positive integer")
    if args.model_revision and flag_value(user_serve_args, "--revision") is not None:
        ap.error("pass --model-revision or --revision in --serve-args, not both")

    if shutil.which("vllm") is None:
        print(
            "vllm binary not found on PATH. On HF Jobs, use `hf` CLI 1.32+ so the "
            f"[tool.hf-jobs] header applies (image = {SERVING['image']}), or pass "
            f"--image {SERVING['image']} --flavor a10g-small --secrets HF_TOKEN.",
            file=sys.stderr,
        )
        sys.exit(1)

    import pyarrow as pa
    from saturate import Auto, Engine, Fixed, dataset_rows, pump, shard_select

    if args.id_column is None:
        ids = "index"
    elif args.id_column in ("index", "content"):
        def ids(example):
            return example[args.id_column]
    else:
        ids = args.id_column

    rank, world = args.shard
    rows = dataset_rows(
        args.input_dataset,
        config=args.config,
        split=args.split,
        columns=[args.image_column],
        ids=ids,
        revision=args.revision,
        limit=args.limit,
    )
    if world > 1:
        rows = shard_select(rows, rank=rank, world=world)

    apply_smart_resize = not args.no_smart_resize

    def to_request(row: dict) -> dict:
        png = page_png(row[args.image_column], args.task_mode, apply_smart_resize)
        return chat_request(args.model, png, args.task_mode, args.max_tokens, args.temperature)

    schema = pa.schema([
        ("id", pa.string()),
        ("error", pa.string()),
        ("markdown", pa.string()),
        ("raw", pa.string()),
        ("task_mode", pa.string()),
        ("finish_reason", pa.string()),
        ("model", pa.string()),
        ("prompt_tokens", pa.int64()),
        ("completion_tokens", pa.int64()),
    ])

    def parse(row: dict, body: dict) -> dict:
        choices = body.get("choices") or []
        if not choices:
            raise ValueError(f"no choices in response: {body!r}")
        choice = choices[0]
        raw = choice["message"].get("content") or ""
        usage = body.get("usage") or {}
        return {
            "markdown": raw.strip(),
            "raw": raw,
            "task_mode": args.task_mode,
            "finish_reason": choice.get("finish_reason"),
            "model": args.model,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }

    cap = window_cap()
    if args.window == "auto":
        window = Auto(initial=min(64, cap), max_limit=cap)
        print(f"window: auto, at most {cap} pages in flight (host memory)", file=sys.stderr)
    else:
        window = Fixed(int(args.window))
        if int(args.window) > cap:
            print(
                f"warning: --window {args.window} is above the {cap} pages this machine's "
                "memory allows; the Job may run out of memory",
                file=sys.stderr,
            )

    cores = container_cpus()
    workers = args.prepare_workers if args.prepare_workers is not None else cores

    extra = [
        "--max-model-len",
        str(SERVING["context"]),
        *SERVING["serve_args"],
        *(["--revision", args.model_revision] if args.model_revision else []),
        *user_serve_args,
    ]
    if cores >= SERVING["api_servers_min_cores"] and flag_value(extra, "--api-server-count") is None:
        extra += ["--api-server-count", str(SERVING["api_servers"])]
        print(f"server: --api-server-count {SERVING['api_servers']} ({cores} CPU cores)", file=sys.stderr)

    is_repo_id = bool(re.fullmatch(r"[\w-][\w.-]*/[\w.-]*[\w-]", args.output_dataset)) and not os.path.exists(
        args.output_dataset
    )
    output = f"hf://datasets/{args.output_dataset}/data" if is_repo_id else args.output_dataset
    with Engine(args.model, engine="vllm", extra_args=extra) as endpoint:
        stats = pump(
            rows,
            to_request,
            parse,
            endpoint,
            output,
            window=window,
            prepare_workers=workers,
            retry_errors=args.retry_errors,
            shard=(rank, world),
            schema=schema,
        )
        print("PADDLEOCR_VL_1_8_SATURATE " + stats.to_json(), flush=True)

    if is_repo_id and rank == 0:
        write_card(args)
    dest = f"https://huggingface.co/datasets/{args.output_dataset}" if is_repo_id else output
    print(
        f"{dest} ({stats.rows_processed} ok, {stats.rows_failed} error rows)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

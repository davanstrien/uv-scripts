# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate[hf]==0.3.7",
#     "docling-core>=2.100.0",
#     "pillow>=10",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/vllm:v0.35.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
Convert document images to markdown and DocLang structure using Granite Docling V2 via saturate.

Granite Docling V2 2B converts each page image into DocLang — a structured XML markup with
element types, 512x512 bounding-box location tokens, reading order, OTSL tables, LaTeX
formulas, code blocks and picture captions — which `docling-core` exports to Markdown (with
page headers/footers stripped cleanly) and optional DoclingDocument JSON.

The script starts `vllm serve` in the Job (with built-in 3-token MTP speculative decoding)
and the `saturate` library drives it: adaptive concurrency, resumable parquet output and
durable error rows.

Run on HF Jobs. Its [tool.hf-jobs] header declares the `cr.hf.co/uv-scripts/vllm:v0.35.0` image
(a preserved-digest mirror of `vllm/vllm-openai:v0.35.0`; provides `vllm serve`; Granite Docling
V2 and MTP shipped in stable vLLM 0.35.0), the GPU flavor, timeout and HF_TOKEN secret
(`hf` CLI 1.32+). Flags on the command line override the header:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-saturate.py \\
      <input-dataset> <output-dataset>

Smoke test first with --max-samples 10. Include picture descriptions and save full
DoclingDocument JSON:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-saturate.py \\
      <input-dataset> <output-dataset> --tasks detailed --save-json

Selective extraction (tables and formulas only):

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-saturate.py \\
      <input-dataset> <output-dataset> --tasks table formula

Output: the output dataset (`data/part-*.parquet`) or fsspec/bucket URI (`hf://buckets/...`)
holds `part-*.parquet` with rows
`{id, error, markdown, raw, docling_json, parse_error, finish_reason, model, prompt_tokens,
completion_tokens}` keyed by the input row id (`--id-column`, or
`<repo>:<config>:<split>:<000000000>` by default). `raw` keeps the untouched DocLang output
(including bounding-box location tokens); `markdown` is exported via `docling-core`;
`docling_json` holds the serialized DoclingDocument when `--save-json` is passed (else
null). If `docling-core` cannot parse a malformed or truncated DocLang output, `parse_error`
records the reason and `markdown` falls back to `raw` so no text is lost.

Read results with `saturate.read_output`, which keeps one row per id (a success over an
earlier error). `datasets.load_dataset(<output>, data_dir="data")` returns every record,
so after a --retry-errors run drop rows where `error` is not null before joining on id.
Re-running the same command skips finished rows; --retry-errors re-admits failed ones.

Model: ibm-granite/granite-docling-v2-2b (2.5B; 2.7B with MTP heads; Apache-2.0) and
ibm-granite/granite-docling-v2-500m (0.58B with MTP heads; Apache-2.0)
- Card scores: 96.5% (2B) / 94.0% (500M) pooled content 1-NED, scored against IBM's
  DocLang-converted ground truth (not directly comparable to original leaderboards).
- Succeeds SmolDocling-256M and Granite-Docling-258M.
- Adaptive routing on 500M: detected automatically via `config.density_router_hidden_size`.
  With `--route auto` (default), the client runs the vision-encoder density router
  (`predict_fine_route`) per page and passes `mm_processor_kwargs={"fine_route": bool}` to
  vLLM (`--trust-request-mm-kwargs --gpu-memory-utilization 0.8`), choosing 64 vs 256
  tokens/tile; `--route fine` or `--route coarse` forces a fixed route without loading the
  client-side router. On 2B (no density router), `--route auto` is a no-op.

Upstream settings kept (from ibm-granite/granite-docling-v2-2b model card):
- Serve flags: `--model-impl transformers`, `--max-model-len 32768`,
  `--max-num-batched-tokens 16384`, `--limit-mm-per-prompt '{"image": 1}'`, and
  `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` (disable via
  `--no-mtp`).
- Sampling: greedy (`temperature=0.0`), `max_tokens=16384`, and `skip_special_tokens=False`
  (required: DocLang tags and location coordinates are special tokens).
- Prompts: `<doclang>` by default, or `<doclang> [<t1>, <t2>]` built strictly with card
  punctuation from `--tasks`.
- Engine image: `cr.hf.co/uv-scripts/vllm:v0.35.0` (preserved-digest mirror of
  `vllm/vllm-openai:v0.35.0`) provides `vllm serve` (vLLM 0.35.0 ships Granite Docling V2 + MTP);
  the script's own uv env only installs `saturate[hf]`, `docling-core`
  and `pillow`. The 500M sibling's client-side density router (`--route auto`) lazily imports
  `torch`/`transformers` from the image's matching Python dist-packages.

The SERVING dict below is the per-model tuning prior. Agents can `ast.literal_eval` it
without running the script; the script itself consumes it.
"""

from __future__ import annotations

import argparse
import base64
import importlib.metadata
import io
import json
import os
import re
import shlex
import sys
import threading
from typing import Any

# Disable vLLM's FlashInfer sampler: it JIT-compiles a CUDA kernel needing nvcc, which hosts
# without a matching nvcc lack (engine init then crashes). On the engine image it is a harmless
# no-op. Must be set before saturate spawns `vllm serve`.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-saturate.py"
DEFAULT_MODEL = "ibm-granite/granite-docling-v2-2b"
VALID_TASKS = ("ocr", "table", "formula", "picture", "code", "layout", "detailed")

# Serving starting values for ibm-granite/granite-docling-v2-2b. Per-value provenance:
# - context 32768, serve_args, mtp_args, temperature 0.0, max_tokens 16384,
#   skip_special_tokens False: ibm-granite/granite-docling-v2-2b README vLLM section, verbatim.
# - longest_edge 2048: downscale cap (never upscales; pass --longest-edge 0 to disable).
#   The card recommends 144 DPI (~1,200-1,800 px for typical book/A4 pages); feeding raw
#   300-400 DPI scans (>2048 px) triggers 49-tile (12,660-token) dense tiling where the model
#   silently drops mid-paragraph spans and runs ~3.7x slower on prefill. Capping at 2048 px
#   lands on the 3x4+1 (3,368-token) grid while preserving small print.
# - pages_per_gib / api_servers: house saturate sizing (see lighton-ocr3-saturate.py and
#   SERVING.md); use 4 API server processes only when CPU_CORES >= 12 so small flavors
#   (a10g-small, l4x1) keep memory and CPU for page preparation.
SERVING: dict[str, Any] = {
    "model": "ibm-granite/granite-docling-v2-2b",
    "context": 32768,
    "serve_args": [
        "--model-impl", "transformers",
        "--max-num-batched-tokens", "16384",
        "--limit-mm-per-prompt", '{"image": 1}',
    ],
    "mtp_args": [
        "--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}',
    ],
    "longest_edge": 2048,
    "pages_per_gib": 6,
    "api_servers": 4,
    "api_servers_min_cores": 12,
    "max_tokens": 16384,
    "temperature": 0.0,
    "skip_special_tokens": False,
}


def check_cuda_availability() -> None:
    """Exit clearly when no CUDA GPU is visible (torch lives in the engine image, not this uv env)."""
    import shutil
    import subprocess

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        print(f"CUDA is disabled via CUDA_VISIBLE_DEVICES={visible!r}. This script requires a GPU.", file=sys.stderr)
        sys.exit(1)
    nvidia_smi = shutil.which("nvidia-smi")
    result = subprocess.run([nvidia_smi, "-L"], capture_output=True, text=True, check=False) if nvidia_smi else None
    if result is None or result.returncode != 0 or not result.stdout.strip():
        print("CUDA is not available (no GPU detected by `nvidia-smi`). This script requires a GPU.", file=sys.stderr)
        sys.exit(1)


def build_prompt(tasks: list[str] | None) -> str:
    """Build exact DocLang prompt per model card ('<doclang>' or '<doclang> [<t1>, <t2>]')."""
    if not tasks:
        return "<doclang>"
    formatted = ", ".join(f"<{t}>" for t in tasks)
    return f"<doclang> [{formatted}]"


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
        try:
            limit_gib = float(os.environ["MEMORY"].upper().rstrip("GIB ")) * 1e9 / 2**30
        except ValueError:
            pass
    if limit_gib is None:
        return 256
    return max(8, min(256, int((limit_gib - 10) * SERVING["pages_per_gib"])))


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
    """Last value given for `name` in a `vllm serve` argument list, else None."""
    value = None
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            value = tokens[index + 1]
        elif token.startswith(name + "="):
            value = token.split("=", 1)[1]
    return value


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


def prepare_image(value, longest_edge: int = 0):
    """Decode image to RGB PIL Image, downscaling if wider/taller than longest_edge."""
    from PIL import Image

    image = to_pil(value).convert("RGB")
    if longest_edge and max(image.size) > longest_edge:
        image.thumbnail((longest_edge, longest_edge), Image.LANCZOS)
    return image


def encode_png(image) -> bytes:
    """Encode RGB PIL Image as fast lossless PNG (compress_level=1)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def page_png(value, longest_edge: int = 0) -> bytes:
    """Encode RGB page as fast lossless PNG (compress_level=1), downscaling if > longest_edge."""
    return encode_png(prepare_image(value, longest_edge=longest_edge))


def model_has_density_router(model_id: str, revision: str | None) -> bool:
    """Return True if the checkpoint declares a learned vision-token density router (e.g. 500M)."""
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(model_id, "config.json", revision=revision), encoding="utf-8") as handle:
        config = json.load(handle)
    return bool(config.get("density_router_hidden_size"))


def import_router_stack() -> tuple[Any, Any, Any]:
    """Import torch + transformers for the 500M client-side density router.

    The default 2B path never needs them: `vllm serve` comes from the engine image and this
    uv env holds only saturate/docling-core. The image installs torch/transformers into its
    own dist-packages, invisible to the uv env, so on ImportError fall back to appending the
    dist-packages of the running interpreter's major.minor only (matching the C-extension ABI).
    """
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError:
        dist_packages = f"/usr/local/lib/python{sys.version_info.major}.{sys.version_info.minor}/dist-packages"
        if not os.path.isdir(dist_packages) or dist_packages in sys.path:
            raise
        sys.path.append(dist_packages)
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "--route auto on a density-router model needs torch and transformers: neither the "
                f"script's uv env nor {dist_packages} provides them. Use --route fine or "
                "--route coarse to skip the client-side router."
            ) from exc
    return torch, AutoModelForImageTextToText, AutoProcessor


def parse_doclang(raw: str, save_json: bool) -> tuple[str, str | None, str | None]:
    """Convert raw DocLang XML via docling-core -> (markdown, docling_json, parse_error)."""
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

    try:
        document = DocLangDocDeserializer().deserialize_str(raw)
        markdown = document.export_to_markdown()
        doc_json = json.dumps(document.export_to_dict(), ensure_ascii=False) if save_json else None
        return markdown, doc_json, None
    except Exception as exc:
        return raw, None, f"{type(exc).__name__}: {exc}"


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


def write_card(args: argparse.Namespace) -> None:
    """Push a minimal card: the uv-script / hf_jobs tags and the command that made this dataset."""
    from huggingface_hub import DatasetCard, DatasetCardData

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    flavor = os.environ.get("HF_JOB_FLAVOR")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{flavor}`)" if flavor else "")
    ) if on_jobs else "Generated"
    argv = sys.argv[1:]
    argv[argv.index(args.output_dataset, argv.index(args.input_dataset) + 1)] = "<output-dataset>"
    command = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", shlex.join(argv))
    data = DatasetCardData(
        tags=["ocr", "document-processing", "granite-docling-v2", "doclang", "uv-script", "generated"]
        + (["hf_jobs"] if on_jobs else []),
        task_categories=["image-to-text"],
        source_datasets=[args.input_dataset],
    )
    card = DatasetCard(
        f"---\n{data.to_yaml()}\n---\n\n"
        f"# {args.output_dataset}\n\n"
        f"{origin} with the [`granite-docling-v2-saturate.py`]({SCRIPT_URL}) recipe "
        f"from [uv-scripts](https://huggingface.co/uv-scripts). Run it yourself:\n\n"
        f"```bash\nhf jobs uv run{' --flavor ' + flavor if flavor else ''} {SCRIPT_URL} {command}\n```\n"
    )
    card.push_to_hub(args.output_dataset)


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


def log_runtime_versions() -> None:
    """Log resolved uv-env package versions to stderr (the vLLM engine comes from the header image)."""
    pkgs = ("docling-core", "saturate", "pillow", "datasets", "huggingface-hub")
    parts = []
    for pkg in pkgs:
        try:
            parts.append(f"{pkg}=={importlib.metadata.version(pkg)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{pkg}=<missing>")
    print("runtime: " + " ".join(parts), file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Granite Docling V2 batch OCR via saturate")
    ap.add_argument("input_dataset", help="Input dataset repo id (rows with an image column)")
    ap.add_argument(
        "output_dataset",
        help="Output dataset repo id or fsspec/bucket URI (e.g. hf://buckets/...); "
             "--private requires a private target (refuses existing public ones)",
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
        "--tasks",
        nargs="+",
        choices=VALID_TASKS,
        default=None,
        help="Optional selective DocLang tasks (e.g. --tasks detailed, or --tasks table formula); default converts full page",
    )
    ap.add_argument(
        "--save-json",
        action="store_true",
        help="Store serialized DoclingDocument JSON (with boxes/structure) in the docling_json column",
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
        "--longest-edge",
        type=int,
        default=SERVING["longest_edge"],
        help="Downscale pages wider/taller than N px (never upscales; 0 disables resize; default: %(default)s)",
    )
    ap.add_argument(
        "--route",
        choices=("auto", "fine", "coarse"),
        default="auto",
        help="Vision-token route for adaptive models (500M): auto (density router, default), fine (256 tok/tile), or coarse (64 tok/tile)",
    )
    ap.add_argument(
        "--no-mtp",
        action="store_true",
        help="Disable built-in 3-token MTP speculative decoding",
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
        "--private",
        action="store_true",
        help="Ensure the output dataset repo or bucket is private (create private if missing; refuse existing public targets)",
    )
    ap.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-admit rows whose only record is an error row",
    )
    args = ap.parse_args()

    user_serve_args = shlex.split(args.serve_args) if args.serve_args else []
    try:
        context = int(flag_value(user_serve_args, "--max-model-len") or SERVING["context"])
    except ValueError:
        ap.error("--max-model-len in --serve-args must be a whole number of tokens")
    if context < 1:
        ap.error("--max-model-len in --serve-args must be 1 or more")
    if args.max_tokens < 1 or args.max_tokens > context:
        ap.error(f"--max-tokens must be between 1 and {context}")
    if args.longest_edge < 0:
        ap.error("--longest-edge must be 0 (no resize) or a positive integer")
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

    check_cuda_availability()
    log_runtime_versions()

    has_router = model_has_density_router(args.model, args.model_revision)
    if not has_router and args.route != "auto":
        ap.error(f"--route {args.route} is only supported on models with a density router (e.g. granite-docling-v2-500m)")
    use_client_router = has_router and args.route == "auto"

    import pyarrow as pa
    from saturate import Auto, Engine, Fixed, dataset_rows, pump, shard_select

    router_state: dict[str, Any] = {"lock": threading.Lock(), "fine": 0, "coarse": 0}
    if use_client_router:
        router_state["torch"], router_state["model_cls"], router_state["processor_cls"] = import_router_stack()

    prompt = build_prompt(args.tasks)

    if args.id_column is None:
        ids = "index"
    elif args.id_column in ("index", "content"):
        ids = lambda example: example[args.id_column]  # noqa: E731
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

    def to_request(row: dict) -> dict:
        image = prepare_image(row[args.image_column], longest_edge=args.longest_edge)
        png = encode_png(image)
        url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        req = {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": SERVING["temperature"],
            "max_tokens": args.max_tokens,
            "skip_special_tokens": SERVING["skip_special_tokens"],
        }
        if has_router:
            if use_client_router:
                router_torch = router_state["torch"]
                inputs = router_state["image_processor"](images=[[image]], return_tensors="pt")
                with router_state["lock"], router_torch.inference_mode():
                    fine = bool(
                        router_state["router"].predict_fine_route(
                            inputs["pixel_values"].to("cuda", dtype=router_torch.bfloat16),
                            inputs["pixel_attention_mask"].to("cuda"),
                        )[0]
                    )
                    router_state["fine" if fine else "coarse"] += 1
            else:
                fine = args.route == "fine"
                with router_state["lock"]:
                    router_state["fine" if fine else "coarse"] += 1
            req["mm_processor_kwargs"] = {"fine_route": fine}
        return req

    schema = pa.schema([
        ("id", pa.string()),
        ("error", pa.string()),
        ("markdown", pa.string()),
        ("raw", pa.string()),
        ("docling_json", pa.string()),
        ("parse_error", pa.string()),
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
        markdown, doc_json, parse_error = parse_doclang(raw, args.save_json)
        usage = body.get("usage") or {}
        return {
            "markdown": markdown,
            "raw": raw,
            "docling_json": doc_json,
            "parse_error": parse_error,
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
        *([] if args.no_mtp else SERVING["mtp_args"]),
        *(["--trust-request-mm-kwargs"] if has_router else []),
        *(
            ["--gpu-memory-utilization", "0.8"]
            if use_client_router and flag_value(user_serve_args, "--gpu-memory-utilization") is None
            else []
        ),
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
    if args.private:
        ensure_private_output(output)
    with Engine(args.model, engine="vllm", extra_args=extra) as endpoint:
        if use_client_router:
            router_torch = router_state["torch"]
            router_state["image_processor"] = router_state["processor_cls"].from_pretrained(
                args.model, revision=args.model_revision
            ).image_processor
            router_model = router_state["model_cls"].from_pretrained(
                args.model, revision=args.model_revision, dtype=router_torch.bfloat16
            ).model
            router_model.text_model = None
            router_state["router"] = router_model.to("cuda").eval()
            print("router: loaded vision-encoder density router on cuda (auto 64/256 tok/tile)", file=sys.stderr)
        try:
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
        finally:
            if router_state.get("router") is not None:
                del router_state["router"]
                router_state["torch"].cuda.empty_cache()
        if has_router:
            routed = router_state["fine"] + router_state["coarse"]
            pct = (100.0 * router_state["fine"] / routed) if routed else 0.0
            print(
                f"route: mode={args.route} fine={router_state['fine']} coarse={router_state['coarse']} ({pct:.1f}% fine)",
                file=sys.stderr,
                flush=True,
            )
        print("GRANITE_DOCLING_V2_SATURATE " + stats.to_json(), flush=True)

    if is_repo_id and rank == 0:
        write_card(args)
    dest = f"https://huggingface.co/datasets/{args.output_dataset}" if is_repo_id else output
    print(
        f"{dest} ({stats.rows_processed} ok, {stats.rows_failed} error rows)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

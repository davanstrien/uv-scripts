# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "paddlepaddle-gpu>=3.0.0",
#     "paddleocr[doc-parser]>=3.8.0",
#     "opencv-contrib-python-headless",
#     "datasets>=4.0.0",
#     "huggingface-hub>=1.0",
#     "pillow>=10",
#     "numpy",
#     "tqdm",
# ]
#
# [tool.uv]
# # PaddleOCR/PaddleX pull in opencv-contrib-python (full) which needs system
# # libGL.so.1. Swap to the headless cv2 variant and alias its metadata in main().
# override-dependencies = [
#     "opencv-contrib-python ; python_version < '0'",
#     "opencv-python ; python_version < '0'",
# ]
#
# [[tool.uv.index]]
# name = "paddle"
# url = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"
# explicit = true
#
# [tool.uv.sources]
# paddlepaddle-gpu = { index = "paddle" }
#
# [tool.hf-jobs]
# image = "vllm/vllm-openai:v0.30.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
Convert document images to structured Markdown using PaddleOCR-VL-1.8 (two-stage pipeline).

Runs PaddlePaddle's full two-stage PaddleOCR-VL-1.8 pipeline: `PP-DocLayoutV4` (quadrilateral
layout detection, optional geometric deformation rectification, and D²RO reading order) followed
by per-region recognition against an in-job `vllm serve` instance of
`PaddlePaddle/PaddleOCR-VL-1.8` (0.9B). Outputs structured Markdown with headings, HTML tables,
LaTeX formulas, and image placeholders, plus optional parsed layout blocks JSON.

Run on HF Jobs. Its [tool.hf-jobs] header declares the `vllm/vllm-openai:v0.30.0` image
(which provides `vllm serve` isolated from the uv venv), GPU flavor, and `HF_TOKEN` secret
(`hf` CLI 1.32+). Flags on the command line override the header:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8.py \\
      <input-dataset> <output-dataset>

Smoke test first with --max-samples 10. Enable page deformation rectification (used in
PaddlePaddle's photographed/warped benchmarks) and save structured layout blocks:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8.py \\
      <input-dataset> <output-dataset> --use-layout-deform --save-blocks

For bare whole-page or cropped-region VLM inference without `PP-DocLayoutV4` (fast ~4s
install, explicit 6-mode prompts, resumable parquet via `saturate`), see
`paddleocr-vl-1.8-saturate.py`.

Model: PaddlePaddle/PaddleOCR-VL-1.8 (0.9B VLM) + PaddlePaddle/PP-DocLayoutV4 (Apache-2.0)
- Card pipeline scores: 97.44 OmniDocBench v1.6, 94.67 Real5-OmniDocBench, 91.02 MDPBench
  (17 languages), 91.18 Wild-OmniDocBench, 0.868 CMLOCRBench (8 Chinese ethnic-minority
  languages).
- Upstream defaults kept (from PaddlePaddle/PaddleOCR-VL-1.8 model card):
  - `pipeline_version="v1.8"`, `vl_rec_backend="vllm-server"`,
    `--served-model-name PaddleOCR-VL-1.8-0.9B`.
  - Serve flags: `--trust-remote-code`, `--max-num-batched-tokens 16384`,
    `--no-enable-prefix-caching`, `--mm-processor-cache-gb 0`, plus house
    `--limit-mm-per-prompt '{"image": 1}'`, `--max-model-len 16384`, and
    `--gpu-memory-utilization 0.7` (leaves VRAM headroom for GPU `PP-DocLayoutV4` on 24 GB GPUs).
  - `use_layout_deform=False`, `use_chart_recognition=False`, `use_seal_recognition=False`
    (all off by default per the model card CLI; enable with flags).
  - `PADDLE_PDX_MODEL_SOURCE=huggingface` pulls `PP-DocLayoutV4` from Hugging Face Hub (~137 MB).
  - Active image pin `vllm/vllm-openai:v0.30.0`; advance once a newer release tag passes smoke.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import json
import logging
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8.py"
DEFAULT_MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"
SERVED_MODEL_NAME = "PaddleOCR-VL-1.8-0.9B"
IMAGE = "vllm/vllm-openai:v0.30.0"

_MANAGED_SERVE_FLAGS = {
    "--port": "managed automatically (ephemeral localhost port)",
    "--host": "managed automatically (127.0.0.1)",
    "--served-model-name": f"managed automatically ({SERVED_MODEL_NAME})",
    "--max-model-len": "use --max-model-len instead",
    "--gpu-memory-utilization": "use --gpu-memory-utilization instead",
}


def _install_headless_cv2_alias() -> None:
    """Alias opencv-contrib-python / opencv-python metadata lookups to headless wheels."""
    orig_version = importlib.metadata.version

    def _patched_version(dep_name: str) -> str:
        if dep_name in ("opencv-contrib-python", "opencv-python"):
            for alias in ("opencv-contrib-python-headless", "opencv-python-headless"):
                try:
                    return orig_version(alias)
                except importlib.metadata.PackageNotFoundError:
                    continue
        return orig_version(dep_name)

    importlib.metadata.version = _patched_version


def _image_env() -> dict[str, str]:
    """Environment for spawning the image's own python/vllm without this script's uv venv."""
    own_bin = os.path.realpath(os.path.join(sys.prefix, "bin"))
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    parts = [
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if p and os.path.realpath(p) != own_bin
    ]
    env["PATH"] = os.pathsep.join(parts)
    return env


def _image_python(env: dict[str, str]) -> str | None:
    return shutil.which("python3", path=env.get("PATH"))


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def check_runtime(layout_device: str) -> None:
    """Fail fast if image vllm/CUDA is missing (or Paddle CUDA when layout_device='gpu')."""
    env = _image_env()
    vllm_bin = shutil.which("vllm", path=env.get("PATH"))
    py_bin = _image_python(env)
    if not (vllm_bin and py_bin):
        logger.error(
            "vllm binary not found on PATH. On HF Jobs, use `hf` CLI 1.32+ so the "
            "[tool.hf-jobs] header applies (image = %s), or pass "
            "--image %s --flavor a10g-small --secrets HF_TOKEN.",
            IMAGE,
            IMAGE,
        )
        sys.exit(1)

    probe = subprocess.run(
        [py_bin, "-c", "import torch; print(torch.cuda.is_available())"],
        capture_output=True,
        text=True,
        env=env,
    )
    if probe.stdout.strip() != "True":
        logger.error(
            "CUDA is not available to the image's torch/vllm. This script requires a GPU "
            "(e.g. --flavor a10g-small). %s",
            probe.stderr.strip()[-300:],
        )
        sys.exit(1)

    if layout_device == "gpu":
        import paddle

        if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            logger.error(
                "PaddlePaddle CUDA GPU not detected for --layout-device gpu. "
                "Re-run on a GPU or pass --layout-device cpu."
            )
            sys.exit(1)
        logger.info("CUDA available (%d GPU(s)); layout device=gpu", paddle.device.cuda.device_count())
    else:
        logger.info("vLLM CUDA available; layout device=cpu")


def ensure_output_columns_free(dataset, columns: list[str], overwrite: bool = False):
    """Fail fast if an output column would collide with an existing input column."""
    clash = [c for c in columns if c in dataset.column_names]
    if not clash:
        return dataset
    if overwrite:
        logger.warning("--overwrite: replacing existing column(s) %s", clash)
        return dataset.remove_columns(clash)
    logger.error(
        "Output column(s) %s already exist in the input dataset (columns: %s).",
        clash,
        dataset.column_names,
    )
    logger.error("Choose a different --output-column / --blocks-column, or pass --overwrite.")
    sys.exit(1)


def flag_value(tokens: list[str], name: str) -> str | None:
    """Last value given for `name` in a `vllm serve` argument list (`--x v` or `--x=v`), else None."""
    value = None
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            value = tokens[index + 1]
        elif token.startswith(name + "="):
            value = token.split("=", 1)[1]
    return value


def has_flag(tokens: list[str], name: str) -> bool:
    return any(t == name or t.startswith(name + "=") for t in tokens)


def to_pil(value):
    from PIL import Image, ImageOps

    if isinstance(value, Image.Image):
        return ImageOps.exif_transpose(value)
    if isinstance(value, dict) and value.get("bytes"):
        return ImageOps.exif_transpose(Image.open(io.BytesIO(value["bytes"])))
    if isinstance(value, dict) and value.get("path"):
        return ImageOps.exif_transpose(Image.open(value["path"]))
    if isinstance(value, (bytes, bytearray)):
        return ImageOps.exif_transpose(Image.open(io.BytesIO(value)))
    if isinstance(value, str):
        return ImageOps.exif_transpose(Image.open(value))
    raise ValueError(f"unsupported image value: {type(value)}")


@contextlib.contextmanager
def vllm_server(
    model: str,
    model_revision: str | None,
    max_model_len: int,
    gpu_memory_utilization: float,
    user_serve_args: list[str],
    startup_timeout_s: int = 360,
):
    """Launch `vllm serve` in its own process group and clean it up on every exit path."""
    env = _image_env()
    vllm_bin = shutil.which("vllm", path=env.get("PATH")) or "vllm"
    port = _pick_free_port()
    cmd = [
        vllm_bin,
        "serve",
        model,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--trust-remote-code",
        "--max-model-len",
        str(max_model_len),
        "--max-num-batched-tokens",
        "16384",
        "--no-enable-prefix-caching",
        "--mm-processor-cache-gb",
        "0",
        "--limit-mm-per-prompt",
        '{"image": 1}',
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *(["--revision", model_revision] if model_revision else []),
        *user_serve_args,
    ]
    logger.info("Starting vLLM server on 127.0.0.1:%d: %s", port, shlex.join(cmd))
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, start_new_session=True, env=env)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    models_url = f"http://127.0.0.1:{port}/v1/models"
    try:
        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"vllm serve exited early with status {rc}")
            try:
                with opener.open(models_url, timeout=2) as resp:
                    if resp.status == 200:
                        payload = json.loads(resp.read().decode("utf-8"))
                        ids = {m.get("id") for m in payload.get("data", []) if isinstance(m, dict)}
                        if SERVED_MODEL_NAME in ids:
                            logger.info("vLLM server ready in %.1fs (%s)", time.monotonic() - t0, SERVED_MODEL_NAME)
                            break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise TimeoutError(f"vllm serve did not serve {SERVED_MODEL_NAME} within {startup_timeout_s}s")
        yield f"http://127.0.0.1:{port}/v1", proc
    finally:
        logger.info("Stopping vLLM server (pid=%d)...", proc.pid)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("vLLM process %d did not reap within 10s after SIGKILL", proc.pid)


def extract_page_result(res, save_blocks: bool) -> tuple[str, list[dict] | None]:
    """Extract (markdown_text, parsing_res_list or None) from a PaddleOCRVL result object."""
    md_info = res.markdown
    if isinstance(md_info, dict):
        md_text = (md_info.get("markdown_texts") or "").strip()
    else:
        md_text = str(md_info or "").strip()

    if not save_blocks:
        return md_text, None

    raw_json = res.json
    blocks = []
    if isinstance(raw_json, dict):
        inner = raw_json.get("res")
        if isinstance(inner, dict):
            blocks = inner.get("parsing_res_list") or []
    return md_text, blocks


def _reproduce_args(args: argparse.Namespace) -> list[str]:
    """Build a clean CLI argument list for the output dataset card."""
    cmd = [args.input_dataset, "<output-dataset>"]
    if args.model != DEFAULT_MODEL:
        cmd += ["--model", args.model]
    if args.model_revision:
        cmd += ["--model-revision", args.model_revision]
    if args.image_column != "image":
        cmd += ["--image-column", args.image_column]
    if args.output_column != "markdown":
        cmd += ["--output-column", args.output_column]
    if args.save_blocks:
        cmd += ["--save-blocks"]
        if args.blocks_column != "layout_blocks":
            cmd += ["--blocks-column", args.blocks_column]
    if args.overwrite:
        cmd += ["--overwrite"]
    if args.input_config:
        cmd += ["--input-config", args.input_config]
    if args.split != "train":
        cmd += ["--split", args.split]
    if args.config:
        cmd += ["--config", args.config]
    if args.revision:
        cmd += ["--revision", args.revision]
    if args.max_samples is not None:
        cmd += ["--max-samples", str(args.max_samples)]
    if args.shuffle:
        cmd += ["--shuffle"]
        if args.seed != 42:
            cmd += ["--seed", str(args.seed)]
    if args.use_layout_deform:
        cmd += ["--use-layout-deform"]
    if args.use_chart_recognition:
        cmd += ["--use-chart-recognition"]
    if args.use_seal_recognition:
        cmd += ["--use-seal-recognition"]
    if args.layout_device != "gpu":
        cmd += ["--layout-device", args.layout_device]
    if args.vl_rec_max_concurrency is not None:
        cmd += ["--vl-rec-max-concurrency", str(args.vl_rec_max_concurrency)]
    if args.batch_size != 16:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.max_model_len != 16384:
        cmd += ["--max-model-len", str(args.max_model_len)]
    if args.gpu_memory_utilization != 0.7:
        cmd += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
    if args.serve_args:
        cmd += ["--serve-args", args.serve_args]
    return cmd


def write_card(args: argparse.Namespace, num_samples: int, elapsed_s: float, token: str | None) -> None:
    """Push dataset card with canonical uv-scripts provenance stamp, preserving Hub YAML metadata."""
    from huggingface_hub import DatasetCard, DatasetCardData, hf_hub_download

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    flavor = os.environ.get("HF_JOB_FLAVOR")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{flavor}`)" if flavor else "")
    ) if on_jobs else "Generated"
    command = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", shlex.join(_reproduce_args(args)))
    tags = list(
        dict.fromkeys(
            [
                "ocr",
                "document-processing",
                "paddleocr-vl",
                "paddleocr-vl-1.8",
                "pp-doclayoutv4",
                "uv-script",
                "generated",
            ]
            + (["hf_jobs"] if on_jobs else [])
        )
    )
    data = DatasetCardData(
        tags=tags,
        task_categories=["image-to-text"],
        source_datasets=[args.input_dataset],
    )
    # Preserve `configs` and `dataset_info` written to README.md by dataset.push_to_hub().
    try:
        existing_path = hf_hub_download(
            args.output_dataset, "README.md", repo_type="dataset", token=token
        )
        existing_card = DatasetCard.load(existing_path)
        for key in ("configs", "dataset_info"):
            if key in existing_card.data:
                data[key] = existing_card.data[key]
    except Exception:
        pass

    speed = num_samples / elapsed_s if elapsed_s > 0 else 0.0
    card = DatasetCard(
        f"---\n{data.to_yaml()}\n---\n\n"
        f"# Document Processing using PaddleOCR-VL-1.8 (two-stage pipeline)\n\n"
        f"Structured Markdown extracted from [{args.input_dataset}](https://huggingface.co/datasets/{args.input_dataset}) "
        f"with [`{args.model}`](https://huggingface.co/{args.model}) + "
        f"[`PP-DocLayoutV4`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4).\n\n"
        f"- **Samples**: {num_samples:,} (`{elapsed_s:.1f}s` inference, `{speed:.2f}` pages/s)\n"
        f"- **Output column**: `{args.output_column}`"
        + (f", `{args.blocks_column}`" if args.save_blocks else "")
        + "\n"
        f"- **Layout deformation rectification**: `{args.use_layout_deform}`\n"
        f"- **Chart / Seal recognition**: `{args.use_chart_recognition}` / `{args.use_seal_recognition}`\n\n"
        f"## Reproduction\n\n"
        f"{origin} with the [`paddleocr-vl-1.8.py`]({SCRIPT_URL}) recipe "
        f"from [uv-scripts](https://huggingface.co/uv-scripts). Run it yourself:\n\n"
        f"```bash\nhf jobs uv run{' --flavor ' + flavor if flavor else ''} {SCRIPT_URL} {command}\n```\n"
    )
    card.push_to_hub(args.output_dataset, token=token)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Full two-stage PaddleOCR-VL-1.8 pipeline (PP-DocLayoutV4 + in-job vLLM serve)"
    )
    ap.add_argument("input_dataset", help="Input dataset repo id from Hugging Face Hub")
    ap.add_argument("output_dataset", help="Output dataset repo id on Hugging Face Hub")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Recognition VLM repo id (default: %(default)s)")
    ap.add_argument(
        "--model-revision",
        default=None,
        help="Pin the recognition model revision served by vLLM (passed as vllm serve --revision)",
    )
    ap.add_argument("--image-column", default="image", help="Column containing page images (default: image)")
    ap.add_argument("--output-column", default="markdown", help="Column name for Markdown output (default: markdown)")
    ap.add_argument(
        "--save-blocks",
        action="store_true",
        help="Also store parsed PP-DocLayoutV4 + recognition blocks as JSON",
    )
    ap.add_argument(
        "--blocks-column",
        default="layout_blocks",
        help="Column name for layout blocks JSON when --save-blocks is set (default: layout_blocks)",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output column(s) if they already exist in the input dataset",
    )
    ap.add_argument("--input-config", default=None, help="Input dataset config/subset name to load")
    ap.add_argument("--split", default="train", help="Dataset split to process (default: train)")
    ap.add_argument(
        "--config",
        default=None,
        help="Output config/subset name when pushing to Hub (for comparing multiple models in one repo)",
    )
    ap.add_argument("--revision", default=None, help="Pin the input dataset revision (commit SHA, tag, or branch)")
    ap.add_argument("--max-samples", type=int, default=None, help="Maximum number of samples to process (smoke test)")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle dataset before selecting --max-samples")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for --shuffle (default: 42)")
    ap.add_argument("--private", action="store_true", help="Make output dataset private")
    ap.add_argument("--create-pr", action="store_true", help="Push output as a pull request instead of to main")
    ap.add_argument(
        "--use-layout-deform",
        action="store_true",
        help="Enable PP-DocLayoutV4 geometric deformation rectification (off by default per card; used in card benchmarks)",
    )
    ap.add_argument(
        "--use-chart-recognition",
        action="store_true",
        help="Enable chart recognition (off by default per card; charts kept as image regions)",
    )
    ap.add_argument(
        "--use-seal-recognition",
        action="store_true",
        help="Enable seal/stamp recognition (off by default per card; seals kept as image regions)",
    )
    ap.add_argument(
        "--layout-device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Device for PP-DocLayoutV4 layout stage: gpu (default, faster) or cpu",
    )
    ap.add_argument(
        "--vl-rec-max-concurrency",
        type=int,
        default=None,
        help="Max concurrent requests from PaddleOCRVL to vLLM (default: PaddleOCRVL's default)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of pages passed per pipeline.predict() batch (default: 16)",
    )
    ap.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
        help="vLLM --max-model-len context length (default: 16384; model max 131072)",
    )
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.7,
        help="vLLM --gpu-memory-utilization (default: 0.7, leaving VRAM headroom for PP-DocLayoutV4)",
    )
    ap.add_argument(
        "--serve-args",
        default="",
        help="Extra flags appended to `vllm serve` (shell-split)",
    )
    ap.add_argument("--hf-token", default=None, help="Hugging Face API token (defaults to HF_TOKEN env var)")
    ap.add_argument("--verbose", action="store_true", help="Log resolved package versions after processing")
    args = ap.parse_args()

    try:
        user_serve_args = shlex.split(args.serve_args) if args.serve_args else []
    except ValueError as exc:
        ap.error(f"invalid --serve-args: {exc}")
    for flag, reason in _MANAGED_SERVE_FLAGS.items():
        if has_flag(user_serve_args, flag):
            ap.error(f"do not pass {flag} in --serve-args ({reason})")
    if args.max_samples is not None and args.max_samples < 1:
        ap.error("--max-samples must be 1 or more")
    if args.batch_size < 1:
        ap.error("--batch-size must be 1 or more")
    if args.max_model_len < 1024 or args.max_model_len > 131072:
        ap.error("--max-model-len must be between 1024 and 131072")
    if not (0.1 <= args.gpu_memory_utilization <= 0.98):
        ap.error("--gpu-memory-utilization must be between 0.1 and 0.98")
    if args.vl_rec_max_concurrency is not None and args.vl_rec_max_concurrency < 1:
        ap.error("--vl-rec-max-concurrency must be 1 or more")
    if args.model_revision and has_flag(user_serve_args, "--revision"):
        ap.error("pass --model-revision or --revision in --serve-args, not both")

    reserved = {args.image_column, "inference_info"}
    if not args.output_column or args.output_column in reserved:
        ap.error(f"--output-column cannot be empty or one of {sorted(reserved)}")
    if args.save_blocks:
        if not args.blocks_column or args.blocks_column in reserved:
            ap.error(f"--blocks-column cannot be empty or one of {sorted(reserved)}")
        if args.output_column == args.blocks_column:
            ap.error("--output-column and --blocks-column must differ")

    _install_headless_cv2_alias()
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    check_runtime(args.layout_device)

    from datasets import load_dataset
    from huggingface_hub import login
    from tqdm.auto import tqdm

    token = args.hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)

    logger.info("Loading dataset: %s (split=%s)", args.input_dataset, args.split)
    load_kwargs = {"split": args.split}
    if args.input_config:
        load_kwargs["name"] = args.input_config
    if args.revision:
        load_kwargs["revision"] = args.revision
    dataset = load_dataset(args.input_dataset, **load_kwargs)

    if args.image_column not in dataset.column_names:
        raise ValueError(f"Column '{args.image_column}' not found. Available: {dataset.column_names}")

    out_cols = [args.output_column] + ([args.blocks_column] if args.save_blocks else [])
    dataset = ensure_output_columns_free(dataset, out_cols, overwrite=args.overwrite)

    if args.shuffle:
        logger.info("Shuffling dataset with seed %d", args.seed)
        dataset = dataset.shuffle(seed=args.seed)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
        logger.info("Limited to %d samples", len(dataset))

    images_view = dataset.select_columns([args.image_column])
    all_markdown: list[str] = []
    all_blocks: list[str] = []

    with vllm_server(
        model=args.model,
        model_revision=args.model_revision,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        user_serve_args=user_serve_args,
    ) as (server_url, server_proc):
        from paddleocr import PaddleOCRVL

        pipeline_kwargs = {
            "pipeline_version": "v1.8",
            "device": "gpu:0" if args.layout_device == "gpu" else "cpu",
            "vl_rec_backend": "vllm-server",
            "vl_rec_server_url": server_url,
            "vl_rec_model_name": SERVED_MODEL_NAME,
            "use_layout_deform": args.use_layout_deform,
            "use_chart_recognition": args.use_chart_recognition,
            "use_seal_recognition": args.use_seal_recognition,
        }
        if args.vl_rec_max_concurrency is not None:
            pipeline_kwargs["vl_rec_max_concurrency"] = args.vl_rec_max_concurrency

        t_init = time.monotonic()
        pipeline = PaddleOCRVL(**pipeline_kwargs)
        logger.info("PaddleOCRVL(v1.8) initialized in %.1fs", time.monotonic() - t_init)

        t_infer = time.monotonic()
        total = len(dataset)
        for start in tqdm(range(0, total, args.batch_size), desc="PaddleOCR-VL-1.8 pipeline"):
            if server_proc.poll() is not None:
                raise RuntimeError(
                    f"vllm serve crashed mid-run with exit code {server_proc.returncode}; aborting"
                )
            end = min(start + args.batch_size, total)
            with tempfile.TemporaryDirectory(prefix="paddleocr-vl-1.8-") as tmpdir:
                batch_paths: list[str | None] = []
                for idx in range(start, end):
                    try:
                        img = to_pil(images_view[idx][args.image_column]).convert("RGB")
                        path = os.path.join(tmpdir, f"page_{idx:08d}.png")
                        img.save(path, format="PNG", compress_level=1)
                        batch_paths.append(path)
                    except Exception as exc:
                        logger.error("Failed to decode image at row %d: %s", idx, exc)
                        batch_paths.append(None)

                valid_indices = [i for i, p in enumerate(batch_paths) if p is not None]
                valid_paths = [batch_paths[i] for i in valid_indices]
                batch_md = ["[OCR ERROR]"] * len(batch_paths)
                batch_blk = ["[]"] * len(batch_paths)

                if valid_paths:
                    results = None
                    try:
                        results = list(pipeline.predict(valid_paths))
                        if len(results) != len(valid_paths):
                            raise RuntimeError(
                                f"Expected {len(valid_paths)} pipeline results, got {len(results)}"
                            )
                    except Exception as exc:
                        if server_proc.poll() is not None:
                            raise RuntimeError(
                                f"vllm serve died during batch {start}..{end - 1} (exit {server_proc.returncode})"
                            ) from exc
                        logger.error("Batch %d..%d failed (%s); retrying pages individually", start, end - 1, exc)
                        results = []
                        for local_idx, path in zip(valid_indices, valid_paths):
                            if server_proc.poll() is not None:
                                raise RuntimeError(
                                    f"vllm serve died during retry at row {start + local_idx}"
                                )
                            try:
                                single = list(pipeline.predict(path))
                                if not single:
                                    raise RuntimeError("pipeline.predict returned 0 results")
                                results.append((local_idx, single[0]))
                            except Exception as page_exc:
                                logger.error("Row %d failed: %s", start + local_idx, page_exc)
                                results.append((local_idx, None))
                    else:
                        results = list(zip(valid_indices, results))

                    for local_idx, res in results:
                        if res is None:
                            continue
                        try:
                            md_text, blocks = extract_page_result(res, args.save_blocks)
                            batch_md[local_idx] = md_text
                            if args.save_blocks:
                                batch_blk[local_idx] = json.dumps(blocks, ensure_ascii=False, default=str)
                        except Exception as parse_exc:
                            logger.error("Failed to extract result for row %d: %s", start + local_idx, parse_exc)

                all_markdown.extend(batch_md)
                if args.save_blocks:
                    all_blocks.extend(batch_blk)

        elapsed_s = time.monotonic() - t_infer
        logger.info(
            "Processed %d pages in %.2fs (%.2f pages/s)",
            total,
            elapsed_s,
            total / elapsed_s if elapsed_s > 0 else 0.0,
        )

    dataset = dataset.add_column(args.output_column, all_markdown)
    if args.save_blocks:
        dataset = dataset.add_column(args.blocks_column, all_blocks)

    inference_entry = {
        "model_id": args.model,
        "layout_model_id": "PaddlePaddle/PP-DocLayoutV4",
        "pipeline_version": "v1.8",
        "column_name": args.output_column,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "use_layout_deform": args.use_layout_deform,
        "use_chart_recognition": args.use_chart_recognition,
        "use_seal_recognition": args.use_seal_recognition,
        "layout_device": args.layout_device,
        "backend": "paddleocr-vl-vllm-server",
    }
    if args.model_revision:
        inference_entry["model_revision"] = args.model_revision
    if args.save_blocks:
        inference_entry["blocks_column"] = args.blocks_column

    if "inference_info" in dataset.column_names:
        def _append_info(example):
            try:
                existing = json.loads(example["inference_info"]) if example["inference_info"] else []
                if not isinstance(existing, list):
                    existing = []
            except (json.JSONDecodeError, TypeError):
                existing = []
            existing.append(inference_entry)
            return {"inference_info": json.dumps(existing)}

        dataset = dataset.map(_append_info)
    else:
        dataset = dataset.add_column("inference_info", [json.dumps([inference_entry])] * len(dataset))

    logger.info("Pushing results to %s", args.output_dataset)
    for attempt in range(1, 4):
        try:
            if attempt > 1:
                logger.warning("Disabling XET fallback to HTTP upload (attempt %d)", attempt)
                os.environ["HF_HUB_DISABLE_XET"] = "1"
            push_kwargs = {
                "private": args.private,
                "token": token,
                "max_shard_size": "500MB",
                "create_pr": args.create_pr,
                "commit_message": f"Add {args.model} two-stage OCR results ({len(dataset)} samples)"
                + (f" [{args.config}]" if args.config else ""),
            }
            if args.config:
                push_kwargs["config_name"] = args.config
            dataset.push_to_hub(args.output_dataset, **push_kwargs)
            break
        except Exception as exc:
            logger.error("Upload attempt %d/3 failed: %s", attempt, exc)
            if attempt == 3:
                sys.exit(1)
            time.sleep(30 * (2 ** (attempt - 1)))

    if not args.create_pr:
        write_card(args, len(dataset), elapsed_s, token)

    if args.verbose:
        for pkg in ("paddleocr", "paddlex", "paddlepaddle-gpu", "datasets", "huggingface-hub", "pillow"):
            try:
                logger.info("  %s==%s", pkg, importlib.metadata.version(pkg))
            except importlib.metadata.PackageNotFoundError:
                logger.info("  %s: not installed", pkg)

    logger.info("Done: https://huggingface.co/datasets/%s", args.output_dataset)


if __name__ == "__main__":
    main()

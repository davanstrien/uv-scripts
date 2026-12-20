# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "datasets>=4.0.0",
#     "huggingface-hub>=1.0",
#     "pillow>=10",
#     "tqdm",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.34.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
#
# [tool.uv-scripts]
# maintenance = "active"
# ///
"""
Convert document images to structured Markdown using PaddleOCR-VL-1.8 (two-stage pipeline).

Runs PaddlePaddle's full two-stage PaddleOCR-VL-1.8 pipeline: `PP-DocLayoutV4` (quadrilateral
layout detection, optional geometric deformation rectification, and D²RO reading order) followed
by per-region recognition against an in-job `vllm serve` instance of
`PaddlePaddle/PaddleOCR-VL-1.8` (0.9B). Outputs structured Markdown with headings, HTML tables,
LaTeX formulas, and image placeholders, plus optional parsed layout blocks JSON.

Run on HF Jobs. Its [tool.hf-jobs] header declares the public `cr.hf.co/uv-scripts/paddleocr-vl-1.8`
runtime image (`vllm/vllm-openai:v0.34.0` plus an isolated `/opt/paddle` venv holding
`paddlepaddle-gpu==3.4.0` cu129 and `paddleocr[doc-parser]==3.8.0`), GPU flavor, and `HF_TOKEN`
secret (`hf` CLI 1.32+). Flags on the command line override the header:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8.py \\
      <input-dataset> <output-dataset>

Smoke test first with --max-samples 10. Enable layout deformation rectification (used for the
model card's page-level benchmarks), keep footnotes in Markdown (PaddleOCR-VL omits `footnote`,
`aside_text`, `header`, `footer`, `number`, `header_image`, and `footer_image` by default), and
save structured layout blocks:

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8.py \\
      <input-dataset> <output-dataset> --use-layout-deform --keep-labels footnote aside_text --save-blocks

Model: PaddlePaddle/PaddleOCR-VL-1.8 (0.9B VLM) + PaddlePaddle/PP-DocLayoutV4 (Apache-2.0)
Image: https://huggingface.co/containers/uv-scripts/paddleocr-vl-1.8 (Dockerfile in images/paddleocr-vl-1.8/)
- Card pipeline scores (reported with `use_layout_deform=True`; pass `--use-layout-deform` to
  reproduce): 97.44 OmniDocBench v1.6, 94.67 Real5-OmniDocBench, 91.02 MDPBench (17 languages),
  91.18 Wild-OmniDocBench, 0.868 CMLOCRBench (8 Chinese ethnic-minority languages).
- Upstream defaults kept (from PaddlePaddle/PaddleOCR-VL-1.8 model card):
  - `pipeline_version="v1.8"`, `vl_rec_backend="vllm-server"`,
    `--served-model-name PaddleOCR-VL-1.8-0.9B`.
  - Serve flags: `--trust-remote-code`, `--max-num-batched-tokens 16384`,
    `--no-enable-prefix-caching`, `--mm-processor-cache-gb 0`.
  - `use_layout_deform=False`, `use_chart_recognition=False`, `use_seal_recognition=False`
    (all off by default per the model card CLI; enable with flags).
  - `PADDLE_PDX_MODEL_SOURCE=huggingface` pulls `PP-DocLayoutV4` from Hugging Face Hub (~137 MB).
- Deviations from card:
  - Served on stock `vllm/vllm-openai:v0.34.0` (the card uses `v0.19.0` inside Baidu's Docker image;
    `v0.33+` adds batched PaddleOCR-VL vision encoding, and `v0.31+` requires
    `--trust-request-mm-kwargs` for PaddleOCR's per-request `mm_processor_kwargs`).
  - House serve flags added: `--trust-request-mm-kwargs`, `--limit-mm-per-prompt '{"image": 1}'`,
    `--max-model-len 16384`, and `--gpu-memory-utilization 0.7` (leaves VRAM headroom for GPU
    `PP-DocLayoutV4` on 24 GB GPUs).
  - CUDA 12.9 PaddlePaddle wheel (`3.4.0`) supports Ampere (`a10g`), Ada (`l4`/`l40s`), Hopper
    (`h100`), and Blackwell (`rtx-pro-6000`).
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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

# Disable vLLM's FlashInfer sampler: it JIT-compiles a CUDA kernel needing nvcc, which the
# default uv-script image lacks (engine init then crashes). Greedy OCR doesn't use it; on the
# vllm/vllm-openai image it's a harmless no-op.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/ocr/raw/main/paddleocr-vl-1.8.py"
DEFAULT_MODEL = "PaddlePaddle/PaddleOCR-VL-1.8"
SERVED_MODEL_NAME = "PaddleOCR-VL-1.8-0.9B"
IMAGE = "cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.34.0"
DEFAULT_PADDLE_PYTHON = "/opt/paddle/bin/python"

# Region labels PaddleOCR-VL-1.8.yaml drops from res.markdown by default even though Stage 2
# already OCRs them; --keep-labels removes selected entries from markdown_ignore_labels.
DEFAULT_IGNORED_LABELS = (
    "number",
    "footnote",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "aside_text",
)

_MANAGED_SERVE_FLAGS = {
    "--port": "managed automatically (ephemeral localhost port)",
    "--host": "managed automatically (127.0.0.1)",
    "--served-model-name": f"managed automatically ({SERVED_MODEL_NAME})",
    "--max-model-len": "use --max-model-len instead",
    "--gpu-memory-utilization": "use --gpu-memory-utilization instead",
}

# Runs inside the isolated /opt/paddle venv once per chunk (like minicpm-ocr.py), so a native
# crash or OOM in one chunk degrades only that chunk's rows instead of losing the whole job.
_CHUNK_RUNNER = r"""
import json
import sys
from paddleocr import PaddleOCRVL


def extract_page_result(res, save_blocks: bool):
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


cfg = json.loads(sys.argv[1])
paths = cfg["paths"]
save_blocks = bool(cfg["save_blocks"])
pipeline = PaddleOCRVL(**cfg["pipeline_kwargs"])

results = []
try:
    preds = list(pipeline.predict(paths))
    if len(preds) != len(paths):
        raise RuntimeError(f"Expected {len(paths)} pipeline results, got {len(preds)}")
    for res in preds:
        try:
            md_text, blocks = extract_page_result(res, save_blocks)
            results.append({"ok": True, "markdown": md_text, "blocks": blocks})
        except Exception as parse_exc:
            results.append({"ok": False, "error": f"extract failed: {parse_exc}"})
except Exception as batch_exc:
    if len(paths) == 1:
        results.append({"ok": False, "error": str(batch_exc)})
    else:
        sys.stderr.write(f"[paddle-chunk] Batch failed ({batch_exc}); retrying pages individually\n")
        sys.stderr.flush()
        for p in paths:
            try:
                single = list(pipeline.predict(p))
                if not single:
                    raise RuntimeError("pipeline.predict returned 0 results")
                md_text, blocks = extract_page_result(single[0], save_blocks)
                results.append({"ok": True, "markdown": md_text, "blocks": blocks})
            except Exception as page_exc:
                results.append({"ok": False, "error": str(page_exc)})

with open(cfg["out_json"], "w", encoding="utf-8") as fh:
    json.dump(results, fh, ensure_ascii=False, default=str)
"""


def _image_env() -> dict[str, str]:
    """Environment for spawning the image's own python/vllm without this script's uv venv."""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME")}
    if sys.prefix != sys.base_prefix:
        own_bin = os.path.realpath(os.path.join(sys.prefix, "bin"))
        parts = [
            p
            for p in env.get("PATH", "").split(os.pathsep)
            if p and os.path.realpath(p) != own_bin
        ]
        env["PATH"] = os.pathsep.join(parts)
    return env


def _paddle_env(paddle_python: str) -> dict[str, str]:
    """Environment for running the isolated /opt/paddle chunk subprocess."""
    env = _image_env()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    paddle_bin = os.path.dirname(os.path.abspath(paddle_python))
    paddle_root = os.path.dirname(paddle_bin)
    env["VIRTUAL_ENV"] = paddle_root
    env["PATH"] = os.pathsep.join([paddle_bin, env.get("PATH", "")])
    env.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    env.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    return env


def _image_python(env: dict[str, str]) -> str | None:
    return shutil.which("python3", path=env.get("PATH"))


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _last_nonempty_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _stop_process_group(proc: subprocess.Popen, label: str, term_wait: float = 15.0) -> None:
    """Terminate -> kill -> reap a subprocess running in its own session/process group."""
    pgid = proc.pid
    for sig, wait_s in ((signal.SIGTERM, term_wait), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(pgid, 0)
        except OSError:
            break
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, sig)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except OSError:
                break
            if proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.5)
            else:
                time.sleep(0.2)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)
    if proc.poll() is None:
        logger.warning("%s (pid=%d) did not reap cleanly", label, proc.pid)


def check_runtime(layout_device: str, paddle_python: str) -> None:
    """Fail fast if image vllm/CUDA or /opt/paddle runtime is missing or unusable."""
    env = _image_env()
    vllm_bin = shutil.which("vllm", path=env.get("PATH"))
    py_bin = _image_python(env)
    if not (vllm_bin and py_bin):
        missing = "vllm" if not vllm_bin else "python3"
        logger.error(
            "%s binary not found on PATH. On HF Jobs, use `hf` CLI 1.32+ so the "
            "[tool.hf-jobs] header applies (image = %s), or pass "
            "--image %s --flavor a10g-small --secrets HF_TOKEN.",
            missing,
            IMAGE,
            IMAGE,
        )
        sys.exit(1)

    if not (os.path.isfile(paddle_python) and os.access(paddle_python, os.X_OK)):
        logger.error(
            "Paddle worker python not found at %s. Run inside %s or pass --paddle-python.",
            paddle_python,
            IMAGE,
        )
        sys.exit(1)

    probe = subprocess.run(
        [py_bin, "-c", "import torch; print(torch.cuda.is_available())"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    if probe.returncode != 0 or _last_nonempty_line(probe.stdout) != "True":
        logger.error(
            "CUDA is not available to the image's torch/vllm. This script requires a GPU "
            "(e.g. --flavor a10g-small). %s",
            probe.stderr.strip()[-300:],
        )
        sys.exit(1)

    p_env = _paddle_env(paddle_python)
    if layout_device == "gpu":
        # Execute a real GPU matmul + cv2/paddleocr import so silent CUDA arch mismatches
        # (e.g. cu126 on Blackwell sm_120) or missing libs fail fast before booting vLLM.
        gpu_check = (
            "import cv2, paddle, paddleocr; "
            "assert paddle.device.is_compiled_with_cuda(), 'paddle not compiled with CUDA'; "
            "n = paddle.device.cuda.device_count(); assert n >= 1, 'no CUDA GPU'; "
            "paddle.set_device('gpu:0'); "
            "x = paddle.ones([4, 4], dtype='float32'); "
            "val = float((x @ x).sum().item()); "
            "assert abs(val - 64.0) < 1e-3, f'CUDA kernel sanity failed: got {val}'; "
            "print(f'OK {n} {paddle.__version__} {paddleocr.__version__}')"
        )
        p_probe = subprocess.run(
            [paddle_python, "-c", gpu_check],
            capture_output=True,
            text=True,
            env=p_env,
            timeout=120,
        )
        last = _last_nonempty_line(p_probe.stdout)
        if p_probe.returncode != 0 or not last.startswith("OK "):
            logger.error(
                "PaddlePaddle GPU sanity check failed for --layout-device gpu "
                "(try --layout-device cpu if running on an unsupported GPU arch): %s %s",
                p_probe.stdout.strip()[-200:],
                p_probe.stderr.strip()[-400:],
            )
            sys.exit(1)
        logger.info("CUDA verified for vLLM and Paddle GPU (%s)", last)
    else:
        p_probe = subprocess.run(
            [
                paddle_python,
                "-c",
                "import cv2, paddle, paddleocr; print('OK', paddle.__version__, paddleocr.__version__)",
            ],
            capture_output=True,
            text=True,
            env=p_env,
            timeout=120,
        )
        last = _last_nonempty_line(p_probe.stdout)
        if p_probe.returncode != 0 or not last.startswith("OK "):
            logger.error("Paddle worker import failed: %s", p_probe.stderr.strip()[-400:])
            sys.exit(1)
        logger.info("vLLM CUDA available; layout device=cpu (%s)", last)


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


def has_flag(tokens: list[str], name: str) -> bool:
    """Match CLI flag names whether written with hyphens or underscores (vLLM accepts both)."""
    canonical = name.replace("_", "-")
    return any(t.split("=", 1)[0].replace("_", "-") == canonical for t in tokens)


def to_rgb_pil(value):
    """Decode an image value to an EXIF-upright 8-bit RGB PIL Image safely."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None
    if isinstance(value, Image.Image):
        img = value
    elif isinstance(value, dict) and value.get("bytes"):
        img = Image.open(io.BytesIO(value["bytes"]))
    elif isinstance(value, dict) and value.get("path"):
        img = Image.open(value["path"])
    elif isinstance(value, (bytes, bytearray)):
        img = Image.open(io.BytesIO(value))
    elif isinstance(value, str):
        img = Image.open(value)
    else:
        raise ValueError(f"unsupported image value: {type(value)}")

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
        return Image.alpha_composite(bg, rgba).convert("RGB")

    return img.convert("RGB")


def _image_workers(n_items: int) -> int:
    """Size temp-image staging threads from CPU_CORES (Jobs quota), capped at 8."""
    raw = os.environ.get("CPU_CORES", "")
    try:
        cores = int(float(raw)) if raw else 0
    except ValueError:
        cores = 0
    if cores <= 0:
        cores = os.cpu_count() or 4
    return max(1, min(8, cores, n_items))


def _stage_chunk_images(
    images_view,
    image_column: str,
    decode_feature,
    start: int,
    end: int,
    tmpdir: str,
) -> list[str | None]:
    """Decode a chunk of images and write lossless BMPs in parallel for PaddleOCR.

    Raw cells are read on the main thread (datasets/Arrow tables are not guaranteed
    thread-safe); PIL decode, EXIF/mode normalization, and uncompressed 24-bit RGB BMP
    writes run in threads sized from CPU_CORES. BMP is pixel-identical to PNG when read
    back by OpenCV while avoiding zlib encode/decode overhead.
    """
    if start >= end:
        return []

    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None

    raw_items: list[tuple[int, object | None, Exception | None]] = []
    for idx in range(start, end):
        try:
            raw_items.append((idx, images_view[idx][image_column], None))
        except Exception as exc:
            raw_items.append((idx, None, exc))

    def _decode_and_write(item: tuple[int, object | None, Exception | None]) -> str | None:
        idx, raw_val, read_exc = item
        if read_exc is not None:
            logger.error("Failed to decode image at row %d: %s", idx, read_exc)
            return None
        try:
            if decode_feature is not None and isinstance(raw_val, dict):
                raw_val = decode_feature.decode_example(raw_val)
            img = to_rgb_pil(raw_val)
            try:
                path = os.path.join(tmpdir, f"page_{idx:08d}.bmp")
                img.save(path, format="BMP")
            finally:
                img.close()
            return path
        except Exception as exc:
            logger.error("Failed to decode image at row %d: %s", idx, exc)
            return None

    workers = _image_workers(len(raw_items))
    if workers <= 1:
        return [_decode_and_write(item) for item in raw_items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_decode_and_write, raw_items))


@contextlib.contextmanager
def vllm_server(
    model: str,
    model_revision: str | None,
    max_model_len: int,
    gpu_memory_utilization: float,
    user_serve_args: list[str],
    startup_timeout_s: int = 420,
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
        "--trust-request-mm-kwargs",  # required by vLLM >= 0.31 (#58830) for PaddleOCR's mm_processor_kwargs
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
        _stop_process_group(proc, "vLLM server", term_wait=15.0)


def run_paddle_chunk(
    paddle_python: str,
    pipeline_kwargs: dict,
    paths: list[str],
    out_json: str,
    save_blocks: bool,
    server_proc: subprocess.Popen,
) -> list[dict]:
    """Run one chunk inside /opt/paddle; degrade only this chunk on native crash/OOM."""
    cfg = {
        "paths": paths,
        "out_json": out_json,
        "save_blocks": save_blocks,
        "pipeline_kwargs": pipeline_kwargs,
    }
    proc = subprocess.Popen(
        [paddle_python, "-c", _CHUNK_RUNNER, json.dumps(cfg)],
        start_new_session=True,
        env=_paddle_env(paddle_python),
    )
    try:
        while proc.poll() is None:
            if server_proc.poll() is not None:
                _stop_process_group(proc, "Paddle chunk", term_wait=5.0)
                raise RuntimeError(
                    f"vllm serve crashed mid-chunk (exit {server_proc.returncode}); aborting"
                )
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)
    finally:
        if proc.poll() is None:
            _stop_process_group(proc, "Paddle chunk", term_wait=5.0)

    if server_proc.poll() is not None:
        raise RuntimeError(
            f"vllm serve crashed during chunk (exit {server_proc.returncode}); aborting"
        )

    if proc.returncode != 0 or not os.path.exists(out_json):
        logger.error(
            "Paddle chunk subprocess failed (exit=%s, output_exists=%s); marking %d page(s) as failed",
            proc.returncode,
            os.path.exists(out_json),
            len(paths),
        )
        return [{"ok": False, "error": f"paddle chunk exited with code {proc.returncode}"}] * len(paths)

    with open(out_json, "r", encoding="utf-8") as fh:
        results = json.load(fh)
    if len(results) != len(paths):
        logger.error("Paddle chunk returned %d results for %d pages", len(results), len(paths))
        return [{"ok": False, "error": "result count mismatch"}] * len(paths)
    return results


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
    if args.keep_labels:
        cmd += ["--keep-labels", *dict.fromkeys(args.keep_labels)]
    if args.layout_device != "gpu":
        cmd += ["--layout-device", args.layout_device]
    if args.vl_rec_max_concurrency is not None:
        cmd += ["--vl-rec-max-concurrency", str(args.vl_rec_max_concurrency)]
    if args.batch_size != 64:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.max_model_len != 16384:
        cmd += ["--max-model-len", str(args.max_model_len)]
    if args.gpu_memory_utilization != 0.7:
        cmd += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
    if args.serve_args:
        cmd += [f"--serve-args={args.serve_args}"]
    return cmd


def write_card(
    args: argparse.Namespace,
    num_samples: int,
    n_failed: int,
    elapsed_s: float,
    token: str | None,
    read_revision: str | None = None,
    push_revision: str | None = None,
) -> None:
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
    # If README.md cannot be fetched, skip pushing the card rather than risk deleting Hub YAML.
    try:
        dl_kwargs = {"repo_type": "dataset", "token": token}
        if read_revision:
            dl_kwargs["revision"] = read_revision
        existing_path = hf_hub_download(args.output_dataset, "README.md", **dl_kwargs)
        existing_card = DatasetCard.load(existing_path)
        for key in ("configs", "dataset_info"):
            if existing_card.data.get(key) is not None:
                data[key] = existing_card.data[key]
    except Exception as exc:
        logger.warning(
            "Could not read README.md to preserve Hub metadata (%s); skipping card overwrite",
            exc,
        )
        return

    speed = num_samples / elapsed_s if elapsed_s > 0 else 0.0
    flavor_flag = f" --flavor {shlex.quote(flavor)}" if flavor else ""
    rev_line = f"- **Model revision**: `{args.model_revision}`\n" if args.model_revision else ""
    kept = list(dict.fromkeys(args.keep_labels))
    keep_line = (
        f"- **Kept labels**: {', '.join(f'`{lbl}`' for lbl in kept)}\n" if kept else ""
    )
    fail_note = f", {n_failed:,} failed" if n_failed else ""
    card = DatasetCard(
        f"---\n{data.to_yaml()}\n---\n\n"
        f"# Document Processing using PaddleOCR-VL-1.8 (two-stage pipeline)\n\n"
        f"Structured Markdown extracted from [{args.input_dataset}](https://huggingface.co/datasets/{args.input_dataset}) "
        f"with [`{args.model}`](https://huggingface.co/{args.model}) + "
        f"[`PP-DocLayoutV4`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4).\n\n"
        f"- **Samples**: {num_samples:,} (`{elapsed_s:.1f}s` inference, `{speed:.2f}` pages/s{fail_note})\n"
        f"{rev_line}"
        f"- **Output column**: `{args.output_column}`"
        + (f", `{args.blocks_column}`" if args.save_blocks else "")
        + "\n"
        f"- **Layout deformation rectification**: `{args.use_layout_deform}`\n"
        f"- **Chart / Seal recognition**: `{args.use_chart_recognition}` / `{args.use_seal_recognition}`\n"
        f"{keep_line}\n"
        f"## Reproduction\n\n"
        f"{origin} with the [`paddleocr-vl-1.8.py`]({SCRIPT_URL}) recipe "
        f"from [uv-scripts](https://huggingface.co/uv-scripts). Run it yourself:\n\n"
        f"```bash\nhf jobs uv run{flavor_flag} {SCRIPT_URL} {command}\n```\n"
    )
    push_kwargs = {"token": token}
    if push_revision:
        push_kwargs["revision"] = push_revision
    card.push_to_hub(args.output_dataset, **push_kwargs)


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
        help="Enable PP-DocLayoutV4 geometric deformation rectification (off by default per card CLI; used in card page benchmarks)",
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
        "--keep-labels",
        nargs="+",
        default=[],
        choices=DEFAULT_IGNORED_LABELS,
        help="Region types to keep in Markdown that PaddleOCR-VL-1.8 omits by default "
        "(e.g. --keep-labels footnote aside_text)",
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
        default=64,
        help="Pages handed to each PaddleOCR chunk subprocess (default: 64)",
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
        help='Extra flags appended to `vllm serve` (use --serve-args="..." when value starts with -)',
    )
    ap.add_argument(
        "--paddle-python",
        default=DEFAULT_PADDLE_PYTHON,
        help="Python binary for the isolated PaddleOCR environment (default: %(default)s)",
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

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
    token = args.hf_token or os.environ.get("HF_TOKEN")

    check_runtime(args.layout_device, args.paddle_python)

    from datasets import Image as HFImage
    from datasets import load_dataset
    from PIL import Image as PILImage
    from tqdm.auto import tqdm

    PILImage.MAX_IMAGE_PIXELS = None

    logger.info("Loading dataset: %s (split=%s)", args.input_dataset, args.split)
    load_kwargs: dict = {"split": args.split}
    if args.input_config:
        load_kwargs["name"] = args.input_config
    if args.revision:
        load_kwargs["revision"] = args.revision
    if token:
        load_kwargs["token"] = token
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
    img_feature = images_view.features.get(args.image_column)
    decode_feature = None
    if isinstance(img_feature, HFImage):
        images_view = images_view.cast_column(args.image_column, HFImage(decode=False))
        decode_feature = HFImage(decode=True)

    all_markdown: list[str] = []
    all_blocks: list[str] = []
    n_failed = 0
    elapsed_s = 0.0

    if len(dataset) == 0:
        logger.warning("Input dataset is empty (0 rows); skipping server startup")
    else:
        with vllm_server(
            model=args.model,
            model_revision=args.model_revision,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            user_serve_args=user_serve_args,
        ) as (server_url, server_proc):
            keep_labels = list(dict.fromkeys(args.keep_labels))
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
            if keep_labels:
                keep_set = set(keep_labels)
                pipeline_kwargs["markdown_ignore_labels"] = [
                    lbl for lbl in DEFAULT_IGNORED_LABELS if lbl not in keep_set
                ]
            if args.vl_rec_max_concurrency is not None:
                pipeline_kwargs["vl_rec_max_concurrency"] = args.vl_rec_max_concurrency

            t_infer = time.monotonic()
            total = len(dataset)
            for start in tqdm(range(0, total, args.batch_size), desc="PaddleOCR-VL-1.8 pipeline"):
                if server_proc.poll() is not None:
                    raise RuntimeError(
                        f"vllm serve crashed mid-run with exit code {server_proc.returncode}; aborting"
                    )
                end = min(start + args.batch_size, total)
                with tempfile.TemporaryDirectory(prefix="paddleocr-vl-1.8-") as tmpdir:
                    batch_paths = _stage_chunk_images(
                        images_view,
                        args.image_column,
                        decode_feature,
                        start,
                        end,
                        tmpdir,
                    )

                    valid_pairs = [(i, p) for i, p in enumerate(batch_paths) if p is not None]
                    valid_indices = [i for i, _ in valid_pairs]
                    valid_paths = [p for _, p in valid_pairs]
                    batch_md = ["[OCR ERROR]"] * len(batch_paths)
                    batch_blk = ["[]"] * len(batch_paths)
                    n_failed += len(batch_paths) - len(valid_indices)

                    if valid_paths:
                        out_json = os.path.join(tmpdir, "batch_out.json")
                        results = run_paddle_chunk(
                            args.paddle_python,
                            pipeline_kwargs,
                            valid_paths,
                            out_json,
                            args.save_blocks,
                            server_proc,
                        )
                        for local_idx, item in zip(valid_indices, results, strict=True):
                            if not item.get("ok"):
                                n_failed += 1
                                logger.error(
                                    "Row %d failed: %s", start + local_idx, item.get("error", "unknown")
                                )
                                continue
                            batch_md[local_idx] = item.get("markdown", "")
                            if args.save_blocks:
                                batch_blk[local_idx] = json.dumps(
                                    item.get("blocks") or [], ensure_ascii=False, default=str
                                )

                    all_markdown.extend(batch_md)
                    if args.save_blocks:
                        all_blocks.extend(batch_blk)

            elapsed_s = time.monotonic() - t_infer
            logger.info(
                "Processed %d pages in %.2fs (%.2f pages/s, %d failed)",
                total,
                elapsed_s,
                total / elapsed_s if elapsed_s > 0 else 0.0,
                n_failed,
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
        "keep_labels": list(dict.fromkeys(args.keep_labels)),
        "layout_device": args.layout_device,
        "backend": "paddleocr-vl-vllm-server",
    }
    if args.model_revision:
        inference_entry["model_revision"] = args.model_revision
    if args.save_blocks:
        inference_entry["blocks_column"] = args.blocks_column

    if "inference_info" in dataset.column_names:
        # Column-only update so we never re-decode image columns (which could crash on corrupt rows).
        updated_info: list[str] = []
        for val in dataset["inference_info"]:
            try:
                existing = json.loads(val) if val else []
                if not isinstance(existing, list):
                    existing = []
            except (json.JSONDecodeError, TypeError):
                existing = []
            existing.append(inference_entry)
            updated_info.append(json.dumps(existing))
        dataset = dataset.remove_columns(["inference_info"]).add_column("inference_info", updated_info)
    else:
        dataset = dataset.add_column("inference_info", [json.dumps([inference_entry])] * len(dataset))

    logger.info("Pushing results to %s", args.output_dataset)
    commit_info = None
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
            commit_info = dataset.push_to_hub(args.output_dataset, **push_kwargs)
            break
        except Exception as exc:
            logger.error("Upload attempt %d/3 failed: %s", attempt, exc)
            if attempt == 3:
                sys.exit(1)
            time.sleep(30 * (2 ** (attempt - 1)))

    pr_revision = getattr(commit_info, "pr_revision", None) if args.create_pr else None
    read_revision = pr_revision or getattr(commit_info, "oid", None)
    write_card(
        args,
        len(dataset),
        n_failed,
        elapsed_s,
        token,
        read_revision=read_revision,
        push_revision=pr_revision,
    )

    if args.verbose:
        for pkg in ("datasets", "huggingface-hub", "pillow"):
            try:
                logger.info("  outer %s==%s", pkg, importlib.metadata.version(pkg))
            except importlib.metadata.PackageNotFoundError:
                logger.info("  outer %s: not installed", pkg)
        p_ver = subprocess.run(
            [
                args.paddle_python,
                "-c",
                "import importlib.metadata as m; "
                "parts = [];\n"
                "for k in ('paddlepaddle-gpu', 'paddlepaddle', 'paddleocr', 'paddlex', 'opencv-contrib-python-headless'):\n"
                "    try: parts.append(f'{k}=={m.version(k)}')\n"
                "    except m.PackageNotFoundError: pass\n"
                "print(', '.join(parts))",
            ],
            capture_output=True,
            text=True,
            env=_paddle_env(args.paddle_python),
            timeout=30,
        )
        if p_ver.returncode == 0 and p_ver.stdout.strip():
            logger.info("  paddle venv: %s", _last_nonempty_line(p_ver.stdout))

    logger.info("Done: https://huggingface.co/datasets/%s", args.output_dataset)


if __name__ == "__main__":
    main()

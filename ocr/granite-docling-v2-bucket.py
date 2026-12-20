# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate==0.3.7",
#     "bucketbag @ https://github.com/davanstrien/bucketbag/archive/refs/tags/v0.3.1.tar.gz",
#     "docling-core>=2.100.0",
#     "pypdfium2",
#     "pillow>=10",
#     "imagecodecs",
#     "httpx",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/vllm:v0.35.0"
# flavor = "a10g-small"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
OCR images and PDFs from an HF Bucket or directory using Granite Docling V2 via vLLM serve.

Bucket/PDF sibling of `granite-docling-v2-saturate.py`: same model, prompts, MTP speculative
decoding and `docling-core` DocLang conversion, driven through `saturate.Engine` (`vllm serve`)
with a bounded async page-flattening queue so PDF rendering (`pypdfium2` at 144 DPI), GPU
continuous batching and `docling-core` export all overlap.

INPUT and OUTPUT are each either:
  - an `hf://buckets/<ns>/<bucket>[/<prefix>]` URL: read in prefetched batches via bucketbag
    (no mount needed for large buckets) and uploaded in batched calls.
  - a directory: a local folder, or a bucket mounted with `-v`.

Input:                          Output (default --formats md):
  /input/page1.jp2        ->      /output/page1.md
  /input/report.pdf       ->      /output/report/page_001.md
  (3 pages)                       /output/report/page_002.md
                                  /output/report/page_003.md
                                  /output/report/.complete.md
  /input/sub/photo.jpg    ->      /output/sub/photo.md

Pass `--formats md json` (or `html`, `doclang`, `all`) to write sidecars with full
DoclingDocument structure and bounding boxes next to each `.md` at no extra GPU cost.

Pages that already have all requested outputs are skipped, so re-running resumes a stopped
run. A page that fails writes nothing and is retried on the next run. A PDF gets a
per-format `.complete.<fmt>` marker once every page has been written for that format.

Examples:

  # Bucket to bucket on HF Jobs (image providing vllm serve, flavor, timeout and HF_TOKEN
  # come from the [tool.hf-jobs] header; needs hf CLI 1.32+):
  hf jobs uv run \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-bucket.py \\
      hf://buckets/uv-scripts/ocr-demo/demo \\
      hf://buckets/your-username/ocr-output/granite-docling

  # Mounted volumes (local scans or buckets via -v):
  hf jobs uv run \\
      -v hf://buckets/uv-scripts/ocr-demo/demo:/input:ro \\
      -v hf://buckets/your-username/ocr-output/granite-docling:/output \\
      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-bucket.py \\
      /input /output --formats md json

  # Local GPU (vLLM comes from the image on Jobs, so pass it with --with locally):
  uv run --with vllm==0.35.0 granite-docling-v2-bucket.py ./scans ./output --formats md json

Model: ibm-granite/granite-docling-v2-2b (2.5B; 2.7B with MTP heads; Apache-2.0).
Upstream defaults kept from the model card: 144 DPI PDF rendering with `pypdfium2`,
`<doclang>` prompt, greedy decoding (`temperature=0.0`), `max_tokens=16384`,
`skip_special_tokens=False`, `--model-impl transformers`, and 3-token MTP speculative
decoding (`--no-mtp` disables it). Runs on the `cr.hf.co/uv-scripts/vllm:v0.35.0` image (a
preserved-digest mirror of `vllm/vllm-openai:v0.35.0`; stable vLLM 0.35.0 ships Granite
Docling V2 + MTP); the script's uv env only installs `saturate`, `docling-core` and the
page-rendering/IO packages.

The SERVING dict below is the per-model tuning prior. Agents can `ast.literal_eval` it
without running the script; the script itself consumes it.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import html
import importlib.metadata
import io
import json
import logging
import multiprocessing
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("granite-docling-v2-bucket")

# Disable vLLM's FlashInfer sampler: it JIT-compiles a CUDA kernel needing nvcc, which hosts
# without a matching nvcc lack (engine init then crashes). On the engine image it is a harmless
# no-op. Must be set before saturate spawns `vllm serve`.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

DEFAULT_MODEL = "ibm-granite/granite-docling-v2-2b"
VALID_TASKS = ("ocr", "table", "formula", "picture", "code", "layout", "detailed")
ALL_FORMATS = ("md", "json", "html", "doclang")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp", ".jp2", ".j2k"}
JP2_EXTENSIONS = {".jp2", ".j2k"}
BUCKET_SCHEME = "hf://buckets/"

# Serving starting values for ibm-granite/granite-docling-v2-2b. Per-value provenance:
# - context 32768, serve_args, mtp_args, temperature 0.0, max_tokens 16384,
#   skip_special_tokens False, pdf_dpi 144: ibm-granite/granite-docling-v2-2b README, verbatim.
# - pages_per_gib / api_servers: house sizing (see lighton-ocr3-saturate.py and SERVING.md).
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
    "pages_per_gib": 6,
    "api_servers": 4,
    "api_servers_min_cores": 12,
    "max_tokens": 16384,
    "temperature": 0.0,
    "skip_special_tokens": False,
    "pdf_dpi": 144,
    "longest_edge": 2048,
}


@dataclass
class PageTask:
    rel: str
    path: Path
    is_pdf: bool
    page_num: int | None  # 1-based for PDFs, None for standalone images
    out_stem: str  # relative output path without extension (e.g. "report/page_001" or "page1")


@dataclass
class RenderedPage:
    task: PageTask
    png_b64: str


def check_cuda_availability() -> None:
    """Exit clearly when no CUDA GPU is visible (torch lives in the engine image, not this uv env)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        logger.error("CUDA is disabled via CUDA_VISIBLE_DEVICES=%r. This script requires a GPU.", visible)
        sys.exit(1)
    nvidia_smi = shutil.which("nvidia-smi")
    result = subprocess.run([nvidia_smi, "-L"], capture_output=True, text=True, check=False) if nvidia_smi else None
    if result is None or result.returncode != 0 or not result.stdout.strip():
        logger.error("CUDA is not available (no GPU detected by `nvidia-smi`). This script requires a GPU.")
        sys.exit(1)
    logger.info("CUDA available. GPUs:\n%s", result.stdout.strip())


def build_prompt(tasks: list[str] | None) -> str:
    if not tasks:
        return "<doclang>"
    formatted = ", ".join(f"<{t}>" for t in tasks)
    return f"<doclang> [{formatted}]"


def container_cpus() -> int:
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


def window_cap() -> int:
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
        return 64
    return max(8, min(128, int((limit_gib - 10) * SERVING["pages_per_gib"])))


def flag_value(tokens: list[str], name: str) -> str | None:
    value = None
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            value = tokens[index + 1]
        elif token.startswith(name + "="):
            value = token.split("=", 1)[1]
    return value


def is_bucket(location: str) -> bool:
    return location.startswith(BUCKET_SCHEME)


def as_bucket_dir(url: str) -> tuple[str, str]:
    parts = url[len(BUCKET_SCHEME):].strip("/").split("/", 2)
    if len(parts) < 2:
        raise ValueError(f"Not a bucket URL: {url} (expected hf://buckets/<ns>/<bucket>[/<prefix>])")
    prefix = parts[2] + "/" if len(parts) == 3 else ""
    return BUCKET_SCHEME + "/".join(parts[:2]), prefix


def is_input_file(rel: str) -> bool:
    ext = Path(rel).suffix.lower()
    return ext in IMAGE_EXTENSIONS or ext == ".pdf"


def list_inputs(source: str, include: str | None, limit: int | None) -> list[str]:
    rels: list[str] = []
    if is_bucket(source):
        from bucketbag import iter_keys

        url, prefix = as_bucket_dir(source)
        keys = iter_keys(url, prefix=prefix, include=f"{prefix}{include}" if include else None)
        candidates = (k[len(prefix):] for k in keys)
    else:
        root = Path(source)
        paths = root.rglob(include or "*")
        candidates = (str(p.relative_to(root)) for p in (paths if limit else sorted(paths)) if p.is_file())
    for rel in candidates:
        if is_input_file(rel):
            rels.append(rel)
            if limit is not None and len(rels) >= limit:
                break
    return rels


def list_outputs(dest: str) -> set[str]:
    if is_bucket(dest):
        from bucketbag import iter_keys

        url, prefix = as_bucket_dir(dest)
        return {k[len(prefix):] for k in iter_keys(url, prefix=prefix)}
    root = Path(dest)
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} if root.is_dir() else set()


def page_stem(rel: str, page_num: int | None = None) -> str:
    stem = str(Path(rel).with_suffix(""))
    return f"{stem}/page_{page_num:03d}" if page_num is not None else stem


def marker_rel(rel: str, fmt: str) -> str:
    return f"{Path(rel).with_suffix('')}/.complete.{fmt}"


def marker_pairs(rels: list[str], formats: set[str]) -> list[tuple[str, str]]:
    return [(marker_rel(rel, fmt), "ok\n") for rel in rels for fmt in sorted(formats)]


def page_done(stem: str, existing: set[str], formats: set[str]) -> bool:
    return all(f"{stem}.{fmt}" in existing for fmt in formats)


def pdf_done(rel: str, existing: set[str], formats: set[str]) -> bool:
    return all(marker_rel(rel, fmt) in existing for fmt in formats)


def file_done(rel: str, existing: set[str], formats: set[str]) -> bool:
    if rel.lower().endswith(".pdf"):
        return pdf_done(rel, existing, formats)
    return page_done(page_stem(rel), existing, formats)


def output_collisions(rels: list[str]) -> list[str]:
    owners: dict[str, list[str]] = {}
    for rel in rels:
        key = str(Path(rel).with_suffix("")) + "/" if rel.lower().endswith(".pdf") else page_stem(rel)
        owners.setdefault(key, []).append(rel)
    clashes = [group for group in owners.values() if len(group) > 1]
    folders = {key for key in owners if key.endswith("/")}
    for key, group in owners.items():
        if not key.endswith("/") and any(key.startswith(folder) for folder in folders):
            clashes.append(group + owners[next(f for f in folders if key.startswith(f))])
    return [" + ".join(group) for group in clashes]


def iter_local_batches(source: str, rels: list[str], n: int):
    if not is_bucket(source):
        for i in range(0, len(rels), n):
            yield [(rel, Path(source) / rel) for rel in rels[i : i + n]]
        return
    from bucketbag import batched_files

    url, prefix = as_bucket_dir(source)
    keys = [prefix + rel for rel in rels]
    for batch in batched_files(url, keys=keys, n=n, prefetch=2):
        yield [(it.key[len(prefix):], it.path) for it in batch]


def write_outputs(dest: str, pairs: list[tuple[str, str]]) -> None:
    if not pairs:
        return
    if is_bucket(dest):
        from bucketbag import put_files

        url, prefix = as_bucket_dir(dest)
        put_files([(prefix + rel, content) for rel, content in pairs], url)
        return
    for rel, content in pairs:
        path = Path(dest) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)


def write_outputs_with_retry(dest: str, pairs: list[tuple[str, str]], attempts: int = 3) -> None:
    if not pairs:
        return
    for attempt in range(attempts):
        try:
            write_outputs(dest, pairs)
            return
        except Exception:
            if attempt + 1 >= attempts:
                raise
            time.sleep(1.0 * (2**attempt))


def render_page_worker(path_str: str, is_pdf: bool, page_num: int | None, dpi: int, longest_edge: int = 0) -> str:
    """Runs in spawned ProcessPoolExecutor: renders one PDF page or opens an image as base64 PNG."""
    from PIL import Image

    if is_pdf:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path_str)
        try:
            page = pdf[(page_num or 1) - 1]
            bitmap = page.render(scale=dpi / 72.0)
            img = bitmap.to_pil().convert("RGB")
            bitmap.close()
            page.close()
        finally:
            pdf.close()
    else:
        path = Path(path_str)
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
        except Exception:
            if path.suffix.lower() not in JP2_EXTENSIONS:
                raise
            import imagecodecs

            img = Image.fromarray(imagecodecs.imread(str(path))).convert("RGB")

    if longest_edge and max(img.size) > longest_edge:
        img.thumbnail((longest_edge, longest_edge), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def convert_page_outputs(
    stem: str,
    raw_doclang: str,
    formats: set[str],
) -> tuple[list[tuple[str, str]], bool]:
    """Convert one page's DocLang via docling-core -> ([(rel_path, text), ...], had_parse_error)."""
    pairs: list[tuple[str, str]] = []
    parse_error = False
    doc = None

    if formats & {"md", "json", "html"}:
        from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer

        try:
            doc = DocLangDocDeserializer().deserialize_str(raw_doclang)
        except Exception as exc:
            parse_error = True
            logger.warning("DocLang parse error on %s: %s", stem, exc)

    if "md" in formats:
        text = doc.export_to_markdown() if doc is not None else f"<!-- doclang parse error -->\n{raw_doclang}"
        pairs.append((f"{stem}.md", text))
    if "html" in formats:
        text = (
            doc.export_to_html()
            if doc is not None
            else f"<!-- doclang parse error -->\n<pre>{html.escape(raw_doclang)}</pre>"
        )
        pairs.append((f"{stem}.html", text))
    if "json" in formats:
        payload = doc.export_to_dict() if doc is not None else {"parse_error": True, "raw": raw_doclang}
        pairs.append((f"{stem}.json", json.dumps(payload, ensure_ascii=False)))
    if "doclang" in formats:
        pairs.append((f"{stem}.doclang", raw_doclang))

    return pairs, parse_error


async def process_file_batch(
    batch: list[tuple[str, Path]],
    existing: set[str],
    dest: str,
    endpoint: str,
    model: str,
    prompt: str,
    formats: set[str],
    pdf_dpi: int,
    longest_edge: int,
    max_tokens: int,
    concurrency: int,
    render_workers: int,
    upload_batch_size: int,
    pool: ProcessPoolExecutor,
    client: httpx.AsyncClient,
) -> dict[str, int]:
    """Flatten all remaining pages across `batch`, saturate vLLM serve, and flush outputs."""
    tasks: list[PageTask] = []
    pdf_remaining: dict[str, int] = {}
    pdf_failed: set[str] = set()
    marker_only_pdfs: list[str] = []
    open_errors = 0

    for rel, path in batch:
        if rel.lower().endswith(".pdf"):
            import pypdfium2 as pdfium

            try:
                pdf = pdfium.PdfDocument(str(path))
                num_pages = len(pdf)
                pdf.close()
            except Exception as exc:
                logger.error("Failed to open PDF %s: %s", rel, exc)
                open_errors += 1
                pdf_failed.add(rel)
                continue
            todo_pages = [
                n for n in range(1, num_pages + 1) if not page_done(page_stem(rel, n), existing, formats)
            ]
            if not todo_pages:
                marker_only_pdfs.append(rel)
                continue
            pdf_remaining[rel] = len(todo_pages)
            for n in todo_pages:
                tasks.append(PageTask(rel=rel, path=path, is_pdf=True, page_num=n, out_stem=page_stem(rel, n)))
        else:
            stem = page_stem(rel)
            if page_done(stem, existing, formats):
                continue
            tasks.append(PageTask(rel=rel, path=path, is_pdf=False, page_num=None, out_stem=stem))

    if marker_only_pdfs:
        await asyncio.to_thread(write_outputs_with_retry, dest, marker_pairs(marker_only_pdfs, formats))

    if not tasks:
        return {"pages_ok": 0, "pages_failed": 0, "parse_errors": 0, "open_errors": open_errors, "completion_tokens": 0}

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[RenderedPage | None] = asyncio.Queue(maxsize=concurrency * 2)
    write_buffer: list[tuple[str, str]] = []
    completed_pdfs: list[str] = []
    write_lock = asyncio.Lock()
    upload_lock = asyncio.Lock()

    counts = {
        "pages_ok": 0,
        "pages_failed": 0,
        "parse_errors": 0,
        "open_errors": open_errors,
        "completion_tokens": 0,
    }

    async def flush_writes(force: bool = False) -> None:
        # Serialize uploads so a PDF's .complete.<fmt> marker can never be written before
        # an earlier batch of that PDF's page outputs finishes uploading. Non-forced callers
        # skip when an upload is already active so workers keep feeding vLLM.
        if not force and upload_lock.locked():
            return
        async with upload_lock:
            async with write_lock:
                if not force and len(write_buffer) < upload_batch_size:
                    return
                pairs = list(write_buffer)
                write_buffer.clear()
                markers = list(completed_pdfs)
                completed_pdfs.clear()
            if pairs:
                try:
                    await asyncio.to_thread(write_outputs_with_retry, dest, pairs)
                except Exception:
                    async with write_lock:
                        write_buffer[:0] = pairs
                        completed_pdfs[:0] = markers
                    raise
            if markers:
                try:
                    await asyncio.to_thread(write_outputs_with_retry, dest, marker_pairs(markers, formats))
                except Exception:
                    async with write_lock:
                        completed_pdfs[:0] = markers
                    raise

    async def producer() -> None:
        pending: set[asyncio.Task[Any]] = set()
        max_pending = render_workers * 2

        async def drain_one() -> None:
            nonlocal pending
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for fut in done:
                task_item, b64_or_err = fut.result()
                if isinstance(b64_or_err, Exception):
                    logger.error("Render failed for %s: %s", task_item.out_stem, b64_or_err)
                    counts["pages_failed"] += 1
                    if task_item.is_pdf:
                        pdf_failed.add(task_item.rel)
                else:
                    await queue.put(RenderedPage(task=task_item, png_b64=b64_or_err))

        for t in tasks:
            while len(pending) >= max_pending:
                await drain_one()

            async def _render(item: PageTask = t) -> tuple[PageTask, Any]:
                try:
                    b64 = await loop.run_in_executor(
                        pool, render_page_worker, str(item.path), item.is_pdf, item.page_num, pdf_dpi, longest_edge
                    )
                    return item, b64
                except Exception as exc:
                    return item, exc

            pending.add(asyncio.create_task(_render()))

        while pending:
            await drain_one()

        for _ in range(concurrency):
            await queue.put(None)

    async def infer_one(item: RenderedPage) -> tuple[str, int]:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{item.png_b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": SERVING["temperature"],
            "max_tokens": max_tokens,
            "skip_special_tokens": SERVING["skip_special_tokens"],
        }
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = await client.post(f"{endpoint}/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"].get("content") or ""
                usage = data.get("usage") or {}
                return content, int(usage.get("completion_tokens") or 0)
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"vLLM request failed after 3 attempts: {last_err}")

    async def worker() -> None:
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                return
            try:
                try:
                    raw, c_tok = await infer_one(item)
                    pairs, had_parse_err = await asyncio.to_thread(
                        convert_page_outputs, item.task.out_stem, raw, formats
                    )
                except Exception as exc:
                    logger.error("Inference failed for %s: %s", item.task.out_stem, exc)
                    counts["pages_failed"] += 1
                    if item.task.is_pdf:
                        pdf_failed.add(item.task.rel)
                    continue
                counts["pages_ok"] += 1
                counts["completion_tokens"] += c_tok
                if had_parse_err:
                    counts["parse_errors"] += 1
                async with write_lock:
                    write_buffer.extend(pairs)
                    if item.task.is_pdf:
                        pdf_remaining[item.task.rel] -= 1
                        if pdf_remaining[item.task.rel] == 0 and item.task.rel not in pdf_failed:
                            completed_pdfs.append(item.task.rel)
                try:
                    await flush_writes(force=False)
                except Exception as exc:
                    # Failed pairs/markers were restored to the buffer; the next flush or final
                    # force=True flush will retry (and fail the batch if uploads remain broken).
                    logger.warning("Batch upload failed (will retry): %s", exc)
            finally:
                queue.task_done()

    prod = asyncio.create_task(producer())
    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await prod
        await asyncio.gather(*workers)
    except BaseException:
        prod.cancel()
        for w in workers:
            w.cancel()
        await asyncio.gather(prod, *workers, return_exceptions=True)
        raise
    await flush_writes(force=True)
    return counts


async def run_async(args: argparse.Namespace) -> None:
    check_cuda_availability()

    if not is_bucket(args.input) and not Path(args.input).is_dir():
        logger.error("Input directory does not exist: %s", args.input)
        sys.exit(1)
    if not is_bucket(args.output):
        Path(args.output).mkdir(parents=True, exist_ok=True)

    formats = set(ALL_FORMATS) if "all" in args.formats else set(args.formats)
    prompt = build_prompt(args.tasks)

    start_time = time.time()
    logger.info("Listing inputs from %s...", args.input)
    rels = list_inputs(args.input, args.include, args.max_samples)
    if not rels:
        logger.error("No image or PDF files found in %s", args.input)
        sys.exit(1)

    clashes = output_collisions(rels)
    if clashes:
        logger.error("Output path collisions: %s", "; ".join(clashes[:10]))
        sys.exit(1)

    existing = set() if args.overwrite else list_outputs(args.output)
    todo = [r for r in rels if not file_done(r, existing, formats)]
    skipped = len(rels) - len(todo)
    logger.info("Found %d input file(s): %d to process, %d already done", len(rels), len(todo), skipped)
    if not todo:
        return

    cores = container_cpus()
    cap = window_cap()
    concurrency = args.concurrency if args.concurrency is not None else min(64, cap)
    render_workers = args.render_workers if args.render_workers is not None else max(1, min(4, cores))
    user_serve_args = shlex.split(args.serve_args) if args.serve_args else []

    extra = [
        "--max-model-len",
        str(SERVING["context"]),
        *SERVING["serve_args"],
        *([] if args.no_mtp else SERVING["mtp_args"]),
        *user_serve_args,
    ]
    if cores >= SERVING["api_servers_min_cores"] and flag_value(extra, "--api-server-count") is None:
        extra += ["--api-server-count", str(SERVING["api_servers"])]
        logger.info("Server: --api-server-count %d (%d CPU cores)", SERVING["api_servers"], cores)

    logger.info(
        "Model: %s | Prompt: %s | Formats: %s | DPI: %d | Concurrency: %d | Render workers: %d",
        args.model,
        prompt,
        sorted(formats),
        args.pdf_dpi,
        concurrency,
        render_workers,
    )

    import httpx
    from saturate import Engine

    totals = {"pages_ok": 0, "pages_failed": 0, "parse_errors": 0, "open_errors": 0, "completion_tokens": 0}
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 16)
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=60.0)
    mp_ctx = multiprocessing.get_context("spawn")

    with Engine(args.model, engine="vllm", extra_args=extra) as endpoint:
        t_infer = time.time()
        with ProcessPoolExecutor(max_workers=render_workers, mp_context=mp_ctx) as pool:
            async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
                total_batches = (len(todo) + args.file_batch_size - 1) // args.file_batch_size
                for batch_idx, batch in enumerate(iter_local_batches(args.input, todo, args.file_batch_size), 1):
                    logger.info("File batch %d/%d (%d file(s))", batch_idx, total_batches, len(batch))
                    res = await process_file_batch(
                        batch=batch,
                        existing=existing,
                        dest=args.output,
                        endpoint=endpoint,
                        model=args.model,
                        prompt=prompt,
                        formats=formats,
                        pdf_dpi=args.pdf_dpi,
                        longest_edge=args.longest_edge,
                        max_tokens=args.max_tokens,
                        concurrency=concurrency,
                        render_workers=render_workers,
                        upload_batch_size=args.upload_batch_size,
                        pool=pool,
                        client=client,
                    )
                    for k, v in res.items():
                        totals[k] = totals.get(k, 0) + v
        infer_elapsed = time.time() - t_infer

    elapsed = time.time() - start_time
    logger.info("=" * 50)
    logger.info(
        "Done! Wrote %d page(s) in %.1fs inference (%.1fs total incl. boot)",
        totals["pages_ok"],
        infer_elapsed,
        elapsed,
    )
    logger.info("  Output:       %s", args.output)
    logger.info("  Skipped:      %d file(s)", skipped)
    logger.info(
        "  Errors:       %d page(s), %d open error(s), %d parse warning(s)",
        totals["pages_failed"],
        totals["open_errors"],
        totals["parse_errors"],
    )
    if totals["pages_ok"] > 0 and infer_elapsed > 0:
        logger.info(
            "  Speed:        %.2f pages/s (%.0f out_tok/s)",
            totals["pages_ok"] / infer_elapsed,
            totals["completion_tokens"] / infer_elapsed,
        )

    if args.verbose:
        logger.info("--- Package versions (uv env) ---")
        for pkg in ["saturate", "docling-core", "pillow", "pypdfium2", "bucketbag", "httpx"]:
            try:
                logger.info("  %s==%s", pkg, importlib.metadata.version(pkg))
            except importlib.metadata.PackageNotFoundError:
                logger.info("  %s: not installed", pkg)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="OCR images/PDFs from an HF Bucket or directory using Granite Docling V2 via vLLM serve.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("input", help="Input directory or hf://buckets/<ns>/<bucket>[/<prefix>] URL")
    ap.add_argument("output", help="Output directory or hf://buckets/<ns>/<bucket>[/<prefix>] URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model repo id (default: %(default)s)")
    ap.add_argument(
        "--tasks",
        nargs="+",
        choices=VALID_TASKS,
        default=None,
        help="Optional selective DocLang tasks (e.g. --tasks detailed, or --tasks table formula)",
    )
    ap.add_argument(
        "--formats",
        nargs="+",
        choices=[*ALL_FORMATS, "all"],
        default=["md"],
        help="Output formats to write per page (default: md; e.g. --formats md json or --formats all)",
    )
    ap.add_argument(
        "--pdf-dpi",
        type=int,
        default=SERVING["pdf_dpi"],
        help="DPI for PDF page rendering via pypdfium2 (default: %(default)s, per model card)",
    )
    ap.add_argument(
        "--longest-edge",
        type=int,
        default=SERVING["longest_edge"],
        help="Downscale pages wider/taller than N px (never upscales; 0 disables resize; default: %(default)s)",
    )
    ap.add_argument(
        "--include",
        default=None,
        help="Optional glob filter for input files (e.g. '*.pdf' or '*.jp2')",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit number of input files to process (files, not PDF pages; stops scanning early)",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo files even if their outputs already exist",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=SERVING["max_tokens"],
        help="Output token cap per page (default: %(default)s)",
    )
    ap.add_argument(
        "--no-mtp",
        action="store_true",
        help="Disable built-in 3-token MTP speculative decoding",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Max concurrent pages in flight to vLLM serve (default: auto, up to 64 within host memory)",
    )
    ap.add_argument(
        "--render-workers",
        type=int,
        default=None,
        help="Worker processes for PDF rendering and PNG encoding (default: up to 4)",
    )
    ap.add_argument(
        "--file-batch-size",
        type=int,
        default=32,
        help="Input files prefetched per bucketbag batch (default: %(default)s)",
    )
    ap.add_argument(
        "--upload-batch-size",
        type=int,
        default=32,
        help="Output files buffered before flushing a batch upload (default: %(default)s)",
    )
    ap.add_argument(
        "--serve-args",
        default="",
        help="Extra flags appended to `vllm serve` (shell-split)",
    )
    ap.add_argument("--verbose", action="store_true", help="Log resolved package versions")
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
    if args.max_samples is not None and args.max_samples < 1:
        ap.error("--max-samples must be 1 or more")
    if args.pdf_dpi < 1:
        ap.error("--pdf-dpi must be 1 or more")
    if args.longest_edge < 0:
        ap.error("--longest-edge must be 0 (no resize) or a positive integer")
    if args.concurrency is not None and args.concurrency < 1:
        ap.error("--concurrency must be 1 or more")
    if args.render_workers is not None and args.render_workers < 1:
        ap.error("--render-workers must be 1 or more")
    if args.file_batch_size < 1:
        ap.error("--file-batch-size must be 1 or more")
    if args.upload_batch_size < 1:
        ap.error("--upload-batch-size must be 1 or more")

    asyncio.run(run_async(args))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("=" * 60)
        print("Granite Docling V2 Bucket Script")
        print("=" * 60)
        print("\nOCR images/PDFs from an HF Bucket or directory -> markdown (+ optional JSON/HTML/DocLang).")
        print("Re-running resumes.\n")
        print("Usage:")
        print("  granite-docling-v2-bucket.py INPUT OUTPUT   (hf://buckets/... URLs or directories)\n")
        print("HF Jobs (flavor, env guards, timeout + secrets from [tool.hf-jobs] header; hf CLI 1.32+):")
        print("  hf jobs uv run \\")
        print("      https://huggingface.co/datasets/uv-scripts/ocr/raw/main/granite-docling-v2-bucket.py \\")
        print("      hf://buckets/uv-scripts/ocr-demo/demo hf://buckets/your-username/ocr-output/granite-docling\n")
        print("For full help: uv run granite-docling-v2-bucket.py --help")
        sys.exit(0)
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate[hf]==0.3.7",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2"
# flavor = "a10g-small"
# timeout = "2h"
# secrets = ["HF_TOKEN"]
# env = { UV_SCRIPTS_COMPILE_CACHE = "hf://buckets/uv-scripts/compile-cache" }
#
# [tool.uv-scripts]
# maintenance = "active"
# ///
"""
Transcribe audio files at high throughput with Cohere Transcribe 2.0 on vLLM, via saturate.

Batch companion to `cohere-transcribe-2.py`: serves the Cohere Transcribe 2.0
vLLM checkpoint inside the Job on `/v1/audio/transcriptions` and drives
concurrent requests with `saturate`.

What this buys over the transformers recipe:
  - Continuous batching across many recordings at once (server-side long-audio
    chunking up to ~1 hour per file).
  - Crash-safe, resumable Parquet output: re-running skips files already done
    (by relative path), and failed files are recorded as `{id, error}` rows
    re-admittable with `--retry-errors`. Successful retries append a new row
    alongside the prior error row in Parquet, so filter `error is None` (or
    deduplicate by `id`) when reading. Keep `--timestamps` and `--root`
    consistent across runs into the same output so Parquet schemas and row IDs
    stay uniform.
  - Optional 80 ms word-level timestamps (`--timestamps`) written directly as a
    nested `words` column in the Parquet output.
  - Supports both `CohereLabs/cohere-transcribe-2.0-vllm` (2B, default) and
    `CohereLabs/cohere-transcribe-2.0-nano-vllm` (450M, `--model nano`).

Trade-offs vs `cohere-transcribe-2.py`:
  - Uses the ~10.5 GB `cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2`
    mirror of `vllm/vllm-openai:cohere-asr-v2` (~1.5–2 min cold pull on
    `a10g-small` + ~70 s server boot; see `images/cohere-transcribe-2-vllm/`),
    so it shines on larger batches.
  - Word timestamps come from the 80 ms CTC head (use `cohere-transcribe-2.py`
    if you need 10 ms boundary precision or standalone forced alignment).
  - Each in-flight file is held in memory (`--concurrency` + `--prefetch`):
    lower both when transcribing large uncompressed WAV files.

Run on HF Jobs (image, flavor and HF_TOKEN secret come from [tool.hf-jobs];
needs `hf` CLI 1.32+):

  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2-saturate.py \\
      "hf://buckets/uv-scripts/transcription-demo/**/*.mp3" your-username/cohere-transcripts

The output dataset holds `data/part-*.parquet` with rows
`{id, error, text, language, transcript_mode, duration_s, model}` (plus `words`
when `--timestamps` is set), where `id` is the file path relative to the input
glob's folder (or `--root`; pass the same `--root` across runs if you widen a
glob or merge multiple folders into one output). Read it with
`datasets.load_dataset(output, data_dir="data")`.

With `--endpoint https://<job_id>--8000.hf.jobs/v1` the script uses an existing
vLLM server instead of starting one (detects its served model name and checkpoint
from `/v1/models`), sends HF_TOKEN as Bearer only to `*.hf.jobs` hosts, and needs
no GPU.

Models (Apache 2.0, ungated):
  - CohereLabs/cohere-transcribe-2.0-vllm (2.15B, default)
  - CohereLabs/cohere-transcribe-2.0-nano-vllm (456M)
  - 14 languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh

The SERVING dict below is the per-model tuning prior consumed directly by the
script so agents can `ast.literal_eval` it without drift.
"""

import argparse
import contextlib
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2-saturate.py"

MODEL = "CohereLabs/cohere-transcribe-2.0-vllm"
MODEL_ALIASES = {
    "2b": "CohereLabs/cohere-transcribe-2.0-vllm",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano-vllm",
    "coherelabs/cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0-vllm",
    "coherelabs/cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano-vllm",
}

# Serving starting values for Cohere Transcribe 2.0 on cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2
# (mirror of vllm/vllm-openai:cohere-asr-v2).
# Provenance:
# - env: verbatim from the CohereLabs/cohere-transcribe-2.0-vllm model card
#   (VLLM_USE_V2_MODEL_RUNNER=1 + long-audio decode limits up to 4000 s).
# - serve_args: --trust-remote-code is required by the -vllm layout. High-concurrency
#   H100 kernel/cudagraph overrides from the card are omitted so the same command
#   boots quickly (~70 s) on 24 GB cards (A10G/L4) as well as larger GPUs.
SERVING: dict[str, Any] = {
    "model": "CohereLabs/cohere-transcribe-2.0-vllm",
    "served_name": "cohere",
    "image": "cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2",
    "serve_args": ["--trust-remote-code"],
    "env": {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_MAX_AUDIO_PREPROCESS_WORKERS": "3",
        "VLLM_MAX_AUDIO_DECODE_DURATION_S": "4000",
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "700",
        "VLLM_MAX_AUDIO_DECODE_BYTES": "536870912",
    },
    "route": "/audio/transcriptions",
}

SUPPORTED_LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)

TRANSCRIPT_MODES = ("verbatim", "clean")

MIME = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".wma": "audio/x-ms-wma",
}


def resolve_model(model_arg: str) -> str:
    return MODEL_ALIASES.get(model_arg.lower(), model_arg)


def derive_glob_root(pattern: str) -> str | None:
    """Return the static directory prefix before any glob wildcard, keeping the URI scheme intact.

    bucket_rows(root=...) requires root to be on the same filesystem/scheme as pattern.
    """
    m = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)(.*)$", pattern)
    scheme, rest = (m.group(1), m.group(2)) if m else ("", pattern)

    wildcard_positions = [i for i, c in enumerate(rest) if c in "*?["]
    if wildcard_positions:
        before_wild = rest[: wildcard_positions[0]]
        if "/" not in before_wild:
            return None
        prefix = before_wild.rsplit("/", 1)[0]
    else:
        # Single-file path without wildcards: use parent directory so id is the filename.
        if "/" not in rest:
            return None
        prefix = rest.rsplit("/", 1)[0]

    if not prefix:
        return "/" if not scheme and rest.startswith("/") else None
    if scheme:
        return f"{scheme}{prefix}"
    return os.path.abspath(prefix)


def parse_shard(spec: str) -> tuple[int, int]:
    parts = spec.split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected RANK/WORLD (e.g. 0/4), got {spec!r}")
    try:
        rank, world = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer RANK/WORLD (e.g. 0/4), got {spec!r}") from exc
    if world < 1 or not (0 <= rank < world):
        raise argparse.ArgumentTypeError(f"Invalid shard {spec!r}: need 0 <= rank < world")
    return (rank, world)


def check_local_serving_prereqs() -> None:
    """Verify vllm and a CUDA GPU are available before listing inputs or booting Engine."""
    if shutil.which("vllm") is None:
        sys.exit(
            "Error: `vllm` executable not found on PATH. Run this script on the "
            f"`{SERVING['image']}` image (handled automatically by `hf jobs uv run`), "
            "or pass `--endpoint` to point at an already-running vLLM server."
        )
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        sys.exit("Error: `nvidia-smi` not found — a CUDA GPU is required unless `--endpoint` is set.")
    res = subprocess.run([nvidia_smi, "-L"], check=False, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        sys.exit("Error: No CUDA GPU detected by `nvidia-smi`. Pass `--endpoint` to run on CPU.")


def resolve_endpoint_model(
    endpoint_url: str,
    headers: dict[str, str] | None,
    fallback_model: str,
    fallback_served: str,
) -> tuple[str, str]:
    """Query GET /models on an external server so `model` metadata and request `model` match it."""
    req = urllib.request.Request(f"{endpoint_url}/models", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("data") or []
        if items and isinstance(items[0], dict):
            served = items[0].get("id") or fallback_served
            actual_model = items[0].get("root") or served or fallback_model
            return actual_model, served
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not query {endpoint_url}/models ({exc}); using {fallback_model}", file=sys.stderr)
    return fallback_model, fallback_served


def build_repro_command(args, model_id: str) -> str:
    """Reconstruct a clean, credential-safe CLI invocation from parsed args."""
    parts = [args.input, "<output-dataset>"]
    if model_id != MODEL:
        parts.extend(["--model", model_id])
    if args.language:
        parts.extend(["--language", args.language])
    if args.transcript_mode != "verbatim":
        parts.extend(["--transcript-mode", args.transcript_mode])
    if args.timestamps:
        parts.append("--timestamps")
    if args.private:
        parts.append("--private")
    if args.root:
        parts.extend(["--root", args.root])
    if args.concurrency != 16:
        parts.extend(["--concurrency", str(args.concurrency)])
    if args.prefetch != 8:
        parts.extend(["--prefetch", str(args.prefetch)])
    if args.max_files is not None:
        parts.extend(["--max-files", str(args.max_files)])
    cmd = shlex.join(parts)
    cmd = re.sub(r"hf_[A-Za-z0-9]{20,}", "hf_***", cmd)
    cmd = re.sub(r"://[^@\s]+@", "://***@", cmd)
    return cmd


def ensure_private_output(output: str, is_repo_id: bool) -> None:
    """Fail closed for --private before any GPU work.

    A missing output is allowed: saturate's ParquetSink creates it private. An existing
    public dataset repo or bucket is refused, since create_repo(exist_ok=True) cannot
    change visibility; other Hub errors propagate so the run fails closed.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.errors import BucketNotFoundError, GatedRepoError, RepositoryNotFoundError

    if is_repo_id:
        kind, repo = "datasets", output
    else:
        match = re.match(r"^hf://(datasets|buckets)/([^/]+/[^/]+)", output)
        if not match:
            sys.exit(
                "--private requires a Hub output (org/name, hf://datasets/org/name or "
                "hf://buckets/org/name); local paths have no Hub visibility."
            )
        kind, repo = match.group(1), match.group(2)

    api = HfApi()
    if kind == "datasets":
        try:
            info = api.dataset_info(repo)
        except GatedRepoError:
            raise
        except RepositoryNotFoundError:
            api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
            info = api.dataset_info(repo)
        if info.private is not True:
            sys.exit(
                f"{repo} already exists and is public; --private cannot change an existing "
                "repo's visibility. Choose a new output or make that repo private."
            )
    else:
        try:
            info = api.bucket_info(repo)
        except BucketNotFoundError:
            api.create_bucket(repo, private=True, exist_ok=True)
            info = api.bucket_info(repo)
        if info.private is not True:
            sys.exit(
                f"{repo} already exists and is public; --private cannot change an existing "
                "bucket's visibility. Choose a new bucket or make that bucket private."
            )


def write_card(args, model_id: str):
    """Push a dataset card with canonical uv-script / hf_jobs provenance stamp."""
    from huggingface_hub import DatasetCard, DatasetCardData

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    hw = os.environ.get("HF_JOB_FLAVOR", "")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{hw}`)" if hw else "")
    ) if on_jobs else "Generated"

    command = build_repro_command(args, model_id)
    tags = [
        "automatic-speech-recognition",
        "transcription",
        "cohere-transcribe-2",
        "uv-script",
        "generated",
    ] + (["hf_jobs"] if on_jobs else [])

    data = DatasetCardData(
        tags=tags,
        task_categories=["automatic-speech-recognition"],
    )
    flavor_flag = f" --flavor {hw}" if hw else ""
    mount_note = (
        f"The input `{args.input}` was a local or mounted path: add the `-v` mount that provides it.\n\n"
        if not args.input.startswith("hf://")
        else ""
    )
    card = DatasetCard(
        f"---\n{data.to_yaml()}\n---\n\n"
        f"# {args.output}\n\n"
        f"Transcripts generated with [`{model_id}`](https://huggingface.co/{model_id}).\n\n"
        f"## Reproduction\n\n"
        f"{origin} with the [`cohere-transcribe-2-saturate.py`]({SCRIPT_URL}) recipe "
        f"from [uv-scripts](https://huggingface.co/uv-scripts). Run it yourself:\n\n"
        f"{mount_note}"
        f"```bash\nhf jobs uv run{flavor_flag} {SCRIPT_URL} {command}\n```\n"
    )
    card.push_to_hub(args.output)


def main():
    ap = argparse.ArgumentParser(
        description="Cohere Transcribe 2.0 batch transcription on vLLM via saturate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh (omit to auto-detect)

Examples (HF Jobs — image, flavor and secrets come from [tool.hf-jobs]):
  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2-saturate.py \\
      "hf://buckets/uv-scripts/transcription-demo/**/*.mp3" your-username/cohere-transcripts

  # 450M Nano with 80 ms word timestamps and clean transcript mode:
  hf jobs uv run --detach \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2-saturate.py \\
      "hf://buckets/uv-scripts/transcription-demo/**/*.mp3" your-username/cohere-transcripts \\
      --model CohereLabs/cohere-transcribe-2.0-nano-vllm --timestamps --transcript-mode clean
        """,
    )
    ap.add_argument(
        "input",
        help='Glob of audio files: "hf://buckets/org/name/**/*.mp3", "/input/**/*.wav", ...',
    )
    ap.add_argument(
        "output",
        help="Output dataset id (org/name) or fsspec URI (hf://buckets/..., local dir)",
    )
    ap.add_argument(
        "--model",
        default=MODEL,
        help=f"vLLM model ID or alias ('2b', 'nano') (default: {MODEL})",
    )
    ap.add_argument(
        "--language",
        default=None,
        choices=SUPPORTED_LANGUAGES,
        help="ISO 639-1 language code. Omit to let the model auto-detect (pass explicitly for clips <4 s)",
    )
    ap.add_argument(
        "--transcript-mode",
        default="verbatim",
        choices=TRANSCRIPT_MODES,
        help="Transcript style: 'verbatim' keeps fillers/repetitions, 'clean' removes them (default: verbatim)",
    )
    ap.add_argument(
        "--timestamps",
        action="store_true",
        help="Request 80 ms word-level timestamps (verbose_json) and write a `words` column",
    )
    ap.add_argument(
        "--root",
        default=None,
        help=(
            "Root prefix stripped from file paths to form row `id` (default: derived from input glob; "
            "pass the same --root across runs when widening a glob or merging multiple folders)"
        ),
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Files in flight concurrently (fixed window; lower for large WAVs) (default: 16)",
    )
    ap.add_argument(
        "--prefetch",
        type=int,
        default=8,
        help="Files prefetched ahead into memory by bucket_rows (lower for large WAVs) (default: 8)",
    )
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="Fraction of GPU memory vLLM may allocate (default: 0.85)",
    )
    ap.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Process at most this many files (for smoke tests)",
    )
    ap.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-admit files previously recorded as error rows",
    )
    ap.add_argument(
        "--private",
        action="store_true",
        help="Require a private Hub output: refuse an existing public dataset repo or bucket",
    )
    ap.add_argument(
        "--shard",
        type=parse_shard,
        default=(0, 1),
        metavar="RANK/WORLD",
        help="Process one shard RANK/WORLD (e.g. 0/4) for multi-Job fan-out",
    )
    ap.add_argument(
        "--endpoint",
        default=None,
        help=(
            "Use an already-running vLLM server (e.g. https://<job_id>--8000.hf.jobs/v1) instead of starting one; "
            "queries /v1/models for the served model name and checkpoint"
        ),
    )
    args = ap.parse_args()

    if args.concurrency < 1:
        ap.error("--concurrency must be >= 1")
    if args.prefetch < 1:
        ap.error("--prefetch must be >= 1")
    if args.max_files is not None and args.max_files < 1:
        ap.error("--max-files must be >= 1")
    if not (0.0 < args.gpu_memory_utilization <= 1.0):
        ap.error("--gpu-memory-utilization must be in (0, 1]")

    is_repo_id = bool(
        re.fullmatch(r"[\w-][\w.-]*/[\w.-]*[\w-]", args.output)
        and not os.path.exists(args.output)
    )
    if args.private:
        ensure_private_output(args.output, is_repo_id)

    shard = args.shard
    model_id = resolve_model(args.model)
    served_name = SERVING["served_name"]
    endpoint_url = args.endpoint.rstrip("/") if args.endpoint else None
    endpoint_headers = None

    if endpoint_url:
        url = urlparse(endpoint_url)
        is_jobs = url.scheme == "https" and (url.hostname or "").endswith(".hf.jobs")
        if is_jobs:
            from huggingface_hub import get_token

            token = get_token()
        else:
            token = None
        endpoint_headers = {"Authorization": f"Bearer {token}"} if token else None
        detected_model, served_name = resolve_endpoint_model(
            endpoint_url, endpoint_headers, model_id, served_name
        )
        # Prefer the live server's checkpoint id unless the user explicitly overrode --model.
        if args.model == MODEL:
            model_id = detected_model
    else:
        check_local_serving_prereqs()

    import pyarrow as pa
    from saturate import (
        Engine,
        Fixed,
        bucket_rows,
        existing_ids,
        make_multipart_request,
        pump,
    )

    output = f"hf://datasets/{args.output}/data" if is_repo_id else args.output
    glob_root = args.root if args.root is not None else derive_glob_root(args.input)

    skip = existing_ids(output, retry_errors=args.retry_errors)
    rows_iter = bucket_rows(
        args.input,
        root=glob_root,
        skip=skip,
        limit=args.max_files,
        prefetch=args.prefetch,
        shard=shard if shard != (0, 1) else None,
    )
    first_item = next(rows_iter, None)
    if first_item is None:
        print(f"Nothing to do — 0 remaining files matched {args.input!r} (skipped {len(skip)}).", file=sys.stderr)
        return
    rows = itertools.chain([first_item], rows_iter)

    fields = [
        ("id", pa.string()),
        ("error", pa.string()),
        ("text", pa.string()),
        ("language", pa.string()),
        ("transcript_mode", pa.string()),
        ("duration_s", pa.float64()),
        ("model", pa.string()),
    ]
    if args.timestamps:
        fields.append(
            (
                "words",
                pa.list_(
                    pa.struct(
                        [
                            ("word", pa.string()),
                            ("start", pa.float64()),
                            ("end", pa.float64()),
                        ]
                    )
                ),
            )
        )
    schema = pa.schema(fields)

    total_audio = [0.0]

    def to_request(row):
        path = row["path"]
        files = {
            "file": (
                Path(path).name,
                row["bytes"],
                MIME.get(Path(path).suffix.lower(), "application/octet-stream"),
            )
        }
        data = {
            "model": served_name,
            "transcript_mode": args.transcript_mode,
        }
        if args.language:
            data["language"] = args.language
        if args.timestamps:
            data["response_format"] = "verbose_json"
            data["timestamp_granularities[]"] = "word"
        else:
            data["response_format"] = "json"
        return make_multipart_request(SERVING["route"], data, files)

    def parse(row, body):
        duration = body.get("duration")
        if duration is None:
            usage = body.get("usage") or {}
            if isinstance(usage, dict):
                duration = usage.get("seconds")
        try:
            duration_f = round(float(duration), 2) if duration is not None else None
        except (TypeError, ValueError):
            duration_f = None
        if duration_f:
            total_audio[0] += duration_f

        out = {
            "text": (body.get("text") or "").strip(),
            "language": body.get("language") or args.language or "auto",
            "transcript_mode": args.transcript_mode,
            "duration_s": duration_f,
            "model": model_id,
        }
        if args.timestamps:
            words_out = []
            for w in body.get("words") or []:
                s_val = w.get("start")
                e_val = w.get("end")
                try:
                    start_f = round(float(s_val), 3) if s_val is not None else None
                except (TypeError, ValueError):
                    start_f = None
                try:
                    end_f = round(float(e_val), 3) if e_val is not None else None
                except (TypeError, ValueError):
                    end_f = None
                words_out.append({"word": w.get("word") or "", "start": start_f, "end": end_f})
            out["words"] = words_out
        return out

    def run(endpoint, headers=None):
        start = time.time()
        stats = pump(
            rows,
            to_request,
            parse,
            endpoint,
            output,
            window=Fixed(args.concurrency),
            shard=shard,
            flush_every=8,
            read_timeout=1800,
            headers=headers,
            retry_errors=args.retry_errors,
            schema=schema,
        )
        elapsed = time.time() - start
        rtfx = f", {total_audio[0] / elapsed:.1f}x realtime" if total_audio[0] and elapsed > 0 else ""
        print(
            f"{output}: {stats.rows_processed} ok, {stats.rows_failed} error rows, "
            f"{total_audio[0] / 60:.1f} min of audio in {elapsed:.1f}s{rtfx}",
            file=sys.stderr,
        )
        print("COHERE_TRANSCRIBE_2_SATURATE " + stats.to_json(), flush=True)
        return stats

    if endpoint_url:
        stats = run(endpoint_url, endpoint_headers)
    else:
        for k, v in SERVING["env"].items():
            os.environ.setdefault(k, v)
        cmd = [
            "vllm",
            "serve",
            model_id,
            "--served-model-name",
            SERVING["served_name"],
            *SERVING["serve_args"],
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
        with contextlib.ExitStack() as stack:
            # compile_cache restores compiled kernels (code) from the bucket, so only set
            # UV_SCRIPTS_COMPILE_CACHE to a bucket you trust.
            cache_env = os.environ.get("UV_SCRIPTS_COMPILE_CACHE", "").strip()
            if cache_env:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", FutureWarning)
                        from saturate.labs.compile_cache import compile_cache, default_key

                    location = None if cache_env.lower() in ("1", "true") else cache_env
                    key = default_key("vllm", model_id, image=SERVING["image"])
                    stack.enter_context(
                        compile_cache(location, engine="vllm", key=key, save=False)
                    )
                except Exception as exc:  # opt-in cache must never break the run
                    print(f"warning: UV_SCRIPTS_COMPILE_CACHE skipped: {exc}", file=sys.stderr)
            with Engine(
                model_id,
                engine="vllm",
                cmd=cmd,
                boot_timeout=900,
                ready_route=SERVING["route"],
            ) as endpoint:
                stats = run(endpoint)

    if is_repo_id and shard[0] == 0 and stats.rows_processed > 0:
        write_card(args, model_id)
    if stats.rows_failed:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("=" * 60)
        print("Cohere Transcribe 2.0 (vLLM + saturate)")
        print("=" * 60)
        print("\nHigh-throughput resumable transcription to Parquet / Hub dataset.")
        print("Supports 2B (default) and 450M Nano (--model nano), auto language,")
        print("verbatim/clean modes, and optional 80 ms word timestamps (--timestamps).")
        print()
        print("HF Jobs (image, flavor and secrets come from [tool.hf-jobs]):")
        print("  hf jobs uv run --detach \\")
        print(f"      {SCRIPT_URL} \\")
        print('      "hf://buckets/uv-scripts/transcription-demo/**/*.mp3" your-username/cohere-transcripts')
        print()
        print("For full help: uv run cohere-transcribe-2-saturate.py --help")
        sys.exit(0)

    main()

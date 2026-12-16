# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "requests",
#     "librosa",
#     "soundfile",
#     "huggingface-hub",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/sglang-omni:61a23967"
# flavor = "a100-large"
# timeout = "8h"
# secrets = ["HF_TOKEN"]
#
# [tool.uv-scripts]
# maintenance = "active"
# ///

"""
High-throughput transcription + diarization via an in-job sgl-omni server.

Same model and outputs as moss-transcribe-diarize.py, but serves
MOSS-Transcribe-Diarize behind sglang-omni inside the job and posts files
concurrently — continuous batching decodes many tapes at once (measured
47.4x realtime aggregate on a100-large: 174.5 h of audio in 3.8 h for
$9.46, vs 3.2x realtime for the sequential transformers recipe).

When `--server` is localhost (the default) and nothing is already listening
there, the script starts `sgl-omni serve` from the image's prebuilt venv
(`/opt/sglang-omni-venv/bin/sgl-omni`), splits long audio to fit the model's
context window, posts files concurrently, writes JSON (+ .txt), and stops the
server when done. Point `--server` at an existing endpoint (including an HF
Jobs `--expose 8000` URL) to reuse a running server instead.

Requires a GPU with enough KV-cache room for long audio — use a100-large
(80 GB). 24 GB cards (l4x1, a10g) OOM on tapes over ~30 min.

Run on HF Jobs (image, flavor, timeout and HF_TOKEN secret come from
`[tool.hf-jobs]`; needs `hf` CLI 1.32+):

  hf jobs uv run --detach \\
      -v hf://buckets/your-username/audio-files:/input:ro \\
      -v hf://buckets/your-username/transcripts:/output \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/moss-transcribe-diarize-server.py \\
      /input /output --emit-txt

Image: https://huggingface.co/containers/uv-scripts/sglang-omni (Dockerfile in
images/sglang-omni/). Model weights are not baked in; they pull from the Hub at
runtime. This driver relies on sgl-omni's `verbose_json` parsed speaker
segments.

Input:                              Output:
  /input/tape1.mp3            ->      /output/tape1.json  (segments; parts merged)
  /input/sub/tape2.mp3        ->      /output/sub/tape2.json

Model: OpenMOSS-Team/MOSS-Transcribe-Diarize (0.9B, Apache 2.0)
  - Long tapes are split into clips that fit the model's context window;
    speaker labels are consistent WITHIN a clip but reset BETWEEN clips
    (clip index is recorded on every segment as "part").
  - The model occasionally stops generating early (EOS mid-tape); the driver
    detects short coverage and automatically continues from the last
    timestamp. Compare coverage_s vs duration_s in the output JSON.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
SGLANG_OMNI_VENV = Path(
    os.environ.get("SGLANG_OMNI_VENV") or "/opt/sglang-omni-venv"
)
SERVE_ARGS = [
    "--asr.engine.max_running_requests",
    "16",
    "--asr.engine.cuda_graph_max_bs",
    "16",
    "--mem-fraction-static",
    "0.80",
]

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".opus"}

SAMPLE_RATE = 16000

# Context budget. The model's window is 131072 tokens and the server
# reserves max_new_tokens from it, so input audio gets
# (131072 - max_new_tokens - margin) tokens. Audio tokenizes at ~17.5
# tokens/sec (30s Whisper chunks -> temporal merge), so requesting 65536
# output tokens silently truncates input past ~62 min. We split audio into
# parts that fit alongside a generation budget sized to the part.
CONTEXT_TOKENS = 131072
AUDIO_TOKENS_PER_SECOND = 17.5
CONTEXT_MARGIN_TOKENS = 2048
GENERATION_TOKENS_PER_AUDIO_SECOND = 20  # same over-provision as sibling script
MIN_GENERATION_TOKENS = 5120

# Longest part where input + generation + margin fits the window:
# d*17.5 + max(5120, d*20) + 2048 <= 131072  ->  d ~ 3440s. Stay under it.
DEFAULT_PART_SECONDS = 3300  # 55 min


def generation_budget(duration_s: float) -> int:
    """Output-token budget for a clip, capped so input still fits the window."""
    want = max(
        MIN_GENERATION_TOKENS, int(duration_s * GENERATION_TOKENS_PER_AUDIO_SECOND)
    )
    room = (
        CONTEXT_TOKENS
        - CONTEXT_MARGIN_TOKENS
        - int(duration_s * AUDIO_TOKENS_PER_SECOND)
    )
    return max(MIN_GENERATION_TOKENS, min(want, room))


def discover_audio_files(input_dir: Path) -> list[Path]:
    return [
        p
        for p in sorted(input_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]


def parse_server_url(server: str):
    """Validate and parse --server URL; exit cleanly on malformed values."""
    normalized = server.rstrip("/")
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        logger.error(
            f"Invalid --server URL {server!r}: expected http(s)://host[:port]"
        )
        sys.exit(1)
    try:
        _ = parsed.port
    except ValueError:
        logger.error(f"Invalid port in --server URL {server!r}")
        sys.exit(1)
    return normalized, parsed


def is_local(server: str) -> bool:
    return urlparse(server).hostname in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def is_jobs_endpoint(server: str) -> bool:
    url = urlparse(server)
    return url.scheme == "https" and (url.hostname or "").endswith(".hf.jobs")


_CACHED_TOKEN: str | None = None
_TOKEN_RESOLVED = False


def auth_headers(server: str) -> dict[str, str]:
    """Send HF Bearer auth only to https *.hf.jobs endpoints."""
    global _CACHED_TOKEN, _TOKEN_RESOLVED
    if not is_jobs_endpoint(server):
        return {}
    if not _TOKEN_RESOLVED:
        from huggingface_hub import get_token

        _CACHED_TOKEN = get_token()
        _TOKEN_RESOLVED = True
    return {"Authorization": f"Bearer {_CACHED_TOKEN}"} if _CACHED_TOKEN else {}


def probe_server_health(server: str) -> tuple[bool, int | None]:
    """Return (ready, http_status_or_None) for /health."""
    import requests

    try:
        resp = requests.get(
            f"{server}/health", headers=auth_headers(server), timeout=5
        )
        return resp.status_code == 200, resp.status_code
    except requests.RequestException:
        return False, None


def server_is_up(server: str) -> bool:
    ready, status = probe_server_health(server)
    if status in (401, 403):
        logger.error(
            f"Server at {server} rejected authentication (HTTP {status}). "
            "Check HF_TOKEN / `hf auth login` with read access to the serving job."
        )
        sys.exit(1)
    return ready


def find_sgl_omni() -> Path | None:
    candidate = SGLANG_OMNI_VENV / "bin" / "sgl-omni"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    found = shutil.which("sgl-omni")
    return Path(found) if found else None


def start_local_server(server: str) -> subprocess.Popen:
    url = urlparse(server)
    if url.scheme != "http" or url.hostname == "::1" or url.port is None:
        logger.error(
            f"No server answers at {server}. To auto-start a local sgl-omni server, "
            "pass an explicit IPv4 HTTP URL with a port such as http://127.0.0.1:8000."
        )
        sys.exit(1)
    sgl_omni = find_sgl_omni()
    if sgl_omni is None:
        logger.error(
            f"No sgl-omni binary found at {SGLANG_OMNI_VENV / 'bin' / 'sgl-omni'} "
            "or on PATH. Run on the cr.hf.co/uv-scripts/sglang-omni image "
            "(selected automatically by `[tool.hf-jobs]`), or point --server "
            "at a running sgl-omni endpoint."
        )
        sys.exit(1)
    if (
        shutil.which("nvidia-smi") is None
        or subprocess.run(["nvidia-smi"], capture_output=True, check=False).returncode
        != 0
    ):
        logger.error("No GPU found: run on a GPU flavor (a100-large recommended)")
        sys.exit(1)
    env = {**os.environ}
    env.pop("VIRTUAL_ENV", None)
    # Strip the driver script's ephemeral venv bin and put sgl-omni's venv first.
    own_bin = (
        os.path.realpath(os.path.join(sys.prefix, "bin"))
        if sys.prefix != sys.base_prefix
        else None
    )
    path_parts = [
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if p and (own_bin is None or os.path.realpath(p) != own_bin)
    ]
    env["PATH"] = os.pathsep.join([str(sgl_omni.parent), *path_parts])
    cmd = [
        str(sgl_omni),
        "serve",
        "--model-path",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(url.port),
        *SERVE_ARGS,
    ]
    logger.info(f"Starting local sgl-omni server: {' '.join(cmd)}")
    return subprocess.Popen(cmd, env=env, start_new_session=True)


def stop_server(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    logger.info("Stopping local sgl-omni server...")
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    except ProcessLookupError:
        process.wait()


def transcribe_clip(server: str, clip: Path, duration_s: float, timeout_s: int) -> dict:
    import requests

    with open(clip, "rb") as f:
        resp = requests.post(
            f"{server}/v1/audio/transcriptions",
            headers=auth_headers(server),
            data={
                "model": MODEL,
                "response_format": "verbose_json",
                "max_new_tokens": generation_budget(duration_s),
            },
            files={"file": (clip.name, f)},
            timeout=timeout_s,
        )
    resp.raise_for_status()
    return resp.json()


SPEAKER_RE = re.compile(r"^\[(S\d+)\]\s*")


def parse_verbose_segments(
    payload: dict, offset_s: float, part_index: int
) -> list[dict]:
    """Normalize sgl-omni verbose_json segments; shift by part offset."""
    out = []
    for seg in payload.get("segments", []):
        m = SPEAKER_RE.match(seg["text"])
        out.append(
            {
                "start": round(seg["start"] + offset_s, 2),
                "end": round(seg["end"] + offset_s, 2),
                "speaker": m.group(1) if m else None,
                "text": SPEAKER_RE.sub("", seg["text"]).strip(),
                "part": part_index,
            }
        )
    return out


def write_txt(segments: list[dict], path: Path):
    lines = [
        f"[{s['start']:.2f} - {s['end']:.2f}] {s['speaker'] or '?'}: {s['text']}"
        for s in segments
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def wait_for_server(
    server: str, process: subprocess.Popen | None = None, timeout_s: int = 1800
):
    logger.info(f"Waiting for server at {server}...")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server_is_up(server):
            logger.info("Server is ready")
            return
        if process is not None and process.poll() is not None:
            logger.error(f"sgl-omni serve exited early with code {process.returncode}")
            sys.exit(1)
        time.sleep(10)
    logger.error(f"Server did not become ready within {timeout_s}s")
    sys.exit(1)


# A clip's transcript should reach near its end. If generation stops more
# than this many seconds short (the model sometimes emits EOS early — and
# always does past ~62 min of input), transcribe the remainder as a new clip.
COVERAGE_SLACK_S = 240
MIN_CONTINUATION_PROGRESS_S = 60


def process_file(
    file_path: Path,
    input_dir: Path,
    output_dir: Path,
    server: str,
    part_seconds: int,
    request_timeout: int,
    emit_txt: bool,
    workdir: Path,
) -> dict:
    import librosa
    import soundfile

    rel = file_path.relative_to(input_dir)
    start_time = time.time()

    audio, _ = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    duration = len(audio) / SAMPLE_RATE

    # Work queue of (offset_s) positions still needing transcription. Each
    # round transcribes up to part_seconds from the offset; if the model
    # stops early (early EOS or the serve stack's ~62-min input cap), the
    # uncovered remainder is re-queued as a continuation. Speaker labels are
    # consistent within a clip and reset between clips ("part" index).
    segments: list[dict] = []
    offset = 0.0
    part_index = 0
    while duration - offset > COVERAGE_SLACK_S / 2:
        clip_dur = min(part_seconds, duration - offset)
        if offset == 0.0 and clip_dur >= duration:
            clip_path = file_path  # single-clip file: send as-is
        else:
            clip_path = workdir / f"{file_path.stem}.part{part_index:02d}.wav"
            lo = int(offset * SAMPLE_RATE)
            hi = int((offset + clip_dur) * SAMPLE_RATE)
            soundfile.write(str(clip_path), audio[lo:hi], SAMPLE_RATE)

        payload = transcribe_clip(server, clip_path, clip_dur, request_timeout)
        if clip_path != file_path:
            clip_path.unlink(missing_ok=True)
        clip_segments = parse_verbose_segments(payload, offset, part_index)
        segments.extend(clip_segments)

        covered = (
            (max(s["end"] for s in clip_segments) - offset) if clip_segments else 0.0
        )
        part_index += 1
        if clip_dur - covered <= COVERAGE_SLACK_S:
            offset += clip_dur  # clip fully covered — next part
        elif covered >= MIN_CONTINUATION_PROGRESS_S:
            logger.info(
                f"  {rel}: early stop at {offset + covered:.0f}s of "
                f"{offset + clip_dur:.0f}s — continuing from there"
            )
            offset += covered
        else:
            # No meaningful progress (e.g. trailing static) — skip this clip
            # to avoid looping; the gap is visible in the coverage stats.
            logger.warning(
                f"  {rel}: no progress on clip at {offset:.0f}s "
                f"({len(clip_segments)} segments) — skipping {clip_dur:.0f}s"
            )
            offset += clip_dur

    coverage_s = round(max((s["end"] for s in segments), default=0.0), 1)
    speakers_per_part = {
        p: sorted({s["speaker"] for s in segments if s["part"] == p and s["speaker"]})
        for p in sorted({s["part"] for s in segments})
    }
    record = {
        "file": str(rel),
        "model": MODEL,
        "duration_s": round(duration, 1),
        "coverage_s": coverage_s,
        "num_parts": part_index,
        "segments": segments,
        "num_segments": len(segments),
        "speakers_per_part": speakers_per_part,
    }

    json_path = output_dir / rel.with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if emit_txt:
        write_txt(segments, json_path.with_suffix(".txt"))

    elapsed = time.time() - start_time
    logger.info(
        f"  {rel}: {duration / 60:.0f} min, {part_index} clip(s), "
        f"{len(segments)} segments, coverage {coverage_s / max(duration, 1) * 100:.0f}% "
        f"in {elapsed:.0f}s"
    )
    return {
        "file": str(rel),
        "duration_s": round(duration, 1),
        "coverage_s": coverage_s,
        "num_parts": part_index,
        "num_segments": len(segments),
        "elapsed_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Concurrent transcription + diarization via in-job sgl-omni server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See module docstring for the `hf jobs uv run` command (auto-starts local sgl-omni).",
    )
    parser.add_argument("input_dir", help="Directory containing audio files")
    parser.add_argument("output_dir", help="Directory to write transcript JSON files")
    parser.add_argument(
        "--server",
        default="http://127.0.0.1:8000",
        help="sgl-omni server base URL (default: http://127.0.0.1:8000; auto-starts "
        "local sgl-omni if nothing is listening, or sends HF Bearer auth to https://*.hf.jobs)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent transcription requests (default: 4; KV-cache bound)",
    )
    parser.add_argument(
        "--part-minutes",
        type=float,
        default=DEFAULT_PART_SECONDS / 60,
        help="Split audio into parts of this length (default: 55 min — the "
        "longest that fits the model's context window with generation room). "
        "Speaker labels reset between parts.",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=3600,
        help="Per-request timeout in seconds (default: 3600)",
    )
    parser.add_argument(
        "--emit-txt", action="store_true", help="Also write .txt transcripts"
    )
    parser.add_argument(
        "--max-files", type=int, default=None, help="Limit files (for testing)"
    )

    args = parser.parse_args()
    args.server, _ = parse_server_url(args.server)
    if is_jobs_endpoint(args.server) and not auth_headers(args.server):
        logger.warning(
            f"{args.server} is an HF Jobs endpoint but no HF token was found; "
            "requests will likely return 401/403 (set HF_TOKEN or run `hf auth login`)."
        )

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        logger.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = discover_audio_files(input_dir)
    if not files:
        logger.error(f"No audio files found in {input_dir}")
        sys.exit(1)
    if args.max_files:
        files = files[: args.max_files]

    # Resume: outputs are written per file, so a rerun after a timeout or
    # crash only processes what's missing.
    done = {
        f
        for f in files
        if (output_dir / f.relative_to(input_dir).with_suffix(".json")).exists()
    }
    if done:
        logger.info(f"Skipping {len(done)} file(s) with existing output JSON")
        files = [f for f in files if f not in done]
        if not files:
            logger.info("Nothing to do — all outputs exist")
            return
    logger.info(f"Found {len(files)} audio file(s) to process")

    server_process: subprocess.Popen | None = None
    already_up = server_is_up(args.server)
    if already_up:
        logger.info(f"Using existing server at {args.server}")
    elif is_local(args.server):
        server_process = start_local_server(args.server)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        if not already_up:
            wait_for_server(args.server, process=server_process)

        part_seconds = int(args.part_minutes * 60)
        start_time = time.time()
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.concurrency
            ) as pool:
                futures = {
                    pool.submit(
                        process_file,
                        f,
                        input_dir,
                        output_dir,
                        args.server,
                        part_seconds,
                        args.request_timeout,
                        args.emit_txt,
                        workdir,
                    ): f
                    for f in files
                }
                for fut in concurrent.futures.as_completed(futures):
                    f = futures[fut]
                    try:
                        results.append(fut.result())
                    except Exception as exc:
                        logger.error(f"  {f.name} FAILED: {exc}")
                        results.append({"file": f.name, "error": str(exc)})
    finally:
        stop_server(server_process)

    elapsed = time.time() - start_time

    summary_path = output_dir / "summary.jsonl"
    with open(summary_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = [r for r in results if "error" not in r]
    total_audio = sum(r["duration_s"] for r in ok)
    elapsed_str = f"{elapsed / 60:.1f} min" if elapsed > 60 else f"{elapsed:.1f}s"
    logger.info("=" * 50)
    logger.info(f"Done! {len(ok)}/{len(files)} file(s) in {elapsed_str}")
    if total_audio:
        logger.info(f"  Audio: {total_audio / 3600:.1f} h total")
        logger.info(f"  RTFx: {total_audio / elapsed:.1f}x realtime (aggregate)")
    if len(ok) < len(files):
        logger.warning(f"  Failed: {len(files) - len(ok)} file(s) — see {summary_path}")
    logger.info(f"  Summary: {summary_path}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("=" * 60)
        print("Concurrent Transcription + Diarization (sgl-omni server)")
        print("=" * 60)
        print("\nStarts an in-job sgl-omni server automatically on")
        print("cr.hf.co/uv-scripts/sglang-omni (or connects to --server),")
        print("splits long audio to fit the model's context window, posts")
        print("files concurrently, and writes JSON segments + speaker labels.")
        print("\nSee module docstring for the `hf jobs uv run` command")
        print("(the [tool.hf-jobs] header sets image, a100-large, and HF_TOKEN).")
        print("\nFor full help: uv run moss-transcribe-diarize-server.py --help")
        sys.exit(0)

    main()

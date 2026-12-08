# /// script
# requires-python = ">=3.11"
# dependencies = [
#     # Cohere ASR v2 landed on transformers main 2026-12-07 (PR #51833); drop commit pin once released.
#     "transformers @ git+https://github.com/huggingface/transformers.git@581cb5576f975c0d36a1d05a23ea41d0b5b7cc16",
#     "torch",
#     # Required by CohereAsrV2Processor.align_word_timestamps() (torchaudio.functional.forced_align).
#     "torchaudio",
#     "huggingface-hub",
#     "librosa",
#     "soundfile",
# ]
#
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "1h"
# secrets = ["HF_TOKEN"]
# env = { UV_TORCH_BACKEND = "cu128" }
#
# [tool.uv-scripts]
# maintenance = "active"
# ///

"""
Transcribe audio files with Cohere Transcribe 2.0 (2B or 450M Nano) via transformers.

Native transformers implementation (no trust_remote_code, Apache 2.0, ungated).
Handles long audio automatically by splitting >35 s files at quiet points and
rejoining transcripts and timestamps across chunks. Sub-batches chunks by
--batch-size so long recordings stay bounded in GPU memory.

Features:
  - 14 languages with optional automatic language detection (omit --language)
  - Verbatim (keeps fillers/repetitions) or clean transcript modes
  - Optional 10 ms word-level timestamps (--timestamps) and SRT subtitles (--emit-srt)
  - Both 2B (default) and 450M Nano (--model CohereLabs/cohere-transcribe-2.0-nano)

Designed to work with HF Buckets or local folders mounted via `hf jobs uv run -v ...`.

Input:                              Output:
  /input/episode1.mp3         ->      /output/episode1.txt
  /input/sub/clip.wav         ->      /output/sub/clip.txt
                                      (+ .json with --timestamps, .srt with --emit-srt)
                                      /output/summary.jsonl

Examples:

  # HF Jobs with bucket volumes (flavor, secrets and env come from [tool.hf-jobs])
  hf jobs uv run \\
      -v hf://buckets/user/audio-input:/input:ro \\
      -v hf://buckets/user/transcripts:/output \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2.py \\
      /input /output

  # Faster 450M Nano model with 10 ms word timestamps and SRT subtitles
  hf jobs uv run \\
      -v hf://buckets/uv-scripts/transcription-demo/podcast:/input:ro \\
      -v hf://buckets/your-username/transcripts/podcast:/output \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2.py \\
      /input /output --model CohereLabs/cohere-transcribe-2.0-nano --timestamps --emit-srt

  # Local GPU
  uv run cohere-transcribe-2.py ./audio ./output --timestamps

Models:
  - CohereLabs/cohere-transcribe-2.0 (2.15B, Apache 2.0, ungated)
  - CohereLabs/cohere-transcribe-2.0-nano (456M, Apache 2.0, ungated)
  - 14 languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh
  - Supported audio formats: .mp3, .wav, .flac, .ogg, .opus (decoded via soundfile;
    convert .m4a/.aac/.wma to .flac or .wav with ffmpeg first)
  - transformers support landed on main 2026-12-07 (PR #51833); pinned to that
    commit until it ships in a release
"""

import argparse
import importlib.metadata
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL = "CohereLabs/cohere-transcribe-2.0"
MODEL_ALIASES = {
    "2b": "CohereLabs/cohere-transcribe-2.0",
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
}

# Formats decoded by soundfile/libsndfile without system ffmpeg or torchcodec.
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".opus"}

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

NO_SPACE_LANGUAGES = {"ja", "zh"}
TRANSCRIPT_MODES = ("verbatim", "clean")


def check_cuda_availability():
    if not torch.cuda.is_available():
        logger.error("CUDA is not available. This script requires a GPU.")
        sys.exit(1)
    logger.info(f"CUDA available. GPU: {torch.cuda.get_device_name(0)}")


def resolve_model(model_arg: str) -> str:
    return MODEL_ALIASES.get(model_arg.lower(), model_arg)


def discover_audio_files(input_dir: Path) -> list[Path]:
    """Walk input_dir recursively, returning sorted list of audio files."""
    return [
        p
        for p in sorted(input_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]


def check_output_collisions(files: list[Path], input_dir: Path) -> None:
    """Exit with a clear error if two input files in the same folder share a stem (e.g. clip.mp3 & clip.wav)."""
    seen: dict[Path, Path] = {}
    collisions: list[tuple[Path, Path]] = []
    for path in files:
        rel = path.relative_to(input_dir)
        stem_key = rel.with_suffix("")
        if stem_key in seen:
            collisions.append((seen[stem_key], rel))
        else:
            seen[stem_key] = rel
    if collisions:
        sample = "\n".join(f"  {a} and {b} -> {a.with_suffix('.txt')}" for a, b in collisions[:10])
        extra = f"\n  ... and {len(collisions) - 10} more" if len(collisions) > 10 else ""
        logger.error(
            f"Output filename collision: {len(collisions)} input pair(s) share the same stem:\n"
            f"{sample}{extra}\n"
            "Rename or separate colliding files so transcripts do not overwrite each other."
        )
        sys.exit(1)


def get_audio_duration(file_path: Path) -> float | None:
    """Get audio duration in seconds."""
    try:
        import librosa

        return float(librosa.get_duration(path=str(file_path)))
    except Exception:  # noqa: BLE001
        return None


def atomic_write_text(path: Path, content: str) -> None:
    """Write text via a sibling temporary file + os.replace so partial writes never corrupt resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
    )


def _uses_no_spaces(words: list[dict], language: str | None) -> bool:
    if language in NO_SPACE_LANGUAGES:
        return True
    if language is not None:
        return False
    chars = [ch for w in words for ch in w["word"] if not ch.isspace()]
    if not chars:
        return False
    return sum(_is_cjk_char(ch) for ch in chars) > len(chars) / 2


def format_srt_timestamp(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def words_to_srt(
    words: list[dict],
    *,
    language: str | None = None,
    max_words: int | None = None,
    max_duration: float = 6.0,
    pause_threshold: float = 0.8,
) -> str:
    """Group word/token timestamps into readable SRT subtitle cues."""
    timed = [
        w
        for w in words
        if w.get("word") and w["word"].strip() and w.get("start") is not None and w.get("end") is not None
    ]
    if not timed:
        return ""
    no_space = _uses_no_spaces(timed, language)
    cue_limit = max_words if max_words is not None else (28 if no_space else 12)
    sep = "" if no_space else " "

    cues: list[list[dict]] = []
    current: list[dict] = []
    for word in timed:
        if current:
            gap = word["start"] - current[-1]["end"]
            span = word["end"] - current[0]["start"]
            ends_sentence = current[-1]["word"].rstrip().endswith((".", "?", "!", "。", "？", "！"))
            if (
                len(current) >= cue_limit
                or span >= max_duration
                or gap >= pause_threshold
                or ends_sentence
            ):
                cues.append(current)
                current = []
        current.append(word)
    if current:
        cues.append(current)

    lines: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_s = float(cue[0]["start"])
        end_s = max(float(cue[-1]["end"]), start_s)
        text = sep.join(w["word"].strip() for w in cue if w["word"].strip())
        if not text:
            continue
        lines.append(f"{idx}\n{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}\n{text}\n")
    return "\n".join(lines)


def _cat_padded_time(parts: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate (B, T, ...) tensors along batch dim, zero-padding T if sub-batches differ."""
    if len(parts) == 1:
        return parts[0]
    max_t = max(t.shape[1] for t in parts)
    if all(t.shape[1] == max_t for t in parts):
        return torch.cat(parts, dim=0)
    padded = []
    for t in parts:
        if t.shape[1] < max_t:
            pad_shape = (t.shape[0], max_t - t.shape[1], *t.shape[2:])
            t = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype, device=t.device)], dim=1)
        padded.append(t)
    return torch.cat(padded, dim=0)


def transcribe_file(
    file_path: Path,
    processor,
    model,
    *,
    language: str | None,
    transcript_mode: str,
    batch_size: int,
    want_timestamps: bool,
    timestamp_resolution: str,
    compile_config,
) -> tuple[str, list[dict] | None, list[dict] | None, str | None, int]:
    """Transcribe one audio file, sub-batching long-audio chunks."""
    from transformers.feature_extraction_utils import BatchFeature
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
        CohereAsrV2AlignmentLogits,
    )

    inputs = processor.apply_transcription_request(
        str(file_path),
        language=language,
        transcript_mode=transcript_mode,
    )
    chunk_index = inputs["audio_chunk_index"]
    n_chunks = len(chunk_index)
    if n_chunks == 0:
        return "", ([] if want_timestamps else None), ([] if want_timestamps else None), None, 0

    tensor_keys = [
        k for k, v in inputs.items() if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == n_chunks
    ]
    all_sequences: list[list[int]] = []
    chunk_texts: list[str] = []
    wt_logits_parts: list[torch.Tensor] = []
    wb_logits_parts: list[torch.Tensor] = []

    gen_kwargs: dict = {}
    if want_timestamps:
        if timestamp_resolution == "10ms":
            gen_kwargs["return_alignment_logits"] = True
        else:
            gen_kwargs["return_word_timestamp_logits"] = True
    if compile_config is not None:
        gen_kwargs["cache_implementation"] = "static"
        gen_kwargs["compile_config"] = compile_config

    with torch.inference_mode():
        for start in range(0, n_chunks, batch_size):
            end = min(start + batch_size, n_chunks)
            sub_inputs = BatchFeature(
                {k: inputs[k][start:end] for k in tensor_keys}
            ).to(model.device, dtype=model.dtype)
            out = model.generate(**sub_inputs, **gen_kwargs)

            if want_timestamps:
                seqs = out.sequences
                al = out.alignment_logits
                wt_logits_parts.append(al.word_timestamp_logits.cpu())
                if al.word_boundary_logits is not None:
                    wb_logits_parts.append(al.word_boundary_logits.cpu())
            else:
                seqs = out

            seq_rows = seqs.cpu().tolist()
            all_sequences.extend(seq_rows)
            if want_timestamps:
                chunk_texts.extend(processor.decode(seq_rows, skip_special_tokens=True))

    # CohereAsrV2Processor.decode reads the language token directly from the decoder prompt
    # in all_sequences and joins CJK chunks without spaces automatically.
    decoded = processor.decode(
        all_sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
    )
    full_text = decoded[0].strip() if decoded else ""

    if not want_timestamps:
        return full_text, None, None, None, n_chunks

    alignment_logits = CohereAsrV2AlignmentLogits(
        word_timestamp_logits=_cat_padded_time(wt_logits_parts),
        word_boundary_logits=_cat_padded_time(wb_logits_parts) if wb_logits_parts else None,
    )
    aligned_list = processor.align_word_timestamps(
        chunk_texts,
        alignment_logits,
        inputs["attention_mask"],
        language=language,
        audio_chunk_index=chunk_index,
    )
    aligned = aligned_list[0] if aligned_list else {}
    words = []
    for w in aligned.get("chunks", []):
        ts = w.get("timestamp") or (None, None)
        start_t = round(float(ts[0]), 3) if ts[0] is not None else None
        end_t = round(float(ts[1]), 3) if ts[1] is not None else None
        words.append({"word": w.get("text", ""), "start": start_t, "end": end_t})
    unaligned = aligned.get("unaligned_words") or []
    alignment_error = aligned.get("alignment_error")
    return full_text, words, unaligned, alignment_error, n_chunks


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio files with Cohere Transcribe 2.0 (transformers).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh (omit to auto-detect)

Examples:
  uv run cohere-transcribe-2.py ./audio ./output
  uv run cohere-transcribe-2.py ./audio ./output --model CohereLabs/cohere-transcribe-2.0-nano --timestamps --emit-srt

HF Jobs (flavor, secrets and env come from [tool.hf-jobs]):
  hf jobs uv run \\
      -v hf://buckets/uv-scripts/transcription-demo/podcast:/input:ro \\
      -v hf://buckets/your-username/transcripts/podcast:/output \\
      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2.py \\
      /input /output --timestamps
        """,
    )
    parser.add_argument("input_dir", help="Directory containing audio files (searched recursively)")
    parser.add_argument("output_dir", help="Directory to write .txt transcripts (and .json/.srt)")
    parser.add_argument(
        "--model",
        default=MODEL,
        help=f"HF model ID or alias ('2b', 'nano') (default: {MODEL})",
    )
    parser.add_argument(
        "--language",
        default=None,
        choices=SUPPORTED_LANGUAGES,
        help="ISO 639-1 language code. Omit to let the model auto-detect (pass explicitly for clips <4 s)",
    )
    parser.add_argument(
        "--transcript-mode",
        default="verbatim",
        choices=TRANSCRIPT_MODES,
        help="Transcript style: 'verbatim' keeps fillers/repetitions, 'clean' removes them (default: verbatim)",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Also write sibling .json with word-level timestamps",
    )
    parser.add_argument(
        "--timestamp-resolution",
        default="10ms",
        choices=("10ms", "80ms"),
        help="Timestamp head resolution when --timestamps is set: 10ms (CTC+boundary) or 80ms (CTC only) (default: 10ms)",
    )
    parser.add_argument(
        "--emit-srt",
        action="store_true",
        help="Also write sibling .srt subtitle files (implies --timestamps)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Max audio chunks per generate() call (default: 16)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile static-cache decoding with dynamic shapes (one-time warmup cost)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limit number of remaining files to process (for testing)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redo files that already have an output in output_dir",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print resolved package versions",
    )

    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.max_files is not None and args.max_files < 1:
        parser.error("--max-files must be >= 1")

    want_timestamps = args.timestamps or args.emit_srt
    model_id = resolve_model(args.model)

    check_cuda_availability()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.is_dir():
        logger.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Scanning {input_dir} for audio files...")
    files = discover_audio_files(input_dir)
    if not files:
        logger.error(f"No audio files found in {input_dir}")
        logger.error(f"Supported extensions: {', '.join(sorted(AUDIO_EXTENSIONS))}")
        sys.exit(1)
    check_output_collisions(files, input_dir)

    def is_done(file_path: Path) -> bool:
        rel = file_path.relative_to(input_dir)
        required = [output_dir / rel.with_suffix(".txt")]
        if want_timestamps:
            required.append(output_dir / rel.with_suffix(".json"))
        if args.emit_srt:
            required.append(output_dir / rel.with_suffix(".srt"))
        return all(p.exists() for p in required)

    todo = [f for f in files if args.overwrite or not is_done(f)]
    already_done = len(files) - len(todo)
    if args.max_files is not None:
        todo = todo[: args.max_files]
    logger.info(
        f"Found {len(files)} audio file(s); {already_done} already done, {len(todo)} to do"
    )
    if not todo:
        return

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, CompileConfig

    logger.info(f"Loading {model_id}...")
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to("cuda:0")
    model.eval()
    logger.info(
        f"Model loaded in {time.time() - t_load:.1f}s "
        f"({torch.cuda.memory_allocated() / 1e9:.2f} GB VRAM)"
    )

    # Dynamic shapes + default mode avoid per-(batch_size, T_mel) CUDA graph pools on varied files.
    compile_config = CompileConfig(dynamic=True, mode="default") if args.compile else None
    summary_path = output_dir / "summary.jsonl"

    torch.cuda.reset_peak_memory_stats()
    wall_start = time.time()
    total_audio_s = 0.0
    failed = 0

    with open(summary_path, "a", encoding="utf-8") as summary_file:
        for file_path in todo:
            rel = file_path.relative_to(input_dir)
            duration = get_audio_duration(file_path)
            t0 = time.time()
            try:
                text, words, unaligned, alignment_error, n_chunks = transcribe_file(
                    file_path,
                    processor,
                    model,
                    language=args.language,
                    transcript_mode=args.transcript_mode,
                    batch_size=args.batch_size,
                    want_timestamps=want_timestamps,
                    timestamp_resolution=args.timestamp_resolution,
                    compile_config=compile_config,
                )
                file_elapsed = time.time() - t0

                # Write .txt -> .json -> .srt atomically so the last required artifact acts as
                # completion sentinel (even when rerunning an existing .txt dir with --timestamps).
                txt_path = output_dir / rel.with_suffix(".txt")
                json_path = output_dir / rel.with_suffix(".json")
                srt_path = output_dir / rel.with_suffix(".srt")
                if args.overwrite:
                    sentinel = srt_path if args.emit_srt else (json_path if want_timestamps else txt_path)
                    sentinel.unlink(missing_ok=True)

                atomic_write_text(txt_path, text)
                if want_timestamps and words is not None:
                    payload = {
                        "file": str(rel),
                        "model": model_id,
                        "language": args.language or "auto",
                        "transcript_mode": args.transcript_mode,
                        "timestamp_resolution": args.timestamp_resolution,
                        "duration_s": round(duration, 2) if duration is not None else None,
                        "text": text,
                        "words": words,
                        "unaligned_words": unaligned or [],
                        "alignment_error": alignment_error,
                    }
                    atomic_write_text(
                        json_path, json.dumps(payload, ensure_ascii=False, indent=2)
                    )
                    if args.emit_srt:
                        atomic_write_text(
                            srt_path, words_to_srt(words, language=args.language)
                        )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                logger.error(f"  {rel} FAILED: {err_msg}")
                summary_file.write(
                    json.dumps(
                        {"file": str(rel), "model": model_id, "error": err_msg},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                summary_file.flush()
                torch.cuda.empty_cache()
                continue

            if duration:
                total_audio_s += duration

            row = {
                "file": str(rel),
                "model": model_id,
                "language": args.language or "auto",
                "transcript_mode": args.transcript_mode,
                "duration_s": round(duration, 1) if duration is not None else None,
                "chunks": n_chunks,
                "transcript_length": len(text),
                "word_count": len(text.split()),
                "timed_words": len(words) if words is not None else None,
                "elapsed_s": round(file_elapsed, 2),
            }
            summary_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary_file.flush()

            rtfx_str = f", {duration / file_elapsed:.1f}x RT" if duration and file_elapsed > 0 else ""
            logger.info(
                f"  {rel} -> {txt_path.name} "
                f"({len(text.split())} words, {n_chunks} chunks"
                f"{f', {duration:.0f}s audio' if duration else ''}{rtfx_str})"
            )

    elapsed = time.time() - wall_start
    elapsed_str = f"{elapsed / 60:.1f} min" if elapsed > 60 else f"{elapsed:.1f}s"
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    ok_count = len(todo) - failed
    logger.info("=" * 50)
    logger.info(f"Done! {ok_count}/{len(todo)} file(s) transcribed in {elapsed_str}")
    logger.info(f"  Model: {model_id}")
    logger.info(f"  Output: {output_dir}")
    if total_audio_s > 0 and elapsed > 0:
        logger.info(f"  Audio: {total_audio_s / 60:.1f} min total")
        logger.info(f"  RTFx: {total_audio_s / elapsed:.1f}x realtime")
    logger.info(f"  Peak VRAM: {peak_gb:.2f} GB")
    logger.info(f"  Summary: {summary_path}")

    if args.verbose:
        logger.info("--- Package versions ---")
        for pkg in ["transformers", "torch", "torchaudio", "librosa", "soundfile", "huggingface-hub"]:
            try:
                logger.info(f"  {pkg}=={importlib.metadata.version(pkg)}")
            except importlib.metadata.PackageNotFoundError:
                logger.info(f"  {pkg}: not installed")

    if failed:
        logger.error(f"Failed: {failed} file(s) — see {summary_path}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("=" * 60)
        print("Audio Transcription with Cohere Transcribe 2.0 (transformers)")
        print("=" * 60)
        print("\nTranscribe audio files -> .txt (+ optional 10 ms .json timestamps and .srt).")
        print("Supports Cohere Transcribe 2 (2B) and Nano (450M) across 14 languages.")
        print()
        print("Usage:")
        print("  uv run cohere-transcribe-2.py INPUT_DIR OUTPUT_DIR [--model nano] [--timestamps]")
        print()
        print("HF Jobs (flavor, secrets and env come from [tool.hf-jobs]):")
        print("  hf jobs uv run \\")
        print("      -v hf://buckets/uv-scripts/transcription-demo/podcast:/input:ro \\")
        print("      -v hf://buckets/your-username/transcripts/podcast:/output \\")
        print("      https://huggingface.co/datasets/uv-scripts/transcription/raw/main/cohere-transcribe-2.py \\")
        print("      /input /output --timestamps")
        print()
        print("For full help: uv run cohere-transcribe-2.py --help")
        sys.exit(0)

    main()

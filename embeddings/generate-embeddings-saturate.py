# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "saturate[hf]==0.3.7",
#     "huggingface-hub>=1.20",
# ]
#
# [tool.hf-jobs]
# image = "cr.hf.co/vllm/vllm:v0.30.0"
# flavor = "a10g-small"
# timeout = "2h"
# secrets = ["HF_TOKEN"]
# env = { UV_SCRIPTS_COMPILE_CACHE = "hf://buckets/uv-scripts/compile-cache" }
# ///
"""
Generate embeddings for a text column of a Hugging Face dataset with a vLLM server, and write
them to a new dataset on the Hub.

This is the fast variant for large runs. The script starts a vLLM server on the Job's GPU and
sends it one text per request with `saturate`, which sets the number of requests in flight.
vLLM groups the requests into batches itself. For a first try, for image embeddings, or for a
model vLLM does not serve, use generate-embeddings.py (sentence-transformers) instead.

    hf jobs uv run \\
        https://huggingface.co/datasets/uv-scripts/embeddings/raw/main/generate-embeddings-saturate.py \\
        stanfordnlp/imdb your-username/imdb-embeddings --column text --max-samples 100

Measured on one A10G with 20,000 IMDb reviews of up to 300 words (one run each):
Qwen/Qwen3-Embedding-0.6B 187 rows/s, against 96 rows/s for generate-embeddings.py.
BAAI/bge-m3 276 rows/s, against 71 rows/s for generate-embeddings.py at full precision.
The server was ready 100 to 120 seconds after it started, so a run of a few hundred rows is
quicker with generate-embeddings.py.

On Jobs, the [tool.hf-jobs] header sets the cr.hf.co/vllm/vllm:v0.30.0 image, the a10g-small
flavor, a 2h timeout and the HF_TOKEN secret (`hf` CLI 1.32+). --flavor and --timeout before
the script override it.

PROMPTS: many retrieval models need a different prefix for documents and for queries. The
script embeds documents by default and picks the prefix in this order: --prompt, then the
"document" prompt the model registers in config_sentence_transformers.json, then a small table
of known families (e5, nomic), then no prefix. --query-mode uses the query side. The prefix is
logged and written to the dataset card.

LONG TEXTS: each text is cut at the model's own maximum length, which the server reports
(for example 8,192 tokens for BAAI/bge-m3). Long documents cost more to embed. Pass
--max-seq-len 512 for a shorter cut and a predictable cost; a value above the model's maximum
is lowered to it. generate-embeddings.py cuts at 512 tokens by default. The cut is logged and
written to the dataset card.

OUTPUT: one record per input row, with `id`, the text column, the embedding column, `model`,
`prompt_tokens` and `error`. A row that failed has a message in `error` and no embedding.
Run the same command again to resume: rows already written are skipped. Add --retry-errors to
try the failed rows again. A retry adds a second record for the row and keeps the old error
record, so after a --retry-errors run drop the records that have an `error`, or read the
output with `saturate.read_output`, which keeps one record per id (a success over an earlier
error).
"""
import argparse
import contextlib
import json
import os
import re
import shlex
import sys
import time
import urllib.request
import warnings

SCRIPT_URL = "https://huggingface.co/datasets/uv-scripts/embeddings/raw/main/generate-embeddings-saturate.py"
IMAGE = "cr.hf.co/vllm/vllm:v0.30.0"


def known_family_prefixes(model_id):
    """Best-effort (query_prefix, doc_prefix) for common families whose convention is
    documented in the model card but NOT registered in config_sentence_transformers.json.
    Returns None if unknown. Overridable with --prompt / --no-auto-prompt.

    Verified 2026-07-03 on HF Jobs: of e5 / nomic / bge-en / bge-m3 / Qwen3-Embedding, only
    Qwen3-Embedding registers real ST prompts; the rest ship none and rely on manual prefixes.
    """
    m = model_id.lower()
    # Instruction-style embedders (e5-*-instruct, gte-Qwen, ...): prefer the model's REGISTERED
    # prompt or an explicit --prompt; don't guess a literal prefix.
    if "instruct" in m:
        return None
    if "nomic-embed-text" in m:
        return ("search_query: ", "search_document: ")
    if "bge-m3" in m:  # bge-m3 uses no prompts
        return ("", "")
    # e5 family (e5-base/large/small, multilingual-e5-*), boundaried so e.g. "table5" or a
    # model with "e5" mid-word can't silently pick up "query:/passage:" prefixes.
    if re.search(r"(^|[/_-])e5([_-]|$)", m):
        return ("query: ", "passage: ")
    if "bge" in m and "-en" in m:  # English bge retrieval: query instruction, docs raw
        return ("Represent this sentence for searching relevant passages: ", "")
    return None


def registered_prompt(model_id, side):
    """Return the prompt the model registers for "document" or "query", or None when it has none."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        path = hf_hub_download(model_id, "config_sentence_transformers.json")
    except (HfHubHTTPError, OSError):
        return None  # the model has no such file
    with open(path) as file:
        prompts = json.load(file).get("prompts") or {}
    return prompts.get(side) or None


def choose_prefix(args):
    """Return (prefix, where it came from) for the text side this run embeds."""
    side = "query" if args.query_mode else "document"
    if args.prompt is not None:
        return args.prompt, "--prompt"
    registered = registered_prompt(args.model, side)
    if registered:
        return registered, "registered by the model"
    family = known_family_prefixes(args.model)
    if family:
        query_prefix, document_prefix = family
        return (query_prefix if args.query_mode else document_prefix), "known model family"
    return "", "none"


def model_max_tokens(endpoint, model_id):
    """Return the most tokens the server accepts for one text of this model."""
    with urllib.request.urlopen(f"{endpoint}/models", timeout=60) as response:
        served = json.load(response)["data"]
    for entry in served:
        if entry["id"] == model_id:
            return entry["max_model_len"]
    sys.exit(f"The server does not list {model_id}. It serves: {[entry['id'] for entry in served]}")


def embedding_dimension(endpoint, model_id):
    """Return the length of the model's vectors, from one request to the server."""
    request = urllib.request.Request(
        f"{endpoint}/embeddings",
        data=json.dumps({"model": model_id, "input": "dimension check"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return len(json.load(response)["data"][0]["embedding"])


def reproduce_options(args):
    """Return the options that give this dataset again, as a shell-quoted string."""
    options = ["--column", args.column, "--model", args.model]
    if args.output_column != "embeddings":
        options += ["--output-column", args.output_column]
    if args.config:
        options += ["--config", args.config]
    if args.split != "train":
        options += ["--split", args.split]
    if args.id_column:
        options += ["--id-column", args.id_column]
    if args.max_samples:
        options += ["--max-samples", str(args.max_samples)]
    if args.max_seq_len:
        options += ["--max-seq-len", str(args.max_seq_len)]
    if args.prompt is not None:
        options += ["--prompt", args.prompt]
    if args.query_mode:
        options += ["--query-mode"]
    if args.private:
        options += ["--private"]
    return " ".join(shlex.quote(option) for option in options)


def write_card(args, prefix, prefix_source, dimension, max_tokens, stats):
    """Write the dataset card, with the canonical uv-scripts reproduction section."""
    from huggingface_hub import HfApi

    on_jobs = os.environ.get("HF_JOB_ID") is not None
    flavor = os.environ.get("HF_JOB_FLAVOR", "")
    origin = (
        "Produced on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)"
        + (f" (`{flavor}`)" if flavor else "")
    ) if on_jobs else "Generated"
    jobs_tag = "\n- hf_jobs" if on_jobs else ""
    side = "query" if args.query_mode else "document"
    prefix_line = f"`{prefix}` ({prefix_source})" if prefix else "(none)"
    # A resumed run processes only the rows that were missing, so the card gives both counts.
    earlier = f", {stats.rows_done_prior} already written by an earlier run" if stats.rows_done_prior else ""
    card = (
        f"---\ntags:\n- embeddings\n- uv-script\n- generated{jobs_tag}\n---\n\n"
        f"# {args.output_dataset}\n\n"
        f"Embeddings of [`{args.input_dataset}`](https://huggingface.co/datasets/{args.input_dataset}) "
        f"column `{args.column}`, made with a vLLM server.\n\n"
        f"- Model: [`{args.model}`](https://huggingface.co/{args.model}) (dim {dimension})\n"
        f"- Column: `{args.output_column}`, normalized\n"
        f"- Prompt prepended ({side} side): {prefix_line}\n"
        f"- Texts cut at {max_tokens} tokens\n"
        f"- Rows in the last run: {stats.rows_processed} embedded, {stats.rows_failed} failed{earlier}. "
        f"A failed row has a message in `error`.\n\n"
        f"## Reproduction\n\n"
        f"{origin} with the [`generate-embeddings-saturate.py`]({SCRIPT_URL}) recipe "
        f"from [uv-scripts](https://huggingface.co/uv-scripts). Run it yourself:\n\n"
        f"```bash\nhf jobs uv run {SCRIPT_URL} \\\n"
        f"    {args.input_dataset} <output-dataset> {reproduce_options(args)}\n```\n"
    )
    HfApi().upload_file(
        path_or_fileobj=card.encode(), path_in_repo="README.md",
        repo_id=args.output_dataset, repo_type="dataset",
    )


def main():
    parser = argparse.ArgumentParser(description="Embed a text column with a vLLM server via saturate")
    parser.add_argument("input_dataset", help="Input dataset ID on the Hugging Face Hub")
    parser.add_argument("output_dataset", help="Output dataset ID (created if missing)")
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B", help="An embedding model that vLLM serves")
    parser.add_argument("--column", default="text", help="Text column to embed")
    parser.add_argument("--output-column", default="embeddings", help="Name of the embedding column in the output (default: embeddings)")
    parser.add_argument("--config", default=None, help="Dataset config name")
    parser.add_argument("--split", default="train", help="Dataset split to read (default: train)")
    parser.add_argument("--id-column", default=None, help="Column to use as the row id (default: the row's position)")
    parser.add_argument("--max-samples", type=int, default=None, help="Embed only the first N rows (for testing)")
    parser.add_argument("--max-seq-len", type=int, default=None,
                        help="Cut each text at this many tokens (default: the model's own maximum)")
    parser.add_argument("--prompt", default=None,
                        help="Prefix to put before every text, such as 'passage: '. Pass '' for no prefix.")
    parser.add_argument("--query-mode", action="store_true", help="Embed the texts as queries, not documents")
    parser.add_argument("--private", action="store_true",
                        help="Require a private output dataset: refuse an existing public repo")
    parser.add_argument("--retry-errors", action="store_true", help="Try again the rows whose only record is an error")
    args = parser.parse_args()

    import pyarrow as pa
    from huggingface_hub import HfApi
    from saturate import Engine, dataset_rows, pump

    api = HfApi()
    if args.private:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            existing = api.dataset_info(args.output_dataset)
        except GatedRepoError:
            raise
        except RepositoryNotFoundError:
            existing = None  # create_repo below makes a missing output private
        if existing is not None and existing.private is not True:
            sys.exit(
                f"{args.output_dataset} already exists and is public; --private cannot change an "
                "existing repo's visibility. Choose a new output dataset or make that repo private."
            )

    prefix, prefix_source = choose_prefix(args)
    print(f"Prompt prefix: {prefix!r} ({prefix_source})", file=sys.stderr)

    if args.id_column is None:
        ids = "index"
    elif args.id_column in ("index", "content"):
        # saturate reads these two names as id strategies, so a column with one of them
        # needs a callable. It returns the raw value, so saturate still refuses a null id.
        def ids(example):
            return example[args.id_column]
    else:
        ids = args.id_column

    api.create_repo(args.output_dataset, repo_type="dataset", private=args.private, exist_ok=True)
    if args.private and api.dataset_info(args.output_dataset).private is not True:
        sys.exit(f"Cannot confirm {args.output_dataset} is private; choose another output repo.")
    rows = dataset_rows(
        args.input_dataset, config=args.config, split=args.split,
        columns=[args.column], ids=ids, limit=args.max_samples,
    )

    cut = {"max_tokens": None}  # set once the server reports the model's maximum

    def to_request(row):
        return {
            "model": args.model,
            "input": prefix + (row[args.column] or ""),
            "truncate_prompt_tokens": cut["max_tokens"],
        }

    # Declared, so a part holding only error rows has the same columns as the rest.
    schema = pa.schema([
        ("id", pa.string()), ("error", pa.string()), (args.column, pa.string()),
        (args.output_column, pa.list_(pa.float32())), ("model", pa.string()), ("prompt_tokens", pa.int64()),
    ])  # fmt: skip
    def parse(row, body):
        return {
            args.column: row[args.column],
            args.output_column: body["data"][0]["embedding"],
            "model": args.model,
            "prompt_tokens": (body.get("usage") or {}).get("prompt_tokens"),
        }

    # The readiness check sends one embedding request, so the server is known to embed before the run starts.
    engine = Engine(
        args.model, engine="vllm", extra_args=["--runner", "pooling"],
        ready_route="/embeddings", ready_payload={"model": args.model, "input": "ready"},
    )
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
                key = default_key("vllm", args.model, image=IMAGE)
                stack.enter_context(compile_cache(location, engine="vllm", key=key, save=False))
            except Exception as exc:  # opt-in cache must never break the run
                print(f"warning: UV_SCRIPTS_COMPILE_CACHE skipped: {exc}", file=sys.stderr)
        with engine as endpoint:
            model_maximum = model_max_tokens(endpoint, args.model)
            cut["max_tokens"] = min(args.max_seq_len or model_maximum, model_maximum)
            print(f"Texts are cut at {cut['max_tokens']} tokens (the model's maximum is {model_maximum})", file=sys.stderr)
            dimension = embedding_dimension(endpoint, args.model)
            started = time.monotonic()
            stats = pump(
                rows, to_request, parse, endpoint, f"hf://datasets/{args.output_dataset}/data",
                route="/embeddings", retry_errors=args.retry_errors, schema=schema,
            )
            elapsed = time.monotonic() - started

    write_card(args, prefix, prefix_source, dimension, cut["max_tokens"], stats)
    print(
        f"https://huggingface.co/datasets/{args.output_dataset} "
        f"({stats.rows_processed} ok, {stats.rows_failed} error rows, "
        f"{stats.rows_processed / max(elapsed, 1e-6):.0f} rows/s, dim {dimension})",
        file=sys.stderr,
    )
    print("GENERATE_EMBEDDINGS_SATURATE " + stats.to_json(), flush=True)
    if stats.rows_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

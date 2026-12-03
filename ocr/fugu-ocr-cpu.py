# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "fugu-ocr>=0.1.2",
#     "datasets>=3.1.0",
#     "huggingface-hub>=0.34",
#     "pyarrow",
#     "pillow",
# ]
#
# [tool.hf-jobs]
# flavor = "cpu-upgrade"
# timeout = "4h"
# secrets = ["HF_TOKEN"]
# ///
"""
OCR page images or PDFs with Fugu OCR (https://github.com/fugu-ai/fugu-ocr) on Hugging Face Jobs.
Model: https://huggingface.co/fugu-ai/fugu-ocr (PolyForm Internal Use 1.0.0 or PolyForm Noncommercial 1.0.0).
Upstream copy of this recipe: https://github.com/fugu-ai/fugu-ocr/tree/main/deploy/hf_jobs

This file is the CPU recipe: the small reader, no PyTorch (clean, born-digital pages; about 2-6 pages a second on 8 cores).
fugu-ocr.py is the same script for GPUs: the full reader, for scans and wherever every figure matters.

  hf jobs uv run https://huggingface.co/datasets/uv-scripts/ocr/raw/main/fugu-ocr-cpu.py INPUT_DATASET OUTPUT_DATASET

INPUT_DATASET is one of
  - a Hub dataset of page images (column --image-column, default "image"), as the other OCR recipes take;
  - a Hub dataset repo holding PDF files (--pdfs): each PDF is read whole, one output row per page. A page's own text is
    taken where a spot check against the picture agrees; its pictures, and pages without usable text, are OCR'd
    (each line's "source" in fugu_ocr says "pdf" or "pixels"). --ocr-only reads every page from its picture;
  - a local folder of images or PDFs (when running with `uv run` on your own machine).
OUTPUT_DATASET is a Hub dataset repo (created if missing), or a local folder.

Output: `data/shard-<i>-of-<N>/part-<k>.parquet`, rows
  {id, page, markdown, fugu_ocr, error}
  id        the input row's index ("<split>:<row>") or the PDF's path in the repo
  page      1 for an image; the page number for a PDF
  markdown  the page's text (plain text; a table row's label and figures on one line), name set by --output-column
  fugu_ocr  the page's full record as JSON: lines with boxes in PDF points from the top-left corner, confidences,
            table rows, and with --charts the values of charts drawn in the PDF (beta)
  error     empty, or why the page or document could not be read
`datasets.load_dataset(OUTPUT_DATASET, data_dir="data")` reads every part. Re-running the same command skips parts that
are already there, so a job that stopped can simply be started again.

Many jobs at once: --shard i/N gives job i (0-based) every N-th piece of the input, so N jobs started side by side
read the whole input once between them, e.g. in bash:
  for i in $(seq 0 19); do hf jobs uv run --detach https://huggingface.co/datasets/uv-scripts/ocr/raw/main/fugu-ocr-cpu.py INPUT_DATASET OUTPUT_DATASET --shard $i/20; done
Smoke test first with --max-samples 20.
"""
import argparse, concurrent.futures, io, json, os, queue, re, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path

READER = "small"         # fugu-ocr.py: "full"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def shard_arg(s):
    i, n = (int(x) for x in s.split("/"))
    if not 0 <= i < n: raise argparse.ArgumentTypeError("--shard i/N needs 0 <= i < N")
    return i, n


def pieces(args):
    """(id, kind, payload) for this job's share of the input, in order; kind is "image" (bytes) or "pdf" (path)."""
    i, n = args.shard
    src = args.input
    if os.path.isdir(src):                                   # a local folder
        files = sorted(p for p in Path(src).rglob("*") if p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg"))
        for k, p in enumerate(files):
            if k % n == i: yield str(p.relative_to(src)), "pdf" if p.suffix.lower() == ".pdf" else "image", p
        return
    if args.pdfs:                                            # a Hub repo of PDF files
        from huggingface_hub import HfApi, hf_hub_download
        files = sorted(f for f in HfApi().list_repo_files(src, repo_type="dataset") if f.lower().endswith(".pdf"))
        for k, f in enumerate(files):
            if k % n == i: yield f, "pdf", (lambda f=f: Path(hf_hub_download(src, f, repo_type="dataset")))
        return
    from datasets import load_dataset, Image as HFImage      # a Hub dataset of images, streamed
    ds = load_dataset(src, args.config, split=args.split, streaming=True)
    try: ds = ds.cast_column(args.image_column, HFImage(decode=False))   # raw bytes: no decode and re-encode
    except Exception: pass
    by_file = ds.n_shards >= n                               # each job streams only its own files of the dataset
    if by_file: ds = ds.shard(num_shards=n, index=i)
    elif n > 1: log(f"the dataset has {ds.n_shards} file(s), fewer than {n} jobs: every job streams all of it and keeps one row in {n}")
    for k, row in enumerate(ds):
        if by_file or k % n == i:
            yield f"{args.split}:{i}/{n}:{k}" if by_file else f"{args.split}:{k}", "image", image_bytes(row[args.image_column])


def image_bytes(im):
    """A dataset image cell -> encoded bytes: {"bytes", "path"} when not decoded, a PIL image when it was."""
    if isinstance(im, dict): return im.get("bytes") or Path(im["path"]).read_bytes()
    if isinstance(im, (bytes, bytearray)): return bytes(im)
    out = io.BytesIO(); im.save(out, "PNG"); return out.getvalue()


def cpus():
    """Cores this container may use: its cgroup quota, else its CPU affinity. os.cpu_count() gives the host's (64 on a
    cpu-upgrade job that has 8), which started a reader process per pair of the host's cores."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max": return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError): pass
    try:
        q, per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read()), int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0: return max(1, q // per)
    except (OSError, ValueError): pass
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1


def ram_gb():
    """Memory this container may use (its cgroup limit, else the machine's), in GiB."""
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(f).read().strip()
            if v.isdigit() and int(v) < 1 << 50: return int(v) / 2**30
        except OSError: pass
    try: return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError): return 16.0


def gpu_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0]) / 1024
    except Exception: return None


def to_pdf(data):
    """Page picture bytes -> a one-page PDF (the reader takes PDFs); any image format Pillow opens."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    dpi = im.info.get("dpi", (0, 0))[0]
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        rgba = im.convert("RGBA"); im = Image.new("RGB", rgba.size, "white"); im.paste(rgba, mask=rgba.getchannel("A"))
    out = io.BytesIO()
    im.convert("L" if im.mode in ("1", "L") else "RGB").save(out, "PDF", resolution=float(dpi) if 50 <= dpi <= 1200 else 200.0)
    return out.getvalue()


def prepare(chunk, work):
    """Write one chunk's pages into `work` as PDFs (CPU work, done while the reader reads the chunk before); -> names."""
    work.mkdir(parents=True, exist_ok=True); names = {}
    for j, (pid, kind, payload) in enumerate(chunk):
        try:
            if kind == "image":
                data = payload.read_bytes() if isinstance(payload, Path) else payload
                (work / f"{j:06d}.pdf").write_bytes(to_pdf(data))
            else:
                src = payload() if callable(payload) else payload
                os.symlink(Path(src).resolve(), work / f"{j:06d}.pdf")
            names[j] = pid
        except Exception as e:
            names[j] = (pid, f"could not prepare the page: {e!r}"[:300])
    return names


def read_chunk(chunk, names, args, work):
    """Read one prepared chunk with the fugu-ocr command (models load once per process); -> output rows."""
    files = [work / f"{j:06d}.pdf" for j, v in names.items() if isinstance(v, str)]
    procs = max(1, min(args.procs, len(files))) if files else 0
    exe = str(Path(sys.executable).with_name("fugu-ocr"))
    flags = ["--reader", READER] + ([] if args.ocr_only else ["--text-layer=fast"]) + (["--threads", str(args.threads)] if args.threads else []) + (["--workers", str(args.workers)] if args.workers else [])
    running = []
    for p in range(procs):                                   # several reader processes on a CPU; one on a GPU (it has its own workers)
        lst = work / f"list{p}.txt"; lst.write_text("".join(f"{f}\n" for f in files[p::procs]))
        running.append(subprocess.Popen([exe, "--file-list", str(lst), "--output-dir", str(work / "out")] + flags,
                                        stdout=subprocess.DEVNULL, stderr=open(work / f"err{p}.txt", "w")))
    for r in running: r.wait()
    rows = []
    for j, v in names.items():
        if not isinstance(v, str):
            rows.append({"id": v[0], "page": 0, "markdown": "", "fugu_ocr": "", "error": v[1]}); continue
        out = work / "out" / f"{j:06d}.jsonl"
        if not out.exists():
            err = " ".join((work / f"err{p}.txt").read_text()[-300:] for p in range(procs)).strip()
            rows.append({"id": v, "page": 0, "markdown": "", "fugu_ocr": "", "error": f"not read: {err[-300:]}"}); continue
        lines = out.read_text(encoding="utf-8").splitlines()
        if args.charts and chunk[j][1] == "pdf":            # the batch command does not add charts; the package's chart reader does, as fugu-ocr --charts
            try:
                from fugu_ocr import charts
                lines = [b.decode("utf-8") for b in charts.add([s.encode("utf-8") for s in lines], str(work / f"{j:06d}.pdf"))]
            except Exception as e:
                log(f"{v}: charts not added: {e!r}"[:300])
        for line in lines:
            rec = json.loads(line)
            rows.append({"id": v, "page": rec.get("page", 1), "markdown": rec.get("text", ""), "fugu_ocr": line, "error": ""})
    return rows


class Sink:
    """Parquet parts in a Hub dataset repo or a local folder; knows which parts exist, so a re-run skips them."""
    def __init__(self, target, private, prefix):
        self.local = os.path.exists(target) or not re.fullmatch(r"[\w.-]+/[\w.-]+", target)     # "user/name" -> the Hub
        self.target, self.prefix = target, prefix
        if self.local:
            Path(target, prefix).mkdir(parents=True, exist_ok=True); self.done = {p.name for p in Path(target, prefix).glob("*.parquet")}
        else:
            from huggingface_hub import HfApi
            self.api = HfApi(); self.api.create_repo(target, repo_type="dataset", private=private, exist_ok=True)
            self.done = {Path(f).name for f in self.api.list_repo_files(target, repo_type="dataset") if f.startswith(prefix + "/")}

    def put(self, name, rows, column):
        import pyarrow as pa, pyarrow.parquet as pq
        cols = ["id", "page", "markdown", "fugu_ocr", "error"]
        t = pa.table({(column if c == "markdown" else c): [r[c] for r in rows] for c in cols})
        if self.local: pq.write_table(t, Path(self.target, self.prefix, name)); return
        buf = io.BytesIO(); pq.write_table(t, buf)
        self.api.upload_file(path_or_fileobj=buf.getvalue(), path_in_repo=f"{self.prefix}/{name}", repo_id=self.target,
                             repo_type="dataset", commit_message=f"fugu-ocr: {self.prefix}/{name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Hub dataset of page images, Hub repo of PDFs (with --pdfs), or a local folder")
    ap.add_argument("output_dataset", help="Hub dataset repo for the results (created if missing), or a local folder")
    ap.add_argument("--image-column", default="image", help="column holding the page image (default: image)")
    ap.add_argument("--config", default=None, help="dataset config name")
    ap.add_argument("--split", default="train", help="dataset split (default: train)")
    ap.add_argument("--pdfs", action="store_true", help="the input repo holds PDF files: read each PDF whole")
    ap.add_argument("--output-column", default="markdown", help="name of the text column (default: markdown)")
    ap.add_argument("--max-samples", type=int, default=None, help="stop after this many images or PDFs (a smoke test)")
    ap.add_argument("--shard", type=shard_arg, default=(0, 1), metavar="i/N", help="this job's share when N jobs run side by side (default 0/1)")
    ap.add_argument("--chunk-size", type=int, default=None, help="images or PDFs per output part (default: 1000 on a GPU, 200 on a CPU, so fetching overlaps reading)")
    ap.add_argument("--ocr-only", action="store_true", help="read every page from its picture; by default a PDF page's own text is taken "
                    "where a spot check against the picture agrees, and only its pictures and the pages without usable text are OCR'd")
    ap.add_argument("--charts", action="store_true", help="also read charts drawn in the PDFs (beta; PDF input only)")
    ap.add_argument("--procs", type=int, default=None, help="reader processes (default: 1 on a GPU, one per 2 cores on a CPU)")
    ap.add_argument("--threads", type=int, default=None, help="threads per reader process (default: 2 on a CPU)")
    ap.add_argument("--workers", type=int, default=None, help="GPU reader's worker processes (default: by cores, memory and GPU memory)")
    ap.add_argument("--private", action="store_true", help="create the output dataset as private")
    args = ap.parse_args(argv)
    cores = cpus()
    if args.procs is None: args.procs = 1 if READER == "full" else max(1, cores // 2)
    if args.threads is None and READER == "small": args.threads = 2
    if args.chunk_size is None: args.chunk_size = 1000 if READER == "full" else 200
    ram, gpu = ram_gb(), gpu_gb()
    if READER == "full" and not gpu and sys.platform != "darwin":         # on a Mac the full reader uses the Apple GPU
        sys.exit("fugu-ocr.py needs an NVIDIA GPU (for example --flavor l4x1): the full reader takes about 11 s a page on a "
                 "CPU. For CPUs use fugu-ocr-cpu.py, the small reader.")
    if args.workers is None and READER == "full" and gpu:    # each worker holds its own models: about 4 GiB of RAM and 5 GiB of GPU memory;
        args.workers = max(1, min(8, cores - 1, int(ram // 4.5), int(gpu // 5)))     # one core stays free to prepare pages
    i, n = args.shard; sink = Sink(args.output_dataset, args.private, f"data/shard-{i:05d}-of-{n:05d}")
    log(f"fugu-ocr {READER} reader; shard {i}/{n}; {cores} cores, {ram:.0f} GiB RAM" + (f", {gpu:.0f} GiB GPU, {args.workers} workers" if gpu else f", {args.procs} reader process(es)")
        + f"; {len(sink.done)} parts already done")
    # Three stages that overlap, so the reader never waits: a thread fetches and prepares the next chunk, the main
    # thread reads the current one, and a second thread uploads the one before.
    t0 = time.time(); pages = docs = errors = 0
    with tempfile.TemporaryDirectory() as tmp:
        ready = queue.Queue(maxsize=1)

        def produce():
            try:
                chunk, k = [], 0
                t = time.time()
                def hand_over(chunk, k):
                    nonlocal t
                    name, work = f"part-{k:05d}.parquet", Path(tmp, f"c{k}")
                    names = None if name in sink.done else prepare(chunk, work)
                    ready.put((name, chunk, work, names, time.time() - t)); t = time.time()     # fetch + prepare time of this chunk
                for m, piece in enumerate(pieces(args)):
                    if args.max_samples is not None and m >= args.max_samples: break
                    chunk.append(piece)
                    if len(chunk) == args.chunk_size: hand_over(chunk, k); chunk, k = [], k + 1
                if chunk: hand_over(chunk, k)
                ready.put(None)
            except BaseException as e:
                ready.put(e)

        def upload(name, rows, line):
            u = time.time(); sink.put(name, rows, args.output_column); log(line.replace("{upload}", f"{time.time() - u:.0f}"))

        threading.Thread(target=produce, daemon=True).start()
        uploads = concurrent.futures.ThreadPoolExecutor(max_workers=1); pending = []
        while True:
            w = time.time(); item = ready.get(); waited = time.time() - w          # the reader idle, waiting for pages
            if item is None: break
            if isinstance(item, BaseException): raise item
            name, chunk, work, names, fetched = item
            if names is None: log(f"{name}: already there, skipped"); continue
            r = time.time(); rows = read_chunk(chunk, names, args, work); read_s = time.time() - r; shutil.rmtree(work, ignore_errors=True)
            pages += sum(1 for r in rows if not r["error"]); errors += sum(1 for r in rows if r["error"]); docs += len(chunk)
            el = time.time() - t0
            pending.append(uploads.submit(upload, name, rows, f"{name}: {len(chunk)} inputs, {len(rows)} rows (fetch+prepare {fetched:.0f} s, reader waited {waited:.0f} s, read {read_s:.0f} s = {len(rows) / max(read_s, 1e-9):.2f} pages/s, upload {{upload}} s); "
                                          f"total {pages} pages in {el:.0f} s ({pages / max(el, 1e-9):.2f} pages/s), {errors} errors"))
        for f in pending: f.result()                            # an upload that failed fails the job, so a re-run redoes that part
    log(f"done: {docs} inputs, {pages} pages, {errors} errors, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    # Leave as soon as the work is written: a dataset stream given up early (--max-samples) keeps a download thread
    # alive that would hold the process, and a paid job, open until its timeout.
    try:
        main(); code = 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, (int, type(None))): print(e.code, file=sys.stderr)
    except BaseException:
        import traceback; traceback.print_exc(); code = 1
    sys.stdout.flush(); sys.stderr.flush(); os._exit(code)

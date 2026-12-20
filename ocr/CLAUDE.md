# OCR Scripts — Development Notes

Dev notes for the `ocr/` recipes: the **conventions** to follow, the **per-script gotchas** (the
"why" behind each script's quirks), and the **internal tooling**. Runnable examples live in each
script's docstring and `README.md`; benchmark result tables live in `OCR-BENCHMARK.md`.

- [Conventions & invariants](#conventions--invariants) — read before adding/changing a recipe
- [Script status](#script-status) · [Per-script gotchas](#per-script-gotchas)
- [Internal tooling](#internal-tooling) · [Deferred / tracked](#deferred--tracked) · [Change log](#change-log)

---

## Conventions & invariants

Read this before adding or changing a recipe. Each rule maps to a failure we've actually hit; the
planned **self-review skill** (see [Deferred](#deferred--tracked)) just enforces this list.

- **Catalog entry.** Adding or changing a recipe means updating [`models.json`](./models.json)
  (script → model, params, backend, image pins, language claim) and, if the language claim
  changed, [LANGUAGES.md](./LANGUAGES.md). Language fields record what the **model card claims**
  (with an evidence level), never inferred coverage. Hand-maintained for now; if drift becomes a
  problem, the follow-up is generating the README table from the JSON.
- **Model-card fidelity.** Default prompts, sampling and processor settings come from the model
  card or official client — cite the exact source in a comment (e.g. `# glmocr/config.py
  PageLoaderConfig`), or say "card gives none" if upstream is silent. Upstream-locked values stay
  locked; expose only the knobs upstream sanctions. Deliberate deviations go in the docstring with
  the why. Benchmark before overriding a card value that looks wrong (e.g. hunyuan-1.5
  `repetition_penalty` on tables, [#85](https://github.com/davanstrien/uv-scripts/issues/85))
  — never silently "improve" it. Docstring/card claims (params, scores, languages) must match the
  card too.
- **Self-contained single file.** Each recipe is one PEP 723 UV script runnable from a raw URL
  (`hf jobs uv run <url>`). No shared *importable local* module (the job env only gets the one file).
  Extra pip deps are fine — **pin them**. A heavy/stable/shared subsystem may become an opt-in *package*
  dep (e.g. bucket I/O → `bucketbag`, [#67](https://github.com/davanstrien/uv-scripts/issues/67)),
  never a local import. Recipes = inline; internal tooling may share freely.
- **GPU + output.** Check `torch.cuda.is_available()` and exit clearly if absent. Write to the Hub
  (`push_to_hub`) or a bucket (`-v hf://…`), never bare local paths (Jobs disk is ephemeral; local *input*
  dirs mount via `-v ./dir:/mnt`, synced to a bucket automatically).
- **vLLM image + fail-fast preflight.** If the model's arch isn't in a stable vLLM wheel, **omit
  `vllm`/`torch` from deps** and run on the pinned `vllm/vllm-openai` image via
  `--image … --python … -e PYTHONPATH=…`; add a preflight that `sys.exit(1)`s naming the exact flags
  (surya-class — see gotchas). Pinned-image scripts: `surya-ocr` (`:v0.20.1`, **site-packages**),
  `nanonets-ocr2` (`:v0.10.2`), `unlimited-ocr` (`:unlimited-ocr`), `deepseek-ocr2`/`glm-ocr` (nightly).
- **Pins are temporary.** An image/version pin (`:v0.10.2`, `:v0.20.1`, a nightly, `surya-ocr==0.20.0`,
  …) is a workaround for a *current* ecosystem gap — a decode regression, an arch not yet in a stable
  wheel, a resolver backtrack. In the recipe, record **why** the pin exists and **what would loosen it**
  (e.g. "move back to the default image when a newer vLLM ships a Qwen2.5-VL decode fix"; "drop the
  nightly once the arch lands in a stable release"). Re-test periodically and relax when the gap closes —
  that's what the `maintain-recipes` skill is for; prefer floors over exact pins once you can.
  This applies to **active** recipes. **Frozen** recipes (superseded or little used) pin image digest,
  package cutoff and model revision on purpose and get fixes only when they break — see
  [MAINTAINING.md](https://github.com/davanstrien/uv-scripts/blob/main/MAINTAINING.md).
- **Env guards on the bare image.** Set `VLLM_USE_FLASHINFER_SAMPLER=0` (and `VLLM_USE_DEEP_GEMM=0`
  for nightly vLLM) **before** importing `vllm` — both JIT paths need `nvcc`, which the bare uv image lacks.
- **Context-length invariant.** `--max-tokens` ≤ `--max-model-len` ≤ the model's real max context
  (`config.json` `max_position_embeddings`; VLMs → `text_config`, mind `rope_scaling`). vLLM refuses to
  start if `max_model_len` is over (we don't set `VLLM_ALLOW_LONG_MAX_MODEL_LEN`); output can't fit if
  `max_tokens` > `max_model_len`. Check:
  `curl -s https://huggingface.co/<model>/raw/main/config.json | python -c "import json,sys;c=json.load(sys.stdin);t=c.get('text_config',c);print(t.get('max_position_embeddings'),t.get('rope_scaling'))"`.
- **Output-column collision guard.** Every recipe that adds an output column calls
  `ensure_output_columns_free(dataset, [cols], overwrite)` (or the inline sink guard for pp-*) so it
  fails fast instead of duplicating/clobbering an input column; `--overwrite` opts into replacing it.
  Default `--output-column` is `markdown` (never a bare `text`). ([#66](https://github.com/davanstrien/uv-scripts/pull/66))
- **Bound large images.** Full-page recipes cap input pixels / resize, or size `max_model_len` to fit —
  a 7–9 MP page is ~14k image tokens. Prefer bounding the input (deterministic) over a giant context;
  don't auto-size `max_model_len` from images (it's fixed at engine init, before images are seen).
- **Dep sanity.** No stale version *caps* that drag a transitive lib back — e.g. `pyarrow<18` forced an
  old `datasets` lacking the `Json` feature → `load_dataset` crashed (the glm-ocr bug). Use floors, not ceilings.
  **Exception: image limits.** On a pinned image the image's copy of a shared package wins over uv's, so a
  cap that encodes what the image ships is correct (e.g. `datasets<5.1` because 5.1 needs
  `huggingface_hub>=1.31` and images before v0.30 ship older). Comment the reason next to the cap
  ([MAINTAINING.md](https://github.com/davanstrien/uv-scripts/blob/main/MAINTAINING.md), "Image-mode recipes").
- **Error signalling (known gap).** Scripts currently write sentinels (`[OCR ERROR]`, `[SURYA GENERATE
  ERROR]`) *into* the output column, so partial failures are silent. A companion `ocr_error` status
  column is the deferred fix (see [Deferred](#deferred--tracked)).

---

## Script status

Legend: ✅ production-ready · ⚠️ works only with a required pinned image · 🧪 experimental/on-hold.
"+image" = needs a `--image vllm/vllm-openai:<tag>` override (not the default uv image).

| Script | | Backend | Flavor | Note |
|--------|--|---------|--------|------|
| `deepseek-ocr-vllm.py` | ✅ | vLLM (stable) | l4x1 | `NGramPerReqLogitsProcessor` anti-repeat |
| `deepseek-ocr2-vllm.py` | ✅ | vLLM (nightly) | l4x1 | arch needs nightly; `addict`+`matplotlib` deps |
| `lighton-ocr2.py` | ✅ | vLLM | a100-large / l4x1 | resize 1540px; `--max-model-len` 16384 |
| `lighton-ocr3-bucket.py` | ✅ | vLLM `:v0.30.0` | a10g-small | `hf://buckets/...` or dir → `.md` (+ `.json` blocks in grounding); bucket I/O via `bucketbag` v0.3.1 (no mount); `.jp2` via imagecodecs; resume-by-skip; failed pages write nothing |
| `lighton-ocr3.py` | ✅ | vLLM `:v0.30.0` | a10g-small | 4B/0.8B Qwen3.5; resize 2048px; `--mode grounding` → `layout_blocks`; pinned upstream `lightonocr` client dep — see gotcha |
| `lighton-ocr3-live.py` | 🧪 | saturate + vLLM `:v0.30.0` | rtx-pro-6000 | experimental: `lighton-ocr3-saturate.py` + `--live-port` page (finished pages at the run's pace; `?view=single`) |
| `paddleocr-vl-1.5.py` | ✅ | transformers | l4x1 | not vLLM (server-only upstream); single-image |
| `paddleocr-vl-1.6.py` | ✅ | vLLM | l4x1 | smart-resize ~1M px; SOTA OmniDocBench |
| `paddleocr-vl-1.8.py` | ✅+image | PaddleOCR 3.8 + vLLM `:v0.34.0` (`cr.hf.co`) | a10g-small | official 2-stage pipeline (`PP-DocLayoutV4` + `vllm serve` via `/opt/paddle` cu129 venv); headings, HTML tables, `--keep-labels`, `--use-layout-deform`, `--save-blocks` |
| `paddleocr-vl.py` | ✅ | vLLM | l4x1 | |
| `dots-ocr.py` | ✅ | vLLM (stable) | l4x1 | `--max-model-len` 32768; no internal resize |
| `dots-ocr-1.5.py` | ✅ | vLLM 0.17.1 | l4x1 | see gotcha (`content_format`, mirror, bbox space) |
| `glm-ocr.py` | ✅ | vLLM (nightly) | l4x1 | `VLLM_USE_DEEP_GEMM=0`; no pyarrow cap |
| `ovis-ocr2.py` | ✅ | vLLM (stable ≥0.22.1) | l4x1 / a10g-small | `gdn_prefill_backend="triton"` (card); card-exact prompt via `enable_thinking=False` template + `llm.generate`; `<img>` region tags filtered by default (`--keep-image-tags`) |
| `xiaomi-ocr-0-saturate.py` | ✅ | vLLM or SGLang + saturate | a10g-small / rtx-pro-6000 | single-stage only; OTSL→HTML + math delimiters vendored from upstream; `max_tokens` 12000 to fit the 16384 context; default `Auto()` window |
| `glm-ocr-v2.py` | 🧪 | vLLM (nightly) | l4x1 | CommitScheduler incremental — on hold (see Deferred) |
| `nanonets-ocr.py` | ✅ | vLLM | a10g-small | `--max-model-len` 32768 (`--max-tokens` 15000) |
| `nanonets-ocr2.py` | ⚠️+image | vLLM `:v0.10.2` | a10g-small | Qwen2.5-VL ≥0.11 regression → pure `!` |
| `unlimited-ocr-vllm.py` | ✅+image | vLLM `:unlimited-ocr` | l4x1 | single-image; multi-page → serve |
| `unlimited-ocr2.py` | ✅+image | SGLang (Baidu wheel) on `lmsysorg/sglang:v0.5.20-cu130` | rtx-pro-6000 | 16-page windows; ≥48 GB GPU |
| `unlimited-ocr2-saturate.py` | 🧪+image | same | rtx-pro-6000 | tuned/experimental: repair pass, JP2 fast decode, PDFs |
| `unlimited-ocr2-live.py` | 🧪+image | same | rtx-pro-6000 | experimental: minimal script + `--live-port` dashboard (streams the page being read) |
| `hpd-parsing-saturate.py` | 🧪+image | saturate + Paddle's vLLM fork on `cr.hf.co/uv-scripts/hpd-parsing-vllm` (vendor image + uv) | l4x1 | `markdown` + `hpd_blocks` + `looped_blocks` — see gotcha |
| `minicpm-ocr.py` | 🧪+image | in-job vLLM nightly + minicpm-ocr SDK on `cr.hf.co/uv-scripts/minicpm-ocr` | a10g-large | vendor pipeline; custom public image; dataset **or** bucket I/O (bucketbag), `markdown_status` |
| `surya-ocr.py` | ✅+image | vLLM `:v0.20.1` | l4x1 | offline backend inject; site-packages PYTHONPATH |
| `surya-ocr-bucket.py` | ✅+image | vLLM `:v0.20.1` | l4x1 | bucket I/O; pin `surya-ocr==0.20.0` |
| `lift-extract.py` | ✅ | hf / vLLM | a100-large | schema-constrained extraction; naming gotcha |
| `nuextract3.py`, `lfm2-extract.py`, `lfm2-vl-extract.py` | ✅ | vLLM | l4x1 | structured extraction |
| `hunyuan-ocr.py` | ✅ | vLLM | l4x1 | **1.0, revision-pinned** (root repo became 1.5 in-place); `transformers<5.13` cap — see gotcha |
| `hunyuan-ocr-1.5.py` | ✅ | vLLM | l4x1 | tracks repo root (=1.5); task-locked prompts; `transformers<5.13` cap — see gotcha |
| `rolm-ocr.py`, `smoldocling-ocr.py`, `numarkdown-ocr.py`, `qianfan-ocr.py`, `firered-ocr.py`, `abot-ocr.py`, `dots-mocr.py` | ✅ | vLLM | varies | see `README.md` for flags |
| `olmocr2-vllm.py` | ✅ | vLLM `:v0.29.0` | a10g-small | frozen 2026-12-20 (superseded by `lighton-ocr3.py`) — see README |
| `falcon-ocr.py`, `falcon-ocr-bucket.py` | ✅ | falcon-perception | a10g-small | **v1, revision-pinned** (root repo became v1.5 in place); `falcon-ocr.py` frozen — see gotcha |
| `falcon-ocr-1.5.py` | ✅ | falcon-perception | a10g-small | v1.5 release head, revision-pinned; active — see gotcha |
| `pp-ocrv6.py`, `pp-doclayout.py` | ✅+image | PaddleOCR 3.8 / PaddleX (`cr.hf.co/uv-scripts/paddleocr:3.8-cu129`, cu129) | t4-small | classical det+rec / layout; shared cu129 image (T4/A10G/Blackwell); dataset **or** bucket I/O |
| `tesseract-ocr.py` | ✅+image | Tesseract 5 (`cr.hf.co/uv-scripts/tesseract:5-bookworm`, CPU) | cpu-upgrade | classical CPU baseline; Tesseract 5.3 + 9 packs (`eng/deu/fra/ita/lat/nld/osd/por/spa`) preinstalled, apt fallback for other `--lang` |
| `ocria-nano.py` | 🧪 | LiteParse (CPU) | cpu-upgrade | 8.1M-param det+rec+layout pipeline; no GPU path; modified OpenRAIL-M weights |

**License note:** Surya and `lift` ship code as Apache-2.0 but **weights under a modified OpenRAIL-M**
(research/personal/<$5M, no competitive use vs Datalab's API) — surfaced in each docstring + card.
HunyuanOCR (1.0 + 1.5) is under the [Tencent Hunyuan Community License](https://huggingface.co/tencent/HunyuanOCR/blob/main/LICENSE)
(territory excludes EU/UK/South Korea; standard across Tencent's Hunyuan releases) — surfaced in each docstring + card.

---

## Per-script gotchas

Only the scripts with load-bearing quirks; the rest are unremarkable (`README.md` covers flags).

### `surya-ocr.py` / `surya-ocr-bucket.py` — pinned image + site-packages path
Surya-2 (`datalab-to/surya-ocr-2`, 650M, `qwen3_5`) needs its **known-good** vLLM build, and the
`:v0.20.1` image puts python at `/usr/local/bin/python3` and libs at
**`/usr/local/lib/python3.12/site-packages`** (not the usual `dist-packages`) — wrong path →
`No module named 'vllm'` → 0/5. It can't Docker-in-Docker Surya's normal server, so it **injects an
in-process `OfflineVLLMBackend`** into `SuryaInferenceManager` (subclassing Surya's `Backend` ABC) and
reuses Surya's own prompts/`scale_to_fit`/HTML+bbox parsing so the offline path matches the server.
`mm_processor_kwargs={min_pixels:3136, max_pixels:6291456}`, `max_model_len=18000`, `logprobs=1` →
per-block `confidence`. Writes two columns (`--output-column` markdown + `surya_blocks` JSON). Never
name the file `surya.py` (shadows the package). The recipe now **fails fast** if `vllm` isn't importable,
naming the required flags. **Bucket variant:** pin `surya-ocr==0.20.0` (loosening it, or adding
`huggingface-hub>=1.6.0`, lets uv backtrack to a surya without `surya.inference`); **copy beats mount**
for bucket reads (FUSE `rglob` is ~26× slower on a 38k-file bucket; mount also hit a transient CSI flake);
`.jp2` via an `imagecodecs` fallback (Pillow lacks OpenJPEG); resume-by-skip on the output `.json`.

### `nanonets-ocr2.py` — pinned `:v0.10.2` image
Nanonets-OCR2-3B is **Qwen2.5-VL**, which has a vLLM **≥0.11 decode regression** (outputs pure `!` on
every page) — [vllm#27775](https://github.com/vllm-project/vllm/issues/27775). 0.9.2/0.10.1/**0.10.2**
are known-good. Not context length (still `!` at 32768) and not torch.compile. Pip-pinning `vllm==0.10.2`
clashes with modern `transformers` (old tokenizer API), so run on the **`:v0.10.2` image** (ships a
consistent vLLM 0.10.2 + transformers 4.56.1); `vllm`/`torch` omitted from deps. `--max-model-len` 32768
(the 15000 `--max-tokens` can't fit 8192). Re-test the default image when a newer vLLM ships a Qwen2.5-VL
decode fix.

### `dots-ocr-1.5.py` — `content_format="string"` + resized-bbox space
Must pass `chat_template_content_format="string"` to `llm.chat()` — the model's `tokenizer_config.json`
template expects string content; without it you get ~1 token then EOS (empty output). The v1.5 weights
aren't on HF from the authors — **mirrored to `davanstrien/dots.ocr-1.5`** from ModelScope (MIT-based).
Layout bboxes are in the **resized** image space (`Qwen2VLImageProcessor.smart_resize`,
`max_pixels=11,289,600`, `factor=28`); map back with:
```python
import math
def smart_resize(h, w, factor=28, min_pixels=3136, max_pixels=11289600):
    h_bar, w_bar = max(factor, round(h/factor)*factor), max(factor, round(w/factor)*factor)
    if h_bar*w_bar > max_pixels:
        beta = math.sqrt((h*w)/max_pixels); h_bar, w_bar = math.floor(h/beta/factor)*factor, math.floor(w/beta/factor)*factor
    elif h_bar*w_bar < min_pixels:
        beta = math.sqrt(min_pixels/(h*w)); h_bar, w_bar = math.ceil(h*beta/factor)*factor, math.ceil(w*beta/factor)*factor
    return h_bar, w_bar
# orig_x = bbox_x * (orig_w / w_bar);  orig_y = bbox_y * (orig_h / h_bar)
```
(Same `smart_resize`/`max_pixels=11.29M` applies to `dots-ocr.py` v1's processor cap — but the
`content_format="string"` fix does **not**: v1 works with the auto-detected `openai` chat format.)

### `unlimited-ocr-vllm.py` — dedicated image, single-image batch
Baidu `baidu/Unlimited-OCR` (3.3B, DeepSeek-OCR descendant); arch is in **no stable vLLM wheel**, so it
runs on **`vllm/vllm-openai:unlimited-ocr`** (`:unlimited-ocr-cu129` on Hopper), standard `/usr/bin/python3`
+ `dist-packages`. `NGramPerReqLogitsProcessor` (re-exported via `unlimited_ocr`), prompt
`<image>document parsing.`, `limit_mm_per_prompt={"image":1}`, `--strip-grounding` drops `<|det|>`/`<|ref|>`.
**Batch recipe stays single-image**; multi-page is finicky offline (one `<image>` per page; degrades on
hard scans) and belongs to **serving** — both engines read clean multi-page docs, but **SGLang is more
robust on hard/degraded scans**. Serving setup (SGLang pin `lmsysorg/sglang:v0.5.10.post1`, a100+flashinfer
— HF `h200` nodes fail with `CUDA error 802`) is in `serving-unlimited-ocr.md`.

### `paddleocr-vl-1.8.py` — official two-stage pipeline on a public `cr.hf.co` image
`PaddlePaddle/PaddleOCR-VL-1.8` (0.9B, Apache-2.0) keeps the same `PaddleOCRVLForConditionalGeneration`
architecture as 1.5/1.6 (supported natively by `vllm/vllm-openai:v0.34.0`, which adds batched vision
encoding `#61458` — +10% OCR on `a10g-small`, +45% on `rtx-pro-6000` in 2026-12-18 A/B), paired with
Stage-1 `PaddlePaddle/PP-DocLayoutV4` (137 MB, pulled from HF Hub via `PADDLE_PDX_MODEL_SOURCE=huggingface`).
vLLM `>=0.31` rejects PaddleOCR's per-request `mm_processor_kwargs` with HTTP 400 unless `vllm serve`
passes `--trust-request-mm-kwargs` (`#58830`), which `vllm_server()` now includes.
Measured/learned 2026-12-03 (upgraded to `v0.34.0` 2026-12-18):
- **Why a custom image (`cr.hf.co/uv-scripts/paddleocr-vl-1.8:1.8-vllm-0.34.0`, `1.8-vllm-0.30.0` preserved):** `paddlepaddle-gpu==3.3.1`
  from Paddle's `cu126` index silently returns garbage/0 blocks on Blackwell (`sm_120`, `rtx-pro-6000`),
  whereas `paddlepaddle-gpu==3.4.0` from `cu129` works across Ampere, Ada, Hopper, and Blackwell — but
  is a 3.1 GiB download from `paddlepaddle.org.cn` (6–11 min cold start per job). Baking `/opt/paddle`
  (with `cu129` + `paddleocr[doc-parser]==3.8.0` + `opencv-contrib-python-headless` + `.pth` metadata
  shim; Dockerfile + lockfile + digest in `images/paddleocr-vl-1.8/`) drops outer `uv` install to ~0.3–4 s
  and eliminates Paddle/vLLM dependency collisions. Drop the custom image only if Paddle publishes fast
  PyPI/CDN CUDA 12.9+ GPU wheels or `PP-DocLayoutV4` runs cleanly without PaddlePaddle GPU.
- **Chunk subprocess & preflight:** `/opt/paddle/bin/python` runs once per chunk (`--batch-size`,
  default 64, matching `minicpm-ocr.py`), so a native crash or OOM in one chunk degrades only that
  chunk's rows instead of losing the whole job. `check_runtime()` executes a real `4×4` Paddle GPU
  matmul when `--layout-device gpu` so any future silent CUDA arch mismatch fails in <2 s before
  vLLM boots.
- **Threaded lossless BMP staging:** Chunk temp files are written as uncompressed 24-bit RGB `.bmp`
  using `ThreadPoolExecutor` sized from `CPU_CORES` (capped at 8) instead of sequential
  `PNG(compress_level=1)`. Controlled 64-page `a10g-small` ablation (`6b118264`) cut temp encode from
  21.84 s → 2.41 s (`9.1×`) and `predict()` from 41.86 s → 33.11 s (`1.53 → 1.93 pg/s`, `64/64`
  exact text match); `use_queues=True` and `vl_rec_max_concurrency=64` gave no gain.
- **Why no bare-VLM `-saturate.py` sibling:** `PaddleOCRVL(v1.8)` already batches region crops
  concurrently against `vllm serve`; running the 0.9B VLM bare on whole pages drops table markup and
  loops on wide tables (verified on page 7 of `uv-scripts/ocr-demo`: `finish_reason=length`, 65,088
  trailing spaces vs a clean 4-col HTML `<table>` from the two-stage pipeline).

### `minicpm-ocr.py` — vendor SDK pipeline on a custom `cr.hf.co` image
MiniCPM-OCR 1.0 is a region reader: OpenBMB's SDK runs PP-DocLayoutV3, crops regions, prompts each by
type and assembles Markdown. The recipe runs that SDK unchanged (separate venv `/opt/sdk`, as OpenBMB
require) against `vllm serve` started in the job. Measured/learned 2026-10-27:
- `MiniCPMOcrForConditionalGeneration` is in vLLM main (18343393b4, 23 Oct) but not in v0.32.0, and
  OpenBMB's install builds vLLM from source (~40 min). The image uses nightly 5d35ce3 pinned by digest
  instead; Dockerfile + digest in `images/minicpm-ocr/`. Move to a stock tag when a release has the arch.
- pip warns `transformers 5.21.0.dev0` (OpenBMB's pin 549e5b4) violates vLLM's `<5.21.0` (a pre-release
  of 5.21.0 is excluded by `<5.21.0`); vLLM serves the model anyway.
- The SDK's default layout path is `${ASSETS_DIR}/PP-DocLayoutV3`, not the docs' `models/PP-DocLayoutV3_infer`;
  the recipe passes the baked path explicitly. The layout tar is sha256-checked at build time.
- Built with kaniko on a `cpu-upgrade` Job (~20 min); container repo creation needed the stored `cli` token
  (the OAuth login gets 403). `l4x1` had no capacity on 27 Oct; smoke ran on `a10g-large`.
- The SDK reads a folder: the recipe writes each batch as `{i:06d}.png` and reads `output/{i:06d}.md` back.
- The SDK writes a `.md` even when regions fail (empty for a failed text region); the page status lives in
  `per_page_metrics.jsonl` (`ok` / `partial_failed` / `failed`). The recipe reads it: dataset mode keeps it in
  `markdown_status`; bucket mode writes only `ok` pages so a re-run retries the rest (Codex review, 27 Oct).
- vLLM runs in its own process group and is terminated → killed → reaped on every exit path; one bad
  image or a failed SDK run marks its pages `error: ...` instead of losing finished batches.

### `hpd-parsing-saturate.py` — Paddle's vLLM fork, on their image plus uv
`PaddlePaddle/HPD-Parsing` (1B, InternVL3.5 + Qwen3-0.6B) runs only on Paddle's **fork of vLLM**
(`0.17.1+hpdparsing`), which adds the request forking its decoding needs. The fork ships only in
`ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/hpd-parsing-vllm` (tags `latest-nvidia-gpu`, and
`-offline` with weights baked in). It pulls anonymously; the recipe pins `latest-nvidia-gpu` by digest
(`87496aa5…`, built 2026-07-16, unchanged as of 2026-11-05). ~11 GB. Job scheduling time (queue + pull) on
5 Nov: 7–27 min from Paddle's registry, 2.5 min for the same image from `cr.hf.co`.
Inside: CUDA 12.8.1, python3.10 venv at `/home/hpd/venv` first on `PATH`, user `hpd`, FlashInfer.
Measured 2026-07-27 and 2026-11-05:
1. **No `uv` in Paddle's image**, which `hf jobs uv run` needs. The header uses
   `cr.hf.co/uv-scripts/hpd-parsing-vllm`: Paddle's image (digest-pinned) plus one layer with `uv`/`uvx`
   (`images/hpd-parsing/build.sh`, `crane append` on a CPU Job, ~7 min; public). To rebuild after a Paddle
   update, change `BASE_DIGEST` in `build.sh`. The docstring keeps a `hf jobs run … bash -lc 'pip install uv
   && uv run …'` command for Paddle's image directly.
2. `requires-python` includes 3.10 so uv uses the image's own Python instead of downloading one.
3. **Speculative head path:** the entrypoint's `"model": "PaddlePaddle/HPD-Parsing/P-MTP"` is a local
   directory in the `-offline` image only. The recipe downloads the `P-MTP/*` subfolder and passes its
   path. Expected log line, every run: `Error retrieving safetensors: Repo id must be in the form …`.
4. **`--enable-prefix-caching` stays ON** (forked children share the parent's prefix KV; 43.9–52.9% hit
   rate). `--attention-config '{"use_prefill_query_quantization":true}'` is fork-only. Both come from
   `/home/hpd/entrypoint.sh`. Works on `a100-large` (sm80) as well as `l4x1`.
5. **Bboxes are 0–1000 normalized**, not pixels (`px = v/1000 * width`), verified by overlay in July.
   The parser is the demo Space's bbox-preserving `parse_blocks`; the model repo's `eval/hpd_to_markdown.py`
   drops chart/seal blocks and bboxes. Re-parsing July's `hpd_raw` reproduced July's markdown on 34/34 pages.
6. saturate's readiness probe logs `The model 'readiness-probe' does not exist` (404) once; that is the
   "server is alive" signal, not an error.

**Limits seen in testing: loops, and `max_tokens` does not bound a page.** Each forked child branch has
its own `max_tokens` budget, so a page that fragments into hundreds of regions can emit far more than the
cap (179k completion tokens for one page at `max_tokens` 8000). On 12 Chronicling America pages
(1774–1809), 3 pages looped: 726,706 chars (July) / 544,120 (November) vs 24,907 in LoC's OCR on the
worst. Those 3 ended with `finish_reason=length`, the other 9 with `stop`, and `looped_blocks` > 0 on
exactly the same 3. One UFO page had a 26,675-char loop. `looped_blocks` counts blocks
of ≥2000 bytes whose zlib ratio is ≥4 (≥10 for `table`): ordinary text compresses ~2×, loops 6–330×
(a counting loop "of the 860th of the 861th …" is the 6× case), the most compressible real block was a
1.5 KB table at 5.3×. Calibrated on 345 blocks from the July outputs: 0 false positives. The text is
kept as the model wrote it; filter rows on `looped_blocks == 0`. Accuracy (94.91 OmniDocBench v1.6) is
below `ovis-ocr2`/`paddleocr-vl-1.6`; the recipe earns its place with the layout column. en/zh only.

`hpd-parsing-server.py` (PR #95, July) is the hand-rolled driver for the same server; this recipe
replaces it.

### `unlimited-ocr2.py` / `unlimited-ocr2-saturate.py` — Baidu SGLang wheel, multi-page windows
v2 has no vLLM support; Baidu ships a custom SGLang wheel in the model repo. Its pins (torch 2.13.0,
transformers 5.12.1, flashinfer 0.6.18 cu13) match **`lmsysorg/sglang:v0.5.20`** exactly → `-cu130` image,
wheel installed `--no-deps` into the image's **`/opt/sglang` venv** (found on PATH past the uv venv). Move
image and wheel together. Gotchas measured 2026-10-27 on 1771 Britannica:
- The card's n-gram guard is a pure-Python logit processor run every decode step → decode is
  scheduler-CPU-bound (A100 at ~33% GPU util). Turning it off breaks windows (13/32 failed); window 128
  is 1.3x faster but loops more → keep 1024. The processor string is a fixed pickled global (no sglang
  or dill needed in the driver).
- 16-page windows reach ~31k tokens of KV each: 24 GB GPUs thrash (retractions), l40s (48 GB) hits KV
  pressure; rtx-pro-6000 (96 GB, 23 vCPU) was 1.6x a100-large throughput at ~30% lower $/page.
- ~2% of dense pages (mathematics) loop; the per-page token cap then forces a `<PAGE>` and shifts the next
  page's text by one. `-saturate` re-reads looping pages + empty neighbours alone in gundam mode (28/33 fixed).
- Send pages at 1280 px in base mode (the model sees a 1024 view): 1600+ px bodies (~14 MB per window)
  stalled SGLang's HTTP front end past saturate's fixed 30 s connect/write timeouts.
- saturate 0.2.0: `RETRY_BUDGET_S` (300 s) < one window, so retries always timed out → raised to 3600 in
  the scripts; `Auto` widens only on completions (start it at 32); `flush_every=4`. Pinned `==0.2.0`.
- JP2 decode at a reduced level (`img.reduce`) failed intermittently in Jobs ("broken data stream", not
  reproducible on macOS) → fallback to a fuller decode.

### `lift-extract.py` — naming + backends
Datalab `lift` (9B, Qwen3.5), schema-constrained image/PDF → JSON; the only recipe ingesting PDFs directly.
**Must not be named `lift.py`** (shadows the installed `lift` package → ImportError). Two in-process backends
via `--method`: `hf` (default image, plain `model.generate`) and `vllm` (needs the `vllm/vllm-openai` image;
reproduces lift's own recipe: `mm_processor_kwargs={min_pixels:3136,max_pixels:861696}`, guided JSON schema,
`temperature=0.0,top_p=0.1,max_tokens=12384`). Pin `--model datalab-to/lift` via the `MODEL_CHECKPOINT` env
(settings read env at import).

### `deepseek-ocr-vllm.py` / `deepseek-ocr2-vllm.py`
v1 uses the official offline pattern (`llm.generate()` + `NGramPerReqLogitsProcessor` for repetition).
**Known bug** (hit on vLLM *nightly*, 2026-02-12; unverified on the stable wheels v1 now resolves):
some aspect ratios trip `images_crop dim[2] expected 1024, got 640` (gundam-mode
default vs a validator expecting 1024²) — hit 2/10 on `ufo-ColPali`, aspect-ratio dependent, no upstream
issue filed ([vllm#28160](https://github.com/vllm-project/vllm/issues/28160) is the related request). v2
needs **nightly** vLLM (`DeepseekOCR2ForCausalLM` not in stable) + `addict`/`matplotlib` (its HF custom
code), plus `limit_mm_per_prompt={"image":1}`.

### `hunyuan-ocr.py` / `hunyuan-ocr-1.5.py` — upstream replaced the repo root in-place
On 2026-07-06 Tencent pushed HunyuanOCR-1.5 **into the same repo** `tencent/HunyuanOCR` (1.5 at root,
1.0 archived under `v1.0/`, DFlash draft under `dflash/`, **no 1.0 tag or branch**). vLLM can't load a
repo subfolder, so `hunyuan-ocr.py` pins the last 1.0 commit by `revision` (`f6af82ee…`) — that pin is
the 1.0 *identity*, never loosen it to `main`; 1.5 is its own recipe (`hunyuan-ocr-1.5.py`, tracks root,
has `--revision` as insurance against the next in-place swap). Separate breakage, both scripts: stable
vLLM ≤0.24.0's `hunyuan_vl_image.py` does a string-key `AutoImageProcessor.register(...)` which
transformers 5.13 rejects (`'str' object has no attribute '__module__'` → "architectures failed to be
inspected" at engine init) — hence the `transformers<5.13` cap in both; drop it when the vllm#47872 fix
ships in a stable wheel. 1.5 prompts are task-locked (12 types, Chinese wording, from the official
client's `hunyuan_tasks.py`) and sampling is card-locked (temp 0.0, rep-penalty 1.08) — don't
"improve" either; upstream observed hand-tweaked prompts silently degrade quality.

### `falcon-ocr.py` / `falcon-ocr-1.5.py` / `falcon-ocr-bucket.py` — upstream replaced the repo root in place
On 2026-09-11 TII pushed Falcon OCR **v1.5 onto `main` of `tiiuae/Falcon-OCR`** in three same-day
commits (new `model.safetensors`, then small code edits; no tag, no branch). Until 2026-11-18
`falcon-ocr.py` had no pin, so its runs in that window loaded v1.5 while the card said Falcon-OCR. Same
fix as HunyuanOCR: **one script per version identity, each pinned by commit.** `falcon-ocr.py` (and the
bucket variant) pins the last v1 commit `42ec56b7…`; `falcon-ocr-1.5.py` pins the v1.5 *release head*
`fe757d59…`, not `d259a7fb` (the first v1.5 commit, whose code files were replaced the same day). Never
loosen either pin to `main`; `--revision` exists for the caller. The dataset recipes resolve the
revision to a commit up front (`HfApi().model_info(...).sha`), load that commit, and write `revision` +
`model_commit` into `inference_info` and the card. Same engine, flags and code in both; only the pin
and labels differ. `ocr-bench` mirrors the split with `falcon-ocr` / `falcon-ocr-1.5` slugs.

Engine gotcha (both versions): the `OCRInferenceEngine` default `max_seq_length=4096` counts image
tokens, so dense pages can truncate without an error. Not changed yet.

### `glm-ocr.py`
Chatty on blank pages / can emit degenerate repeats — that's **model quality, not a crash**; don't
re-debug it as a recipe bug. (The actual historical crash was the `pyarrow<18` cap — see Conventions.)

### `lighton-ocr3.py`
Covers the two Qwen3.5 variants (`LightOnOCR-3-4B` default, `-0.8B`); **not** `LightOnOCR-3-1B`, which keeps
the LightOnOCR-2 Pixtral arch (needs `transformers` ≤5.16 for `PixtralRotaryEmbedding`). Image pinned to
**`vllm/vllm-openai:v0.30.0`** because upstream's `pyproject.toml` says vLLM 0.27.1 makes the models loop and
0.30.0 is tested — loosen after re-checking outputs on a newer tag. Imports parser, `fit` (2048px) and
`fix_escaped_dollars` from LightOn's own client (`lightonocr`, not on PyPI) via a commit-pinned GitHub
archive URL, so post-processing matches upstream byte for byte. Sampling = model card vLLM example
(temp 0.2, **top_p 0.9**, max_tokens 4096); LightOn's client `models.py` uses top_p 1.0 instead. Grounding mode writes `to_markdown(blocks)`
to the output column and the parsed blocks JSON to `--blocks-column`; the card says prompts other than
`""`/`grounding` are out of distribution, so no custom prompt flag. Very small type after the 2048
resize (≲15 px line height) can give empty or looping output; a higher `--longest-edge` helps some pages.
**Bucket sibling** (`lighton-ocr3-bucket.py`): input/output are `hf://buckets/...` URLs (bucketbag: list → batched
download → `put_files`) or directories. Use URLs for big buckets: a `-v` mount of `biglam/britannica` (~1 TB)
sat in RUNNING with no log output for 21 min (2026-10-22), while the same pages via bucketbag ran fine.
Prefixes get a trailing `/` and go to bucketbag as `prefix=` (it strips a slash from the URL and matches string prefixes, so `vol` would also list `vol2/`). `--max-samples` caps files after listing: bucketbag lists and sorts the whole prefix first, so point smoke tests at a narrow prefix. Directory writes go through a temp file + rename; PDF markers are written in a separate call after their pages. A PDF counts as done once its `.complete.<mode>` marker exists (written with its last page; grounding needs a grounding marker, plain takes either); a re-run without it OCRs only the missing pages. `--overwrite` does not delete anything first: a page that fails keeps its old output, and the run lists those inputs. Known limit: `--overwrite --mode plain` over grounding output leaves the old `.json` + `.complete.grounding`, so a later grounding run skips those pages; use one output prefix per mode. PDF pages render one at a time and go to vLLM in windows of `--batch-size` pages, so a long PDF never sits in memory.

### `lighton-ocr2.py`
The original breakage was **not** vLLM — it was a dead `HF_HUB_ENABLE_HF_TRANSFER=1` (the `hf_transfer`
package is gone), which surfaced as "Can't load image processor". Removed. Pixtral ViT + Qwen3, RLVR-trained,
resize 1540px @200 DPI, `--max-model-len` 16384. `paddleocr-vl-1.5.py` uses the **transformers** backend
(single-image) because PaddleOCR-VL only supports vLLM in server mode.

---

## Internal tooling

Not user recipes — benchmark/eval infra. **Result tables + validation history → `OCR-BENCHMARK.md`.**

### `ocr-bench-run.py` — coordinator
Launches N OCR models on the same dataset, each pushing to a shared repo as a separate config via
`--config/--create-pr`. Eval separately with `ocr-vllm-judge.py` / `ocr-elo-bench.py`. Registry (4 models):
`glm-ocr`, `deepseek-ocr` (auto `--prompt-mode free`), `lighton-ocr-2`, `dots-ocr`; each has a `default_args`.
```bash
uv run ocr-bench-run.py source-dataset --output my-bench --max-samples 50
uv run ocr-bench-run.py --list-models              # registry table
uv run ocr-bench-run.py ... --models glm-ocr dots-ocr --dry-run
uv run ocr-elo-bench.py my-bench --from-prs --mode both   # eval from PRs, no merge
```

### `ocr-vllm-judge.py` — offline vLLM jury judge
Pairwise OCR-quality comparisons via vLLM offline `LLM()`; jury mode (multiple models vote, majority
aggregation) with **0 parse failures** (structured output via the `StructuredOutputsParams` → `GuidedDecodingParams`
→ prompt shim). Prefer over the API judge (`ocr-jury-bench.py`) for batch eval — no rate limits, reproducible.
`--from-prs` loads configs from open PRs without merging; `--save-results REPO` persists comparisons/leaderboard/metadata.
A100 recommended for jury mode; L4 works for a single 7B judge.
```bash
hf jobs uv run --flavor a100-large -s HF_TOKEN ocr-vllm-judge.py davanstrien/ocr-bench-nls-50 --from-prs \
    --judge-model Qwen/Qwen2.5-VL-7B-Instruct --judge-model Qwen/Qwen3-VL-8B-Instruct --max-samples 50
```

### `ocr-human-eval.py` — blind human A/B
Gradio app for blind A/B with ELO + optional agreement-vs-judge analysis (split-jury comparisons shown
first; round-robin image variety). Resume-safe (atomic JSON per vote).
```bash
uv run ocr-human-eval.py davanstrien/ocr-bench-rubenstein --from-prs \
    --judge-results davanstrien/ocr-bench-rubenstein-judge --max-samples 5
```

**Validation headline** (full tables in `OCR-BENCHMARK.md`): DeepSeek-OCR is consistently #1 across
datasets and eval methods; middle-pack rankings are dataset-dependent; a jury of small models gives 0
parse failures; **Kimi K2.5 (170B)** is the only judge matching the human's #1 (small judges overrate
LightOnOCR-2's commentary style).

---

## Deferred / tracked

- **bucketbag adoption** — evaluate adopting `bucketbag` for the bucket recipes (slim recipes / harden
  bucketbag / find other beneficiaries) → [#67](https://github.com/davanstrien/uv-scripts/issues/67).
- **Self-review skill** (spark) — a dev-only skill (sibling to `maintain-recipes`) that reviews a recipe/diff
  against the [Conventions](#conventions--invariants) block: context-length, collision guard, vLLM-image +
  preflight, env guards, dep sanity, image bounding, optional Jobs smoke. Enforces that list; build after
  the current work.
- **Error-signalling** — companion `ocr_error` status column (null cell + truncated exception) instead of
  sentinels in the output column, so "read nothing" ≠ "run errored". Touches ~all recipes; deferred.
- **OCR smoke-test dataset** — a tiny curated set (~20–30 images across doc-type/quality/language/layout,
  ground truth where possible) for fast CI-style regression checks after dep bumps. Pairs with the skill.
- **Multi-page batch (Unlimited-OCR)** — an SGLang-server-in-job recipe for robust multi-page at scale
  (single-image vLLM stays the batch default). Gated on a real corpus-scale need + the `h200`/`fa3` infra
  fix; see `serving-unlimited-ocr.md`.
- **ALTO XML export** — from `surya_blocks` (block-level bbox→`HPOS/VPOS/…`, label→`TextBlock`/`Illustration`);
  the surya-ocr-bucket test bucket ships CA's own ALTO `.xml` as a diff target.
- **Incremental uploads** — superseded by HF Buckets / `bucketbag` ([#67](https://github.com/davanstrien/uv-scripts/issues/67));
  `glm-ocr-v2.py` keeps the older CommitScheduler resume path for very large jobs today (do not port it — on hold).
- **Leaderboard Space** — public ELO/pointwise view fed by the benchmark datasets. Idea only.
- **MonkeyOCRv2 — evaluated, not added** (2026-07-14). `zenosai/MonkeyOCRv2-S-Parsing` (0.6B) needs the
  [GitHub repo's](https://github.com/Yuliang-Liu/MonkeyOCRv2) custom multi-stage pipeline (`parsing/parse.py`,
  structure detection) — not pip-packaged, pins `vllm==0.11.2`, and the card text says "academic research and
  non-commercial use only" while the metadata tag says `apache-2.0` (conflicting license signals). Revisit if
  it gets packaged / vLLM-native support or the license is clarified.

**Watch:** `deepseek-ocr2` / `glm-ocr` stay on nightly vLLM until their arch lands in a stable release.
The nightly index (`https://wheels.vllm.ai/nightly`) occasionally has transient build issues (e.g. only
ARM wheels) — if a nightly-recipe install fails on resolution, wait and retry before debugging the recipe.

---

## Change log

- **2026-12-18** — moved `granite-docling-v2-saturate.py` and `granite-docling-v2-bucket.py` (`core`)
  onto `cr.hf.co/uv-scripts/vllm:v0.35.0`, a preserved-digest mirror of `vllm/vllm-openai:v0.35.0`
  (`images/vllm/`; stable vLLM 0.35.0 ships Granite Docling V2 + MTP speculative decoding), and
  bumped `saturate` to 0.3.7. Dropped the `vllm>=0.34.1.dev0` nightly index + `transformers==5.23.0`
  pin and the `VLLM_USE_DEEP_GEMM=0` guard; kept a top-level `VLLM_USE_FLASHINFER_SAMPLER=0` default
  so local `uv run` works on hosts without matching `nvcc` (harmless on the image). The image moved
  to Python 3.14, so the uv env no longer sees torch/transformers: the CUDA preflight uses
  `nvidia-smi -L`, density-router detection reads `config.json` via `huggingface_hub`, and only the
  500M `--route auto` client router lazy-imports torch/transformers from the image's matching
  `dist-packages` (import + `AutoConfig` verified on CPU; GPU router path not smoke-tested).
  Smoke-tested header-only on `a10g-small` on the Docker Hub image (`cr.hf.co/vllm/vllm:v0.35.0` is
  not published yet):
  - `granite-docling-v2-saturate.py` on `uv-scripts/ocr-demo` (`--max-samples 3`): 3/3 ok, 0 error/parse
    errors, `finish_reason=stop`, 2,091 completion tokens in 10.26 s (1,792 tok/s incl. prompt, 204 gen
    tok/s with 3 pages in flight); MTP 84.6% draft acceptance, 3.54 mean acceptance length; `init engine`
    76.1 s (22.5 s compile); uv env install 4.1 s + 5.7 s bytecode; 2.3–3.3 KB markdown + 3.6–5.0 KB
    DocLang per page; private output repo + card verified, then deleted.
  - `granite-docling-v2-bucket.py` on `hf://buckets/davanstrien/britannica-wave1-pilot-20261217/concept_poc/images`
    (`--include flight_11th_1911_0*.jpg --max-samples 3 --verbose`, output to a private bucket prefix):
    3/3 pages, 0 errors, 0 parse warnings, 30.0 s inference (195 s incl. boot), 234 out_tok/s; three
    non-empty `.md` files (7.8–11.2 KB) with real text continuous across the page scans.

- **2026-12-16** — moved `tesseract-ocr.py` (`core`, `active`) onto public runtime image
  `cr.hf.co/uv-scripts/tesseract:5-bookworm` (`images/tesseract/`, `121.8 MB`, digest
  `sha256:b0b18b7452e66fded3168d6a77afe9f1a7873f5cf59beefe83e7c8fab198a3cc`, built via
  `hf containers build --job` on `cpu-basic` in ~25 s). Preinstalls Tesseract 5.3.0 + 8
  language packs + `osd` (`eng`, `deu`, `fra`, `ita`, `lat`, `nld`, `osd`, `por`, `spa`), skipping
  startup `apt-get` while keeping best-effort apt fallback for uncommon `--lang` codes.
  Smoke-tested on `cpu-upgrade` (`uv-scripts/ocr-demo`, 7/7 pages, 0 `[OCR ERROR]`, 11 s
  cold pull + 59 s run).

- **2026-12-03** — added `paddleocr-vl-1.8.py` (`experimental`, `🧪+image`) and public runtime image
  `cr.hf.co/davanstrien/paddleocr-vl-1.8:1.8-vllm-0.30.0` (`images/paddleocr-vl-1.8/`, digest
  `sha256:81e57adef09376105da4fe02159f322832e3e2124e9f7fe4cb365082992d84c0`) for
  `PaddlePaddle/PaddleOCR-VL-1.8` (0.9B + `PP-DocLayoutV4`, Apache-2.0):
  - Runs `PaddleOCRVL(pipeline_version="v1.8", vl_rec_backend="vllm-server")` in a per-chunk
    `/opt/paddle/bin/python` subprocess (`paddlepaddle-gpu==3.4.0` cu129 + `paddleocr[doc-parser]==3.8.0`
    + headless OpenCV) against in-job `vllm serve` on stock `vllm/vllm-openai:v0.30.0` (card uses
    `v0.19.0`; `--served-model-name PaddleOCR-VL-1.8-0.9B`, `--gpu-memory-utilization 0.7`,
    `PADDLE_PDX_MODEL_SOURCE=huggingface`). Card page-level benchmarks (97.44 OmniDocBench v1.6) use
    `--use-layout-deform`.
  - Probes on `a10g-small` (`uv-scripts/ocr-demo`, 7 pages): GPU layout + GPU vLLM `20.35 s`
    (`0.34 pg/s`), CPU layout + GPU vLLM `56.95 s` (`0.12 pg/s`, identical output), Baidu's native
    Docker image without vLLM `373 s` pull + `69.1 s` for 1 page (~20× slower).
  - Multi-flavor smoke matrix on `cr.hf.co/davanstrien/paddleocr-vl-1.8:1.8-vllm-0.30.0`:
    `a10g-small` flagless (`uv-scripts/ocr-demo`, 7/7, 0 failed; 32 BHL pages with `--batch-size 64`
    in `43.7 s` = `0.73 pg/s`, `0.65 s` install, 0 failed), `l4x1` Ada with `--use-layout-deform
    --use-chart-recognition --use-seal-recognition --config deform-all` (`3.4 s` install, `21.6 s`
    inference / `0.32 pg/s`, 0 failed), `rtx-pro-6000` Blackwell on 5 dense 66 MP historical
    broadsheets (`0.3 s` install, `50.3 s` inference, 0 failed — caught and fixed `cu126` silent
    Blackwell failure via `cu129` + GPU matmul preflight), `--layout-device cpu` + custom columns
    + `--shuffle`, `--overwrite` + `inference_info` append, and `--create-pr --config` (verified
    card pushed to `pr_revision` with `configs:` YAML preserved).

- **2026-11-30** — added `granite-docling-v2-saturate.py` and `granite-docling-v2-bucket.py` (`core`) for
  `ibm-granite/granite-docling-v2-2b` (2.5B; 2.7B with MTP heads; Apache-2.0) and pointed broken
  `smoldocling-ocr.py` to them. Both run `vllm serve` via `saturate==0.3.4` (`Engine`, `--model-impl
  transformers`, 3-token MTP speculative decoding, `skip_special_tokens=False`, 4 API servers when
  `CPU_CORES >= 12`), convert DocLang via `docling-core` `DocLangDocDeserializer`, and keep `raw` DocLang
  plus optional `DoclingDocument` JSON. Temporary pin: `vllm` nightly (`wheels.vllm.ai/nightly`,
  `0.34.1rc1.dev*`) + `transformers==5.23.0` on the default uv image (with `[tool.hf-jobs].env` setting
  `VLLM_USE_FLASHINFER_SAMPLER=0` and `VLLM_USE_DEEP_GEMM=0`); drop the nightly index once Granite Docling V2
  lands in a stable vLLM release. Does not run the 500M sibling's client-side density router. Smoke-tested on
  HF Jobs: `granite-docling-v2-saturate.py` flagless on `a10g-small` (`uv-scripts/ocr-demo`, `--save-json`):
  7/7 ok, 0 errors, 0 parse errors, 83.5% MTP acceptance (3.50 mean acceptance length), 541 tok/s peak gen,
  card + parquet verified; `granite-docling-v2-bucket.py` on `a10g-large` (`hf://buckets/uv-scripts/ocr-demo/demo`
  via `bucketbag`, `--formats md json`): 7/7 PDF pages in 19.2 s inference (190.6 s incl. boot), 0 errors,
  0 parse warnings.

- **2026-11-24** — added `ocria-nano.py` (experimental) for `llamaindex/OCRia-nano-1` (8.1M params,
  CPU only, OCRia-nano-1 Model License = modified OpenRAIL-M). The model has no standalone inference
  script: it runs inside LiteParse (`liteparse>=2.21.0`, the first release with `liteparse.models`), one
  temp PNG per page, Markdown out. LiteParse hard-codes the CPU execution provider for this model, so
  there is no GPU variant. `requires-python` is capped at `<3.14` because uv otherwise picks a
  free-threaded 3.14 build that the abi3 wheel does not load on. Pages run in a thread pool (LiteParse
  releases the GIL in `parse`); the default worker count comes from `CPU_CORES`, not `os.cpu_count()`.
  Smoke-tested flagless on HF Jobs (`cpu-upgrade`, LiteParse 2.21.1): `uv-scripts/ocr-demo` 7/7 pages,
  0 empty or error rows; 300 pages of `NationalLibraryOfScotland/Britain-and-UK-Handbooks-Dataset`
  (about 600 px wide) at 2.1 pages/s with 1 worker and 3.9 to 8.1 pages/s with 8 (three runs).
  Quality was only checked by eye on a few pages: readable text with regular character slips; no CER run yet.

- **2026-11-18** — Falcon OCR split by version identity (PR #110): `falcon-ocr.py` and
  `falcon-ocr-bucket.py` pin the last v1 commit; new `falcon-ocr-1.5.py` pins the v1.5 release head. All
  three take `--revision`; the dataset recipes record the resolved commit and carry the canonical provenance stamp.
  Headers: `a10g-small` on all three; the two dataset recipes also set `1h` and `HF_TOKEN`. `falcon-ocr.py` frozen (superseded by `falcon-ocr-1.5.py`), `falcon-ocr-1.5.py` active.
  The frozen v1 header pins the default uv image by digest. Smoke-tested on HF Jobs (`l4x1`; `a10g-small` was
  not scheduling), `uv-scripts/ocr-demo`: v1 7/7, v1.5 7/7, bucket variant 7/7 pages, 0 empty or error
  rows; the cards and `inference_info` carry the pinned commit and version label.

- **2026-11-05** — added `hpd-parsing-saturate.py` (experimental) for `PaddlePaddle/HPD-Parsing` (1B,
  Apache-2.0): the July server recipe's serve command and block parser, driven by saturate `==0.3.0`
  (`Engine(cmd=…)` for the vendor fork), plus a `looped_blocks` flag. Header image
  `cr.hf.co/davanstrien/hpd-parsing-vllm` = Paddle's image (pinned by digest) + uv (`images/hpd-parsing/`). Smoke-tested on HF Jobs: `a100-large`, 10 UFO pages, 10/10, 0
  error rows, 12 s pump time; `l4x1`, 12 Chronicling America pages in two runs to one repo (5, then 12:
  the second run skipped the 5 done rows), 12/12, 0 error rows; 9 clean pages within 1–5% of LoC's OCR
  length, 3 looping pages flagged. Header defaults on the public image (`l4x1`, published-path
  equivalent: local script, no flags but `--max-samples 5`): 5/5, 0 error rows, 153 s scheduling incl. pull.

- **2026-11-02** — `xiaomi-ocr-0-saturate.py` moved to `core`. NASA demo: 7/7 in 31 s; checked pages read well, but a table lost one item and some cells lost separators. 16 multilingual historical newspaper pages: 16/16 with no error rows, but repetition loops on 2 small-print German Fraktur pages (lines about 10–13 px after the 2048 px fit), a partial loop on a third, and Chinese characters inserted on 3 pages. `finish_reason` stayed `stop` on all of them.
- **2026-10-30** — added `xiaomi-ocr-0-saturate.py` for `xiaomi-research/Xiaomi-OCR-0` (0.8B, Qwen3.5 arch), on
  saturate `==0.3.0`. Do not set `max_limit` by copying older saturate recipes: on `rtx-pro-6000`, `Auto(max_limit=48)`
  gave 4.7 pages/s and the default `Auto()` with `prepare_workers` gave 9.7 (1,200 pages, 95% GPU, 0 failures).
  On `a10g-small`: 2.9 vs 3.4 pages/s. Output cost is about $0.08 per 1,000 pages on both, excluding boot.

- **2026-10-27** — added `minicpm-ocr.py` (experimental) for `openbmb/MiniCPM-OCR-1.0`: OpenBMB's SDK
  pipeline on a public custom image `cr.hf.co/davanstrien/minicpm-ocr` (first recipe on the HF container
  registry; Dockerfile in `images/minicpm-ocr/`).
- **2026-10-27** — added `unlimited-ocr2.py` (minimal) and `unlimited-ocr2-saturate.py` (tuned, experimental)
  for `baidu/Unlimited-OCR-2`: whole-document OCR in 16-page windows on Baidu's SGLang build, driven by
  saturate (pinned `==0.2.0`). First recipes whose unit of work is a document, not a page; input is a
  glob/folder of page files (Buckets), output one row per window with a `status` column. Header flavor
  `rtx-pro-6000` from a flavor sweep. Full 1771 Britannica (2,724 pages): 171 windows, 0 errors, 123
  pages re-read by the repair pass. New `support` level `experimental` in models.json.

- **2026-07-29** — added the first two **`-saturate.py` companions**: `lighton-ocr2-saturate.py` and
  `ovis-ocr2-saturate.py`. Same model/prompt/sampling/post-processing as their `-server.py` siblings;
  the driver half (concurrency, retries, output, resume) is the `saturate` package (pinned `>=0.1.1`,
  the allowed *package*-dep pattern — no local imports). Each carries a `SERVING` dict at the top
  (serve flags + client sampling + context-math assert) as the machine-readable tuning prior — the
  runtime-consumed successor to the dropped `[tool.serving]` header idea. Output shape differs from
  `-server.py`: a NEW dataset repo of `{id, markdown, …, error}` parquet rows keyed by input id
  (resume = anti-join on id), not input+column push; failed pages become durable error rows
  (`--retry-errors` heals), NOT `[OCR ERROR]` sentinels — the first recipes closing the
  error-signalling gap noted in Conventions.
- **2026-07-14** — added `ovis-ocr2.py` (`ATH-MaaS/OvisOCR2`, 0.9B Qwen3.5, 96.58 OmniDocBench v1.6,
  Apache-2.0; stable vLLM ≥0.22.1, `gdn_prefill_backend="triton"`, card-exact prompt/postprocessing).
  Smoke-tested green on the default uv image, a10g-small, resolved vLLM 0.25.1 (5/5 pages, tags filtered,
  stamp OK). Evaluated MonkeyOCRv2 alongside it — deferred (see Deferred / tracked).
- **2026-07-08** — HunyuanOCR upstream repo swap: pinned `hunyuan-ocr.py` to the last 1.0 revision +
  added `hunyuan-ocr-1.5.py` (12 task types, locked sampling); `transformers<5.13` cap in both for the
  stable-vLLM HunyuanVL register breakage (vllm#47872). See the hunyuan gotcha above.
- **2026-07-01** — large full-page scan fixes ([#65](https://github.com/davanstrien/uv-scripts/pull/65)):
  surya vLLM-missing preflight; `dots` 8192→32768 + `--max-pixels`; `lighton-ocr2` 8192→16384; `glm` dropped
  `pyarrow<18` (→ `datasets` `Json` load crash) + `VLLM_USE_DEEP_GEMM=0` + `--max-pixels`; `pp-ocrv6`
  `--output-column` + collision guard. Then the output-column collision-guard + `--overwrite` sweep across
  the recipes ([#66](https://github.com/davanstrien/uv-scripts/pull/66)); `nanonets-ocr` 8192→32768.
- **Earlier** — per-script fixes are recorded in git history + the gotchas above; benchmark runs in `OCR-BENCHMARK.md`.

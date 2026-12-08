# cr.hf.co/uv-scripts/paddleocr

Shared PaddleOCR GPU runtime for [`../../pp-ocrv6.py`](../../pp-ocrv6.py) and
[`../../pp-doclayout.py`](../../pp-doclayout.py), public on the Hugging Face container registry:
https://huggingface.co/containers/uv-scripts/paddleocr

| Tag | Digest | Size |
|---|---|---:|
| `3.8-cu129` (also `latest`) | `sha256:2eb616524ac2e32024e705ed8b60529545a6d4e2682fee6813480d3e2712c72f` | 8.03 GB |

Built from this `Dockerfile` on an HF CPU Job (`cpu-upgrade`, 6m 53s, ~$0.003) with
`ghcr.io/osscontainertools/kaniko:v1.29.3-debug` (`FF_KANIKO_SHARED_BASE_CACHE=false`) and pushed
to `cr.hf.co`.

Why a shared custom image:
- Both `pp-ocrv6.py` and `pp-doclayout.py` previously downloaded the ~3.1 GiB `paddlepaddle-gpu`
  wheel from `paddlepaddle.org.cn` on every Job start (6–11 min cold start), pinned `cu126` (which
  silently fails on Blackwell `rtx-pro-6000`), and patched `importlib.metadata` for headless OpenCV.
- Baking `paddlepaddle-gpu==3.4.0` (`cu129`), `paddleocr==3.8.0`, `paddlex[ocr]==3.8.0`, and
  `libgl1`/`libglib2.0-0`/`libgomp1` onto `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` fixes
  Blackwell (`sm_120`) while keeping Turing (`t4-small`) and Ampere (`a10g-small`) support, drops
  the OpenCV metadata shim, and cuts Job runtime to ~40–66 s all-in.
- Model weights are not baked in; they pull from Hugging Face Hub at runtime.

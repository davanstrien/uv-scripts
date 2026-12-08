# cr.hf.co/uv-scripts/paddleocr-vl-1.8

Runtime image for [`../../paddleocr-vl-1.8.py`](../../paddleocr-vl-1.8.py), public on the Hugging Face
container registry: https://huggingface.co/containers/uv-scripts/paddleocr-vl-1.8

| Tag | Digest |
|---|---|
| `1.8-vllm-0.30.0` (also `latest`) | `sha256:94c064930127fd8dda0fa589dd79662037c45d21d80dc7abed89bf33a8f0fb14` |

Built from this `Dockerfile` and `paddle-requirements.lock` on an HF CPU Job (`cpu-upgrade`, ~12 minutes)
with `ghcr.io/osscontainertools/kaniko:v1.29.3-debug` (`FF_KANIKO_SHARED_BASE_CACHE=false`) and pushed to `cr.hf.co`.

Why a custom image:
- Stock `vllm/vllm-openai:v0.30.0` serves `PaddlePaddle/PaddleOCR-VL-1.8` natively, while PaddleOCR's
  Stage-1 layout model (`PP-DocLayoutV4`) requires PaddlePaddle GPU in its own isolated Python
  environment (`/opt/paddle`).
- Paddle's `cu129` wheel (`paddlepaddle-gpu==3.4.0`, ~3.1 GiB from `paddlepaddle.org.cn`) supports
  Ampere (`a10g`), Ada (`l4`/`l40s`), Hopper (`h100`), and Blackwell (`rtx-pro-6000`), whereas the
  older `cu126` wheel silently fails on Blackwell `sm_120`. Baking `/opt/paddle` into this image
  eliminates the 6–11 minute cold wheel download on every job and keeps the outer `uv` script install
  to `0.3–4 s`.
- Model weights (`PaddlePaddle/PP-DocLayoutV4` and `PaddlePaddle/PaddleOCR-VL-1.8`) are not baked in;
  they pull from Hugging Face Hub at runtime.

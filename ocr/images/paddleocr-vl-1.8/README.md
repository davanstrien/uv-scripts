# cr.hf.co/davanstrien/paddleocr-vl-1.8

Runtime image for [`../../paddleocr-vl-1.8.py`](../../paddleocr-vl-1.8.py), public on the Hugging Face
container registry: https://huggingface.co/containers/davanstrien/paddleocr-vl-1.8

| Tag | Digest |
|---|---|
| `1.8-vllm-0.30.0` (also `latest`) | `sha256:81e57adef09376105da4fe02159f322832e3e2124e9f7fe4cb365082992d84c0` |

Built with kaniko on an HF CPU Job (`cpu-upgrade`, about 16 minutes) and pushed to `cr.hf.co`.
The published digest was built before `paddle-requirements.lock` existed; the lockfile is that image's
`/opt/paddle` environment (`uv pip freeze`), so a rebuild reproduces it (`uv pip install --no-deps`).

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

# cr.hf.co/uv-scripts/minicpm-ocr

Runtime image for [`../../minicpm-ocr.py`](../../minicpm-ocr.py), public on the Hugging Face
container registry: https://huggingface.co/containers/uv-scripts/minicpm-ocr

| Tag | Digest |
|---|---|
| `1.0-vllm-5d35ce3` (also `latest`) | `sha256:868243197c7a556e3ffceb727cf553ea56bac3aa2ed3650d18a3548bfb1b6473` |

Built from this `Dockerfile` and `sdk-requirements.lock` on an HF CPU Job (`cpu-upgrade`, ~12.5 minutes)
with `ghcr.io/osscontainertools/kaniko:v1.29.3-debug` (`FF_KANIKO_SHARED_BASE_CACHE=false`) and pushed to `cr.hf.co`.
Why a custom image: MiniCPM-OCR's architecture is in vLLM main but not in a
vLLM release yet, and the SDK needs PaddlePaddle in its own environment. Drop it for a stock
`vllm/vllm-openai` tag plus a pip-installed SDK once a vLLM release has the architecture.

Build note: pip warns that `transformers 5.21.0.dev0` does not satisfy vLLM's
`transformers<5.21.0` (a pre-release of 5.21.0 is excluded by `<5.21.0`). This is OpenBMB's pin;
vLLM serves the model with it (smoke test, 27 Oct 2026).

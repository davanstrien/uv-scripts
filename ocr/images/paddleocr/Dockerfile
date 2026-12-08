# Shared PaddleOCR GPU runtime for Hugging Face Jobs: cr.hf.co/uv-scripts/paddleocr
#
# Shared runtime for ocr/pp-ocrv6.py and ocr/pp-doclayout.py:
# - Slim Debian Bookworm + Python 3.12 + uv base (no vLLM bloat; 8.03 GB compressed).
# - PaddlePaddle GPU 3.4.0 (cu129 — supports Turing/T4, Ampere/A10G/A100, Ada/L4/L40S,
#   Hopper/H200, and Blackwell/RTX PRO 6000) + PaddleOCR 3.8.0 + PaddleX[ocr] 3.8.0.
# - System libgl1 / libglib2.0-0 / libgomp1 installed so standard OpenCV works with no
#   importlib.metadata headless-cv2 shim.
# - Model weights are NOT baked in; they pull from Hugging Face Hub at runtime.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PADDLE_PDX_MODEL_SOURCE=huggingface \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libgl1 \
      libglib2.0-0 \
      libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN uv pip install --system --no-cache \
      --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ \
      --index-strategy unsafe-best-match \
      "paddlepaddle-gpu==3.4.0" \
      "paddleocr==3.8.0" \
      "paddlex[ocr]==3.8.0" \
 && uv --version \
 && python3 -c "import cv2, importlib.metadata as m; print('OK:', m.version('paddlepaddle-gpu'), m.version('paddleocr'), m.version('paddlex'), m.version('huggingface-hub'), cv2.__version__)"

CMD ["bash"]

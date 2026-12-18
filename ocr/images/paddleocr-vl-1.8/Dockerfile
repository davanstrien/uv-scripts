# PaddleOCR-VL-1.8 two-stage runtime for Hugging Face Jobs: cr.hf.co/uv-scripts/paddleocr-vl-1.8
#
# - Stock vllm/vllm-openai:v0.34.0 (amd64 digest-pinned) provides `vllm serve` for the 0.9B VLM
#   (includes vLLM #61458 batched PaddleOCR-VL vision encoder + PyTorch 2.14 / Triton 3.8).
# - Isolated `/opt/paddle` venv holds PaddlePaddle GPU 3.4.0 (cu129 — supports Ampere, Ada, Hopper,
#   and Blackwell sm_120) + PaddleOCR 3.8.0 (`paddleocr[doc-parser]`) + headless OpenCV so:
#     1. Paddle never conflicts with vLLM's system Python packages.
#     2. Jobs never wait 6-11 min downloading the 3.1 GiB cu129 wheel from paddlepaddle.org.cn.
#     3. `uv` is installed on PATH for `hf jobs uv run` with lightweight outer-script dependencies.
# - Model weights (`PaddlePaddle/PP-DocLayoutV4` and `PaddlePaddle/PaddleOCR-VL-1.8`) are not baked
#   into the image; they pull from Hugging Face Hub at runtime.
FROM vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484

ARG UV_VERSION=0.13.6

# paddle-requirements.lock is `uv pip freeze` of /opt/paddle in the published image (digest in README.md),
# so a rebuild installs the exact tested PaddleOCR environment rather than resolving transitives afresh.
COPY paddle-requirements.lock /tmp/paddle-requirements.lock
RUN python3 -m pip install --no-cache-dir "uv==${UV_VERSION}" \
 && uv venv /opt/paddle --python 3.12 \
 && uv pip install --python /opt/paddle/bin/python --no-cache --no-deps \
      --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ \
      --index-strategy unsafe-best-match \
      -r /tmp/paddle-requirements.lock \
 && rm -f /tmp/paddle-requirements.lock \
 && /opt/paddle/bin/python -c "\
import pathlib, sysconfig; \
sp = pathlib.Path(sysconfig.get_paths()['purelib']); \
(sp / '_paddle_headless_cv2.py').write_text('''import importlib.metadata as _m\n_orig_dist = _m.distribution\n_orig_ver = _m.version\ndef _d(name):\n    if name in ('opencv-contrib-python', 'opencv-python'):\n        for a in ('opencv-contrib-python-headless', 'opencv-python-headless'):\n            try:\n                return _orig_dist(a)\n            except _m.PackageNotFoundError:\n                pass\n    return _orig_dist(name)\ndef _v(name):\n    return _d(name).version\n_m.distribution = _d\n_m.version = _v\n'''); \
(sp / 'paddle_headless_cv2.pth').write_text('import _paddle_headless_cv2\n')" \
 && uv --version \
 && /opt/paddle/bin/python -c "import cv2, importlib.metadata as m; print('OK:', m.version('paddlepaddle-gpu'), m.version('paddleocr'), m.version('opencv-contrib-python'), cv2.__version__)"

ENTRYPOINT []
CMD ["bash"]

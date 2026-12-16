# Tesseract 5 CPU OCR runtime for Hugging Face Jobs: cr.hf.co/uv-scripts/tesseract
#
# Runtime for ocr/tesseract-ocr.py:
# - Slim Debian Bookworm + Python 3.12 + uv base.
# - Tesseract 5 binary + English and common European language packs preinstalled
#   so Jobs skip `apt-get update && apt-get install` on startup.
# - Uncommon --lang codes still fall back to best-effort apt-get inside the script.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      tesseract-ocr \
      tesseract-ocr-eng \
      tesseract-ocr-osd \
      tesseract-ocr-fra \
      tesseract-ocr-deu \
      tesseract-ocr-spa \
      tesseract-ocr-ita \
      tesseract-ocr-nld \
      tesseract-ocr-por \
      tesseract-ocr-lat \
 && rm -rf /var/lib/apt/lists/* \
 && uv --version \
 && tesseract --version \
 && tesseract --list-langs

CMD ["bash"]

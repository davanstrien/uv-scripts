# cr.hf.co/uv-scripts/tesseract

Tesseract 5 CPU OCR runtime for [`../../tesseract-ocr.py`](../../tesseract-ocr.py), public on the Hugging Face container registry:
https://huggingface.co/containers/uv-scripts/tesseract

| Tag | Digest | Size |
|---|---|---:|
| `5-bookworm` (also `latest`) | `sha256:b0b18b7452e66fded3168d6a77afe9f1a7873f5cf59beefe83e7c8fab198a3cc` | 121.8 MB |

Built from this `Dockerfile` on an HF CPU Job (`cpu-basic`, ~25 s, `<$0.001`) via
`hf containers build --job` (Kaniko, no local Docker daemon):

```bash
hf buckets sync ocr/images/tesseract hf://buckets/<ns>/<bucket>/tesseract
hf containers create uv-scripts/tesseract --private
hf containers build --job --flavor cpu-basic \
    -t cr.hf.co/uv-scripts/tesseract:5-bookworm \
    -t cr.hf.co/uv-scripts/tesseract:latest \
    hf://buckets/<ns>/<bucket>/tesseract
# After smoke-testing private pulls, flip public via the Hub UI or:
# PUT https://huggingface.co/api/containers/uv-scripts/tesseract/settings {"private": false}
```

Why a custom image:
- `tesseract-ocr.py` previously ran `apt-get update && apt-get install -y tesseract-ocr` on every Job start and failed if apt was blocked.
- Baking Tesseract 5.3.0 + `eng`, `deu`, `fra`, `ita`, `lat`, `nld`, `osd`, `por`, `spa` onto `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` keeps the image tiny (121.8 MB compressed), cuts cold pull to ~11 s, and lets default Jobs runs skip `apt-get` completely while keeping best-effort apt fallback for unbundled `--lang` packs.

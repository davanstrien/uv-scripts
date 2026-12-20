# cr.hf.co/uv-scripts/vllm

Mirror of `vllm/vllm-openai:v0.35.0` for [`../../granite-docling-v2-saturate.py`](../../granite-docling-v2-saturate.py) and [`../../granite-docling-v2-bucket.py`](../../granite-docling-v2-bucket.py), public on the Hugging Face container registry:
https://huggingface.co/containers/uv-scripts/vllm

| Tag | Source | Manifest list digest |
|---|---|---|
| `v0.35.0` | `vllm/vllm-openai:v0.35.0` | `sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56` |

Mirrored verbatim with preserved gzip layers and source digests via `hf containers copy --job --preserve-digests` (no Dockerfile or rebuild):

```bash
hf containers create uv-scripts/vllm --private
hf containers copy --job --preserve-digests \
    vllm/vllm-openai:v0.35.0 \
    cr.hf.co/uv-scripts/vllm:v0.35.0
# After smoke-testing private pulls, flip public via the Hub UI or:
# PUT https://huggingface.co/api/containers/uv-scripts/vllm/settings {"private": false}
```

Why mirror to `cr.hf.co`:
- `cr.hf.co/vllm/vllm:v0.35.0` is not yet published, so the two Granite Docling V2 recipes declare this org mirror instead of pulling from Docker Hub on every cold start.
- Keeps the image on `cr.hf.co` alongside the other `uv-scripts` runtime images and protects the recipes against Docker Hub pull limits.
- Model weights are not baked in; they pull from Hugging Face Hub at runtime.

# cr.hf.co/uv-scripts/cohere-transcribe-2-vllm

Mirror of `vllm/vllm-openai:cohere-asr-v2` for [`../../cohere-transcribe-2-saturate.py`](../../cohere-transcribe-2-saturate.py), public on the Hugging Face container registry:
https://huggingface.co/containers/uv-scripts/cohere-transcribe-2-vllm

| Tag | Source | Manifest list digest | `linux/amd64` digest | `amd64` size |
|---|---|---|---|---:|
| `cohere-asr-v2` | `vllm/vllm-openai:cohere-asr-v2` | `sha256:e9017cae8e0c7ef40f68fe4dd811b355a327fb88bf5d0449b9e6d5f4b3480901` | `sha256:6aeb193125b6d13449d20a6d85c570a3d3040c8064650a54dcad5a1e62efc03a` | 10.48 GB |

Mirrored verbatim with preserved gzip layers and source digests via `hf containers copy --job --preserve-digests` (~2 min, no Dockerfile or rebuild):

```bash
hf containers create uv-scripts/cohere-transcribe-2-vllm --private
hf containers copy --job --preserve-digests \
    vllm/vllm-openai:cohere-asr-v2 \
    cr.hf.co/uv-scripts/cohere-transcribe-2-vllm:cohere-asr-v2
# After smoke-testing private pulls, flip public via the Hub UI or:
# PUT https://huggingface.co/api/containers/uv-scripts/cohere-transcribe-2-vllm/settings {"private": false}
```

Why mirror to `cr.hf.co`:
- `cohere-asr-v2` is a special Docker Hub branch tag (absent from `cr.hf.co/vllm/vllm`) that took **7m 45s** to pull cold from Docker Hub on `a10g-small` (2026-12-08).
- Pulling the preserved-gzip mirror from `cr.hf.co` took **96 s** cold on `a10g-small` (2026-12-16, ~4.8× faster) and protects the recipe against upstream branch-tag overwrites or Docker Hub pull limits.
- Model weights are not baked in; they pull from Hugging Face Hub at runtime.

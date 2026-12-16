# cr.hf.co/uv-scripts/sglang-omni

Shared SGLang-Omni GPU runtime for [`../../nemotron-transcribe-saturate.py`](../../nemotron-transcribe-saturate.py) and [`../../moss-transcribe-diarize-server.py`](../../moss-transcribe-diarize-server.py), public on the Hugging Face container registry:
https://huggingface.co/containers/uv-scripts/sglang-omni

| Tag | Digest | Size |
|---|---|---:|
| `61a23967` (also `latest`) | `sha256:46ff5bd1daeac939b17c72e7beb85ab2e152b48aa34942b0434fbcf797a36ff7` | 24.32 GB |

Built from this `Dockerfile` on an HF CPU Job (`cpu-xl`, ~20 min, `~$0.33`) via `hf containers build --job` (Kaniko, no local Docker daemon):

```bash
hf buckets sync transcription/images/sglang-omni hf://buckets/<ns>/<bucket>/sglang-omni
hf containers create uv-scripts/sglang-omni --private
hf containers build --job --flavor cpu-xl \
    -t cr.hf.co/uv-scripts/sglang-omni:61a23967 \
    -t cr.hf.co/uv-scripts/sglang-omni:latest \
    hf://buckets/<ns>/<bucket>/sglang-omni
# After smoke-testing private pulls, flip public via the Hub UI or:
# PUT https://huggingface.co/api/containers/uv-scripts/sglang-omni/settings {"private": false}
```

Why a shared custom image:
- `nemotron-transcribe-saturate.py` previously depended on a personal Docker Hub repo (`hongccc/sglang-omni`) and installed SGLang-Omni from a GitHub tarball into `/opt/sglang-omni-venv` on every Job start.
- `moss-transcribe-diarize-server.py` previously had no `[tool.hf-jobs]` header and required a 5-line `bash -c "pip install -q uv; git clone ..."` launch wrapper.
- Baking SGLang-Omni commit `61a23967` into `/opt/sglang-omni-venv` lets both scripts run directly via `hf jobs uv run` with zero runtime `git clone` or `pip install`.
- Model weights are not baked in; they pull from Hugging Face Hub at runtime. Retire this custom image once upstream `lmsysorg/sglang-omni` publishes a versioned image supporting both models.

# Shared SGLang-Omni GPU runtime for Hugging Face Jobs: cr.hf.co/uv-scripts/sglang-omni
#
# Shared runtime for transcription/nemotron-transcribe-saturate.py and
# transcription/moss-transcribe-diarize-server.py:
# - Built from the pinned upstream SGLang-Omni base image (CUDA + PyTorch + FlashInfer + uv)
#   so Jobs no longer depend on a personal Docker Hub repo at runtime.
# - Pre-installs SGLang-Omni (pinned commit 61a23967, which includes both Nemotron 3.5
#   Transcribe and MOSS-Transcribe-Diarize support) into /opt/sglang-omni-venv so Jobs skip
#   runtime git clone / pip install.
# - Model weights are NOT baked in; they pull from Hugging Face Hub at runtime.
FROM hongccc/sglang-omni@sha256:06ed306707bcf3d9e9beb5ba7ce66f09a666cac11c23455ece50c34199c0e985

ARG SGLANG_OMNI_COMMIT=61a23967f010de309e65e6f1b1c3819be4b51e86
ENV SGLANG_OMNI_VENV=/opt/sglang-omni-venv

RUN uv venv -p 3.12 "${SGLANG_OMNI_VENV}" \
 && uv pip install --no-cache --python "${SGLANG_OMNI_VENV}/bin/python" \
      --prerelease=allow \
      "sglang-omni @ https://github.com/sgl-project/sglang-omni/archive/${SGLANG_OMNI_COMMIT}.tar.gz" \
 && uv --version \
 && "${SGLANG_OMNI_VENV}/bin/sgl-omni" --help >/dev/null \
 && "${SGLANG_OMNI_VENV}/bin/python" -c "import sglang_omni, importlib.metadata as m; print('OK:', m.version('sglang-omni'))"

CMD ["bash"]

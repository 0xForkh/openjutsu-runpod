FROM alpine/git:2.47.2 AS source
ARG COMFYUI_COMMIT=98cc0bf84b7cb1383654c5b402e7612d875d6d22
ARG H3_SWAP_COMMIT=0670e4fdf95adf2262caa4b81afed2a9c4ae4b7b
RUN git init /comfy && cd /comfy && \
    git fetch --depth 1 https://github.com/comfyanonymous/ComfyUI.git ${COMFYUI_COMMIT} && \
    git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${COMFYUI_COMMIT}" && rm -rf .git
RUN git init /h3 && cd /h3 && \
    git fetch --depth 1 https://github.com/akatz-labs/h3-character-swap-tool.git ${H3_SWAP_COMMIT} && \
    git checkout --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${H3_SWAP_COMMIT}"
COPY patches /patches
RUN cd /h3 && git apply --directory=worker_nodes/h3_character_swap /patches/h3-stage-handoff.patch

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ffmpeg/ffprobe for the node pack, gcc for Triton's JIT launcher stubs.
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg gcc libc6-dev libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# CUDA 13 PyTorch: ComfyUI only enables comfy-kitchen's CUDA kernels (int8/nvfp4 matmuls, int8 attention) on cu130+.
RUN pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1+cu130 torchvision==0.24.1+cu130 torchaudio==2.9.1+cu130

WORKDIR /app
COPY --from=source /comfy /app/ComfyUI
COPY --from=source /h3/worker_nodes/h3_character_swap /app/ComfyUI/custom_nodes/h3_character_swap

RUN pip install -r /app/ComfyUI/requirements.txt \
      -r /app/ComfyUI/custom_nodes/h3_character_swap/requirements.txt \
      sageattention==1.0.6 \
      "runpod>=1.7.0" \
      requests \
      websocket-client && \
    python -c "import torch, sageattention, comfy_kitchen, triton; \
assert torch.__version__ == '2.9.1+cu130', torch.__version__; \
assert torch.version.cuda.startswith('13'), torch.version.cuda; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__, 'sageattention ok')"

COPY weights.json handler.py composite.py /app/
COPY workflows /app/workflows

RUN python -c "import handler, json; json.load(open('/app/workflows/swap.api.json'))"

CMD ["python", "-u", "/app/handler.py"]

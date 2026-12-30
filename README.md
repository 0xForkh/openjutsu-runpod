# Openjutsu on RunPod Serverless

RunPod Serverless worker for Openjutsu-style character swap: **MiniMax H3** (ref2va, pruned int8 ConvRot) with Akatz Labs' `h3_character_swap_v1.5` LoRA and **SAM 3.1** person masks, run by a resident ComfyUI. A clip and a character image go in, and the clip comes back with the largest person replaced and the source audio kept.

Image: `ghcr.io/0xforkh/openjutsu-runpod:latest`, built by `.github/workflows/docker.yml` on every push to `main`.

## Stack

- ComfyUI `98cc0bf84b` (v0.41.0) and `akatz-labs/h3-character-swap-tool` `worker_nodes/h3_character_swap` at `0670e4f`, both fetched at pinned commits during the build. The node pack runs unpatched: the image has `ffmpeg`/`ffprobe`, so `resolution` stays the upstream strings `"480"`/`"768"`.
- Workflow `workflows/swap.api.json`, taken from [Comfy-Org/comfy-openjutsu](https://github.com/Comfy-Org/comfy-openjutsu) and changed to default to the DMAD 4-step LoRA with string resolutions.
- Python 3.12 with **PyTorch 2.9.1+cu130**. ComfyUI enables comfy-kitchen's CUDA kernels (int8 ConvRot matmuls, NVFP4, int8 attention) only with CUDA 13 PyTorch; on cu128 they fall back to eager dequantisation. The endpoint therefore allows only CUDA 13.x driver hosts.
- `sageattention` 1.0.6 (Triton). At start the worker runs a small SageAttention kernel on the GPU and passes `--use-sage-attention` only if it works. The H3 transformer itself uses the graph's `ModelAttentionBackend` (comfy-kitchen int8 attention) unless `attention` says otherwise.
- ComfyUI starts once per worker with `--use-sage-attention --fast fp16_accumulation --highvram` (`--highvram` only when VRAM is at least 80 GB). If a launch fails, the worker drops flag groups from the end and launches again.

## Speed presets

| `lora` | LoRA | Steps | Sampler / scheduler | Shift (video / audio) |
| --- | --- | --- | --- | --- |
| `dmad4` (default) | `Kijai/MiniMax-H3-experimental` `minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16` | 4 | `lcm` / `simple` | 12 / 2 |
| `turbo8` | `lightx2v/Minimax-h3-Turbo` `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16` | 8 | `er_sde` / `normal` | 12 / 3 |

DMAD's model card specifies `lcm` + `simple` with shift 12/2 ("ODE samplers such as euler are not their operating point"). `turbo8` keeps Akatz's settings.

## Weights

`weights.json` pins each file's revision, byte size and SHA-256 (46.7 GB with the NVFP4 text encoder):

| File | Repository @ revision | Size |
| --- | --- | --- |
| `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot` | `Comfy-Org/MiniMax-H3` @ `1c41cfca` | 21.0 GB |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq` (`TEXT_ENCODER=nvfp4`, default) | `Comfy-Org/MiniMax-H3` @ `1c41cfca` | 15.7 GB |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot` (`TEXT_ENCODER=int8`) | `Comfy-Org/MiniMax-H3` @ `1c41cfca` | 27.1 GB |
| `vae/minimax_h3_video_vae_fp16`, `vae/minimax_h3_audio_vae_fp32` | `Comfy-Org/MiniMax-H3` @ `1c41cfca` | 5.8 GB |
| `checkpoints/sam3.1_multiplex_fp16` | `Comfy-Org/sam3.1` @ `7bb83747` | 1.7 GB |
| `loras/h3_character_swap_v1.5` | `akatz-ai/MiniMax-H3-Character-Swap-LoRA` @ `d06323b7` | 0.2 GB |
| `loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16` | `Kijai/MiniMax-H3-experimental` @ `43680538` | 0.4 GB |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16` | `lightx2v/Minimax-h3-Turbo` @ `3ec17a32` | 2.0 GB |

Weights are not in the image. At start the worker uses `/runpod-volume/models` when a network volume is attached (verified files are skipped, so a volume downloads once), otherwise `/tmp/models`. `WEIGHTS_DIR` overrides both. Each file is split into 256 MB ranged parts fetched by 16 threads straight from the resolved CDN URL. Parts resume from their last byte after errors, and each file is SHA-256-checked as soon as its last part lands. `ComfyUI/models/{diffusion_models,text_encoders,vae,checkpoints,loras}` are symlinked into the weights directory. The NVFP4 text encoder also runs on non-Blackwell GPUs.

## API

```json
{
  "input": {
    "video_url": "https://.../clip.mp4",
    "character_url": "https://.../character.png",
    "start_time": 0,
    "duration": 10,
    "resolution": "768",
    "lora": "dmad4",
    "seed": 904239
  }
}
```

| Field | Default | Notes |
| --- | --- | --- |
| `video_b64` / `video_url` | required | One continuous shot with a person in the part's first frame. |
| `character_b64` / `character_url` | required | Character image. |
| `anchor_b64` / `anchor_url` | none | Optional first frame of the character in the scene (graph nodes `anchor_image` and `anchor_fit`). |
| `start_time` | `0` | Seconds. |
| `duration` | `10` | 5 to 15 s. |
| `resolution` | `"768"` | `"768"` (up to 1.0 MP, for example 1344×736) or `"480"` (up to 0.5 MP). |
| `lora` | `"dmad4"` | `"dmad4"` or `"turbo8"`. |
| `steps` | 4 / 8 | Defaults per `lora`. |
| `sampler`, `scheduler` | per `lora` | Overrides. |
| `seed` | random | 0 to 2^32-1. |
| `prompt` | `""` | Extra direction, appended to the swap instruction. |
| `attention` | `"kitchen"` | H3 transformer attention: `kitchen` (comfy-kitchen int8), `pytorch`, or `global` (ComfyUI's launch default, SageAttention when it is enabled). |
| `upload_url` | none | Presigned PUT URL; the MP4 is uploaded there instead of being returned as base64. |

Output: `video_b64` (or `uploaded: true`), `width`, `height`, `frames`, `fps`, `gen_s` (prompt submit to finished), `comfy_exec_s`, `cold`, `lora`, `steps`, `sampler`, `scheduler`, `resolution`, `seed`, and `init_metrics` (`gpu`, `vram_gb`, `cuda`, `torch`, `download_s`, `comfy_boot_s`, `total_init_s`, `sage_attention`, `comfy_flags`, `text_encoder`). Errors come back as `{"error": "..."}`.

## Benchmark

The same 10 s clip (1280×720, 24 fps), the same character image, seed 904239, 768p (1344×736, 240 frames), no anchor, on RTX PRO 6000 Blackwell Server Edition (96 GB):

| Run | Steps | Init (download + ComfyUI boot) | `gen_s` |
| --- | --- | --- | --- |
| Pod baseline (Akatz Turbo 8-step, PyTorch cu128) | 8 | n/a | 860 s |
| Serverless `dmad4`, cold, worker A | 4 | 57 s (49.1 + 7.8) | 289 s |
| Serverless `dmad4`, cold, worker B | 4 | 77 s (65.2 + 11.8) | 346 s |
| Serverless `dmad4`, warm, worker B | 4 | 0 | 339 s |

Warm and cold jobs on the same worker differ by only about 7 s: sampling dominates, and the node pack moves models between GPU and pinned RAM at each stage anyway. The gap between the two workers is a difference between hosts. The image pull adds a few minutes to the very first start on a host; FlashBoot and the host's image cache cover that afterwards.

## RunPod setup

- Template: image `ghcr.io/0xforkh/openjutsu-runpod:latest`, container disk 80 GB, env `TEXT_ENCODER=nvfp4`, `DOWNLOAD_THREADS=16`, `VERIFY=sha256`.
- Endpoint: `BLACKWELL_96` (RTX PRO 6000), FlashBoot on (`-fb` name suffix), `workersMin: 0`, `workersMax: 2`, `idleTimeout: 15`, `executionTimeoutMs: 900000`, `allowedCudaVersions: 13.0,13.1,13.2`.
- Locations: `CA-MTL-3,EUR-IS-1,EUR-IS-2`, the datacentres with RTX PRO 6000 capacity outside the H3 licence's Excluded Territories (see below).
- Other environment variables: `WEIGHTS_DIR`, `DOWNLOAD_PART_MB` (256), `SAGE_ATTENTION` (`1`; `0` disables it), `HIGHVRAM` (`auto`, `1`, `0`), `COMFY_ARGS` (extra ComfyUI flags).

## Licences

This wrapper is MIT. ComfyUI is GPL-3.0. The `h3_character_swap` node pack is GPL-3.0 and is fetched unmodified from its upstream repository at build time. The workflow is derived from Comfy-Org/comfy-openjutsu (MIT) and Akatz Labs' workflow (MIT).

MiniMax H3, its LoRAs and its outputs fall under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). Its Applicable Territory excludes the **European Union, the United Kingdom, the Republic of Korea and the United States**, and use (including running the model) outside the Applicable Territory is not licensed. That is why the endpoint is limited to Canadian and Icelandic datacentres. Commercial products must display "MiniMax H3". SAM 3.1 is under the SAM License. The Turbo LoRA is Apache-2.0.

MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.

# Openjutsu on RunPod Serverless

RunPod Serverless worker for Openjutsu-style character swap: **MiniMax H3** (ref2va, pruned int8 ConvRot) with Akatz Labs' `h3_character_swap_v1.5` LoRA and **SAM 3.1** person masks, run by a resident ComfyUI. A clip and a character image go in, and the clip comes back with the largest person replaced and the source audio kept. By default only the swapped person is pasted back onto the untouched source frames at the source resolution, so backgrounds, HUDs and tickers stay pixel-exact even though H3 renders at 480p or 768p.

Image: `ghcr.io/0xforkh/openjutsu-runpod:latest`, built by `.github/workflows/docker.yml` on every push to `main`.

## Stack

- ComfyUI `98cc0bf84b` (v0.41.0) and `akatz-labs/h3-character-swap-tool` `worker_nodes/h3_character_swap` at `0670e4f`, both fetched at pinned commits during the build. The image has `ffmpeg`/`ffprobe`, so `resolution` stays the upstream strings `"480"`/`"768"`.
- One patch to the node pack, `patches/h3-stage-handoff.patch`: `stage_handoff()` (called 4 times per window to move every model to RAM) returns early when `H3_STAGE_HANDOFF=0`. The worker sets it when the GPU has at least 80 GB (`STAGE_HANDOFF`: `auto`, `1`, `0`), where all models plus the sampling workspace fit; ComfyUI still evicts on demand.
- Workflow `workflows/swap.api.json`, taken from [Comfy-Org/comfy-openjutsu](https://github.com/Comfy-Org/comfy-openjutsu) and changed to default to the DMAD 4-step LoRA with string resolutions.
- Python 3.12 with **PyTorch 2.9.1+cu130**. ComfyUI enables comfy-kitchen's CUDA kernels (int8 ConvRot matmuls, NVFP4, int8 attention) only with CUDA 13 PyTorch; on cu128 they fall back to eager dequantisation. The endpoint therefore allows only CUDA 13.x driver hosts.
- `sageattention` 1.0.6 (Triton). At start the worker runs a small SageAttention kernel on the GPU and passes `--use-sage-attention` only if it works. The H3 transformer itself uses the graph's `ModelAttentionBackend` (comfy-kitchen int8 attention) unless `attention` says otherwise: on the same RTX PRO 6000 worker, `global` (SageAttention 1) took 438.6 s against 330.5 s for `kitchen`. SageAttention 2.x has no Linux wheel for PyTorch 2.9.1+cu130 (PyPI stops at 1.0.6; prebuilt 2.x wheels are Windows-only), so it would need a CUDA source build and is not used.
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
| `attention` | `"kitchen"` | H3 transformer attention: `kitchen` (comfy-kitchen int8), `pytorch`, or `global` (ComfyUI's launch default, SageAttention when it is enabled). `DEFAULT_ATTENTION` changes the default. |
| `single_pass` | `false` | One H3 window covering the whole clip (up to 362 frames) instead of 124-frame windows with 18 frames of history. Slower: attention cost grows with the square of the window (one 243-frame window sampled in 255 s against 86 + 106 s for two windows). `DEFAULT_SINGLE_PASS=1` changes the default. |
| `composite_original` | `true` | Paste only the swapped person onto the source frames at the source resolution, with the source audio. `false` returns the H3 render at its own resolution. |
| `composite_mask` | `"union"` | `union`: the SAM 3.1 mask of the source person joined with a SAM 3.1 track of the person in the H3 render, so both the old silhouette and the new character's hair and shoulders are covered. `source`: the source mask only (skips the second SAM pass, about 15–20 s). If SAM finds no one in the render, the source mask is used. |
| `composite_dilate_px` | `8` | Mask dilation in source pixels. |
| `composite_feather_px` | `6` | Edge feather in source pixels (Gaussian, sigma = feather / 2). |
| `composite_tone_match` | `true` | Shift the pasted layer by the per-frame median difference between source and render in a 64 px band outside the pasted area. H3 renders the frame a few levels darker than the source, which otherwise shows as a faint step where the old silhouette was refilled with H3 background. |
| `preserve_boxes` | `[]` | `[x, y, width, height]` boxes in source pixels that always keep the source, for overlays the person's mask touches (for example a ticker band under a desk shot). |
| `output_crf` | `16` | x264 CRF of the composite. |
| `upload_url` | none | Presigned PUT URL; the MP4 is uploaded there instead of being returned as base64. |

The worker first cuts `[start_time, start_time + duration)` once, at the source resolution and 24 fps CFR: an FFV1 plate for compositing and an x264 CRF 12 proxy for ComfyUI. H3 frames, masks and plate therefore line up frame for frame even when the source is 25 or 30 fps. The composite maps the H3 canvas back through the same cover-scale and centre crop that `H3CharacterSwapPrepareVideo` applied, so the H3 frames land exactly on the source.

Output: `video_b64` (or `uploaded: true`), `width`, `height`, `frames`, `fps`, `gen_s` (H3 graph, prompt submit to finished), `total_s` (normalisation, H3, render mask pass and composite), `normalize_s`, `mask_pass_s`, `composite_s`, `composite_mask` (the mask actually used), `composite_device`, `tone_offset_rgb`, `h3_width`, `h3_height`, `window_frames`, `node_times` (the slowest ComfyUI nodes, with `progress_max` = steps for sampling nodes), `comfy_exec_s`, `cold`, the effective settings, and `init_metrics` (`gpu`, `vram_gb`, `ram_gb`, `ram_limit_gb`, `cuda`, `torch`, `download_s`, `comfy_boot_s`, `total_init_s`, `sage_attention`, `comfy_flags`, `models_resident`, `text_encoder`). Errors come back as `{"error": "..."}`.

## Benchmark

The same 10 s clip, the same character image, seed 904239, `dmad4` 4 steps, `kitchen` attention unless noted, no anchor, 240 frames. Two-pass means 124-frame windows with 18 frames of history. `gen_s` is the H3 graph; `total_s` adds input normalisation, the render mask pass and the composite. Cost is billed worker time (execution plus init for a cold job, plus 15 s idle) at the measured rate: RTX PRO 6000 $3.69/hr, RTX 5090 $1.89/hr (balance deltas matched both list prices within 3%).

| Run | GPU | H3 canvas | Output | `gen_s` | `total_s` | Cost per 10 s clip |
| --- | --- | --- | --- | --- | --- | --- |
| Pod baseline (Akatz Turbo 8-step, PyTorch cu128) | RTX PRO 6000 | 1344×736 | render | 860 s | n/a | n/a |
| `global` attention (SageAttention 1), cold | RTX PRO 6000 | 1344×736 | render | 438.6 s | n/a | $0.52 |
| `kitchen` attention, same worker, warm | RTX PRO 6000 | 1344×736 | render | 330.5 s | n/a | $0.34 |
| `kitchen`, other hosts | RTX PRO 6000 | 1344×736 | render | 289–346 s | n/a | $0.30–0.36 |
| `kitchen` 480p, same worker, warm | RTX PRO 6000 | 928×512 | render | 154.5 s | n/a | $0.16 |
| `single_pass` (one 243-frame window), cold | RTX PRO 6000 | 1344×736 | render | 359.2 s | 361.2 s | $0.37 |
| Two-pass, cold | RTX 5090 | 1344×736 | render | 316.3 s | 318.4 s | $0.21 |
| Two-pass, 1080p source, `composite_original`, cold | RTX 5090 | 1344×736 | 1920×1080 | 319–326 s | 355–363 s | $0.25 cold, $0.19 warm |
| Two-pass 480p, 1080p source, `composite_original`, warm | RTX 5090 | 928×512 | 1920×1080 | 149.8 s | 178.6 s | $0.09 |

Where the time goes (5090, 768p, two-pass): sampling 86 + 105 s, reference and Qwen encoding 22 + 26 s, `H3CharacterSwapPrepareVideo` 16 s, SAM 3.1 track 11 s, VAE decode 2 × 9 s, masked VAE encode 2 × 8 s, mask expansion 8 s; then the render mask pass 20 s and the composite 10–11 s on the GPU. The RTX 5090 samples as fast as the RTX PRO 6000 at half the price; with 32 GB it keeps the stage handoffs and offloads to RAM (its workers have an 87.5 GB container memory limit). Cold starts on a new host take 5–8 minutes before the job starts (image pull plus 47 GB of weights); the pull is not billed.

## RunPod setup

- Template: image `ghcr.io/0xforkh/openjutsu-runpod:<commit>` (pin the commit; `:latest` is also pushed), container disk 80 GB, env `TEXT_ENCODER=nvfp4`, `DOWNLOAD_THREADS=16`, `VERIFY=sha256`.
- Endpoint: GPU pools `ADA_32_PRO,BLACKWELL_96` (RTX 5090 first, RTX PRO 6000 as fallback), FlashBoot on (`-fb` name suffix), `workersMin: 0`, `workersMax: 1`, `idleTimeout: 15`, `executionTimeoutMs: 1800000`, `allowedCudaVersions: 13.0,13.1,13.2`.
- Locations: `EUR-IS-1,EUR-IS-2,EUR-NO-1,CA-MTL-3` (Iceland, Norway, Canada), datacentres with RTX 5090 or RTX PRO 6000 capacity outside the H3 licence's Excluded Territories (see below). EU datacentres such as `EU-CZ-1` and `EU-RO-1` also have RTX 5090s but are excluded.
- Other environment variables: `WEIGHTS_DIR`, `DOWNLOAD_PART_MB` (256), `SAGE_ATTENTION` (`1`; `0` disables it), `HIGHVRAM` (`auto`, `1`, `0`), `STAGE_HANDOFF` (`auto`, `1`, `0`), `DEFAULT_ATTENTION`, `DEFAULT_SINGLE_PASS`, `COMFY_ARGS` (extra ComfyUI flags).

## Licences

This wrapper is MIT. ComfyUI is GPL-3.0. The `h3_character_swap` node pack is GPL-3.0 and is fetched unmodified from its upstream repository at build time. The workflow is derived from Comfy-Org/comfy-openjutsu (MIT) and Akatz Labs' workflow (MIT).

MiniMax H3, its LoRAs and its outputs fall under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE). Its Applicable Territory excludes the **European Union, the United Kingdom, the Republic of Korea and the United States**, and use (including running the model) outside the Applicable Territory is not licensed. That is why the endpoint is limited to Icelandic, Norwegian and Canadian datacentres (Iceland and Norway are not EU members). Commercial products must display "MiniMax H3". SAM 3.1 is under the SAM License. The Turbo LoRA is Apache-2.0.

MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.

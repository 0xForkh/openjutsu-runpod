"""Paste the swapped person from the H3 render onto the untouched source frames at source resolution."""
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BATCH = 8
TONE_RING_PX = 64


def probe(path: Path) -> tuple:
    """(width, height, frames) of the first video stream."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,nb_frames", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout.strip()
    w, h, n = out.split(",")[:3]
    return int(w), int(h), int(n) if n.isdigit() else None


def prepared_geometry(src_w: int, src_h: int, gen_w: int, gen_h: int) -> tuple:
    """Size and crop offset of the source after H3CharacterSwapPrepareVideo's cover-scale, before its centre crop."""
    dar = src_w / src_h
    scaled_w = math.ceil(max(gen_w, gen_h * dar) - 1e-6)
    scaled_h = math.ceil(max(gen_h, gen_w / dar) - 1e-6)
    return scaled_w, scaled_h, (scaled_w - gen_w) // 2, (scaled_h - gen_h) // 2


def _reader(path: Path, w: int, h: int):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def _gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, math.ceil(sigma * 3))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1))


def _dilate(x: torch.Tensor, radius: int) -> torch.Tensor:
    # Separable square max filter: same result as one (2r+1)^2 window, far cheaper on the CPU path.
    if radius <= 0:
        return x
    x = F.max_pool2d(x, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return F.max_pool2d(x, (2 * radius + 1, 1), stride=1, padding=(radius, 0))


def _tone_offset(src: torch.Tensor, gen: torch.Tensor, covered: torch.Tensor, ring_px: int) -> torch.Tensor:
    """Per-frame, per-channel median of source minus render in a band just outside the pasted area.

    H3 renders the whole frame a few levels off the source; without this the edge of the old person's
    silhouette, refilled by H3 background, shows as a faint tone step against the original background.
    """
    ring = (_dilate(covered, ring_px) > 0) & (covered == 0)
    offsets = torch.zeros(src.shape[0], 3, 1, 1, device=src.device)
    for i in range(src.shape[0]):
        sel = ring[i, 0]
        if int(sel.sum()) >= 1000:
            offsets[i, :, 0, 0] = (src[i][:, sel] - gen[i][:, sel]).median(dim=1).values
    return offsets.clamp(-24, 24)


def _to_source(x: torch.Tensor, geom: tuple, size: tuple, mode: str) -> torch.Tensor:
    # Replicate-pad over the cropped margin so a person touching the frame edge stays covered there.
    scaled_w, scaled_h, ox, oy = geom
    gh, gw = x.shape[-2:]
    x = F.pad(x, (ox, scaled_w - gw - ox, oy, scaled_h - gh - oy), mode="replicate")
    return F.interpolate(x, size=size, mode=mode, align_corners=False)


def composite(source: Path, generated: Path, masks: np.ndarray, out: Path, **kwargs) -> dict:
    """masks: (frames, gen_h, gen_w) bool person masks at the H3 canvas. Audio is taken from `source`."""
    if torch.cuda.is_available():
        try:
            return {**_composite(source, generated, masks, out, "cuda", **kwargs), "composite_device": "cuda"}
        except torch.OutOfMemoryError:
            # ComfyUI may hold nearly all VRAM on smaller GPUs; the CPU path is slower but identical.
            torch.cuda.empty_cache()
    return {**_composite(source, generated, masks, out, "cpu", **kwargs), "composite_device": "cpu"}


def _composite(source: Path, generated: Path, masks: np.ndarray, out: Path, device: str, dilate_px: int = 8,
               feather_px: float = 6.0, preserve_boxes=(), crf: int = 16, tone_match: bool = True) -> dict:
    src_w, src_h, _ = probe(source)
    gen_w, gen_h, _ = probe(generated)
    if masks.shape[1:] != (gen_h, gen_w):
        raise RuntimeError(f"mask {masks.shape[1:]} does not match render {gen_h}x{gen_w}")
    geom = prepared_geometry(src_w, src_h, gen_w, gen_h)
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{src_w}x{src_h}",
         "-r", "24", "-i", "pipe:0", "-i", str(source), "-map", "0:v:0", "-map", "1:a:0?",
         "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    frames, offsets = 0, []
    src_iter, gen_iter = _reader(source, src_w, src_h), _reader(generated, gen_w, gen_h)
    try:
        with torch.inference_mode():
            while frames < len(masks):
                src_b, gen_b = [], []
                for s, g in zip(src_iter, gen_iter):
                    src_b.append(s)
                    gen_b.append(g)
                    if len(src_b) == BATCH or frames + len(src_b) == len(masks):
                        break
                if not src_b:
                    break
                n = len(src_b)
                src_t = torch.from_numpy(np.stack(src_b)).to(device).permute(0, 3, 1, 2).float()
                gen_t = torch.from_numpy(np.stack(gen_b)).to(device).permute(0, 3, 1, 2).float()
                m = torch.from_numpy(masks[frames:frames + n]).to(device)[:, None].float()
                gen_up = _to_source(gen_t, geom, (src_h, src_w), "bicubic")
                person = (_to_source(m, geom, (src_h, src_w), "bilinear") > 0.5).float()
                alpha = _dilate(person, dilate_px)
                if tone_match:
                    offset = _tone_offset(src_t, gen_up, _dilate(alpha, math.ceil(feather_px)), TONE_RING_PX)
                    gen_up = gen_up + offset
                    offsets.append(offset.flatten(1).cpu())
                alpha = _gaussian(alpha, feather_px / 2).clamp(0, 1)
                for x, y, w, h in preserve_boxes:
                    alpha[..., max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 0
                mixed = src_t + (gen_up - src_t) * alpha
                enc.stdin.write(mixed.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy().tobytes())
                frames += n
    finally:
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("composite encoding failed")
    if frames != len(masks):
        raise RuntimeError(f"composite covered {frames} of {len(masks)} frames")
    tone = [round(v, 2) for v in torch.cat(offsets).mean(0).tolist()] if offsets else None
    return {"width": src_w, "height": src_h, "frames": frames, "h3_width": gen_w, "h3_height": gen_h,
            "tone_offset_rgb": tone}

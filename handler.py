"""RunPod Serverless worker for Openjutsu: MiniMax H3 character swap with SAM 3.1 masks, run by a resident ComfyUI."""
import base64
import concurrent.futures as cf
import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import requests

import composite as comp

APP_DIR = Path(__file__).resolve().parent
COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/app/ComfyUI"))
COMFY_URL = "http://127.0.0.1:8188"
DOWNLOAD_THREADS = int(os.environ.get("DOWNLOAD_THREADS", "16"))
PART_BYTES = int(os.environ.get("DOWNLOAD_PART_MB", "256")) * 2**20
VERIFY = os.environ.get("VERIFY", "sha256")
BOOT_TIMEOUT_S = 300
MODEL_DIRS = ("diffusion_models", "text_encoders", "vae", "checkpoints", "loras")
TEXT_ENCODERS = {
    "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
}
LORAS = {
    "dmad4": {"file": "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors",
              "steps": 4, "sampler": "lcm", "scheduler": "simple", "shift_audio": 2},
    "turbo8": {"file": "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
               "steps": 8, "sampler": "er_sde", "scheduler": "normal", "shift_audio": 3},
}
ATTENTION = {"kitchen": "comfy kitchen attention", "pytorch": "pytorch attention"}
DEFAULT_ATTENTION = os.environ.get("DEFAULT_ATTENTION", "kitchen")
RESOLUTIONS = ("480", "768")
MIN_SECONDS, MAX_SECONDS = 5, 15
MAX_SEED = 2**32 - 1
FPS = 24
# H3 window sizes are 17n+5 frames (planning.WINDOWS in the node pack).
WINDOWS = tuple(range(22, 363, 17))
BASE_WINDOW, BASE_ACTIVATION_GIB = 124, 17.0
COMPOSITE_MASKS = ("union", "source")
OUT_DIR = Path("/tmp/comfy-output")

STATE = {"proc": None, "metrics": None, "jobs": 0, "text_encoder": None}


def log(*args):
    print(*args, flush=True)


def weights_dir() -> Path:
    if os.environ.get("WEIGHTS_DIR"):
        return Path(os.environ["WEIGHTS_DIR"])
    if Path("/runpod-volume").is_dir():
        return Path("/runpod-volume/models")
    return Path("/tmp/models")


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _resolve(url: str) -> str:
    # One redirect lookup per file, so every part hits the CDN directly.
    r = requests.head(url, allow_redirects=False, timeout=(15, 30))
    if r.status_code in (301, 302, 303, 307, 308):
        return requests.compat.urljoin(url, r.headers["Location"])
    r.raise_for_status()
    return url


def _fetch_part(path: Path, url_ref: dict, start: int, end: int):
    pos = start
    for attempt in range(10):
        try:
            headers = {"Range": f"bytes={pos}-{end - 1}"}
            with requests.get(url_ref["url"], headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code in (401, 403):
                    url_ref["url"] = _resolve(url_ref["source"])
                r.raise_for_status()
                if r.status_code != 206:
                    raise requests.RequestException(f"expected 206, got {r.status_code}")
                fd = os.open(path, os.O_WRONLY)
                try:
                    for chunk in r.iter_content(2**22):
                        os.pwrite(fd, chunk, pos)
                        pos += len(chunk)
                finally:
                    os.close(fd)
            if pos == end:
                return end - start
        except (requests.RequestException, OSError) as e:
            log("Retry", path.name, pos, type(e).__name__, str(e)[:120])
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"download failed: {path.name} at byte {pos}")


def _verify(path: Path, size: int, digest: str):
    if path.stat().st_size != size or (VERIFY == "sha256" and _sha256(path) != digest):
        path.unlink(missing_ok=True)
        raise RuntimeError(f"checksum or size mismatch: {path.name}")
    path.with_name(path.name + ".verified").touch()


def selected_weights(manifest: dict, text_encoder: str) -> dict:
    skip = {f"text_encoders/{f}" for k, f in TEXT_ENCODERS.items() if k != text_encoder}
    return {k: v for k, v in manifest.items() if k not in skip}


def ensure_weights(root: Path, manifest: dict) -> float:
    """Download missing files as parallel ranged parts; hash each file as soon as its last part lands."""
    started = time.monotonic()
    todo = {}
    for name, (url, size, digest) in manifest.items():
        path = root / name
        if path.with_name(path.name + ".verified").exists() and path.exists() and path.stat().st_size == size:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.truncate(size)
        todo[name] = (path, url, size, digest)
    if not todo:
        log("Weights already present in", root)
        return 0.0
    total = sum(v[2] for v in todo.values())
    done_bytes = [0]
    lock = threading.Lock()
    with cf.ThreadPoolExecutor(DOWNLOAD_THREADS) as pool, cf.ThreadPoolExecutor(4) as hashers:
        resolved = dict(zip(todo, pool.map(lambda n: _resolve(todo[n][1]), todo)))
        remaining, parts, verifies = {}, [], []
        for name in sorted(todo, key=lambda n: -todo[n][2]):
            path, url, size, digest = todo[name]
            ref = {"url": resolved[name], "source": url}
            spans = [(s, min(s + PART_BYTES, size)) for s in range(0, size, PART_BYTES)]
            remaining[name] = len(spans)
            parts += [(name, path, ref, s, e) for s, e in spans]

        def run(item):
            name, path, ref, s, e = item
            n = _fetch_part(path, ref, s, e)
            with lock:
                done_bytes[0] += n
                remaining[name] -= 1
                last = remaining[name] == 0
            if last:
                _, _, size, digest = todo[name]
                verifies.append(hashers.submit(_verify, path, size, digest))

        jobs = {pool.submit(run, p) for p in parts}
        while jobs:
            finished, jobs = cf.wait(jobs, timeout=10, return_when=cf.FIRST_EXCEPTION)
            for j in finished:
                j.result()
            elapsed = time.monotonic() - started
            log(f"Weights {done_bytes[0] / 1e9:.1f}/{total / 1e9:.1f} GB, {elapsed:.0f}s, "
                f"{done_bytes[0] / 1e9 / max(elapsed, 1e-3):.2f} GB/s")
        for v in verifies:
            v.result()
    return time.monotonic() - started


def link_models(root: Path):
    for sub in MODEL_DIRS:
        target = COMFY_DIR / "models" / sub
        (root / sub).mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        target.symlink_to(root / sub, target_is_directory=True)


def _sage_works() -> bool:
    # sageattention's Triton kernels may not support every GPU architecture; check before enabling it globally.
    code = ("import torch; from sageattention import sageattn; "
            "q = torch.randn(1, 8, 256, 128, dtype=torch.float16, device='cuda'); "
            "o = sageattn(q, q, q, tensor_layout='HND', is_causal=False); "
            "torch.cuda.synchronize(); assert torch.isfinite(o).all()")
    try:
        return subprocess.run(["python", "-c", code], timeout=180, capture_output=True).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _launch(flags: list) -> bool:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch",
           "--output-directory", str(OUT_DIR), *flags, *os.environ.get("COMFY_ARGS", "").split()]
    log("Launching ComfyUI:", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=COMFY_DIR)
    deadline = time.monotonic() + BOOT_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log("ComfyUI exited with", proc.returncode)
            return False
        try:
            if requests.get(f"{COMFY_URL}/system_stats", timeout=2).ok:
                STATE["proc"] = proc
                return True
        except requests.RequestException:
            pass
        time.sleep(0.5)
    proc.kill()
    return False


def start_comfy(vram_gb: float) -> dict:
    sage = os.environ.get("SAGE_ATTENTION", "1") == "1" and _sage_works()
    optional = []
    if sage:
        optional.append(["--use-sage-attention"])
    optional.append(["--fast", "fp16_accumulation"])
    highvram = os.environ.get("HIGHVRAM", "auto")
    if highvram == "1" or (highvram == "auto" and vram_gb >= 80):
        optional.append(["--highvram"])
    # The node pack moves every model to RAM before each stage (4x per window). All H3 models plus the
    # sampling workspace fit in 80+ GB, so keep them resident there; ComfyUI still evicts on demand.
    handoff = os.environ.get("STAGE_HANDOFF", "auto")
    keep_resident = handoff == "0" or (handoff == "auto" and vram_gb >= 80)
    os.environ["H3_STAGE_HANDOFF"] = "0" if keep_resident else "1"
    # Drop the last optional flag group each time a launch fails, down to a plain launch.
    while True:
        flags = [f for group in optional for f in group]
        if _launch(flags):
            return {"sage_attention": "--use-sage-attention" in flags, "comfy_flags": flags,
                    "models_resident": keep_resident}
        if not optional:
            raise RuntimeError("ComfyUI failed to start")
        optional.pop()


def _cgroup_memory_gb():
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(path).read_text().strip()
        except OSError:
            continue
        return None if value == "max" or int(value) >= 2**60 else round(int(value) / 2**30, 1)
    return None


def init():
    import torch

    t0 = time.monotonic()
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 2**30
    te = os.environ.get("TEXT_ENCODER", "nvfp4")
    if te not in TEXT_ENCODERS:
        raise RuntimeError(f"TEXT_ENCODER must be one of {sorted(TEXT_ENCODERS)}")
    STATE["text_encoder"] = TEXT_ENCODERS[te]
    manifest = selected_weights(json.loads((APP_DIR / "weights.json").read_text()), te)
    root = weights_dir()
    root.mkdir(parents=True, exist_ok=True)
    download_s = ensure_weights(root, manifest)
    link_models(root)

    t1 = time.monotonic()
    comfy = start_comfy(vram_gb)
    boot_s = time.monotonic() - t1
    STATE["metrics"] = {
        "gpu": props.name,
        "vram_gb": round(vram_gb, 1),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "ram_limit_gb": _cgroup_memory_gb(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "weights_dir": str(root),
        "weights_gb": round(sum(v[1] for v in manifest.values()) / 1e9, 2),
        "text_encoder": STATE["text_encoder"],
        "download_s": round(download_s, 1),
        "comfy_boot_s": round(boot_s, 1),
        "total_init_s": round(time.monotonic() - t0, 1),
        **comfy,
    }
    log("Ready", STATE["metrics"])


def _fetch(job_input: dict, key: str, dest_dir: Path, required=True):
    if job_input.get(f"{key}_b64"):
        data = job_input[f"{key}_b64"]
        if data.startswith("data:") and "," in data[:200]:
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data)
    elif job_input.get(f"{key}_url"):
        r = requests.get(job_input[f"{key}_url"], timeout=(15, 300))
        r.raise_for_status()
        raw = r.content
    elif required:
        raise ValueError(f"{key}_b64 or {key}_url is required")
    else:
        return None
    suffix = ".mp4" if key == "video" else ".png"
    name = f"oj-{uuid.uuid4().hex}-{key}{suffix}"
    if key != "video":
        from io import BytesIO
        from PIL import Image
        Image.open(BytesIO(raw)).convert("RGB").save(dest_dir / name)
    else:
        (dest_dir / name).write_bytes(raw)
    return name


def swap_prompt(direction: str, with_anchor: bool) -> str:
    return " ".join(p for p in [
        "Replace the selected person in <Video 1> with the character in <Picture 1>.",
        "Preserve the source performance, scene and audio timing.",
        "Start from the first frame in <Picture 2>." if with_anchor else "",
        direction.strip(),
    ] if p)


def parse_input(job_input: dict) -> dict:
    lora = job_input.get("lora", "dmad4")
    if lora not in LORAS:
        raise ValueError(f"lora must be one of {sorted(LORAS)}")
    preset = LORAS[lora]
    resolution = str(job_input.get("resolution", "768")).removesuffix("p")
    if resolution not in RESOLUTIONS:
        raise ValueError(f"resolution must be one of {RESOLUTIONS}")
    duration = float(job_input.get("duration", 10))
    if not MIN_SECONDS <= duration <= MAX_SECONDS:
        raise ValueError(f"duration must be between {MIN_SECONDS} and {MAX_SECONDS} s")
    start = float(job_input.get("start_time", 0))
    if start < 0:
        raise ValueError("start_time must be >= 0")
    steps = int(job_input.get("steps", preset["steps"]))
    if not 1 <= steps <= 50:
        raise ValueError("steps must be between 1 and 50")
    seed = job_input.get("seed")
    seed = random.randint(0, MAX_SEED) if seed is None else int(seed)
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}")
    attention = job_input.get("attention", DEFAULT_ATTENTION)
    if attention not in ("kitchen", "pytorch", "global"):
        raise ValueError("attention must be kitchen, pytorch or global")
    composite_mask = job_input.get("composite_mask", "union")
    if composite_mask not in COMPOSITE_MASKS:
        raise ValueError(f"composite_mask must be one of {COMPOSITE_MASKS}")
    boxes = job_input.get("preserve_boxes") or []
    if not isinstance(boxes, list) or not all(isinstance(b, list) and len(b) == 4 for b in boxes):
        raise ValueError("preserve_boxes must be a list of [x, y, width, height] boxes in source pixels")
    return {
        "lora": lora, "resolution": resolution, "duration": round(duration, 2), "start_time": round(start, 2),
        "steps": steps, "seed": seed, "attention": attention,
        "sampler": job_input.get("sampler", preset["sampler"]),
        "scheduler": job_input.get("scheduler", preset["scheduler"]),
        "prompt": str(job_input.get("prompt") or "")[:500],
        "single_pass": _flag(job_input, "single_pass", os.environ.get("DEFAULT_SINGLE_PASS", "0") == "1"),
        "composite_original": _flag(job_input, "composite_original", True),
        "composite_mask": composite_mask,
        "composite_dilate_px": _bounded(job_input, "composite_dilate_px", 8, 0, 64, int),
        "composite_feather_px": _bounded(job_input, "composite_feather_px", 6.0, 0, 32, float),
        "preserve_boxes": [[int(v) for v in b] for b in boxes],
        "output_crf": _bounded(job_input, "output_crf", 16, 0, 35, int),
        "composite_tone_match": _flag(job_input, "composite_tone_match", True),
    }


def _flag(job_input: dict, key: str, default: bool) -> bool:
    value = job_input.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def _bounded(job_input: dict, key: str, default, low, high, kind):
    value = kind(job_input.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return value


def window_plan(p: dict) -> tuple:
    """(window_frames, activation GiB). Single pass covers the whole clip in one H3 window (max 362 frames)."""
    if not p["single_pass"]:
        return BASE_WINDOW, BASE_ACTIVATION_GIB
    frames = int(p["duration"] * FPS)
    window = next(w for w in WINDOWS if w >= frames)
    return window, max(BASE_ACTIVATION_GIB, round(BASE_ACTIVATION_GIB * window / BASE_WINDOW * 2) / 2)


def normalize_video(src: Path, start: float, duration: float, master: Path, proxy: Path):
    """Cut the requested span once at the source resolution and 24 fps CFR.

    `master` (FFV1, PCM) is the lossless compositing plate; `proxy` (x264 CRF 12) feeds ComfyUI. Both come from
    the same filtered stream, so frame i of the H3 render, its mask and the plate are the same instant.
    """
    vf = ("setpts=PTS-STARTPTS,fps=fps=24:round=near:eof_action=round,"
          "scale=w='trunc(iw*sar/2)*2':h='trunc(ih/2)*2',setsar=1,split=2[m][p]")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src),
           "-filter_complex", f"[0:v:0]{vf}",
           "-map", "[m]", "-map", "0:a:0?", "-c:v", "ffv1", "-level", "3", "-c:a", "pcm_s16le", str(master),
           "-map", "[p]", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(proxy)]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0:
        raise ValueError("could not read the input video: " + r.stderr.decode(errors="replace")[-1000:])


def build_graph(p: dict, video: str, character: str, anchor, mask_prefix: str) -> dict:
    graph = copy.deepcopy(json.loads((APP_DIR / "workflows/swap.api.json").read_text()))
    preset = LORAS[p["lora"]]
    window, activation_gib = window_plan(p)
    graph["30"]["inputs"]["file"] = video
    graph["9"]["inputs"]["image"] = character
    # The input was already cut to [start_time, start_time + duration) by normalize_video.
    graph["trim"]["inputs"].update(start_time=0, duration=p["duration"])
    graph["31"]["inputs"].update(resolution=p["resolution"], duration_seconds=p["duration"])
    graph["2"]["inputs"]["shift_audio"] = preset["shift_audio"]
    graph["4"]["inputs"]["lora_name"] = preset["file"]
    graph["6"]["inputs"]["clip_name"] = STATE["text_encoder"]
    graph["801"]["inputs"].update(prompt=swap_prompt(p["prompt"], anchor is not None), seed=p["seed"],
                                  steps=p["steps"], sampler_name=p["sampler"], scheduler=p["scheduler"],
                                  activation_memory_gib=activation_gib)
    graph["805"]["inputs"]["window_frames"] = str(window)
    # The node pack's Assemble node already writes a CRF 16 render with source audio; a second encode adds nothing.
    del graph["808"], graph["809"]
    if p["composite_original"]:
        graph["mask_save"] = {"class_type": "H3CharacterSwapSaveMask",
                              "inputs": {"masks": ["107", 0], "filename_prefix": mask_prefix, "frames": ["31", 5]}}
    if p["attention"] == "global":
        graph["4"]["inputs"]["model"] = ["2", 0]
        del graph["3"]
    else:
        graph["3"]["inputs"]["attention"] = ATTENTION[p["attention"]]
    if anchor is not None:
        graph["anchor_image"]["inputs"]["image"] = anchor
    else:
        del graph["anchor_image"], graph["anchor_fit"], graph["803"]["inputs"]["anchor"]
        graph["803"]["inputs"]["use_anchor"] = False
    return graph


class NodeTimer:
    """Records per-node wall time from ComfyUI's websocket `executing` events."""

    def __init__(self, client_id: str):
        self.events, self.progress, self.ws = [], {}, None
        try:
            import websocket
            self.ws = websocket.create_connection(f"ws://127.0.0.1:8188/ws?clientId={client_id}", timeout=5)
        except Exception as e:  # timing is diagnostics only
            log("Node timing unavailable:", e)
            return
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        import websocket
        while True:
            try:
                msg = self.ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:
                return
            if not isinstance(msg, str):
                continue
            m = json.loads(msg)
            data = m.get("data") or {}
            if m.get("type") == "executing":
                self.events.append((time.monotonic(), data.get("node")))
            elif m.get("type") == "progress":
                self.progress[data.get("node")] = data.get("max")

    def summary(self, graph: dict, top: int = 12) -> list:
        if self.ws is None:
            return []
        self.ws.close()
        totals = {}
        for (t0, node), (t1, _) in zip(self.events, self.events[1:]):
            if node is not None:
                totals[node] = totals.get(node, 0) + t1 - t0
        rows = sorted(totals.items(), key=lambda kv: -kv[1])[:top]
        return [{"node": n, "class": graph.get(str(n).split(".")[0], {}).get("class_type") if "." not in str(n)
                 else None, "s": round(s, 1), "progress_max": self.progress.get(n)} for n, s in rows]


def run_graph(graph: dict, timeout_s: float = 3600) -> tuple:
    if STATE["proc"].poll() is not None:
        raise RuntimeError(f"ComfyUI is not running (exit {STATE['proc'].returncode})")
    client_id = uuid.uuid4().hex
    timer = NodeTimer(client_id)
    r = requests.post(f"{COMFY_URL}/prompt", json={"prompt": graph, "client_id": client_id}, timeout=30)
    body = r.json()
    if r.status_code != 200 or body.get("node_errors"):
        raise ValueError(f"workflow rejected: {json.dumps(body)[:2000]}")
    prompt_id = body["prompt_id"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        h = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=30).json().get(prompt_id)
        if h and h.get("status", {}).get("completed") or h and h.get("status", {}).get("status_str") == "error":
            time.sleep(0.2)
            return h, timer.summary(graph)
        if STATE["proc"].poll() is not None:
            raise RuntimeError(f"ComfyUI exited during the job (exit {STATE['proc'].returncode})")
        time.sleep(1)
    raise RuntimeError("job timed out")


def _failure(history: dict) -> str:
    status = history.get("status", {})
    errors = [m for m in status.get("messages", []) if m[0] == "execution_error"]
    detail = errors[0][1] if errors else status
    if isinstance(detail, dict):
        detail = {k: detail.get(k) for k in ("node_id", "node_type", "exception_type", "exception_message")}
    return json.dumps(detail)[:2000]


def generated_mask_graph(video: str, frames: int, mask_prefix: str) -> dict:
    """SAM 3.1 person track on the H3 render. Loader and text nodes match swap.api.json so ComfyUI reuses them."""
    base = json.loads((APP_DIR / "workflows/swap.api.json").read_text())
    g = {k: copy.deepcopy(base[k]) for k in ("100", "101")}
    detect = {k: v for k, v in base["103"]["inputs"].items() if not isinstance(v, list)}
    track = {k: v for k, v in base["105"]["inputs"].items() if not isinstance(v, list)}
    g.update({
        "g30": {"class_type": "LoadVideo", "inputs": {"file": video}},
        "g31": {"class_type": "GetVideoComponents", "inputs": {"video": ["g30", 0]}},
        "g102": {"class_type": "ImageFromBatch", "inputs": {"image": ["g31", 0], "batch_index": 0, "length": 1}},
        "g103": {"class_type": "SAM3_Detect", "inputs": {**detect, "model": ["100", 0], "image": ["g102", 0],
                                                          "conditioning": ["101", 0]}},
        "g104": {"class_type": "H3CharacterSwapSelectSubject",
                 "inputs": {"selection": "largest", "index": 0, "masks": ["g103", 0]}},
        "g105": {"class_type": "SAM3_VideoTrack", "inputs": {**track, "images": ["g31", 0], "model": ["100", 0],
                                                              "initial_mask": ["g104", 0], "conditioning": ["101", 0]}},
        "g106": {"class_type": "SAM3_TrackToMask", "inputs": {"object_indices": "", "track_data": ["g105", 0]}},
        "g107": {"class_type": "H3CharacterSwapRecoverMasks",
                 "inputs": {"source_frames": frames, "recover_empty_frames": True, "masks": ["g106", 0],
                            "images": ["g31", 0], "model": ["100", 0], "conditioning": ["101", 0],
                            "selection": ["g104", 1]}},
        "g_save": {"class_type": "H3CharacterSwapSaveMask",
                   "inputs": {"masks": ["g107", 0], "filename_prefix": mask_prefix, "frames": frames}},
    })
    return g


def _load_mask(prefix: str):
    import numpy as np
    with np.load(OUT_DIR / f"{prefix}.npz", allow_pickle=False) as z:
        return z["mask"]


def _exec_seconds(history: dict):
    msgs = {m[0]: m[1] for m in history.get("status", {}).get("messages", [])}
    if "execution_start" in msgs and "execution_success" in msgs:
        return round((msgs["execution_success"]["timestamp"] - msgs["execution_start"]["timestamp"]) / 1000, 1)
    return None


def _render_path(history: dict):
    for report in history["outputs"].get("807", {}).get("h3_character_swap", []):
        out = report.get("output") or {}
        if out.get("filename"):
            return OUT_DIR / out.get("subfolder", "") / out["filename"]
    return None


def _render_mask(render: Path, frames: int, tag: str, in_dir: Path, files: list):
    """Person mask of the H3 render, or None when SAM finds no one there."""
    name = f"oj-{tag}-render.mp4"
    shutil.copyfile(render, in_dir / name)
    files.append(in_dir / name)
    prefix = f"openjutsu/genmask-{tag}"
    files.append(OUT_DIR / f"{prefix}.npz")
    try:
        history, _ = run_graph(generated_mask_graph(name, frames, prefix))
    except (ValueError, RuntimeError, requests.RequestException) as e:
        log("Render mask pass rejected:", e)
        return None
    if history.get("status", {}).get("status_str") != "success":
        log("Render mask pass failed:", _failure(history))
        return None
    return _load_mask(prefix)


def generate(job_input: dict) -> dict:
    p = parse_input(job_input)
    in_dir = COMFY_DIR / "input"
    in_dir.mkdir(exist_ok=True)
    tag = uuid.uuid4().hex
    work = Path(f"/tmp/oj-{tag}")
    work.mkdir()
    files = []
    try:
        t_start = time.monotonic()
        raw = _fetch(job_input, "video", work)
        video = f"oj-{tag}-proxy.mp4"
        files.append(in_dir / video)
        master = work / "master.mkv"
        normalize_video(work / raw, p["start_time"], p["duration"], master, in_dir / video)
        normalize_s = time.monotonic() - t_start
        character = _fetch(job_input, "character", in_dir)
        files.append(in_dir / character)
        anchor = _fetch(job_input, "anchor", in_dir, required=False)
        if anchor:
            files.append(in_dir / anchor)

        mask_prefix = f"openjutsu/mask-{tag}"
        graph = build_graph(p, video, character, anchor, mask_prefix)
        t0 = time.monotonic()
        history, node_times = run_graph(graph)
        gen_s = time.monotonic() - t0
        if history.get("status", {}).get("status_str") != "success":
            raise RuntimeError(f"workflow failed: {_failure(history)}")
        out = _render_path(history)
        if out is None or not out.exists():
            raise RuntimeError("workflow produced no video")
        files += [out, out.with_suffix(".json")]
        window, activation_gib = window_plan(p)

        result = {
            **{k: p[k] for k in ("lora", "steps", "resolution", "seed", "duration", "start_time", "sampler",
                                  "scheduler", "attention", "single_pass", "composite_original")},
            "window_frames": window, "activation_memory_gib": activation_gib,
            "fps": FPS, "gen_s": round(gen_s, 1), "comfy_exec_s": _exec_seconds(history),
            "normalize_s": round(normalize_s, 1), "anchor": anchor is not None, "node_times": node_times,
        }
        if p["composite_original"]:
            files.append(OUT_DIR / f"{mask_prefix}.npz")
            masks = _load_mask(mask_prefix)
            mask_used, mask_s = "source", 0.0
            if p["composite_mask"] == "union":
                t1 = time.monotonic()
                gen_masks = _render_mask(out, int(masks.shape[0]), tag, in_dir, files)
                if gen_masks is not None and gen_masks.shape == masks.shape:
                    masks, mask_used = masks | gen_masks, "union"
                mask_s = time.monotonic() - t1
            t2 = time.monotonic()
            final = work / "composite.mp4"
            info = comp.composite(master, out, masks, final, dilate_px=p["composite_dilate_px"],
                                  feather_px=p["composite_feather_px"], preserve_boxes=p["preserve_boxes"],
                                  crf=p["output_crf"], tone_match=p["composite_tone_match"])
            result.update(info, composite_mask=mask_used, mask_pass_s=round(mask_s, 1),
                          composite_s=round(time.monotonic() - t2, 1),
                          **{k: p[k] for k in ("composite_dilate_px", "composite_feather_px", "preserve_boxes",
                                               "composite_tone_match")})
            out = final
        else:
            w, h, n = comp.probe(out)
            result.update(width=w, height=h, frames=n)
        result["total_s"] = round(time.monotonic() - t_start, 1)
        if job_input.get("upload_url"):
            with out.open("rb") as f:
                requests.put(job_input["upload_url"], data=f, headers={"Content-Type": "video/mp4"},
                             timeout=(15, 300)).raise_for_status()
            result["uploaded"] = True
        else:
            result["video_b64"] = base64.b64encode(out.read_bytes()).decode()
        return result
    finally:
        for f in files:
            f.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def handler(job):
    STATE["jobs"] += 1
    try:
        result = generate(job["input"])
    except (ValueError, RuntimeError, requests.RequestException) as e:
        return {"error": f"{type(e).__name__}: {e}", "init_metrics": STATE["metrics"]}
    result["cold"] = STATE["jobs"] == 1
    result["init_metrics"] = STATE["metrics"]
    return result


if __name__ == "__main__":
    import runpod

    init()
    runpod.serverless.start({"handler": handler})

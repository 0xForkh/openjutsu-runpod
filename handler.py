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
RESOLUTIONS = ("480", "768")
MIN_SECONDS, MAX_SECONDS = 5, 15
MAX_SEED = 2**32 - 1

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
    out_dir = Path("/tmp/comfy-output")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch",
           "--output-directory", str(out_dir), *flags, *os.environ.get("COMFY_ARGS", "").split()]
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
    # Drop the last optional flag group each time a launch fails, down to a plain launch.
    while True:
        flags = [f for group in optional for f in group]
        if _launch(flags):
            return {"sage_attention": "--use-sage-attention" in flags, "comfy_flags": flags}
        if not optional:
            raise RuntimeError("ComfyUI failed to start")
        optional.pop()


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
    attention = job_input.get("attention", "kitchen")
    if attention not in ("kitchen", "pytorch", "global"):
        raise ValueError("attention must be kitchen, pytorch or global")
    return {
        "lora": lora, "resolution": resolution, "duration": round(duration, 2), "start_time": round(start, 2),
        "steps": steps, "seed": seed, "attention": attention,
        "sampler": job_input.get("sampler", preset["sampler"]),
        "scheduler": job_input.get("scheduler", preset["scheduler"]),
        "prompt": str(job_input.get("prompt") or "")[:500],
    }


def build_graph(p: dict, video: str, character: str, anchor) -> dict:
    graph = copy.deepcopy(json.loads((APP_DIR / "workflows/swap.api.json").read_text()))
    preset = LORAS[p["lora"]]
    graph["30"]["inputs"]["file"] = video
    graph["9"]["inputs"]["image"] = character
    graph["trim"]["inputs"].update(start_time=p["start_time"], duration=p["duration"])
    graph["31"]["inputs"].update(resolution=p["resolution"], duration_seconds=p["duration"])
    graph["2"]["inputs"]["shift_audio"] = preset["shift_audio"]
    graph["4"]["inputs"]["lora_name"] = preset["file"]
    graph["6"]["inputs"]["clip_name"] = STATE["text_encoder"]
    graph["801"]["inputs"].update(prompt=swap_prompt(p["prompt"], anchor is not None), seed=p["seed"],
                                  steps=p["steps"], sampler_name=p["sampler"], scheduler=p["scheduler"])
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


def run_graph(graph: dict, timeout_s: float = 3600) -> dict:
    if STATE["proc"].poll() is not None:
        raise RuntimeError(f"ComfyUI is not running (exit {STATE['proc'].returncode})")
    r = requests.post(f"{COMFY_URL}/prompt", json={"prompt": graph, "client_id": "runpod"}, timeout=30)
    body = r.json()
    if r.status_code != 200 or body.get("node_errors"):
        raise ValueError(f"workflow rejected: {json.dumps(body)[:2000]}")
    prompt_id = body["prompt_id"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        h = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=30).json().get(prompt_id)
        if h and h.get("status", {}).get("completed") or h and h.get("status", {}).get("status_str") == "error":
            return h
        if STATE["proc"].poll() is not None:
            raise RuntimeError(f"ComfyUI exited during the job (exit {STATE['proc'].returncode})")
        time.sleep(1)
    raise RuntimeError("job timed out")


def _exec_seconds(history: dict):
    msgs = {m[0]: m[1] for m in history.get("status", {}).get("messages", [])}
    if "execution_start" in msgs and "execution_success" in msgs:
        return round((msgs["execution_success"]["timestamp"] - msgs["execution_start"]["timestamp"]) / 1000, 1)
    return None


def generate(job_input: dict) -> dict:
    p = parse_input(job_input)
    in_dir = COMFY_DIR / "input"
    in_dir.mkdir(exist_ok=True)
    files = []
    try:
        video = _fetch(job_input, "video", in_dir)
        files.append(in_dir / video)
        character = _fetch(job_input, "character", in_dir)
        files.append(in_dir / character)
        anchor = _fetch(job_input, "anchor", in_dir, required=False)
        if anchor:
            files.append(in_dir / anchor)

        t0 = time.monotonic()
        history = run_graph(build_graph(p, video, character, anchor))
        gen_s = time.monotonic() - t0
        status = history.get("status", {})
        if status.get("status_str") != "success":
            errors = [m for m in status.get("messages", []) if m[0] == "execution_error"]
            detail = errors[0][1] if errors else status
            if isinstance(detail, dict):
                detail = {k: detail.get(k) for k in ("node_id", "node_type", "exception_type", "exception_message")}
            raise RuntimeError(f"workflow failed: {json.dumps(detail)[:2000]}")
        out = None
        for item in history["outputs"].get("809", {}).get("images", []):
            if item["filename"].endswith(".mp4"):
                out = Path("/tmp/comfy-output") / item.get("subfolder", "") / item["filename"]
                meta = item.get("metadata", {})
        if out is None or not out.exists():
            raise RuntimeError("workflow produced no video")
        files.append(out)

        result = {
            **{k: p[k] for k in ("lora", "steps", "resolution", "seed", "duration", "start_time",
                                  "sampler", "scheduler", "attention")},
            "width": meta.get("width"), "height": meta.get("height"), "frames": meta.get("frame_count"),
            "fps": meta.get("fps"), "gen_s": round(gen_s, 1), "comfy_exec_s": _exec_seconds(history),
            "anchor": anchor is not None,
        }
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

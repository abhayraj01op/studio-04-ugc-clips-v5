"""Studio 04 — UGC Reels, Long Video Maker, Shorts Clipper, Merger & Pro Subtitles (Pro v6)
- Kaggle T4 & Colab Disk-Safe Engine (1-Model-at-a-Time VRAM + Disk Guard + Offline Drive Cache Load)
- Colab Native Drive Mount + Kaggle Localhost OAuth (Syncs with Existing AI_Studio_Master_Hub)
- Smart Single-Fallback Public Tunnel (Gradio Live -> Cloudflare -> Pinggy)
- T4 FP16 Fix, Smart Center-Crop (Zero Face Stretch), Shorts Clipper Vertical-Video Crash Fix, 30fps CRF-18 Export & Audio Mastering
- 1-Click Presets for All 5 AI Influencers (Riya, Maya, Alina, Kiara, Zara) + Studio 00/01 Direct Script & Voice Loader
"""
import os, gc, re, json, glob, shutil, traceback, subprocess, datetime, time, asyncio, select
import warnings
warnings.filterwarnings("ignore")

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

IS_KAGGLE = os.path.isdir("/kaggle/working")
_HUB_BASE = "/kaggle/working/AI_Studio_Master_Hub" if IS_KAGGLE else os.path.abspath("AI_Studio_Master_Hub")
os.environ["HF_HOME"] = os.path.join(_HUB_BASE, "99_model_cache")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

try:
    from transformers import logging as _hf_logging
    _hf_logging.set_verbosity_error()
except Exception:
    pass

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import gradio as gr

try:
    import torch
except Exception:
    torch = None

# ------------------------------------------------------------------ Shared Master Hub Paths
HUB = _HUB_BASE
SUBFOLDERS = {
    "faces": "00_reference_faces",
    "ref_voices": "00_reference_voices",
    "scripts": "01_scripts",
    "prompts": "02_visual_prompts",
    "voices": "02_voices",
    "images": "03_images",
    "raw_videos": "04_raw_videos",
    "music": "05_music",
    "captions": "06_captions_hashtags",
    "exports": "07_final_exports",
    "cache": "99_model_cache",
}
for _f in SUBFOLDERS.values():
    os.makedirs(os.path.join(HUB, _f), exist_ok=True)

GATED_MODELS = {
    "black-forest-labs/FLUX.1-schnell",
    "black-forest-labs/FLUX.1-dev",
}
RUNTIME_AUTH = {"hf_token": ""}

def _clean_token(tok):
    t = (tok or "").strip()
    return t if t.startswith("hf_") else ""

def set_hf_token(tok):
    t = _clean_token(tok)
    RUNTIME_AUTH["hf_token"] = t
    if t:
        os.environ["HF_TOKEN"] = t
        return f"✅ Session HF Token active ({t[:7]}...{t[-4:]}). Note: Drive-cached FLUX models work without any token!"
    os.environ.pop("HF_TOKEN", None)
    return "⚪ Token empty — Drive-cached FLUX & all public models load directly without any token."

def _token_for(model_id):
    if model_id in GATED_MODELS:
        return RUNTIME_AUTH["hf_token"] or _clean_token(os.environ.get("HF_TOKEN", "")) or None
    return None

def _is_model_cached_locally(model_id):
    folder_name = "models--" + model_id.replace("/", "--")
    base = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.exists(os.path.join(base, "model_index.json")) or os.path.exists(os.path.join(base, "config.json")):
        return True
    snap_root = os.path.join(base, "snapshots")
    if os.path.isdir(snap_root):
        for snap in os.listdir(snap_root):
            sp = os.path.join(snap_root, snap)
            if os.path.isdir(sp) and any(os.scandir(sp)):
                return True
    if os.path.isdir(os.path.join(base, "snap")) and any(os.scandir(os.path.join(base, "snap"))):
        return True
    return False

def _ts():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def _err():
    return f"❌ Error Details:\n{traceback.format_exc()}"

def disk_status():
    try:
        target = "/kaggle/working" if IS_KAGGLE else os.getcwd()
        total, used, free = shutil.disk_usage(target)
        return f"💾 Disk: {used/1e9:.1f}/{total/1e9:.1f} GB used ({free/1e9:.1f} GB free)"
    except Exception:
        return "💾 Disk: unknown"

# ------------------------------------------------------------------ Google Drive Live Sync (Colab Native + Kaggle OAuth)
DRIVE = {"mode": None, "gauth": None, "drive": None, "root_id": None, "ids": {}, "colab_dir": None}
SECRETS_PATH = "/kaggle/working/client_secrets.json" if IS_KAGGLE else "client_secrets.json"

def _find_secrets():
    if os.path.exists(SECRETS_PATH):
        return SECRETS_PATH
    for p in glob.glob("/kaggle/input/**/client_secrets*.json", recursive=True):
        shutil.copy(p, SECRETS_PATH)
        return SECRETS_PATH
    return None

def drive_status():
    if DRIVE["mode"] == "colab":
        return "✅ Google Drive Sync: CONNECTED via Colab Native Mount (/content/drive/MyDrive/AI_Studio_Master_Hub)"
    if DRIVE["drive"]:
        return "✅ Google Drive Sync: LIVE CONNECTED (AI_Studio_Master_Hub)"
    return "⚪ Storage Mode: Local Hub + Direct Download (Connect Google Drive below to load Studio 00/01 assets & cached models)"

def drive_connect_colab_native():
    try:
        if os.path.isdir("/content/drive/MyDrive"):
            cdir = "/content/drive/MyDrive/AI_Studio_Master_Hub"
            for sub in SUBFOLDERS.values():
                os.makedirs(os.path.join(cdir, sub), exist_ok=True)
            DRIVE["mode"] = "colab"
            DRIVE["colab_dir"] = cdir
            pulled = _pull_small_assets_from_drive()
            faces = list_hub_files("faces")
            scripts = list_hub_files("scripts")
            voices = list_hub_files("voices")
            music = list_hub_files("music")
            images = [f for f in list_hub_files("images") if f != "None"]
            videos = [f for f in list_hub_files("raw_videos") if f != "None"]
            return (
                f"✅ Colab Drive Connected! Existing AI_Studio_Master_Hub synced ({pulled} assets loaded).",
                drive_status(),
                gr.update(choices=faces, value=faces[0]),
                gr.update(choices=scripts, value=scripts[0]),
                gr.update(choices=scripts, value=scripts[0]),
                gr.update(choices=voices, value=voices[0]),
                gr.update(choices=voices, value=voices[0]),
                gr.update(choices=voices, value=voices[0]),
                gr.update(choices=music, value=music[0]),
                gr.update(choices=music, value=music[0]),
                gr.update(choices=music, value=music[0]),
                gr.update(choices=images),
                gr.update(choices=videos),
            )
        return (
            "ℹ️ Colab par pehle notebook cell me `from google.colab import drive; drive.mount('/content/drive')` chalayein, ya neeche Step 1 & 2 se OAuth connect karein.",
            drive_status(),
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

def drive_step1(upload):
    try:
        from pydrive2.auth import GoogleAuth
        if upload is not None:
            shutil.copy(upload if isinstance(upload, str) else upload.name, SECRETS_PATH)
        path = _find_secrets()
        if not path:
            return "❌ Pehle `client_secrets.json` upload karein (ya Kaggle Dataset me attach karein)."
        gauth = GoogleAuth(settings={
            "client_config_backend": "file",
            "client_config_file": path,
            "oauth_scope": ["https://www.googleapis.com/auth/drive"],
            "get_refresh_token": True,
        })
        gauth.GetFlow()
        gauth.flow.redirect_uri = "http://localhost"
        url = gauth.GetAuthUrl()
        DRIVE["gauth"] = gauth
        return (
            f"1. **[Is Link par Click Karke Google Sign-In Karein]({url})**\n"
            f"2. Allow dabane ke baad browser me page load nahi hoga ('localhost refused to connect')—**browser ke address bar se poora URL copy karke** neeche Step 2 box me paste karein."
        )
    except Exception:
        return _err()

def _get_or_create(drive, title, parent=None):
    q = f"title='{title}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    q += f" and '{parent}' in parents" if parent else " and 'root' in parents"
    found = drive.ListFile({"q": q}).GetList()
    if found:
        return found[0]["id"]
    meta = {"title": title, "mimeType": "application/vnd.google-apps.folder"}
    if parent:
        meta["parents"] = [{"id": parent}]
    f = drive.CreateFile(meta); f.Upload()
    return f["id"]

def _list_children(parent):
    return DRIVE["drive"].ListFile({"q": f"'{parent}' in parents and trashed=false"}).GetList()

def _pull_small_assets_from_drive():
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        n = 0
        for key in ["faces", "ref_voices", "scripts", "prompts", "voices", "music", "captions"]:
            src_dir = os.path.join(DRIVE["colab_dir"], SUBFOLDERS[key])
            dst_dir = os.path.join(HUB, SUBFOLDERS[key])
            for p in glob.glob(os.path.join(src_dir, "*")):
                if os.path.isfile(p):
                    t = os.path.join(dst_dir, os.path.basename(p))
                    if not os.path.exists(t):
                        shutil.copy(p, t); n += 1
        return n
    if not DRIVE["drive"]:
        return 0
    n = 0
    for key in ["faces", "ref_voices", "scripts", "prompts", "voices", "music", "captions"]:
        dest = os.path.join(HUB, SUBFOLDERS[key])
        try:
            for f in _list_children(DRIVE["ids"][key]):
                if f["mimeType"] != "application/vnd.google-apps.folder":
                    t = os.path.join(dest, f["title"])
                    if not os.path.exists(t):
                        f.GetContentFile(t); n += 1
        except Exception:
            pass
    return n

def _upload(path, key):
    f = DRIVE["drive"].CreateFile({"title": os.path.basename(path), "parents": [{"id": DRIVE["ids"][key]}]})
    f.SetContentFile(path); f.Upload()

def save_and_sync(local_path, subfolder_key):
    dest_dir = os.path.join(HUB, SUBFOLDERS[subfolder_key])
    if os.path.dirname(os.path.abspath(local_path)) != os.path.abspath(dest_dir):
        dest = os.path.join(dest_dir, os.path.basename(local_path))
        shutil.copy(local_path, dest); local_path = dest
    note = "💾 Saved locally"
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        try:
            c_dest = os.path.join(DRIVE["colab_dir"], SUBFOLDERS[subfolder_key], os.path.basename(local_path))
            shutil.copy(local_path, c_dest); note += " + ☁️ synced to Colab Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    elif DRIVE["drive"]:
        try:
            _upload(local_path, subfolder_key); note += " + ☁️ synced to Drive"
        except Exception as e:
            note += f" (Drive sync note: {e})"
    return local_path, f"{note}: {local_path}"

def list_hub_files(key):
    folder = os.path.join(HUB, SUBFOLDERS[key])
    files = sorted([os.path.basename(p) for p in glob.glob(os.path.join(folder, "*")) if os.path.isfile(p)], reverse=True)
    return ["None"] + files

def refresh_all_hub_assets():
    pulled = _pull_small_assets_from_drive()
    faces = list_hub_files("faces")
    scripts = list_hub_files("scripts")
    voices = list_hub_files("voices")
    music = list_hub_files("music")
    images = [f for f in list_hub_files("images") if f != "None"]
    videos = [f for f in list_hub_files("raw_videos") if f != "None"]
    return (
        f"🔄 Hub refreshed! Pulled {pulled} files. Faces: {len(faces)-1}, Scripts: {len(scripts)-1}, Voices: {len(voices)-1}, BGM: {len(music)-1}, Images: {len(images)}, Videos: {len(videos)}.",
        gr.update(choices=faces, value=faces[0]),
        gr.update(choices=scripts, value=scripts[0]),
        gr.update(choices=scripts, value=scripts[0]),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=voices, value=voices[0]),
        gr.update(choices=music, value=music[0]),
        gr.update(choices=music, value=music[0]),
        gr.update(choices=music, value=music[0]),
        gr.update(choices=images),
        gr.update(choices=videos),
    )

def drive_step2(code_or_url):
    try:
        from pydrive2.drive import GoogleDrive
        if DRIVE["gauth"] is None:
            return "❌ Pehle Step 1 chalayein.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        raw = (code_or_url or "").strip()
        if "code=" in raw:
            raw = raw.split("code=")[1].split("&")[0]
        if not raw:
            return "❌ Verification URL ya code khali hai.", drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        DRIVE["gauth"].Auth(raw)
        drive = GoogleDrive(DRIVE["gauth"])
        root = _get_or_create(drive, "AI_Studio_Master_Hub")
        DRIVE.update(mode="pydrive", drive=drive, root_id=root, ids={k: _get_or_create(drive, v, root) for k, v in SUBFOLDERS.items()})
        n = 0
        for k, v in SUBFOLDERS.items():
            if k == "cache":
                continue
            for p in glob.glob(os.path.join(HUB, v, "*")):
                if os.path.isfile(p):
                    _upload(p, k); n += 1
        pulled = _pull_small_assets_from_drive()
        faces = list_hub_files("faces")
        scripts = list_hub_files("scripts")
        voices = list_hub_files("voices")
        music = list_hub_files("music")
        images = [f for f in list_hub_files("images") if f != "None"]
        videos = [f for f in list_hub_files("raw_videos") if f != "None"]
        return (
            f"✅ Connected! Existing AI_Studio_Master_Hub live on Drive. Synced {n} files & pulled {pulled} assets.",
            drive_status(),
            gr.update(choices=faces, value=faces[0] if faces else "None"),
            gr.update(choices=scripts, value=scripts[0] if scripts else "None"),
            gr.update(choices=scripts, value=scripts[0] if scripts else "None"),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=voices, value=voices[0] if voices else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
            gr.update(choices=music, value=music[0] if music else "None"),
            gr.update(choices=images),
            gr.update(choices=videos),
        )
    except Exception:
        return _err(), drive_status(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

# ------------------------------------------------------------------ Disk-Safe Model Cache (< 19.5GB)
def _free_local_model_cache(keep_model_ids=None):
    keep_folders = {"models--" + m.replace("/", "--") for m in (keep_model_ids or [])}
    hub_cache = os.path.join(HUB, SUBFOLDERS["cache"], "hub")
    if not os.path.isdir(hub_cache):
        return
    for entry in os.listdir(hub_cache):
        if entry.startswith("models--") and entry not in keep_folders:
            shutil.rmtree(os.path.join(hub_cache, entry), ignore_errors=True)
    for root, _, files in os.walk(hub_cache):
        for fn in files:
            if fn.endswith((".incomplete", ".lock")):
                try:
                    os.remove(os.path.join(root, fn))
                except Exception:
                    pass

def _ensure_disk_space_for(model_id, min_free_gb=15.0):
    try:
        target = "/kaggle/working" if IS_KAGGLE else os.getcwd()
        _, _, free = shutil.disk_usage(target)
        if free / 1e9 < min_free_gb:
            _free_local_model_cache(keep_model_ids=[model_id])
    except Exception:
        pass

def _ensure_model_from_drive(model_id):
    _ensure_disk_space_for(model_id, min_free_gb=15.0)
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and any(os.scandir(local_dir)):
        return
    if DRIVE["mode"] == "colab" and DRIVE["colab_dir"]:
        c_dir = os.path.join(DRIVE["colab_dir"], SUBFOLDERS["cache"], "hub", folder_name)
        if os.path.isdir(c_dir):
            shutil.copytree(c_dir, local_dir, dirs_exist_ok=True)
        return
    if not DRIVE["drive"]:
        return
    try:
        hub_folders = [f for f in _list_children(DRIVE["ids"]["cache"]) if f["title"] == "hub"]
        if not hub_folders:
            return
        model_folders = [f for f in _list_children(hub_folders[0]["id"]) if f["title"] == folder_name]
        if not model_folders:
            return
        def walk(fid, dest):
            os.makedirs(dest, exist_ok=True)
            for f in _list_children(fid):
                t = os.path.join(dest, f["title"])
                if f["mimeType"] == "application/vnd.google-apps.folder":
                    walk(f["id"], t)
                elif not os.path.exists(t):
                    f.GetContentFile(t)
        walk(model_folders[0]["id"], local_dir)
    except Exception:
        pass

def _resolve_local_snapshot_or_id(model_id):
    folder_name = "models--" + model_id.replace("/", "--")
    local_dir = os.path.join(HUB, SUBFOLDERS["cache"], "hub", folder_name)
    if os.path.isdir(local_dir) and os.path.exists(os.path.join(local_dir, "model_index.json")):
        return local_dir
    snap_dir = os.path.join(local_dir, "snap")
    if os.path.isdir(snap_dir) and os.path.exists(os.path.join(snap_dir, "model_index.json")):
        return snap_dir
    return model_id

# ------------------------------------------------------------------ GPU & VRAM Manager
current_pipe = None
_PIPES = {}

def gpu_status():
    if torch is None or not torch.cuda.is_available():
        return "🖥️ GPU: CPU Mode | " + disk_status()
    parts = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        parts.append(f"GPU{i}: {(total-free)/1e9:.1f}/{total/1e9:.1f}GB")
    return "🖥️ " + " | ".join(parts) + " | " + disk_status()

def clear_vram_and_disk():
    global current_pipe
    try:
        current_pipe = None
        _PIPES.clear()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _free_local_model_cache(keep_model_ids=[])
        return "🧹 VRAM + Temp Cache cleared! " + gpu_status()
    except Exception:
        return _err()

def _use(name, loader):
    global current_pipe
    if name not in _PIPES:
        _PIPES.clear(); current_pipe = None; gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        _PIPES[name] = loader()
    current_pipe = _PIPES[name]
    return current_pipe

# ------------------------------------------------------------------ Quality & Smart-Crop Helpers (Section B Fixes)
def humanize_spoken_text(raw_text, add_pauses=True):
    txt = re.sub(r"\s+", " ", (raw_text or "").strip())
    if not txt:
        return ""
    if add_pauses:
        txt = re.sub(r"([.!?])\s+", r"\1 ... ", txt)
        for cue in ["dekho", "suniyega", "asli baat", "honestly", "actually", "sacchai yeh hai", "sabse badi baat", "ek minute", "yaar"]:
            txt = re.sub(rf"\b({re.escape(cue)})\b", r"\1...", txt, flags=re.I)
        txt = re.sub(r"\.{4,}", "...", txt)
    return txt.strip()

def humanize_visual_prompt(base_prompt, extra_idea, style_hint, unrestricted_raw=True):
    parts = [p.strip() for p in [base_prompt, extra_idea] if (p or "").strip()]
    joined = ", ".join(parts)
    if not joined:
        return ""
    real_cues = (
        "candid unedited real-life photo, natural skin pores and fine texture, authentic human emotion, "
        "imperfect natural handheld framing, organic daylight, true-to-life colors, 35mm lens"
        if unrestricted_raw else "lifelike natural lighting, clean detail"
    )
    return ", ".join([x for x in [joined, real_cues, (style_hint or "").strip()] if x])

def _smart_crop_pil(im, target_w, target_h):
    """Proportionally crops and resizes images without stretching faces."""
    src_w, src_h = im.size
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        im = im.crop((left, 0, left + new_w, src_h))
    elif src_ratio < target_ratio:
        new_h = int(src_w / target_ratio)
        top = max(0, int((src_h - new_h) * 0.25))
        im = im.crop((0, top, src_w, min(src_h, top + new_h)))
    return im.resize((target_w, target_h), Image.Resampling.LANCZOS)

def _fit_clip_smart_crop(clip, target_w, target_h):
    cw, ch = clip.size
    target_ratio = target_w / target_h
    clip_ratio = cw / ch
    if clip_ratio > target_ratio:
        clip = clip.resize(height=target_h)
        new_w = clip.size[0]
        x1 = max(0, (new_w - target_w) // 2)
        clip = clip.crop(x1=x1, y1=0, x2=x1 + target_w, y2=target_h)
    else:
        clip = clip.resize(width=target_w)
        new_h = clip.size[1]
        y1 = max(0, int((new_h - target_h) * 0.25))
        clip = clip.crop(x1=0, y1=y1, x2=target_w, y2=y1 + target_h)
    return clip

def load_hub_script_to_ugc(script_filename):
    if not script_filename or script_filename == "None":
        return "", "", "❌ Pehle Studio 00/01 ka koi script file chunein."
    p = os.path.join(HUB, SUBFOLDERS["scripts"], script_filename)
    if not os.path.exists(p):
        return "", "", "❌ Script file nahi mili."
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    vo_lines = [line.split("Voiceover:", 1)[1].strip() for line in txt.splitlines() if "Voiceover:" in line]
    vis_lines = [line.split("Image Prompt:", 1)[1].strip() for line in txt.splitlines() if "Image Prompt:" in line]
    if not vis_lines:
        vis_lines = re.findall(r"\[VISUAL SCENE:\s*(.*?)\]", txt, flags=re.I | re.S)
    spoken = "\n\n".join(vo_lines) if vo_lines else re.sub(r"\[VISUAL SCENE:.*?\]", "", txt, flags=re.I | re.S).strip()[:1800]
    vis = "\n".join([v.strip() for v in vis_lines if v.strip()])
    return spoken, vis, f"✅ '{script_filename}' se Script aur Visual Scenes load ho gaye hain!"

# ------------------------------------------------------------------ Visual & Audio Engines (T4 FP16 + Offline Cache)
IMAGE_MODELS = [
    "SG161222/RealVisXL_V5.0 (Ultra-Real Human + Face Lock)",
    "black-forest-labs/FLUX.1-dev (Heavy Cinema & Max Detail)",
    "black-forest-labs/FLUX.1-schnell (Fast 4-8 Step Detail)",
    "ByteDance/SDXL-Lightning (Ultra-Fast 4-Step Engine)",
]

ASPECT_RATIOS = {
    "9:16 Vertical (Reels / Shorts — 768x1344)": (768, 1344),
    "16:9 Horizontal (YouTube Long — 1344x768)": (1344, 768),
    "1:1 Square (Instagram Post — 1024x1024)": (1024, 1024),
    "4:5 Portrait (Instagram Feed — 896x1152)": (896, 1152),
}

# 1-Click AI Influencer Presets for UGC Reels (All 5 AI Influencers)
UGC_INFLUENCER_PRESETS = {
    "Custom / Manual UGC": None,
    "💃 Alina Kapoor (Fashion & Lifestyle UGC)": (
        "Alina Kapoor, 23-year-old stylish North Indian woman wearing pastel chikankari kurti in sunlit modern cafe",
        "Raw Selfie / Front-Cam Creator Vlog (Authentic & Unscripted)",
        "hi-IN-SwaraNeural",
        "Yaar ₹800 ke outfit ko ₹8,000 jaisa classy kaise dikhayein? Yeh 3 styling tricks dekho...",
    ),
    "💃 Riya Verma (Tech, AI & Productivity UGC)": (
        "Riya Verma, 24-year-old confident Indian woman in smart-casual blazer at modern Bangalore desk setup",
        "Honest Product / App Review (Zero-Ad Real Feel)",
        "hi-IN-AnanyaNeural",
        "Yaar agar aap abhi bhi yeh kaam manually kar rahe ho, toh din ke 2 ghante barbaad kar rahe ho...",
    ),
    "💃 Maya Thapa (Fitness & Wellness UGC)": (
        "Maya Thapa, 25-year-old athletic Himalayan-Indian woman in pastel athleisure on sunlit balcony",
        "Street / Outdoor Lifestyle Walk & Talk",
        "hi-IN-SwaraNeural",
        "Subah uthte hi sirf 5 minute ki yeh aadat aapki poori body energy badal sakti hai...",
    ),
    "💃 Kiara Mehta (Skincare & Beauty UGC)": (
        "Kiara Mehta, 24-year-old radiant Indian woman with dewy natural skin in bright vanity mirror daylight",
        "Honest Product / App Review (Zero-Ad Real Feel)",
        "hi-IN-AnanyaNeural",
        "Mehenge serums kharidna band karo jab tak aap apni skin ka yeh ek basic rule nahi samajhte...",
    ),
    "💃 Zara Khan (Travel, Food & Real Talk UGC)": (
        "Zara Khan, 25-year-old expressive Indian creator in denim jacket on golden-hour heritage street",
        "Late-Night Confession / Storytime Reel",
        "hi-IN-SwaraNeural",
        "Is shehar ki is chhoti si gali me jo taste milta hai, woh 5-star hotel me bhi nahi milega...",
    ),
}

def apply_ugc_influencer_preset(preset_name):
    cfg = UGC_INFLUENCER_PRESETS.get(preset_name)
    if not cfg:
        return gr.update(), gr.update(), gr.update(), gr.update()
    return cfg[0], cfg[1], cfg[2], cfg[3]

def _load_realvis(use_ip_adapter=False):
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
    local_only = _is_model_cached_locally("SG161222/RealVisXL_V5.0")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        token=None,
        local_files_only=local_only,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    if use_ip_adapter:
        try:
            _ensure_model_from_drive("h94/IP-Adapter")
            pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors")
        except Exception:
            pass
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    return pipe

def _load_sdxl_lightning():
    _ensure_model_from_drive("SG161222/RealVisXL_V5.0")
    _ensure_model_from_drive("ByteDance/SDXL-Lightning")
    from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    local_only = _is_model_cached_locally("SG161222/RealVisXL_V5.0")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "SG161222/RealVisXL_V5.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        token=None,
        local_files_only=local_only,
    )
    ckpt = hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors", token=None)
    pipe.unet.load_state_dict(load_file(ckpt, device="cpu"))
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_tiling()
    return pipe

def _load_flux_schnell():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-schnell")
    src = _resolve_local_snapshot_or_id("black-forest-labs/FLUX.1-schnell")
    local_only = _is_model_cached_locally("black-forest-labs/FLUX.1-schnell")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        src,
        torch_dtype=torch.float16,
        token=_token_for("black-forest-labs/FLUX.1-schnell"),
        local_files_only=local_only,
    )
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe

def _load_flux_dev():
    _ensure_model_from_drive("black-forest-labs/FLUX.1-dev")
    src = _resolve_local_snapshot_or_id("black-forest-labs/FLUX.1-dev")
    local_only = _is_model_cached_locally("black-forest-labs/FLUX.1-dev")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        src,
        torch_dtype=torch.float16,
        token=_token_for("black-forest-labs/FLUX.1-dev"),
        local_files_only=local_only,
    )
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe

def _run_image_engine(full_prompt, aspect, model_choice, ref_face_path=None, face_strength=0.68, steps=25, seed=-1):
    w, h = ASPECT_RATIOS[aspect]
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if (torch is not None and int(seed) >= 0) else None
    if "FLUX.1-dev" in model_choice:
        pipe = _use("img:flux_dev", _load_flux_dev)
        img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=max(20, int(steps)), guidance_scale=3.5, max_sequence_length=512, generator=gen).images[0]
    elif "FLUX.1-schnell" in model_choice:
        pipe = _use("img:flux_schnell", _load_flux_schnell)
        img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=max(4, min(12, int(steps))), guidance_scale=0.0, max_sequence_length=256, generator=gen).images[0]
    elif "SDXL-Lightning" in model_choice:
        pipe = _use("img:lightning", _load_sdxl_lightning)
        img = pipe(prompt=full_prompt, width=w, height=h, num_inference_steps=4, guidance_scale=0.0, generator=gen).images[0]
    else:
        use_ipa = ref_face_path is not None
        pipe = _use(f"img:realvis:{use_ipa}", lambda: _load_realvis(use_ipa))
        neg = "plastic skin, waxy, airbrushed, fake cgi, deformed face, extra fingers, blurry, watermark"
        kw = dict(prompt=full_prompt, negative_prompt=neg, width=w, height=h, num_inference_steps=int(steps), guidance_scale=5.5, generator=gen)
        if use_ipa and hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(float(face_strength))
            kw["ip_adapter_image"] = Image.open(ref_face_path).convert("RGB")
        img = pipe(**kw).images[0]
    out = os.path.join(HUB, SUBFOLDERS["images"], f"img_{_ts()}.png")
    img.save(out, optimize=True)
    return save_and_sync(out, "images")

def _tts_to_file(text_in, voice_name, rate_str="-2%", pitch_str="-1Hz", add_pauses=True):
    txt = humanize_spoken_text(text_in, add_pauses=add_pauses)
    out_mp3 = os.path.join(HUB, SUBFOLDERS["voices"], f"voice_{_ts()}.mp3")
    import edge_tts
    async def _run():
        comm = edge_tts.Communicate(txt, voice=voice_name, rate=rate_str, pitch=pitch_str)
        await comm.save(out_mp3)
    asyncio.run(_run())
    # Broadcast loudness mastering (-15.5 dBFS)
    try:
        from pydub import AudioSegment
        seg = AudioSegment.from_file(out_mp3)
        if seg.dBFS != float("-inf"):
            seg = seg.apply_gain(max(-12.0, min(16.0, -15.5 - seg.dBFS)))
            seg.export(out_mp3, format="mp3", bitrate="320k")
    except Exception:
        pass
    return save_and_sync(out_mp3, "voices")

def _transcribe_to_srt(audio_or_vid_path, srt_path, words_per_line=3):
    from faster_whisper import WhisperModel
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    model = WhisperModel("small", device=device, compute_type="float16" if device == "cuda" else "int8")
    segments, _ = model.transcribe(audio_or_vid_path, word_timestamps=(words_per_line > 0))
    def fmt(t):
        h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    idx = 1
    full_lines = []
    with open(srt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            if words_per_line > 0 and getattr(seg, "words", None):
                words = list(seg.words)
                for i in range(0, len(words), words_per_line):
                    chunk = words[i:i + words_per_line]
                    txt = " ".join(w.word.strip() for w in chunk).strip()
                    if txt:
                        f.write(f"{idx}\n{fmt(chunk[0].start)} --> {fmt(chunk[-1].end)}\n{txt}\n\n")
                        full_lines.append(f"{idx}\n{fmt(chunk[0].start)} --> {fmt(chunk[-1].end)}\n{txt}")
                        idx += 1
            else:
                txt = seg.text.strip()
                if txt:
                    f.write(f"{idx}\n{fmt(seg.start)} --> {fmt(seg.end)}\n{txt}\n\n")
                    full_lines.append(f"{idx}\n{fmt(seg.start)} --> {fmt(seg.end)}\n{txt}")
                    idx += 1
    return "\n\n".join(full_lines)

def _burn_srt_ffmpeg(in_video, srt_path, out_video, font_size=22, primary_hex="&H0000FFFF", position="Bottom"):
    align = 2 if position == "Bottom" else (5 if position == "Center" else 8)
    margin_v = 95 if position == "Bottom" else (20 if position == "Center" else 65)
    style_str = (
        f"FontName=DejaVu Sans,FontSize={int(font_size)},Bold=1,"
        f"PrimaryColour={primary_hex},OutlineColour=&H00000000,"
        f"BorderStyle=1,Outline=2,Shadow=1,Alignment={align},MarginV={margin_v}"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", in_video, "-vf", f"subtitles={srt_path}:force_style='{style_str}'", "-c:v", "libx264", "-crf", "18", "-c:a", "copy", out_video],
        check=True, capture_output=True
    )

def _render_timeline_mp4(media_paths, voice_path=None, music_path=None, bgm_vol=0.20, aspect_out="9:16 Vertical Reel / Short (1080x1920)", ken_burns=True, burn_subs=True, prefix="STUDIO04"):
    from moviepy.editor import ImageClip, VideoFileClip, AudioFileClip, CompositeAudioClip, concatenate_videoclips, concatenate_audioclips
    target_w, target_h = (1080, 1920) if "9:16" in aspect_out else (1920, 1080)
    audio_tracks, total_dur = [], 0.0
    if voice_path and os.path.exists(voice_path):
        vc = AudioFileClip(voice_path); audio_tracks.append(vc); total_dur = max(total_dur, vc.duration)
    if music_path and os.path.exists(music_path):
        mc = AudioFileClip(music_path).volumex(float(bgm_vol) * (0.70 if audio_tracks else 1.0))
        if total_dur > 0:
            if mc.duration < total_dur:
                mc = concatenate_audioclips([mc] * (int(total_dur // mc.duration) + 1))
            mc = mc.subclip(0, total_dur)
        else:
            total_dur = mc.duration
        audio_tracks.append(mc)
    if total_dur <= 0:
        total_dur = len(media_paths) * 3.8

    per_clip_dur = max(2.0, total_dur / len(media_paths))
    clips = []
    for idx, (kind, p) in enumerate(media_paths):
        if kind == "vid":
            c = VideoFileClip(p).without_audio()
            if c.duration < per_clip_dur:
                c = concatenate_videoclips([c] * (int(per_clip_dur // c.duration) + 1))
            c = _fit_clip_smart_crop(c.subclip(0, per_clip_dur), target_w, target_h)
        else:
            cropped_im = _smart_crop_pil(Image.open(p).convert("RGB"), target_w, target_h)
            tmp_crop = os.path.join(HUB, SUBFOLDERS["exports"], f"_crop_{idx}_{_ts()}.png")
            cropped_im.save(tmp_crop)
            c = ImageClip(tmp_crop).set_duration(per_clip_dur)
            if ken_burns:
                d = 1 if idx % 2 == 0 else -1
                c = c.resize(lambda t, d=d, dur=per_clip_dur: 1.0 + 0.06 * (t / dur) if d == 1 else 1.06 - 0.06 * (t / dur))
                c = c.crop(x_center=c.size[0]/2, y_center=c.size[1]/2, width=target_w, height=target_h)
        clips.append(c)

    video = concatenate_videoclips(clips, method="compose").subclip(0, total_dur)
    if audio_tracks:
        video = video.set_audio(CompositeAudioClip(audio_tracks))
    raw_out = os.path.join(HUB, SUBFOLDERS["exports"], f"_raw_{_ts()}.mp4")
    final_out = os.path.join(HUB, SUBFOLDERS["exports"], f"{prefix}_1080P_{_ts()}.mp4")
    video.write_videofile(
        raw_out,
        fps=30,
        codec="libx264",
        audio_codec="aac",
        audio_bitrate="256k",
        ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
        verbose=False,
        logger=None,
    )
    for f_tmp in glob.glob(os.path.join(HUB, SUBFOLDERS["exports"], "_crop_*.png")):
        try:
            os.remove(f_tmp)
        except Exception:
            pass

    if burn_subs and voice_path and os.path.exists(voice_path):
        srt_path = os.path.join(HUB, SUBFOLDERS["exports"], f"_subs_{_ts()}.srt")
        _transcribe_to_srt(voice_path, srt_path, words_per_line=3)
        _burn_srt_ffmpeg(raw_out, srt_path, final_out)
        os.remove(raw_out); os.remove(srt_path)
    else:
        shutil.move(raw_out, final_out)
    return save_and_sync(final_out, "exports")

# ================================================================== MODULE 1: UGC REELS STUDIO
UGC_VIBES = {
    "Raw Selfie / Front-Cam Creator Vlog (Authentic & Unscripted)": "front camera smartphone selfie video frame, candid bedroom or cafe natural window lighting, unedited real human skin, casual outfit",
    "Honest Product / App Review (Zero-Ad Real Feel)": "handheld smartphone shot of creator holding and showing product naturally in real home environment, soft natural indoor light, authentic expression",
    "Street / Outdoor Lifestyle Walk & Talk": "handheld outdoor daylight video frame, Indian urban street or park background with natural bokeh, candid movement, natural skin texture",
    "Late-Night Confession / Storytime Reel": "warm cozy indoor lamp lighting, close-up candid portrait, intimate emotional expression, shallow depth of field, raw unretouched",
}

def generate_ugc_reel_blueprint(product_or_topic, ugc_vibe, audience, custom_hook_idea, unrestricted_mode):
    try:
        t = (product_or_topic or "").strip()
        if not t:
            return "", "", "❌ UGC Reel ka topic, product, ya hook idea likhein."
        hook_line = (custom_hook_idea or "").strip() or f"Yaar sach bataun toh {t} ke baare mein koi yeh baat seedhe nahi batata..."
        raw_script = (
            f"{hook_line} "
            f"Dekho, jab maine pehli baar {t} try kiya, mujhe laga yeh bhi baaki sab jaisa hi hoga. "
            f"Par asli fark tab dikha jab {audience} ke perspective se isko roz use karna shuru kiya. "
            f"Agar aap bhi confused ho, toh ek baar khud try karke comment mein zaroor batana!"
        )
        spoken = humanize_spoken_text(raw_script, add_pauses=True)
        visual_cues = "\n".join([
            f"Close-up talking to camera about {t}, surprised authentic reaction, {UGC_VIBES.get(ugc_vibe, '')}",
            f"Creator demonstrating or pointing naturally while explaining {t}, {UGC_VIBES.get(ugc_vibe, '')}",
            f"Candid lifestyle shot showing real result of {t}, genuine smile, {UGC_VIBES.get(ugc_vibe, '')}",
        ])
        s_path = os.path.join(HUB, SUBFOLDERS["scripts"], f"ugc_{_ts()}.txt")
        with open(s_path, "w", encoding="utf-8") as f:
            f.write(f"UGC REEL: {t}\n\nSPOKEN:\n{spoken}\n\nVISUALS:\n{visual_cues}")
        save_and_sync(s_path, "scripts")
        return spoken, visual_cues, "✅ Ultra-Realistic UGC Reel Script & Visual Cues ready!"
    except Exception:
        return "", "", _err()

def render_ugc_reel(spoken_script, visual_lines, face_upload, saved_face, face_strength, img_model, voice_name, saved_voice, bgm_saved, bgm_up, bgm_vol, burn_subs):
    try:
        scenes = [l.strip() for l in (visual_lines or "").splitlines() if l.strip()]
        if not scenes:
            return None, [], "❌ Pehle Step 1 se UGC Visual Cues generate ya likhein."
        ref_face = (face_upload if isinstance(face_upload, str) else face_upload.name) if face_upload is not None else (os.path.join(HUB, SUBFOLDERS["faces"], saved_face) if saved_face and saved_face != "None" else None)
        voice_path = None
        if saved_voice and saved_voice != "None":
            cand = os.path.join(HUB, SUBFOLDERS["voices"], saved_voice)
            if os.path.exists(cand):
                voice_path = cand
        if not voice_path and (spoken_script or "").strip():
            voice_path, _ = _tts_to_file(spoken_script, voice_name, rate_str="-2%", pitch_str="-1Hz", add_pauses=True)
        music_path = (bgm_up if isinstance(bgm_up, str) else bgm_up.name) if bgm_up is not None else (os.path.join(HUB, SUBFOLDERS["music"], bgm_saved) if bgm_saved and bgm_saved != "None" else None)

        gallery, media_paths = [], []
        steps = 4 if ("Lightning" in img_model or "schnell" in img_model) else 25
        for sc in scenes[:6]:
            full_p = humanize_visual_prompt(sc, "", "", unrestricted_raw=True)
            p, _ = _run_image_engine(full_p, "9:16 Vertical (Reels / Shorts — 768x1344)", img_model, ref_face_path=ref_face, face_strength=face_strength, steps=steps)
            gallery.append(p)
            media_paths.append(("img", p))

        final_vid, note = _render_timeline_mp4(media_paths, voice_path=voice_path, music_path=music_path, bgm_vol=bgm_vol, aspect_out="9:16 Vertical Reel / Short (1080x1920)", ken_burns=True, burn_subs=burn_subs, prefix="UGC_REEL")
        return final_vid, gallery, f"📱 1080p HD UGC Reel Ready! {note}"
    except Exception:
        return None, [], _err()

# ================================================================== MODULE 2: LONG VIDEO MAKER
def build_long_video_outline(topic, chapters_count, style_notes):
    try:
        t = (topic or "").strip()
        if not t:
            return "", "", "❌ Long video ka topic likhein."
        n = max(4, min(12, int(chapters_count or 6)))
        narr_parts, vis_parts = [], []
        for i in range(1, n + 1):
            raw = (
                f"Part {i}: {t} ko samajhne ke liye is pehlu ko dekhna bahut zaroori hai. "
                f"Aksar log upar-upar se cheezein dekh lete hain, lekin asli kahani aur practical insight yahin se shuru hoti hai."
            )
            narr_parts.append(humanize_spoken_text(raw, add_pauses=True))
            vis_parts.append(f"Cinematic widescreen shot of {t}, part {i}, {style_notes or 'authentic real-world documentary & storytelling lighting, 35mm film'}")
        return "\n\n".join(narr_parts), "\n".join(vis_parts), f"✅ {n}-Chapter Long Video Script & Visuals ready!"
    except Exception:
        return "", "", _err()

def render_long_video(narration_txt, visual_lines, img_model, aspect_choice, voice_name, saved_voice, bgm_saved, bgm_up, bgm_vol, burn_subs):
    try:
        scenes = [l.strip() for l in (visual_lines or "").splitlines() if l.strip()]
        if not scenes:
            return None, [], "❌ Visual cues likhein ya Step 1 se generate karein."
        voice_path = None
        if saved_voice and saved_voice != "None":
            cand = os.path.join(HUB, SUBFOLDERS["voices"], saved_voice)
            if os.path.exists(cand):
                voice_path = cand
        if not voice_path and (narration_txt or "").strip():
            voice_path, _ = _tts_to_file(narration_txt, voice_name, rate_str="-3%", pitch_str="-2Hz", add_pauses=True)
        music_path = (bgm_up if isinstance(bgm_up, str) else bgm_up.name) if bgm_up is not None else (os.path.join(HUB, SUBFOLDERS["music"], bgm_saved) if bgm_saved and bgm_saved != "None" else None)

        gallery, media_paths = [], []
        steps = 4 if ("Lightning" in img_model or "schnell" in img_model) else 25
        img_aspect = "16:9 Horizontal (YouTube Long — 1344x768)" if "16:9" in aspect_choice else "9:16 Vertical (Reels / Shorts — 768x1344)"
        for sc in scenes[:12]:
            full_p = humanize_visual_prompt(sc, "", "", unrestricted_raw=True)
            p, _ = _run_image_engine(full_p, img_aspect, img_model, steps=steps)
            gallery.append(p)
            media_paths.append(("img", p))

        final_vid, note = _render_timeline_mp4(media_paths, voice_path=voice_path, music_path=music_path, bgm_vol=bgm_vol, aspect_out=aspect_choice, ken_burns=True, burn_subs=burn_subs, prefix="LONG_VIDEO")
        return final_vid, gallery, f"🎬 1080p HD Long Video Ready! {note}"
    except Exception:
        return None, [], _err()

# ================================================================== MODULE 3: SHORTS CLIPPER (Vertical Video Safe + CRF 18)
def auto_clip_shorts(long_video_file, clip_duration_sec, max_clips, crop_vertical_916, burn_viral_subs):
    try:
        if long_video_file is None:
            return [], "❌ Pehle koi long video (.mp4/.mov/.mkv) upload karein."
        src = long_video_file if isinstance(long_video_file, str) else long_video_file.name
        from moviepy.editor import VideoFileClip
        with VideoFileClip(src) as vc:
            total_dur = float(vc.duration)
            src_w, src_h = vc.size
        if total_dur < 3:
            return [], "❌ Video bahut chhota hai."

        dur = max(10, min(60, int(clip_duration_sec or 30)))
        count = max(1, min(6, int(max_clips or 3)))
        step = max(dur, total_dur / count)
        outputs, notes = [], []

        for i in range(count):
            start = i * step
            if start + 4 >= total_dur:
                break
            end = min(total_dur, start + dur)
            raw_clip = os.path.join(HUB, SUBFOLDERS["exports"], f"_clip_raw_{i+1}_{_ts()}.mp4")
            final_clip = os.path.join(HUB, SUBFOLDERS["exports"], f"SHORT_CLIP_1080P_{i+1}_{_ts()}.mp4")

            vf_filters = []
            if crop_vertical_916:
                # Safe aspect-aware vertical scale & center crop (never crashes even if video is already 9:16!)
                vf_filters.append("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920")
            vf_arg = ["-vf", ",".join(vf_filters)] if vf_filters else []

            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", f"{(end-start):.2f}", "-i", src] + vf_arg +
                ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", raw_clip],
                check=True, capture_output=True
            )

            if burn_viral_subs:
                srt_tmp = os.path.join(HUB, SUBFOLDERS["exports"], f"_clip_srt_{i+1}_{_ts()}.srt")
                try:
                    txt = _transcribe_to_srt(raw_clip, srt_tmp, words_per_line=3)
                    if txt.strip():
                        _burn_srt_ffmpeg(raw_clip, srt_tmp, final_clip)
                        os.remove(raw_clip)
                    else:
                        shutil.move(raw_clip, final_clip)
                except Exception:
                    shutil.move(raw_clip, final_clip)
                finally:
                    if os.path.exists(srt_tmp):
                        os.remove(srt_tmp)
            else:
                shutil.move(raw_clip, final_clip)

            saved_p, note = save_and_sync(final_clip, "exports")
            outputs.append(saved_p)
            notes.append(f"Clip {i+1} ({int(start)}s–{int(end)}s): {note}")

        return outputs, "\n".join(notes) if notes else "❌ Koi clip nahi ban paya."
    except Exception:
        return [], _err()

# ================================================================== MODULE 4: SMART MERGER (Zero Face Stretch + 1080p CRF 18)
def merge_media_timeline(uploaded_files, hub_videos, hub_images, voice_saved, voice_up, bgm_saved, bgm_up, bgm_vol, aspect_out, img_sec_each, ken_burns, burn_subs):
    try:
        media_paths = []
        for fobj in (uploaded_files or []):
            p = fobj if isinstance(fobj, str) else fobj.name
            media_paths.append(("vid" if p.lower().endswith((".mp4", ".mov", ".mkv", ".webm", ".avi")) else "img", p))
        for fn in (hub_videos or []):
            p = os.path.join(HUB, SUBFOLDERS["raw_videos"], fn)
            if os.path.exists(p):
                media_paths.append(("vid", p))
        for fn in (hub_images or []):
            p = os.path.join(HUB, SUBFOLDERS["images"], fn)
            if os.path.exists(p):
                media_paths.append(("img", p))

        if not media_paths:
            return None, "❌ Merge karne ke liye kam se kam 1 video ya image upload/select karein."

        voice_path = (voice_up if isinstance(voice_up, str) else voice_up.name) if voice_up is not None else (os.path.join(HUB, SUBFOLDERS["voices"], voice_saved) if voice_saved and voice_saved != "None" else None)
        music_path = (bgm_up if isinstance(bgm_up, str) else bgm_up.name) if bgm_up is not None else (os.path.join(HUB, SUBFOLDERS["music"], bgm_saved) if bgm_saved and bgm_saved != "None" else None)

        if not voice_path and not music_path:
            from moviepy.editor import ImageClip, VideoFileClip, concatenate_videoclips
            target_w, target_h = (1080, 1920) if "9:16" in aspect_out else (1920, 1080)
            clips = []
            for idx, (kind, p) in enumerate(media_paths):
                if kind == "vid":
                    c = _fit_clip_smart_crop(VideoFileClip(p), target_w, target_h)
                else:
                    d_sec = float(img_sec_each or 3.5)
                    cropped_im = _smart_crop_pil(Image.open(p).convert("RGB"), target_w, target_h)
                    tmp_crop = os.path.join(HUB, SUBFOLDERS["exports"], f"_mcrop_{idx}_{_ts()}.png")
                    cropped_im.save(tmp_crop)
                    c = ImageClip(tmp_crop).set_duration(d_sec)
                    if ken_burns:
                        d = 1 if idx % 2 == 0 else -1
                        c = c.resize(lambda t, d=d, dur=d_sec: 1.0 + 0.06 * (t / dur) if d == 1 else 1.06 - 0.06 * (t / dur))
                        c = c.crop(x_center=c.size[0]/2, y_center=c.size[1]/2, width=target_w, height=target_h)
                clips.append(c)
            merged = concatenate_videoclips(clips, method="compose")
            out_mp4 = os.path.join(HUB, SUBFOLDERS["exports"], f"MERGED_1080P_{_ts()}.mp4")
            merged.write_videofile(
                out_mp4,
                fps=30,
                codec="libx264",
                audio_codec="aac",
                audio_bitrate="256k",
                ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"],
                verbose=False,
                logger=None,
            )
            for f_tmp in glob.glob(os.path.join(HUB, SUBFOLDERS["exports"], "_mcrop_*.png")):
                try:
                    os.remove(f_tmp)
                except Exception:
                    pass
            path, note = save_and_sync(out_mp4, "exports")
            return path, f"🔗 1080p HD Merged Video Ready! {note}"

        path, note = _render_timeline_mp4(media_paths, voice_path=voice_path, music_path=music_path, bgm_vol=bgm_vol, aspect_out=aspect_out, ken_burns=ken_burns, burn_subs=burn_subs, prefix="MERGED")
        return path, f"🔗 1080p HD Merged Video Ready! {note}"
    except Exception:
        return None, _err()

# ================================================================== MODULE 5: PRO SUBTITLES STUDIO
SUB_COLORS = {
    "Viral Yellow (#FFFF00)": "&H0000FFFF",
    "Crisp White (#FFFFFF)": "&H00FFFFFF",
    "Neon Cyan (#00FFFF)": "&H00FFFF00",
    "Mint Green (#4ADE80)": "&H0080DE4A",
}

def extract_subtitles_srt(media_file, words_per_line, translate_to_lang):
    try:
        if media_file is None:
            return "", None, "❌ Pehle koi video ya audio upload karein."
        src = media_file if isinstance(media_file, str) else media_file.name
        srt_path = os.path.join(HUB, SUBFOLDERS["captions"], f"subtitles_{_ts()}.srt")
        srt_text = _transcribe_to_srt(src, srt_path, words_per_line=int(words_per_line))
        if translate_to_lang and translate_to_lang != "Keep Original Language":
            lang_map = {"Hindi": "hi", "English": "en", "Marathi": "mr", "Gujarati": "gu", "Bengali": "bn", "Tamil": "ta", "Telugu": "te"}
            code = lang_map.get(translate_to_lang)
            if code and srt_text.strip():
                from deep_translator import GoogleTranslator
                tr = GoogleTranslator(source="auto", target=code)
                blocks = srt_text.strip().split("\n\n")
                new_blocks = []
                for b in blocks:
                    lines = b.splitlines()
                    if len(lines) >= 3:
                        try:
                            lines[2] = tr.translate(lines[2])
                        except Exception:
                            pass
                    new_blocks.append("\n".join(lines))
                srt_text = "\n\n".join(new_blocks)
                with open(srt_path, "w", encoding="utf-8") as f:
                    f.write(srt_text + "\n")
        saved_srt, note = save_and_sync(srt_path, "captions")
        return srt_text, saved_srt, f"💬 Subtitles Extracted! {note}"
    except Exception:
        return "", None, _err()

def burn_edited_subtitles(video_file, edited_srt_text, font_size, color_label, position):
    try:
        if video_file is None:
            return None, None, "❌ Video file upload karein."
        if not (edited_srt_text or "").strip():
            return None, None, "❌ Pehle Step 1 se subtitles extract karein ya SRT paste karein."
        src = video_file if isinstance(video_file, str) else video_file.name
        srt_path = os.path.join(HUB, SUBFOLDERS["captions"], f"final_subs_{_ts()}.srt")
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(edited_srt_text.strip() + "\n")
        out_vid = os.path.join(HUB, SUBFOLDERS["exports"], f"SUBTITLED_HD_{_ts()}.mp4")
        _burn_srt_ffmpeg(src, srt_path, out_vid, font_size=font_size, primary_hex=SUB_COLORS.get(color_label, "&H0000FFFF"), position=position)
        saved_srt, _ = save_and_sync(srt_path, "captions")
        saved_vid, note = save_and_sync(out_vid, "exports")
        return saved_vid, saved_srt, f"🎬 Subtitled Video Exported (CRF-18 HD)! {note}"
    except Exception:
        return None, None, _err()

# ------------------------------------------------------------------ Dark Gold Pro UI (Beginner Easy + Full Advanced Controls)
CSS = """
:root, .dark, body, html, gradio-app, .gradio-container, .main, .wrap, .contain {
  --body-background-fill:#090b10 !important; --background-fill-primary:#111622 !important;
  --background-fill-secondary:#111622 !important; --block-background-fill:#111622 !important;
  --block-border-color:#243049 !important; --input-background-fill:#182030 !important;
  --input-border-color:#2d3b59 !important; --body-text-color:#f8fafc !important;
  --block-label-text-color:#fbbf24 !important; --block-title-text-color:#fbbf24 !important;
  --button-primary-background-fill:#f59e0b !important; --button-primary-text-color:#000000 !important;
  --button-secondary-background-fill:#182030 !important; --button-secondary-text-color:#f8fafc !important;
  background-color:#090b10 !important; color:#f8fafc !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .panel, .gradio-container .tabitem { background:#111622 !important; border-color:#243049 !important; color:#f8fafc !important; }
.gradio-container input, .gradio-container textarea, .gradio-container select { background:#182030 !important; color:#f8fafc !important; border-color:#2d3b59 !important; }
.gradio-container label span, .gradio-container .label-wrap span { color:#fbbf24 !important; font-weight:600 !important; }
.gradio-container button.primary { background:#f59e0b !important; color:#000000 !important; font-weight:700 !important; }
.gradio-container button.secondary { background:#182030 !important; color:#f8fafc !important; border:1px solid #2d3b59 !important; }
.gradio-container .tab-nav button.selected { background:#182030 !important; color:#fbbf24 !important; border-bottom:2px solid #f59e0b !important; }
.gradio-container input[type="checkbox"], .gradio-container input[type="radio"] { appearance: auto !important; -webkit-appearance: checkbox !important; accent-color:#f59e0b !important; width:18px !important; height:18px !important; }
#hdr h1 { color:#fbbf24 !important; margin:0; }
"""

def _studio_theme():
    return gr.themes.Base(primary_hue="amber", neutral_hue="slate").set(
        body_background_fill="#090b10", body_background_fill_dark="#090b10",
        background_fill_primary="#111622", background_fill_primary_dark="#111622",
        block_background_fill="#111622", block_background_fill_dark="#111622",
        input_background_fill="#182030", input_background_fill_dark="#182030",
        body_text_color="#f8fafc", body_text_color_dark="#f8fafc",
        block_label_text_color="#fbbf24", block_label_text_color_dark="#fbbf24",
        button_primary_background_fill="#f59e0b", button_primary_background_fill_dark="#f59e0b",
        button_primary_text_color="#000000", button_primary_text_color_dark="#000000",
    )

def build_ui():
    theme = _studio_theme()
    import inspect
    kw = {"title": "Studio 04 — UGC Reels, Long Video Maker, Shorts Clipper, Merger & Subtitles (Pro v6)"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in blocks_params: kw["theme"] = theme
    if "css" in blocks_params: kw["css"] = CSS
    with gr.Blocks(**kw) as demo:
        gr.HTML(f"<style>{CSS}</style><script>document.documentElement.classList.add('dark');document.body.classList.add('dark');</script>")
        with gr.Row(elem_id="hdr"):
            gr.Markdown("# 🚀 Studio 04 — UGC Reels, Long Video, Shorts Clipper, Merger & Subtitles (Pro v6)\n**1-Click AI Influencer UGC Presets + Studio 00/01 Direct Loader + 1080p CRF-18 Export (T4 & Disk Safe)**")
            with gr.Column(scale=0, min_width=320):
                vram_btn = gr.Button("🧹 Clear VRAM & Temp Cache", variant="secondary")
                gpu_box = gr.Textbox(value=gpu_status(), show_label=False, interactive=False)
        banner = gr.Textbox(value=drive_status(), show_label=False, interactive=False)
        vram_btn.click(clear_vram_and_disk, None, gpu_box)

        with gr.Accordion("☁️ Google Drive Sync (Colab + Kaggle Both) & Shared Master Hub", open=False):
            with gr.Row():
                colab_btn = gr.Button("⚡ 1-Click Connect (For Google Colab Users)", variant="secondary")
                colab_msg = gr.Textbox(label="Colab Drive Note", interactive=False, scale=2)
            gr.Markdown("**Kaggle / Manual OAuth Connect (Upload `client_secrets.json`):**")
            with gr.Row():
                secrets = gr.File(label="client_secrets.json (auto-detected if attached)", file_types=[".json"], height=85)
                with gr.Column():
                    s1 = gr.Button("Step 1: Generate Google Sign-In Link", variant="primary")
                    link = gr.Markdown()
            with gr.Row():
                code = gr.Textbox(label="Step 2: Paste Verification URL or Code", placeholder="http://localhost/?code=4/0A... ya sirf code paste karein", scale=2)
                s2 = gr.Button("Connect & Sync Drive Hub", variant="primary", scale=1)
            dmsg = gr.Textbox(label="Drive status", interactive=False)
            s1.click(drive_step1, secrets, link)

            with gr.Row():
                hf_tok_box = gr.Textbox(label="Optional HF Token (Not needed if cached in Drive)", type="password")
                hf_tok_btn = gr.Button("🔐 Apply HF Token", variant="secondary")
                ref_hub_btn = gr.Button("♻️ Refresh Studio 00 & 01 Hub Assets", variant="primary")
            hub_msg = gr.Textbox(label="Hub Status", interactive=False)
            hf_tok_btn.click(set_hf_token, hf_tok_box, hub_msg)

        with gr.Tabs():
            # ---------------- 1. UGC REELS ----------------
            with gr.Tab("📱 1. UGC Reels (All 5 AI Influencers)"):
                gr.Markdown("💡 **Sabse Aasan Workflow:** Neeche **1-Click AI Influencer Preset** chunein (`Alina`, `Riya`, `Maya`, `Kiara`, `Zara`), ya Studio 00/01 ka saved script load karke **Render 1080p UGC Reel** dabayein.")
                with gr.Row():
                    ugc_inf_preset = gr.Dropdown(
                        list(UGC_INFLUENCER_PRESETS.keys()),
                        value="💃 Alina Kapoor (Fashion & Lifestyle UGC)",
                        label="⚡ 1-Click AI Influencer UGC Preset (Auto-Sets Look, Camera Vibe & Voice)",
                        scale=2,
                    )
                    ugc_vibe = gr.Dropdown(list(UGC_VIBES), value=list(UGC_VIBES)[0], label="UGC Camera Style", scale=2)

                with gr.Accordion("📥 Direct Import from Studio 00 / 01 (Saved Script & Voiceover)", open=False):
                    with gr.Row():
                        ugc_script_dd = gr.Dropdown(choices=list_hub_files("scripts"), value="None", label="Pick Saved Script (01_scripts)")
                        ugc_load_sc_btn = gr.Button("📥 Load Script & Scenes", variant="secondary")
                        ugc_saved_voice = gr.Dropdown(choices=list_hub_files("voices"), value="None", label="Or Pick Pre-Generated Studio 01 Voice (02_voices)")

                with gr.Row():
                    ugc_topic = gr.Textbox(label="Product / Topic / Look", value=UGC_INFLUENCER_PRESETS["💃 Alina Kapoor (Fashion & Lifestyle UGC)"][0])
                    ugc_hook = gr.Textbox(label="Opening Hook", value=UGC_INFLUENCER_PRESETS["💃 Alina Kapoor (Fashion & Lifestyle UGC)"][3])
                ugc_bp_btn = gr.Button("📜 Step 1: Generate Humanized UGC Script & Visuals", variant="primary")
                with gr.Row():
                    ugc_script_box = gr.Textbox(label="UGC Spoken Script (Editable)", lines=5)
                    ugc_vis_box = gr.Textbox(label="UGC Visual Scenes (1 per line — Editable)", lines=5)
                with gr.Row():
                    ugc_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Visual Engine")
                    ugc_voice = gr.Dropdown(["hi-IN-SwaraNeural", "hi-IN-AnanyaNeural", "hi-IN-MadhurNeural", "en-IN-NeerjaNeural"], value="hi-IN-SwaraNeural", label="UGC Voice")
                    ugc_subs = gr.Checkbox(value=True, label="Burn Viral Captions")
                with gr.Accordion("⚙️ UGC Advanced Settings (Face Lock, BGM & Audience)", open=False):
                    with gr.Row():
                        ugc_aud = gr.Textbox(label="Target Audience", value="Young Indian creators & buyers")
                        ugc_unres = gr.Checkbox(value=True, label="🔥 Unrestricted Raw Human Mode")
                    with gr.Row():
                        ugc_face_up = gr.Image(label="Optional Creator Face (for Face Lock)", type="filepath")
                        ugc_face_saved = gr.Dropdown(choices=list_hub_files("faces"), value="None", label="Or Pick Saved Face")
                        ugc_face_str = gr.Slider(0.20, 1.00, value=0.68, step=0.04, label="Face Lock Strength")
                    with gr.Row():
                        ugc_bgm_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved BGM")
                        ugc_bgm_up = gr.Audio(label="Or Upload BGM", type="filepath")
                        ugc_bgm_vol = gr.Slider(0.05, 0.50, value=0.18, step=0.05, label="BGM Volume")

                ugc_inf_preset.change(apply_ugc_influencer_preset, [ugc_inf_preset], [ugc_topic, ugc_vibe, ugc_voice, ugc_hook])
                ugc_render_btn = gr.Button("🎬 Step 2: Render Final 1080p UGC Reel (MP4)", variant="primary")
                with gr.Row():
                    ugc_vid_out = gr.Video(label="Final UGC Reel")
                    ugc_gal_out = gr.Gallery(label="Generated UGC Frames", columns=3)
                ugc_msg = gr.Textbox(label="UGC Status", interactive=False)

            # ---------------- 2. LONG VIDEO MAKER ----------------
            with gr.Tab("🎬 2. Long Video Maker"):
                gr.Markdown("💡 **Multi-Chapter Long Video Builder:** Topic likhein ya Studio 00/01 ka saved script load karein → **Render 1080p Long Video** dabayein.")
                with gr.Accordion("📥 Direct Import from Studio 00 / 01 (Saved Script & Voiceover)", open=False):
                    with gr.Row():
                        lv_script_dd = gr.Dropdown(choices=list_hub_files("scripts"), value="None", label="Pick Saved Script (01_scripts)")
                        lv_load_sc_btn = gr.Button("📥 Load Script & Scenes", variant="secondary")
                        lv_saved_voice = gr.Dropdown(choices=list_hub_files("voices"), value="None", label="Or Pick Pre-Generated Studio 01 Voice (02_voices)")
                with gr.Row():
                    lv_topic = gr.Textbox(label="Long Video Topic", placeholder="e.g. Complete real story & breakdown of...")
                    lv_chapters = gr.Slider(4, 12, value=6, step=1, label="Number of Chapters")
                    lv_notes = gr.Textbox(label="Visual & Tone Direction", placeholder="e.g. Candid real-world film lighting, emotional storytelling...")
                lv_bp_btn = gr.Button("📜 Step 1: Build Long Video Script & Chapter Visuals", variant="primary")
                with gr.Row():
                    lv_narr_box = gr.Textbox(label="Full Humanized Narration (Editable)", lines=7)
                    lv_vis_box = gr.Textbox(label="Chapter Visuals (1 per line — Editable)", lines=7)
                with gr.Row():
                    lv_model = gr.Dropdown(IMAGE_MODELS, value=IMAGE_MODELS[0], label="Visual Engine")
                    lv_aspect = gr.Dropdown(["16:9 Horizontal YouTube (1920x1080)", "9:16 Vertical Reel / Short (1080x1920)"], value="16:9 Horizontal YouTube (1920x1080)", label="Export Resolution")
                    lv_voice = gr.Dropdown(["hi-IN-MadhurNeural", "hi-IN-SwaraNeural", "en-IN-PrabhatNeural", "en-IN-NeerjaNeural"], value="hi-IN-MadhurNeural", label="Narrator Voice")
                with gr.Accordion("⚙️ Long Video Advanced Settings (BGM & Subtitles)", open=False):
                    with gr.Row():
                        lv_bgm_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved BGM")
                        lv_bgm_up = gr.Audio(label="Or Upload BGM", type="filepath")
                        lv_bgm_vol = gr.Slider(0.05, 0.50, value=0.20, step=0.05, label="BGM Volume")
                        lv_subs = gr.Checkbox(value=True, label="Burn Synced Subtitles")
                lv_render_btn = gr.Button("🚀 Step 2: Render Complete 1080p Long Video (MP4)", variant="primary")
                with gr.Row():
                    lv_vid_out = gr.Video(label="Final Long Video")
                    lv_gal_out = gr.Gallery(label="Chapter Frames", columns=3)
                lv_msg = gr.Textbox(label="Long Video Status", interactive=False)

            # ---------------- 3. SHORTS CLIPPER ----------------
            with gr.Tab("✂️ 3. Shorts Clipper"):
                gr.Markdown("💡 **Long-to-Shorts Auto Clipper:** Koi bhi long video upload karein—horizontal ho ya vertical, bina crash ke smart 9:16 Shorts cut ho jayenge.")
                with gr.Row():
                    sc_vid_in = gr.File(label="Upload Long Video (.mp4 / .mov / .mkv)")
                    with gr.Column():
                        sc_dur = gr.Slider(15, 60, value=30, step=5, label="Each Short Duration (seconds)")
                        sc_count = gr.Slider(1, 6, value=3, step=1, label="Number of Shorts to Cut")
                        sc_crop = gr.Checkbox(value=True, label="📱 Auto Smart-Fit to 9:16 Vertical (1080x1920)")
                        sc_subs = gr.Checkbox(value=True, label="💬 Auto-Burn Viral Captions on Each Short")
                        sc_btn = gr.Button("✂️ Cut 1080p Viral Shorts Now", variant="primary")
                sc_gal_out = gr.Gallery(label="Generated Shorts Clips (Click any clip to preview/download)", columns=3)
                sc_msg = gr.Textbox(label="Shorts Clipper Status", interactive=False, lines=4)

            # ---------------- 4. SMART MERGER ----------------
            with gr.Tab("🔗 4. Smart Merger (Zero Face Stretch)"):
                gr.Markdown("💡 **Multi-Clip & Audio Merger:** Videos + Images + Studio 01 Voice + BGM ko ek crisp 1080p MP4 me jodein.")
                mg_up_files = gr.File(label="Upload Videos & Images in Order", file_count="multiple")
                with gr.Row():
                    mg_hub_vids = gr.CheckboxGroup(choices=[f for f in list_hub_files("raw_videos") if f != "None"], label="Or Select Hub Videos")
                    mg_hub_imgs = gr.CheckboxGroup(choices=[f for f in list_hub_files("images") if f != "None"], label="Or Select Hub Images")
                with gr.Row():
                    mg_voice_saved = gr.Dropdown(choices=list_hub_files("voices"), value="None", label="Studio 01 Voiceover (02_voices)")
                    mg_voice_up = gr.Audio(label="Or Upload Voiceover", type="filepath")
                    mg_aspect = gr.Dropdown(["9:16 Vertical Reel / Short (1080x1920)", "16:9 Horizontal YouTube (1920x1080)"], value="9:16 Vertical Reel / Short (1080x1920)", label="Output Format")
                with gr.Accordion("⚙️ Merger Fine-Tune Settings (BGM, Motion & Subtitles)", open=False):
                    with gr.Row():
                        mg_bgm_saved = gr.Dropdown(choices=list_hub_files("music"), value="None", label="Saved BGM")
                        mg_bgm_up = gr.Audio(label="Or Upload BGM", type="filepath")
                        mg_bgm_vol = gr.Slider(0.05, 0.60, value=0.20, step=0.05, label="BGM Volume")
                        mg_img_dur = gr.Slider(2.0, 8.0, value=3.5, step=0.5, label="Seconds per Image (if no audio)")
                    with gr.Row():
                        mg_kb = gr.Checkbox(value=True, label="Smooth Ken Burns Motion on Images")
                        mg_subs = gr.Checkbox(value=True, label="Burn Auto Captions (if voice attached)")
                mg_btn = gr.Button("🔗 Merge All into Final 1080p Video", variant="primary")
                mg_vid_out = gr.Video(label="Merged Final Video")
                mg_msg = gr.Textbox(label="Merger Status", interactive=False)

            # ---------------- 5. PRO SUBTITLES ----------------
            with gr.Tab("💬 5. Pro Subtitles"):
                gr.Markdown("💡 **Auto Whisper Transcriber, Translator & Caption Burner:** Video upload karein → Step 1 se subtitles nikalein → Step 2 se video par burn karein.")
                with gr.Row():
                    sub_vid_in = gr.File(label="Upload Video or Audio")
                    with gr.Column():
                        sub_trans = gr.Dropdown(["Keep Original Language", "Hindi", "English", "Marathi", "Gujarati", "Bengali", "Tamil", "Telugu"], value="Keep Original Language", label="Optional Subtitle Translation")
                        sub_ext_btn = gr.Button("📝 Step 1: Extract & Generate Subtitles (.SRT)", variant="primary")
                sub_srt_box = gr.Textbox(label="Editable .SRT Subtitles (Fix any spelling or timing here)", lines=9)
                with gr.Row():
                    sub_color = gr.Dropdown(list(SUB_COLORS), value="Viral Yellow (#FFFF00)", label="Caption Color")
                    sub_pos = gr.Dropdown(["Bottom", "Center", "Top"], value="Bottom", label="Screen Position")
                    sub_burn_btn = gr.Button("🔥 Step 2: Burn Subtitles onto Video", variant="primary")
                with gr.Accordion("⚙️ Subtitle Font & Line Length Settings", open=False):
                    with gr.Row():
                        sub_words = gr.Slider(0, 8, value=3, step=1, label="Words per Line (3 = Viral Reels style, 0 = Full Sentence)")
                        sub_size = gr.Slider(16, 40, value=22, step=1, label="Font Size")
                with gr.Row():
                    sub_vid_out = gr.Video(label="Final Subtitled Video")
                    sub_srt_file = gr.File(label="Download .SRT File")
                sub_msg = gr.Textbox(label="Subtitles Status", interactive=False)

        # Wire all callbacks cleanly
        colab_btn.click(drive_connect_colab_native, [], [colab_msg, banner, ugc_face_saved, ugc_script_dd, lv_script_dd, ugc_saved_voice, lv_saved_voice, mg_voice_saved, ugc_bgm_saved, lv_bgm_saved, mg_bgm_saved, mg_hub_imgs, mg_hub_vids])
        s2.click(drive_step2, code, [dmsg, banner, ugc_face_saved, ugc_script_dd, lv_script_dd, ugc_saved_voice, lv_saved_voice, mg_voice_saved, ugc_bgm_saved, lv_bgm_saved, mg_bgm_saved, mg_hub_imgs, mg_hub_vids])
        ref_hub_btn.click(refresh_all_hub_assets, None, [hub_msg, ugc_face_saved, ugc_script_dd, lv_script_dd, ugc_saved_voice, lv_saved_voice, mg_voice_saved, ugc_bgm_saved, lv_bgm_saved, mg_bgm_saved, mg_hub_imgs, mg_hub_vids])

        # 1. UGC Reels
        ugc_load_sc_btn.click(load_hub_script_to_ugc, ugc_script_dd, [ugc_script_box, ugc_vis_box, ugc_msg])
        ugc_bp_btn.click(generate_ugc_reel_blueprint, [ugc_topic, ugc_vibe, ugc_aud, ugc_hook, ugc_unres], [ugc_script_box, ugc_vis_box, ugc_msg])
        ugc_render_btn.click(render_ugc_reel, [ugc_script_box, ugc_vis_box, ugc_face_up, ugc_face_saved, ugc_face_str, ugc_model, ugc_voice, ugc_saved_voice, ugc_bgm_saved, ugc_bgm_up, ugc_bgm_vol, ugc_subs], [ugc_vid_out, ugc_gal_out, ugc_msg])

        # 2. Long Video Maker
        lv_load_sc_btn.click(load_hub_script_to_ugc, lv_script_dd, [lv_narr_box, lv_vis_box, lv_msg])
        lv_bp_btn.click(build_long_video_outline, [lv_topic, lv_chapters, lv_notes], [lv_narr_box, lv_vis_box, lv_msg])
        lv_render_btn.click(render_long_video, [lv_narr_box, lv_vis_box, lv_model, lv_aspect, lv_voice, lv_saved_voice, lv_bgm_saved, lv_bgm_up, lv_bgm_vol, lv_subs], [lv_vid_out, lv_gal_out, lv_msg])

        # 3. Shorts Clipper
        sc_btn.click(auto_clip_shorts, [sc_vid_in, sc_dur, sc_count, sc_crop, sc_subs], [sc_gal_out, sc_msg])

        # 4. Merger
        mg_btn.click(merge_media_timeline, [mg_up_files, mg_hub_vids, mg_hub_imgs, mg_voice_saved, mg_voice_up, mg_bgm_saved, mg_bgm_up, mg_bgm_vol, mg_aspect, mg_img_dur, mg_kb, mg_subs], [mg_vid_out, mg_msg])

        # 5. Subtitles
        sub_ext_btn.click(extract_subtitles_srt, [sub_vid_in, sub_words, sub_trans], [sub_srt_box, sub_srt_file, sub_msg])
        sub_burn_btn.click(burn_edited_subtitles, [sub_vid_in, sub_srt_box, sub_size, sub_color, sub_pos], [sub_vid_out, sub_srt_file, sub_msg])

    return demo

# ------------------------------------------------------------------ Smart Single-Fallback Tunnel (Same as Studio 00–03)
_ACTIVE_TUNNELS = []

def _show_new_tab_banner(url, label="Live Link"):
    print(f"\n====================================================", flush=True)
    print(f"🚀 STUDIO 04 LINK ({label}): {url}", flush=True)
    print(f"====================================================\n", flush=True)
    try:
        from IPython.display import display, HTML
        display(HTML(
            f'<div style="margin:12px 0;padding:16px;background:#111622;border:2px solid #f59e0b;border-radius:12px;font-family:sans-serif;">'
            f'<div style="color:#fbbf24;font-size:15px;font-weight:700;margin-bottom:6px;">🚀 AI Studio 04 Ready ({label}):</div>'
            f'<a href="{url}" target="_blank" rel="noopener" style="display:inline-block;padding:10px 18px;background:#f59e0b;color:#000000;font-weight:800;font-size:16px;border-radius:8px;text-decoration:none;">👉 Click Here to Open Studio 04</a>'
            f'<div style="margin-top:8px;color:#38bdf8;font-size:13px;word-break:break-all;">{url}</div>'
            f'</div>'
        ))
    except Exception:
        pass

def _read_proc_for_url(proc, pattern, timeout_sec=22):
    deadline = time.time() + timeout_sec
    buf = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        rlist, _, _ = select.select([proc.stdout], [], [], 0.3)
        if rlist:
            chunk = os.read(proc.stdout.fileno(), 4096).decode("utf-8", errors="ignore")
            if chunk:
                buf += chunk
                m = re.search(pattern, buf)
                if m:
                    return m.group(0)
    return None

def _start_single_fallback_tunnel(port=7860):
    # Priority 1: Cloudflare (sirf tab chalega jab Gradio share fail ho)
    try:
        cf_bin = shutil.which("cloudflared")
        if not cf_bin:
            cf_path = "/kaggle/working/cloudflared" if IS_KAGGLE else os.path.abspath("cloudflared")
            if not os.path.exists(cf_path) or os.path.getsize(cf_path) < 1000000:
                subprocess.run(["curl", "-sL", "-o", cf_path, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"], timeout=60, check=False)
            if os.path.exists(cf_path) and os.path.getsize(cf_path) > 1000000:
                os.chmod(cf_path, 0o755)
                cf_bin = cf_path
        if cf_bin:
            proc = subprocess.Popen([cf_bin, "tunnel", "--protocol", "http2", "--edge-ip-version", "4", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", timeout_sec=25)
            if url:
                _ACTIVE_TUNNELS.append(proc)
                _show_new_tab_banner(url, "Cloudflare Backup")
                return url
            proc.terminate()
    except Exception:
        pass

    # Priority 2: Pinggy (sirf tab chalega jab Gradio aur Cloudflare dono fail hon)
    try:
        proc = subprocess.Popen(["ssh", "-p", "443", "-o", "StrictHostKeyChecking=no", "-o", "ServerAliveInterval=30", "-R", f"0:127.0.0.1:{port}", "a.pinggy.io"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        url = _read_proc_for_url(proc, r"https://[a-zA-Z0-9-]+\.a\.free\.pinggy\.link", timeout_sec=20)
        if url:
            _ACTIVE_TUNNELS.append(proc)
            _show_new_tab_banner(url, "Pinggy Backup")
            return url
        proc.terminate()
    except Exception:
        pass
    return None

def launch_studio04(share=True, debug=False, port=7860):
    import inspect
    demo = build_ui()
    launch_params = inspect.signature(demo.launch).parameters
    extra_kw = {}
    if "theme" in launch_params:
        extra_kw["theme"] = _studio_theme()
    if "css" in launch_params:
        extra_kw["css"] = CSS
    res = None
    try:
        res = demo.launch(share=share, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **extra_kw)
    except Exception:
        res = demo.launch(share=False, debug=debug, server_name="0.0.0.0", server_port=port, prevent_thread_lock=True, **extra_kw)

    share_url = getattr(demo, "share_url", None) or (res[2] if isinstance(res, tuple) and len(res) >= 3 else None)
    if share_url and str(share_url).startswith("http"):
        _show_new_tab_banner(share_url, "Gradio Live")
    else:
        _start_single_fallback_tunnel(port=port)
    return res

if __name__ == "__main__":
    launch_studio04(share=True, debug=False, port=7860)

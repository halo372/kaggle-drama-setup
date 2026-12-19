"""AutoDrama Studio - Streamlit control panel for LTX-2.5 (video + audio in one pass).

Gemini (shot list)  ->  Kaggle GPU notebook (LTX-2.5 scenes, stitch, captions)  ->  video back in this dashboard.
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from PIL import Image
from pydantic import BaseModel

from notebook_template import build_notebook

st.set_page_config(page_title="AutoDrama Studio", page_icon="🎬", layout="wide")

POLL_SECONDS = 30
STALE_GRACE_SECONDS = 90   # ignore terminal statuses right after a push (they may belong to the previous version)
# These labels must match the engine's own tables in your LTX notebook.
RESOLUTIONS = ["384p (fastest)", "480p (recommended)", "704p (high quality, slow)", "1088p (very slow)"]
ASPECTS = ["16:9 Landscape", "9:16 Portrait", "1:1 Square", "4:3 Standard", "3:4 Portrait"]


# ---------------------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------------------
def secret(name: str, default: str = "") -> str:
    override = st.session_state.get("_secrets", {}).get(name)
    if override:
        return str(override).strip()
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return str(v).strip() if v else os.environ.get(name, default).strip()


# ---------------------------------------------------------------------------------------
# Gemini: story idea -> structured shot list
# ---------------------------------------------------------------------------------------
class DialogueLine(BaseModel):
    speaker: str
    line: str


class Scene(BaseModel):
    title: str
    visual_prompt: str
    camera: str
    duration_sec: int
    continues_from_previous: bool
    dialogue: list[DialogueLine]
    sound_cues: list[str]


class ShotList(BaseModel):
    episode_title: str
    character_description: str
    scenes: list[Scene]


SYSTEM_PROMPT = """You are a storyboard writer for an AI video model (LTX-2.5) that generates video AND synchronized audio
(speech, sound effects, ambience) from a text prompt. Break the story into a shot list. Rules:
- Every scene is ONE continuous shot. duration_sec must be one of 3, 5 or 8 (5 is the default; 8 only for a slow beat).
- visual_prompt: concrete, present tense, purely visual (setting, lighting, subject, action, expression). No quoted dialogue in it.
- camera: one short phrase (e.g. "slow push-in, eye level", "static wide shot").
- continues_from_previous: true if the shot continues seamlessly from the previous scene's last frame (same place, same moment);
  false for a hard cut / new location / time jump. The first scene is always false.
- dialogue: lines that can be SPOKEN within the scene's duration (about 2.5 words per second, at most 2 short lines); may be empty.
  Use consistent speaker names (first names).
- sound_cues: short ambient / sound-effect notes (e.g. "waves crashing", "distant foghorn"); may be empty.
- character_description: ONE sentence with the main character's fixed look (age, hair, clothing) AND voice
  (e.g. "a low, calm, slightly hoarse male voice"), prepended to every scene so the character stays consistent.
"""


def generate_shot_list(idea: str, n_scenes: int, genre: str, model: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=secret("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=model,
        contents=f"Genre/tone: {genre}\nNumber of scenes: {n_scenes}\n\nStory idea / episode outline:\n{idea}",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ShotList,
            temperature=0.8,
        ),
    )
    if getattr(resp, "parsed", None) is not None:
        data = resp.parsed.model_dump()
    else:
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", resp.text.strip(), flags=re.M).strip())
    for i, sc in enumerate(data["scenes"]):
        sc["duration_sec"] = min((2, 3, 5, 8, 10), key=lambda k: abs(k - int(sc.get("duration_sec") or 5)))
        if i == 0:
            sc["continues_from_previous"] = False
    return data


# ---------------------------------------------------------------------------------------
# Kaggle CLI wrappers
# ---------------------------------------------------------------------------------------
def kaggle_cmd() -> list[str]:
    exe_dir = Path(sys.executable).parent
    for name in ("kaggle", "kaggle.exe"):
        local = exe_dir / name
        if local.exists():
            return [str(local)]
    found = shutil.which("kaggle")
    if found:
        return [found]
    return [sys.executable, "-c", "from kaggle.cli import main; main()"]


def run_kaggle(args: list[str], timeout: int = 300) -> tuple[bool, str]:
    env = os.environ.copy()
    user = secret("KAGGLE_USERNAME")
    key = secret("KAGGLE_KEY")
    token = secret("KAGGLE_API_TOKEN")
    if not token and key.startswith("KGAT_"):
        token = key

    cfg_dir = Path(tempfile.mkdtemp(prefix="autodrama_kcfg_"))
    try:
        env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)
        if token:
            env["KAGGLE_API_TOKEN"] = token
            at = cfg_dir / "access_token"
            at.write_text(token, encoding="utf-8")
            try:
                os.chmod(at, 0o600)
            except OSError:
                pass
        if user and key:
            env["KAGGLE_USERNAME"] = user
            env["KAGGLE_KEY"] = key
            kj = cfg_dir / "kaggle.json"
            kj.write_text(json.dumps({"username": user, "key": key}), encoding="utf-8")
            try:
                os.chmod(kj, 0o600)
            except OSError:
                pass
        p = subprocess.run(kaggle_cmd() + args, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return False, str(e)
    finally:
        shutil.rmtree(cfg_dir, ignore_errors=True)


def parse_status(text: str) -> str:
    t = text.lower()
    m = re.search(r'status\s+["\']?(?:kernelworkerstatus\.)?([a-z_]+)', t)
    token = m.group(1) if m else t
    for key, name in (("complete", "COMPLETE"), ("error", "ERROR"), ("cancel", "CANCELED"),
                      ("running", "RUNNING"), ("queued", "QUEUED")):
        if key in token:
            return name
    return "UNKNOWN"


def push_kernel(notebook: dict, slug: str, enable_gpu: bool = True, dataset_sources: list[str] | None = None) -> tuple[bool, str]:
    d = Path(tempfile.mkdtemp(prefix="autodrama_"))
    try:
        meta = {
            "id": f"{secret('KAGGLE_USERNAME')}/{slug}",
            "title": slug,
            "code_file": "notebook.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": enable_gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": dataset_sources or [],
            "competition_sources": [], "kernel_sources": [], "model_sources": [],
        }
        if enable_gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "notebook.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        ok, out = run_kaggle(["kernels", "push", "-p", str(d)])
        return ok and ("successfully pushed" in out.lower() or "kernel version" in out.lower()), out.strip()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def build_smoke_notebook(run_id: str) -> dict:
    code = (
        "import json, pathlib, platform, sys\n"
        f"run_id = {run_id!r}\n"
        "work = pathlib.Path('/kaggle/working')\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "info = {'run_id': run_id, 'status': 'complete', 'duration_sec': 0, 'scenes': 0, "
        "'size_mb': 0, 'resolution': 'smoke-test', 'captions_burned': False, "
        "'python': platform.python_version(), 'exe': sys.executable}\n"
        "(work / 'result.json').write_text(json.dumps(info, indent=2))\n"
        "print('Smoke test OK:', info)\n"
    )
    return {
        "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                   "source": code.splitlines(keepends=True)}],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 4,
    }


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
def prep_reference(file) -> str:
    img = Image.open(file).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_dialogue(text: str) -> list[dict]:
    out = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        sp, ln = (raw.split(":", 1) + [""])[:2] if ":" in raw else ("Narrator", raw)
        out.append({"speaker": sp.strip() or "Narrator", "line": ln.strip()})
    return out


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "episode"


def fmt_elapsed(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h {sec % 3600 // 60}m" if sec >= 3600 else f"{sec // 60}m {sec % 60}s"


# ---------------------------------------------------------------------------------------
# Cross-device run state persistence
# ---------------------------------------------------------------------------------------
import json as _json
from pathlib import Path as _Path

_RUN_STATE_DIR = _Path(".autodrama_runs")
_RUN_STATE_DIR.mkdir(exist_ok=True)

def _run_state_path(ref: str) -> _Path:
    # Sanitize ref for filename
    safe = ref.replace("/", "_").replace(":", "_")
    return _RUN_STATE_DIR / f"{safe}.json"


def save_run_state(run: dict):
    """Persist run state to disk for cross-device sync."""
    if not run.get("ref"):
        return
    path = _run_state_path(run["ref"])
    # Only save serializable fields
    serializable = {
        "run_id": run.get("run_id"),
        "ref": run.get("ref"),
        "started": run.get("started"),
        "last_checked": run.get("last_checked", 0),
        "status": run.get("status", "…"),
        "done": run.get("done", False),
        "status_msg": run.get("status_msg"),
        "result": run.get("result"),
        "log": run.get("log"),
        "fetch_attempts": run.get("fetch_attempts", 0),
    }
    try:
        path.write_text(_json.dumps(serializable, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_run_state(ref: str) -> dict | None:
    """Load run state from disk."""
    path = _run_state_path(ref)
    if not path.exists():
        return None
    try:
        data = _json.loads(path.read_text(encoding="utf-8"))
        # Convert bytes back if needed (files are not persisted)
        return data
    except Exception:
        return None


def delete_run_state(ref: str):
    """Delete persisted run state."""
    path = _run_state_path(ref)
    if path.exists():
        path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------
# Polling
# ---------------------------------------------------------------------------------------
def set_active_run(run: dict):
    st.session_state["run"] = run
    st.query_params["ref"] = run["ref"]
    st.query_params["started"] = str(int(run["started"]))
    if run.get("run_id"):
        st.query_params["run_id"] = run["run_id"]
    elif "run_id" in st.query_params:
        del st.query_params["run_id"]
    save_run_state(run)


def clear_active_run():
    run = st.session_state.get("run")
    if run and run.get("ref"):
        delete_run_state(run["ref"])
    st.session_state.pop("run", None)
    for k in ("ref", "run_id", "started"):
        if k in st.query_params:
            del st.query_params[k]


def poll_once(run: dict):
    ok, out = run_kaggle(["kernels", "status", run["ref"]], timeout=60)
    run["last_checked"] = time.time()
    run["status"] = parse_status(out) if ok else "UNKNOWN"
    if not ok and out.strip():
        run["status_msg"] = out.strip()
    elapsed = time.time() - run["started"]
    if run["status"] not in ("COMPLETE", "ERROR", "CANCELED") or elapsed < STALE_GRACE_SECONDS:
        save_run_state(run)
        return

    d = Path(tempfile.mkdtemp(prefix="autodrama_out_"))
    try:
        ok_out, out_msg = run_kaggle(["kernels", "output", run["ref"], "-p", str(d)], timeout=900)
        result = None
        if (d / "result.json").exists():
            try:
                result = json.loads((d / "result.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        logs = list(d.glob("*.log"))
        if logs:
            run["log"] = logs[0].read_text(errors="ignore")[-8000:]
        elif not ok_out and out_msg.strip():
            run["log"] = out_msg.strip()[-8000:]

        fresh = result and (run.get("run_id") is None or result.get("run_id") == run["run_id"])
        if fresh:
            run["result"], run["done"] = result, True
            if result.get("status") == "complete":
                run["files"] = {n: (d / n).read_bytes() for n in ("final_episode.mp4", "captions.srt", "thumbnail.jpg", "scenes.json")
                                if (d / n).exists()}
            save_run_state(run)
            return
        run["fetch_attempts"] = run.get("fetch_attempts", 0) + 1
        if run["status"] != "COMPLETE" or run["fetch_attempts"] >= 3:
            run["done"] = True
            run["result"] = {"status": "error", "error": f"Kernel ended with status {run['status']} and no matching result.json."}
            save_run_state(run)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def render_monitor(run: dict):
    st.subheader("🚀 Run monitor")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kaggle status", run.get("status", "…"))
    c2.metric("Elapsed", fmt_elapsed(time.time() - run["started"]))
    c3.metric("Kernel", run["ref"])
    kaggle_url = f"https://www.kaggle.com/code/{run['ref']}"
    st.caption(f"Run ID `{run.get('run_id')}` · checked every {POLL_SECONDS}s · [Open kernel on Kaggle]({kaggle_url})")
    if run.get("status_msg") and run.get("status") == "UNKNOWN":
        st.warning(f"Status check note: {run['status_msg']}")

    res = run.get("result")
    if run.get("done") and res:
        if res.get("status") == "complete":
            if res.get("resolution") == "smoke-test":
                st.success(f"Kaggle smoke test passed (Python {res.get('python', '?')}). Push, execution, polling, and output download all work.")
            else:
                st.success(f"Episode ready · {res.get('duration_sec')}s · {res.get('scenes')} scenes · "
                           f"{res.get('resolution')} · {res.get('size_mb')} MB")
            files = run.get("files", {})
            if "final_episode.mp4" in files:
                st.video(files["final_episode.mp4"])
                cols = st.columns(4)
                cols[0].download_button("⬇ final_episode.mp4", files["final_episode.mp4"], "final_episode.mp4", "video/mp4")
                if "captions.srt" in files:
                    cols[1].download_button("⬇ captions.srt", files["captions.srt"], "captions.srt")
                if "thumbnail.jpg" in files:
                    cols[2].download_button("⬇ thumbnail.jpg", files["thumbnail.jpg"], "thumbnail.jpg", "image/jpeg")
                if "scenes.json" in files:
                    cols[3].download_button("⬇ scenes.json", files["scenes.json"], "scenes.json")
            elif res.get("resolution") != "smoke-test":
                st.warning("The run finished but the video file could not be downloaded. Open the notebook's Output tab on Kaggle.")
            if res.get("resolution") != "smoke-test" and not res.get("captions_burned"):
                st.caption("Captions were not burned into this video (none detected, or captions are off).")
        else:
            st.error(f"Run failed: {res.get('error', 'unknown error')}")
            if res.get("trace"):
                with st.expander("Traceback"):
                    st.code(res["trace"])
        if run.get("log"):
            with st.expander("Kaggle log (tail)"):
                st.code(run["log"])
        if st.button("Clear run"):
            clear_active_run()
            st.rerun()
    else:
        b1, b2 = st.columns(2)
        if b1.button("Check now"):
            run["last_checked"] = 0
            st.rerun(scope="fragment")
        if b2.button("Stop watching"):
            clear_active_run()
            st.rerun()
        st.info("Rendering on Kaggle. This monitor refreshes automatically every 30s without blocking the UI. "
                "(Stopping the watch does not stop the Kaggle run.)")


# =======================================================================================
# UI
# =======================================================================================
st.title("🎬 AutoDrama Studio")
st.caption("Story idea → Gemini shot list → LTX-2.5 on Kaggle (video + audio) → stitched episode back here")

monitor = st.container()
ss = st.session_state
ss.setdefault("ver", 0)
ss.setdefault("_secrets", {})

if "run" not in ss and "ref" in st.query_params:
    # NEW: Try to restore persisted run state from disk (cross-device sync)
    persisted = load_run_state(st.query_params["ref"])
    if persisted:
        ss["run"] = persisted
    else:
        try:
            started_val = float(st.query_params.get("started", time.time() - STALE_GRACE_SECONDS - 1))
        except Exception:
            started_val = time.time() - STALE_GRACE_SECONDS - 1
        ss["run"] = {
            "run_id": st.query_params.get("run_id") or None,
            "ref": st.query_params["ref"],
            "started": started_val,
            "last_checked": 0,
            "status": "…",
            "done": False,
    }

with st.sidebar:
    st.header("Settings")
    def _missing_secrets():
        m = []
        if not secret("GEMINI_API_KEY"):
            m.append("GEMINI_API_KEY")
        if not secret("KAGGLE_USERNAME"):
            m.append("KAGGLE_USERNAME")
        if not (secret("KAGGLE_KEY") or secret("KAGGLE_API_TOKEN")):
            m.append("KAGGLE_KEY")
        return m

    missing_init = _missing_secrets()
    with st.expander("API credentials (optional override)", expanded=bool(missing_init)):
        st.caption("Configured via Streamlit Secrets by default; enter values here to override for this session.")
        for key_name, is_pw in (("GEMINI_API_KEY", True), ("KAGGLE_USERNAME", False), ("KAGGLE_KEY", True)):
            val = st.text_input(key_name, value=ss["_secrets"].get(key_name, ""),
                                type="password" if is_pw else "default", key=f"ov_{key_name}")
            if val.strip():
                ss["_secrets"][key_name] = val.strip()
            else:
                ss["_secrets"].pop(key_name, None)
    missing = _missing_secrets()
    if missing:
        st.error("Missing secrets: " + ", ".join(missing))
    gemini_model = st.text_input("Gemini model", "gemini-2.5-flash")

    st.subheader("LTX-2.5 render")
    resolution = st.selectbox("Resolution", RESOLUTIONS, index=1, help="480p + 5 s is the sweet spot on a T4.")
    aspect = st.selectbox("Aspect ratio", ASPECTS, index=0,
                          help="Image-to-video clips follow the start image's own aspect ratio.")
    steps = st.slider("Denoising steps", 4, 8, 8)
    seed = st.number_input("Seed (-1 = random)", -1, 2**31 - 1, -1)
    style = st.text_input("Style suffix (added to every prompt)", "Cinematic, soft natural lighting, film grain.")
    hard_cut_start = st.radio("On a hard cut, start from", ["reference", "text"], format_func=lambda x: {
        "reference": "the character reference image", "text": "text only (new location)"}[x])

    st.subheader("Stitching")
    crossfade = st.slider("Crossfade between scenes (s)", 0.0, 1.0, 0.0, 0.1,
                          help="0 = straight cuts (best when scenes chain from the last frame).")
    fade = st.slider("Fade in / out of the episode (s)", 0.0, 2.0, 0.5, 0.1)
    loudnorm = st.checkbox("Match loudness across scenes", True)
    captions = st.checkbox("Burn captions (faster-whisper)", True)
    whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=2)

    st.subheader("Kaggle")
    slug = st.text_input("Kernel slug", "autodrama-ltx-runner")
    ds_raw = st.text_input(
        "Cached model datasets (required for GPU runs)",
        "",
        placeholder="user/ltx25-weights-1, user/ltx25-weights-2",
        help="Comma-separated Kaggle dataset slugs (or URLs) attached to /kaggle/input so Step 1 copies the 40 GB weights to local scratch. Without them the GPU run stops at Step 1 in about a second instead of downloading ~40 GB.",
    )
    dataset_sources = []
    for s in ds_raw.split(","):
        s = s.strip().rstrip("/")
        if "kaggle.com/datasets/" in s:
            s = s.split("kaggle.com/datasets/", 1)[1]
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2:
            dataset_sources.append(f"{parts[0]}/{parts[1]}")
    if st.button("Test Kaggle connection", disabled=not (secret("KAGGLE_USERNAME") and (secret("KAGGLE_KEY") or secret("KAGGLE_API_TOKEN")))):
        ok_k, out_k = run_kaggle(["kernels", "list", "--mine", "--page-size", "1"], timeout=30)
        if ok_k:
            st.success("Kaggle API connected.")
        else:
            st.error(f"Kaggle connection failed: {out_k.strip()}")
    with st.expander("Reattach to a run"):
        default_user = secret("KAGGLE_USERNAME") or "username"
        ref_in = st.text_input("user/kernel-slug", f"{default_user}/{slugify(slug)}")
        if st.button("Watch this kernel"):
            set_active_run({"run_id": None, "ref": ref_in.strip(), "started": time.time() - STALE_GRACE_SECONDS - 1,
                            "last_checked": 0, "status": "…", "done": False})
            st.rerun()

# ---- 0 · Pre-flight Checks (step-by-step verification) ----
with st.expander("0 · Pre-flight verification (test Secrets, Gemini, Kaggle & CPU smoke test)", expanded=False):
    c_s, c_g, c_k, c_m = st.columns(4)
    has_gem = bool(secret("GEMINI_API_KEY"))
    has_ku = bool(secret("KAGGLE_USERNAME"))
    has_kk = bool(secret("KAGGLE_KEY") or secret("KAGGLE_API_TOKEN"))
    tok_kind = "KGAT token" if (secret("KAGGLE_API_TOKEN") or secret("KAGGLE_KEY").startswith("KGAT_")) else "legacy key"
    c_s.metric("1. Secrets", "Ready" if (has_gem and has_ku and has_kk) else "Missing")
    c_s.caption(f"Gemini: {'ok' if has_gem else 'missing'} · Kaggle: {'ok (' + tok_kind + ')' if (has_ku and has_kk) else 'missing'}")

    if c_g.button("2. Test Gemini API", disabled=not has_gem):
        try:
            from google import genai
            client = genai.Client(api_key=secret("GEMINI_API_KEY"))
            r = client.models.generate_content(model=gemini_model, contents="Reply with OK")
            ss["pf_gemini"] = (True, f"Gemini OK ({gemini_model}): {(r.text or '').strip()[:40]}")
        except Exception as e:
            ss["pf_gemini"] = (False, f"Gemini failed: {e}")
    if "pf_gemini" in ss:
        (c_g.success if ss["pf_gemini"][0] else c_g.error)(ss["pf_gemini"][1])

    if c_k.button("3. Test Kaggle Auth", disabled=not (has_ku and has_kk)):
        ok_k, out_k = run_kaggle(["kernels", "list", "--mine", "--page-size", "1"], timeout=30)
        ss["pf_kaggle"] = (ok_k, "Kaggle auth OK" if ok_k else out_k.strip())
    if "pf_kaggle" in ss:
        (c_k.success if ss["pf_kaggle"][0] else c_k.error)(ss["pf_kaggle"][1])

    # NEW: Test CUDA availability
    if c_k.button("3b. Test CUDA Availability", disabled=not (has_ku and has_kk)):
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            gpu_count = torch.cuda.device_count() if cuda_ok else 0
            if cuda_ok:
                gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
                ss["pf_cuda"] = (True, f"CUDA available • {gpu_count} GPU(s): {', '.join(gpu_names)}")
            else:
                ss["pf_cuda"] = (False, "CUDA not available - GPU drivers not accessible in this environment")
        except ImportError:
            ss["pf_cuda"] = (False, "PyTorch not installed")
    if "pf_cuda" in ss:
        (c_k.success if ss["pf_cuda"][0] else c_k.error)(ss["pf_cuda"][1])

    smoke_disabled = not (has_ku and has_kk) or bool(ss.get("run") and not ss["run"].get("done"))
    if c_m.button("4. Run CPU Smoke Test", disabled=smoke_disabled,
                   help="Pushes a tiny CPU-only notebook to Kaggle to verify push, polling, and output download before GPU."):
        smoke_id = uuid.uuid4().hex[:10]
        smoke_slug = f"{slugify(slug)}-smoke-test"
        with st.spinner("Pushing CPU smoke-test notebook to Kaggle…"):
            ok_sm, out_sm = push_kernel(build_smoke_notebook(smoke_id), smoke_slug, enable_gpu=False)
        if ok_sm:
            set_active_run({"run_id": smoke_id, "ref": f"{secret('KAGGLE_USERNAME')}/{smoke_slug}",
                            "started": time.time(), "last_checked": 0, "status": "QUEUED", "done": False})
            st.rerun()
        else:
            c_m.error(f"Smoke test push failed: {out_sm}")

# ---- 1 · Story ----
st.header("1 · Story")
col_a, col_b = st.columns([3, 1])
idea = col_a.text_area("Story idea or episode outline", height=150,
                       placeholder="A lighthouse keeper discovers the light has been signalling someone for years…")
with col_b:
    n_scenes = st.slider("Scenes", 2, 12, 5)
    genre = st.text_input("Genre / tone", "Mystery drama, moody")

if st.button("✨ Generate shot list with Gemini", type="primary", disabled=not idea.strip() or not secret("GEMINI_API_KEY")):
    with st.spinner("Gemini is storyboarding…"):
        try:
            ss.shot = generate_shot_list(idea.strip(), n_scenes, genre, gemini_model)
            ss.ver += 1
        except Exception as e:
            st.error(f"Gemini request failed: {e}")

# ---- 2 · Character reference ----
st.header("2 · Character reference (optional)")
ref_file = st.file_uploader("Scene 1 starts from this image (image-to-video). Leave empty for text-to-video.",
                            type=["png", "jpg", "jpeg", "webp"])
if ref_file:
    st.image(ref_file, width=220)

# ---- 3 · Shot list ----
shot = ss.get("shot")
if shot:
    st.header("3 · Shot list (editable)")
    v = ss.ver
    shot["episode_title"] = st.text_input("Episode title", shot["episode_title"], key=f"{v}_title")
    shot["character_description"] = st.text_area("Character look + voice (prepended to every scene)",
                                                 shot["character_description"], key=f"{v}_char", height=70)
    for i, sc in enumerate(shot["scenes"]):
        with st.expander(f"Scene {i + 1}: {sc['title']} · {sc['duration_sec']}s", expanded=(i == 0)):
            l, r = st.columns(2)
            sc["visual_prompt"] = l.text_area("Visual prompt", sc["visual_prompt"], key=f"{v}_vp{i}", height=130)
            sc["camera"] = r.text_input("Camera", sc["camera"], key=f"{v}_cam{i}")
            sc["duration_sec"] = r.select_slider("Duration (s)", [2, 3, 5, 8, 10], sc["duration_sec"], key=f"{v}_dur{i}")
            sc["continues_from_previous"] = r.checkbox("Continue from previous scene's last frame",
                                                       sc["continues_from_previous"] and i > 0,
                                                       key=f"{v}_cont{i}", disabled=(i == 0))
            dtxt = "\n".join(f"{d['speaker']}: {d['line']}" for d in sc["dialogue"])
            sc["dialogue"] = parse_dialogue(l.text_area("Dialogue (one `Speaker: line` per row, spoken by LTX)", dtxt, key=f"{v}_dlg{i}"))
            cues = r.text_area("Sound cues (one per row)", "\n".join(sc["sound_cues"]), key=f"{v}_snd{i}")
            sc["sound_cues"] = [c.strip() for c in cues.splitlines() if c.strip()]
        words = sum(len(d["line"].split()) for d in sc["dialogue"])
        if words > 2.8 * sc["duration_sec"]:
            st.caption(f"⚠ Scene {i + 1}: {words} words may not fit in {sc['duration_sec']}s of speech.")

    with st.expander("Raw JSON (scenes.json)"):
        st.json(shot)

    # ---- 4 · Render ----
    st.header("4 · Render")
    problems = []
    if missing:
        problems.append("Add the missing secrets.")
    if not dataset_sources:
        problems.append("Attach the LTX-2.5 weights dataset under Kaggle → Cached model datasets. GPU runs stop at Step 1 without it instead of downloading ~40 GB.")
    if ss.get("run") and not ss["run"].get("done"):
        problems.append("A run is already in progress.")
    for p in problems:
        st.warning(p)

    def make_payload(run_id: str, with_image: bool) -> dict:
        return {
            "run_id": run_id,
            "character_image_b64": prep_reference(ref_file) if (ref_file and with_image) else "",
            "scenes": shot["scenes"],
            "config": {
                "resolution": resolution, "aspect": aspect, "steps": int(steps), "seed": int(seed),
                "character_description": shot["character_description"], "style": style,
                "hard_cut_start": hard_cut_start, "captions": captions, "whisper_model": whisper_model,
                "crossfade": float(crossfade), "fade": float(fade), "loudnorm": loudnorm,
            },
        }

    if st.button("🚀 Push to Kaggle and render", type="primary", disabled=bool(problems)):
        # NEW: Block GPU push if CUDA is not available locally
        try:
            import torch
            if not torch.cuda.is_available():
                st.error("⚠ CUDA not available - GPU drivers not accessible in this environment. "
                         "The model load will hang on Kaggle. Use the CPU smoke test first, "
                         "or ensure your local environment has CUDA drivers installed.")
                st.stop()
        except ImportError:
            pass  # torch not installed yet
        run_id = uuid.uuid4().hex[:10]
        try:
            nb = build_notebook(make_payload(run_id, True))
        except Exception as e:
            st.error(f"Could not build the notebook: {e}")
            st.stop()
        with st.spinner("Pushing notebook to Kaggle…"):
            ok, out = push_kernel(nb, slugify(slug), enable_gpu=True, dataset_sources=dataset_sources)
        if ok:
            set_active_run({"run_id": run_id, "ref": f"{secret('KAGGLE_USERNAME')}/{slugify(slug)}",
                            "started": time.time(), "last_checked": 0, "status": "QUEUED", "done": False})
            st.rerun()
        else:
            st.error("Kaggle push failed:")
            st.code(out)

    with st.expander("Download the generated notebook (debug)"):
        if st.checkbox("Prepare debug notebook for download"):
            st.download_button("notebook.ipynb", json.dumps(build_notebook(make_payload("debug", False))), file_name="notebook.ipynb")


# ---- Monitor (rendered into the container at the top) ----
@st.fragment(run_every=POLL_SECONDS)
def watch_run():
    r = st.session_state.get("run")
    if not r or r.get("done"):
        return
    if time.time() - r.get("last_checked", 0) >= POLL_SECONDS:
        with st.spinner("Checking Kaggle…"):
            poll_once(r)
    render_monitor(r)
    if r.get("done"):
        st.rerun()


run = ss.get("run")
if run:
    with monitor:
        if run.get("done"):
            render_monitor(run)
        else:
            watch_run()
        st.divider()

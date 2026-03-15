# backend/server_ipc.py
from __future__ import annotations

import os
import sys
import time
import threading
import multiprocessing as mp
import queue
import base64
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ------------------------------------------------------------
# ✅ Path hygiene (run from anywhere)
# ------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent          # squat/backend
ROOT_DIR = THIS_DIR.parent                         # squat
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from coach_worker import coach_main
except Exception:
    from .coach_worker import coach_main  # type: ignore

# ------------------------------------------------------------
# ✅ Config
# ------------------------------------------------------------
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8000"))

TTS_URL = os.getenv("TTS_URL", "http://127.0.0.1:8010").rstrip("/")
VIDEO_FPS = float(os.getenv("VIDEO_FPS", "30"))
STATE_STALE_SEC = float(os.getenv("STATE_STALE_SEC", "3.0"))
EVENT_BUFFER_MAX = int(os.getenv("EVENT_BUFFER_MAX", "800"))

CORS_ORIGINS_RAW = (os.getenv("BACKEND_CORS_ORIGINS") or "*").strip()
CORS_ORIGINS = [o.strip() for o in CORS_ORIGINS_RAW.split(",") if o.strip()] or ["*"]
ALLOW_CREDS = False if "*" in CORS_ORIGINS else True

# ------------------------------------------------------------
# ✅ Windows safe spawn
# ------------------------------------------------------------
mp.set_start_method("spawn", force=True)

# ------------------------------------------------------------
# ✅ IPC
# ------------------------------------------------------------
_frame_q: mp.Queue = mp.Queue(maxsize=2)
_state_q: mp.Queue = mp.Queue(maxsize=10)
_event_q: mp.Queue = mp.Queue(maxsize=400)
_cmd_q: mp.Queue = mp.Queue(maxsize=50)

_coach_proc: Optional[mp.Process] = None

_latest_state: Dict[str, Any] = {"phase": "BOOT", "ui": {}, "set_log": [], "coach_alive": False}
_latest_state_ts: float = 0.0
_latest_jpeg: Optional[bytes] = None
_latest_jpeg_ts: float = 0.0

# Lock guarding _latest_jpeg/_latest_jpeg_ts (written by IPC thread, read by request threads)
_frame_lock = threading.Lock()

# Tiny black placeholder JPEG (1x1). Used until the first real frame arrives.
_PLACEHOLDER_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////2wBDAf//////////////////////////////////////////////////////////////////////////////////////wAARCAABAAEDASIAAhEBAxEB/8QAFwABAQEBAAAAAAAAAAAAAAAAAAECBf/EABQBAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhADEAAAAf8A/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABBQJ//8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAwEBPwF//8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAgBAgEBPwF//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQAGPwJ//8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPyF//9k="
)
_PLACEHOLDER_JPEG = base64.b64decode(_PLACEHOLDER_JPEG_B64)

_events: Deque[dict] = deque(maxlen=EVENT_BUFFER_MAX)
_events_lock = threading.Lock()

def _now() -> float:
    return time.time()

def _put_nowait_drop_oldest(q: mp.Queue, item: Any) -> None:
    try:
        q.put_nowait(item)
        return
    except Exception:
        pass
    try:
        q.get_nowait()
    except Exception:
        pass
    try:
        q.put_nowait(item)
    except Exception:
        pass

def _drain_queue(q: mp.Queue, max_items: int) -> List[Any]:
    out: List[Any] = []
    for _ in range(max_items):
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            break
        except Exception:
            break
    return out

def _coach_alive() -> bool:
    return bool(_coach_proc is not None and _coach_proc.is_alive())

def _ensure_coach_started() -> None:
    global _coach_proc
    if _coach_proc is not None and _coach_proc.is_alive():
        return
    _coach_proc = mp.Process(
        target=coach_main,
        args=(_frame_q, _state_q, _event_q, _cmd_q),
        name="coach_worker",
        daemon=True,
    )
    _coach_proc.start()

def _restart_coach() -> bool:
    global _coach_proc
    try:
        if _coach_proc is not None and _coach_proc.is_alive():
            _put_nowait_drop_oldest(_cmd_q, {"cmd": "shutdown", "payload": {}})
            time.sleep(0.25)
            if _coach_proc.is_alive():
                _coach_proc.terminate()
            _coach_proc.join(timeout=1.0)
    except Exception:
        pass
    _coach_proc = None
    _ensure_coach_started()
    return _coach_alive()

def _consume_ipc_loop() -> None:
    global _latest_state, _latest_state_ts, _latest_jpeg, _latest_jpeg_ts
    while True:
        # state 최신값
        for item in _drain_queue(_state_q, 5):
            if isinstance(item, dict):
                _latest_state = item
                _latest_state_ts = _now()

        # frame 최신값
        for b in _drain_queue(_frame_q, 3):
            if isinstance(b, (bytes, bytearray)) and len(b) > 100:
                with _frame_lock:
                    _latest_jpeg = bytes(b)
                    _latest_jpeg_ts = _now()

        # events 버퍼링
        evs = _drain_queue(_event_q, 200)
        if evs:
            with _events_lock:
                for ev in evs:
                    if isinstance(ev, dict):
                        _events.appendleft(ev)

        time.sleep(0.01)

# ------------------------------------------------------------
# ✅ FastAPI
# ------------------------------------------------------------
app = FastAPI(title="Squat Backend IPC (Armored)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in CORS_ORIGINS else CORS_ORIGINS,
    allow_credentials=False if "*" in CORS_ORIGINS else ALLOW_CREDS,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ControlReq(BaseModel):
    cmd: str = Field(..., description="start_session/start/stop/next_set/toggle_debug/restart")
    payload: Dict[str, Any] = Field(default_factory=dict)

@app.on_event("startup")
def _startup() -> None:
    _ensure_coach_started()
    th = threading.Thread(target=_consume_ipc_loop, daemon=True)
    th.start()

@app.get("/health")
def health() -> Dict[str, Any]:
    with _frame_lock:
        ts = _latest_jpeg_ts
    return {
        "ok": True,
        "service": "backend_ipc",
        "host": BACKEND_HOST,
        "port": BACKEND_PORT,
        "coach_alive": _coach_alive(),
        "state_age_sec": None if _latest_state_ts == 0 else round(_now() - _latest_state_ts, 3),
        "frame_age_sec": None if ts == 0 else round(_now() - ts, 3),
    }

@app.get("/state")
def state() -> Dict[str, Any]:
    s = dict(_latest_state or {})
    s["coach_alive"] = _coach_alive()

    age = (_now() - _latest_state_ts) if _latest_state_ts else 999.0
    if age > STATE_STALE_SEC:
        s["phase"] = "DISCONNECTED"
        s["error"] = f"STATE_STALE_{age:.1f}s"

    # 디버깅용: 프론트에서 바로 확인 가능하게
    s.setdefault("debug", {})
    s["debug"]["state_age_sec"] = age
    with _frame_lock:
        ts = _latest_jpeg_ts
    s["debug"]["frame_age_sec"] = (_now() - ts) if ts else None
    return s

@app.get("/events")
def events(max_items: int = 200) -> Dict[str, Any]:
    max_items = max(1, min(int(max_items), 500))
    out: List[dict] = []
    with _events_lock:
        for _ in range(min(max_items, len(_events))):
            out.append(_events.popleft())
    return {"events": out, "ts": _now()}

@app.post("/control")
def control(req: ControlReq) -> Dict[str, Any]:
    cmd = (req.cmd or "").strip()
    payload = req.payload or {}
    if not cmd:
        raise HTTPException(status_code=400, detail="cmd required")

    if cmd == "restart":
        ok = _restart_coach()
        return {"ok": ok, "cmd": cmd}

    _put_nowait_drop_oldest(_cmd_q, {"cmd": cmd, "payload": payload})
    return {"ok": True, "cmd": cmd}

@app.get("/video")
def video() -> Response:
    boundary = b"--frame\r\n"
    frame_interval = 1.0 / max(1.0, VIDEO_FPS)

    def gen():
        last_sent_ts = 0.0
        while True:
            with _frame_lock:
                b = _latest_jpeg
            if not b:
                # Keep the MJPEG stream alive so the <img> element doesn't break.
                b = _PLACEHOLDER_JPEG
                time.sleep(0.08)

            now = _now()
            if now - last_sent_ts < frame_interval:
                time.sleep(0.005)
                continue
            last_sent_ts = now

            yield boundary
            yield b"Content-Type: image/jpeg\r\n\r\n"
            yield b
            yield b"\r\n"

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/tts")
def tts_proxy(
    text: str,
    voice: str = "ko-KR-Neural2-C",
    speaking_rate: float = 0.95,
    pitch: float = -1.0,
):
    url = f"{TTS_URL}/tts"
    try:
        r = requests.get(url, params={
            "text": text, "voice": voice, "speaking_rate": speaking_rate, "pitch": pitch
        }, timeout=3.0)
    except Exception:
        raise HTTPException(status_code=503, detail="TTS_SERVER_UNREACHABLE")

    if r.status_code == 200 and r.content:
        return Response(content=r.content, media_type=r.headers.get("content-type", "audio/mpeg"))

    detail = None
    try:
        detail = (r.json() or {}).get("detail")
    except Exception:
        detail = None
    raise HTTPException(status_code=r.status_code, detail=detail or f"TTS_HTTP_{r.status_code}")

# ------------------- Debug endpoints -------------------
@app.get("/debug/sys")
def debug_sys():
    return {
        "cwd": os.getcwd(),
        "python": sys.executable,
        "version": sys.version,
    }

@app.get("/debug/paths")
def debug_paths():
    return {
        "ROOT_DIR": str(ROOT_DIR),
        "THIS_DIR": str(THIS_DIR),
        "sys_path_head": sys.path[:10],
    }

@app.get("/debug/camera")
def debug_camera():
    return {
        "coach_alive": _coach_alive(),
        "state_age_sec": None if _latest_state_ts == 0 else (_now() - _latest_state_ts),
        "frame_age_sec": None if _latest_jpeg_ts == 0 else (_now() - _latest_jpeg_ts),
        "state_camera": (_latest_state.get("camera") if isinstance(_latest_state, dict) else None),
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server_ipc:app", host=BACKEND_HOST, port=BACKEND_PORT, reload=False)

# backend/coach_worker.py
from __future__ import annotations

import os
import sys
import time
import queue
import traceback
import logging
import multiprocessing as mp
from pathlib import Path
from typing import Any, Dict, Optional

# ------------------------------------------------------------
# ✅ Path hygiene
# ------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from run_app import Config, load_config_from_json, SquatCoachApp
except Exception:
    from .run_app import Config, load_config_from_json, SquatCoachApp  # type: ignore

# firestore_client는 루트에 있음
try:
    from firestore_client import write_workout_meta, write_workout_event  # type: ignore
    _firestore_import_ok = True
except Exception:
    # writer 서비스가 없거나(또는 root import 불가) 해도 worker는 계속 돌아가야 함
    write_workout_meta = None  # type: ignore
    write_workout_event = None  # type: ignore
    _firestore_import_ok = False
    def write_workout_meta(user_id: str, workout_id: str, meta: Dict[str, Any]) -> bool:  # type: ignore
        return False

def _put_nowait_drop_oldest(q: mp.Queue, item: dict) -> None:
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

def coach_main(frame_q: mp.Queue, state_q: mp.Queue, event_q: mp.Queue, cmd_q: mp.Queue) -> None:
    logging.basicConfig(level=os.getenv("LOGLEVEL", "INFO"))
    log = logging.getLogger("coach_worker")

    def push_event(ev_type: str, text: str = "", meta: Optional[Dict[str, Any]] = None) -> None:
        nonlocal firestore_last_ok, firestore_last_error

        pkt = {
            "type": ev_type,
            "text": text,
            "meta": (meta or {}),
            "ts": time.time(),
        }
        _put_nowait_drop_oldest(event_q, pkt)

        # Optional Firestore logging: default is TTS-only (and errors/diagnostics)
        if not firestore_enabled or not firestore_log_events or not _firestore_import_ok:
            return
        if not session_user_id or not session_workout_id:
            return

        # reduce write volume by default
        if firestore_log_tts_only:
            if ev_type not in ("tts", "error", "warn", "diag"):
                return

        try:
            if write_workout_event is None:
                return
            ok = write_workout_event(session_user_id, session_workout_id, {
                "type": ev_type,
                "text": text,
                "meta": (meta or {}),
                "ts": pkt["ts"],
            })
            firestore_last_ok = bool(ok)
            if not ok:
                firestore_last_error = "write_workout_event_failed"
        except Exception as e:
            firestore_last_ok = False
            firestore_last_error = str(e)

    # Config load
    cfg = Config()
    cfg_path = os.getenv("SQUAT_CONFIG_JSON", "").strip()
    try:
        cfg = load_config_from_json(cfg, cfg_path) if cfg_path else cfg
    except Exception:
        push_event("warn", "config_load_failed", {"path": cfg_path})
        log.exception("config load failed")

    # headless 강제(서버에서 cv2.imshow로 멈추는 것 방지)
    try:
        cfg.media.headless = True
    except Exception:
        pass

    firestore_enabled = (os.getenv("FIRESTORE_ENABLED", "1").strip() != "0")

    # Firestore event logging (best-effort; never blocks the main loop)
    firestore_log_events = (os.getenv("FIRESTORE_LOG_EVENTS", "1").strip() != "0")
    firestore_log_tts_only = (os.getenv("FIRESTORE_LOG_TTS_ONLY", "1").strip() != "0")
    firestore_last_ok: Optional[bool] = None
    firestore_last_error: Optional[str] = None


    session_user_id: Optional[str] = None
    session_workout_id: Optional[str] = None

    stop_flag = False

    def handle_cmds(app: SquatCoachApp) -> None:
        nonlocal session_user_id, session_workout_id, stop_flag

        for _ in range(50):
            try:
                pkt = cmd_q.get_nowait()
            except queue.Empty:
                return
            except Exception:
                return

            if not isinstance(pkt, dict):
                continue

            cmd = str(pkt.get("cmd") or "").strip()
            payload = pkt.get("payload") or {}

            if cmd == "shutdown":
                stop_flag = True
                push_event("phase", "SHUTDOWN", {})
                return

            if cmd == "toggle_debug":
                try:
                    app.debug_mode = not bool(getattr(app, "debug_mode", False))
                    push_event("debug", "toggle_debug", {"debug_mode": bool(app.debug_mode)})
                except Exception:
                    push_event("error", "toggle_debug_failed", {})
                continue

            if cmd in ("start", "next_set"):
                ok = False
                try:
                    ok = bool(app.api_start_set())
                except Exception:
                    ok = False
                push_event("cmd", cmd, {"ok": ok})
                continue

            if cmd == "stop":
                # stop = worker 종료 (서버에서 /control restart로 다시 띄울 수 있음)
                stop_flag = True
                push_event("cmd", "stop", {"ok": True})
                return

            if cmd == "start_session":
                session_user_id = str(payload.get("user_id") or "").strip() or None
                session_workout_id = str(payload.get("workout_id") or "").strip() or None
                meta = payload.get("meta") or {}

                push_event("session", "start_session", {
                    "user_id": session_user_id,
                    "workout_id": session_workout_id,
                    "firestore_enabled": firestore_enabled,
                    "firestore_import_ok": _firestore_import_ok,
                })

                if firestore_enabled and _firestore_import_ok and (write_workout_meta is not None) and session_user_id and session_workout_id:
                    ok = write_workout_meta(session_user_id, session_workout_id, meta)
                    push_event("diag", "firestore_workout_meta", {"ok": ok})
                continue

            push_event("cmd", "unknown", {"cmd": cmd})

    # Main
    try:
        app = SquatCoachApp(cfg)
        push_event("info", "coach_ready", {})
    except Exception:
        push_event("error", "coach_init_failed", {"trace": traceback.format_exc()})
        return

    def on_tick(a: SquatCoachApp) -> None:
        handle_cmds(a)

        # state
        try:
            snap = a.get_state_snapshot()
        except Exception:
            snap = {"phase": "ERROR", "error": "STATE_SNAPSHOT_FAILED"}
        snap["coach_alive"] = True
        # diagnostics: Firestore writer 상태는 state에 항상 포함
        try:
            snap.setdefault("debug", {})
            snap["debug"]["firestore_enabled"] = firestore_enabled
            snap["debug"]["firestore_log_events"] = firestore_log_events
            snap["debug"]["firestore_log_tts_only"] = firestore_log_tts_only
            snap["debug"]["firestore_last_ok"] = firestore_last_ok
            snap["debug"]["firestore_last_error"] = firestore_last_error
        except Exception:
            pass

        _put_nowait_drop_oldest(state_q, snap)

        # frame
        try:
            b = a.get_latest_jpeg()
            if b and len(b) > 100:
                _put_nowait_drop_oldest(frame_q, {"jpeg": b, "ts": time.time()} if False else b)  # keep bytes
        except Exception:
            pass

        # events
        try:
            evs = a.drain_events(max_items=200)
            for ev in evs:
                if isinstance(ev, dict):
                    _put_nowait_drop_oldest(event_q, ev)
        except Exception:
            pass

    def should_stop() -> bool:
        return stop_flag

    try:
        a0 = {"phase": "BOOT", "coach_alive": True, "ui": {}, "set_log": []}
        _put_nowait_drop_oldest(state_q, a0)
        a0 = {"type": "info", "text": "worker_boot", "meta": {}, "ts": time.time()}
        _put_nowait_drop_oldest(event_q, a0)

        app.run(on_tick=on_tick, should_stop=should_stop)
    except KeyboardInterrupt:
        pass
    except Exception:
        push_event("error", "coach_crash", {"trace": traceback.format_exc()})
        log.exception("coach crashed")

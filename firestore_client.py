# firestore_client.py (root)
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

# Writer service URL (separate process / separate venv)
FIRESTORE_URL = (os.getenv("FIRESTORE_WRITER_URL", "http://127.0.0.1:8765").strip().rstrip("/"))
FIRESTORE_TOKEN = (os.getenv("FIRESTORE_WRITER_TOKEN") or "").strip() or None

# Timeouts are intentionally short: backend must never hang because Firestore is slow/down.
DEFAULT_TIMEOUT_SEC = float(os.getenv("FIRESTORE_HTTP_TIMEOUT", "0.8"))

def _headers() -> Dict[str, str]:
    return {"X-Token": FIRESTORE_TOKEN} if FIRESTORE_TOKEN else {}

def _post(path: str, payload: Dict[str, Any], timeout: float = DEFAULT_TIMEOUT_SEC) -> Tuple[bool, Optional[str]]:
    url = f"{FIRESTORE_URL}{path}"
    try:
        r = requests.post(url, json=payload, headers=_headers(), timeout=timeout)
        if r.status_code == 200:
            return True, None
        return False, f"HTTP_{r.status_code}:{(r.text or '').strip()[:200]}"
    except Exception as e:
        return False, str(e)

def health(timeout: float = 0.6) -> Dict[str, Any]:
    """Best-effort health check. Never raises."""
    try:
        r = requests.get(f"{FIRESTORE_URL}/health", headers=_headers(), timeout=timeout)
        if r.status_code == 200:
            return dict(r.json() or {})
        return {"ok": False, "status_code": r.status_code, "detail": (r.text or "")[:200]}
    except Exception as e:
        return {"ok": False, "detail": str(e)}

def write_workout_meta(user_id: str, workout_id: str, meta: Dict[str, Any]) -> bool:
    """Write/merge workout meta. Best-effort with short retries."""
    payload = {"type": "workout_meta", "user_id": user_id, "workout_id": workout_id, "meta": (meta or {})}

    # 짧은 재시도(로컬 서비스 부팅 타이밍 대응)
    last_err: Optional[str] = None
    for attempt in range(3):
        ok, err = _post("/write", payload, timeout=DEFAULT_TIMEOUT_SEC)
        if ok:
            return True
        last_err = err
        time.sleep(0.12 * (attempt + 1))
    return False

def write_workout_event(user_id: str, workout_id: str, event: Dict[str, Any]) -> bool:
    """Write a single event into workouts/{workout_id}/events."""
    payload = {"type": "workout_event", "user_id": user_id, "workout_id": workout_id, "event": (event or {})}
    ok, _ = _post("/write", payload, timeout=DEFAULT_TIMEOUT_SEC)
    return ok

def write_workout_events(user_id: str, workout_id: str, events: List[Dict[str, Any]]) -> bool:
    """Batch write events (best-effort)."""
    payload = {"type": "workout_events", "user_id": user_id, "workout_id": workout_id, "events": (events or [])}
    ok, _ = _post("/write", payload, timeout=min(1.2, DEFAULT_TIMEOUT_SEC + 0.4))
    return ok

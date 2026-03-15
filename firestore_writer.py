# firestore_writer.py (root)
from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field

app = FastAPI(title="Firestore Writer (Armored)")

FIRESTORE_WRITER_TOKEN = (os.getenv("FIRESTORE_WRITER_TOKEN") or "").strip() or None

_db = None
_init_error: Optional[str] = None


def _init_firestore() -> None:
    """Lazy init: writer may start before credentials are ready."""
    global _db, _init_error
    if _db is not None or _init_error is not None:
        return

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore  # noqa: F401

        cred_path = (os.getenv("FIREBASE_CRED_JSON") or "").strip()

        if firebase_admin._apps:
            pass
        else:
            if cred_path:
                cred = credentials.Certificate(cred_path)
                firebase_admin.initialize_app(cred)
            else:
                # ADC 사용 (GCP 환경 변수/메타데이터 등)
                firebase_admin.initialize_app()

        from firebase_admin import firestore as fs
        _db = fs.client()
    except Exception as e:
        _db = None
        _init_error = str(e)


class WriteReq(BaseModel):
    """Single endpoint that supports multiple write intents."""
    type: str = Field(..., description="workout_meta | workout_event | workout_events")
    user_id: str
    workout_id: str

    # meta write
    meta: Dict[str, Any] = Field(default_factory=dict)

    # single event write
    event: Dict[str, Any] = Field(default_factory=dict)

    # batch event write
    events: List[Dict[str, Any]] = Field(default_factory=list)


@app.get("/health")
def health() -> Dict[str, Any]:
    _init_firestore()
    return {"ok": True, "firestore_ready": _db is not None, "init_error": _init_error}


def _auth(x_token: Optional[str]) -> None:
    if FIRESTORE_WRITER_TOKEN:
        if (x_token or "").strip() != FIRESTORE_WRITER_TOKEN:
            raise HTTPException(status_code=401, detail="UNAUTHORIZED")


@app.post("/write")
def write(req: WriteReq, x_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _auth(x_token)

    _init_firestore()
    if _db is None:
        raise HTTPException(status_code=503, detail=f"FIRESTORE_NOT_READY: {_init_error or 'unknown'}")

    from firebase_admin import firestore

    # Base refs
    user_ref = _db.collection("users").document(req.user_id)
    workout_ref = user_ref.collection("workouts").document(req.workout_id)

    if req.type == "workout_meta":
        meta = dict(req.meta or {})
        meta.setdefault("startedAt", firestore.SERVER_TIMESTAMP)
        workout_ref.set({"meta": meta}, merge=True)
        return {"ok": True, "written": 1, "type": req.type}

    if req.type == "workout_event":
        ev = dict(req.event or {})
        ev.setdefault("createdAt", firestore.SERVER_TIMESTAMP)

        # stable doc id if provided; otherwise generate
        ev_id = str(ev.get("id") or ev.get("event_id") or uuid.uuid4().hex)
        ev["event_id"] = ev_id

        workout_ref.collection("events").document(ev_id).set(ev, merge=True)
        return {"ok": True, "written": 1, "type": req.type, "event_id": ev_id}

    if req.type == "workout_events":
        evs = list(req.events or [])
        if not evs:
            return {"ok": True, "written": 0, "type": req.type}

        batch = _db.batch()
        written = 0
        for ev in evs:
            evd = dict(ev or {})
            evd.setdefault("createdAt", firestore.SERVER_TIMESTAMP)
            ev_id = str(evd.get("id") or evd.get("event_id") or uuid.uuid4().hex)
            evd["event_id"] = ev_id
            ref = workout_ref.collection("events").document(ev_id)
            batch.set(ref, evd, merge=True)
            written += 1

        batch.commit()
        return {"ok": True, "written": written, "type": req.type}

    raise HTTPException(status_code=400, detail="invalid type")

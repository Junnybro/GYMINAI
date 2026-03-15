from __future__ import annotations

import hashlib
import logging
import os
import time
from logging.handlers import RotatingFileHandler
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

# Google TTS
from google.cloud import texttospeech


# =========================================================
# Config (env)
# =========================================================
APP_NAME = "tts_server"
HOST = os.getenv("TTS_HOST", "127.0.0.1")
PORT = int(os.getenv("TTS_PORT", "8010"))

# CORS: "http://localhost:8501,http://127.0.0.1:8501" or "*"
CORS_ORIGINS_RAW = (os.getenv("TTS_CORS_ORIGINS") or "*").strip()
CORS_ORIGINS = [o.strip() for o in CORS_ORIGINS_RAW.split(",") if o.strip()] or ["*"]
ALLOW_CREDS = False if "*" in CORS_ORIGINS else True  # star 있으면 creds는 무조건 False

DEFAULT_VOICE = os.getenv("TTS_DEFAULT_VOICE", "ko-KR-Neural2-C")
DEFAULT_RATE = float(os.getenv("TTS_DEFAULT_RATE", "0.95"))
DEFAULT_PITCH = float(os.getenv("TTS_DEFAULT_PITCH", "-1.0"))

# Synthesis guardrails
MAX_TEXT_LEN = int(os.getenv("TTS_MAX_TEXT_LEN", "300"))
MIN_AUDIO_BYTES = int(os.getenv("TTS_MIN_AUDIO_BYTES", "100"))

# Cache
CACHE_MAX = int(os.getenv("TTS_CACHE_MAX", "400"))

# Cooldown / backoff
FAIL_BASE_COOLDOWN_SEC = float(os.getenv("TTS_FAIL_BASE_COOLDOWN_SEC", "2.0"))
FAIL_COOLDOWN_MAX_SEC = float(os.getenv("TTS_FAIL_COOLDOWN_MAX_SEC", "15.0"))


# =========================================================
# Logging
# =========================================================
def setup_logger() -> logging.Logger:
    logger = logging.getLogger(APP_NAME)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s %(levelname)s [tts_server] %(message)s")

    # console
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    # file (rotating)
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_server.log")
    fh = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


logger = setup_logger()


# =========================================================
# FastAPI
# =========================================================
app = FastAPI(title="TTS Server (Google Cloud)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if "*" in CORS_ORIGINS else CORS_ORIGINS,
    allow_credentials=False if "*" in CORS_ORIGINS else ALLOW_CREDS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# Runtime state
# =========================================================
_client: Optional[texttospeech.TextToSpeechClient] = None
_cache: Dict[str, bytes] = {}

_fail_streak = 0
_fail_until_ts = 0.0


def _now() -> float:
    return time.time()


def _cooldown_left() -> float:
    left = _fail_until_ts - _now()
    return left if left > 0 else 0.0


def _cache_get(key: str) -> Optional[bytes]:
    return _cache.get(key)


def _cache_put(key: str, audio: bytes) -> None:
    if key in _cache:
        _cache[key] = audio
        return
    if len(_cache) >= CACHE_MAX:
        # naive FIFO eviction
        first_key = next(iter(_cache.keys()))
        _cache.pop(first_key, None)
    _cache[key] = audio


def _make_cache_key(text: str, voice: str, rate: float, pitch: float) -> str:
    raw = f"{voice}|{rate:.3f}|{pitch:.3f}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_client() -> texttospeech.TextToSpeechClient:
    global _client
    if _client is None:
        _client = texttospeech.TextToSpeechClient()
        logger.info("Google TTS client initialized")
    return _client


def _mark_failure(reason: str) -> None:
    global _fail_streak, _fail_until_ts
    _fail_streak += 1

    cooldown = FAIL_BASE_COOLDOWN_SEC * _fail_streak
    if cooldown > FAIL_COOLDOWN_MAX_SEC:
        cooldown = FAIL_COOLDOWN_MAX_SEC

    _fail_until_ts = _now() + cooldown
    logger.warning("TTS failure (%s). fail_streak=%s cooldown=%.1fs", reason, _fail_streak, cooldown)


def _mark_success() -> None:
    global _fail_streak, _fail_until_ts
    if _fail_streak > 0:
        logger.info("TTS recovered. fail_streak %s -> 0", _fail_streak)
    _fail_streak = 0
    _fail_until_ts = 0.0


# =========================================================
# Routes
# =========================================================
@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": APP_NAME,
        "host": HOST,
        "port": PORT,
        "cors_origins": ["*"] if "*" in CORS_ORIGINS else CORS_ORIGINS,
        "cache_size": len(_cache),
        "cooldown_left_sec": round(_cooldown_left(), 3),
        "fail_streak": _fail_streak,
        "ts": _now(),
    }


@app.get("/tts")
def tts(
    text: str,
    voice: str = DEFAULT_VOICE,
    speaking_rate: float = DEFAULT_RATE,
    pitch: float = DEFAULT_PITCH,
):
    """
    Returns MP3 bytes.

    Error codes:
      - 429: TTS_COOLDOWN
      - 503: TTS_UNAVAILABLE / TTS_EMPTY_AUDIO / TTS_ADC_MISSING
      - 400: validation errors
    """
    global _fail_until_ts

    # Cooldown gate
    left = _cooldown_left()
    if left > 0:
        # Frontend/back-end can interpret this cleanly
        raise HTTPException(status_code=429, detail="TTS_COOLDOWN")

    # Validate
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(status_code=400, detail=f"text too long (max {MAX_TEXT_LEN})")

    is_ssml = text.lstrip().lower().startswith("<speak")

    voice = (voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE

    try:
        speaking_rate = float(speaking_rate)
        pitch = float(pitch)
    except Exception:
        raise HTTPException(status_code=400, detail="invalid speaking_rate/pitch")

    # Cache
    key = _make_cache_key(text, voice, speaking_rate, pitch)
    cached = _cache_get(key)
    if cached is not None:
        return Response(content=cached, media_type="audio/mpeg")

    # Synthesize
    try:
        client = get_client()

        if is_ssml:
            synthesis_input = texttospeech.SynthesisInput(ssml=text)
        else:
            synthesis_input = texttospeech.SynthesisInput(text=text)
        voice_params = texttospeech.VoiceSelectionParams(language_code="ko-KR", name=voice)
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3,
            speaking_rate=speaking_rate,
            pitch=pitch,
        )

        resp = client.synthesize_speech(
            input=synthesis_input,
            voice=voice_params,
            audio_config=audio_config,
        )
        audio = resp.audio_content or b""

    except Exception as e:
        # ADC missing or permissions often show up as DefaultCredentialsError
        msg = str(e)
        logger.exception("TTS synth exception: %s", msg)

        if "DefaultCredentialsError" in msg or "Could not automatically determine credentials" in msg:
            _mark_failure("ADC_MISSING")
            raise HTTPException(status_code=503, detail="TTS_ADC_MISSING")

        _mark_failure("UNAVAILABLE")
        raise HTTPException(status_code=503, detail="TTS_UNAVAILABLE")

    if len(audio) < MIN_AUDIO_BYTES:
        logger.warning("TTS returned too-small audio (%s bytes)", len(audio))
        _mark_failure("EMPTY_AUDIO")
        raise HTTPException(status_code=503, detail="TTS_EMPTY_AUDIO")

    _cache_put(key, audio)
    _mark_success()
    return Response(content=audio, media_type="audio/mpeg")

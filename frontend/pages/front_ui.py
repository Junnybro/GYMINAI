# project/frontend/pages/front_ui.py
from __future__ import annotations

import json
import base64
import os
import uuid
import time
from urllib.parse import quote
from typing import Any, Dict, List, Optional

import requests
import streamlit as st
import streamlit.components.v1 as components
from streamlit_autorefresh import st_autorefresh


# =========================================================
# ✅ Page Config
# =========================================================
st.set_page_config(page_title="운동 자세 분석", layout="wide")


# =========================================================
# ✅ Global CSS + TTS Queue JS

components.html(
    """
<script>
(function () {
  const w = window.parent || window;
  if (w.__ttsPlayer) return;
  w.__ttsQueue = [];
  w.__ttsPlaying = false;

  w.__playNextTTS = function() {
    if (w.__ttsQueue.length === 0) {
      w.__ttsPlaying = false;
      return;
    }
    w.__ttsPlaying = true;
    const url = w.__ttsQueue.shift();
    const audio = new Audio(url);
    audio.onended = () => w.__playNextTTS();
    audio.onerror = () => w.__playNextTTS();
    audio.play().catch(() => w.__playNextTTS());
  };

  w.enqueueTTS = function(url) {
    w.__ttsQueue.push(url);
    if (!w.__ttsPlaying) w.__playNextTTS();
  };

  w.enqueueTTSBase64 = function(b64, mime) {
    try {
      const byteChars = atob(b64);
      const byteNumbers = new Array(byteChars.length);
      for (let i = 0; i < byteChars.length; i++) {
        byteNumbers[i] = byteChars.charCodeAt(i);
      }
      const byteArray = new Uint8Array(byteNumbers);
      const blob = new Blob([byteArray], { type: mime || "audio/ogg; codecs=opus" });
      const url = URL.createObjectURL(blob);
      w.enqueueTTS(url);
      setTimeout(() => URL.revokeObjectURL(url), 60000);
    } catch (e) {}
  };

  w.speakText = function(text, lang) {
    try {
      const utter = new SpeechSynthesisUtterance(text);
      if (lang) utter.lang = lang;
      w.speechSynthesis.speak(utter);
    } catch (e) {}
  };

  w.__ttsPlayer = true;
})();
</script>
""",
    height=0,
)

st.markdown(
    """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

/* 1. Global Reset & Typography */
html, body, [class*="css"] {
    font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, Roboto, sans-serif;
}

/* 2. Layout & Container */
.block-container {
    max-width: 100% !important;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* 3. Title Styling (Gradient) */
h1 {
    text-align: center;
    font-size: 3.5rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #00C6FF 0%, #0072FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
    letter-spacing: -1px;
}

/* 4. Metric Cards (Glassmorphism) */
/* 4. Metric Cards (Glassmorphism + High Contrast) */
[data-testid="stMetric"] {
    background: rgba(10, 10, 15, 0.85); /* Dark background to ensure white text is visible */
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 12px;
    padding: 15px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 15px rgba(0,0,0,0.4);
    border-color: rgba(0, 198, 255, 0.5); /* Blue glow on hover */
}

[data-testid="stMetricLabel"] {
    font-size: 0.9rem !important;
    color: #cccccc !important;
    font-weight: 500;
}

[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
}

/* 5. Video Stage (Mobile Frame + Glow) */
.videoStage {
    width: 100%;
    max-width: 450px;
    aspect-ratio: 9 / 16;
    background: #000;
    margin: 20px auto;
    border-radius: 20px;
    overflow: hidden;
    box-shadow: 0 0 20px rgba(0, 114, 255, 0.2); /* Blue Glow */
    border: 4px solid #1e1e1e;
}

/* 6. MJPEG Image */
.videoStage img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}

/* 7. Hide Streamlit Branding elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
/* header {visibility: hidden;}  <-- Removed to show Sidebar Toggle */

</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# ✅ Backend API Base (환경변수 우선)
# =========================================================
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")


# =========================================================
# ✅ API helpers
# =========================================================
def api_get_state() -> Dict[str, Any]:
    try:
        r = requests.get(f"{API_BASE}/state", timeout=1.5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"phase": "DISCONNECTED", "error": str(e)}


def api_get_events(max_items: int = 200) -> List[Dict[str, Any]]:
    try:
        r = requests.get(f"{API_BASE}/events", params={"max_items": max_items}, timeout=1.5)
        r.raise_for_status()
        return (r.json() or {}).get("events", [])
    except Exception:
        return []


def api_control(cmd: str, payload: Optional[Dict[str, Any]] = None) -> bool:
    try:
        body = {"cmd": cmd, "payload": (payload or {})}
        r = requests.post(f"{API_BASE}/control", json=body, timeout=1.5)
        r.raise_for_status()
        return True
    except Exception:
        return False


def fetch_tts_audio_bytes(
    text: str,
    voice: str = "ko-KR-Neural2-C",
    rate: float = 0.95,
    pitch: float = -1.0,
    timeout_s: float = 3.0,
) -> Optional[bytes]:
    """
    /tts를 '오디오 URL 재생'이 아니라 'bytes로 받아서' 상태코드/detail을 해석 가능하게 함.
    server_ipc.py가 프록시 detail을 그대로 전달하도록 미세정리된 상태를 전제로 함.
    """
    try:
        r = requests.get(
            f"{API_BASE}/tts",
            params={"text": text, "voice": voice, "speaking_rate": rate, "pitch": pitch},
            timeout=timeout_s,
        )
    except Exception:
        st.session_state.tts_backend_ok = False
        st.session_state.tts_status = "UNREACHABLE"
        st.session_state.tts_status_detail = "TTS_SERVER_UNREACHABLE"
        st.session_state.tts_last_error = "ERROR"
        st.session_state.tts_fail_streak += 1
        return None

    detail = ""
    try:
        j = r.json()
        detail = str(j.get("detail") or "")
    except Exception:
        detail = ""

    if r.status_code == 200 and r.content and len(r.content) > 100:
        st.session_state.tts_backend_ok = True
        st.session_state.tts_status = "OK"
        st.session_state.tts_status_detail = ""
        st.session_state.tts_last_error = None
        st.session_state.tts_fail_streak = 0
        return r.content

    # 실패 처리
    st.session_state.tts_backend_ok = False
    st.session_state.tts_fail_streak += 1
    st.session_state.tts_status_detail = detail or f"HTTP_{r.status_code}"

    if r.status_code == 429:
        st.session_state.tts_status = "COOLDOWN"
        st.session_state.tts_last_error = "COOLDOWN"
        return None

    # 503 계열
    if "ADC" in (detail or ""):
        st.session_state.tts_status = "ADC_MISSING"
    elif detail == "TTS_SERVER_UNREACHABLE":
        st.session_state.tts_status = "UNREACHABLE"
    else:
        st.session_state.tts_status = "UNAVAILABLE"
    st.session_state.tts_last_error = "UNAVAILABLE" if r.status_code == 503 else "ERROR"
    return None


# =========================================================
# ✅ Session State Init
# =========================================================
if "tts_recent" not in st.session_state:
    st.session_state.tts_recent = {}  # {text: last_ts}

if "event_log" not in st.session_state:
    st.session_state.event_log = []

if "workout_id" not in st.session_state:
    st.session_state.workout_id = None

# 🔊 브라우저 자동재생 이슈 대비: 유저가 버튼 눌러 활성화
if "tts_enabled" not in st.session_state:
    # ✅ 데모 안전: 기본 ON (단, 오디오 잠금 해제는 버튼으로)
    st.session_state.tts_enabled = True
if "audio_unlocked" not in st.session_state:
    st.session_state.audio_unlocked = False
if "tts_backend_ok" not in st.session_state:
    st.session_state.tts_backend_ok = None  # None/True/False
if "tts_fail_streak" not in st.session_state:
    st.session_state.tts_fail_streak = 0
if "tts_last_check_ts" not in st.session_state:
    st.session_state.tts_last_check_ts = 0.0
if "tts_last_check_wall" not in st.session_state:
    st.session_state.tts_last_check_wall = 0.0
if "tts_last_error" not in st.session_state:
    st.session_state.tts_last_error = None  # None|COOLDOWN|UNAVAILABLE|ERROR
if "tts_status" not in st.session_state:
    st.session_state.tts_status = "UNKNOWN"  # UNKNOWN/OK/COOLDOWN/ADC_MISSING/UNAVAILABLE/UNREACHABLE
if "tts_status_detail" not in st.session_state:
    st.session_state.tts_status_detail = ""


# =========================================================
# ✅ Login Guard
# =========================================================
if not st.session_state.get("logged_in", False):
    params = st.query_params
    q_user = params.get("user_id")
    if isinstance(q_user, list):
        q_user = q_user[0] if q_user else None
    if q_user:
        st.session_state["logged_in"] = True
        st.session_state["user_id"] = q_user

if not st.session_state.get("logged_in", False):
    st.warning("로그인이 필요합니다.")
    st.switch_page("pages/login.py")   # ✅ pages 안으로만 이동
    st.stop()

# Keep user_id in URL so refresh can restore login.
if st.session_state.get("logged_in", False):
    q_user = st.session_state.get("user_id")
    if q_user:
        st.query_params["user_id"] = q_user

# Auto-start session for Firestore logging (demo convenience).
if st.session_state.get("logged_in", False) and not st.session_state.get("workout_id"):
    user_id = (
        st.session_state.get("uid")
        or st.session_state.get("user_id")
        or "demo_user"
    )
    wid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    st.session_state.workout_id = wid
    api_control(
        "start_session",
        {
            "user_id": user_id,
            "workout_id": wid,
            "meta": {"exercise": "squat", "camera": "iriun", "device": "PC"},
        },
    )


# =========================================================
# ✅ Title
# =========================================================
st.title("🏋️ GYMINAI")


# =========================================================
# ✅ Sidebar: Controls
# =========================================================
auto = True
interval_ms = 500
st_autorefresh(interval=interval_ms, key="autorefresh")

st.sidebar.markdown("---")
st.sidebar.subheader("🔊 TTS")

# ✅ 데모 안전: 기본 ON이지만, 브라우저 오디오 정책 때문에 '잠금 해제' 클릭은 필요할 수 있음
st.session_state.tts_enabled = st.sidebar.toggle("TTS 사용", value=st.session_state.tts_enabled)

st.sidebar.caption("브라우저 정책상, 사용자 클릭(제스처) 이후에 음성이 재생되는 경우가 많아요.")
st.sidebar.write("TTS:", "ON ✅" if st.session_state.tts_enabled else "OFF ⛔")
st.sidebar.write("오디오 잠금:", "해제 ✅" if st.session_state.audio_unlocked else "잠김 ⛔")

if st.sidebar.button("🔓 오디오 잠금 해제 + 테스트"):
    st.session_state.tts_enabled = True
    st.session_state.audio_unlocked = True

    test_text = "TTS 테스트입니다."
    audio = fetch_tts_audio_bytes(test_text, timeout_s=1.5)
    if audio and len(audio) > 100:
        b64s = base64.b64encode(audio).decode("utf-8")
        components.html(
            f"<script>window.parent.enqueueTTSBase64({json.dumps(b64s)}, 'audio/mpeg');</script>",
            height=0,
        )
    else:
        # 🔥 서버 TTS가 죽어도 브라우저 TTS로 최소 데모는 유지
        components.html(
            f"<script>window.parent.speakText({json.dumps(test_text)});</script>",
            height=0,
        )

status_map = {
    "OK": "✅ 사용 가능",
    "COOLDOWN": "⏳ 쿨다운 중",
    "ADC_MISSING": "🔒 인증 필요(ADC)",
    "UNAVAILABLE": "⚠️ 장애/쿼터/네트워크",
    "UNREACHABLE": "🔌 TTS 서버 연결 불가",
    "UNKNOWN": "❔ 미확인",
}
st.sidebar.caption(f"TTS 상태: {status_map.get(st.session_state.tts_status, st.session_state.tts_status)}")
if st.session_state.tts_status_detail:
    st.sidebar.caption(f"detail: {st.session_state.tts_status_detail}")

if st.sidebar.button("🔁 TTS 재점검"):
    now_mono = time.monotonic()
    now_wall = time.time()
    st.session_state.tts_last_check_ts = now_mono
    st.session_state.tts_last_check_wall = now_wall

    timeout_s = min(3.0, 1.0 + st.session_state.tts_fail_streak * 0.7)
    _ = fetch_tts_audio_bytes("TTS 점검", timeout_s=timeout_s)

if st.session_state.tts_enabled and st.session_state.tts_backend_ok is False:
    if st.session_state.tts_last_error == "COOLDOWN":
        st.sidebar.warning("TTS 쿨다운 중입니다. 잠시 후 재시도하세요.")
    else:
        st.sidebar.warning("TTS ON인데 /tts 실패 중 (ADC/권한/네트워크 확인)")

now_mono = time.monotonic()
if st.session_state.tts_last_check_wall > 0:
    last_check_str = time.strftime("%H:%M:%S", time.localtime(st.session_state.tts_last_check_wall))
else:
    last_check_str = "-"

st.sidebar.caption(f"마지막 점검: {last_check_str}")
st.sidebar.caption(f"연속 실패 횟수: {st.session_state.tts_fail_streak}")

if st.session_state.tts_backend_ok is False:
    cooldown = min(10.0, 2.0 * max(1, st.session_state.tts_fail_streak))
    retry_in = max(0.0, cooldown - (now_mono - st.session_state.tts_last_check_ts))
    st.sidebar.caption(f"다음 자동 재시도까지: {retry_in:.1f}초")
else:
    retry_in = 0.0

st.sidebar.markdown("---")

# Controls (Debug/Restart) - Compact without separator
c_dbg, c_rst = st.sidebar.columns(2)
with c_dbg:
    if st.button("🐞 Debug"):
        ok = api_control("toggle_debug")
        if ok: st.sidebar.toast("Debug Toggled")
with c_rst:
    if st.button("🔄 Reset"):
        ok = api_control("restart")
        if ok: st.sidebar.toast("Coach Restarted")


# =========================================================
# ✅ Fetch state
# =========================================================

state = api_get_state()

if state.get("phase") == "DISCONNECTED":
    st.error(f"서버 연결 실패: {state.get('error')}")
    st.stop()

ui = state.get("ui", {}) or {}

# =========================================================
# Phase labels
# =========================================================
phase_map = {
    "CALIBRATE": "체형 측정 중",
    "READY": "Ready",
    "STAND": "대기 (서 계세요)",
    "DESCEND": "내려가는 중",
    "BOTTOM": "최저점 (유지!)",
    "ASCEND": "올라가는 중",
    "REST": "휴식",
    "WAIT_NEXT": "다음 세트 대기",
    "WAIT_VICTORY": "만세 대기",
    "DONE": "운동 종료",
    "BOOT": "부팅 중",
    "DEAD": "프로세스 종료",
}
phase_kr = phase_map.get(state.get("phase"), str(state.get("phase")))

colA, colB, colC, colD = st.columns(4)
colA.metric("현재 상태", phase_kr)
colB.metric("세트", f"{state.get('set','-')} / {state.get('target_sets','-')}")
colC.metric("이번 세트 횟수", f"{state.get('reps_in_set','-')} / {state.get('target_reps_per_set','-')}")
colD.metric("총 횟수", state.get("total_reps", "-"))

current_phase = state.get("phase")
if current_phase == "DONE" and st.session_state.get("last_phase") != "DONE":
    components.html(
        """
<script>
(function() {
  const root = window.parent || window;
  const doc = root.document;
  if (!doc || doc.getElementById('confetti-canvas')) return;

  const canvas = doc.createElement('canvas');
  canvas.id = 'confetti-canvas';
  canvas.style.position = 'fixed';
  canvas.style.left = '0';
  canvas.style.top = '0';
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.pointerEvents = 'none';
  canvas.style.zIndex = '9999';
  doc.body.appendChild(canvas);

  const ctx = canvas.getContext('2d');
  const resize = () => {
    canvas.width = root.innerWidth || doc.documentElement.clientWidth;
    canvas.height = root.innerHeight || doc.documentElement.clientHeight;
  };
  resize();
  root.addEventListener('resize', resize);

  const colors = ['#ff595e','#ffca3a','#8ac926','#1982c4','#6a4c93'];
  const particles = [];
  const count = 180;
  for (let i = 0; i < count; i++) {
    particles.push({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height - canvas.height,
      r: 6 + Math.random() * 6,
      dx: -2 + Math.random() * 4,
      dy: 2 + Math.random() * 4,
      tilt: Math.random() * Math.PI,
      color: colors[i % colors.length],
    });
  }

  const end = Date.now() + 1500;
  const tick = () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let p of particles) {
      p.x += p.dx;
      p.y += p.dy;
      p.tilt += 0.1;
      if (p.y > canvas.height + 20) {
        p.y = -10;
        p.x = Math.random() * canvas.width;
      }
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(p.tilt);
      ctx.fillStyle = p.color;
      ctx.fillRect(-p.r / 2, -p.r / 2, p.r, p.r * 0.6);
      ctx.restore();
    }
    if (Date.now() < end) {
      root.requestAnimationFrame(tick);
    } else {
      root.removeEventListener('resize', resize);
      canvas.remove();
    }
  };
  tick();
})();
</script>
""",
        height=0,
        width=0,
    )
st.session_state["last_phase"] = current_phase

if not state.get("coach_alive", True):
    st.error("⚠️ 백엔드 코치 프로세스가 실행 중이 아닙니다. (/restart 눌러보세요)")


# =========================================================
# Sidebar: Controls (Demo)
# =========================================================
# ✅ Main layout: Video + Coaching panel
# =========================================================
st.markdown("---")
main_col1, main_col2 = st.columns([2.8, 1])

with main_col1:
    st.markdown(
        f"""
        <div class="videoStage">
          <img src="{API_BASE}/video" />
        </div>
        """,
        unsafe_allow_html=True,
    )

with main_col2:
    st.markdown("### 🤖 AI 실시간 코칭")

    res_label = str(ui.get("result_label", "Ready"))
    raw_label = str(ui.get("raw_label", "")) if ui.get("raw_label") is not None else ""
    hint = str(ui.get("hint", "")) if ui.get("hint") is not None else ""

    # 표시용 라벨: result_label이 Ready/Stand이면 raw_label을 보조로 노출
    display_label = res_label
    if display_label in ("Ready", "None", "Stand") and raw_label and raw_label not in ("Ready", "None", "Stand"):
        display_label = raw_label

    if display_label == "Good":
        res_color = "green"
        res_text = "NICE! 👍"
    elif display_label in ("Ready", "None", "Stand"):
        res_color = "gray"
        res_text = "준비 완료"
    else:
        res_color = "red"
        res_text = f"⚠️ {display_label}"

    st.markdown(
        f"""
        <div style="
            background-color: {res_color};
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 32px;
            font-weight: bold;
            margin-bottom: 20px;
        ">
            {res_text}
        </div>
        """,
        unsafe_allow_html=True,
    )

    ref_msg = ui.get("ref_msg")
    if ref_msg:
        st.info(f"💡 {ref_msg}")

    safe_label = str(ui.get("safe_label", "Ready"))
    if safe_label not in ("Ready", "Stand", "Good"):
        st.warning(f"🚨 주의: {safe_label}")

    ai_msg = ui.get("ai_message", "")
    if ai_msg:
        st.caption(f"상세 분석: {ai_msg}")

    if hint and display_label not in ("Good","Ready","Stand","None"):
        st.warning(f"🧩 {hint}")

    conf = float(ui.get("confidence", 0.0) or 0.0)
    st.progress(conf, text=f"분석 신뢰도: {int(conf * 100)}%")

    new_events = api_get_events(max_items=200)

    TTL_SEC = 1.6
    now = time.time()

    st.session_state.tts_recent = {
        k: ts for k, ts in st.session_state.tts_recent.items() if (now - ts) < 10.0
    }

    # ✅ 이제는 type="tts" 하나만 보면 됨
    tts_events = [ev for ev in new_events if ev.get("type") == "tts"]

    if st.session_state.tts_enabled and st.session_state.audio_unlocked:
        for ev in tts_events:
            text = (ev.get("text") or "")
            meta = ev.get("meta") or {}
            tts_text = (meta.get("ssml_text") or text)
            # 1) 텍스트를 /tts 로 합성해서 재생 (실패 시 브라우저 TTS fallback)

            text = str(text).strip()
            if not text:
                continue

            last_ts = st.session_state.tts_recent.get(text, 0.0)
            if (now - last_ts) < TTL_SEC:
                continue
            st.session_state.tts_recent[text] = now

            # ✅ /tts가 죽어있으면 호출 폭주 방지
            if st.session_state.tts_backend_ok is False:
                now_mono = time.monotonic()
                cooldown = min(10.0, 2.0 * max(1, st.session_state.tts_fail_streak))
                if (now_mono - st.session_state.tts_last_check_ts) < cooldown:
                    continue
                st.session_state.tts_last_check_ts = now_mono

            timeout_s = min(3.0, 1.0 + st.session_state.tts_fail_streak * 0.7)
            audio = fetch_tts_audio_bytes(tts_text, timeout_s=timeout_s)

            if audio and len(audio) > 100:
                b64s = base64.b64encode(audio).decode("utf-8")
                components.html(
                    f"<script>window.parent.enqueueTTSBase64({json.dumps(b64s)}, \"audio/mpeg\");</script>",
                    height=0,
                )
            else:
                # 🔥 서버 TTS 실패 시 브라우저 내장 TTS로 fallback
                components.html(
                    f"<script>window.parent.speakText({json.dumps(text)});</script>",
                    height=0,
                )

    else:
        if tts_events:
            st.info("TTS 이벤트가 들어오고 있어요. 사이드바에서 **오디오 잠금 해제 + 테스트**를 눌러 재생을 시작할 수 있어요.")

    # 이벤트 로그 누적 (최대 300)
    if new_events:
        st.session_state.event_log = (new_events + st.session_state.event_log)[:300]

    # 화면 표시 (최근 30개)
    show_tts_events = st.checkbox('TTS 이벤트도 표시', value=False)

    for ev in st.session_state.event_log[:30]:
        if (not show_tts_events) and ev.get("type") == "tts":
            continue

        et = ev.get("type", "")
        text = ev.get("text") or ""
        meta = ev.get("meta", None)

        # meta가 dict/list면 보기 좋게 JSON으로
        if isinstance(meta, (dict, list)):
            try:
                meta_str = json.dumps(meta, ensure_ascii=False)
            except Exception:
                meta_str = str(meta)
        else:
            meta_str = "" if meta is None else str(meta)

        st.write(f"- [{et}] {text}  {meta_str}")
# ✅ Set-by-set summary
# =========================================================
st.markdown("---")
st.subheader("📸 세트별 분석 결과")
set_log = state.get("set_log") or []

if not set_log:
    st.info("아직 완료된 세트가 없습니다. (세트 목표 reps를 채우면 여기에 기록이 쌓입니다.)")
else:
    if "selected_set_idx" not in st.session_state:
        st.session_state.selected_set_idx = None

    cols = st.columns(min(len(set_log), 5))
    for idx, summary in enumerate(set_log):
        with cols[idx % len(cols)]:
            set_index = int(summary.get("set_index", idx + 1))
            if st.button(f"SET {set_index}", key=f"set_btn_{set_index}_{idx}", use_container_width=True):
                st.session_state.selected_set_idx = idx
            
    st.markdown("---")
    st.subheader("🔎 피드백")

    if st.session_state.selected_set_idx is None:
        st.info("위의 SET 버튼을 누르면 해당 세트 요약이 표시됩니다.")
    else:
        s = set_log[st.session_state.selected_set_idx]

        set_index = int(s.get("set_index", 0))
        completed_reps = int(s.get("completed_reps", 0))
        target_reps = int(s.get("target_reps", 0))
        good_attempts = int(s.get("good_attempts", 0))
        bad_attempts = int(s.get("bad_attempts", 0))
        avg_depth = float(s.get("avg_depth", 0.0))
        max_depth = float(s.get("max_depth", 0.0))
        top_issues = s.get("top_issues") or {}

        score = max(0, min(100, 90 - bad_attempts * 8 + good_attempts * 2))

        # 2-column layout
        c1, c2 = st.columns([1, 1])
        
        with c1:
            # 카드 스타일 컨테이너 (Transparent + Border)
            st.markdown(f"""
            <div style="
                background: transparent;
                border-radius: 12px;
                padding: 20px;
                border: 1px solid rgba(255, 255, 255, 0.2);
                height: 100%;
            ">
                <h3 style="margin-top:0;">📊 SET {set_index} 점수: <span style="color:#00C6FF;">{score}점</span></h3>
                <ul style="line-height: 1.8; list-style: none; padding-left: 0;">
                    <li>✅ 완료 Reps: <b>{completed_reps} / {target_reps}</b></li>
                    <li>✅ Good Reps: <b>{good_attempts}</b></li>
                    <li>⚠️ Bad Reps: <b>{bad_attempts}</b></li>
                    <li>📏 평균 깊이: <b>{avg_depth:.3f}</b></li>
                    <li>📈 최대 깊이: <b>{max_depth:.3f}</b></li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div style="
                background: transparent;
                border-radius: 12px;
                padding: 20px;
                border: 1px solid rgba(255, 255, 255, 0.2);
                height: 100%;
            ">
                <h3 style="margin-top:0;">💡 GYMINAI 피드백</h3>
            """, unsafe_allow_html=True)

            if top_issues:
                # Issue Analysis
                items = list(top_issues.items())
                try:
                    items.sort(key=lambda kv: kv[1], reverse=True)
                except Exception:
                    pass
                
                # Show top 3
                for k, v in items[:3]:
                    st.write(f"⚠️ **{k}**: {int(v)}회 감지됨")

                # Generate Advice
                worst_label = items[0][0]
                advice_map = {
                    "Knee In": "무릎이 안쪽으로 모이고 있습니다. 발끝 방향으로 무릎을 벌려주세요.",
                    "Round Back": "허리가 굽어지면 부상 위험이 큽니다. 가슴을 펴고 복압을 유지하세요.",
                    "Heel Raise": "발뒤꿈치가 뜨지 않도록 중심을 발바닥 전체에 두세요.",
                    "Hip Shift": "골반이 한쪽으로 쏠립니다. 양발에 체중을 균등하게 실어주세요.",
                    "Good Morning": "상체가 너무 숙려집니다. 엉덩이와 등 각도를 일정하게 유지하세요.",
                    "Shaking": "하체가 흔들립니다. 무게를 낮추거나 코어에 더 집중하세요.",
                    "Too Fast": "동작이 너무 빠릅니다. 천천히 자극을 느끼며 수행하세요.",
                    "Shallow": "깊이가 부족합니다. 조금 더 앉아보세요!",
                }
                msg = advice_map.get(worst_label, "자세를 조금 더 신경 써주세요.")
                
                st.info(f"**Tip**: {msg}")
            else:
                st.success("완벽합니다! 다음 세트에도 이 자세를 유지하세요. 👍")
                
            st.markdown("</div>", unsafe_allow_html=True)

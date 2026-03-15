from __future__ import annotations

import cv2
from mediapipe import solutions as mp_solutions
import numpy as np
import pandas as pd
import pickle
import time
import random
import queue
from dataclasses import dataclass, field
from collections import deque, defaultdict
from typing import Deque, Dict, List, Optional, Tuple, Any
import json
import os
import argparse
import traceback
from dataclasses import is_dataclass, fields
from typing import get_origin, get_args, Union
# from mediapipe.framework.formats import landmark_pb2  # ❌ Removed due to version conflict

# ✅ 대체 구조체 정의 (protobuf 의존성 제거)
@dataclass
class NormalizedLandmark:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    visibility: float = 0.0

@dataclass
class NormalizedLandmarkList:
    landmark: List[NormalizedLandmark] = field(default_factory=list)

import matplotlib.pyplot as plt
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent



# =========================================================
# 🎬 Demo mode helpers (발표 안정화)
# =========================================================
def _env_bool(key: str, default: bool = False) -> bool:
    v = os.getenv(key)
    if v is None:
        return default
    v = v.strip().lower()
    return v in ("1", "true", "yes", "y", "on")

def _env_int(key: str, default: int) -> int:
    v = os.getenv(key)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default

def _env_float(key: str, default: float) -> float:
    v = os.getenv(key)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default

def is_demo_mode() -> bool:
    # Alias 지원
    return _env_bool("SQUAT_DEMO_MODE", False) or _env_bool("DEMO_MODE", False)

def apply_demo_overrides(cfg: "Config") -> "Config":
    if not is_demo_mode():
        return cfg

    # ✅ 게이트 완화: Ready 고착 방지
    demo_vote_window = _env_int("DEMO_VOTE_WINDOW", 6)
    demo_squat_threshold = _env_int("DEMO_SQUAT_THRESHOLD", 3)
    cfg.gate.vote_window = min(cfg.gate.vote_window, demo_vote_window)
    cfg.gate.squat_threshold = min(cfg.gate.squat_threshold, demo_squat_threshold)

    # ✅ 환경 완화: 조명/발 가시성 컷 완화
    demo_min_brightness = _env_float("DEMO_MIN_BRIGHTNESS", 40.0)
    demo_min_foot_vis = _env_float("DEMO_MIN_FOOT_VIS", 0.35)
    cfg.media.min_brightness = min(cfg.media.min_brightness, demo_min_brightness)
    cfg.media.min_foot_visibility = min(cfg.media.min_foot_visibility, demo_min_foot_vis)

    # ✅ 회전은 환경 변수로 강제 가능 (현장 카메라가 눕는 문제 방지)
    if os.getenv("DEMO_ROTATE_90_CW") is not None:
        cfg.media.rotate_90_cw = _env_bool("DEMO_ROTATE_90_CW", cfg.media.rotate_90_cw)

    # ✅ 코칭 발화 속도: 데모에선 조금 더 빨리(최소 누적 프레임 완화)
    if hasattr(cfg, "log"):
        setattr(cfg.log, "demo_mode", True)

    print("🎬 [demo] DEMO_MODE enabled")
    print(f"🎬 [demo] gate.vote_window={cfg.gate.vote_window}, gate.squat_threshold={cfg.gate.squat_threshold}")
    print(f"🎬 [demo] media.min_brightness={cfg.media.min_brightness}, media.min_foot_visibility={cfg.media.min_foot_visibility}, rotate_90_cw={cfg.media.rotate_90_cw}")
    return cfg


# =========================================================
# 🧠 코칭 룰(라벨, 우선순위, 메시지)
# =========================================================
LABELS_MAP: Dict[int, str] = {
    0: "Good", 1: "Knee In", 2: "Hip Shift", 3: "Round Back", 4: "Heel Raise",
    5: "Knee Out", 6: "Uneven", 7: "Narrow", 8: "Shaking",
}

PRIORITY: Dict[str, int] = {
    "Heel Raise": 5, "Round Back": 4, "Knee In": 3, "Knee Out": 3,
    "Hip Shift": 2, "Uneven": 2, "Narrow": 1, "Shaking": 1, "Good": 0
}


COACHING_MESSAGES: Dict[str, List[str]] = {
    "Heel Raise": [
        "발 뒤꿈치 꾹 누르세요!",
        "뒤꿈치 떨어지면 안 됩니다!",
        "발바닥 전체로 지면을 미세요."
    ],
    "Round Back": [
        "가슴 펴고! 허리 세우세요.",
        "허리가 말렸습니다. 척추 중립!",
        "상체를 더 꼿꼿하게 유지하세요."
    ],
    "Knee In": [
        "무릎을 바깥으로 벌리세요.",
        "무릎이 모이고 있어요! 벌리세요.",
        "무릎 방향은 발끝과 같게!"
    ],
    "Knee Out": [
        "무릎을 살짝 안으로.",
        "너무 많이 벌어졌어요.",
        "무릎을 안쪽으로 모아주세요."
    ],
    "Hip Shift": [
        "골반 중심 잡으세요.",
        "한쪽으로 쏠리고 있습니다. 중앙 유지!",
        "양쪽 엉덩이에 똑같이 무게를 실으세요."
    ],
    "Uneven": [
        "양쪽 다리 똑같이 힘주세요.",
        "짝다리 짚지 마세요! 균형 잡으세요.",
        "좌우 힘 균형 맞춰주세요."
    ],
    "Narrow": [
        "발을 어깨너비로 벌리세요.",
        "보폭이 너무 좁습니다. 더 넓게!"
    ],
    "Shaking": [
        "버티세요! 힘!",
        "흔들리지 마세요! 코어 잡고!",
        "하체에 집중하세요. 딱 고정!"
    ],
}
COACH_LABELS = set(COACHING_MESSAGES.keys())


ALL_FEATURES = [
    "trunk_angle", "hip_angle", "knee_l_ratio", "knee_r_ratio",
    "hip_shift_ratio", "foot_width_ratio", "foot_diff_ratio", "view_angle_ratio"
]

# =========================================================
# ⚙️ Config
# =========================================================
@dataclass
class Thresholds:
    """All magic numbers live here."""
    stand_angle: float = 160.0
    bottom_angle: float = 100.0
    ascend_start_angle: float = 120.0
    rep_end_angle: float = 165.0

    lunge_diff_angle: float = 25.0
    bow_trunk_angle: float = 40.0

    confidence_good: float = 0.5
    fast_rep_sec: float = 1.5


@dataclass
class GateConfig:
    vote_window: int = 8
    squat_threshold: int = 5


@dataclass
class SmoothingConfig:
    landmark_alpha: float = 0.7
    stand_ema_alpha: float = 0.9


@dataclass
class LogConfig:
    log_every_n: int = 3
    # workout_log가 너무 커지는 게 싫으면 숫자 넣기 (예: 5000)
    workout_log_maxlen: Optional[int] = None


@dataclass
class MediaConfig:
    camera_index: int = 0
    # ✅ ADD: camera open strategy (Windows demo 안정화)
    camera_backend: str = "AUTO"        # "AUTO" | "DSHOW" | "MSMF"
    camera_scan: bool = False           # True면 0..camera_scan_max-1 스캔
    camera_scan_max: int = 6            # 스캔 최대 인덱스
    camera_reopen_sec: float = 2.0      # 카메라 끊기면 재시도 주기(초)
    rotate_90_cw: bool = True
    headless: bool = True
    min_brightness: float = 60.0
    min_foot_visibility: float = 0.5
    mp_min_detection_conf: float = 0.7
    mp_min_tracking_conf: float = 0.7


@dataclass
class Paths:
    model_path: str = str(BASE_DIR / "squat_model_universe.pkl")
    gatekeeper_path: str = str(BASE_DIR / "squat_gatekeeper.pkl")
    report_png: str = str(BASE_DIR / "workout_report.png")
    workout_csv: str = str(BASE_DIR / "workout_log.csv")
    rep_csv: str = str(BASE_DIR / "rep_log.csv")
    set_csv: str = str(BASE_DIR / "set_log.csv")


@dataclass
class UserConfig:
    height_cm: Optional[float] = None
    inseam_cm: Optional[float] = None


@dataclass
class DepthConfig:
    target_ratio_of_leg: float = 0.35
    ema_alpha: float = 0.9
    ref_leg_cm: float = 70.0
    scale_clip_min: float = 0.9
    scale_clip_max: float = 1.1


@dataclass
class WorkoutConfig:
    preset_name: str = "Beginner"
    target_sets: int = 3
    target_reps_per_set: int = 8
    rest_seconds: int = 90
    auto_start_next_set: bool = True
    calibrate_seconds: float = 2.0
    ready_hold_sec: float = 1.0
    start_gesture_hold_sec: float = 1.0
    stop_gesture_hold_sec: float = 1.0
    gesture_cooldown_sec: float = 3.0
    fun_features_enabled: bool = True
    fun_cooldown_sec: float = 15.0
    fun_slacker_sec: float = 7.0
    fun_flex_hold_sec: float = 0.7
    fun_victory_hold_sec: float = 0.7
    fun_min_vis: float = 0.5


@dataclass
class Config:
    thresholds: Thresholds = field(default_factory=Thresholds)
    gate: GateConfig = field(default_factory=GateConfig)
    smooth: SmoothingConfig = field(default_factory=SmoothingConfig)
    log: LogConfig = field(default_factory=LogConfig)
    media: MediaConfig = field(default_factory=MediaConfig)
    paths: Paths = field(default_factory=Paths)
    user: UserConfig = field(default_factory=UserConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    workout: WorkoutConfig = field(default_factory=WorkoutConfig)


def _cast_value(expected_type, value):
    """
    Cast JSON value into dataclass field type.
    Supports Optional[T], bool/int/float/str.
    """
    origin = get_origin(expected_type)
    args = get_args(expected_type)

    # Optional[T] 처리
    if origin is Union and type(None) in args:
        real_t = [a for a in args if a is not type(None)][0]
        if value is None:
            return None
        return _cast_value(real_t, value)

    # bool 처리
    if expected_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "y", "on")
        return bool(value)

    # 숫자 처리
    if expected_type is int:
        return int(value)

    if expected_type is float:
        if value == "" or value is None:
            raise ValueError("float field cannot be null")
        return float(value)

    # 문자열 처리
    if expected_type is str:
        return str(value)

    # 그 외는 그대로
    return value

def _merge_dataclass(dc_obj, override: dict, path: str = ""):
    """
    Recursively merge dict -> dataclass instance (in-place).
    Unknown keys are ignored with a warning.
    """
    if not is_dataclass(dc_obj):
        return

    dc_fields = {f.name: f for f in fields(dc_obj)}

    for k, v in override.items():
        cur_path = f"{path}.{k}" if path else k

        if k not in dc_fields:
            print(f"⚠️ [config] Unknown key ignored: {cur_path}")
            continue

        cur_val = getattr(dc_obj, k)
        f = dc_fields[k]

        # nested dataclass
        if is_dataclass(cur_val):
            if isinstance(v, dict):
                _merge_dataclass(cur_val, v, cur_path)
            else:
                print(f"⚠️ [config] Type mismatch at {cur_path}: expected object, got {type(v).__name__}")  
            continue

        # leaf value
        try:
            casted = _cast_value(f.type, v)
            setattr(dc_obj, k, casted)
        except Exception as e:
            print(f"⚠️ [config] Failed to set {cur_path}: {e}")


def apply_preset_from_loaded_json(cfg: Config, loaded_root: dict) -> Config:
    preset_key = loaded_root.get("active_preset")
    presets = loaded_root.get("presets", {})
    if preset_key and isinstance(presets, dict) and preset_key in presets:
        preset_obj = presets[preset_key]
        if isinstance(preset_obj, dict):
            _merge_dataclass(cfg, preset_obj, path=f"presets.{preset_key}")
            print(f"✅ [config] Preset applied: {preset_key}")
    return cfg


def load_config_from_json(cfg: Config, json_path: str) -> Config:
    """
    Load config.json and override defaults. If missing, returns defaults.
    """
    if not json_path:
        return cfg

    if not os.path.exists(json_path):
        print(f"ℹ️ [config] config file not found, using defaults: {json_path}")
        return cfg

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(f"⚠️ [config] Root must be an object. Using defaults.")
            return cfg

        _merge_dataclass(cfg, data)
        cfg = apply_preset_from_loaded_json(cfg, data)
        print(f"✅ [config] Loaded: {json_path}")
        return cfg

    except json.JSONDecodeError as e:
        print(f"⚠️ [config] JSON parse error: {e}. Using defaults.")
        return cfg
    except OSError as e:
        print(f"⚠️ [config] File read error: {e}. Using defaults.")
        return cfg


# =========================================================
# 🧰 모델 로드
# =========================================================
@dataclass
class ModelBundle:
    model: Any
    feature_names: List[str]
    gatekeeper: Any


def load_models(paths: Paths) -> ModelBundle:
    """Load main classifier + gatekeeper from pickles."""
    print("⏳ [시스템] AI PT쌤 출근 중...")
    try:
        with open(paths.model_path, "rb") as f:
            data = pickle.load(f)
            model = data["model"]
            feature_names = data["feature_names"]
    except FileNotFoundError as e:
        raise SystemExit(f"❌ [오류] 모델 파일 없음: {e}") from e
    except KeyError as e:
        raise SystemExit(f"❌ [오류] 모델 pickle 구조가 예상과 다름: {e}") from e
    except Exception as e:
        raise SystemExit(f"❌ [오류] 모델 로드 실패: {e}") from e

    try:
        with open(paths.gatekeeper_path, "rb") as f:
            gatekeeper = pickle.load(f)
    except FileNotFoundError as e:
        raise SystemExit(f"❌ [오류] gatekeeper 파일 없음: {e}") from e
    except Exception as e:
        raise SystemExit(f"❌ [오류] gatekeeper 로드 실패: {e}") from e

    print("✅ [시스템] 로드 완료!")
    return ModelBundle(model=model, feature_names=feature_names, gatekeeper=gatekeeper)


# =========================================================
# 🔊 TTS (Event Bus)
# =========================================================
@dataclass
class CoachEvent:
    type: str               # "tts", "phase", "rep", "info" ...
    text: Optional[str] = None
    ts: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)


class TTSManager:
    """
    No audio output here.
    Just emits events (e.g., {"type":"tts","text":"..."}).
    Frontend will do Google TTS / WebSpeech with near-zero latency.
    """
    def __init__(self, max_queue: int = 200):
        self.q: "queue.Queue[CoachEvent]" = queue.Queue(maxsize=max_queue)

    def speak(self, text: str, **meta) -> None:
        evt = CoachEvent(type="tts", text=str(text), ts=time.time(), meta=dict(meta))
        try:
            self.q.put_nowait(evt)
        except queue.Full:
            pass

    def emit(self, type_: str, text: Optional[str] = None, **meta) -> None:
        evt = CoachEvent(type=str(type_), text=(None if text is None else str(text)),
                         ts=time.time(), meta=dict(meta))
        try:
            self.q.put_nowait(evt)
        except queue.Full:
            pass

    def drain(self, max_items: int = 50) -> List[CoachEvent]:
        """
        Pull available events quickly (non-blocking).
        Useful for:
        - local debug display
        - HTTP endpoint / websocket sender
        """
        out: List[CoachEvent] = []
        for _ in range(int(max_items)):
            try:
                out.append(self.q.get_nowait())
                self.q.task_done()
            except queue.Empty:
                break
        return out

    def close(self) -> None:
        # nothing to shutdown
        return


# =========================================================
# ✨ Landmark smoothing
# =========================================================
class LandmarkSmoother:
    """EMA smoothing on MediaPipe landmarks to reduce jitter."""
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.prev = None

    def smooth(self, current_landmarks):
        # ✅ 첫 프레임부터 pb2.NormalizedLandmark로 통일
        if self.prev is None:
            smoothed = []
            for cur in current_landmarks:
                landmark = NormalizedLandmark()
                landmark.x = float(cur.x)
                landmark.y = float(cur.y)
                landmark.z = float(cur.z)
                landmark.visibility = float(cur.visibility)
                smoothed.append(landmark)
            self.prev = smoothed
            return smoothed

        a = self.alpha
        smoothed = []
        for i in range(len(current_landmarks)):
            cur = current_landmarks[i]
            prev = self.prev[i]

            new_x = (cur.x * a) + (prev.x * (1 - a))
            new_y = (cur.y * a) + (prev.y * (1 - a))
            new_z = (cur.z * a) + (prev.z * (1 - a))

            landmark = NormalizedLandmark()
            landmark.x = float(new_x)
            landmark.y = float(new_y)
            landmark.z = float(new_z)
            landmark.visibility = float(cur.visibility)
            smoothed.append(landmark)

        self.prev = smoothed
        return smoothed


# =========================================================
# 🧮 Geometry & Features
# =========================================================
def angle_between(v1, v2) -> float:
    v1 = np.array(v1)
    v2 = np.array(v2)
    dot = float(np.dot(v1, v2))
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom == 0:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0))))


def get_features_dict(lm) -> Dict[str, float]:
    L_sh = lm[11]; R_sh = lm[12]; L_hip = lm[23]; R_hip = lm[24]
    L_knee = lm[25]; R_knee = lm[26]; L_ank = lm[27]; R_ank = lm[28]

    sh_width = np.linalg.norm(np.array([L_sh.x, L_sh.y]) - np.array([R_sh.x, R_sh.y]))
    if sh_width == 0:
        sh_width = 1.0

    shoulders_mid = np.array([(L_sh.x + R_sh.x) / 2, (L_sh.y + R_sh.y) / 2])
    hips_mid = np.array([(L_hip.x + R_hip.x) / 2, (L_hip.y + R_hip.y) / 2])
    knees_mid = np.array([(L_knee.x + R_knee.x) / 2, (L_knee.y + R_knee.y) / 2])

    trunk_angle = angle_between(shoulders_mid - hips_mid, np.array([0, -1]))
    hip_angle = angle_between(shoulders_mid - hips_mid, knees_mid - hips_mid)

    l_ideal = (L_hip.x + L_ank.x) / 2
    r_ideal = (R_hip.x + R_ank.x) / 2
    knee_l_ratio = (L_knee.x - l_ideal) / sh_width
    knee_r_ratio = (R_knee.x - r_ideal) / sh_width
    hip_shift_ratio = ((L_hip.x + R_hip.x) / 2 - (L_ank.x + R_ank.x) / 2) / sh_width
    foot_width_ratio = abs(L_ank.x - R_ank.x) / sh_width
    foot_diff_ratio = abs(L_ank.y - R_ank.y) / sh_width
    view_angle_ratio = abs(L_sh.z - R_sh.z) / sh_width

    return {
        "trunk_angle": float(trunk_angle),
        "hip_angle": float(hip_angle),
        "knee_l_ratio": float(knee_l_ratio),
        "knee_r_ratio": float(knee_r_ratio),
        "hip_shift_ratio": float(hip_shift_ratio),
        "foot_width_ratio": float(foot_width_ratio),
        "foot_diff_ratio": float(foot_diff_ratio),
        "view_angle_ratio": float(view_angle_ratio),
    }


# =========================================================
# 📐 개인화 스케일 계산 (Depth 개인화 핵심)
# =========================================================
def compute_leg_len_norm(lm):
    """
    MediaPipe landmark 기준 다리 길이 스케일 계산
    (hip ~ ankle 평균 거리, 정규화 좌표)
    """
    L_hip, R_hip = lm[23], lm[24]
    L_ank, R_ank = lm[27], lm[28]

    def dist(a, b):
        return float(np.linalg.norm(np.array([a.x - b.x, a.y - b.y])))

    return (dist(L_hip, L_ank) + dist(R_hip, R_ank)) / 2.0


def user_leg_len_norm_from_cfg(cfg: Config) -> Optional[float]:
    """
    UserConfig(height_cm / inseam_cm) 기반 다리 길이 추정 (cm 단위).
    - inseam_cm 우선
    - 없으면 height_cm * 0.45 근사
    """
    if cfg.user.inseam_cm is not None:
        return float(cfg.user.inseam_cm)

    if cfg.user.height_cm is not None:
        return float(cfg.user.height_cm * 0.45)

    return None


def ema_update(prev, x, alpha):
    """
    EMA 업데이트 유틸
    """
    if prev is None:
        return x
    return alpha * prev + (1 - alpha) * x


def update_stand_hip_y(lm, stand_hip_y_value: Optional[float], alpha: float = 0.9) -> float:
    """
    Patch 3: EMA update for stand baseline.
    Returns updated stand_hip_y.
    """
    hip_y_now = (lm[23].y + lm[24].y) / 2
    if stand_hip_y_value is None:
        return hip_y_now
    return (alpha * stand_hip_y_value) + ((1 - alpha) * hip_y_now)


def compute_target_depth(cfg: Config, leg_len_scale: float) -> float:
    """
    Target depth = (target_ratio_of_leg * personalization_scale) * leg_len_scale
    leg_len_scale is MediaPipe normalized leg length EMA.
    """
    target_ratio = float(cfg.depth.target_ratio_of_leg)

    user_leg_cm = user_leg_len_norm_from_cfg(cfg)
    if user_leg_cm is not None:
        ref = float(cfg.depth.ref_leg_cm or 70.0)
        clip_min = float(cfg.depth.scale_clip_min or 0.9)
        clip_max = float(cfg.depth.scale_clip_max or 1.1)
        scale = user_leg_cm / ref
        scale = max(clip_min, min(clip_max, scale))
        target_ratio *= scale

    return float(target_ratio * leg_len_scale)


# =========================================================
# 📦 Session State (전역 제거)
# =========================================================
@dataclass
class SessionState:
    """Holds all session-level state that used to be global."""
    start_time_global: float = field(default_factory=time.time)
    stand_hip_y: Optional[float] = None
    leg_len_ema: Optional[float] = None
    
    gate_votes: Deque[int] = field(default_factory=lambda: deque())
    workout_log: Deque[dict] = field(default_factory=lambda: deque())
    rep_log: List[dict] = field(default_factory=list)

    # ✅ 프론트로 보낼 이벤트 버퍼 (TTS/phase/rep 등)
    events: Deque[dict] = field(default_factory=lambda: deque(maxlen=500))

    # ✅ 세트/휴식 상태
    set_start_elapsed: float = 0.0
    current_set_index: int = 1
    reps_in_set: int = 0
    set_log: List[dict] = field(default_factory=list)

    phase: str = "READY"  # "READY" or "SET" or "REST" or "WAIT_NEXT" or "WAIT_VICTORY" or "DONE"
    rest_end_time: Optional[float] = None
    calib_end_time: Optional[float] = None

    # ✅ 정교화: 세트/휴식 실제시간 기록용
    rep_start_idx: int = 0                # set 시작 시 rep_log 시작 인덱스
    set_started: bool = False             # 1세트도 "첫 rep"로 시작점 잡기
    set_start_mono: Optional[float] = None
    rest_start_mono: Optional[float] = None
    last_set_summary: Optional[dict] = None

    # ✅ NEW: 프론트 UI용 실시간 상태(텍스트/피드백) 저장
    ui: Dict[str, Any] = field(default_factory=dict)

    
# =========================================================
# 👮‍♂️ Referee (FSM + coaching)
# =========================================================
class SquatReferee:
    """
    Squat state machine (STAND -> DESCEND -> BOTTOM -> ASCEND -> STAND)
    Also triggers coaching once per rep under rules.

    Notes:
    - max_depth: maximum relative depth achieved within the current rep
    - leg_len_scale: user's leg length scale (EMA) passed from session state
    """
    def __init__(self, cfg: Config, tts: TTSManager, state: SessionState):
        self.cfg = cfg
        self.tts = tts
        self.session = state

        self.state = "STAND"
        self.reps = 0
        self.attempts = 0
        self.start_time = 0.0
        self.rep_start_time: Optional[float] = None
        self.stand_break_count = 0
        self.feedback = ""
        self.min_hip_y = 0.0
        self.is_bad_rep = False
        self.coached_this_rep = False

        self.frame_idx = 0
        self.coach_hist = deque(maxlen=15)

        # ✅ New: per-rep max depth tracker (relative depth)
        self.max_depth = 0.0

    def maybe_coach(self, result_label: str, confidence: float) -> None:
        if self.coached_this_rep:
            return
        if result_label in ["Good", "Ready", "Stand", "Bad", "Neutral"]:
            return
        if self.state not in ["DESCEND", "BOTTOM"]:
            return

        self.coach_hist.append((result_label, confidence))

        cnt = defaultdict(int)
        conf_sum = defaultdict(float)
        for lab, conf in self.coach_hist:
            cnt[lab] += 1
            conf_sum[lab] += conf

        best_lab = None
        best_score = 0.0
        for lab in cnt:
            freq = cnt[lab]
            min_freq = _env_int('DEMO_COACH_MIN_FREQ', 2) if is_demo_mode() else 4
            if freq < min_freq:
                continue
            avg_conf = conf_sum[lab] / freq
            score = PRIORITY.get(lab, 0) * freq * avg_conf
            if score > best_score:
                best_score = score
                best_lab = lab

        if best_lab:
            raw_msgs = COACHING_MESSAGES.get(best_lab, [best_lab])
            # str이면 list로 감싸기 (혹시 모를 하위 호환)
            if isinstance(raw_msgs, str):
                raw_msgs = [raw_msgs]
            
            msg = random.choice(raw_msgs)
            self.tts.speak(msg)
            self.feedback = f"Tip: {best_lab}"
            self.coached_this_rep = True

    def judge(
        self,
        lm,
        current_time: float,
        ai_result: str,
        confidence: float,
        stand_hip_y_value: Optional[float],
        leg_len_scale: Optional[float],
    ) -> Tuple[str, int]:
        th = self.cfg.thresholds

        def get_k_angle(i1, i2, i3) -> float:
            a = np.array([lm[i1].x, lm[i1].y])
            b = np.array([lm[i2].x, lm[i2].y])
            c = np.array([lm[i3].x, lm[i3].y])
            return angle_between(a - b, c - b)

        avg_angle = (get_k_angle(23, 25, 27) + get_k_angle(24, 26, 28)) / 2
        hip_y = (lm[23].y + lm[24].y) / 2

        # Patch 3: relative depth
        depth = hip_y - (stand_hip_y_value if stand_hip_y_value is not None else hip_y)

        # ✅ track maximum depth within a rep
        if self.state in ["DESCEND", "BOTTOM", "ASCEND"]:
            if depth > self.max_depth:
                self.max_depth = float(depth)

        # logging
        elapsed = current_time - self.session.start_time_global
        self.frame_idx += 1

        log_label = ai_result if (ai_result in COACH_LABELS or ai_result == "Good") else "Neutral"
        if self.frame_idx % self.cfg.log.log_every_n == 0:
            self.session.workout_log.append({"time": elapsed, "depth": depth, "label": log_label})

        # FSM
        if self.state == "STAND":
            if avg_angle < th.stand_angle:
                self.stand_break_count += 1
            else:
                self.stand_break_count = 0
            
            # ✅ 2프레임 연속으로 "stand 깨짐"이면 DESCEND 진입
            if self.stand_break_count >= 2:
                self.stand_break_count = 0
                self.state = "DESCEND"
                self.start_time = current_time
                self.rep_start_time = current_time
                self.min_hip_y = hip_y
                self.is_bad_rep = False
                self.feedback = ""
                self.coached_this_rep = False
                self.coach_hist.clear()

                # ✅ reset per-rep max depth
                self.max_depth = 0.0

        elif self.state == "DESCEND":
            if hip_y > self.min_hip_y:
                self.min_hip_y = hip_y

            self.maybe_coach(ai_result, confidence)

            # Patch 1 protected labels are not considered bad
            if ai_result not in ["Good", "Ready", "Stand", "Neutral"]:
                self.is_bad_rep = True

            if avg_angle < th.bottom_angle:
                self.state = "BOTTOM"

        elif self.state == "BOTTOM":
            self.maybe_coach(ai_result, confidence)

            if ai_result not in ["Good", "Ready", "Stand", "Neutral"]:
                self.is_bad_rep = True

            if avg_angle > th.ascend_start_angle:
                self.state = "ASCEND"
                duration = current_time - self.start_time
                if duration < th.fast_rep_sec:
                    self.feedback = "Slow down!"
                    self.tts.speak("천천히")

        elif self.state == "ASCEND":
            if ai_result not in ["Good", "Ready", "Stand", "Neutral"]:
                self.is_bad_rep = True

            if avg_angle > th.rep_end_angle:
                self.state = "STAND"

                # ✅ Shallow check (personalized)
                target_depth: Optional[float] = None
                if leg_len_scale is not None and leg_len_scale > 1e-6:
                    target_depth = compute_target_depth(self.cfg, float(leg_len_scale))
                    
                    if self.max_depth < target_depth:
                        self.is_bad_rep = True
                        self.feedback = "Go deeper!"
                        self.tts.speak("더 깊게")

                rep_duration = (current_time - self.rep_start_time) if self.rep_start_time else 0.0

                self.attempts += 1
                self.session.rep_log.append({
                    "attempt": self.attempts,
                    "rep": self.reps + (0 if self.is_bad_rep else 1),
                    "duration": float(rep_duration),
                    "good": (not self.is_bad_rep),
                    "max_depth": float(self.max_depth),
                    "target_depth": target_depth,
                })

                if not self.is_bad_rep:
                    self.reps += 1
                    self.feedback = "Good Rep!"
                    self.tts.speak(f"{self.reps}회")
                else:
                    if self.coached_this_rep:
                        self.tts.speak("다음엔 더 집중!")
                    else:
                        self.feedback = "Bad Form"
                        self.tts.speak("자세 불량")

        return self.feedback, self.reps



# =========================================================
# 📊 Report
# =========================================================
class ReportGenerator:
    """Create workout_report.png + workout_log.csv + rep_log.csv."""
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def create(self, workout_log: Deque[dict], rep_log: List[dict], set_log: List[dict]) -> None:
        print("📊 운동 리포트 생성 중...")
        if not workout_log:
            print("⚠️ 데이터가 없습니다.")
            return

        df = pd.DataFrame(list(workout_log))

        bad_labels = list(COACHING_MESSAGES.keys())
        counts = df["label"].value_counts()
        summary_items = [f"{k}:{int(counts.get(k, 0))}" for k in bad_labels if int(counts.get(k, 0)) > 0]
        summary = ", ".join(summary_items) if summary_items else "Perfect Workout!"

        plt.figure(figsize=(12, 6))
        plt.suptitle(f"Corrections: {summary}", y=0.95, fontsize=10)

        plt.plot(df["time"], df["depth"], label="Squat Depth (Relative)", linewidth=2)
        plt.gca().invert_yaxis()

        bad_moves = df[df["label"].isin(bad_labels)]
        if not bad_moves.empty:
            plt.scatter(bad_moves["time"], bad_moves["depth"], label="Correction Needed", zorder=5, s=30)

        plt.title(f"Workout Summary (Total Time: {int(df['time'].iloc[-1])}s)")
        plt.xlabel("Time (s)")
        plt.ylabel("Hip Depth (Relative)")
        plt.legend()
        plt.grid(True, alpha=0.5)

        out_dirs = [
            os.path.dirname(self.cfg.paths.report_png),
            os.path.dirname(self.cfg.paths.workout_csv),
            os.path.dirname(self.cfg.paths.rep_csv),
            os.path.dirname(self.cfg.paths.set_csv)
        ]
        for d in out_dirs:
            if d:
                os.makedirs(d, exist_ok=True)
        
        plt.savefig(self.cfg.paths.report_png)
        print(f"✅ 리포트 저장 완료: {self.cfg.paths.report_png}")

        try:
            df.to_csv(self.cfg.paths.workout_csv, index=False, encoding="utf-8-sig")
            print(f"✅ workout_log 저장 완료: {self.cfg.paths.workout_csv}")
        except (OSError, PermissionError) as e:
            print(f"⚠️ workout_log 저장 실패: {e}")

        if rep_log:
            try:
                pd.DataFrame(rep_log).to_csv(self.cfg.paths.rep_csv, index=False, encoding="utf-8-sig")
                print(f"✅ rep_log 저장 완료: {self.cfg.paths.rep_csv}")
            except (OSError, PermissionError) as e:
                print(f"⚠️ rep_log 저장 실패: {e}")
        
        if set_log:
            try:
                pd.DataFrame(set_log).to_csv(self.cfg.paths.set_csv, index=False, encoding="utf-8-sig")
                print(f"✅ set_log 저장 완료: {self.cfg.paths.set_csv}")
            except (OSError, PermissionError) as e:
                print(f"⚠️ set_log 저장 실패: {e}")
        


# =========================================================
# 🚀 Main App
# =========================================================
class SquatCoachApp:
    """
    Refactored single-file app that preserves all original features:
    - Patch 1: is_squat_voted init + Ready protection
    - Patch 2: Stand passes through safe_label (no rep drop)
    - Patch 3: relative depth using stand_hip_y EMA baseline
    - Logs & report: LOG_EVERY_N sampling, Neutral policy, png/csv saves
    - UI: d debug toggle, q quit, brightness/feet visibility warnings
    """
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.models = load_models(cfg.paths)

        self.tts = TTSManager(max_queue=50)
        self.state = SessionState()

        self.state.leg_len_ema = None

        self.state.gate_votes = deque(maxlen=cfg.gate.vote_window)
        if cfg.log.workout_log_maxlen is None:
            self.state.workout_log = deque()
        else:
            self.state.workout_log = deque(maxlen=int(cfg.log.workout_log_maxlen))

        self.referee = SquatReferee(cfg, self.tts, self.state)
        self.reporter = ReportGenerator(cfg)

        self.smoother = LandmarkSmoother(alpha=cfg.smooth.landmark_alpha)

        self.debug_mode = False
        self.prev_total_reps = 0

        self._ready_since: Optional[float] = None
        self._ready_ok: bool = False
        self._start_gesture_since: Optional[float] = None
        self._stop_gesture_since: Optional[float] = None
        self._gesture_cooldown_until: float = 0.0
        self._countdown_value: Optional[int] = None
        self._countdown_next_ts: Optional[float] = None

        # ✅ Fun Features state
        self._fun_cooldown_until: float = 0.0
        self._slacker_start_time: Optional[float] = None
        self._slacker_last_state: str = "STAND"
        self._flex_start_time: Optional[float] = None
        self._victory_start_time: Optional[float] = None
        self._flex_armed: bool = True
        self._victory_armed: bool = True

        self.mp_pose = mp_solutions.pose
        self.mp_drawing = mp_solutions.drawing_utils

        self._enter_ready()
        self.tts.speak("Ready. Raise one hand to start.")

        self._latest_jpeg: Optional[bytes] = None
        self._latest_jpeg_ts: float = 0.0

        # ✅ Armored: camera diagnostic state (for /state and frontend debug)
        self._camera_opened: bool = False
        self._camera_index_used: Optional[int] = None
        self._camera_backend_used: Optional[str] = None
        self._camera_last_error: str = ""
    # -------------------------------------------------
    # ✅ External interface (for FastAPI / Frontend / Debug)
    # -------------------------------------------------
    def get_state_snapshot(self) -> dict:
        recent_sets = list(self.state.set_log[-10:]) if self.state.set_log else []

        snap = {
            "phase": str(self.state.phase),
            "set": int(self.state.current_set_index),
            "target_sets": int(self.cfg.workout.target_sets),
            "reps_in_set": int(self.state.reps_in_set),
            "target_reps_per_set": int(self.cfg.workout.target_reps_per_set),
            "total_reps": int(self.referee.reps),
            "preset_name": str(self.cfg.workout.preset_name),

            "stand_hip_y": (None if self.state.stand_hip_y is None else float(self.state.stand_hip_y)),
            "leg_len_ema": (None if self.state.leg_len_ema is None else float(self.state.leg_len_ema)),

            "set_log": recent_sets,
            "last_set_summary": (self.state.last_set_summary or None),
            "updated_at": float(time.time()),
        }

        # ✅ NEW: 프론트가 바로 쓰는 텍스트/판정 정보
        snap["ui"] = dict(self.state.ui) if self.state.ui else {}

        # ✅ NEW: camera diagnostics (frontend can show why video is blank)
        snap["camera"] = {
            "opened": bool(getattr(self, "_camera_opened", False)),
            "index": getattr(self, "_camera_index_used", None),
            "backend": getattr(self, "_camera_backend_used", None),
            "last_error": str(getattr(self, "_camera_last_error", "") or ""),
            "last_frame_ts": float(getattr(self, "_latest_jpeg_ts", 0.0) or 0.0),
        }


        # ✅ NEW: demo/config snapshot (frontend can show current gate/media thresholds)
        snap["config"] = {
            "demo_mode": bool(is_demo_mode()),
            "gate": {"vote_window": int(self.cfg.gate.vote_window), "squat_threshold": int(self.cfg.gate.squat_threshold)},
            "media": {
                "min_brightness": float(self.cfg.media.min_brightness),
                "min_foot_visibility": float(self.cfg.media.min_foot_visibility),
                "rotate_90_cw": bool(self.cfg.media.rotate_90_cw),
            },
        }

        return snap
    
    def _landmark_list_from_smoothed(self, lm):
        """smoothed lm(list of NormalizedLandmark) -> NormalizedLandmarkList for drawing"""
        return NormalizedLandmarkList(
            landmark=[
                NormalizedLandmark(
                    x=float(p.x), y=float(p.y), z=float(p.z), visibility=float(p.visibility)
                )
                for p in lm
            ]
        )

    def get_latest_jpeg(self) -> Optional[bytes]:
        return self._latest_jpeg

    def _update_latest_jpeg(self, frame_bgr, max_width: int = 720, quality: int = 80) -> None:
        """
        Store latest frame as JPEG bytes (for MJPEG streaming).
        Keep it lightweight for IPC.
        """
        try:
            img = frame_bgr
            h, w = img.shape[:2]
            if w > max_width:
                scale = max_width / float(w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)))

            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if ok:
                self._latest_jpeg = buf.tobytes()
                self._latest_jpeg_ts = time.time()
        except Exception:
            # 데모용이니 조용히 패스
            return

    def drain_events(self, max_items: int = 200) -> List[dict]:
        """
        Drain buffered events (tts/phase/etc.) safely.
        Call this from HTTP endpoint or frontend poller.
        """
        out: List[dict] = []
        n = 0
        while self.state.events and n < int(max_items):
            out.append(self.state.events.popleft())
            n += 1
        return out

    def _rotate_if_needed(self, frame):
        if self.cfg.media.rotate_90_cw:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        return frame

    def _brightness(self, frame) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def _feet_visible(self, lm) -> bool:
        return (lm[27].visibility >= self.cfg.media.min_foot_visibility and
                lm[28].visibility >= self.cfg.media.min_foot_visibility)

    def _knee_angle(self, lm, idx1, idx2, idx3) -> float:
        a = np.array([lm[idx1].x, lm[idx1].y])
        b = np.array([lm[idx2].x, lm[idx2].y])
        c = np.array([lm[idx3].x, lm[idx3].y])
        return angle_between(a - b, c - b)
    
    def _decay_gate_votes(self, steps: int = 1) -> None:
        """
        Gate votes를 'clear' 대신 조금씩 감쇠(decay)시켜
        애매한 자세에서 누적되어 갑자기 voted 켜지는 현상을 완화.
        """
        for _ in range(int(steps)):
            if self.state.gate_votes:
                self.state.gate_votes.popleft()
  
    def _start_set(self) -> None:
        self.state.phase = "SET"
        self.state.reps_in_set = 0
        self._countdown_value = None
        self._countdown_next_ts = None

        # ✅ 세트 시작을 "지금"으로 확정
        self.state.set_start_elapsed = float(time.time() - self.state.start_time_global)
        self.state.set_started = True
        self.state.set_start_mono = time.monotonic()

        self.state.rep_start_idx = len(self.state.rep_log)
        self.state.rest_end_time = None
        self.state.rest_start_mono = None
        self.state.gate_votes.clear()
        self.referee.coach_hist.clear()

        # ✅ 프론트 UI용 phase 이벤트
        self.tts.emit("phase", name="SET", set=self.state.current_set_index)

    # -------------------------------------------------
    # ✅ External control API (FastAPI / IPC)
    # -------------------------------------------------
    def api_start_set(self) -> bool:
        """
        Start next set via external command (API / IPC).
        Returns True if started, False otherwise.
        """
        if self.state.phase in ("WAIT_NEXT", "READY"):
            self._start_calibrate()
            return True
        return False

    def _start_calibrate(self) -> None:
        self.state.phase = "CALIBRATE"
        calib_sec = float(getattr(self.cfg.workout, "calibrate_seconds", 2.0) or 2.0)
        self.state.calib_end_time = time.monotonic() + calib_sec
        self._countdown_value = max(1, int(round(calib_sec)))
        self._countdown_next_ts = time.monotonic()
        self._start_gesture_since = None
        self.state.gate_votes.clear()
        self.referee.coach_hist.clear()
        self.tts.emit("phase", name="CALIBRATE", seconds=calib_sec)



    def _enter_ready(self) -> None:
        self.state.phase = "READY"
        self.state.calib_end_time = None
        self._ready_since = None
        self._ready_ok = False
        self._start_gesture_since = None
        self._countdown_value = None
        self._countdown_next_ts = None
        self.tts.emit("phase", name="READY")

    def _update_ready_state(self, ready_pose: bool, now_mono: float) -> bool:
        hold_sec = float(getattr(self.cfg.workout, "ready_hold_sec", 1.0) or 1.0)
        if ready_pose:
            if self._ready_since is None:
                self._ready_since = now_mono
            if (now_mono - self._ready_since) >= hold_sec:
                self._ready_ok = True
        else:
            self._ready_since = None
            self._ready_ok = False
        return self._ready_ok

    def _one_hand_up(self, lm) -> bool:
        min_vis = 0.5
        if (lm[11].visibility < min_vis or lm[12].visibility < min_vis or
                lm[15].visibility < min_vis or lm[16].visibility < min_vis):
            return False
        margin = 0.05
        l_up = lm[15].y < (lm[11].y - margin)
        r_up = lm[16].y < (lm[12].y - margin)
        l_down = lm[15].y > (lm[11].y + margin)
        r_down = lm[16].y > (lm[12].y + margin)
        return (l_up and r_down) or (r_up and l_down)

    def _update_start_gesture(self, lm, now_mono: float) -> bool:
        if not self._one_hand_up(lm):
            self._start_gesture_since = None
            return False
        if self._start_gesture_since is None:
            self._start_gesture_since = now_mono
            return False
        hold_sec = float(getattr(self.cfg.workout, "start_gesture_hold_sec", 1.0) or 1.0)
        if (now_mono - self._start_gesture_since) >= hold_sec:
            self._start_gesture_since = None
            return True
        return False

    def _cross_arms(self, lm) -> bool:
        min_vis = 0.5
        if (lm[11].visibility < min_vis or lm[12].visibility < min_vis or
                lm[15].visibility < min_vis or lm[16].visibility < min_vis or
                lm[23].visibility < min_vis or lm[24].visibility < min_vis):
            return False
            
        # 1. Height check: Shoulders < Wrists < Hips
        sh_y = (lm[11].y + lm[12].y) / 2
        hip_y = (lm[23].y + lm[24].y) / 2
        if not (sh_y < lm[15].y < hip_y and sh_y < lm[16].y < hip_y):
            return False
            
        # 2. Strict X-Cross Check (Wrist Swap)
        # Check if left wrist is on the right side of right wrist (relative to shoulders)
        # Shoulders vector: (Left - Right)
        # Wrists vector: (Left - Right)
        # If signs obey normal anatomy, product is positive. If crossed, product is negative.
        
        shoulder_dx = lm[11].x - lm[12].x
        wrist_dx = lm[15].x - lm[16].x
        
        # If product < 0, it means wrists are crossed relative to shoulders
        if (shoulder_dx * wrist_dx) >= 0:
            return False

        # 3. Proximity check (Still needed to ensure they are interacting)
        # But relaxed slightly or kept same as safety against wide open arms being read as cross?
        # Actually, if they are crossed, we just need them to be generally in front.
        # Let's keep a loose width check to prevent accidental crossing detection at weird angles
        sh_w = abs(shoulder_dx)
        if abs(wrist_dx) > (sh_w * 0.8): # Relaxed from 0.35 because crossing separates wrists slightly
             return False
             
        return True

    def _update_stop_gesture(self, lm, now_mono: float) -> bool:
        if not self._cross_arms(lm):
            self._stop_gesture_since = None
            return False
        if self._stop_gesture_since is None:
            self._stop_gesture_since = now_mono
            return False
        hold_sec = float(getattr(self.cfg.workout, "stop_gesture_hold_sec", 1.0) or 1.0)
        if (now_mono - self._stop_gesture_since) >= hold_sec:
            self._stop_gesture_since = None
            return True
        return False

    def _tick_countdown(self, now_mono: float) -> None:
        if self._countdown_value is None or self._countdown_next_ts is None:
            return
        while self._countdown_value is not None and self._countdown_value > 0 and now_mono >= self._countdown_next_ts:
            val = int(self._countdown_value)
            self.tts.emit("countdown", value=val)
            self.tts.speak(str(val), source="countdown")
            self._countdown_value -= 1
            self._countdown_next_ts += 1.0
        if self._countdown_value is not None and self._countdown_value <= 0:
            self._countdown_value = None
            self._countdown_next_ts = None

    def _check_fun_features(self, lm, now_mono: float) -> None:
        """
        Detects funny situations (Flexing, Slacker, Victory) and plays TTS.
        Uses config thresholds for safety.
        Logic: 
          - State tracking (Release-to-Rearm) happens ALWAYS.
          - Timers (Hold Duration) only count when NOT in cooldown.
        """
        if not getattr(self.cfg.workout, "fun_features_enabled", True):
            return
        
        min_vis = float(getattr(self.cfg.workout, "fun_min_vis", 0.5))
        cooldown = float(getattr(self.cfg.workout, "fun_cooldown_sec", 15.0))
        slacker_sec = float(getattr(self.cfg.workout, "fun_slacker_sec", 7.0))
        flex_hold = float(getattr(self.cfg.workout, "fun_flex_hold_sec", 0.7))
        victory_hold = float(getattr(self.cfg.workout, "fun_victory_hold_sec", 0.7))

        is_victory_phase = self.state.phase in ("DONE", "WAIT_VICTORY")
        is_in_cooldown = (now_mono < self._fun_cooldown_until)
        if is_victory_phase:
            is_in_cooldown = False

        # 1. Flexing (During SET, Wrist above Nose)
        is_flexing = False
        if self.state.phase == "SET":
            if lm[0].visibility >= min_vis and lm[15].visibility >= min_vis and lm[16].visibility >= min_vis:
                l_wrist_y = lm[15].y
                r_wrist_y = lm[16].y
                nose_y = lm[0].y
                
                if l_wrist_y < nose_y and r_wrist_y < nose_y:
                    is_flexing = True

        if is_flexing:
            if self._flex_armed:
                # If in cooldown, keep deferring the start time (effectively reset timer)
                if is_in_cooldown:
                    self._flex_start_time = now_mono
                
                if self._flex_start_time is None:
                    self._flex_start_time = now_mono
                
                elif (now_mono - self._flex_start_time) >= flex_hold:
                     msg = random.choice([
                         "회원님, 거울 그만 보시고 운동 집중하세요.",
                         "근육 자랑은 다 끝나고 하세요. 아직 세트 안 끝났습니다.",
                         "오~ 몸 좋은데? 하지만 3개 남았습니다. 얼른 앉으세요.",
                         "지금 포징 잡을 때가 아닙니다. 동작 수행하세요."
                     ])
                     self.tts.speak(msg)
                     self._fun_cooldown_until = now_mono + cooldown
                     self._flex_start_time = None
                     self._flex_armed = False # Disarm until release
                     return
        else:
            self._flex_start_time = None
            self._flex_armed = True # Rearm on release


        # 2. Slacker (In SET, No State Change)
        if self.state.phase == "SET":
            current_state = self.referee.state
            if current_state == self._slacker_last_state:
                # If in cooldown, keep deferring start time
                if is_in_cooldown:
                    self._slacker_start_time = now_mono

                if self._slacker_start_time is None:
                    self._slacker_start_time = now_mono
                elif (now_mono - self._slacker_start_time) > slacker_sec:
                    msg = random.choice([
                        "회원님? 서서 주무시는 거 아니죠?",
                        "거기서 살림 차리실 겁니까? 움직이세요!",
                        "동상인 줄 알았습니다. 얼른 다음 동작 하세요.",
                        "시간 갑니다. 빨리 끝내고 집 가셔야죠."
                    ])
                    # Sitting slacker
                    if current_state == "BOTTOM":
                        msg = "벌칙 받는 거 아닙니다. 얼른 일어나세요!"
                    
                    self.tts.speak(msg)
                    self._fun_cooldown_until = now_mono + cooldown
                    self._slacker_start_time = now_mono 
                    return
            else:
                self._slacker_last_state = current_state
                self._slacker_start_time = now_mono
        else:
            self._slacker_start_time = None

        # 3. Victory (DONE, Y-pose)
        is_victory = False
        if is_victory_phase:
            if (lm[0].visibility >= min_vis and 
                lm[15].visibility >= min_vis and 
                lm[16].visibility >= min_vis):
                
                l_wrist = lm[15]
                r_wrist = lm[16]
                nose = lm[0]
                if l_wrist.y < nose.y and r_wrist.y < nose.y:
                    if abs(l_wrist.x - r_wrist.x) > 0.4:  # Arms wide
                        is_victory = True
        
        if is_victory:
            if self._victory_armed:
                # If in cooldown, keep deferring start time
                if is_in_cooldown:
                    self._victory_start_time = now_mono

                if self._victory_start_time is None:
                    self._victory_start_time = now_mono

                elif (now_mono - self._victory_start_time) >= victory_hold:
                    msg = random.choice([
                        "완벽합니다! 오늘 저녁은 치킨 드셔도 됩니다!",
                        "고생하셨습니다. 오늘도 득근 성공!",
                        "멋진 마무리네요! 다음 운동 때 뵙겠습니다."
                    ])
                    self.tts.speak(msg)
                    if self.state.phase == "WAIT_VICTORY":
                        self.state.phase = "DONE"
                        self.tts.emit("phase", name="DONE")
                    self._fun_cooldown_until = now_mono + 10.0
                    self._victory_start_time = None
                    self._victory_armed = False # Disarm
                    return
        else:
            self._victory_start_time = None
            self._victory_armed = True # Rearm

    def _start_rest(self) -> None:
        """휴식을 시작하는 공통 로직."""
        self.state.phase = "REST"
        self.state.rest_start_mono = time.monotonic()
        self.state.rest_end_time = self.state.rest_start_mono + int(self.cfg.workout.rest_seconds)
        self.state.gate_votes.clear()
        self.referee.coach_hist.clear()
        self.tts.emit("phase", name="REST", set=self.state.current_set_index, 
                      rest_seconds=int(self.cfg.workout.rest_seconds))


    def _finalize_set_summary(self, set_index: int, end_elapsed: float) -> dict:
        target_reps = int(self.cfg.workout.target_reps_per_set)

        # ✅ 세트 구간(start~end)에서 코칭 라벨 카운트
        top_issues = {}
        if self.state.workout_log:
            start_t = float(self.state.set_start_elapsed)
            end_t = float(end_elapsed)
            window = [x for x in self.state.workout_log if start_t <= float(x["time"]) <= end_t]
            labels = [x["label"] for x in window if x.get("label") in COACH_LABELS]
            if labels:
                counts = pd.Series(labels).value_counts()
                top_issues = counts.head(3).to_dict()

        # ✅ 이번 세트 rep만으로 depth 요약
        recent = self.state.rep_log[self.state.rep_start_idx:]
        depths = [float(r.get("max_depth", 0.0)) for r in recent if r.get("max_depth") is not None]
        avg_depth = float(np.mean(depths)) if depths else 0.0
        max_depth = float(np.max(depths)) if depths else 0.0

        good_cnt = sum(1 for r in recent if r.get("good") is True)
        bad_cnt = sum(1 for r in recent if r.get("good") is False)

        set_duration_sec = None
        if self.state.set_start_mono is not None:
            set_duration_sec = float(time.monotonic() - self.state.set_start_mono)

        return {
            "set_index": int(set_index),
            "preset_name": str(self.cfg.workout.preset_name),
            "target_reps": int(target_reps),
            "completed_reps": int(self.state.reps_in_set),
            "good_attempts": int(good_cnt),
            "bad_attempts": int(bad_cnt),
            "avg_depth": float(avg_depth),
            "max_depth": float(max_depth),
            "top_issues": top_issues,
            "planned_rest_seconds": int(self.cfg.workout.rest_seconds),
            "set_duration_sec": set_duration_sec,
            "actual_rest_sec": None,
            "ts": float(time.time()),
        }

    def _rest_prescription_lines(self, summary: dict) -> List[str]:
        issues = summary.get("top_issues", {}) or {}
        if issues:
            top_label = max(issues, key=lambda k: issues[k])
            goal = f"Goal: improve {top_label}"
            return [f"Focus: {top_label}", f"Message: {top_label}", goal]
        return ["Focus: Perfect", "Message: Great job!", "Goal: keep consistency"]




    def _draw_overlay(self, image, ai_message, color, reps, result_label, safe_label, current_conf, is_squat_voted, ref_msg):
        # 좌측 패널
        cv2.rectangle(image, (0, 0), (360, 210), (0, 0, 0), -1)
        cv2.putText(image, f"AI: {ai_message}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(image, f"Reps: {reps}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,0), 2)
        cv2.putText(image, f"Set: {self.state.current_set_index}/{self.cfg.workout.target_sets}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(image, f"In-Set: {self.state.reps_in_set}/{self.cfg.workout.target_reps_per_set}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(image, f"Phase: {self.state.phase}", (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # ✅ Added Missing Calibrate Logic
        if self.state.phase == "CALIBRATE":
            cv2.putText(image, "Calibrating... Stand still", (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # 휴식 타이머
        if self.state.phase == "REST" and self.state.rest_end_time is not None:
            remain = int(max(0.0, self.state.rest_end_time - time.monotonic()))
            cv2.putText(image, f"Rest: {remain}s", (220, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        # WAIT_NEXT 안내
        if self.state.phase == "WAIT_NEXT":
            cv2.putText(image, "Press N to next set", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # ✅ WAIT_VICTORY 안내 (가시성 확보를 위해 외곽선 추가)
        if self.state.phase == "WAIT_VICTORY":
            text = "VICTORY POSE! (MANSE!)"
            cv2.putText(image, text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)  # Shadow
            cv2.putText(image, text, (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)  # Body

        # Rest/WAIT_NEXT 시 지난 세트 요약 표시
        if self.state.phase in ("REST", "WAIT_NEXT") and self.state.last_set_summary:
            lines = self._rest_prescription_lines(self.state.last_set_summary)
            h, w = image.shape[:2]
            y0 = min(h - 60, 360)
            cv2.rectangle(image, (0, y0-40), (min(w-1, 520), y0+80), (0,0,0), -1)
            for i, line in enumerate(lines):
                cv2.putText(image, line, (10, y0 + i*28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        # ref 메시지
        if ref_msg:
            # font_scale = 0.6 if len(ref_msg) > 15 else 0.8
            cv2.putText(image, f"{ref_msg}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        # Debug HUD
        if self.debug_mode:
            hud_y = 220
            cv2.rectangle(image, (0, 210), (350, 380), (30, 30, 30), -1)
            gate_sum = sum(self.state.gate_votes)
            hud_lines = [
                f"STATE: {self.referee.state}",
                f"GATE: {gate_sum}/{self.cfg.gate.vote_window}",
                f"VOTED: {is_squat_voted}",
                f"CONF: {current_conf:.2f}",
                f"LABEL: {result_label}",
                f"SAFE : {safe_label}",
                f"STAND_Y: {self.state.stand_hip_y if self.state.stand_hip_y is not None else -1:.3f}",
            ]
            if self.state.leg_len_ema is not None and self.state.leg_len_ema > 1e-6:
                target_depth = compute_target_depth(self.cfg, float(self.state.leg_len_ema))
                hud_lines.append(f"DEPTH: {self.referee.max_depth:.3f}/{target_depth:.3f}")

            for i, line in enumerate(hud_lines):
                cv2.putText(image, line, (10, hud_y + i * 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        
        return image
    def run(self, on_tick=None, should_stop=None) -> None:
        """Main loop. Armored so camera failures never kill the backend."""

        def _cam_api():
            backend = (self.cfg.media.camera_backend or "AUTO").upper()
            if backend == "DSHOW":
                return backend, cv2.CAP_DSHOW
            if backend == "MSMF":
                return backend, cv2.CAP_MSMF
            return backend, 0  # AUTO

        def _try_open_camera() -> Optional[cv2.VideoCapture]:
            backend_name, api = _cam_api()

            if bool(self.cfg.media.camera_scan):
                indices = list(range(int(self.cfg.media.camera_scan_max)))
            else:
                indices = [int(self.cfg.media.camera_index)]

            last_err = ""
            for idx in indices:
                try:
                    cap = cv2.VideoCapture(idx, api) if api else cv2.VideoCapture(idx)
                    if cap is None:
                        continue

                    # 발표/지연 방지: 버퍼 최소화
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass

                    if cap.isOpened():
                        # 워밍업: 첫 프레임 몇 장 버려서 지연 감소
                        for _ in range(3):
                            cap.read()

                        self._camera_opened = True
                        self._camera_index_used = idx
                        self._camera_backend_used = backend_name
                        self._camera_last_error = ""
                        return cap

                    cap.release()

                except Exception as e:
                    last_err = str(e)

            # 실패 처리
            self._camera_opened = False
            self._camera_index_used = None
            self._camera_backend_used = backend_name
            self._camera_last_error = last_err or "NO_CAMERA"
            return None

        cap: Optional[cv2.VideoCapture] = _try_open_camera()
        next_reopen = time.time() + float(self.cfg.media.camera_reopen_sec)

        if not self.cfg.media.headless:
            print("💡 Tip: 실행 중에 'd' 키를 누르면 Debug HUD가 켜집니다!")

        try:
            # ✅ Optimized Pose Init: complexity=0, static_image_mode=False
            with self.mp_pose.Pose(
                model_complexity=0,               # 속도 최우선
                min_detection_confidence=self.cfg.media.mp_min_detection_conf,
                min_tracking_confidence=self.cfg.media.mp_min_tracking_conf,
            ) as pose:

                while True:
                    # external stop
                    if should_stop is not None and bool(should_stop()):
                        if on_tick is not None:
                            on_tick(self)
                        break

                    # ✅ Armored: 카메라가 없거나 죽어도 스트리밍은 유지 + 재오픈 시도
                    if cap is None or (hasattr(cap, "isOpened") and not cap.isOpened()):
                        img = np.zeros((720, 405, 3), dtype=np.uint8)
                        cv2.putText(img, "NO CAMERA", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
                        cv2.putText(img, f"backend={self._camera_backend_used}", (40, 170),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                        cv2.putText(img, f"err={self._camera_last_error}", (40, 210),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                        self._update_latest_jpeg(img)

                        if time.time() >= next_reopen:
                            cap = _try_open_camera()
                            next_reopen = time.time() + float(self.cfg.media.camera_reopen_sec)

                        if on_tick is not None:
                            on_tick(self)
                        time.sleep(0.03)
                        continue

                    ret, frame = cap.read()
                    if (not ret) or (frame is None):
                        # ✅ Armored: 여기서 끝내지 말고 카메라만 내려놓고 계속
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None
                        self._camera_opened = False
                        self._camera_last_error = "READ_FAILED"
                        continue

                    frame = self._rotate_if_needed(frame)

                    # 분석용 경량화 (전신은 유지, 성능만 보호)
                    h, w = frame.shape[:2]
                    if w > 960:
                        scale = 960 / float(w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                    brightness = self._brightness(frame)

                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose.process(image)
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                    if not self.cfg.media.headless:
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            if on_tick is not None:
                                on_tick(self)
                            break
                        if key == ord("d"):
                            self.debug_mode = not self.debug_mode
                        if key == ord("n") and self.state.phase == "WAIT_NEXT":
                            self.tts.speak(f"{self.state.current_set_index}세트 시작")
                            self._start_set()

                    # Too dark warning
                    if brightness < self.cfg.media.min_brightness:
                        cv2.putText(image, "Too Dark! Turn on Light", (50, 400),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

                        image = self._draw_overlay(
                            image, "Too Dark", (0, 0, 255), self.referee.reps,
                            "Ready", "Ready", 0.0, False, ""
                        )
                        # ✅ 에러 상황에서도 스트리밍 갱신
                        self._update_latest_jpeg(image)

                        if not self.cfg.media.headless:
                            cv2.imshow("AI PT Coach (Final Ultimate)", image)
                        if on_tick is not None:
                            on_tick(self)
                        continue

                    # No landmarks
                    if not results.pose_landmarks:
                        cv2.putText(image, "Where are you?", (50, 300),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                        image = self._draw_overlay(
                            image, "Where are you?", (0, 0, 255), self.referee.reps,
                            "Ready", "Ready", 0.0, False, ""
                        )
                        self._update_latest_jpeg(image)

                        if not self.cfg.media.headless:
                            cv2.imshow("AI PT Coach (Final Ultimate)", image)
                        if on_tick is not None:
                            on_tick(self)
                        continue

                    raw_lm = results.pose_landmarks.landmark
                    lm = self.smoother.smooth(raw_lm)

                    # Feet visibility
                    if not self._feet_visible(lm):
                        cv2.putText(image, "Show your Feet!", (50, 400),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,  0, 255), 3)

                        image = self._draw_overlay(
                            image, "Show your Feet!", (0, 0, 255), self.referee.reps,
                            "Ready", "Ready", 0.0, False, ""
                        )
                        self._update_latest_jpeg(image)

                        if not self.cfg.media.headless:
                            cv2.imshow("AI PT Coach (Final Ultimate)", image)
                        if on_tick is not None:
                            on_tick(self)
                        continue

                    feat_dict = get_features_dict(lm)

                    # Angles used for gating
                    angle_l = self._knee_angle(lm, 23, 25, 27)
                    angle_r = self._knee_angle(lm, 24, 26, 28)
                    avg_angle = (angle_l + angle_r) / 2
                    diff_angle = abs(angle_l - angle_r)
                    trunk_angle = feat_dict["trunk_angle"]

                    # UI defaults
                    ai_message = "Ready"
                    result_label = "Ready"
                    current_conf = 0.0
                    color = (255, 255, 255)

                    # ✅ Patch 1: always init
                    is_squat_voted = False

                    th = self.cfg.thresholds

                    # 1) Stand
                    if avg_angle > th.stand_angle:
                        ai_message = "Stand / Ready"

                        # Patch 3: update stand baseline on Stand frames
                        self.state.stand_hip_y = update_stand_hip_y(
                            lm, self.state.stand_hip_y, alpha=self.cfg.smooth.stand_ema_alpha
                        )

                        leg_len_now = compute_leg_len_norm(lm)
                        self.state.leg_len_ema = ema_update(
                            self.state.leg_len_ema, leg_len_now, alpha=self.cfg.depth.ema_alpha
                        )

                        result_label = "Stand"
                        color = (200, 200, 200)
                        self.state.gate_votes.clear()

                        if trunk_angle > th.bow_trunk_angle:
                            ai_message = "Don't Bow!"
                            color = (0, 0, 255)

                    # 2) Not squat (balance/lunge)
                    elif diff_angle > th.lunge_diff_angle:
                        ai_message = "Balance! (Not Squat)"
                        result_label = "Bad"
                        color = (128, 128, 128)
                        self._decay_gate_votes(steps=2)

                    # 3) Gatekeeper + classifier zone
                    else:
                        X_gate = pd.DataFrame([[feat_dict[k] for k in ALL_FEATURES]], columns=ALL_FEATURES)
                        raw_gate = int(self.models.gatekeeper.predict(X_gate)[0])  # 1(inlier) / -1(outlier)
                        is_inlier = (raw_gate == 1)
                        self.state.gate_votes.append(1 if is_inlier else 0)

                        is_squat_voted = (sum(self.state.gate_votes) >= self.cfg.gate.squat_threshold)

                        if is_squat_voted:
                            X_model = pd.DataFrame(
                                [[feat_dict[k] for k in self.models.feature_names]],
                                columns=self.models.feature_names,
                            )
                            probs = self.models.model.predict_proba(X_model)[0]
                            best_pos = int(np.argmax(probs))
                            current_conf = float(probs[best_pos])
                            pred_class_id = int(self.models.model.classes_[best_pos])
                            result = LABELS_MAP.get(pred_class_id, f"Class {pred_class_id}")
                            result_label = result

                            good_thresh = min(0.95, th.confidence_good + 0.15)
                            bad_thresh = max(0.15, th.confidence_good - 0.15)

                            if result == "Good":
                                if current_conf >= good_thresh:
                                    ai_message = f"Perfect ({int(current_conf * 100)}%)"
                                    color = (0, 255, 0)
                                else:
                                    ai_message = "Analyzing..."
                                    result_label = "Ready"
                            else:
                                if current_conf >= bad_thresh:
                                    ai_message = f"Detecting: {result}"
                                    color = (0, 0, 255)
                                else:
                                    ai_message = "Analyzing..."
                                    result_label = "Ready"
                        else:
                            ai_message = "Not Squat"
                            result_label = "Ready"
                            color = (128, 128, 128)

                    # -------------------------------------------------
                    # ✅ Patch 2 + Patch 1: safe_label
                    # - Stand is always passed through (avoid rep drop)
                    # - Non-voted frames are protected as Ready
                    # - Bad is NOT passed through
                    # - ✅ NEW: Bad form labels (COACH_LABELS) pass through
                    #         even when is_squat_voted is False, to ensure
                    #         real-time coaching works properly
                    # -------------------------------------------------
                    safe_label = (
                        result_label
                        if (result_label == "Stand" or 
                            result_label in COACH_LABELS or  # ✅ 추가: bad form은 무조건 통과
                            (is_squat_voted and result_label != "Bad"))
                        else "Ready"
                    )

                    now_mono = time.monotonic()

                    ready_pose = (avg_angle > th.stand_angle) and (trunk_angle <= th.bow_trunk_angle)
                    ready_ok = False
                    if self.state.phase in ("READY", "WAIT_NEXT"):
                        ready_ok = self._update_ready_state(ready_pose, now_mono)
                        if ready_ok and now_mono >= self._gesture_cooldown_until:
                            if self._update_start_gesture(lm, now_mono):
                                cooldown = float(getattr(self.cfg.workout, "gesture_cooldown_sec", 3.0) or 3.0)
                                self._gesture_cooldown_until = now_mono + cooldown
                                self._start_calibrate()
                    else:
                        self._ready_since = None
                        self._ready_ok = False

                    # ✅ Fun Features Check
                    self._check_fun_features(lm, now_mono)

                    if self.state.phase not in ("DONE", "WAIT_VICTORY") and now_mono >= self._gesture_cooldown_until:
                        if self._update_stop_gesture(lm, now_mono):
                            cooldown = float(getattr(self.cfg.workout, "gesture_cooldown_sec", 3.0) or 3.0)
                            self._gesture_cooldown_until = now_mono + cooldown
                            self.state.phase = "DONE"
                            self._countdown_value = None
                            self._countdown_next_ts = None
                            self.tts.emit("phase", name="DONE")
                            self.tts.speak(random.choice([
                                "지금 도망가시는 건가요? 헬스장에 소문 다 내겠습니다.",
                                "지금 그만두면 오늘 먹은 치킨... 전부 뱃살로 갑니다.",
                                "벌써 포기라니... AI도 실망했습니다. 회원님.",
                                "어딜 가시는 겁니까?! 문 잠갔습니다. 못 나갑니다.",
                                "운동량이 부족합니다. 내일 두 배로 시키겠습니다.",
                            ]))

                    # Referee judge (stand_hip_y passed in, no global dependency)
                    # ✅ REST/DONE/WAIT_NEXT에서는 judge를 멈춰서 reps 튐 방지
                    if self.state.phase in ("READY", "CALIBRATE", "REST", "WAIT_NEXT", "WAIT_VICTORY", "DONE"):
                        ref_msg, reps = "", self.referee.reps
                    else:
                        ref_msg, reps = self.referee.judge(
                            lm,
                            time.time(),
                            safe_label,
                            current_conf,
                            self.state.stand_hip_y,
                            self.state.leg_len_ema,
                        )

                    if self.state.phase == "DONE":
                        pass

                    elif self.state.phase == "CALIBRATE":
                        self._tick_countdown(now_mono)
                        if self.state.calib_end_time is not None and now_mono >= self.state.calib_end_time:
                            if self.state.stand_hip_y is None:
                                self.tts.speak("카메라에 전신이 나오게 서주세요")
                                self.state.calib_end_time = time.monotonic() + 1.0
                            else:
                                self.state.calib_end_time = None
                                self._start_set()
                                self.tts.speak(f"{self.state.current_set_index}세트 시작")

                    elif self.state.phase == "REST":
                        if self.state.rest_end_time is not None:
                            remain = self.state.rest_end_time - now_mono
                            if remain <= 0:
                                # ✅ 휴식 끝나는 순간 actual_rest_sec 확정 (한 번만)
                                if self.state.last_set_summary and self.state.rest_start_mono is not None:
                                    self.state.last_set_summary["actual_rest_sec"] = float(
                                        time.monotonic() - self.state.rest_start_mono
                                    )

                                if self.state.current_set_index < int(self.cfg.workout.target_sets):
                                    self.state.current_set_index += 1

                                    if bool(self.cfg.workout.auto_start_next_set):
                                        self.tts.speak(f"{self.state.current_set_index}세트 시작")
                                        self._start_set()
                                    else:
                                        self.state.phase = "WAIT_NEXT"
                                        self.state.rest_end_time = None
                                        self.tts.speak("다음 세트는 N키로 시작")
                                else:
                                    self.state.phase = "DONE"
                                    self.tts.emit("phase", name="DONE")
                                    self.tts.speak("운동 종료")

                    elif self.state.phase == "WAIT_NEXT":
                        # N키를 기다림
                        pass

                    else:
                        # SET 중: total reps 증가 이벤트 감지해서 in-set reps 카운트
                        if reps > self.prev_total_reps:
                            gained = min(1, int(reps - self.prev_total_reps))
                            if gained > 0:
                                self.state.reps_in_set += gained

                            # 목표 reps 도달하면 세트 종료
                            if self.state.reps_in_set >= int(self.cfg.workout.target_reps_per_set):
                                set_end_elapsed = float(time.time() - self.state.start_time_global)
                                summary = self._finalize_set_summary(
                                    set_index=self.state.current_set_index, end_elapsed=set_end_elapsed
                                )
                                self.state.set_log.append(summary)
                                self.state.last_set_summary = summary

                                # 마지막 세트면 바로 DONE 처리 (REST 생략)
                                if self.state.current_set_index >= int(self.cfg.workout.target_sets):
                                    self.state.phase = "WAIT_VICTORY"
                                    self.tts.emit("phase", name="WAIT_VICTORY")
                                    self.tts.speak("마지막으로 만세!")
                                else:
                                    self.tts.speak("휴식")
                                    self._start_rest()

                    # prev 갱신
                    self.prev_total_reps = reps

                    # ✅ 이벤트 drain
                    for ev in self.tts.drain(50):
                        self.state.events.append({
                            "type": ev.type,
                            "text": ev.text,
                            "ts": ev.ts,
                            "meta": ev.meta,
                        })

                    # ✅ 성능 최적화: 스켈레톤은 4프레임에 1번만 그림
                    if (self.referee.frame_idx % 4) == 0:
                        # draw with MediaPipe proto landmarks (avoid HasField on custom dataclass)
                        self.mp_drawing.draw_landmarks(
                            image,
                            results.pose_landmarks,
                            self.mp_pose.POSE_CONNECTIONS,
                        )

                    # ✅ NEW: 프론트 UI용 실시간 피드백/상태 저장 (/state에서 가져감)
                    self.state.ui = {
                        "ai_message": str(ai_message),
                        "result_label": str(result_label),
                        "safe_label": str(safe_label),
                        "confidence": float(current_conf),
                        "is_squat_voted": bool(is_squat_voted),
                        "ref_msg": (None if not ref_msg else str(ref_msg)),

                        "phase": str(self.state.phase),
                        "set": int(self.state.current_set_index),
                        "target_sets": int(self.cfg.workout.target_sets),
                        "reps_in_set": int(self.state.reps_in_set),
                        "target_reps_per_set": int(self.cfg.workout.target_reps_per_set),
                        "total_reps": int(reps),

                        "ready_ok": bool(self._ready_ok),
                        "countdown": (None if self._countdown_value is None else int(self._countdown_value)),
                        "updated_at": float(time.time()),
                    }

                    # Overlay
                    image = self._draw_overlay(
                        image, ai_message, color, reps,
                        result_label, safe_label, current_conf,
                        is_squat_voted, ref_msg
                    )

                    # ✅ 웹 스트리밍은 "완성된 화면"을 보내야 함 (overlay 포함)
                    self._update_latest_jpeg(image, max_width=960, quality=70)

                    if on_tick is not None:
                        on_tick(self)

                    if self.cfg.media.headless:
                        continue

                    cv2.imshow("AI PT Coach (Final Ultimate)", image)

        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass

            if not self.cfg.media.headless:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

            self.tts.close()
            self.reporter.create(self.state.workout_log, self.state.rep_log, self.state.set_log)

# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.json",
                        help="Path to config.json (default: config.json). Use empty to skip.")
    args = parser.parse_args()

    cfg = Config()
    cfg = load_config_from_json(cfg, args.config)
    cfg = apply_demo_overrides(cfg)

    app = SquatCoachApp(cfg)
    app.run()


if __name__ == "__main__":
    main()

# frontend/pages/login.py
from __future__ import annotations

from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Login", layout="centered")

# pages/login.py 기준: frontend 폴더는 parents[1]
FRONTEND_DIR = Path(__file__).resolve().parents[1]
logo_path = FRONTEND_DIR / "img" / "KakaoTalk_20251211_161633523.png"

# 세션 기본값
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "user_id" not in st.session_state:
    st.session_state["user_id"] = None

# Restore login state from query params (demo convenience).
if not st.session_state["logged_in"]:
    params = st.query_params
    q_user = params.get("user_id")
    if isinstance(q_user, list):
        q_user = q_user[0] if q_user else None
    if q_user:
        st.session_state["logged_in"] = True
        st.session_state["user_id"] = q_user

# 이미 로그인 상태면 바로 대시보드로
if st.session_state["logged_in"]:
    st.switch_page("pages/front_ui.py")
    st.stop()

st.markdown(
    """
<style>
.logo-container { display:flex; justify-content:center; margin-bottom:1rem; }
</style>
""",
    unsafe_allow_html=True,
)

if logo_path.exists():
    st.image(str(logo_path), width=300)
else:
    st.caption("로고 이미지가 없어요. (frontend/img/... 확인)")

st.title("🔐 로그인")

with st.form("login_form"):
    user_id = st.text_input("닉네임", placeholder="예: smart20")
    password = st.text_input("비밀번호", type="password")
    submitted = st.form_submit_button("로그인")

    if submitted:
        if user_id.strip() and password.strip():
            # TODO: 실제 인증(Firebase 등) 붙일 때도 여기만 교체
            st.session_state["logged_in"] = True
            st.session_state["user_id"] = user_id.strip()
            st.query_params["user_id"] = st.session_state["user_id"]
            st.success("로그인 완료!")
            st.switch_page("pages/front_ui.py")
        else:
            st.error("닉네임/비밀번호를 입력해주세요.")

st.markdown("---")

if st.button("회원가입"):
    st.switch_page("pages/signup.py")

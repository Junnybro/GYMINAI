# frontend/app.py
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Squat Coach", layout="centered")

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

# ✅ main(app.py) -> pages/* 로 이동 가능
if st.session_state["logged_in"]:
    st.switch_page("pages/front_ui.py")
else:
    st.switch_page("pages/login.py")

st.stop()

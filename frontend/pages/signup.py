# frontend/pages/signup.py
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Sign Up", layout="centered")
st.title("📝 회원가입")

with st.form("signup_form"):
    nickname = st.text_input("닉네임")
    password = st.text_input("비밀번호", type="password")
    password2 = st.text_input("비밀번호 확인", type="password")
    submitted = st.form_submit_button("가입하기")

    if submitted:
        if not nickname.strip():
            st.error("닉네임을 입력해주세요.")
        elif not password.strip():
            st.error("비밀번호를 입력해주세요.")
        elif password != password2:
            st.error("비밀번호가 서로 달라요.")
        else:
            # TODO: 실제 가입 저장(백엔드/DB) 연결
            st.success("✅ 가입 완료! 로그인으로 이동합니다.")
            st.switch_page("pages/login.py")

st.markdown("---")
if st.button("← 로그인으로"):
    st.switch_page("pages/login.py")

import json
import logging
from datetime import datetime

import streamlit as st

from chat import LawChat
from collect import MANIFEST
from engine import source_label
from retrieval import MAX_QUESTION

st.set_page_config(page_title="법문답 · 생활법령 챗봇", page_icon="📖", layout="centered")
SAMPLES = ["AI가 만든 콘텐츠에도 저작권이 있나요?", "민법에서 성년은 몇 살인가요?", "근로기준법 제54조의 휴게시간은 어떻게 정하나요?",
           "주택임대차보호법 제4조에서 2년 미만 계약은 어떻게 정하나요?"]


@st.cache_resource(show_spinner="법령 검색과 학습 모델을 준비하고 있습니다.")
def assistant():
    return LawChat()


def show_reply(reply):
    st.text(reply["answer"])
    st.caption(reply["mode"])
    for i, row in enumerate(reply["sources"]):
        prefix = "후보 근거 · " if reply["mode"] == "추가 확인" else ("답변 근거 · " if i == 0 else "관련 근거 · ")
        with st.expander(prefix + source_label(row), expanded=(i == 0)):
            st.text(row["text"])
            if row.get("kind") == "guide":
                st.caption(f"{row['article']} · 발행 {row['published']} · PDF {row['page']}–{row['end']}쪽")
                st.link_button("한국저작권위원회 안내서 열기", row["url"])
            else:
                date = datetime.strptime(row["effective"], "%Y%m%d").strftime("%Y.%m.%d")
                st.caption(f"시행 {date}  ·  조·항 수록 PDF {row['page']}–{row['end']}쪽")
                st.link_button("국가법령정보센터 PDF 열기", row["url"])


st.title("법문답")
st.write("생활법령에 대해 질문하고, 답변의 근거가 된 조문을 확인하세요.")
catalog = json.loads(MANIFEST.read_text("utf-8"))
with st.sidebar:
    st.header("수록 법령")
    st.metric("국가법령정보센터 PDF", f"{len(catalog)}종 · {sum(s['pages'] for s in catalog):,}쪽")
    selected = st.selectbox("법령 원문 찾아보기", catalog, format_func=lambda s: s["title"])
    st.caption(f"시행일 {selected['effective']} · {selected['pages']}쪽")
    st.link_button("선택한 원문 열기", selected["url"])
    st.divider()
    st.caption("수집 시점의 법령을 학습하는 과제용 서비스입니다. 개별 사건에는 사실관계와 적용 시점에 따라 다른 규정이 적용될 수 있습니다.")
    if st.button("대화 지우기"):
        st.session_state.pop("history", None)
        st.rerun()

history = st.session_state.setdefault("history", [])
for question, reply in history:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        show_reply(reply)

sample = None
if not history:
    st.subheader("예시 질문")
    for example in SAMPLES:
        if st.button(example):
            sample = example
question = st.chat_input("법령명이나 궁금한 내용을 입력하세요", max_chars=MAX_QUESTION) or sample
if question and question.strip():
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("법령 원문을 확인하고 있습니다."):
                reply = assistant().chain.invoke(question)
        except (OSError, RuntimeError, ValueError):
            logging.exception("법령 모델 또는 색인 실행 실패")
            st.error("모델 또는 색인을 불러올 수 없습니다. 터미널의 오류와 설치 상태를 확인해 주세요.")
            st.stop()
        history.append((question, reply))
        st.rerun()

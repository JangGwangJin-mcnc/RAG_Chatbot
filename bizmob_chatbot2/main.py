"""
bizMOB Platform Chatbot - Main Application
모듈화된 구조로 리팩토링된 메인 애플리케이션
"""

import streamlit as st
import os
import sys

# ChromaDB 텔레메트리 비활성화
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_ENABLED"] = "False"

# 현재 디렉토리를 Python 경로에 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from config.settings import settings
from utils.logging_config import setup_logging

def main():
    """메인 애플리케이션"""
    # 페이지 설정
    st.set_page_config(
        page_title="BizMob Chatbot",
        page_icon="🤖",
        layout="wide"
    )
    
    # 로깅 설정
    try:
        logger = setup_logging()
    except:
        logger = None
    
    # 메인 화면
    st.title("🤖 BizMob Chatbot")
    st.markdown("---")
    
    st.info("채팅 인터페이스는 pages 폴더의 1_Chat.py에서 확인할 수 있습니다.")
    
    # 사이드바
    with st.sidebar:
        st.title("🤖 bizMOB Chatbot")
        st.markdown("---")
        st.info("👤 일반 사용자 모드")
        st.markdown("---")
        st.markdown("### 📚 사용 가능한 페이지")
        st.markdown("- **Chat**: 채팅 인터페이스")
        st.markdown("- **Admin**: 관리자 패널 (개발 중)")

if __name__ == "__main__":
    main() 
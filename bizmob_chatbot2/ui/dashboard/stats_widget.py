#!/usr/bin/env python3
"""
통계 위젯 컴포넌트
다양한 통계 정보를 표시하는 위젯들
"""

import streamlit as st
from typing import Dict, Any

class StatsWidget:
    """통계 위젯 클래스"""
    
    def render_total_documents(self):
        """총 문서 수 위젯"""
        st.metric(
            label="📚 총 문서",
            value="1,234",
            delta="+12"
        )
    
    def render_total_searches(self):
        """총 검색 수 위젯"""
        st.metric(
            label="🔍 총 검색",
            value="5,678",
            delta="+89"
        )
    
    def render_active_users(self):
        """활성 사용자 수 위젯"""
        st.metric(
            label="👥 활성 사용자",
            value="42",
            delta="+3"
        )
    
    def render_system_status(self):
        """시스템 상태 위젯"""
        status = "🟢 정상"
        st.metric(
            label="⚙️ 시스템 상태",
            value=status,
            delta=""
        )
    
    def render_search_accuracy(self, accuracy: float = 0.95):
        """검색 정확도 위젯"""
        st.metric(
            label="🎯 검색 정확도",
            value=f"{accuracy:.1%}",
            delta="+2.1%"
        )
    
    def render_response_time(self, avg_time: float = 1.2):
        """응답 시간 위젯"""
        st.metric(
            label="⏱️ 평균 응답시간",
            value=f"{avg_time:.1f}s",
            delta="-0.3s"
        )

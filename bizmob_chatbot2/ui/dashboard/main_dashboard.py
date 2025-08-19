#!/usr/bin/env python3
"""
메인 대시보드 컴포넌트
사용자 메인 대시보드 표시
"""

import streamlit as st
from typing import Dict, Any
from .stats_widget import StatsWidget
from .recent_activity import RecentActivity

class MainDashboard:
    """메인 대시보드 클래스"""
    
    def __init__(self):
        self.stats_widget = StatsWidget()
        self.recent_activity = RecentActivity()
    
    def render(self, user_data: Dict[str, Any] = None):
        """대시보드 렌더링"""
        st.markdown("## 📊 메인 대시보드")
        
        # 통계 위젯 표시
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            self.stats_widget.render_total_documents()
        
        with col2:
            self.stats_widget.render_total_searches()
        
        with col3:
            self.stats_widget.render_active_users()
        
        with col4:
            self.stats_widget.render_system_status()
        
        # 최근 활동 표시
        st.markdown("### 🔄 최근 활동")
        self.recent_activity.render()
        
        # 빠른 액션 버튼들
        st.markdown("### ⚡ 빠른 액션")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📁 새 문서 업로드", use_container_width=True):
                st.switch_page("pages/1_Chat.py")
        
        with col2:
            if st.button("🔍 검색 시작", use_container_width=True):
                st.switch_page("pages/1_Chat.py")
        
        with col3:
            if st.button("⚙️ 설정 변경", use_container_width=True):
                st.switch_page("pages/1_Chat.py")

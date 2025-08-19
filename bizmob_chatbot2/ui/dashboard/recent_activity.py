#!/usr/bin/env python3
"""
최근 활동 컴포넌트
사용자의 최근 활동 내역 표시
"""

import streamlit as st
from typing import List, Dict, Any
from datetime import datetime, timedelta

class RecentActivity:
    """최근 활동 클래스"""
    
    def __init__(self):
        self.activities = self._get_sample_activities()
    
    def render(self):
        """최근 활동 렌더링"""
        if not self.activities:
            st.info("아직 활동 내역이 없습니다.")
            return
        
        # 활동 목록 표시
        for activity in self.activities[:10]:  # 최근 10개만 표시
            self._render_activity_item(activity)
    
    def _render_activity_item(self, activity: Dict[str, Any]):
        """개별 활동 항목 렌더링"""
        col1, col2, col3 = st.columns([1, 3, 1])
        
        with col1:
            st.markdown(f"**{activity['icon']}**")
        
        with col2:
            st.markdown(f"**{activity['title']}**")
            st.caption(activity['description'])
        
        with col3:
            st.caption(activity['time_ago'])
        
        st.divider()
    
    def _get_sample_activities(self) -> List[Dict[str, Any]]:
        """샘플 활동 데이터 반환"""
        now = datetime.now()
        
        return [
            {
                'icon': '📁',
                'title': '문서 업로드',
                'description': 'bizMOB_가이드.pdf 파일이 업로드되었습니다.',
                'time_ago': '방금 전'
            },
            {
                'icon': '🔍',
                'title': '검색 실행',
                'title': '검색 실행',
                'description': '"API 사용법"에 대한 검색이 실행되었습니다.',
                'time_ago': '5분 전'
            },
            {
                'icon': '💬',
                'title': '채팅 메시지',
                'description': '새로운 채팅 메시지가 전송되었습니다.',
                'time_ago': '10분 전'
            },
            {
                'icon': '⚙️',
                'title': '설정 변경',
                'description': '검색 가중치 설정이 변경되었습니다.',
                'time_ago': '30분 전'
            },
            {
                'icon': '📊',
                'title': '통계 업데이트',
                'description': '일일 사용 통계가 업데이트되었습니다.',
                'time_ago': '1시간 전'
            }
        ]
    
    def add_activity(self, activity: Dict[str, Any]):
        """새로운 활동 추가"""
        self.activities.insert(0, activity)
        
        # 최대 100개까지만 유지
        if len(self.activities) > 100:
            self.activities = self.activities[:100]
    
    def get_activities_by_type(self, activity_type: str) -> List[Dict[str, Any]]:
        """활동 타입별로 필터링"""
        return [activity for activity in self.activities 
                if activity.get('type') == activity_type]

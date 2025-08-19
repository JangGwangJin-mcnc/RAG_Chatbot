#!/usr/bin/env python3
"""
테마 관리 모듈
다양한 테마와 색상 스키마 관리
"""

import streamlit as st
from typing import Dict, Any
from .css_loader import CSSLoader

class ThemeManager:
    """테마 관리 클래스"""
    
    def __init__(self):
        self.css_loader = CSSLoader()
        self.current_theme = "light"
        self.themes = {
            "light": {
                "name": "라이트 테마",
                "primary_color": "#1f77b4",
                "background_color": "#ffffff",
                "text_color": "#333333",
                "description": "밝고 깔끔한 기본 테마"
            },
            "dark": {
                "name": "다크 테마", 
                "primary_color": "#4fc3f7",
                "background_color": "#1a1a1a",
                "text_color": "#ffffff",
                "description": "눈의 피로를 줄이는 어두운 테마"
            },
            "blue": {
                "name": "블루 테마",
                "primary_color": "#1976d2",
                "background_color": "#f5f5f5",
                "text_color": "#212121",
                "description": "전문적이고 신뢰감 있는 파란색 테마"
            }
        }
    
    def apply_theme(self, theme_name: str) -> bool:
        """테마 적용"""
        if theme_name not in self.themes:
            return False
        
        self.current_theme = theme_name
        success = self.css_loader.load_theme(theme_name)
        
        if success:
            # 테마 정보를 세션에 저장
            st.session_state.current_theme = theme_name
            st.success(f"✅ {self.themes[theme_name]['name']}이 적용되었습니다.")
        
        return success
    
    def get_theme_colors(self, theme_name: str = None) -> Dict[str, str]:
        """테마 색상 정보 반환"""
        if theme_name is None:
            theme_name = self.current_theme
        
        return self.themes.get(theme_name, self.themes["light"])
    
    def show_theme_selector(self):
        """테마 선택기 표시"""
        st.sidebar.markdown("### 🎨 테마 선택")
        
        theme_names = [theme["name"] for theme in self.themes.values()]
        selected_theme = st.sidebar.selectbox(
            "테마를 선택하세요",
            theme_names,
            index=list(self.themes.keys()).index(self.current_theme)
        )
        
        # 선택된 테마 찾기
        for key, theme in self.themes.items():
            if theme["name"] == selected_theme:
                if key != self.current_theme:
                    self.apply_theme(key)
                break
    
    def get_available_themes(self) -> Dict[str, Dict[str, Any]]:
        """사용 가능한 테마 목록 반환"""
        return self.themes.copy()
    
    def get_current_theme_info(self) -> Dict[str, Any]:
        """현재 테마 정보 반환"""
        return self.themes.get(self.current_theme, self.themes["light"])
    
    def reset_to_default_theme(self) -> bool:
        """기본 테마로 리셋"""
        return self.apply_theme("light")

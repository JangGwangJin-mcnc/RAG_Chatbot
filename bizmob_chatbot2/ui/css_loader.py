#!/usr/bin/env python3
"""
CSS 로더 모듈
CSS 파일을 동적으로 로드하고 관리
"""

import os
import streamlit as st
from typing import List, Optional
from pathlib import Path

class CSSLoader:
    """CSS 파일 로더 클래스"""
    
    def __init__(self, css_dir: str = "static/css"):
        self.css_dir = Path(css_dir)
        self.loaded_css = set()
    
    def load_css_file(self, filename: str) -> bool:
        """단일 CSS 파일 로드"""
        try:
            css_path = self.css_dir / filename
            if not css_path.exists():
                st.warning(f"CSS 파일을 찾을 수 없습니다: {css_path}")
                return False
            
            with open(css_path, 'r', encoding='utf-8') as f:
                css_content = f.read()
            
            # CSS 적용
            st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
            self.loaded_css.add(filename)
            return True
            
        except Exception as e:
            st.error(f"CSS 파일 로드 실패: {e}")
            return False
    
    def load_multiple_css(self, filenames: List[str]) -> bool:
        """여러 CSS 파일 로드"""
        success_count = 0
        for filename in filenames:
            if self.load_css_file(filename):
                success_count += 1
        
        return success_count == len(filenames)
    
    def load_theme(self, theme_name: str = "light") -> bool:
        """테마 CSS 로드"""
        theme_file = f"themes/{theme_name}.css"
        return self.load_css_file(theme_file)
    
    def load_all_css(self) -> bool:
        """모든 CSS 파일 로드"""
        css_files = [
            "main.css",
            "chat.css", 
            "admin.css"
        ]
        return self.load_multiple_css(css_files)
    
    def get_loaded_css(self) -> set:
        """로드된 CSS 파일 목록 반환"""
        return self.loaded_css.copy()
    
    def reload_css(self, filename: str) -> bool:
        """CSS 파일 재로드"""
        if filename in self.loaded_css:
            self.loaded_css.remove(filename)
        return self.load_css_file(filename)

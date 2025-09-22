#!/usr/bin/env python3
"""
파일 서비스 모듈
파일 업로드, 처리, 관리 관련 비즈니스 로직
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

class FileService:
    """파일 서비스 클래스"""
    
    def __init__(self, upload_dir: str = "./uploads"):
        self.upload_dir = Path(upload_dir)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """필요한 디렉토리들 생성"""
        directories = [
            self.upload_dir / "documents",
            self.upload_dir / "images", 
            self.upload_dir / "code",
            self.upload_dir / "data",
            self.upload_dir / "temp"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _get_file_type(self, filename: str) -> str:
        """파일 확장자로부터 파일 타입 반환"""
        ext = Path(filename).suffix.lower()
        if ext in ['.pdf', '.docx', '.doc', '.pptx', '.ppt']:
            return 'document'
        elif ext in ['.xlsx', '.xls', '.csv']:
            return 'data'
        elif ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
            return 'image'
        elif ext in ['.py', '.js', '.html', '.css', '.java', '.cpp', '.c']:
            return 'code'
        else:
            return 'document'
    
    def _validate_file(self, file) -> bool:
        """파일 검증 - 기본적으로 모든 파일 허용"""
        try:
            # 파일 크기 제한 (100MB)
            if len(file.getbuffer()) > 100 * 1024 * 1024:
                return False
            return True
        except:
            return False
    
    def upload_file(self, file, user_id: str = None) -> Dict[str, Any]:
        """파일 업로드 처리"""
        try:
            # 파일 검증
            if not self._validate_file(file):
                return {
                    'success': False,
                    'error': '파일 크기가 너무 크거나 지원하지 않는 형식입니다.'
                }
            
            # 파일 타입별 분류
            file_type = self._get_file_type(file.name)
            target_dir = self._get_target_directory(file_type)
            
            # 파일 저장
            file_path = target_dir / file.name
            with open(file_path, 'wb') as f:
                f.write(file.getbuffer())
            
            # 메타데이터 생성
            metadata = {
                'filename': file.name,
                'file_type': file_type,
                'file_size': len(file.getbuffer()),
                'upload_path': str(file_path),
                'user_id': user_id,
                'uploaded_at': self._get_timestamp()
            }
            
            logger.info(f"파일 업로드 완료: {file.name} -> {file_path}")
            
            return {
                'success': True,
                'file_path': str(file_path),
                'metadata': metadata
            }
            
        except Exception as e:
            logger.error(f"파일 업로드 실패: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _get_target_directory(self, file_type: str) -> Path:
        """파일 타입에 따른 대상 디렉토리 반환"""
        type_mapping = {
            'document': self.upload_dir / "documents",
            'image': self.upload_dir / "images",
            'code': self.upload_dir / "code",
            'data': self.upload_dir / "data"
        }
        return type_mapping.get(file_type, self.upload_dir / "temp")
    
    def get_file_list(self, file_type: str = None, user_id: str = None) -> List[Dict[str, Any]]:
        """파일 목록 조회"""
        try:
            files = []
            search_dir = self.upload_dir
            
            if file_type:
                search_dir = self._get_target_directory(file_type)
            
            for file_path in search_dir.rglob('*'):
                if file_path.is_file():
                    file_info = {
                        'name': file_path.name,
                        'path': str(file_path),
                        'size': file_path.stat().st_size,
                        'modified': file_path.stat().st_mtime,
                        'type': self._get_file_type(file_path.name)
                    }
                    files.append(file_info)
            
            return files
            
        except Exception as e:
            logger.error(f"파일 목록 조회 실패: {e}")
            return []
    
    def delete_file(self, file_path: str, user_id: str = None) -> bool:
        """파일 삭제"""
        try:
            path = Path(file_path)
            if path.exists() and path.is_file():
                path.unlink()
                logger.info(f"파일 삭제 완료: {file_path}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"파일 삭제 실패: {e}")
            return False
    
    def _get_timestamp(self) -> str:
        """현재 타임스탬프 반환"""
        return datetime.now().isoformat()

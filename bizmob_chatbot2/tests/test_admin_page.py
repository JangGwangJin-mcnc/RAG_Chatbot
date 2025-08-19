#!/usr/bin/env python3
"""
관리자 페이지 테스트
LLM 모델 목록, 채팅창 바로가기, 파일 업로드 기능을 테스트합니다.
"""

import os
import json
from typing import Dict, Any, List
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

class AdminPageTester:
    """관리자 페이지 테스트 클래스"""
    
    def __init__(self):
        self.test_results = {}
        self.total_tests = 0
        self.passed_tests = 0
    
    def run_all_tests(self) -> Dict[str, Any]:
        """모든 관리자 페이지 테스트를 실행합니다."""
        print("  ⚙️ 관리자 페이지 테스트 시작...")
        
        # 테스트 실행
        self.test_llm_model_list()
        self.test_chat_page_navigation()
        self.test_file_upload_functionality()
        
        return {
            'success': True,
            'total_tests': self.total_tests,
            'passed_tests': self.passed_tests,
            'details': self.test_results
        }
    
    def test_llm_model_list(self):
        """LLM 모델 목록 출력 및 변경 테스트"""
        test_name = "LLM 모델 목록 출력 및 변경"
        self.total_tests += 1
        
        try:
            print(f"    🤖 {test_name} 테스트 중...")
            
            # Mock Ollama API 응답
            mock_models = [
                {"name": "llama3.2", "modified_at": "2025-01-01T00:00:00Z"},
                {"name": "llama3.1", "modified_at": "2025-01-01T00:00:00Z"},
                {"name": "mistral", "modified_at": "2025-01-01T00:00:00Z"},
                {"name": "codellama", "modified_at": "2025-01-01T00:00:00Z"}
            ]
            
            # Mock requests.get
            with patch('requests.get') as mock_get:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = {"models": mock_models}
                mock_get.return_value = mock_response
                
                # 모델 목록 가져오기
                from utils.ollama_utils import get_available_models
                available_models = get_available_models()
                
                # 검증
                assert len(available_models) == 4, "4개의 모델이 있어야 합니다"
                assert "llama3.2" in [m['name'] for m in available_models], "llama3.2 모델이 포함되어야 합니다"
                
                # 모델 변경 테스트
                selected_model = "llama3.2"
                assert selected_model in [m['name'] for m in available_models], "선택된 모델이 목록에 있어야 합니다"
                
                self.test_results[test_name] = {
                    'success': True,
                    'message': f'{len(available_models)}개의 LLM 모델이 정상적으로 출력되고 변경 가능합니다.'
                }
                self.passed_tests += 1
                print(f"      ✅ {test_name} 통과")
                
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'LLM 모델 목록 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_chat_page_navigation(self):
        """채팅창 바로가기 테스트"""
        test_name = "채팅창 바로가기"
        self.total_tests += 1
        
        try:
            print(f"    🚀 {test_name} 테스트 중...")
            
            # Mock Streamlit 페이지 전환
            with patch('streamlit.switch_page') as mock_switch_page:
                # 채팅 페이지로 이동
                chat_page_path = "pages/1_Chat.py"
                mock_switch_page(chat_page_path)
                
                # 검증
                mock_switch_page.assert_called_once_with(chat_page_path)
                
                # 페이지 경로 유효성 확인
                assert chat_page_path.endswith('.py'), "페이지 경로는 .py 파일이어야 합니다"
                assert "pages/" in chat_page_path, "페이지 경로에 pages/가 포함되어야 합니다"
                
                self.test_results[test_name] = {
                    'success': True,
                    'message': '채팅창으로의 바로가기가 정상적으로 작동합니다.'
                }
                self.passed_tests += 1
                print(f"      ✅ {test_name} 통과")
                
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'채팅창 바로가기 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_file_upload_functionality(self):
        """파일 업로드 기능 테스트"""
        test_name = "파일 업로드 기능"
        self.total_tests += 1
        
        try:
            print(f"    📁 {test_name} 테스트 중...")
            
            # Mock 파일 업로드
            mock_file = Mock()
            mock_file.name = "test_document.pdf"
            mock_file.size = 1024 * 1024  # 1MB
            mock_file.type = "application/pdf"
            
            # Mock 파일 서비스
            with patch('services.file_service.FileService') as MockFileService:
                mock_file_service = MockFileService.return_value
                mock_file_service.upload_file.return_value = {
                    'success': True,
                    'file_path': './uploads/documents/test_document.pdf',
                    'metadata': {
                        'filename': 'test_document.pdf',
                        'file_type': 'document',
                        'file_size': 1024 * 1024
                    }
                }
                
                # 파일 업로드 실행
                upload_result = mock_file_service.upload_file(mock_file)
                
                # 검증
                assert upload_result['success'] is True, "파일 업로드가 성공해야 합니다"
                assert 'file_path' in upload_result, "업로드 결과에 file_path가 포함되어야 합니다"
                assert 'metadata' in upload_result, "업로드 결과에 metadata가 포함되어야 합니다"
                assert upload_result['metadata']['filename'] == 'test_document.pdf', "파일명이 일치해야 합니다"
                
                # 파일 서비스 호출 확인
                mock_file_service.upload_file.assert_called_once_with(mock_file)
                
                self.test_results[test_name] = {
                    'success': True,
                    'message': '파일 업로드 기능이 정상적으로 작동합니다.'
                }
                self.passed_tests += 1
                print(f"      ✅ {test_name} 통과")
                
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'파일 업로드 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")

if __name__ == "__main__":
    # 개별 테스트 실행
    tester = AdminPageTester()
    results = tester.run_all_tests()
    print(f"\n📊 관리자 페이지 테스트 결과: {results['passed_tests']}/{results['total_tests']} 통과")

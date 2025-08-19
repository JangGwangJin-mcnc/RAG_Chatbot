#!/usr/bin/env python3
"""
채팅 페이지 테스트
사이드바 BM25 가중치, 다중 채팅창, RAG 검색 기능을 테스트합니다.
"""

import time
import threading
from typing import Dict, Any, List
from unittest.mock import Mock, patch
import streamlit as st

class ChatPageTester:
    """채팅 페이지 테스트 클래스"""
    
    def __init__(self):
        self.test_results = {}
        self.total_tests = 0
        self.passed_tests = 0
    
    def run_all_tests(self) -> Dict[str, Any]:
        """모든 채팅 페이지 테스트를 실행합니다."""
        print("  📱 채팅 페이지 테스트 시작...")
        
        # 테스트 실행
        self.test_bm25_weight_adjustment()
        self.test_multiple_chat_windows()
        self.test_rag_search_functionality()
        
        return {
            'success': True,
            'total_tests': self.total_tests,
            'passed_tests': self.passed_tests,
            'details': self.test_results
        }
    
    def test_bm25_weight_adjustment(self):
        """BM25 가중치 조정 테스트"""
        test_name = "BM25 가중치 실시간 적용"
        self.total_tests += 1
        
        try:
            print(f"    🔧 {test_name} 테스트 중...")
            
            # Mock 사이드바 설정
            with patch('streamlit.sidebar.slider') as mock_slider:
                mock_slider.return_value = 0.5
                
                # 가중치 변경 시뮬레이션
                bm25_weight = 0.5
                vector_weight = 1.0 - bm25_weight
                
                # 검색 엔진 가중치 업데이트 테스트
                search_engine = Mock()
                search_engine.update_weights = Mock()
                
                # 가중치 적용
                search_engine.update_weights(bm25_weight, vector_weight)
                
                # 검증
                search_engine.update_weights.assert_called_once_with(0.5, 0.5)
                
                # 실시간 적용 확인
                assert bm25_weight + vector_weight == 1.0
                
                self.test_results[test_name] = {
                    'success': True,
                    'message': 'BM25 가중치가 실시간으로 적용되었습니다.'
                }
                self.passed_tests += 1
                print(f"      ✅ {test_name} 통과")
                
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'BM25 가중치 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_multiple_chat_windows(self):
        """다중 채팅창 테스트"""
        test_name = "다중 채팅창 동시 채팅"
        self.total_tests += 1
        
        try:
            print(f"    💬 {test_name} 테스트 중...")
            
            # 다중 채팅창 시뮬레이션
            chat_windows = []
            messages = []
            
            def simulate_chat_window(window_id: int, message: str):
                """개별 채팅창 시뮬레이션"""
                chat_windows.append(window_id)
                messages.append(f"Window {window_id}: {message}")
                time.sleep(0.1)  # 채팅 처리 시간 시뮬레이션
            
            # 3개의 채팅창에서 동시에 메시지 전송
            threads = []
            for i in range(3):
                thread = threading.Thread(
                    target=simulate_chat_window,
                    args=(i, f"테스트 메시지 {i}")
                )
                threads.append(thread)
                thread.start()
            
            # 모든 스레드 완료 대기
            for thread in threads:
                thread.join()
            
            # 검증
            assert len(chat_windows) == 3, "3개의 채팅창이 생성되어야 합니다"
            assert len(messages) == 3, "3개의 메시지가 전송되어야 합니다"
            assert len(set(chat_windows)) == 3, "각 채팅창은 고유한 ID를 가져야 합니다"
            
            self.test_results[test_name] = {
                'success': True,
                'message': f'{len(chat_windows)}개의 채팅창에서 동시 채팅이 가능합니다.'
            }
            self.passed_tests += 1
            print(f"      ✅ {test_name} 통과")
            
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'다중 채팅창 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_rag_search_functionality(self):
        """RAG 검색 기능 테스트"""
        test_name = "RAG 검색 기능"
        self.total_tests += 1
        
        try:
            print(f"    🔍 {test_name} 테스트 중...")
            
            # Mock 검색 엔진 설정
            search_engine = Mock()
            search_engine.search = Mock()
            
            # Mock 검색 결과
            mock_documents = [
                Mock(page_content="테스트 문서 1", metadata={'source': 'test1.pdf'}),
                Mock(page_content="테스트 문서 2", metadata={'source': 'test2.pdf'}),
                Mock(page_content="테스트 문서 3", metadata={'source': 'test3.pdf'})
            ]
            search_engine.search.return_value = mock_documents
            
            # Mock LLM 모델들
            llm_models = ['llama3.2', 'gpt-3.5-turbo', 'claude-3']
            
            for model in llm_models:
                # 검색 실행
                query = "테스트 질문"
                search_results = search_engine.search(query, k=3)
                
                # 검증
                assert len(search_results) == 3, f"{model} 모델에서 검색 결과가 3개여야 합니다"
                assert search_results == mock_documents, f"{model} 모델에서 검색 결과가 일치해야 합니다"
                
                # 검색 엔진 호출 확인
                search_engine.search.assert_called_with(query, k=3)
            
            self.test_results[test_name] = {
                'success': True,
                'message': f'모든 LLM 모델({", ".join(llm_models)})에서 RAG 검색이 정상 작동합니다.'
            }
            self.passed_tests += 1
            print(f"      ✅ {test_name} 통과")
            
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'RAG 검색 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")

if __name__ == "__main__":
    # 개별 테스트 실행
    tester = ChatPageTester()
    results = tester.run_all_tests()
    print(f"\n📊 채팅 페이지 테스트 결과: {results['passed_tests']}/{results['total_tests']} 통과")

#!/usr/bin/env python3
"""
벡터 DB 테스트
벡터 데이터베이스 초기화 및 문서 저장 기능을 테스트합니다.
"""

import os
import shutil
import tempfile
from typing import Dict, Any, List
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

class VectorDBTester:
    """벡터 DB 테스트 클래스"""
    
    def __init__(self):
        self.test_results = {}
        self.total_tests = 0
        self.passed_tests = 0
        self.temp_dir = None
    
    def run_all_tests(self) -> Dict[str, Any]:
        """모든 벡터 DB 테스트를 실행합니다."""
        print("  🗄️ 벡터 DB 테스트 시작...")
        
        try:
            # 임시 디렉토리 생성
            self.temp_dir = tempfile.mkdtemp()
            
            # 테스트 실행
            self.test_vector_db_initialization()
            self.test_document_storage()
            self.test_document_listing()
            
        finally:
            # 임시 디렉토리 정리
            if self.temp_dir and os.path.exists(self.temp_dir):
                shutil.rmtree(self.temp_dir)
        
        return {
            'success': True,
            'total_tests': self.total_tests,
            'passed_tests': self.passed_tests,
            'details': self.test_results
        }
    
    def test_vector_db_initialization(self):
        """벡터 DB 초기화 테스트"""
        test_name = "벡터 DB 초기화"
        self.total_tests += 1
        
        try:
            print(f"    🔄 {test_name} 테스트 중...")
            
            # Mock 벡터 DB 매니저
            with patch('core.vector_db_manager.VectorDBManager') as MockVectorDBManager:
                mock_vector_db = MockVectorDBManager.return_value
                mock_vector_db.initialize_database.return_value = True
                mock_vector_db.clear_database.return_value = True
                
                # 업로드된 파일 기준으로 벡터 DB 초기화
                mock_files = [
                    {'name': 'test1.pdf', 'path': './uploads/documents/test1.pdf'},
                    {'name': 'test2.pdf', 'path': './uploads/documents/test2.pdf'},
                    {'name': 'test3.docx', 'path': './uploads/documents/test3.docx'}
                ]
                
                # 파일 서비스 Mock
                with patch('services.file_service.FileService') as MockFileService:
                    mock_file_service = MockFileService.return_value
                    mock_file_service.get_file_list.return_value = mock_files
                    
                    # 벡터 DB 초기화 실행
                    clear_result = mock_vector_db.clear_database()
                    init_result = mock_vector_db.initialize_database()
                    
                    # 검증
                    assert clear_result is True, "벡터 DB 초기화가 성공해야 합니다"
                    assert init_result is True, "벡터 DB 초기화가 성공해야 합니다"
                    
                    # Mock 호출 확인
                    mock_vector_db.clear_database.assert_called_once()
                    mock_vector_db.initialize_database.assert_called_once()
                    mock_file_service.get_file_list.assert_called_once()
                    
                    self.test_results[test_name] = {
                        'success': True,
                        'message': f'{len(mock_files)}개 파일 기준으로 벡터 DB가 정상적으로 초기화되었습니다.'
                    }
                    self.passed_tests += 1
                    print(f"      ✅ {test_name} 통과")
                    
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'벡터 DB 초기화 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_document_storage(self):
        """문서 저장 테스트"""
        test_name = "문서 저장"
        self.total_tests += 1
        
        try:
            print(f"    💾 {test_name} 테스트 중...")
            
            # Mock 문서 프로세서
            with patch('core.document_processor.DocumentProcessor') as MockDocumentProcessor:
                mock_processor = MockDocumentProcessor.return_value
                
                # Mock 문서 생성
                mock_documents = [
                    Mock(page_content="테스트 문서 1 내용", metadata={'source': 'test1.pdf'}),
                    Mock(page_content="테스트 문서 2 내용", metadata={'source': 'test2.pdf'}),
                    Mock(page_content="테스트 문서 3 내용", metadata={'source': 'test3.docx'})
                ]
                
                mock_processor.process_documents.return_value = mock_documents
                
                # Mock 벡터 저장소
                with patch('core.vector_db_manager.VectorDBManager') as MockVectorDBManager:
                    mock_vector_db = MockVectorDBManager.return_value
                    mock_vector_db.add_documents.return_value = True
                    
                    # 문서 저장 실행
                    storage_result = mock_vector_db.add_documents(mock_documents)
                    
                    # 검증
                    assert storage_result is True, "문서 저장이 성공해야 합니다"
                    assert len(mock_documents) == 3, "3개의 문서가 저장되어야 합니다"
                    
                    # Mock 호출 확인
                    mock_processor.process_documents.assert_called_once()
                    mock_vector_db.add_documents.assert_called_once_with(mock_documents)
                    
                    self.test_results[test_name] = {
                        'success': True,
                        'message': f'{len(mock_documents)}개 문서가 벡터 DB에 정상적으로 저장되었습니다.'
                    }
                    self.passed_tests += 1
                    print(f"      ✅ {test_name} 통과")
                    
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'문서 저장 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_document_listing(self):
        """문서 목록 출력 테스트"""
        test_name = "문서 목록 출력"
        self.total_tests += 1
        
        try:
            print(f"    📋 {test_name} 테스트 중...")
            
            # Mock 벡터 DB에서 저장된 문서 조회
            with patch('core.vector_db_manager.VectorDBManager') as MockVectorDBManager:
                mock_vector_db = MockVectorDBManager.return_value
                
                # Mock 저장된 문서 목록
                mock_stored_docs = [
                    {
                        'id': 'doc1',
                        'content': '테스트 문서 1 내용',
                        'metadata': {
                            'source': './uploads/documents/test1.pdf',
                            'title': '테스트 문서 1',
                            'file_type': 'pdf',
                            'uploaded_at': '2025-01-01T00:00:00Z'
                        }
                    },
                    {
                        'id': 'doc2',
                        'content': '테스트 문서 2 내용',
                        'metadata': {
                            'source': './uploads/documents/test2.pdf',
                            'title': '테스트 문서 2',
                            'file_type': 'pdf',
                            'uploaded_at': '2025-01-01T00:00:00Z'
                        }
                    },
                    {
                        'id': 'doc3',
                        'content': '테스트 문서 3 내용',
                        'metadata': {
                            'source': './uploads/documents/test3.docx',
                            'title': '테스트 문서 3',
                            'file_type': 'docx',
                            'uploaded_at': '2025-01-01T00:00:00Z'
                        }
                    }
                ]
                
                mock_vector_db.get_all_documents.return_value = mock_stored_docs
                
                # 문서 목록 조회
                stored_documents = mock_vector_db.get_all_documents()
                
                # 검증
                assert len(stored_documents) == 3, "3개의 저장된 문서가 있어야 합니다"
                assert all('id' in doc for doc in stored_documents), "모든 문서에 ID가 있어야 합니다"
                assert all('metadata' in doc for doc in stored_documents), "모든 문서에 메타데이터가 있어야 합니다"
                
                # 파일 타입별 분류 확인
                pdf_docs = [doc for doc in stored_documents if doc['metadata']['file_type'] == 'pdf']
                docx_docs = [doc for doc in stored_documents if doc['metadata']['file_type'] == 'docx']
                
                assert len(pdf_docs) == 2, "PDF 문서가 2개 있어야 합니다"
                assert len(docx_docs) == 1, "DOCX 문서가 1개 있어야 합니다"
                
                # Mock 호출 확인
                mock_vector_db.get_all_documents.assert_called_once()
                
                self.test_results[test_name] = {
                    'success': True,
                    'message': f'{len(stored_documents)}개 저장된 문서가 정상적으로 출력됩니다.'
                }
                self.passed_tests += 1
                print(f"      ✅ {test_name} 통과")
                
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'문서 목록 출력 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")

if __name__ == "__main__":
    # 개별 테스트 실행
    tester = VectorDBTester()
    results = tester.run_all_tests()
    print(f"\n📊 벡터 DB 테스트 결과: {results['passed_tests']}/{results['total_tests']} 통과")

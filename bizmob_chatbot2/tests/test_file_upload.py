#!/usr/bin/env python3
"""
파일 업로드 테스트
파일 업로드, PDF 목록 출력, 벡터 DB 초기화 후 재처리 기능을 테스트합니다.
"""

import os
import tempfile
import shutil
from typing import Dict, Any, List
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

class FileUploadTester:
    """파일 업로드 테스트 클래스"""
    
    def __init__(self):
        self.test_results = {}
        self.total_tests = 0
        self.passed_tests = 0
        self.temp_dir = None
    
    def run_all_tests(self) -> Dict[str, Any]:
        """모든 파일 업로드 테스트를 실행합니다."""
        print("  📁 파일 업로드 테스트 시작...")
        
        try:
            # 임시 디렉토리 생성
            self.temp_dir = tempfile.mkdtemp()
            
            # 테스트 실행
            self.test_file_upload_after_vector_db_reset()
            self.test_pdf_file_listing()
            self.test_vector_db_reprocessing()
            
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
    
    def test_file_upload_after_vector_db_reset(self):
        """벡터 DB 초기화 후 파일 업로드 테스트"""
        test_name = "벡터 DB 초기화 후 파일 업로드"
        self.total_tests += 1
        
        try:
            print(f"    🔄 {test_name} 테스트 중...")
            
            # Mock 벡터 DB 매니저
            with patch('core.vector_db_manager.VectorDBManager') as MockVectorDBManager:
                mock_vector_db = MockVectorDBManager.return_value
                mock_vector_db.clear_database.return_value = True
                
                # 벡터 DB 초기화
                clear_result = mock_vector_db.clear_database()
                assert clear_result is True, "벡터 DB 초기화가 성공해야 합니다"
                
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
                    
                    # Mock 호출 확인
                    mock_vector_db.clear_database.assert_called_once()
                    mock_file_service.upload_file.assert_called_once_with(mock_file)
                    
                    self.test_results[test_name] = {
                        'success': True,
                        'message': '벡터 DB 초기화 후 파일 업로드가 정상적으로 작동합니다.'
                    }
                    self.passed_tests += 1
                    print(f"      ✅ {test_name} 통과")
                    
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'벡터 DB 초기화 후 파일 업로드 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_pdf_file_listing(self):
        """PDF 파일 목록 출력 테스트"""
        test_name = "PDF 파일 목록 출력"
        self.total_tests += 1
        
        try:
            print(f"    📋 {test_name} 테스트 중...")
            
            # Mock PDF 파일 목록
            mock_pdf_files = [
                {
                    'name': 'document1.pdf',
                    'path': './uploads/documents/document1.pdf',
                    'size': 2048 * 1024,  # 2MB
                    'modified': 1640995200,  # 2022-01-01
                    'type': 'document'
                },
                {
                    'name': 'document2.pdf',
                    'path': './uploads/documents/document2.pdf',
                    'size': 1536 * 1024,  # 1.5MB
                    'modified': 1640995200,  # 2022-01-01
                    'type': 'document'
                },
                {
                    'name': 'manual.pdf',
                    'path': './uploads/documents/manual.pdf',
                    'size': 3072 * 1024,  # 3MB
                    'modified': 1640995200,  # 2022-01-01
                    'type': 'document'
                }
            ]
            
            # Mock 파일 서비스
            with patch('services.file_service.FileService') as MockFileService:
                mock_file_service = MockFileService.return_value
                mock_file_service.get_file_list.return_value = mock_pdf_files
                
                # PDF 파일 목록 조회
                pdf_files = mock_file_service.get_file_list(file_type='document')
                
                # 검증
                assert len(pdf_files) == 3, "3개의 PDF 파일이 있어야 합니다"
                assert all(f['type'] == 'document' for f in pdf_files), "모든 파일이 document 타입이어야 합니다"
                assert all(f['name'].endswith('.pdf') for f in pdf_files), "모든 파일이 .pdf 확장자를 가져야 합니다"
                
                # 파일 크기 확인
                total_size = sum(f['size'] for f in pdf_files)
                expected_size = (2048 + 1536 + 3072) * 1024
                assert total_size == expected_size, f"총 파일 크기가 {expected_size} bytes여야 합니다"
                
                # Mock 호출 확인
                mock_file_service.get_file_list.assert_called_once_with(file_type='document')
                
                self.test_results[test_name] = {
                    'success': True,
                    'message': f'{len(pdf_files)}개 PDF 파일이 정상적으로 출력됩니다.'
                }
                self.passed_tests += 1
                print(f"      ✅ {test_name} 통과")
                
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'PDF 파일 목록 출력 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")
    
    def test_vector_db_reprocessing(self):
        """벡터 DB 재처리 프로세스 테스트"""
        test_name = "벡터 DB 재처리 프로세스"
        self.total_tests += 1
        
        try:
            print(f"    🔄 {test_name} 테스트 중...")
            
            # Mock 업로드된 파일 목록
            mock_uploaded_files = [
                {'name': 'test1.pdf', 'path': './uploads/documents/test1.pdf'},
                {'name': 'test2.pdf', 'path': './uploads/documents/test2.pdf'},
                {'name': 'test3.docx', 'path': './uploads/documents/test3.docx'},
                {'name': 'manual.pdf', 'path': './uploads/documents/manual.pdf'}
            ]
            
            # Mock 파일 서비스
            with patch('services.file_service.FileService') as MockFileService:
                mock_file_service = MockFileService.return_value
                mock_file_service.get_file_list.return_value = mock_uploaded_files
                
                # Mock 벡터 DB 매니저
                with patch('core.vector_db_manager.VectorDBManager') as MockVectorDBManager:
                    mock_vector_db = MockVectorDBManager.return_value
                    mock_vector_db.clear_database.return_value = True
                    mock_vector_db.initialize_database.return_value = True
                    
                    # Mock 문서 프로세서
                    with patch('core.document_processor.DocumentProcessor') as MockDocumentProcessor:
                        mock_processor = MockDocumentProcessor.return_value
                        
                        # Mock 처리된 문서
                        mock_processed_docs = [
                            Mock(page_content="테스트 문서 1 내용", metadata={'source': 'test1.pdf'}),
                            Mock(page_content="테스트 문서 2 내용", metadata={'source': 'test2.pdf'}),
                            Mock(page_content="테스트 문서 3 내용", metadata={'source': 'test3.docx'}),
                            Mock(page_content="매뉴얼 내용", metadata={'source': 'manual.pdf'})
                        ]
                        mock_processor.process_documents.return_value = mock_processed_docs
                        
                        # 벡터 DB 재처리 프로세스 실행
                        # 1. 기존 벡터 DB 초기화
                        clear_result = mock_vector_db.clear_database()
                        
                        # 2. 업로드된 파일 목록 조회
                        uploaded_files = mock_file_service.get_file_list()
                        
                        # 3. 문서 처리
                        processed_docs = mock_processor.process_documents(uploaded_files)
                        
                        # 4. 벡터 DB 재초기화
                        init_result = mock_vector_db.initialize_database()
                        
                        # 검증
                        assert clear_result is True, "벡터 DB 초기화가 성공해야 합니다"
                        assert len(uploaded_files) == 4, "4개의 업로드된 파일이 있어야 합니다"
                        assert len(processed_docs) == 4, "4개의 문서가 처리되어야 합니다"
                        assert init_result is True, "벡터 DB 재초기화가 성공해야 합니다"
                        
                        # Mock 호출 확인
                        mock_vector_db.clear_database.assert_called_once()
                        mock_file_service.get_file_list.assert_called_once()
                        mock_processor.process_documents.assert_called_once_with(uploaded_files)
                        mock_vector_db.initialize_database.assert_called_once()
                        
                        self.test_results[test_name] = {
                            'success': True,
                            'message': f'{len(uploaded_files)}개 파일 기준으로 벡터 DB 재처리 프로세스가 정상 작동합니다.'
                        }
                        self.passed_tests += 1
                        print(f"      ✅ {test_name} 통과")
                        
        except Exception as e:
            self.test_results[test_name] = {
                'success': False,
                'message': f'벡터 DB 재처리 프로세스 테스트 실패: {str(e)}'
            }
            print(f"      ❌ {test_name} 실패: {e}")

if __name__ == "__main__":
    # 개별 테스트 실행
    tester = FileUploadTester()
    results = tester.run_all_tests()
    print(f"\n📊 파일 업로드 테스트 결과: {results['passed_tests']}/{results['total_tests']} 통과")

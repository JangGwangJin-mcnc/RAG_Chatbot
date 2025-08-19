#!/usr/bin/env python3
"""
문서 처리 모듈
파일 업로드, 문서 로딩, 청킹, 메타데이터 추출 등을 담당
"""

import os
import logging
import fitz  # PyMuPDF
from pptx import Presentation
from docx import Document as DocxDocument
from typing import List, Dict, Any, Optional
from langchain_core.documents.base import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from datetime import datetime

logger = logging.getLogger(__name__)

# 외부 소스 확장자 리스트 상수 선언
EXTERNAL_SOURCE_EXTS = [
    ".py", ".js", ".scss", ".ts", ".vue", ".md", ".txt", ".rst", ".json", ".yaml", ".yml"
]

class DocumentProcessor:
    """문서 처리 전담 클래스"""
    
    def __init__(self, chunk_size: int = 800, overlap: int = 120):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
        )
    
    def get_supported_file_types(self) -> dict:
        """지원하는 파일 형식과 설명을 반환"""
        return {
            'pdf': 'PDF 문서 (.pdf)',
            'xlsx': 'Excel 스프레드시트 (.xlsx)',
            'xls': 'Excel 스프레드시트 (.xls)',
            'pptx': 'PowerPoint 프레젠테이션 (.pptx)',
            'ppt': 'PowerPoint 프레젠테이션 (.ppt)',
            'docx': 'Word 문서 (.docx)',
            'doc': 'Word 문서 (.doc)'
        }
    
    def load_pdf_document(self, file_path: str) -> List[Document]:
        """PDF 문서 로드"""
        try:
            doc = fitz.open(file_path)
            documents = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                if text.strip():
                    doc_obj = Document(
                        page_content=text,
                        metadata={
                            'source': file_path,
                            'page': page_num + 1,
                            'file_type': 'pdf',
                            'kind': 'text'
                        }
                    )
                    documents.append(doc_obj)
            
            doc.close()
            logger.info(f"PDF 문서 로드 완료: {file_path} ({len(documents)}페이지)")
            return documents
            
        except Exception as e:
            logger.error(f"PDF 문서 로드 실패: {file_path}, 오류: {e}")
            return []
    
    def load_pptx_document(self, file_path: str) -> List[Document]:
        """PowerPoint 문서 로드"""
        try:
            prs = Presentation(file_path)
            documents = []
            
            for slide_num, slide in enumerate(prs.slides):
                text = ""
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"
                
                if text.strip():
                    doc_obj = Document(
                        page_content=text,
                        metadata={
                            'source': file_path,
                            'slide': slide_num + 1,
                            'file_type': 'pptx',
                            'kind': 'text'
                        }
                    )
                    documents.append(doc_obj)
            
            logger.info(f"PowerPoint 문서 로드 완료: {file_path} ({len(documents)}슬라이드)")
            return documents
            
        except Exception as e:
            logger.error(f"PowerPoint 문서 로드 실패: {file_path}, 오류: {e}")
            return []
    
    def load_docx_document(self, file_path: str) -> List[Document]:
        """Word 문서 로드"""
        try:
            doc = DocxDocument(file_path)
            documents = []
            
            # 전체 텍스트 추출
            full_text = ""
            for paragraph in doc.paragraphs:
                full_text += paragraph.text + "\n"
            
            if full_text.strip():
                doc_obj = Document(
                    page_content=full_text,
                    metadata={
                        'source': file_path,
                        'file_type': 'docx',
                        'kind': 'text'
                    }
                )
                documents.append(doc_obj)
            
            logger.info(f"Word 문서 로드 완료: {file_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Word 문서 로드 실패: {file_path}, 오류: {e}")
            return []
    
    def load_excel_document(self, file_path: str) -> List[Document]:
        """Excel 문서 로드"""
        try:
            import pandas as pd
            
            # Excel 파일의 모든 시트 읽기
            excel_file = pd.ExcelFile(file_path)
            documents = []
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                
                # 데이터프레임을 텍스트로 변환
                text = f"시트: {sheet_name}\n"
                text += df.to_string(index=False)
                
                if text.strip():
                    doc_obj = Document(
                        page_content=text,
                        metadata={
                            'source': file_path,
                            'sheet': sheet_name,
                            'file_type': 'excel',
                            'kind': 'table'
                        }
                    )
                    documents.append(doc_obj)
            
            logger.info(f"Excel 문서 로드 완료: {file_path} ({len(documents)}시트)")
            return documents
            
        except Exception as e:
            logger.error(f"Excel 문서 로드 실패: {file_path}, 오류: {e}")
            return []
    
    def load_code_document(self, file_path: str) -> List[Document]:
        """코드 파일 로드"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if content.strip():
                # 파일 확장자 추출
                file_ext = os.path.splitext(file_path)[1].lower()
                
                doc_obj = Document(
                    page_content=content,
                    metadata={
                        'source': file_path,
                        'file_type': file_ext[1:],  # .py -> py
                        'kind': 'code'
                    }
                )
                documents = [doc_obj]
                
                logger.info(f"코드 파일 로드 완료: {file_path}")
                return documents
            
            return []
            
        except Exception as e:
            logger.error(f"코드 파일 로드 실패: {file_path}, 오류: {e}")
            return []
    
    def process_documents(self, documents: List[Document]) -> List[Document]:
        """문서 전처리 및 청킹"""
        try:
            logger.info(f"문서 청킹 시작: {len(documents)}개 문서")
            
            # 청킹 실행
            chunked_documents = self.text_splitter.split_documents(documents)
            
            logger.info(f"문서 청킹 완료: {len(chunked_documents)}개 청크")
            return chunked_documents
            
        except Exception as e:
            logger.error(f"문서 청킹 실패: {e}")
            return documents
    
    def extract_metadata(self, document: Document) -> Dict[str, Any]:
        """메타데이터 추출 및 정규화"""
        metadata = document.metadata.copy()
        
        # 기본 메타데이터 추가
        if 'source' in metadata:
            metadata['filename'] = os.path.basename(metadata['source'])
            metadata['filepath'] = metadata['source']
        
        # 타임스탬프 추가
        metadata['processed_at'] = datetime.now().isoformat()
        
        return metadata

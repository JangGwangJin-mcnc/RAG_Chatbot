"""
벡터 DB 관리 모듈
"""

import streamlit as st
import os
import re
import pandas as pd
import json
import logging
from typing import List
from langchain_core.documents.base import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ChromaDB 텔레메트리 비활성화
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_ENABLED"] = "False"

# 로깅 설정
logger = logging.getLogger(__name__)

# 선택적 문서 로더 사용 (있으면 활용)
try:
    from core.document_processor import DocumentProcessor
except Exception:
    try:
        from .document_processor import DocumentProcessor
    except Exception:
        DocumentProcessor = None


class VectorDBManager:
    """벡터 DB 관리 클래스"""
    
    def __init__(self):
        # 구조적/시맨틱 병렬 전략 (요청: 800/200)
        self.structural_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.semantic_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def get_vector_db_path(self) -> str:
        """현재 선택된 AI 모델에 맞는 벡터DB 경로 반환"""
        ai_model = st.session_state.get('selected_model', 'hyperclovax')
        # 파일명에 사용할 수 없는 문자는 언더스코어로 대체
        safe_model = re.sub(r'[^a-zA-Z0-9_\-]', '_', ai_model)
        return f"bizmob_faiss_index_{safe_model}"

    def reset_vector_db(self) -> bool:
        """기존 벡터 인덱스 디렉토리 및 파일 삭제"""
        try:
            # 현재 디렉토리의 FAISS 인덱스 파일들도 함께 삭제
            current_dir_files = ['index.faiss', 'index.pkl']
            for file_name in current_dir_files:
                if os.path.exists(file_name):
                    try:
                        os.remove(file_name)
                        logger.info(f"파일 삭제 완료: {file_name}")
                    except Exception as e:
                        logger.warning(f"파일 삭제 실패: {file_name}, 오류: {e}")
            
            # 벡터 DB 디렉토리 삭제
            path = self.get_vector_db_path()
            if os.path.exists(path):
                logger.info(f"벡터 DB 디렉토리 삭제 시작: {path}")
                for root, dirs, files in os.walk(path, topdown=False):
                    for name in files:
                        try:
                            file_path = os.path.join(root, name)
                            os.remove(file_path)
                            logger.info(f"파일 삭제: {file_path}")
                        except Exception as e:
                            logger.warning(f"파일 삭제 실패: {file_path}, 오류: {e}")
                    for name in dirs:
                        try:
                            dir_path = os.path.join(root, name)
                            os.rmdir(dir_path)
                            logger.info(f"디렉토리 삭제: {dir_path}")
                        except Exception as e:
                            logger.warning(f"디렉토리 삭제 실패: {dir_path}, 오류: {e}")
                try:
                    os.rmdir(path)
                    logger.info(f"메인 디렉토리 삭제 완료: {path}")
                except Exception as e:
                    logger.warning(f"메인 디렉토리 삭제 실패: {path}, 오류: {e}")
            
            # 모델 정보 파일도 함께 삭제
            model_info_file = 'vector_db_model_info.json'
            if os.path.exists(model_info_file):
                try:
                    os.remove(model_info_file)
                    logger.info(f"모델 정보 파일 삭제 완료: {model_info_file}")
                except Exception as e:
                    logger.warning(f"모델 정보 파일 삭제 실패: {model_info_file}, 오류: {e}")
            
            logger.info("벡터 DB 삭제 작업 완료")
            return True
        except Exception as e:
            logger.error(f"벡터 DB 삭제 중 오류 발생: {e}")
            return False
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """문서를 청크로 분할 (문서별 구조적+시맨틱, 중복 제거)"""
        all_chunks: List[Document] = []
        seen = set()
        for doc in documents:
            # 구조적 분할
            structural_chunks = self.structural_splitter.split_documents([doc])
            for c in structural_chunks:
                key = (hash((c.page_content[:400] or "").strip()), c.metadata.get('source'), c.metadata.get('page'))
                if key in seen:
                    continue
                c.metadata['chunk_type'] = 'structural'
                c.metadata['chunk_strategy'] = 'structural_semantic'
                all_chunks.append(c)
                seen.add(key)

            # 시맨틱 분할 (간이 동작: 동일 분할기 사용, 유형만 표시)
            semantic_chunks = self.semantic_splitter.split_documents([doc])
            for c in semantic_chunks:
                key = (hash((c.page_content[:400] or "").strip()), c.metadata.get('source'), c.metadata.get('page'))
                if key in seen:
                    continue
                c.metadata['chunk_type'] = 'semantic'
                c.metadata['chunk_strategy'] = 'structural_semantic'
                all_chunks.append(c)
                seen.add(key)

        logger.info(f"청킹 완료: {len(all_chunks)}개 청크")
        return all_chunks

    def _existing_content_hashes(self) -> set:
        """기존 인덱스의 컨텐츠 해시 수집 (중복 추가 방지용)"""
        try:
            index_path = self.get_vector_db_path()
            if not os.path.exists(index_path):
                return set()
            selected_embedding = st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask')
            from langchain_huggingface import HuggingFaceEmbeddings
            import torch
            torch.set_num_threads(1)
            embeddings = HuggingFaceEmbeddings(
                model_name=selected_embedding,
                model_kwargs={'device': 'cpu', 'trust_remote_code': True},
                encode_kwargs={'normalize_embeddings': True}
            )
            vs = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
            hashes = set()
            for d in vs.docstore._dict.values():
                h = hash((d.page_content[:400] or "").strip())
                hashes.add(h)
            return hashes
        except Exception:
            return set()

    def filter_new_documents(self, documents: List[Document]) -> List[Document]:
        """기존 인덱스에 없는(중복 아닌) 문서만 필터링"""
        existing_hashes = self._existing_content_hashes()
        filtered: List[Document] = []
        for d in documents:
            h = hash((d.page_content[:400] or "").strip())
            if h in existing_hashes:
                continue
            filtered.append(d)
        logger.info(f"신규 문서 필터링: 입력 {len(documents)} -> 신규 {len(filtered)}")
        return filtered

    # 업로드 디렉토리 → 문서 로딩/초기화/증분 반영 유틸리티
    def _collect_upload_files(self, base_dir: str = "./uploads") -> List[str]:
        """업로드 디렉토리에서 파일 경로 수집"""
        paths: List[str] = []
        if not os.path.isdir(base_dir):
            return paths
        for sub in ["documents", "data", "code", "temp"]:
            d = os.path.join(base_dir, sub)
            if not os.path.isdir(d):
                continue
            for root, _, files in os.walk(d):
                for f in files:
                    paths.append(os.path.join(root, f))
        return paths

    def _load_documents_from_paths(self, paths: List[str]) -> List[Document]:
        docs: List[Document] = []
        if not paths:
            return docs
        dp = DocumentProcessor() if DocumentProcessor else None
        for p in paths:
            try:
                ext = os.path.splitext(p)[1].lower()
                if dp:
                    if ext == ".pdf":
                        docs.extend(dp.load_pdf_document(p))
                    elif ext in [".pptx", ".ppt"]:
                        docs.extend(dp.load_pptx_document(p))
                    elif ext in [".docx", ".doc"]:
                        docs.extend(dp.load_docx_document(p))
                    elif ext in [".xlsx", ".xls"]:
                        docs.extend(dp.load_excel_document(p))
                    elif ext in [".py", ".js", ".ts", ".html", ".css", ".java", ".cpp", ".c"]:
                        docs.extend(dp.load_code_document(p))
                    else:
                        # 일반 텍스트 로딩 시도
                        with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                            text = f.read()
                        if text.strip():
                            docs.append(Document(page_content=text, metadata={
                                'source': p,
                                'file_type': ext.lstrip('.'),
                                'kind': 'text'
                            }))
                else:
                    # Processor가 없으면 단순 텍스트 로딩 시도
                    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                        text = f.read()
                    if text.strip():
                        docs.append(Document(page_content=text, metadata={
                            'source': p,
                            'file_type': ext.lstrip('.'),
                            'kind': 'text'
                        }))
            except Exception as e:
                logger.warning(f"문서 로드 스킵: {p}, 이유: {e}")
        return docs

    def initialize_vector_db_from_uploads(self) -> bool:
        """업로드 디렉토리의 모든 문서를 기반으로 전체 초기화 (기존 인덱스 삭제)"""
        try:
            self.reset_vector_db()
            paths = self._collect_upload_files()
            docs = self._load_documents_from_paths(paths)
            if not docs:
                logger.error("업로드 디렉토리에서 로드된 문서가 없습니다.")
                return False
            chunks = self.chunk_documents(docs)
            return self.save_to_vector_store(chunks)
        except Exception as e:
            logger.error(f"업로드 기반 초기화 실패: {e}")
            return False

    def initialize_vector_db(self, documents: List[Document] = None) -> bool:
        """기존 initialize_vector_db() 호환성 메서드 (documents 인자 무시하고 업로드 디렉토리 사용)"""
        logger.info("initialize_vector_db() 호출됨 - 업로드 디렉토리 기반으로 초기화")
        return self.initialize_vector_db_from_uploads()
    
    def upsert_from_uploads(self) -> bool:
        """업로드 디렉토리의 문서를 증분 반영 (기존 인덱스 유지)"""
        try:
            paths = self._collect_upload_files()
            docs = self._load_documents_from_paths(paths)
            if not docs:
                logger.warning("업로드 디렉토리에서 로드된 문서가 없습니다.")
                return False
            chunks = self.chunk_documents(docs)
            new_chunks = self.filter_new_documents(chunks)
            if not new_chunks:
                logger.info("추가할 신규 청크가 없습니다.")
                return True
            return self.save_to_vector_store(new_chunks)
        except Exception as e:
            logger.error(f"증분 반영 실패: {e}")
            return False
    
    def save_to_vector_store(self, documents: List[Document]) -> bool:
        """문서를 벡터 스토어에 저장 (증분 업서트)

        - 인덱스가 존재하면 로드 후 add_documents (append)
        - 인덱스가 없으면 신규 생성
        - 저장 전 문서 메타데이터 보강(category 등)
        """
        try:
            # 임베딩 모델 로드 - 메타 텐서 오류 해결
            selected_embedding = st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask')
            
            # 메타 텐서 오류 해결을 위한 설정
            import torch
            torch.set_num_threads(1)
            
            embeddings = HuggingFaceEmbeddings(
                model_name=selected_embedding,
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': True
                },
                encode_kwargs={'normalize_embeddings': True}
            )
            
            logger.info(f"임베딩 모델 로딩 중: {selected_embedding}")
            index_path = self.get_vector_db_path()

            # 문서 메타데이터 보강 (카테고리 등)
            enhanced_documents = self._apply_basic_metadata(documents)

            # 인덱스가 존재하면 로드 후 추가, 없으면 생성
            if os.path.exists(index_path):
                logger.info("기존 벡터 인덱스 로드 후 문서 추가(append) 진행")
                vector_store = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
                vector_store.add_documents(enhanced_documents)
            else:
                logger.info("신규 벡터 인덱스 생성")
                vector_store = FAISS.from_documents(enhanced_documents, embedding=embeddings)

            # 저장
            vector_store.save_local(index_path)
            logger.info("벡터 데이터베이스 저장 완료 (증분 업서트)")
            return True
            
        except Exception as e:
            logger.error(f"벡터 데이터베이스 저장 실패: {str(e)}")
            return False

    def _apply_basic_metadata(self, documents: List[Document]) -> List[Document]:
        """기본 메타데이터 보강: category, chunk_strategy, chunk_type 등 최소 필드 보장"""
        enhanced: List[Document] = []
        for doc in documents:
            # 방어적 복사 없이 직접 메타데이터 보강 (LangChain Document는 dict 참조 가능)
            metadata = doc.metadata or {}
            if 'category' not in metadata:
                metadata['category'] = self._categorize(metadata.get('source', ''), doc.page_content)
            if 'chunk_strategy' not in metadata:
                metadata['chunk_strategy'] = metadata.get('chunk_strategy', 'default')
            if 'chunk_type' not in metadata:
                metadata['chunk_type'] = metadata.get('chunk_type', 'structural')
            doc.metadata = metadata
            enhanced.append(doc)
        return enhanced

    def _categorize(self, source: str, content: str) -> str:
        """간단 규칙 기반 카테고리 분류"""
        src = (source or '').lower()
        text = (content or '').lower()
        # 경로/파일명 힌트 우선
        if any(k in src for k in ['guide', 'getting_started', 'user_guide', 'developer_guide']):
            return 'guide'
        if any(k in src for k in ['api', 'reference']):
            return 'api_reference'
        if any(k in src for k in ['arch', 'architecture', 'design']):
            return 'architecture'

        # 내용 기반 보정
        if any(k in text for k in ['endpoint', 'request', 'response', 'swagger', 'api']):
            return 'api_reference'
        if any(k in text for k in ['아키텍처', 'architecture', 'diagram', 'topology']):
            return 'architecture'
        if any(k in text for k in ['코드', 'example', '샘플', 'class ', 'def ', 'function']):
            return 'code_explanation'
        if any(k in text for k in ['설치', '설정', 'config', 'setup', '가이드']):
            return 'guide'
        return 'general'
    
    def initialize_vector_db(self, documents: List[Document]) -> bool:
        """벡터 DB 초기화"""
        try:
            if not documents:
                logger.error("로드할 문서가 없습니다.")
                return False
            
            # 문서 청킹
            logger.info("문서를 청크로 분할하는 중...")
            chunked_documents = self.chunk_documents(documents)
            logger.info(f"{len(chunked_documents)}개의 청크로 분할 완료")
            
            # 벡터DB 저장
            logger.info("벡터 데이터베이스에 저장하는 중...")
            success = self.save_to_vector_store(chunked_documents)
            
            if success:
                # 성공적으로 초기화된 모델 정보를 파일에 저장
                try:
                    model_info = {
                        'ai_model': st.session_state.get('selected_model', 'hyperclovax'),
                        'embedding_model': st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask'),
                        'timestamp': pd.Timestamp.now().isoformat()
                    }
                    
                    with open('vector_db_model_info.json', 'w', encoding='utf-8') as f:
                        json.dump(model_info, f, ensure_ascii=False, indent=2)
                    
                    logger.info("모델 정보가 저장되었습니다.")
                except Exception as e:
                    logger.warning(f"모델 정보 저장 중 오류: {str(e)}")
            
            return success
            
        except Exception as e:
            logger.error(f"벡터 DB 초기화 실패: {str(e)}")
            return False
    
    def save_model_info(self):
        """모델 정보를 파일에 저장"""
        try:
            model_info = {
                'ai_model': st.session_state.get('selected_model', 'hyperclovax'),
                'embedding_model': st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask'),
                'timestamp': pd.Timestamp.now().isoformat()
            }
            
            with open('vector_db_model_info.json', 'w', encoding='utf-8') as f:
                json.dump(model_info, f, ensure_ascii=False, indent=2)
            
            logger.info("모델 정보가 저장되었습니다.")
        except Exception as e:
            logger.warning(f"모델 정보 저장 중 오류: {str(e)}")
    
    def check_vector_db_exists(self) -> bool:
        """벡터 DB가 존재하는지 확인"""
        vector_db_path = self.get_vector_db_path()
        return os.path.exists(vector_db_path)
    
    def load_saved_model_info(self) -> dict:
        """저장된 모델 정보 로드"""
        try:
            if os.path.exists('vector_db_model_info.json'):
                with open('vector_db_model_info.json', 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"모델 정보 로드 실패: {str(e)}")
        return {} 

    def get_vector_db_info(self) -> dict:
        """벡터 DB 정보 조회"""
        try:
            vector_db_path = self.get_vector_db_path()
            if not os.path.exists(vector_db_path):
                return {
                    'exists': False,
                    'path': vector_db_path,
                    'document_count': 0,
                    'index_size': 0
                }
            
            # 임베딩 모델 로드 - 메타 텐서 오류 해결
            selected_embedding = st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask')
            
            # 메타 텐서 오류 해결을 위한 설정
            import torch
            torch.set_num_threads(1)
            
            embeddings = HuggingFaceEmbeddings(
                model_name=selected_embedding,
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': True
                },
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # 벡터 스토어 로드
            vector_store = FAISS.load_local(vector_db_path, embeddings, allow_dangerous_deserialization=True)
            
            # 문서 개수 확인
            document_count = len(vector_store.docstore._dict)
            
            # 인덱스 크기 확인 (MB)
            index_size = 0
            if os.path.exists(vector_db_path):
                for root, dirs, files in os.walk(vector_db_path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        index_size += os.path.getsize(file_path)
                index_size = index_size / (1024 * 1024)  # MB로 변환
            
            return {
                'exists': True,
                'path': vector_db_path,
                'document_count': document_count,
                'index_size': index_size
            }
            
        except Exception as e:
            logger.error(f"벡터 DB 정보 조회 실패: {str(e)}")
            return {
                'exists': False,
                'path': self.get_vector_db_path(),
                'document_count': 0,
                'index_size': 0,
                'error': str(e)
            }
    
    def get_vector_db_samples(self, limit: int = 10) -> list:
        """벡터 DB에서 샘플 데이터 조회"""
        try:
            vector_db_path = self.get_vector_db_path()
            if not os.path.exists(vector_db_path):
                return []
            
            # 임베딩 모델 로드 - 메타 텐서 오류 해결
            selected_embedding = st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask')
            
            # 메타 텐서 오류 해결을 위한 설정
            import torch
            torch.set_num_threads(1)
            
            embeddings = HuggingFaceEmbeddings(
                model_name=selected_embedding,
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': True
                },
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # 벡터 스토어 로드
            vector_store = FAISS.load_local(vector_db_path, embeddings, allow_dangerous_deserialization=True)
            
            # 샘플 데이터 조회
            samples = []
            docstore = vector_store.docstore._dict
            
            for i, (doc_id, doc) in enumerate(docstore.items()):
                if i >= limit:
                    break
                
                # 문서 내용 일부 추출 (처음 200자)
                content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                
                samples.append({
                    'id': doc_id,
                    'content': content,
                    'metadata': doc.metadata,
                    'length': len(doc.page_content)
                })
            
            return samples
            
        except Exception as e:
            logger.error(f"벡터 DB 샘플 조회 실패: {str(e)}")
            return []
    
    def search_vector_db(self, query: str, k: int = 5) -> list:
        """벡터 DB에서 검색"""
        try:
            vector_db_path = self.get_vector_db_path()
            if not os.path.exists(vector_db_path):
                return []
            
            # 임베딩 모델 로드 - 메타 텐서 오류 해결
            selected_embedding = st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask')
            
            # 메타 텐서 오류 해결을 위한 설정
            import torch
            torch.set_num_threads(1)
            
            embeddings = HuggingFaceEmbeddings(
                model_name=selected_embedding,
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': True
                },
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # 벡터 스토어 로드
            vector_store = FAISS.load_local(vector_db_path, embeddings, allow_dangerous_deserialization=True)
            
            # 검색 실행
            results = vector_store.similarity_search(query, k=k)
            
            search_results = []
            for i, doc in enumerate(results):
                content = doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content
                search_results.append({
                    'rank': i + 1,
                    'content': content,
                    'metadata': doc.metadata,
                    'length': len(doc.page_content)
                })
            
            return search_results
            
        except Exception as e:
            logger.error(f"벡터 DB 검색 실패: {str(e)}")
            return [] 

    def get_embedding_model(self):
        """임베딩 모델 반환"""
        try:
            # 기본 임베딩 모델 설정
            model_name = "jhgan/ko-sroberta-multitask"
            
            embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': True
                },
                encode_kwargs={'normalize_embeddings': True}
            )
            
            logger.info(f"임베딩 모델 로드 완료: {model_name}")
            return embeddings
            
        except Exception as e:
            logger.error(f"임베딩 모델 로드 실패: {str(e)}")
            return None 
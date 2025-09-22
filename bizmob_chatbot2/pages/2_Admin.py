"""
bizMOB 챗봇 - 관리자 페이지
독립적으로 동작하는 관리자 인터페이스
"""

import streamlit as st
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import logging

# ChromaDB 텔레메트리 비활성화
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_ENABLED"] = "False"

# 현재 디렉토리를 Python 경로에 추가
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, current_dir)

# 로깅 설정
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 필요한 모듈들 import - 개별적으로 처리
IMPORT_SUCCESS = True
VectorDBManager = None

try:
    from core.vector_db_manager import VectorDBManager
except ImportError as e:
    logger.warning(f"VectorDBManager import 실패: {e}")
    st.warning(f"VectorDBManager import 실패: {e}")
    IMPORT_SUCCESS = False

try:
    # 실제로 존재하는 함수들만 import
    from ui.components import show_embedding_model_info
except ImportError as e:
    logger.warning(f"UI components import 실패: {e}")
    st.warning(f"UI components import 실패: {e}")
    IMPORT_SUCCESS = False

# FileService를 직접 정의하여 import 문제 해결
class FileService:
    """파일 서비스 클래스 - import 문제 해결을 위해 직접 정의"""
    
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
            
            return {
                'success': True,
                'file_path': str(file_path),
                'metadata': metadata
            }
            
        except Exception as e:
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
            return []
    
    def delete_file(self, file_path: str, user_id: str = None) -> bool:
        """파일 삭제"""
        try:
            path = Path(file_path)
            if path.exists() and path.is_file():
                path.unlink()
                return True
            return False
            
        except Exception as e:
            return False
    
    def _get_timestamp(self) -> str:
        """현재 타임스탬프 반환"""
        from datetime import datetime
        return datetime.now().isoformat()

# 전역 설정
HYBRID_SEARCH_CONFIG = {
    'bm25_weight': 0.4,
    'vector_weight': 0.6,
    'enable_reranking': True,
    'metadata_boost': True,
    'recency_boost': True,
    'initial_k': 8
}

# 대체 함수들 정의 (import 실패 시 사용)
def create_dummy_vector_db_manager():
    """VectorDBManager import 실패 시 사용할 더미 객체"""
    class DummyVectorDBManager:
        def check_vector_db_exists(self):
            return False
        def load_saved_model_info(self):
            return {}
        def initialize_vector_db(self):
            return False
    
    return DummyVectorDBManager()

def main():
    """관리자 페이지 메인 함수"""
    st.set_page_config(
        page_title="bizMOB 관리자",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("bizMOB 관리자 페이지")
    st.markdown("---")
    logger.info("관리자 페이지 로드")
    
    # import 상태 확인 및 서비스 인스턴스 생성
    if not IMPORT_SUCCESS:
        st.warning("일부 모듈을 로드할 수 없습니다. 제한된 기능으로 동작합니다.")
        
        # VectorDBManager만 더미 객체로 생성
        if VectorDBManager is None:
            vector_db_manager = create_dummy_vector_db_manager()
        else:
            vector_db_manager = VectorDBManager()
        
        # FileService는 직접 정의했으므로 항상 사용 가능
        file_service = FileService()
        
        # import 실패 원인 표시
        st.error("Import 실패 모듈:")
        if VectorDBManager is None:
            st.error("- VectorDBManager (벡터 DB 기능 제한)")
    else:
        # 정상적인 서비스 인스턴스 생성
        vector_db_manager = VectorDBManager()
        file_service = FileService()
        st.success("모든 모듈이 정상적으로 로드되었습니다.")
        logger.info("필요 모듈 정상 로드 완료")
    
    # 서비스 인스턴스 생성
    # vector_db_manager = VectorDBManager()
    # file_service = FileService()
    
    # 사이드바
    with st.sidebar:
        st.title("bizMOB 관리자")
        st.markdown("---")
        
        # 임베딩 모델 선택
        st.markdown("### 임베딩 모델 선택")
        available_embeddings = get_available_embedding_models()
        embedding_names = list(available_embeddings.keys())
        
        selected_embedding = st.selectbox(
            "임베딩 모델 선택",
            embedding_names,
            index=0
        )
        
        if 'selected_embedding_model' not in st.session_state:
            st.session_state.selected_embedding_model = selected_embedding
        elif st.session_state.selected_embedding_model != selected_embedding:
            st.session_state.selected_embedding_model = selected_embedding
            st.rerun()
        logger.info(f"임베딩 모델 선택: {st.session_state.get('selected_embedding_model')}")
        
        # 선택된 임베딩 모델 정보 표시
        if selected_embedding in available_embeddings:
            embedding_info = available_embeddings[selected_embedding]
            st.info(f"**{embedding_info['name']}**")
            st.info(f"언어: {embedding_info['language']}")
            st.info(f"크기: {embedding_info['size']}")
            st.info(f"설명: {embedding_info['description']}")
        
        # 채팅 페이지 링크
        st.markdown("---")
        st.markdown("### 채팅 페이지")
        st.markdown("[채팅 페이지로 이동](/Chat)")
    
    # 메인 콘텐츠
    tab1, tab2, tab3 = st.tabs(["파일 관리", "벡터 DB 관리", "시스템 설정"])
    
    with tab1:
        st.markdown("### 파일 관리")
        show_file_management(file_service)
    
    with tab2:
        st.markdown("### 벡터 DB 관리")
        show_vector_db_management(vector_db_manager)
    
    with tab3:
        st.markdown("### 시스템 설정")
        show_system_settings()

def get_available_embedding_models():
    """사용 가능한 임베딩 모델 목록 반환"""
    return {
        'jhgan/ko-sroberta-multitask': {
            'name': 'Korean S-RoBERTa Multitask',
            'language': 'Korean',
            'size': '1.1GB',
            'description': '한국어 다중 작업을 위한 S-RoBERTa 모델'
        },
        'sentence-transformers/all-MiniLM-L6-v2': {
            'name': 'All-MiniLM-L6-v2',
            'language': 'Multilingual',
            'size': '90MB',
            'description': '다국어 지원 경량 임베딩 모델'
        },
        'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2': {
            'name': 'Paraphrase Multilingual MiniLM',
            'language': 'Multilingual',
            'size': '470MB',
            'description': '다국어 패러프레이즈 임베딩 모델'
        }
    }

def show_file_management(file_service):
    """파일 관리 인터페이스"""
    st.markdown("#### 파일 업로드")
    
    # 파일 업로드 위젯
    uploaded_files = st.file_uploader(
        "문서 파일을 선택하세요",
        type=['pdf', 'xlsx', 'xls', 'pptx', 'ppt', 'docx', 'doc', 'txt'],
        accept_multiple_files=True,
        help="여러 파일을 동시에 선택할 수 있습니다."
    )
    
    if uploaded_files:
        st.markdown("#### 업로드된 파일")
        
        success_count = 0
        error_count = 0
        
        for uploaded_file in uploaded_files:
            # 파일 저장
            result = file_service.upload_file(uploaded_file)
            if result['success']:
                st.success(f"업로드 성공: {uploaded_file.name}")
                logger.info(f"파일 업로드 완료: {uploaded_file.name} -> {result['file_path']}")
                success_count += 1
            else:
                st.error(f"업로드 실패: {uploaded_file.name}: {result['error']}")
                logger.error(f"파일 업로드 실패: {uploaded_file.name}: {result['error']}")
                error_count += 1
        
        # 결과 요약
        if success_count > 0:
            st.success(f"{success_count}개 파일 업로드 완료")
            logger.info(f"업로드 결과: 성공 {success_count}, 실패 {error_count}")
        if error_count > 0:
            st.error(f"{error_count}개 파일 업로드에 실패")
    
    # 파일 목록 표시
    st.markdown("---")
    st.markdown("#### 업로드된 파일 목록")
    
    file_list = file_service.get_file_list()
    if file_list:
        for file_info in file_list:
            col1, col2, col3, col4 = st.columns([3, 2, 2, 1])
            with col1:
                st.write(f"{file_info['name']}")
            with col2:
                st.write(f"크기: {file_info['size']:,} bytes")
            with col3:
                st.write(f"타입: {file_info['type']}")
            with col4:
                if st.button("삭제", key=f"del_{file_info['name']}"):
                    if file_service.delete_file(file_info['path']):
                        st.success(f"{file_info['name']} 삭제 완료")
                        logger.info(f"파일 삭제 완료: {file_info['path']}")
                        st.rerun()
                    else:
                        st.error(f"{file_info['name']} 삭제 실패")
                        logger.error(f"파일 삭제 실패: {file_info['path']}")
    else:
        st.info("업로드된 파일이 없습니다.")

def show_vector_db_management(vector_db_manager):
    """벡터 DB 관리 인터페이스"""
    st.markdown("#### 벡터 데이터베이스 상태")
    
    if vector_db_manager.check_vector_db_exists():
        st.success("벡터 데이터베이스가 존재합니다")
        
        # 모델 정보 표시
        model_info = vector_db_manager.load_saved_model_info()
        if model_info:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("AI 모델", model_info.get('ai_model', 'N/A'))
            with col2:
                st.metric("임베딩 모델", model_info.get('embedding_model', 'N/A'))
            with col3:
                st.metric("생성 시간", model_info.get('timestamp', 'N/A')[:10] if model_info.get('timestamp') else 'N/A')
        
        # 벡터 DB 데이터 조회 섹션
        with st.expander("벡터 DB 데이터 조회", expanded=False):
            st.markdown("#### 벡터 DB 통계")
            try:
                import os
                chroma_path = "./chroma_db"
                if os.path.exists(chroma_path):
                    import chromadb
                    client = chromadb.PersistentClient(path=chroma_path)
                    collection = client.get_collection(name="bizmob_documents")
                    doc_count = collection.count()
                    st.metric("문서 개수", f"{doc_count}개")
                    if doc_count > 0:
                        # 샘플 데이터 표시
                        st.markdown("#### 샘플 데이터")
                        sample_docs = collection.peek(limit=3)
                        for i, doc in enumerate(sample_docs['documents']):
                            st.markdown(f"문서 {i+1}:")
                            st.text(doc[:200] + "..." if len(doc) > 200 else doc)
                        
                        # 검색 기능
                        st.markdown("#### 검색 테스트")
                        search_query = st.text_input("검색어 입력:", placeholder="검색할 내용을 입력하세요")
                        if st.button("검색") and search_query:
                            results = collection.query(query_texts=[search_query], n_results=3)
                            if results['documents']:
                                st.markdown("검색 결과:")
                                for j, result in enumerate(results['documents'][0]):
                                    st.markdown(f"결과 {j+1}:")
                                    st.text(result[:200] + "..." if len(result) > 200 else result)
                            else:
                                st.info("검색 결과가 없습니다.")
            except Exception as e:
                st.warning(f"벡터 DB 정보 조회 중 오류: {str(e)}")
                st.info("ChromaDB 연결을 확인해주세요")
        
        # 벡터 DB 관리 버튼들
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("벡터 DB 재초기화", type="primary"):
                if vector_db_manager.initialize_vector_db():
                    st.session_state.vector_db_initialized = True
                    st.success("벡터 데이터베이스가 성공적으로 재초기화되었습니다")
                else:
                    st.error("벡터 데이터베이스 초기화에 실패했습니다")
        
        with col2:
            if st.button("벡터 DB 삭제"):
                st.warning("삭제는 되돌릴 수 없습니다. 아래 확인 버튼을 눌러 진행하세요.")
                if st.button("정말 삭제하시겠습니까?", key="confirm_delete_vdb"):
                    try:
                        ok = vector_db_manager.reset_vector_db()
                        # 모델 정보 파일도 함께 제거
                        try:
                            info_path = 'vector_db_model_info.json'
                            if os.path.exists(info_path):
                                os.remove(info_path)
                        except Exception as ie:
                            logger.warning(f"모델 정보 파일 삭제 경고: {ie}")
                        if ok:
                            st.success("벡터 데이터베이스가 삭제되었습니다")
                            logger.info("벡터 DB 삭제 완료")
                            st.session_state.vector_db_initialized = False
                            st.rerun()
                        else:
                            st.error("벡터 데이터베이스 삭제에 실패했습니다")
                            logger.error("벡터 DB 삭제 실패")
                    except Exception as e:
                        st.error(f"벡터 DB 삭제 중 오류: {e}")
                        logger.error(f"벡터 DB 삭제 중 오류: {e}")
        
        with col3:
            if st.button("벡터 DB 통계"):
                # 벡터 DB 통계 표시
                st.info("벡터 DB 통계 정보를 표시합니다.")

        with col4:
            if st.button("증분 반영", type="primary"):
                try:
                    with st.spinner("업로드 디렉토리에서 신규 문서를 반영 중"):
                        ok = vector_db_manager.upsert_from_uploads()
                    if ok:
                        st.success("증분 반영 완료 (신규 청크 추가)")
                    else:
                        st.warning("증분 반영할 신규 데이터가 없거나 실패했습니다")
                except Exception as e:
                    st.error(f"증분 반영 중 오류: {e}")
        
    else:
        st.warning("벡터 데이터베이스가 존재하지 않습니다")
        
        if st.button("벡터 데이터베이스 초기화", type="primary"):
            # 업로드 디렉토리 전체를 기반으로 초기화 경로 제공 (편의 기능)
            try:
                with st.spinner("업로드 디렉토리에서 전체 초기화 중"):
                    ok = vector_db_manager.initialize_vector_db_from_uploads()
                if ok:
                    st.session_state.vector_db_initialized = True
                    st.success("벡터 데이터베이스가 성공적으로 초기화되었습니다")
                else:
                    st.error("벡터 데이터베이스 초기화에 실패했습니다")
            except Exception as e:
                st.error(f"초기화 중 오류: {e}")

def show_system_settings():
    """시스템 설정 인터페이스"""
    st.markdown("#### 하이브리드 검색 설정")
    
    col1, col2 = st.columns(2)
    
    with col1:
        bm25_weight = st.slider(
            "BM25 가중치",
            min_value=0.0,
            max_value=1.0,
            value=HYBRID_SEARCH_CONFIG['bm25_weight'],
            step=0.1,
            help="BM25 검색의 가중치 (0.0 ~ 1.0)"
        )
    
    with col2:
        vector_weight = st.slider(
            "벡터 검색 가중치",
            min_value=0.0,
            max_value=1.0,
            value=HYBRID_SEARCH_CONFIG['vector_weight'],
            step=0.1,
            help="벡터 검색의 가중치 (0.0 ~ 1.0)"
        )
    
    # 가중치 합계 확인
    total_weight = bm25_weight + vector_weight
    if abs(total_weight - 1.0) > 0.01:
        st.warning(f"가중치 합계가 1.0이 아닙니다 (현재: {total_weight:.1f})")
    else:
        st.success(f"가중치 합계: {total_weight:.1f}")
    
    # 설정 적용 버튼
    if st.button("설정 적용", type="primary"):
        HYBRID_SEARCH_CONFIG['bm25_weight'] = bm25_weight
        HYBRID_SEARCH_CONFIG['vector_weight'] = vector_weight
        st.success("하이브리드 검색 설정이 적용되었습니다")
    
    # 기타 시스템 설정
    st.markdown("---")
    st.markdown("#### 기타 설정")
    
    col1, col2 = st.columns(2)
    
    with col1:
        enable_reranking = st.checkbox(
            "재순위화 활성화",
            value=HYBRID_SEARCH_CONFIG['enable_reranking'],
            help="검색 결과 재순위화 기능을 활성화합니다"
        )
        
        metadata_boost = st.checkbox(
            "메타데이터 가중치",
            value=HYBRID_SEARCH_CONFIG['metadata_boost'],
            help="메타데이터 기반 가중치를 적용합니다"
        )
    
    with col2:
        recency_boost = st.checkbox(
            "최신성 가중치",
            value=HYBRID_SEARCH_CONFIG['recency_boost'],
            help="최신 문서에 가중치를 부여합니다"
        )
        
        initial_k = st.number_input(
            "초기 검색 결과 수",
            min_value=1,
            max_value=20,
            value=HYBRID_SEARCH_CONFIG['initial_k'],
            help="1차 검색에서 가져올 문서 수"
        )
    
    # 설정 적용
    if st.button("모든 설정 적용", type="primary"):
        HYBRID_SEARCH_CONFIG.update({
            'enable_reranking': enable_reranking,
            'metadata_boost': metadata_boost,
            'recency_boost': recency_boost,
            'initial_k': initial_k
        })
        st.success("모든 시스템 설정이 적용되었습니다")

if __name__ == "__main__":
    main()

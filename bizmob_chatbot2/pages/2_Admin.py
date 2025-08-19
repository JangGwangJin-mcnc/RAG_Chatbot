"""
bizMOB 챗봇 - 관리자 페이지
bizmob_chatbot.py의 기능을 import해서 사용
"""

import streamlit as st
import os
import sys

# bizmob_chatbot.py의 함수들을 import
try:
    # 현재 디렉토리를 Python 경로에 추가
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(current_dir)
    
    # bizmob_chatbot.py에서 필요한 함수들 import
    from bizmob_chatbot import (
        check_ollama_models,
        get_ollama_models,
        get_available_embedding_models,
        get_recommended_embedding_model,
        check_vector_db_exists,
        load_saved_model_info,
        initialize_vector_db_with_documents,
        manage_uploaded_files,
        HYBRID_SEARCH_CONFIG
    )
    
    IMPORT_SUCCESS = True
except ImportError as e:
    st.error(f"bizmob_chatbot.py에서 함수를 import할 수 없습니다: {e}")
    IMPORT_SUCCESS = False

def main():
    """관리자 페이지 메인 함수"""
    st.set_page_config(
        page_title="bizMOB 관리자",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("⚙️ bizMOB 관리자 페이지")
    st.markdown("---")
    
    if not IMPORT_SUCCESS:
        st.error("필요한 모듈을 로드할 수 없습니다. bizmob_chatbot.py 파일을 확인해주세요.")
        return
    
    # 사이드바
    with st.sidebar:
        st.title("🤖 bizMOB 관리자")
        st.markdown("---")
        
        # AI 모델 선택
        st.markdown("### 🤖 AI 모델 선택")
        if check_ollama_models():
            st.success("✅ Ollama 연결됨")
            
            # 사용 가능한 모델 목록 가져오기
            available_models = get_ollama_models()
            
            if available_models:
                model_names = [model['name'] for model in available_models]
                selected_model = st.selectbox(
                    "AI 모델 선택",
                    model_names,
                    index=0 if 'exaone3.5' in model_names else 0
                )
                
                if 'selected_model' not in st.session_state:
                    st.session_state.selected_model = selected_model
                elif st.session_state.selected_model != selected_model:
                    st.session_state.selected_model = selected_model
                    st.rerun()
                
                # 권장 임베딩 모델 자동 선택
                recommended_embedding = get_recommended_embedding_model(selected_model)
                if 'selected_embedding_model' not in st.session_state:
                    st.session_state.selected_embedding_model = recommended_embedding
                
                st.info(f"권장 임베딩 모델: {recommended_embedding}")
            else:
                st.warning("사용 가능한 모델이 없습니다.")
        else:
            st.error("❌ Ollama 연결 실패")
            st.info("Ollama가 설치되어 있고 실행 중인지 확인해주세요.")
        
        # 임베딩 모델 선택
        st.markdown("### 🔤 임베딩 모델 선택")
        available_embeddings = get_available_embedding_models()
        embedding_names = list(available_embeddings.keys())
        
        selected_embedding = st.selectbox(
            "임베딩 모델 선택",
            embedding_names,
            index=embedding_names.index(st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask')) if st.session_state.get('selected_embedding_model', 'jhgan/ko-sroberta-multitask') in embedding_names else 0
        )
        
        if 'selected_embedding_model' not in st.session_state:
            st.session_state.selected_embedding_model = selected_embedding
        elif st.session_state.selected_embedding_model != selected_embedding:
            st.session_state.selected_embedding_model = selected_embedding
            st.rerun()
        
        # 선택된 임베딩 모델 정보 표시
        if selected_embedding in available_embeddings:
            embedding_info = available_embeddings[selected_embedding]
            st.info(f"**{embedding_info['name']}**")
            st.info(f"언어: {embedding_info['language']}")
            st.info(f"크기: {embedding_info['size']}")
            st.info(f"설명: {embedding_info['description']}")
        
        # 채팅 페이지 링크
        st.markdown("---")
        st.markdown("### 💬 채팅 페이지")
        st.markdown("[채팅 페이지로 이동](/Chat)")
    
    # 메인 콘텐츠
    tab1, tab2, tab3 = st.tabs(["📁 파일 관리", "🔍 벡터 DB 관리", "⚙️ 시스템 설정"])
    
    with tab1:
        st.markdown("### 📁 파일 관리")
        # bizmob_chatbot.py의 manage_uploaded_files 함수 사용
        manage_uploaded_files()
    
    with tab2:
        st.markdown("### 🔍 벡터 DB 관리")
        display_vector_db_management()
    
    with tab3:
        st.markdown("### ⚙️ 시스템 설정")
        display_system_settings()

def display_vector_db_management():
    """벡터 DB 관리 인터페이스"""
    st.markdown("### 🔍 벡터 데이터베이스 상태")
    
    if check_vector_db_exists():
        st.success("✅ 벡터 데이터베이스가 존재합니다")
        
        # 모델 정보 표시
        model_info = load_saved_model_info()
        if model_info:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🤖 AI 모델", model_info.get('ai_model', 'N/A'))
            with col2:
                st.metric("🔤 임베딩 모델", model_info.get('embedding_model', 'N/A'))
            with col3:
                st.metric("📅 생성 시간", model_info.get('timestamp', 'N/A')[:10] if model_info.get('timestamp') else 'N/A')
        
        # 벡터 DB 관리 버튼들
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🔄 벡터 DB 재초기화", type="primary"):
                if initialize_vector_db_with_documents():
                    st.session_state.vector_db_initialized = True
                    st.success("벡터 데이터베이스가 성공적으로 재초기화되었습니다!")
                else:
                    st.error("벡터 데이터베이스 초기화에 실패했습니다.")
        
        with col2:
            if st.button("🗑️ 벡터 DB 삭제"):
                if st.button("⚠️ 정말 삭제하시겠습니까?", key="confirm_delete_vdb"):
                    # 벡터 DB 삭제 로직
                    st.success("벡터 데이터베이스가 삭제되었습니다.")
        
        with col3:
            if st.button("📊 벡터 DB 통계"):
                # 벡터 DB 통계 표시
                st.info("벡터 DB 통계 정보를 표시합니다.")
        
    else:
        st.warning("⚠️ 벡터 데이터베이스가 존재하지 않습니다")
        
        if st.button("🚀 벡터 데이터베이스 초기화", type="primary"):
            if initialize_vector_db_with_documents():
                st.session_state.vector_db_initialized = True
                st.success("벡터 데이터베이스가 성공적으로 초기화되었습니다!")
            else:
                st.error("벡터 데이터베이스 초기화에 실패했습니다.")

def display_system_settings():
    """시스템 설정 인터페이스"""
    st.markdown("### ⚙️ 시스템 설정")
    
    # 하이브리드 검색 설정
    st.markdown("#### 🔍 하이브리드 검색 설정")
    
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
        st.warning(f"⚠️ 가중치 합계가 1.0이 아닙니다 (현재: {total_weight:.1f})")
    else:
        st.success(f"✅ 가중치 합계: {total_weight:.1f}")
    
    # 설정 적용 버튼
    if st.button("💾 설정 적용", type="primary"):
        HYBRID_SEARCH_CONFIG['bm25_weight'] = bm25_weight
        HYBRID_SEARCH_CONFIG['vector_weight'] = vector_weight
        st.success("하이브리드 검색 설정이 적용되었습니다!")
    
    # 기타 시스템 설정
    st.markdown("---")
    st.markdown("#### 🔧 기타 설정")
    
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
    if st.button("💾 모든 설정 적용", type="primary"):
        HYBRID_SEARCH_CONFIG.update({
            'enable_reranking': enable_reranking,
            'metadata_boost': metadata_boost,
            'recency_boost': recency_boost,
            'initial_k': initial_k
        })
        st.success("모든 시스템 설정이 적용되었습니다!")

if __name__ == "__main__":
    main()

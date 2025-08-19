"""
bizMOB 챗봇 - UI 컴포넌트 모듈
bizmob_chatbot.py에서 사용하는 UI 관련 함수들을 정의
"""

import streamlit as st
import os
import sys

def apply_css_styles():
    """CSS 스타일 적용"""
    # 기본 스타일 정의
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    
    .info-box {
        background-color: #f8f9fa;
        border-left: 4px solid #17a2b8;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    
    .error-box {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.25rem;
    }
    
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e9ecef;
        border-radius: 0.5rem;
        padding: 1.5rem;
        margin: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .file-upload-area {
        border: 2px dashed #dee2e6;
        border-radius: 0.5rem;
        padding: 2rem;
        text-align: center;
        background-color: #f8f9fa;
        margin: 1rem 0;
    }
    
    .sidebar-section {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .tab-content {
        padding: 1rem 0;
    }
    
    .button-primary {
        background-color: #007bff;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 0.25rem;
        cursor: pointer;
    }
    
    .button-primary:hover {
        background-color: #0056b3;
    }
    
    .button-secondary {
        background-color: #6c757d;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 0.25rem;
        cursor: pointer;
    }
    
    .button-secondary:hover {
        background-color: #545b62;
    }
    
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
    }
    
    .chat-message.user {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    
    .chat-message.assistant {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    
    .chat-message.system {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
    }
    
    .file-info {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.25rem;
        padding: 0.75rem;
        margin: 0.5rem 0;
    }
    
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 0.5rem;
    }
    
    .status-online {
        background-color: #28a745;
    }
    
    .status-offline {
        background-color: #dc3545;
    }
    
    .status-warning {
        background-color: #ffc107;
    }
    
    .loading-spinner {
        text-align: center;
        padding: 2rem;
        color: #6c757d;
    }
    
    .progress-bar {
        background-color: #e9ecef;
        border-radius: 0.25rem;
        height: 20px;
        overflow: hidden;
    }
    
    .progress-fill {
        background-color: #007bff;
        height: 100%;
        transition: width 0.3s ease;
    }
    
    .tooltip {
        position: relative;
        display: inline-block;
    }
    
    .tooltip .tooltiptext {
        visibility: hidden;
        width: 200px;
        background-color: #555;
        color: #fff;
        text-align: center;
        border-radius: 6px;
        padding: 5px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -100px;
        opacity: 0;
        transition: opacity 0.3s;
    }
    
    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }
    
    /* 반응형 디자인 */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        
        .sub-header {
            font-size: 1.25rem;
        }
        
        .metric-card {
            margin: 0.25rem;
            padding: 1rem;
        }
    }
    </style>
    """, unsafe_allow_html=True)

def setup_page_config():
    """페이지 기본 설정"""
    # 페이지 설정은 이미 main() 함수에서 설정됨
    pass

def show_model_selector(available_models, get_recommended_embedding_model, load_saved_model_info):
    """AI 모델 선택기 표시"""
    if not available_models:
        st.warning("사용 가능한 모델이 없습니다.")
        return
    
    # 모델 선택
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
    
    # 선택된 모델 정보 표시
    selected_model_info = next((model for model in available_models if model['name'] == selected_model), None)
    if selected_model_info:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("모델명", selected_model_info['name'])
        with col2:
            st.metric("크기", selected_model_info['size'])

def show_embedding_model_info(get_available_embedding_models, load_saved_model_info, get_recommended_embedding_model):
    """임베딩 모델 정보 표시"""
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

def show_admin_interface(display_chat_messages, check_vector_db_exists, initialize_vector_db_with_documents, add_chat_message, process_question, manage_uploaded_files, load_saved_model_info):
    """관리자 인터페이스 표시"""
    st.markdown("### ⚙️ 관리자 도구")
    
    # 벡터 DB 상태 확인
    if check_vector_db_exists():
        st.success("✅ 벡터 DB가 존재합니다")
        st.session_state.vector_db_initialized = True
        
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
        
        # 벡터 DB 데이터 조회 섹션
        with st.expander("🔍 벡터 DB 데이터 조회", expanded=False):
            st.markdown("#### 📊 벡터 DB 통계")
            
            # 벡터 DB 정보 조회 (간단한 구현)
            try:
                import os
                chroma_path = "./chroma_db"
                if os.path.exists(chroma_path):
                    # ChromaDB에서 기본 정보 조회
                    import chromadb
                    client = chromadb.PersistentClient(path=chroma_path)
                    collection = client.get_collection(name="bizmob_documents")
                    
                    doc_count = collection.count()
                    st.metric("📄 문서 개수", f"{doc_count}개")
                    
                    if doc_count > 0:
                        # 샘플 데이터 조회
                        st.markdown("#### 📋 샘플 데이터")
                        sample_results = collection.get(limit=3)
                        
                        for i, (doc_content, metadata) in enumerate(zip(sample_results['documents'], sample_results['metadatas'])):
                            with st.expander(f"📄 샘플 {i+1} (길이: {len(doc_content)}자)"):
                                st.write("**내용:**")
                                st.text(doc_content[:200] + "..." if len(doc_content) > 200 else doc_content)
                                st.write("**메타데이터:**")
                                st.json(metadata)
                        
                        # 검색 기능
                        st.markdown("#### 🔍 벡터 DB 검색")
                        search_query = st.text_input("검색어를 입력하세요:", placeholder="예: bizmob, 플랫폼, 기능")
                        
                        if search_query and st.button("🔍 검색"):
                            try:
                                # 간단한 검색 (실제로는 bizmob_chatbot.py의 검색 함수 사용)
                                results = collection.query(
                                    query_texts=[search_query],
                                    n_results=5
                                )
                                
                                if results['documents']:
                                    st.success(f"'{search_query}'에 대한 검색 결과 ({len(results['documents'][0])}개)")
                                    
                                    for i, (doc_content, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
                                        with st.expander(f"🏆 순위 {i+1} (길이: {len(doc_content)}자)"):
                                            st.write("**내용:**")
                                            st.text(doc_content[:200] + "..." if len(doc_content) > 200 else doc_content)
                                            st.write("**메타데이터:**")
                                            st.json(metadata)
                                else:
                                    st.warning("검색 결과가 없습니다")
                            except Exception as e:
                                st.error(f"검색 중 오류: {str(e)}")
                    else:
                        st.info("벡터 DB에 문서가 없습니다")
                        
            except Exception as e:
                st.warning(f"벡터 DB 정보 조회 중 오류: {str(e)}")
                st.info("ChromaDB 연결을 확인해주세요")
    else:
        st.warning("⚠️ 벡터 데이터베이스가 초기화되지 않았습니다.")
        st.session_state.vector_db_initialized = False
    
    # 벡터 DB 초기화 버튼
    if st.button("🔄 벡터 데이터베이스 초기화", type="primary"):
        if initialize_vector_db_with_documents():
            st.session_state.vector_db_initialized = True
            st.success("벡터 데이터베이스가 성공적으로 초기화되었습니다!")
            st.rerun()
        else:
            st.error("벡터 데이터베이스 초기화에 실패했습니다.")
    
    # 파일 관리 섹션
    with st.expander("📁 파일 관리", expanded=False):
        manage_uploaded_files()
    
    # 채팅 히스토리 초기화
    if st.button("🗑️ 채팅 히스토리 초기화"):
        if 'chat_history' in st.session_state:
            st.session_state.chat_history.clear()
        st.success("채팅 히스토리가 초기화되었습니다.")
        st.rerun()
    
    # 업로드된 파일 정보 초기화
    if st.button("🗑️ 업로드 정보 초기화"):
        if 'uploaded_folders' in st.session_state:
            st.session_state.uploaded_folders.clear()
        st.success("업로드 정보가 초기화되었습니다.")
        st.rerun()
    
    # 벡터 DB 상태 리셋
    if st.button("🔄 벡터 DB 상태 리셋"):
        if 'vector_db_initialized' in st.session_state:
            del st.session_state.vector_db_initialized
        st.success("벡터 DB 상태가 리셋되었습니다.")
        st.rerun()
    
    # 벡터 DB 재생성
    if st.button("🔄 벡터 DB 재생성", type="primary"):
        if initialize_vector_db_with_documents():
            st.session_state.vector_db_initialized = True
            st.success("벡터 데이터베이스가 성공적으로 재생성되었습니다!")
            st.rerun()
        else:
            st.error("벡터 데이터베이스 재생성에 실패했습니다.")

def create_info_box(message, box_type="info"):
    """정보 박스 생성"""
    if box_type == "info":
        st.markdown(f'<div class="info-box">{message}</div>', unsafe_allow_html=True)
    elif box_type == "success":
        st.markdown(f'<div class="success-box">{message}</div>', unsafe_allow_html=True)
    elif box_type == "warning":
        st.markdown(f'<div class="warning-box">{message}</div>', unsafe_allow_html=True)
    elif box_type == "error":
        st.markdown(f'<div class="error-box">{message}</div>', unsafe_allow_html=True)

def create_metric_card(title, value, subtitle=""):
    """메트릭 카드 생성"""
    st.markdown(f'''
    <div class="metric-card">
        <h3>{title}</h3>
        <h2>{value}</h2>
        <p>{subtitle}</p>
    </div>
    ''', unsafe_allow_html=True)

def create_chat_message(content, message_type="assistant"):
    """채팅 메시지 생성"""
    st.markdown(f'<div class="chat-message {message_type}">{content}</div>', unsafe_allow_html=True)

def create_file_info(file_name, file_size, file_type):
    """파일 정보 표시"""
    st.markdown(f'''
    <div class="file-info">
        <strong>{file_name}</strong><br>
        크기: {file_size} | 타입: {file_type}
    </div>
    ''', unsafe_allow_html=True)

def create_status_indicator(status, text):
    """상태 표시기 생성"""
    status_class = "status-online" if status else "status-offline"
    st.markdown(f'<span class="status-indicator {status_class}"></span>{text}', unsafe_allow_html=True)

def create_loading_spinner(message="로딩 중..."):
    """로딩 스피너 생성"""
    st.markdown(f'<div class="loading-spinner">{message}</div>', unsafe_allow_html=True)

def create_progress_bar(progress, total, label=""):
    """진행률 바 생성"""
    percentage = (progress / total) * 100 if total > 0 else 0
    st.markdown(f'''
    <div class="progress-bar">
        <div class="progress-fill" style="width: {percentage}%"></div>
    </div>
    <p>{label} ({progress}/{total})</p>
    ''', unsafe_allow_html=True)

def create_tooltip(text, tooltip_text):
    """툴팁 생성"""
    st.markdown(f'''
    <div class="tooltip">
        {text}
        <span class="tooltiptext">{tooltip_text}</span>
    </div>
    ''', unsafe_allow_html=True)

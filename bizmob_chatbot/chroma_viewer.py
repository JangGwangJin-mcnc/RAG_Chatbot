#!/usr/bin/env python3
"""
ChromaDB 데이터 시각화 뷰어
ChromaDB에 저장된 문서들을 깔끔하게 표시하고 탐색할 수 있습니다.
"""

import streamlit as st
import chromadb
import pandas as pd
import json
import io
from datetime import datetime
import os
import sys

# 현재 디렉토리를 Python 경로에 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 페이지 설정
st.set_page_config(
    page_title="ChromaDB 뷰어",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .stats-box {
        background-color: #f0f2f6;
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .document-box {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metadata-box {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        padding: 0.5rem;
        margin: 0.5rem 0;
    }
    .search-box {
        background-color: #e3f2fd;
        border: 1px solid #2196f3;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def get_chroma_db_path():
    """ChromaDB 경로 반환"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(current_dir, "chroma_db")

def connect_to_chromadb():
    """ChromaDB 연결"""
    try:
        chroma_path = get_chroma_db_path()
        if not os.path.exists(chroma_path):
            st.error(f"ChromaDB 경로를 찾을 수 없습니다: {chroma_path}")
            return None
        
        client = chromadb.PersistentClient(
            path=chroma_path,
            settings=chromadb.config.Settings(
                allow_reset=True,
                anonymized_telemetry=False
            )
        )
        
        # 연결 테스트
        client.heartbeat()
        return client
    except Exception as e:
        st.error(f"ChromaDB 연결 실패: {e}")
        return None

def get_collection_info(client):
    """컬렉션 정보 가져오기"""
    try:
        collections = client.list_collections()
        if not collections:
            st.warning("ChromaDB에 컬렉션이 없습니다.")
            return None
        
        # bizmob_documents 컬렉션 찾기
        target_collection = None
        for collection in collections:
            if collection.name == "bizmob_documents":
                target_collection = collection
                break
        
        if not target_collection:
            st.warning("bizmob_documents 컬렉션을 찾을 수 없습니다.")
            return None
        
        return target_collection
    except Exception as e:
        st.error(f"컬렉션 정보 가져오기 실패: {e}")
        return None

def display_collection_stats(collection):
    """컬렉션 통계 정보 표시"""
    try:
        count = collection.count()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("📊 총 문서 수", f"{count:,}개")
        
        with col2:
            st.metric("🗂️ 컬렉션명", collection.name)
        
        with col3:
            st.metric("🆔 컬렉션 ID", collection.id[:8] + "...")
        
        with col4:
            st.metric("📅 생성일", "현재")
        
        # 컬렉션 메타데이터 표시
        if hasattr(collection, 'metadata') and collection.metadata:
            st.markdown("### 📋 컬렉션 메타데이터")
            st.json(collection.metadata)
        
    except Exception as e:
        st.error(f"통계 정보 표시 실패: {e}")

def search_documents(collection, query, limit=10):
    """문서 검색"""
    try:
        if not query.strip():
            return []
        
        # 벡터 검색 실행
        results = collection.query(
            query_texts=[query],
            n_results=limit,
            include=['documents', 'metadatas', 'distances', 'embeddings']
        )
        
        return results
    except Exception as e:
        st.error(f"검색 실패: {e}")
        return None

def display_search_results(results, query):
    """검색 결과 표시"""
    if not results or not results['documents']:
        st.info(f"'{query}'에 대한 검색 결과가 없습니다.")
        return
    
    st.markdown(f"### 🔍 검색 결과: '{query}'")
    st.info(f"총 {len(results['documents'][0])}개 문서를 찾았습니다.")
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results['documents'][0], 
        results['metadatas'][0], 
        results['distances'][0]
    )):
        with st.expander(f"📄 문서 {i+1} (유사도: {1-distance:.3f})", expanded=False):
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.markdown("**📝 문서 내용:**")
                # 텍스트 길이 제한 및 깔끔한 표시
                clean_text = doc.strip()
                if len(clean_text) > 500:
                    clean_text = clean_text[:500] + "..."
                st.text_area(f"내용 미리보기", clean_text, height=150, key=f"content_{i}")
            
            with col2:
                st.markdown("**📋 메타데이터:**")
                if metadata:
                    # 메타데이터를 깔끔하게 표시
                    for key, value in metadata.items():
                        if key == 'source' and isinstance(value, str):
                            # 파일 경로를 파일명만 표시
                            filename = os.path.basename(value)
                            st.info(f"**{key}:** {filename}")
                        elif key == 'file_name':
                            st.info(f"**{key}:** {value}")
                        elif key == 'file_type':
                            st.info(f"**{key}:** {value}")
                        elif key == 'page':
                            st.info(f"**{key}:** {value}")
                        else:
                            st.info(f"**{key}:** {value}")
                else:
                    st.warning("메타데이터 없음")
            
            with col3:
                st.markdown("**🔢 벡터 정보:**")
                # 거리 점수 표시
                st.info(f"**유사도 점수:** {1-distance:.4f}")
                st.info(f"**거리 점수:** {distance:.4f}")
                
                # 벡터 상세 정보 표시 여부 확인
                show_details = st.session_state.get('show_vector_details', True)
                
                if show_details:
                    # 임베딩 벡터 정보 표시
                    if 'embeddings' in results and results['embeddings']:
                        embedding = results['embeddings'][0][i]
                        if embedding is not None:
                            st.info(f"**벡터 차원:** {len(embedding)}")
                            
                            # 벡터 통계 정보
                            import numpy as np
                            embedding_array = np.array(embedding)
                            st.info(f"**평균값:** {np.mean(embedding_array):.4f}")
                            st.info(f"**표준편차:** {np.std(embedding_array):.4f}")
                            st.info(f"**최소값:** {np.min(embedding_array):.4f}")
                            st.info(f"**최대값:** {np.max(embedding_array):.4f}")
                            
                            # 벡터 미리보기 (처음 10개 값)
                            preview_values = embedding[:10]
                            st.text_area("벡터 미리보기 (처음 10개)", 
                                       str([f"{v:.4f}" for v in preview_values]), 
                                       height=80, key=f"vector_preview_{i}")
                        else:
                            st.warning("임베딩 벡터 없음")
                    else:
                        st.warning("임베딩 정보 없음")
                else:
                    st.info("벡터 상세 정보가 숨겨져 있습니다")
                    st.info("사이드바에서 '벡터 상세 정보 표시'를 체크하세요")
            
            # 원본 파일 다운로드 (가능한 경우)
            if metadata and 'source' in metadata:
                source = metadata['source']
                if os.path.exists(source):
                    try:
                        with open(source, 'rb') as f:
                            file_bytes = f.read()
                            file_name = os.path.basename(source)
                            st.download_button(
                                label=f"📥 {file_name} 다운로드",
                                data=file_bytes,
                                file_name=file_name,
                                mime="application/octet-stream",
                                key=f"download_{i}"
                            )
                    except Exception as e:
                        st.warning(f"파일 다운로드 준비 실패: {e}")

def display_all_documents(collection, limit=50):
    """모든 문서 표시"""
    try:
        st.markdown("### 📚 전체 문서 목록")
        
        # 페이지네이션
        page_size = st.selectbox("페이지당 문서 수", [10, 20, 50, 100], index=1)
        
        # 전체 문서 수 확인
        total_count = collection.count()
        st.info(f"총 {total_count:,}개 문서 중 최대 {min(limit, total_count)}개를 표시합니다.")
        
        # 문서 조회
        results = collection.get(
            limit=min(limit, total_count),
            include=['documents', 'metadatas', 'embeddings']
        )
        
        if not results['documents']:
            st.warning("문서가 없습니다.")
            return
        
        # 문서 타입별 분류
        doc_types = {}
        for doc, metadata in zip(results['documents'], results['metadatas']):
            doc_type = metadata.get('file_type', 'Unknown') if metadata else 'Unknown'
            if doc_type not in doc_types:
                doc_types[doc_type] = []
            doc_types[doc_type].append((doc, metadata))
        
        # 타입별로 탭 생성
        if len(doc_types) > 1:
            tab_names = [f"{doc_type} ({len(docs)})" for doc_type, docs in doc_types.items()]
            tabs = st.tabs(tab_names)
            
            for i, (doc_type, docs) in enumerate(doc_types.items()):
                with tabs[i]:
                    display_documents_by_type(docs, doc_type)
        else:
            # 단일 타입인 경우
            doc_type = list(doc_types.keys())[0]
            display_documents_by_type(list(doc_types.values())[0], doc_type)
            
    except Exception as e:
        st.error(f"전체 문서 표시 실패: {e}")

def display_documents_by_type(docs, doc_type):
    """타입별 문서 표시"""
    st.markdown(f"#### 📁 {doc_type} 문서 ({len(docs)}개)")
    
    for i, (doc, metadata) in enumerate(docs):
        with st.expander(f"📄 {i+1}. {metadata.get('file_name', 'Unknown') if metadata else 'Unknown'}", expanded=False):
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.markdown("**📝 문서 내용:**")
                # 텍스트 정제 및 길이 제한
                clean_text = doc.strip()
                if len(clean_text) > 300:
                    clean_text = clean_text[:300] + "..."
                st.text_area(f"내용", clean_text, height=120, key=f"all_content_{doc_type}_{i}")
            
            with col2:
                st.markdown("**📋 메타데이터:**")
                if metadata:
                    for key, value in metadata.items():
                        if key == 'source' and isinstance(value, str):
                            filename = os.path.basename(value)
                            st.info(f"**{key}:** {filename}")
                        elif key in ['file_name', 'file_type', 'page', 'title']:
                            st.info(f"**{key}:** {value}")
                        else:
                            st.info(f"**{key}:** {value}")
                else:
                    st.warning("메타데이터 없음")
            
            with col3:
                st.markdown("**🔢 벡터 정보:**")
                # 전체 문서에서는 임베딩 정보가 제한적일 수 있음
                st.info("**문서 타입:** 전체 문서 보기")
                st.info("**벡터 정보:** 검색 결과에서 확인 가능")
                st.info("**참고:** 검색 기능을 사용하면 벡터 정보를 볼 수 있습니다")

def export_data(collection):
    """데이터 내보내기"""
    try:
        st.markdown("### 📤 데이터 내보내기")
        
        # 내보내기 옵션
        export_format = st.selectbox("내보내기 형식", ["JSON", "CSV", "Excel"])
        
        if st.button("📥 데이터 내보내기", type="primary"):
            with st.spinner("데이터 내보내기 중..."):
                # 모든 문서 조회
                results = collection.get(
                    limit=1000,  # 최대 1000개
                    include=['documents', 'metadatas', 'embeddings']
                )
                
                if not results['documents']:
                    st.warning("내보낼 데이터가 없습니다.")
                    return
                
                # 데이터프레임 생성
                data = []
                for i, (doc, metadata) in enumerate(zip(results['documents'], results['metadatas'])):
                    # 벡터 정보 추가
                    vector_info = "N/A"
                    if 'embeddings' in results and results['embeddings'] and i < len(results['embeddings']):
                        embedding = results['embeddings'][i]
                        if embedding is not None:
                            import numpy as np
                            embedding_array = np.array(embedding)
                            vector_info = f"차원:{len(embedding)}, 평균:{np.mean(embedding_array):.4f}, 표준편차:{np.std(embedding_array):.4f}"
                    
                    row = {
                        'content': doc[:500] + "..." if len(doc) > 500 else doc,  # 내용 길이 제한
                        'file_name': metadata.get('file_name', 'Unknown') if metadata else 'Unknown',
                        'file_type': metadata.get('file_type', 'Unknown') if metadata else 'Unknown',
                        'source': metadata.get('source', 'Unknown') if metadata else 'Unknown',
                        'page': metadata.get('page', 'N/A') if metadata else 'N/A',
                        'title': metadata.get('title', 'N/A') if metadata else 'N/A',
                        'vector_info': vector_info
                    }
                    data.append(row)
                
                df = pd.DataFrame(data)
                
                if export_format == "JSON":
                    json_data = df.to_json(orient='records', force_ascii=False, indent=2)
                    st.download_button(
                        label="📥 JSON 다운로드",
                        data=json_data,
                        file_name=f"chromadb_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
                
                elif export_format == "CSV":
                    csv_data = df.to_csv(index=False, encoding='utf-8-sig')
                    st.download_button(
                        label="📥 CSV 다운로드",
                        data=csv_data,
                        file_name=f"chromadb_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                
                elif export_format == "Excel":
                    # Excel 내보내기
                    output = io.BytesIO()
                    with pd.ExcelWriter(output, engine='openpyxl') as writer:
                        df.to_excel(writer, sheet_name='ChromaDB_Data', index=False)
                    excel_data = output.getvalue()
                    
                    st.download_button(
                        label="📥 Excel 다운로드",
                        data=excel_data,
                        file_name=f"chromadb_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                
                st.success(f"✅ {len(data)}개 문서를 {export_format} 형식으로 내보내기 준비 완료!")
                
    except Exception as e:
        st.error(f"데이터 내보내기 실패: {e}")

def main():
    """메인 함수"""
    st.markdown('<h1 class="main-header">🔍 ChromaDB 데이터 뷰어</h1>', unsafe_allow_html=True)
    
    # ChromaDB 연결
    client = connect_to_chromadb()
    if not client:
        st.error("ChromaDB에 연결할 수 없습니다. ChromaDB가 초기화되었는지 확인해주세요.")
        return
    
    # 컬렉션 정보 가져오기
    collection = get_collection_info(client)
    if not collection:
        st.error("ChromaDB 컬렉션을 찾을 수 없습니다.")
        return
    
    # 사이드바 - 검색 및 필터
    with st.sidebar:
        st.markdown("### 🔍 검색")
        
        # 검색 쿼리 입력
        search_query = st.text_input(
            "검색어 입력",
            placeholder="bizMOB, API, 가이드 등...",
            help="문서 내용에서 검색할 키워드를 입력하세요"
        )
        
        # 검색 실행
        if st.button("🔍 검색", type="primary", use_container_width=True):
            if search_query.strip():
                st.session_state.search_results = search_documents(collection, search_query)
                st.session_state.last_query = search_query
        
        st.markdown("---")
        
        # 필터 옵션
        st.markdown("### ⚙️ 필터")
        
        # 문서 타입 필터
        doc_types = ["전체", "PDF", "Excel", "PowerPoint", "Word", "Source"]
        selected_type = st.selectbox("문서 타입", doc_types, index=0)
        
        # 최대 표시 문서 수
        max_docs = st.slider("최대 표시 문서 수", 10, 200, 50)
        
        st.markdown("---")
        
        # 도구
        st.markdown("### 🛠️ 도구")
        
        if st.button("🔄 새로고침", use_container_width=True):
            st.rerun()
        
        if st.button("📊 통계 새로고침", use_container_width=True):
            st.session_state.refresh_stats = True
        
        st.markdown("---")
        
        # 벡터 정보 표시 옵션
        st.markdown("### 🔢 벡터 정보")
        show_vector_details = st.checkbox("벡터 상세 정보 표시", value=True, help="검색 결과에서 벡터 차원, 통계 등을 표시합니다")
        st.session_state.show_vector_details = show_vector_details
    
    # 메인 컨텐츠
    # 1. 컬렉션 통계
    st.markdown("## 📊 컬렉션 통계")
    display_collection_stats(collection)
    
    # 2. 검색 결과 표시
    if hasattr(st.session_state, 'search_results') and st.session_state.search_results:
        display_search_results(st.session_state.search_results, st.session_state.get('last_query', ''))
        st.markdown("---")
    
    # 3. 전체 문서 표시
    st.markdown("## 📚 문서 탐색")
    
    # 탭 생성
    tab1, tab2, tab3 = st.tabs(["📖 전체 문서", "🔍 고급 검색", "📤 데이터 내보내기"])
    
    with tab1:
        display_all_documents(collection, max_docs)
    
    with tab2:
        st.markdown("### 🔍 고급 검색")
        st.info("사이드바에서 검색어를 입력하고 검색 버튼을 클릭하세요.")
        
        # 검색 히스토리
        if hasattr(st.session_state, 'search_results') and st.session_state.search_results:
            st.markdown("#### 📋 최근 검색 결과")
            st.json({
                "검색어": st.session_state.get('last_query', ''),
                "결과 수": len(st.session_state.search_results['documents'][0]) if st.session_state.search_results else 0
            })
    
    with tab3:
        export_data(collection)
    
    # 하단 정보
    st.markdown("---")
    st.markdown("### 💡 사용 팁")
    st.markdown("""
    - **검색**: 사이드바에서 키워드를 입력하여 관련 문서를 찾을 수 있습니다
    - **탐색**: 전체 문서 탭에서 모든 문서를 타입별로 분류하여 볼 수 있습니다
    - **내보내기**: 데이터를 JSON, CSV, Excel 형식으로 내보낼 수 있습니다
    - **메타데이터**: 각 문서의 출처, 타입, 페이지 등의 정보를 확인할 수 있습니다
    """)

if __name__ == "__main__":
    main()

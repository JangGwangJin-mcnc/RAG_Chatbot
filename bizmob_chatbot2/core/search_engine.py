#!/usr/bin/env python3
"""
하이브리드 검색 엔진 모듈
BM25와 벡터 검색을 결합한 고성능 검색 시스템
"""

import logging
import re
from typing import List, Dict, Any
from langchain_core.documents.base import Document
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

logger = logging.getLogger(__name__)

class HybridSearchEngine:
    """BM25와 벡터 검색을 결합한 하이브리드 검색기"""
    
    def __init__(self, vector_store, documents: List[Document], k: int = 8, 
                 bm25_weight: float = 0.3, vector_weight: float = 0.7):
        self.vector_store = vector_store
        self.documents = documents
        self.k = k
        
        # BM25 검색기 초기화
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = k
        
        # 벡터 검색기 초기화
        self.vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})
        
        # 가중치 설정
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        
        # 앙상블 검색기 생성
        self._create_ensemble_retriever()
    
    def _create_ensemble_retriever(self):
        """앙상블 검색기 생성"""
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[self.bm25_weight, self.vector_weight]
        )
    
    def update_weights(self, bm25_weight: float, vector_weight: float):
        """가중치 업데이트"""
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self._create_ensemble_retriever()
        logger.info(f"가중치 업데이트 완료 - BM25: {bm25_weight:.2f}, Vector: {vector_weight:.2f}")
    
    def search(self, query: str, k: int = 3, 
               bm25_weight: float = None, vector_weight: float = None) -> List[Document]:
        """하이브리드 검색 실행"""
        try:
            logger.info(f"=== 하이브리드 검색 시작: '{query[:50]}...' ===")
            
            # 전달받은 가중치가 있으면 업데이트
            if bm25_weight is not None and vector_weight is not None:
                self.update_weights(bm25_weight, vector_weight)
            
            logger.info(f"검색 가중치 - BM25: {self.bm25_weight:.2f}, 벡터: {self.vector_weight:.2f}")
            
            # 1차 검색: k=8개 결과
            logger.info("1차 검색 실행 중... (BM25 + 벡터 앙상블)")
            initial_results = self.ensemble_retriever.get_relevant_documents(query)
            logger.info(f"1차 검색 완료: {len(initial_results)}개 문서 발견")
            
            # 검색된 문서 정보 로깅
            for i, doc in enumerate(initial_results[:3]):  # 상위 3개만 로깅
                source = doc.metadata.get('source', 'Unknown')
                title = doc.metadata.get('title', 'No Title')
                logger.info(f"  문서 {i+1}: {source} | {title}")
            
            # 2차 재순위화: 관련성 점수 계산 및 상위 k개 선택
            logger.info("2차 재순위화(Reranking) 실행 중...")
            reranked_results = self._rerank_results(query, initial_results, k)
            
            logger.info(f"=== 하이브리드 검색 완료 ===")
            logger.info(f"  초기 결과: {len(initial_results)}개 → 최종 결과: {len(reranked_results)}개")
            
            # 최종 결과 상세 로깅
            for i, doc in enumerate(reranked_results):
                source = doc.metadata.get('source', 'Unknown')
                title = doc.metadata.get('title', 'No Title')
                relevance = doc.metadata.get('relevance_score', 'N/A')
                logger.info(f"  최종 {i+1}위: {source} | {title} | 점수: {relevance}")
            
            return reranked_results
            
        except Exception as e:
            logger.error(f"하이브리드 검색 실패: {e}")
            # 폴백: 벡터 검색만 사용
            logger.info("벡터 검색 폴백 실행...")
            try:
                logger.info("ChromaDB 벡터 검색 실행 중...")
                vector_results = self.vector_retriever.get_relevant_documents(query)
                logger.info(f"벡터 검색 폴백 완료: {len(vector_results)}개 문서")
                
                # 벡터 검색 결과 로깅
                for i, doc in enumerate(vector_results[:3]):
                    source = doc.metadata.get('source', 'Unknown')
                    title = doc.metadata.get('title', 'No Title')
                    logger.info(f"  벡터 검색 결과 {i+1}: {source} | {title}")
                
                return vector_results
            except Exception as vector_error:
                logger.error(f"벡터 검색 폴백도 실패: {vector_error}")
                return []
    
    def _rerank_results(self, query: str, documents: List[Document], k: int) -> List[Document]:
        """검색 결과 재순위화"""
        try:
            logger.info(f"재순위화 시작: {len(documents)}개 문서 처리 중...")
            scored_docs = []
            
            for i, doc in enumerate(documents):
                # 관련성 점수 계산 (간단한 키워드 매칭 + 메타데이터 가중치)
                score = self._calculate_relevance_score(query, doc)
                scored_docs.append((doc, score))
                
                # 상위 5개 문서의 점수만 로깅
                if i < 5:
                    source = doc.metadata.get('source', 'Unknown')
                    title = doc.metadata.get('title', 'No Title')
                    logger.info(f"  문서 {i+1} 점수: {score:.3f} | {source} | {title}")
            
            # 점수 기준 내림차순 정렬
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            logger.info(f"재순위화 완료: 상위 {k}개 문서 선택")
            
            # 상위 k개 반환하고 관련성 점수를 메타데이터에 저장
            final_docs = []
            for doc, score in scored_docs[:k]:
                doc.metadata['relevance_score'] = round(score, 3)
                final_docs.append(doc)
            
            return final_docs
            
        except Exception as e:
            logger.warning(f"재순위화 실패: {e}")
            return documents[:k]
    
    def _calculate_relevance_score(self, query: str, doc: Document) -> float:
        """문서 관련성 점수 계산"""
        try:
            score = 0.0
            
            # 1. 키워드 매칭 점수 (40%)
            query_words = set(re.findall(r'\w+', query.lower()))
            doc_words = set(re.findall(r'\w+', doc.page_content.lower()))
            
            if query_words:
                keyword_match = len(query_words.intersection(doc_words)) / len(query_words)
                score += keyword_match * 0.4
            
            # 2. 메타데이터 가중치 (30%)
            metadata_score = 0.0
            if 'file_type' in doc.metadata:
                # 문서 타입별 가중치
                file_type_weights = {
                    'pdf': 1.0,
                    'docx': 0.9,
                    'pptx': 0.8,
                    'excel': 0.7,
                    'code': 0.6
                }
                metadata_score += file_type_weights.get(doc.metadata['file_type'], 0.5)
            
            if 'kind' in doc.metadata:
                # 내용 타입별 가중치
                kind_weights = {
                    'text': 1.0,
                    'table': 0.8,
                    'code': 0.6
                }
                metadata_score += kind_weights.get(doc.metadata['kind'], 0.5)
            
            score += (metadata_score / 2) * 0.3
            
            # 3. 내용 길이 가중치 (20%)
            content_length = len(doc.page_content)
            if content_length > 0:
                # 적당한 길이(100-500자)를 선호
                if 100 <= content_length <= 500:
                    length_score = 1.0
                elif content_length < 100:
                    length_score = content_length / 100
                else:
                    length_score = max(0.5, 1000 / content_length)
                
                score += length_score * 0.2
            
            # 4. 최신성 가중치 (10%)
            if 'processed_at' in doc.metadata:
                # 최신 문서에 약간의 보너스
                score += 0.1
            
            return min(score, 1.0)  # 최대 1.0점
            
        except Exception as e:
            logger.warning(f"관련성 점수 계산 실패: {e}")
            return 0.5  # 기본 점수
    
    def get_search_stats(self) -> Dict[str, Any]:
        """검색 통계 정보 반환"""
        return {
            'bm25_weight': self.bm25_weight,
            'vector_weight': self.vector_weight,
            'total_documents': len(self.documents),
            'search_k': self.k
        }

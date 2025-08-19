#!/usr/bin/env python3
"""
검색 서비스 모듈
검색 관련 비즈니스 로직 처리
"""

import logging
from typing import List, Dict, Any, Optional
from ..core.search_engine import HybridSearchEngine
from ..core.vector_db_manager import VectorDBManager

logger = logging.getLogger(__name__)

class SearchService:
    """검색 서비스 클래스"""
    
    def __init__(self, search_engine: HybridSearchEngine, vector_db_manager: VectorDBManager):
        self.search_engine = search_engine
        self.vector_db_manager = vector_db_manager
    
    def search_documents(self, query: str, k: int = 3, 
                        bm25_weight: float = None, vector_weight: float = None) -> Dict[str, Any]:
        """문서 검색 실행"""
        try:
            logger.info(f"검색 요청: '{query[:50]}...' (k={k})")
            
            # 하이브리드 검색 실행
            search_results = self.search_engine.search(
                query=query,
                k=k,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight
            )
            
            # 검색 통계 수집
            search_stats = self.search_engine.get_search_stats()
            
            # 결과 포맷팅
            formatted_results = []
            for i, doc in enumerate(search_results):
                formatted_doc = {
                    'rank': i + 1,
                    'content': doc.page_content[:200] + '...' if len(doc.page_content) > 200 else doc.page_content,
                    'source': doc.metadata.get('source', 'Unknown'),
                    'title': doc.metadata.get('title', 'No Title'),
                    'file_type': doc.metadata.get('file_type', 'Unknown'),
                    'relevance_score': doc.metadata.get('relevance_score', 0.0),
                    'metadata': doc.metadata
                }
                formatted_results.append(formatted_doc)
            
            logger.info(f"검색 완료: {len(formatted_results)}개 결과")
            
            return {
                'success': True,
                'query': query,
                'results': formatted_results,
                'total_results': len(formatted_results),
                'search_stats': search_stats
            }
            
        except Exception as e:
            logger.error(f"검색 실패: {e}")
            return {
                'success': False,
                'error': str(e),
                'query': query,
                'results': []
            }
    
    def get_search_suggestions(self, partial_query: str, limit: int = 5) -> List[str]:
        """검색 제안어 생성"""
        try:
            # 간단한 키워드 기반 제안 (실제로는 더 정교한 알고리즘 사용)
            suggestions = []
            
            # 일반적인 검색 패턴 제안
            common_patterns = [
                "문서 찾기",
                "코드 검색", 
                "설정 확인",
                "오류 해결",
                "사용법 안내"
            ]
            
            for pattern in common_patterns:
                if partial_query.lower() in pattern.lower():
                    suggestions.append(pattern)
            
            # 제안어가 부족하면 일반적인 것들 추가
            while len(suggestions) < limit:
                for pattern in common_patterns:
                    if pattern not in suggestions:
                        suggestions.append(pattern)
                        break
                    if len(suggestions) >= limit:
                        break
            
            return suggestions[:limit]
            
        except Exception as e:
            logger.error(f"검색 제안 생성 실패: {e}")
            return []
    
    def get_search_analytics(self, time_range: str = "7d") -> Dict[str, Any]:
        """검색 분석 데이터 반환"""
        try:
            # 실제 구현에서는 데이터베이스에서 검색 통계 조회
            analytics = {
                'total_searches': 0,
                'popular_queries': [],
                'search_success_rate': 0.0,
                'average_response_time': 0.0,
                'top_sources': []
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"검색 분석 데이터 조회 실패: {e}")
            return {}
    
    def update_search_weights(self, bm25_weight: float, vector_weight: float) -> bool:
        """검색 가중치 업데이트"""
        try:
            self.search_engine.update_weights(bm25_weight, vector_weight)
            logger.info(f"검색 가중치 업데이트 완료: BM25={bm25_weight}, Vector={vector_weight}")
            return True
            
        except Exception as e:
            logger.error(f"검색 가중치 업데이트 실패: {e}")
            return False

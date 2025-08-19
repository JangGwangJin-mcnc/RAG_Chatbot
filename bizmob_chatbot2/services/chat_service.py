#!/usr/bin/env python3
"""
채팅 서비스 모듈
채팅 관련 비즈니스 로직 처리
"""

import logging
from typing import List, Dict, Any
from ..core.chat_engine import ChatEngine
from ..core.search_engine import HybridSearchEngine

logger = logging.getLogger(__name__)

class ChatService:
    """채팅 서비스 클래스"""
    
    def __init__(self, chat_engine: ChatEngine, search_engine: HybridSearchEngine):
        self.chat_engine = chat_engine
        self.search_engine = search_engine
    
    def process_chat_message(self, message: str, user_id: str = None) -> Dict[str, Any]:
        """채팅 메시지 처리"""
        try:
            # 1. 검색 실행
            search_results = self.search_engine.search(message)
            
            # 2. 답변 생성
            response = self.chat_engine.generate_response(message, search_results)
            
            # 3. 결과 반환
            return {
                'success': True,
                'response': response,
                'search_results': len(search_results),
                'user_id': user_id
            }
            
        except Exception as e:
            logger.error(f"채팅 메시지 처리 실패: {e}")
            return {
                'success': False,
                'error': str(e),
                'user_id': user_id
            }
    
    def get_chat_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """채팅 히스토리 조회"""
        try:
            # 실제 구현에서는 데이터베이스에서 조회
            return []
        except Exception as e:
            logger.error(f"채팅 히스토리 조회 실패: {e}")
            return []
    
    def clear_chat_history(self, user_id: str) -> bool:
        """채팅 히스토리 삭제"""
        try:
            # 실제 구현에서는 데이터베이스에서 삭제
            return True
        except Exception as e:
            logger.error(f"채팅 히스토리 삭제 실패: {e}")
            return False

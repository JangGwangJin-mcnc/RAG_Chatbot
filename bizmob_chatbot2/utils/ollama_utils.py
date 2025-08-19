#!/usr/bin/env python3
"""
Ollama 유틸리티 모듈
Ollama API와 상호작용하는 함수들을 제공합니다.
"""

import requests
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

class OllamaUtils:
    """Ollama 유틸리티 클래스"""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.timeout = 30
    
    def get_available_models(self) -> List[Dict[str, Any]]:
        """사용 가능한 Ollama 모델 목록을 가져옵니다."""
        try:
            response = self.session.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            
            data = response.json()
            models = data.get("models", [])
            
            logger.info(f"사용 가능한 모델 {len(models)}개 발견")
            return models
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API 요청 실패: {e}")
            return []
        except Exception as e:
            logger.error(f"모델 목록 가져오기 실패: {e}")
            return []
    
    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """특정 모델의 정보를 가져옵니다."""
        try:
            response = self.session.get(f"{self.base_url}/api/show", 
                                     params={"name": model_name})
            response.raise_for_status()
            
            model_info = response.json()
            logger.info(f"모델 정보 조회 성공: {model_name}")
            return model_info
            
        except requests.exceptions.RequestException as e:
            logger.error(f"모델 정보 요청 실패: {e}")
            return None
        except Exception as e:
            logger.error(f"모델 정보 가져오기 실패: {e}")
            return None
    
    def check_model_status(self, model_name: str) -> bool:
        """모델이 사용 가능한지 확인합니다."""
        try:
            response = self.session.post(f"{self.base_url}/api/generate",
                                       json={
                                           "model": model_name,
                                           "prompt": "test",
                                           "stream": False
                                       })
            
            if response.status_code == 200:
                logger.info(f"모델 {model_name} 상태 확인 성공")
                return True
            else:
                logger.warning(f"모델 {model_name} 상태 확인 실패: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"모델 상태 확인 실패: {e}")
            return False
    
    def pull_model(self, model_name: str) -> bool:
        """모델을 다운로드합니다."""
        try:
            response = self.session.post(f"{self.base_url}/api/pull",
                                       json={"name": model_name})
            response.raise_for_status()
            
            logger.info(f"모델 {model_name} 다운로드 성공")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"모델 다운로드 요청 실패: {e}")
            return False
        except Exception as e:
            logger.error(f"모델 다운로드 실패: {e}")
            return False
    
    def delete_model(self, model_name: str) -> bool:
        """모델을 삭제합니다."""
        try:
            response = self.session.delete(f"{self.base_url}/api/delete",
                                         json={"name": model_name})
            response.raise_for_status()
            
            logger.info(f"모델 {model_name} 삭제 성공")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"모델 삭제 요청 실패: {e}")
            return False
        except Exception as e:
            logger.error(f"모델 삭제 실패: {e}")
            return False

def get_available_models() -> List[Dict[str, Any]]:
    """사용 가능한 Ollama 모델 목록을 가져오는 편의 함수"""
    utils = OllamaUtils()
    return utils.get_available_models()

def check_model_status(model_name: str) -> bool:
    """모델 상태를 확인하는 편의 함수"""
    utils = OllamaUtils()
    return utils.check_model_status(model_name)

if __name__ == "__main__":
    # 테스트 실행
    utils = OllamaUtils()
    models = utils.get_available_models()
    print(f"사용 가능한 모델: {len(models)}개")
    
    for model in models:
        print(f"  - {model.get('name', 'Unknown')}")

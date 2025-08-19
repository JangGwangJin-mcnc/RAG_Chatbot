#!/usr/bin/env python3
"""
애플리케이션 설정 모듈
전역 설정 및 환경 변수 관리
"""

import os
from typing import Dict, Any
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

class AppConfig:
    """애플리케이션 설정 클래스"""
    
    # 기본 설정
    APP_NAME = "bizMOB RAG 챗봇"
    APP_VERSION = "2.0.0"
    APP_DESCRIPTION = "LangChain 기반 RAG 챗봇 시스템"
    
    # 환경 설정
    ENV = os.getenv("ENV", "development")
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"
    
    # API 설정
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    # 모델 설정
    DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "llama3.2")
    DEFAULT_EMBEDDING_MODEL = os.getenv("DEFAULT_EMBEDDING_MODEL", "jhgan/ko-sroberta-multitask")
    
    # 벡터 DB 설정
    VECTOR_DB_TYPE = os.getenv("VECTOR_DB_TYPE", "chroma")  # chroma, faiss
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./vector_db/chroma")
    FAISS_DB_PATH = os.getenv("FAISS_DB_PATH", "./vector_db/faiss")
    
    # 파일 업로드 설정
    MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "100"))  # MB
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./uploads")
    ALLOWED_EXTENSIONS = {
        'pdf', 'docx', 'pptx', 'xlsx', 'txt', 'md',
        'py', 'js', 'ts', 'java', 'cpp', 'c', 'html', 'css'
    }
    
    # 검색 설정
    DEFAULT_SEARCH_K = int(os.getenv("DEFAULT_SEARCH_K", "8"))
    FINAL_SEARCH_K = int(os.getenv("FINAL_SEARCH_K", "3"))
    BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.3"))
    VECTOR_WEIGHT = float(os.getenv("VECTOR_WEIGHT", "0.7"))
    
    # 청킹 설정
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
    
    # 로깅 설정
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_DIR = "./logs"
    
    # 보안 설정
    SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-here")
    SESSION_TIMEOUT = int(os.getenv("SESSION_TIMEOUT", "3600"))  # seconds
    
    # 성능 설정
    MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "10"))
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))  # seconds
    
    @classmethod
    def get_all_config(cls) -> Dict[str, Any]:
        """모든 설정 반환"""
        return {
            'app_name': cls.APP_NAME,
            'app_version': cls.APP_VERSION,
            'app_description': cls.APP_DESCRIPTION,
            'environment': cls.ENV,
            'debug': cls.DEBUG,
            'vector_db_type': cls.VECTOR_DB_TYPE,
            'default_llm_model': cls.DEFAULT_LLM_MODEL,
            'default_embedding_model': cls.DEFAULT_EMBEDDING_MODEL,
            'search_k': cls.DEFAULT_SEARCH_K,
            'chunk_size': cls.CHUNK_SIZE,
            'chunk_overlap': cls.CHUNK_OVERLAP
        }
    
    @classmethod
    def is_production(cls) -> bool:
        """프로덕션 환경 여부 확인"""
        return cls.ENV.lower() == "production"
    
    @classmethod
    def is_development(cls) -> bool:
        """개발 환경 여부 확인"""
        return cls.ENV.lower() == "development"
    
    @classmethod
    def get_vector_db_path(cls) -> str:
        """벡터 DB 경로 반환"""
        if cls.VECTOR_DB_TYPE.lower() == "faiss":
            return cls.FAISS_DB_PATH
        return cls.CHROMA_DB_PATH

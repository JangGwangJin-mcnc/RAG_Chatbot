# bizmob_chatbot2 개발자 가이드

## 🚀 **개발 환경 설정**

### **1. 개발 도구 요구사항**

#### **필수 소프트웨어**
- **Python**: 3.8 이상
- **Git**: 버전 관리
- **IDE**: VS Code, PyCharm 등 (선택사항)
- **가상환경**: venv 또는 conda

#### **권장 개발 도구**
- **VS Code Extensions**:
  - Python
  - Python Docstring Generator
  - Python Type Hint
  - Streamlit
  - GitLens

### **2. 개발 환경 설정**

#### **가상환경 설정**
```bash
# 가상환경 생성
python -m venv venv

# 가상환경 활성화
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# 개발 의존성 설치
pip install -r requirements.txt
pip install -r requirements_multiformat.txt

# 개발 도구 설치
pip install black flake8 mypy pytest
```

#### **환경변수 설정**
```bash
# .env 파일 생성
cp env_example.txt .env

# 개발 환경 설정
ENV=development
DEBUG=True
LOG_LEVEL=DEBUG
```

### **3. 프로젝트 구조 이해**

#### **핵심 디렉토리 역할**
```
bizmob_chatbot2/
├── core/           # RAG 핵심 로직 (수정 금지)
├── services/       # 비즈니스 로직 (확장 가능)
├── ui/             # UI 컴포넌트 (확장 가능)
├── config/         # 설정 관리 (확장 가능)
├── utils/          # 유틸리티 함수 (확장 가능)
└── tests/          # 테스트 코드 (필수)
```

## 🔧 **코딩 표준**

### **1. Python 코딩 스타일**

#### **PEP 8 준수**
```python
# 좋은 예시
def process_document(file_path: str, chunk_size: int = 800) -> List[Document]:
    """문서를 처리하고 청킹합니다.
    
    Args:
        file_path: 처리할 파일 경로
        chunk_size: 청크 크기
        
    Returns:
        청킹된 문서 리스트
    """
    try:
        # 파일 로드
        documents = load_file(file_path)
        
        # 청킹 처리
        chunked_docs = chunk_documents(documents, chunk_size)
        
        return chunked_docs
        
    except FileNotFoundError:
        logger.error(f"파일을 찾을 수 없습니다: {file_path}")
        return []
```

#### **타입 힌트 사용**
```python
from typing import List, Dict, Any, Optional

def search_documents(
    query: str,
    k: int = 3,
    filters: Optional[Dict[str, Any]] = None
) -> List[Document]:
    """문서를 검색합니다."""
    pass
```

### **2. 문서화 표준**

#### **Docstring 형식**
```python
def complex_function(param1: str, param2: int) -> bool:
    """복잡한 함수에 대한 상세한 설명.
    
    이 함수는 여러 단계의 처리를 수행하며, 각 단계마다
    상세한 로깅을 제공합니다.
    
    Args:
        param1: 첫 번째 매개변수에 대한 설명
        param2: 두 번째 매개변수에 대한 설명
        
    Returns:
        함수 실행 결과에 대한 설명
        
    Raises:
        ValueError: param2가 음수일 때
        FileNotFoundError: 파일을 찾을 수 없을 때
        
    Example:
        >>> result = complex_function("test", 5)
        >>> print(result)
        True
    """
    pass
```

#### **README 업데이트**
- 새로운 기능 추가 시 README.md 업데이트
- API 변경 시 API 문서 업데이트
- 폴더 구조 변경 시 folder_structure.md 업데이트

## 🧪 **테스트 작성**

### **1. 테스트 구조**

#### **테스트 디렉토리 구조**
```
tests/
├── test_core/          # Core 모듈 테스트
├── test_services/      # Services 모듈 테스트
├── test_ui/            # UI 모듈 테스트
└── conftest.py         # 공통 테스트 설정
```

#### **테스트 파일 명명 규칙**
```python
# test_[모듈명].py
test_document_processor.py
test_search_engine.py
test_chat_service.py
```

### **2. 테스트 작성 예시**

#### **단위 테스트**
```python
import pytest
from unittest.mock import Mock, patch
from core.document_processor import DocumentProcessor

class TestDocumentProcessor:
    """DocumentProcessor 클래스 테스트"""
    
    def setup_method(self):
        """각 테스트 메서드 실행 전 설정"""
        self.processor = DocumentProcessor(chunk_size=800, overlap=120)
    
    def test_init_with_default_values(self):
        """기본값으로 초기화 테스트"""
        assert self.processor.chunk_size == 800
        assert self.processor.overlap == 120
    
    def test_get_supported_file_types(self):
        """지원 파일 형식 반환 테스트"""
        supported_types = self.processor.get_supported_file_types()
        
        assert 'pdf' in supported_types
        assert 'docx' in supported_types
        assert 'pptx' in supported_types
        assert 'xlsx' in supported_types
    
    @patch('fitz.open')
    def test_load_pdf_document_success(self, mock_fitz_open):
        """PDF 문서 로드 성공 테스트"""
        # Mock 설정
        mock_doc = Mock()
        mock_page = Mock()
        mock_page.get_text.return_value = "테스트 PDF 내용"
        mock_doc.__len__.return_value = 1
        mock_doc.load_page.return_value = mock_page
        mock_fitz_open.return_value = mock_doc
        
        # 테스트 실행
        result = self.processor.load_pdf_document("test.pdf")
        
        # 검증
        assert len(result) == 1
        assert result[0].page_content == "테스트 PDF 내용"
        assert result[0].metadata['file_type'] == 'pdf'
    
    def test_load_pdf_document_file_not_found(self):
        """PDF 문서 로드 실패 테스트 (파일 없음)"""
        result = self.processor.load_pdf_document("nonexistent.pdf")
        assert result == []
```

#### **통합 테스트**
```python
import pytest
from services.chat_service import ChatService
from core.chat_engine import ChatEngine
from core.search_engine import HybridSearchEngine

class TestChatServiceIntegration:
    """ChatService 통합 테스트"""
    
    def setup_method(self):
        """테스트 설정"""
        self.chat_engine = Mock(spec=ChatEngine)
        self.search_engine = Mock(spec=HybridSearchEngine)
        self.chat_service = ChatService(self.chat_engine, self.search_engine)
    
    def test_process_chat_message_success(self):
        """채팅 메시지 처리 성공 테스트"""
        # Mock 설정
        mock_docs = [Mock(), Mock()]
        self.search_engine.search.return_value = mock_docs
        self.chat_engine.generate_response.return_value = "테스트 응답"
        
        # 테스트 실행
        result = self.chat_service.process_chat_message("테스트 질문", "user123")
        
        # 검증
        assert result['success'] is True
        assert result['response'] == "테스트 응답"
        assert result['search_results'] == 2
        assert result['user_id'] == "user123"
    
    def test_process_chat_message_failure(self):
        """채팅 메시지 처리 실패 테스트"""
        # Mock 설정 - 예외 발생
        self.search_engine.search.side_effect = Exception("검색 실패")
        
        # 테스트 실행
        result = self.chat_service.process_chat_message("테스트 질문", "user123")
        
        # 검증
        assert result['success'] is False
        assert "검색 실패" in result['error']
```

### **3. 테스트 실행**

#### **전체 테스트 실행**
```bash
# 모든 테스트 실행
pytest

# 특정 디렉토리 테스트
pytest tests/test_core/

# 특정 파일 테스트
pytest tests/test_core/test_document_processor.py

# 특정 테스트 메서드 실행
pytest tests/test_core/test_document_processor.py::TestDocumentProcessor::test_init_with_default_values
```

#### **테스트 커버리지**
```bash
# 커버리지와 함께 테스트 실행
pytest --cov=core --cov=services --cov=ui

# HTML 리포트 생성
pytest --cov=core --cov=services --cov=ui --cov-report=html
```

## 🔄 **새 기능 개발**

### **1. 새 서비스 추가**

#### **서비스 클래스 생성**
```python
# services/new_service.py
#!/usr/bin/env python3
"""
새로운 서비스 모듈
새로운 비즈니스 로직을 담당
"""

import logging
from typing import Dict, Any
from ..core.related_module import RelatedClass

logger = logging.getLogger(__name__)

class NewService:
    """새로운 서비스 클래스"""
    
    def __init__(self, dependency: RelatedClass):
        self.dependency = dependency
    
    def process_request(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """요청을 처리합니다."""
        try:
            # 비즈니스 로직 구현
            result = self._process_business_logic(request_data)
            
            return {
                'success': True,
                'data': result
            }
            
        except Exception as e:
            logger.error(f"요청 처리 실패: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _process_business_logic(self, data: Dict[str, Any]) -> Any:
        """실제 비즈니스 로직 처리"""
        # 구현 내용
        pass
```

#### **서비스 등록**
```python
# services/__init__.py
from .new_service import NewService

__all__ = [
    'ChatService',
    'FileService', 
    'SearchService',
    'NewService'  # 새로 추가
]
```

### **2. 새 UI 컴포넌트 추가**

#### **컴포넌트 생성**
```python
# ui/new_component.py
#!/usr/bin/env python3
"""
새로운 UI 컴포넌트
새로운 사용자 인터페이스 요소
"""

import streamlit as st
from typing import Dict, Any

class NewComponent:
    """새로운 UI 컴포넌트 클래스"""
    
    def __init__(self):
        self.title = "새로운 컴포넌트"
    
    def render(self, data: Dict[str, Any] = None):
        """컴포넌트를 렌더링합니다."""
        st.markdown(f"## {self.title}")
        
        if data:
            self._render_data(data)
        else:
            self._render_empty_state()
    
    def _render_data(self, data: Dict[str, Any]):
        """데이터가 있을 때 렌더링"""
        st.json(data)
    
    def _render_empty_state(self):
        """데이터가 없을 때 렌더링"""
        st.info("표시할 데이터가 없습니다.")
```

#### **컴포넌트 등록**
```python
# ui/__init__.py
from .new_component import NewComponent

__all__ = [
    'CSSLoader',
    'ThemeManager',
    'NewComponent'  # 새로 추가
]
```

### **3. 새 설정 추가**

#### **설정 클래스 확장**
```python
# config/app_config.py
class AppConfig:
    # 기존 설정...
    
    # 새로운 설정 추가
    NEW_FEATURE_ENABLED = os.getenv("NEW_FEATURE_ENABLED", "False").lower() == "true"
    NEW_FEATURE_TIMEOUT = int(os.getenv("NEW_FEATURE_TIMEOUT", "30"))
    
    @classmethod
    def get_all_config(cls) -> Dict[str, Any]:
        config = super().get_all_config()
        config.update({
            'new_feature_enabled': cls.NEW_FEATURE_ENABLED,
            'new_feature_timeout': cls.NEW_FEATURE_TIMEOUT
        })
        return config
```

#### **환경변수 예시 업데이트**
```bash
# env_example.txt에 추가
NEW_FEATURE_ENABLED=False
NEW_FEATURE_TIMEOUT=30
```

## 🚨 **문제 해결 및 디버깅**

### **1. 로깅 활용**

#### **로깅 설정**
```python
import logging

# 로거 설정
logger = logging.getLogger(__name__)

# 로깅 예시
logger.debug("디버그 정보")
logger.info("일반 정보")
logger.warning("경고 메시지")
logger.error("오류 메시지")
logger.critical("치명적 오류")
```

#### **로깅 레벨 조정**
```bash
# .env 파일에서 로그 레벨 설정
LOG_LEVEL=DEBUG    # 개발 시 상세 로그
LOG_LEVEL=INFO     # 운영 시 일반 로그
```

### **2. 디버깅 기법**

#### **Streamlit 디버깅**
```python
import streamlit as st

# 디버그 정보 표시
st.write("디버그 정보:", debug_data)

# 세션 상태 확인
st.write("세션 상태:", st.session_state)

# 예외 처리 및 표시
try:
    result = risky_operation()
except Exception as e:
    st.error(f"오류 발생: {e}")
    st.exception(e)  # 스택 트레이스 표시
```

#### **Python 디버거 사용**
```python
import pdb

def complex_function():
    # 중단점 설정
    pdb.set_trace()
    
    # 복잡한 로직...
    pass
```

### **3. 성능 모니터링**

#### **시간 측정**
```python
import time
from functools import wraps

def measure_time(func):
    """함수 실행 시간을 측정하는 데코레이터"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        
        logger.info(f"{func.__name__} 실행 시간: {end_time - start_time:.2f}초")
        return result
    
    return wrapper

@measure_time
def slow_function():
    """실행 시간을 측정할 함수"""
    time.sleep(1)
    return "완료"
```

#### **메모리 사용량 모니터링**
```python
import psutil
import os

def log_memory_usage():
    """메모리 사용량을 로깅합니다."""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    
    logger.info(f"메모리 사용량: {memory_info.rss / 1024 / 1024:.2f} MB")
```

## 📚 **문서화 및 유지보수**

### **1. 코드 주석**

#### **인라인 주석**
```python
# 복잡한 알고리즘에 대한 설명
def complex_algorithm(data):
    # 1단계: 데이터 전처리
    processed_data = preprocess(data)
    
    # 2단계: 핵심 계산
    result = core_calculation(processed_data)
    
    # 3단계: 후처리 및 반환
    return postprocess(result)
```

#### **블록 주석**
```python
"""
이 함수는 다음과 같은 복잡한 처리를 수행합니다:

1. 입력 데이터 검증
2. 데이터베이스 쿼리 실행
3. 결과 포맷팅
4. 캐시 업데이트

주의사항:
- 대용량 데이터 처리 시 메모리 사용량 주의
- 데이터베이스 연결 타임아웃 설정 필요
"""
def complex_processing_function(data):
    pass
```

### **2. 변경 이력 관리**

#### **CHANGELOG 작성**
```markdown
# Changelog

## [2.1.0] - 2025-01-XX

### Added
- 새로운 검색 알고리즘 추가
- 다크 테마 지원
- 파일 업로드 진행률 표시

### Changed
- 검색 성능 개선 (20% 향상)
- UI 반응성 개선

### Fixed
- 메모리 누수 문제 해결
- 검색 결과 정렬 오류 수정

### Deprecated
- 구형 API 엔드포인트 제거 예정
```

#### **Git 커밋 메시지 규칙**
```bash
# 기능 추가
git commit -m "feat: 새로운 검색 알고리즘 추가"

# 버그 수정
git commit -m "fix: 메모리 누수 문제 해결"

# 문서 업데이트
git commit -m "docs: API 문서 업데이트"

# 리팩토링
git commit -m "refactor: 검색 엔진 코드 정리"

# 테스트 추가
git commit -m "test: 새로운 기능에 대한 테스트 추가"
```

## 🤝 **기여 가이드**

### **1. 기여 프로세스**

#### **1단계: 이슈 생성**
- 버그 리포트 또는 기능 요청 이슈 생성
- 상세한 설명과 재현 단계 제공

#### **2단계: 브랜치 생성**
```bash
# 메인 브랜치에서 새 브랜치 생성
git checkout -b feature/new-feature
# 또는
git checkout -b fix/bug-description
```

#### **3단계: 개발 및 테스트**
- 코드 작성
- 단위 테스트 작성
- 기존 테스트 통과 확인

#### **4단계: 커밋 및 푸시**
```bash
git add .
git commit -m "feat: 새로운 기능 추가"
git push origin feature/new-feature
```

#### **5단계: Pull Request 생성**
- 상세한 설명과 변경 사항 제공
- 리뷰어 지정
- CI/CD 통과 확인

### **2. 코드 리뷰 체크리스트**

#### **기능적 측면**
- [ ] 요구사항을 정확히 구현했는가?
- [ ] 에러 처리가 적절한가?
- [ ] 성능에 문제가 없는가?

#### **코드 품질**
- [ ] 코드가 읽기 쉬운가?
- [ ] 적절한 주석이 있는가?
- [ ] 타입 힌트가 사용되었는가?

#### **테스트**
- [ ] 단위 테스트가 작성되었는가?
- [ ] 기존 테스트가 통과하는가?
- [ ] 테스트 커버리지가 적절한가?

---

**이 가이드는 bizmob_chatbot2 프로젝트에 기여하려는 개발자를 위한 상세한 안내서입니다.**
**질문이나 제안사항이 있으면 GitHub Issues를 통해 문의해주세요.**

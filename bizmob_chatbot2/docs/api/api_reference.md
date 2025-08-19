# bizmob_chatbot2 API 참조 문서

## 🔧 **Core API**

### **DocumentProcessor**
문서 처리 및 청킹을 담당하는 핵심 클래스

#### **메서드**
```python
class DocumentProcessor:
    def __init__(self, chunk_size: int = 800, overlap: int = 120)
    def get_supported_file_types(self) -> dict
    def load_pdf_document(self, file_path: str) -> List[Document]
    def load_pptx_document(self, file_path: str) -> List[Document]
    def load_docx_document(self, file_path: str) -> List[Document]
    def load_excel_document(self, file_path: str) -> List[Document]
    def load_code_document(self, file_path: str) -> List[Document]
    def process_documents(self, documents: List[Document]) -> List[Document]
    def extract_metadata(self, document: Document) -> Dict[str, Any]
```

#### **사용 예시**
```python
from core.document_processor import DocumentProcessor

# 문서 프로세서 초기화
processor = DocumentProcessor(chunk_size=800, overlap=120)

# PDF 문서 로드
documents = processor.load_pdf_document("example.pdf")

# 문서 청킹
chunked_docs = processor.process_documents(documents)
```

### **HybridSearchEngine**
BM25와 벡터 검색을 결합한 하이브리드 검색 엔진

#### **메서드**
```python
class HybridSearchEngine:
    def __init__(self, vector_store, documents: List[Document], k: int = 8,
                 bm25_weight: float = 0.3, vector_weight: float = 0.7)
    def update_weights(self, bm25_weight: float, vector_weight: float)
    def search(self, query: str, k: int = 3,
               bm25_weight: float = None, vector_weight: float = None) -> List[Document]
    def get_search_stats(self) -> Dict[str, Any]
```

#### **사용 예시**
```python
from core.search_engine import HybridSearchEngine

# 검색 엔진 초기화
search_engine = HybridSearchEngine(
    vector_store=vector_store,
    documents=documents,
    k=8,
    bm25_weight=0.3,
    vector_weight=0.7
)

# 검색 실행
results = search_engine.search("API 사용법", k=3)
```

### **ChatEngine**
LLM 기반 채팅 엔진

#### **메서드**
```python
class ChatEngine:
    def __init__(self, llm_model: str = "llama3.2")
    def get_embedding_model(self, model_name: str = None)
    def load_vector_store(self, vector_db_path: str)
    def get_rag_chain(self, retriever)
    def generate_response(self, query: str, context_docs: List[Document]) -> str
```

## 🚀 **Services API**

### **ChatService**
채팅 관련 비즈니스 로직 처리

#### **메서드**
```python
class ChatService:
    def __init__(self, chat_engine: ChatEngine, search_engine: HybridSearchEngine)
    def process_chat_message(self, message: str, user_id: str = None) -> Dict[str, Any]
    def get_chat_history(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]
    def clear_chat_history(self, user_id: str) -> bool
```

#### **사용 예시**
```python
from services.chat_service import ChatService

# 채팅 서비스 초기화
chat_service = ChatService(chat_engine, search_engine)

# 채팅 메시지 처리
result = chat_service.process_chat_message("안녕하세요", user_id="user123")
```

### **FileService**
파일 업로드 및 관리 서비스

#### **메서드**
```python
class FileService:
    def __init__(self, upload_dir: str = "./uploads")
    def upload_file(self, file, user_id: str = None) -> Dict[str, Any]
    def get_file_list(self, file_type: str = None, user_id: str = None) -> List[Dict[str, Any]]
    def delete_file(self, file_path: str, user_id: str = None) -> bool
```

#### **사용 예시**
```python
from services.file_service import FileService

# 파일 서비스 초기화
file_service = FileService(upload_dir="./uploads")

# 파일 업로드
result = file_service.upload_file(uploaded_file, user_id="user123")

# 파일 목록 조회
files = file_service.get_file_list(file_type="document")
```

### **SearchService**
검색 관련 비즈니스 로직

#### **메서드**
```python
class SearchService:
    def __init__(self, search_engine: HybridSearchEngine, vector_db_manager: VectorDBManager)
    def search_documents(self, query: str, k: int = 3,
                        bm25_weight: float = None, vector_weight: float = None) -> Dict[str, Any]
    def get_search_suggestions(self, partial_query: str, limit: int = 5) -> List[str]
    def get_search_analytics(self, time_range: str = "7d") -> Dict[str, Any]
    def update_search_weights(self, bm25_weight: float, vector_weight: float) -> bool
```

## 🎨 **UI API**

### **CSSLoader**
CSS 파일 동적 로딩 및 관리

#### **메서드**
```python
class CSSLoader:
    def __init__(self, css_dir: str = "static/css")
    def load_css_file(self, filename: str) -> bool
    def load_multiple_css(self, filenames: List[str]) -> bool
    def load_theme(self, theme_name: str = "light") -> bool
    def load_all_css(self) -> bool
    def get_loaded_css(self) -> set
    def reload_css(self, filename: str) -> bool
```

#### **사용 예시**
```python
from ui.css_loader import CSSLoader

# CSS 로더 초기화
css_loader = CSSLoader()

# 모든 CSS 로드
css_loader.load_all_css()

# 특정 테마 로드
css_loader.load_theme("dark")
```

### **ThemeManager**
테마 관리 및 전환

#### **메서드**
```python
class ThemeManager:
    def __init__(self)
    def apply_theme(self, theme_name: str) -> bool
    def get_theme_colors(self, theme_name: str = None) -> Dict[str, str]
    def show_theme_selector(self)
    def get_available_themes(self) -> Dict[str, Dict[str, Any]]
    def reset_to_default_theme(self) -> bool
```

#### **사용 예시**
```python
from ui.theme_manager import ThemeManager

# 테마 매니저 초기화
theme_manager = ThemeManager()

# 테마 적용
theme_manager.apply_theme("dark")

# 테마 선택기 표시
theme_manager.show_theme_selector()
```

### **MainDashboard**
메인 대시보드 컴포넌트

#### **메서드**
```python
class MainDashboard:
    def __init__(self)
    def render(self, user_data: Dict[str, Any] = None)
```

#### **사용 예시**
```python
from ui.dashboard.main_dashboard import MainDashboard

# 대시보드 초기화
dashboard = MainDashboard()

# 대시보드 렌더링
dashboard.render(user_data={"user_id": "user123"})
```

## ⚙️ **Config API**

### **AppConfig**
애플리케이션 전역 설정

#### **클래스 변수**
```python
class AppConfig:
    APP_NAME = "bizMOB RAG 챗봇"
    APP_VERSION = "2.0.0"
    ENV = os.getenv("ENV", "development")
    DEBUG = os.getenv("DEBUG", "True").lower() == "true"
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    VECTOR_DB_TYPE = os.getenv("VECTOR_DB_TYPE", "chroma")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
```

#### **클래스 메서드**
```python
@classmethod
def get_all_config(cls) -> Dict[str, Any]
@classmethod
def is_production(cls) -> bool
@classmethod
def is_development(cls) -> bool
@classmethod
def get_vector_db_path(cls) -> str
```

## 🛠️ **Utils API**

### **File Utils**
파일 처리 유틸리티 함수들

#### **함수**
```python
def get_file_type(filename: str) -> str
def validate_file(file) -> bool
def get_file_size(file_path: str) -> int
def get_file_extension(filename: str) -> str
def is_supported_file_type(filename: str) -> bool
```

### **Vector DB Utils**
벡터 데이터베이스 유틸리티

#### **함수**
```python
def connect_to_chroma_db(db_path: str)
def connect_to_faiss_db(db_path: str)
def create_vector_store(documents: List[Document], embedding_model)
def search_similar_documents(query: str, vector_store, k: int = 5)
```

## 📊 **응답 형식**

### **성공 응답**
```json
{
    "success": true,
    "data": {...},
    "message": "작업이 성공적으로 완료되었습니다."
}
```

### **오류 응답**
```json
{
    "success": false,
    "error": "오류 메시지",
    "error_code": "ERROR_CODE"
}
```

### **검색 결과 응답**
```json
{
    "success": true,
    "query": "검색 쿼리",
    "results": [
        {
            "rank": 1,
            "content": "문서 내용...",
            "source": "파일 경로",
            "title": "문서 제목",
            "relevance_score": 0.95
        }
    ],
    "total_results": 1,
    "search_stats": {...}
}
```

## 🔒 **보안 및 인증**

### **인증 요구사항**
- 대부분의 API는 사용자 인증이 필요합니다
- `user_id` 파라미터를 통해 사용자별 데이터 분리
- 관리자 기능은 별도의 권한 검증이 필요합니다

### **파일 업로드 제한**
- 지원 파일 형식: PDF, DOCX, PPTX, XLSX, 코드 파일 등
- 최대 파일 크기: 100MB (설정 가능)
- 파일 확장자 검증 및 보안 검사

## 📝 **사용 예시**

### **전체 워크플로우 예시**
```python
# 1. 설정 로드
from config.app_config import AppConfig
config = AppConfig.get_all_config()

# 2. 핵심 모듈 초기화
from core.document_processor import DocumentProcessor
from core.search_engine import HybridSearchEngine
from core.chat_engine import ChatEngine

processor = DocumentProcessor()
search_engine = HybridSearchEngine(...)
chat_engine = ChatEngine()

# 3. 서비스 초기화
from services.chat_service import ChatService
from services.file_service import FileService

chat_service = ChatService(chat_engine, search_engine)
file_service = FileService()

# 4. 파일 업로드 및 처리
upload_result = file_service.upload_file(uploaded_file)
if upload_result['success']:
    # 5. 채팅 메시지 처리
    chat_result = chat_service.process_chat_message("문서에 대해 질문")
```

---

**이 문서는 bizmob_chatbot2의 모든 API와 사용법을 상세히 설명합니다.**
**새로운 API 추가 시 이 문서를 함께 업데이트해주세요.**

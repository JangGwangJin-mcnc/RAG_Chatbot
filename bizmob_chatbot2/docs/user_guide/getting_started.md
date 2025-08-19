# bizmob_chatbot2 시작하기

## 🚀 **빠른 시작**

### **1. 환경 설정**

#### **시스템 요구사항**
- Python 3.8 이상
- 최소 4GB RAM
- 최소 2GB 디스크 공간

#### **설치 단계**
```bash
# 1. 저장소 클론
git clone <repository-url>
cd bizmob_chatbot2

# 2. 가상환경 생성 및 활성화
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# 3. 의존성 설치
pip install -r requirements.txt
```

### **2. 환경변수 설정**

#### **환경변수 파일 생성**
```bash
# 환경변수 예시 파일을 .env로 복사
cp env_example.txt .env
```

#### **필수 환경변수 설정**
```bash
# .env 파일 편집
ENV=development
DEBUG=True

# API 키 설정 (필요시)
OPENAI_API_KEY=your-openai-api-key-here
OLLAMA_BASE_URL=http://localhost:11434

# 모델 설정
DEFAULT_LLM_MODEL=llama3.2
DEFAULT_EMBEDDING_MODEL=jhgan/ko-sroberta-multitask

# 벡터 DB 설정
VECTOR_DB_TYPE=chroma
CHROMA_DB_PATH=./vector_db/chroma

# 파일 업로드 설정
MAX_FILE_SIZE=100
UPLOAD_FOLDER=./uploads
```

### **3. 애플리케이션 실행**

#### **메인 애플리케이션 실행**
```bash
streamlit run main.py
```

#### **특정 페이지 직접 실행**
```bash
# 채팅 페이지
streamlit run pages/1_Chat.py

# 대시보드 페이지 (향후 추가 예정)
streamlit run pages/2_Dashboard.py
```

## 📚 **기본 사용법**

### **1. 문서 업로드**

#### **지원 파일 형식**
- **문서**: PDF, DOCX, PPTX, XLSX
- **코드**: Python, JavaScript, TypeScript, Java, C/C++
- **데이터**: CSV, JSON, XML, TXT, MD

#### **업로드 단계**
1. **파일 선택**: 지원되는 파일 형식 중 하나 선택
2. **자동 분류**: 파일이 타입에 따라 자동으로 적절한 디렉토리에 저장
3. **벡터화**: 문서가 청킹되어 벡터 DB에 저장
4. **완료**: 업로드 성공 메시지 확인

#### **업로드 예시**
```python
# 파일 업로드 서비스 사용
from services.file_service import FileService

file_service = FileService()
result = file_service.upload_file(uploaded_file, user_id="user123")

if result['success']:
    print(f"파일 업로드 완료: {result['file_path']}")
else:
    print(f"업로드 실패: {result['error']}")
```

### **2. 채팅 및 검색**

#### **질문 입력**
- 자연어로 질문을 입력합니다
- 예: "API 사용법에 대해 알려줘", "오류 해결 방법은?", "코드 예시를 보여줘"

#### **검색 프로세스**
1. **1차 검색**: BM25 + 벡터 검색으로 k=8개 결과 검색
2. **2차 재순위화**: 메타데이터와 내용 기반으로 상위 k=3개 선택
3. **답변 생성**: 검색된 문서를 기반으로 LLM이 답변 생성

#### **검색 예시**
```python
# 검색 서비스 사용
from services.search_service import SearchService

search_service = SearchService(search_engine, vector_db_manager)
result = search_service.search_documents("API 사용법", k=3)

if result['success']:
    for doc in result['results']:
        print(f"순위 {doc['rank']}: {doc['title']}")
        print(f"내용: {doc['content'][:100]}...")
        print(f"관련성 점수: {doc['relevance_score']}")
```

### **3. 테마 변경**

#### **사용 가능한 테마**
- **라이트 테마**: 밝고 깔끔한 기본 테마
- **다크 테마**: 눈의 피로를 줄이는 어두운 테마
- **블루 테마**: 전문적이고 신뢰감 있는 파란색 테마

#### **테마 변경 방법**
1. **사이드바**: 왼쪽 사이드바에서 "🎨 테마 선택" 섹션 확인
2. **테마 선택**: 원하는 테마를 드롭다운에서 선택
3. **실시간 적용**: 선택 즉시 테마가 적용됨
4. **세션 유지**: 선택한 테마는 세션 동안 유지

#### **테마 변경 예시**
```python
# 테마 매니저 사용
from ui.theme_manager import ThemeManager

theme_manager = ThemeManager()

# 라이트 테마 적용
theme_manager.apply_theme("light")

# 다크 테마 적용
theme_manager.apply_theme("dark")

# 블루 테마 적용
theme_manager.apply_theme("blue")
```

## 🎯 **고급 기능**

### **1. 검색 가중치 조정**

#### **가중치 설정**
- **BM25 가중치**: 키워드 기반 검색의 중요도 (기본값: 0.3)
- **벡터 가중치**: 의미 기반 검색의 중요도 (기본값: 0.7)

#### **가중치 조정 예시**
```python
# 검색 서비스에서 가중치 조정
result = search_service.search_documents(
    query="API 사용법",
    k=3,
    bm25_weight=0.5,    # 키워드 검색 강화
    vector_weight=0.5    # 의미 검색 강화
)

# 또는 검색 엔진에서 직접 조정
search_engine.update_weights(bm25_weight=0.4, vector_weight=0.6)
```

### **2. 문서 청킹 설정**

#### **청킹 파라미터**
- **CHUNK_SIZE**: 문서 청크 크기 (기본값: 800)
- **CHUNK_OVERLAP**: 청크 간 겹침 (기본값: 120)

#### **환경변수로 설정**
```bash
# .env 파일에서 설정
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
```

#### **코드에서 설정**
```python
from core.document_processor import DocumentProcessor

# 청킹 크기 조정
processor = DocumentProcessor(chunk_size=1000, overlap=150)
```

### **3. 벡터 DB 백엔드 선택**

#### **지원 백엔드**
- **ChromaDB**: 기본 백엔드, 메타데이터 지원
- **FAISS**: 고성능 벡터 검색, 대용량 데이터에 적합

#### **백엔드 설정**
```bash
# .env 파일에서 설정
VECTOR_DB_TYPE=chroma    # ChromaDB 사용
# VECTOR_DB_TYPE=faiss   # FAISS 사용

# 경로 설정
CHROMA_DB_PATH=./vector_db/chroma
FAISS_DB_PATH=./vector_db/faiss
```

## 🔧 **설정 및 커스터마이징**

### **1. 애플리케이션 설정**

#### **기본 설정 확인**
```python
from config.app_config import AppConfig

# 모든 설정 조회
config = AppConfig.get_all_config()
print(f"앱 이름: {config['app_name']}")
print(f"버전: {config['app_version']}")
print(f"환경: {config['environment']}")

# 특정 설정 확인
print(f"청킹 크기: {AppConfig.CHUNK_SIZE}")
print(f"벡터 DB 타입: {AppConfig.VECTOR_DB_TYPE}")
```

#### **환경별 설정**
```python
# 개발 환경 확인
if AppConfig.is_development():
    print("개발 모드로 실행 중")

# 프로덕션 환경 확인
if AppConfig.is_production():
    print("프로덕션 모드로 실행 중")
```

### **2. 로깅 설정**

#### **로그 레벨 설정**
```bash
# .env 파일에서 설정
LOG_LEVEL=DEBUG    # 상세한 로그
# LOG_LEVEL=INFO   # 일반 정보 로그
# LOG_LEVEL=WARNING # 경고만 로그
# LOG_LEVEL=ERROR  # 오류만 로그
```

#### **로그 디렉토리 구조**
```
logs/
├── app/           # 애플리케이션 로그
├── error/         # 오류 로그
└── access/        # 접근 로그
```

### **3. 성능 설정**

#### **동시 요청 제한**
```bash
# .env 파일에서 설정
MAX_CONCURRENT_REQUESTS=10    # 최대 동시 요청 수
REQUEST_TIMEOUT=30            # 요청 타임아웃 (초)
```

#### **검색 성능 설정**
```bash
# .env 파일에서 설정
DEFAULT_SEARCH_K=8           # 초기 검색 결과 수
FINAL_SEARCH_K=3             # 최종 검색 결과 수
```

## 🚨 **문제 해결**

### **1. 일반적인 문제**

#### **파일 업로드 실패**
- **원인**: 지원하지 않는 파일 형식
- **해결**: 지원 파일 형식 확인 (PDF, DOCX, PPTX, XLSX, 코드 파일 등)
- **원인**: 파일 크기 초과
- **해결**: MAX_FILE_SIZE 설정 확인 및 조정

#### **검색 결과 없음**
- **원인**: 벡터 DB에 문서가 없음
- **해결**: 문서 업로드 후 벡터화 완료 확인
- **원인**: 검색 쿼리가 너무 구체적
- **해결**: 더 일반적인 키워드로 검색

#### **테마 적용 안됨**
- **원인**: CSS 파일 경로 문제
- **해결**: static/css/themes/ 디렉토리 확인
- **원인**: 브라우저 캐시
- **해결**: 페이지 새로고침 또는 브라우저 캐시 삭제

### **2. 성능 문제**

#### **검색 속도 느림**
- **해결**: 벡터 DB 백엔드를 FAISS로 변경
- **해결**: 검색 결과 수(k) 줄이기
- **해결**: 청킹 크기 최적화

#### **메모리 사용량 높음**
- **해결**: 청킹 크기 줄이기
- **해결**: 동시 요청 수 제한
- **해결**: 불필요한 문서 정리

### **3. 로그 확인**

#### **로그 파일 위치**
```bash
# 애플리케이션 로그
tail -f logs/app/app.log

# 오류 로그
tail -f logs/error/error.log

# 접근 로그
tail -f logs/access/access.log
```

#### **로그 레벨 조정**
```bash
# .env 파일에서 로그 레벨 설정
LOG_LEVEL=DEBUG    # 개발 시 상세 로그
LOG_LEVEL=INFO     # 운영 시 일반 로그
```

## 📞 **지원 및 문의**

### **1. 도움말 리소스**
- **README.md**: 프로젝트 개요 및 기본 정보
- **API 문서**: 상세한 API 참조
- **폴더 구조 문서**: 프로젝트 구조 상세 설명

### **2. 문제 보고**
- **GitHub Issues**: 버그 리포트 및 기능 요청
- **로그 파일**: 오류 발생 시 로그 파일 첨부
- **환경 정보**: Python 버전, OS, 설정 파일 등

### **3. 커뮤니티**
- **프로젝트 토론**: GitHub Discussions
- **개발자 가이드**: 개발자 문서 참조
- **기여 가이드**: 코드 기여 방법 안내

---

**이 가이드는 bizmob_chatbot2를 처음 사용하는 사용자를 위한 기본적인 사용법을 설명합니다.**
**더 자세한 정보는 API 문서와 폴더 구조 문서를 참조하세요.**

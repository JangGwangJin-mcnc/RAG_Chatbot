# bizmob_chatbot2 폴더 구조 상세 가이드

## 🏗️ **전체 프로젝트 구조**

```
bizmob_chatbot2/
├── 📁 static/                          # 정적 파일 디렉토리
│   ├── 🎨 css/                        # CSS 파일들 (기능별 분리)
│   │   ├── main.css                   # 메인 레이아웃 및 공통 스타일
│   │   ├── chat.css                   # 채팅 관련 스타일
│   │   ├── admin.css                  # 관리자 패널 스타일
│   │   └── themes/                    # 테마별 스타일
│   │       ├── light.css              # 라이트 테마
│   │       ├── dark.css               # 다크 테마
│   │       └── blue.css               # 블루 테마
│   ├── 📜 js/                         # JavaScript 파일들 (향후 확장)
│   └── 🖼️ images/                     # 이미지 파일들 (향후 확장)
├── 📤 uploads/                         # 사용자 업로드 파일
│   ├── 📚 documents/                  # 문서 파일들 (PDF, DOCX, PPTX, XLSX)
│   ├── 🖼️ images/                     # 이미지 파일들 (PNG, JPG, GIF)
│   ├── 💻 code/                       # 코드 파일들 (PY, JS, TS, JAVA, CPP)
│   ├── 📊 data/                       # 데이터 파일들 (CSV, JSON, XML)
│   └── ⏰ temp/                       # 임시 파일들
├── 🗄️ vector_db/                       # 벡터 데이터베이스
│   ├── 🎯 chroma/                     # ChromaDB 저장소
│   ├── 🔍 faiss/                      # FAISS 인덱스
│   ├── 🧠 embeddings/                 # 임베딩 모델 캐시
│   └── 📋 metadata/                   # 메타데이터 저장소
├── 🔧 core/                           # RAG 핵심 로직
│   ├── __init__.py                    # Core 패키지 초기화
│   ├── document_processor.py          # 문서 처리 및 청킹
│   ├── search_engine.py               # 하이브리드 검색 엔진
│   ├── chat_engine.py                 # 채팅 엔진
│   ├── vector_db_manager.py           # 벡터 DB 관리
│   └── auth.py                        # 인증 관리
├── 🚀 services/                       # 비즈니스 로직
│   ├── __init__.py                    # Services 패키지 초기화
│   ├── chat_service.py                # 채팅 관련 비즈니스 로직
│   ├── file_service.py                # 파일 업로드/관리 로직
│   └── search_service.py              # 검색 관련 비즈니스 로직
├── 🎨 ui/                             # UI 모듈
│   ├── __init__.py                    # UI 패키지 초기화
│   ├── css_loader.py                  # CSS 동적 로딩
│   ├── theme_manager.py               # 테마 관리
│   ├── components.py                  # 공통 UI 컴포넌트
│   ├── 📊 dashboard/                  # 대시보드 컴포넌트
│   │   ├── __init__.py                # Dashboard 패키지 초기화
│   │   ├── main_dashboard.py          # 메인 대시보드
│   │   ├── stats_widget.py            # 통계 위젯
│   │   └── recent_activity.py         # 최근 활동
│   ├── 📈 analytics/                  # 분석 및 통계 UI
│   │   └── __init__.py                # Analytics 패키지 초기화
│   └── ⚙️ settings/                   # 설정 관리 UI
│       └── __init__.py                # Settings 패키지 초기화
├── 📄 pages/                          # Streamlit 페이지들
│   └── 1_Chat.py                      # 채팅 페이지
├── ⚙️ config/                         # 설정 파일들
│   ├── __init__.py                    # Config 패키지 초기화
│   ├── app_config.py                  # 애플리케이션 전역 설정
│   └── settings.py                    # 기본 설정
├── 🛠️ utils/                          # 유틸리티 모듈
│   ├── __init__.py                    # Utils 패키지 초기화
│   ├── file_utils.py                  # 파일 처리 유틸리티
│   ├── vector_db_utils.py             # 벡터 DB 유틸리티
│   ├── text_processing.py             # 텍스트 처리
│   └── logging_config.py              # 로깅 설정
├── 🧪 tests/                          # 테스트 코드
│   ├── __init__.py                    # Tests 패키지 초기화
│   ├── test_core/                     # RAG 핵심 로직 테스트
│   │   └── __init__.py                # Core 테스트 초기화
│   ├── test_ui/                       # UI 컴포넌트 테스트
│   │   └── __init__.py                # UI 테스트 초기화
│   └── test_services/                 # 서비스 로직 테스트
│       └── __init__.py                # Services 테스트 초기화
├── 📝 logs/                           # 로그 파일들
│   ├── app/                           # 애플리케이션 로그
│   ├── error/                         # 오류 로그
│   └── access/                        # 접근 로그
├── 📚 docs/                           # 문서화
│   ├── __init__.py                    # Docs 패키지 초기화
│   ├── api/                           # API 문서
│   │   └── __init__.py                # API 문서 초기화
│   ├── user_guide/                    # 사용자 가이드
│   │   └── __init__.py                # 사용자 가이드 초기화
│   └── folder_structure.md            # 이 문서
├── 📋 requirements.txt                 # Python 의존성
├── 📋 requirements_multiformat.txt     # 다중 형식 지원 의존성
├── 📋 env_example.txt                 # 환경변수 예시
├── 📋 README.md                        # 프로젝트 개요
└── 🚀 main.py                         # 메인 애플리케이션 진입점
```

## 🎯 **핵심 설계 원칙**

### **1. 완전한 모듈 분리**
- **RAG 로직**: `core/` 디렉토리에 완전 격리
- **UI 로직**: `ui/` 디렉토리에 완전 격리  
- **비즈니스 로직**: `services/` 디렉토리에 완전 격리
- **CSS/JavaScript**: `static/` 디렉토리에 기능별 분리

### **2. 기능별 파일 분류**
- **문서 처리**: `core/document_processor.py`
- **검색 엔진**: `core/search_engine.py`
- **채팅 엔진**: `core/chat_engine.py`
- **파일 관리**: `services/file_service.py`
- **검색 서비스**: `services/search_service.py`

### **3. 확장 가능한 구조**
- **새 페이지 추가**: `pages/` 디렉토리에 새 파일 생성
- **새 UI 컴포넌트**: `ui/` 하위에 새 디렉토리 생성
- **새 서비스**: `services/` 디렉토리에 새 서비스 추가
- **새 테마**: `static/css/themes/`에 새 CSS 파일 추가

## 🔧 **각 디렉토리 상세 설명**

### **📁 static/ - 정적 파일 관리**
```
static/
├── css/                    # 스타일시트 파일들
│   ├── main.css           # 메인 레이아웃, 공통 스타일
│   ├── chat.css           # 채팅 관련 스타일
│   ├── admin.css          # 관리자 패널 스타일
│   └── themes/            # 테마별 스타일
│       ├── light.css      # 라이트 테마 (기본)
│       ├── dark.css       # 다크 테마
│       └── blue.css       # 블루 테마
├── js/                     # JavaScript 파일들 (향후 확장)
└── images/                 # 이미지 파일들 (향후 확장)
```

**역할**: 
- CSS 파일들을 기능별로 분리하여 유지보수성 향상
- 테마 시스템을 통한 사용자 맞춤형 UI 제공
- 동적 CSS 로딩을 통한 성능 최적화

### **📤 uploads/ - 파일 업로드 관리**
```
uploads/
├── documents/              # 문서 파일들
│   ├── PDF (.pdf)
│   ├── Word (.docx, .doc)
│   ├── PowerPoint (.pptx, .ppt)
│   └── Excel (.xlsx, .xls)
├── images/                 # 이미지 파일들
│   ├── PNG, JPG, GIF
│   └── 기타 이미지 형식
├── code/                   # 코드 파일들
│   ├── Python (.py)
│   ├── JavaScript (.js, .ts)
│   ├── Java (.java)
│   └── C/C++ (.cpp, .c)
├── data/                   # 데이터 파일들
│   ├── CSV, JSON, XML
│   └── 기타 데이터 형식
└── temp/                   # 임시 파일들
```

**역할**:
- 파일 타입별 자동 분류 및 저장
- 업로드된 파일의 체계적 관리
- 임시 파일 처리 및 정리

### **🗄️ vector_db/ - 벡터 데이터베이스**
```
vector_db/
├── chroma/                 # ChromaDB 저장소
│   ├── chroma.sqlite3     # 메타데이터 DB
│   └── embeddings/        # 벡터 임베딩 저장소
├── faiss/                  # FAISS 인덱스
│   └── index.faiss        # FAISS 인덱스 파일
├── embeddings/             # 임베딩 모델 캐시
│   └── model_cache/       # 모델 캐시 디렉토리
└── metadata/               # 메타데이터 저장소
    └── document_metadata.json
```

**역할**:
- 백엔드별 벡터 DB 분리 (ChromaDB, FAISS)
- 임베딩 모델 캐시 관리
- 문서 메타데이터 저장 및 관리

### **🔧 core/ - RAG 핵심 로직**
```
core/
├── __init__.py             # Core 패키지 초기화
├── document_processor.py   # 문서 처리 및 청킹
├── search_engine.py        # 하이브리드 검색 엔진
├── chat_engine.py          # 채팅 엔진
├── vector_db_manager.py    # 벡터 DB 관리
└── auth.py                 # 인증 관리
```

**주요 기능**:
- **DocumentProcessor**: PDF, DOCX, PPTX, XLSX, 코드 파일 처리
- **HybridSearchEngine**: BM25 + 벡터 검색 결합
- **ChatEngine**: LLM 기반 답변 생성
- **VectorDBManager**: 벡터 DB CRUD 작업
- **AuthManager**: 사용자 인증 및 권한 관리

### **🚀 services/ - 비즈니스 로직**
```
services/
├── __init__.py             # Services 패키지 초기화
├── chat_service.py         # 채팅 관련 비즈니스 로직
├── file_service.py         # 파일 업로드/관리 로직
└── search_service.py       # 검색 관련 비즈니스 로직
```

**주요 기능**:
- **ChatService**: 채팅 메시지 처리, 히스토리 관리
- **FileService**: 파일 업로드, 타입별 분류, 삭제
- **SearchService**: 검색 실행, 제안어 생성, 분석 데이터

### **🎨 ui/ - 사용자 인터페이스**
```
ui/
├── __init__.py             # UI 패키지 초기화
├── css_loader.py           # CSS 동적 로딩
├── theme_manager.py        # 테마 관리
├── components.py           # 공통 UI 컴포넌트
├── dashboard/              # 대시보드 컴포넌트
│   ├── __init__.py
│   ├── main_dashboard.py   # 메인 대시보드
│   ├── stats_widget.py     # 통계 위젯
│   └── recent_activity.py  # 최근 활동
├── analytics/              # 분석 및 통계 UI
│   └── __init__.py
└── settings/               # 설정 관리 UI
    └── __init__.py
```

**주요 기능**:
- **CSSLoader**: CSS 파일 동적 로딩 및 관리
- **ThemeManager**: 라이트/다크/블루 테마 전환
- **MainDashboard**: 통계 위젯, 최근 활동, 빠른 액션
- **StatsWidget**: 문서 수, 검색 수, 사용자 수 등 통계 표시
- **RecentActivity**: 사용자 활동 내역 표시

### **⚙️ config/ - 설정 관리**
```
config/
├── __init__.py             # Config 패키지 초기화
├── app_config.py           # 애플리케이션 전역 설정
└── settings.py             # 기본 설정
```

**주요 설정**:
- **AppConfig**: 환경변수, API 키, 모델 설정, 벡터 DB 설정
- **Settings**: 기본 애플리케이션 설정

### **🛠️ utils/ - 유틸리티 모듈**
```
utils/
├── __init__.py             # Utils 패키지 초기화
├── file_utils.py           # 파일 처리 유틸리티
├── vector_db_utils.py      # 벡터 DB 유틸리티
├── text_processing.py      # 텍스트 처리
└── logging_config.py       # 로깅 설정
```

**주요 기능**:
- **file_utils**: 파일 타입 검증, 확장자 추출
- **vector_db_utils**: 벡터 DB 연결, 쿼리 실행
- **text_processing**: 텍스트 정리, HTML 태그 제거
- **logging_config**: 로깅 설정 및 관리

## 🚀 **확장 가이드**

### **새 페이지 추가**
1. `pages/` 디렉토리에 새 Python 파일 생성
2. `ui/` 디렉토리에 필요한 UI 컴포넌트 추가
3. `services/` 디렉토리에 필요한 비즈니스 로직 추가

### **새 테마 추가**
1. `static/css/themes/` 디렉토리에 새 CSS 파일 생성
2. `ui/theme_manager.py`에 새 테마 정보 추가
3. CSS 변수를 사용하여 일관된 스타일링 적용

### **새 서비스 추가**
1. `services/` 디렉토리에 새 서비스 파일 생성
2. `services/__init__.py`에 새 서비스 import 추가
3. 필요한 core 모듈과 연동

## 📊 **성능 최적화**

### **CSS 로딩 최적화**
- 페이지별 필요한 CSS만 로드
- 테마 변경 시 동적 CSS 교체
- CSS 캐싱을 통한 반복 로딩 방지

### **파일 관리 최적화**
- 파일 타입별 자동 분류
- 임시 파일 자동 정리
- 업로드 파일 크기 제한 및 검증

### **검색 성능 최적화**
- 하이브리드 검색 (BM25 + 벡터)
- 2단계 검색 (1차 k=8 → 2차 k=3)
- 메타데이터 가중치 및 최신성 부스트

---

**이 문서는 bizmob_chatbot2의 완성된 구조와 각 모듈의 역할을 상세히 설명합니다.**
**새로운 기능 추가나 구조 변경 시 이 문서를 함께 업데이트해주세요.**

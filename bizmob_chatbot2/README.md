# bizMOB RAG 챗봇 v2.0

## 🚀 프로젝트 개요

**bizMOB RAG 챗봇 v2.0**은 LangChain 기반의 고성능 RAG(Retrieval-Augmented Generation) 시스템입니다. 
기존 v1.0의 모든 기능을 유지하면서 **완전한 모듈 분리**와 **확장 가능한 아키텍처**를 제공합니다.

## ✨ 주요 특징

### 🔧 **완전한 모듈 분리**
- **RAG 로직**: `core/` 디렉토리에 완전 격리
- **UI 로직**: `ui/` 디렉토리에 완전 격리  
- **비즈니스 로직**: `services/` 디렉토리에 완전 격리
- **CSS/JavaScript**: `static/` 디렉토리에 기능별 분리

### 🎯 **하이브리드 검색 시스템**
- **BM25 + 벡터 검색** 결합
- **2단계 검색**: 1차 검색(k=8) → 2차 재순위화(k=3)
- **메타데이터 가중치** 및 **최신성 부스트**
- **폴백 시스템**: 하이브리드 검색 실패 시 벡터 검색으로 자동 전환

### 📁 **체계적인 파일 관리**
- **업로드 파일**: 타입별 자동 분류 (문서, 이미지, 코드, 데이터)
- **벡터DB**: 백엔드별 분리 (ChromaDB, FAISS)
- **정적 파일**: 기능별 CSS/JS 분리

### 🎨 **테마 시스템**
- **다양한 테마**: 라이트, 다크, 블루 테마
- **동적 CSS 로딩**: 페이지별 필요한 스타일만 로드
- **반응형 디자인**: 모든 디바이스에서 최적화

## 🏗️ **프로젝트 구조**

```
bizmob_chatbot2/
├── static/                          # 정적 파일 디렉토리
│   ├── css/                        # CSS 파일들 (기능별 분리)
│   ├── js/                         # JavaScript 파일들
│   └── images/                     # 이미지 파일들
├── uploads/                         # 사용자 업로드 파일
│   ├── documents/                  # 문서 파일들
│   ├── images/                     # 이미지 파일들
│   ├── code/                       # 코드 파일들
│   └── data/                       # 데이터 파일들
├── vector_db/                       # 벡터 데이터베이스
│   ├── chroma/                     # ChromaDB 저장소
│   ├── faiss/                      # FAISS 인덱스
│   └── embeddings/                 # 임베딩 모델 캐시
├── core/                           # RAG 핵심 로직
├── services/                       # 비즈니스 로직
├── ui/                             # UI 모듈
├── pages/                          # Streamlit 페이지들
├── config/                         # 설정 파일들
└── utils/                          # 유틸리티 모듈
```

## 🚀 **시작하기**

### **1. 환경 설정**
```bash
# 저장소 클론
git clone <repository-url>
cd bizmob_chatbot2

# 가상환경 생성 및 활성화
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### **2. 환경변수 설정**
```bash
# 환경변수 예시 파일을 .env로 복사
cp env_example.txt .env

# .env 파일 편집하여 실제 값 입력
# OPENAI_API_KEY=your-actual-api-key
# OLLAMA_BASE_URL=http://localhost:11434
```

### **3. 애플리케이션 실행**

#### **Windows 사용자 (권장)**
```cmd
# 통합 실행 메뉴 사용 (더블클릭)
scripts\start_bizmob_windows.bat

# 또는 개별 실행
scripts\run_server_windows.bat    # 서버 시작
scripts\stop_server_windows.bat   # 서버 종료
scripts\run_simple_test.bat       # 기본 테스트
```

#### **Linux/Mac 사용자**
```bash
# 메인 애플리케이션 실행
streamlit run main.py

# 또는 채팅 페이지 직접 실행
streamlit run pages/1_Chat.py
```

### **4. 윈도우 스크립트 사용법**

프로젝트에는 윈도우 사용자를 위한 편리한 실행 스크립트들이 `scripts/` 폴더에 준비되어 있습니다:

- **`start_bizmob_windows.bat`**: 모든 기능을 메뉴로 선택할 수 있는 통합 실행 파일
- **`run_server_windows.bat`**: Streamlit 서버 자동 시작
- **`stop_server_windows.bat`**: 서버 안전 종료
- **`run_simple_test.bat`**: 기본 기능 테스트

자세한 사용법은 `scripts/README.md`를 참조하세요.

## 🔧 **설정 옵션**

### **검색 설정**
- `DEFAULT_SEARCH_K`: 초기 검색 결과 수 (기본값: 8)
- `FINAL_SEARCH_K`: 최종 검색 결과 수 (기본값: 3)
- `BM25_WEIGHT`: BM25 검색 가중치 (기본값: 0.3)
- `VECTOR_WEIGHT`: 벡터 검색 가중치 (기본값: 0.7)

### **청킹 설정**
- `CHUNK_SIZE`: 문서 청크 크기 (기본값: 800)
- `CHUNK_OVERLAP`: 청크 간 겹침 (기본값: 120)

### **벡터 DB 설정**
- `VECTOR_DB_TYPE`: 벡터 DB 타입 (chroma, faiss)
- `CHROMA_DB_PATH`: ChromaDB 경로
- `FAISS_DB_PATH`: FAISS 경로

## 📚 **사용법**

### **문서 업로드**
1. **파일 선택**: 지원 형식 (PDF, DOCX, PPTX, XLSX, 코드 파일 등)
2. **자동 분류**: 파일 타입에 따라 자동으로 적절한 디렉토리에 저장
3. **벡터화**: 문서를 청킹하여 벡터 DB에 저장

### **채팅 및 검색**
1. **질문 입력**: 자연어로 질문 입력
2. **하이브리드 검색**: BM25 + 벡터 검색으로 관련 문서 검색
3. **재순위화**: 메타데이터와 내용 기반으로 결과 재정렬
4. **답변 생성**: 검색된 문서를 기반으로 LLM이 답변 생성

### **테마 변경**
1. **사이드바**: 테마 선택기에서 원하는 테마 선택
2. **실시간 적용**: 선택 즉시 테마가 적용됨
3. **세션 유지**: 선택한 테마는 세션 동안 유지

## 🧪 **테스트**

```bash
# 테스트 실행
python -m pytest tests/

# 특정 테스트 실행
python -m pytest tests/test_core/
python -m pytest tests/test_ui/
```

## 📊 **성능 모니터링**

- **검색 정확도**: 하이브리드 검색 vs 단일 검색 비교
- **응답 시간**: 검색 및 답변 생성 시간 측정
- **토큰 사용량**: LLM 호출별 토큰 사용량 추적

## 🔒 **보안**

- **API 키 보호**: 환경변수를 통한 민감 정보 관리
- **파일 검증**: 업로드 파일의 확장자 및 크기 검증
- **세션 관리**: 사용자 세션 타임아웃 설정

## 🤝 **기여하기**

1. **Fork**: 프로젝트를 포크
2. **브랜치**: 기능 브랜치 생성 (`feature/amazing-feature`)
3. **커밋**: 변경사항 커밋 (`git commit -m 'Add amazing feature'`)
4. **Push**: 브랜치에 푸시 (`git push origin feature/amazing-feature`)
5. **PR**: Pull Request 생성

## 📄 **라이선스**

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 📞 **지원**

- **이슈**: GitHub Issues를 통해 버그 리포트 및 기능 요청
- **문서**: `docs/` 디렉토리의 상세 문서 참조
- **커뮤니티**: 프로젝트 토론 및 질문

## 🔄 **업데이트 내역**

### **v2.0.0 (2025-08-18)**
- ✅ 완전한 모듈 분리 아키텍처
- ✅ CSS/JavaScript 분리 및 테마 시스템
- ✅ 하이브리드 검색 엔진 개선
- ✅ 체계적인 파일 관리 시스템
- ✅ 확장 가능한 UI 컴포넌트 구조

### **v1.0.0 (이전 버전)**
- ✅ 기본 RAG 시스템
- ✅ ChromaDB 통합
- ✅ Streamlit UI

---

**bizMOB RAG 챗봇 v2.0**으로 더욱 강력하고 확장 가능한 AI 챗봇을 경험해보세요! 🚀

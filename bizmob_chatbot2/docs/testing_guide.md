# bizmob_chatbot2 테스트 가이드

## 📋 **테스트 개요**

**bizmob_chatbot2**의 모든 기능을 검증하는 종합적인 테스트 스위트입니다. 이 가이드는 테스트 실행 방법과 각 테스트 항목의 상세 내용을 설명합니다.

## 🚀 **빠른 시작**

### **1. 기본 테스트 실행**
```bash
cd bizmob_chatbot2
python run_simple_test.py
```

### **2. 전체 테스트 실행**
```bash
cd bizmob_chatbot2
python run_tests.py
```

### **3. 개별 테스트 실행**
```bash
# 채팅 페이지 테스트만
python tests/test_chat_page.py

# 관리자 페이지 테스트만
python tests/test_admin_page.py

# 벡터 DB 테스트만
python tests/test_vector_db.py

# 파일 업로드 테스트만
python tests/test_file_upload.py
```

## 📱 **채팅 페이지 테스트 항목**

### **A. BM25 가중치 실시간 적용**
- **목적**: 사이드바의 BM25 가중치 조정이 하이브리드 검색에 실시간으로 반영되는지 확인
- **테스트 방법**: Mock 사이드바 슬라이더를 사용하여 가중치 변경 시뮬레이션
- **검증 항목**:
  - BM25 가중치 + 벡터 가중치 = 1.0
  - 검색 엔진 가중치 업데이트 함수 호출 확인
  - 실시간 적용 상태 확인

### **B. 다중 채팅창 동시 채팅**
- **목적**: 여러 채팅창을 동시에 열어도 각각 독립적으로 채팅이 가능한지 확인
- **테스트 방법**: 멀티스레딩을 사용하여 3개 채팅창에서 동시 메시지 전송 시뮬레이션
- **검증 항목**:
  - 3개 채팅창 생성 확인
  - 각 채팅창의 고유 ID 확인
  - 동시 메시지 전송 성공 확인

### **C. RAG 검색 기능**
- **목적**: 어떤 AI 모델을 사용하더라도 RAG 검색이 정상 작동하는지 확인
- **테스트 방법**: Mock 검색 엔진과 다양한 LLM 모델 시뮬레이션
- **검증 항목**:
  - llama3.2, gpt-3.5-turbo, claude-3 모델에서 검색 성공
  - 검색 결과 3개 반환 확인
  - 검색 엔진 호출 상태 확인

## ⚙️ **관리자 페이지 테스트 항목**

### **A. LLM 모델 목록 출력 및 변경**
- **목적**: 로컬에 설치된 LLM 모델 목록이 정상 출력되고 변경 가능한지 확인
- **테스트 방법**: Mock Ollama API 응답을 사용하여 모델 목록 시뮬레이션
- **검증 항목**:
  - 4개 모델 목록 출력 확인 (llama3.2, llama3.1, mistral, codellama)
  - 모델 변경 기능 정상 작동 확인
  - API 호출 상태 확인

### **B. 채팅창 바로가기**
- **목적**: 사이드바의 채팅창으로 바로가기가 정상 작동하는지 확인
- **테스트 방법**: Mock Streamlit 페이지 전환 함수 사용
- **검증 항목**:
  - 페이지 전환 함수 호출 확인
  - 경로 유효성 검증 (pages/1_Chat.py)
  - 페이지 전환 성공 확인

### **C. 파일 업로드 기능**
- **목적**: 파일 업로드 기능이 정상적으로 작동하는지 확인
- **테스트 방법**: Mock 파일과 파일 서비스 사용
- **검증 항목**:
  - 파일 업로드 성공 확인
  - 업로드 결과에 file_path 포함 확인
  - 메타데이터 정상 생성 확인

## 🗄️ **벡터 DB 테스트 항목**

### **A. 벡터 DB 초기화**
- **목적**: 업로드된 파일 기준으로 벡터 데이터베이스가 정상적으로 초기화되는지 확인
- **테스트 방법**: Mock 벡터 DB 매니저와 파일 서비스 사용
- **검증 항목**:
  - 벡터 DB 초기화 성공 확인
  - 3개 파일 기준 초기화 확인
  - 초기화 함수 호출 상태 확인

### **B. 문서 저장**
- **목적**: 처리된 문서가 벡터 DB에 정상적으로 저장되는지 확인
- **테스트 방법**: Mock 문서 프로세서와 벡터 저장소 사용
- **검증 항목**:
  - 3개 문서 저장 성공 확인
  - 문서 처리 함수 호출 확인
  - 저장 함수 호출 상태 확인

### **C. 문서 목록 출력**
- **목적**: 벡터 DB에 저장된 문서들의 내역이 정상적으로 출력되는지 확인
- **테스트 방법**: Mock 저장된 문서 목록 사용
- **검증 항목**:
  - 3개 저장된 문서 출력 확인
  - 문서 ID와 메타데이터 포함 확인
  - PDF/DOCX 파일 타입별 분류 확인

## 📁 **파일 업로드 테스트 항목**

### **A. 벡터 DB 초기화 후 파일 업로드**
- **목적**: 벡터 데이터베이스를 초기화한 후에도 파일 업로드가 정상 작동하는지 확인
- **테스트 방법**: Mock 벡터 DB 초기화와 파일 업로드 연동
- **검증 항목**:
  - 벡터 DB 초기화 성공 확인
  - 파일 업로드 성공 확인
  - 연동 프로세스 정상 작동 확인

### **B. PDF 파일 목록 출력**
- **목적**: 아래로 스크롤했을 때 PDF 파일 목록이 정상적으로 출력되는지 확인
- **테스트 방법**: Mock PDF 파일 목록 사용
- **검증 항목**:
  - 3개 PDF 파일 목록 출력 확인
  - 파일 타입과 확장자 확인
  - 총 파일 크기 계산 정확성 확인

### **C. 벡터 DB 재처리 프로세스**
- **목적**: 벡터 DB 초기화 버튼 클릭 시 업로드된 파일 기준으로 재처리되는지 확인
- **테스트 방법**: Mock 전체 재처리 프로세스 시뮬레이션
- **검증 항목**:
  - 기존 벡터 DB 초기화 성공 확인
  - 4개 업로드된 파일 목록 조회 확인
  - 문서 처리 및 벡터 DB 재초기화 성공 확인

## 🔧 **테스트 환경 설정**

### **필수 의존성**
```bash
pip install -r requirements.txt
```

### **테스트 실행 전 확인사항**
1. Python 3.8+ 설치 확인
2. 프로젝트 루트 디렉토리에서 실행
3. 모든 필수 모듈 import 가능 확인
4. 임시 디렉토리 생성 권한 확인

### **환경 변수 설정 (선택사항)**
```bash
# Windows
set OLLAMA_BASE_URL=http://localhost:11434

# Linux/Mac
export OLLAMA_BASE_URL=http://localhost:11434
```

## 📊 **테스트 결과 해석**

### **성공 케이스**
- ✅ 모든 테스트 통과
- 📊 상세 결과 표시
- 🎯 기능별 검증 완료

### **실패 케이스**
- ❌ 실패한 테스트 표시
- 🔍 오류 메시지 상세 출력
- 💡 문제 해결 방법 제시

### **테스트 결과 예시**
```
📊 테스트 결과 요약
============================================================

CHAT_PAGE:
  총 테스트: 3
  통과: 3
  실패: 0
  
  ✅ BM25 가중치 실시간 적용: BM25 가중치가 실시간으로 적용되었습니다.
  ✅ 다중 채팅창 동시 채팅: 3개의 채팅창에서 동시 채팅이 가능합니다.
  ✅ RAG 검색 기능: 모든 LLM 모델에서 RAG 검색이 정상 작동합니다.

🎯 전체 결과: 12/12 테스트 통과
🎉 모든 테스트가 통과했습니다!
```

## 🚨 **문제 해결**

### **일반적인 오류와 해결방법**

#### **ImportError: No module named 'xxx'**
```bash
# 해결방법: Python 경로 확인
python -c "import sys; print(sys.path)"
```

#### **ModuleNotFoundError: No module named 'streamlit'**
```bash
# 해결방법: 의존성 재설치
pip install -r requirements.txt
```

#### **PermissionError: [Errno 13] Permission denied**
```bash
# 해결방법: 권한 확인 및 임시 디렉토리 경로 변경
```

### **테스트 디버깅**
```bash
# 상세 로그 출력
python -v run_tests.py

# 특정 테스트만 실행하여 문제 격리
python tests/test_chat_page.py
```

## 📈 **성능 테스트 (선택사항)**

### **응답 시간 테스트**
```bash
# 시간 측정이 포함된 테스트 실행
python -m timeit -s "from tests.test_chat_page import ChatPageTester" "ChatPageTester().run_all_tests()"
```

### **메모리 사용량 테스트**
```bash
# 메모리 프로파일링 (memory_profiler 필요)
pip install memory_profiler
python -m memory_profiler run_tests.py
```

## 🔄 **지속적 통합 (CI/CD)**

### **GitHub Actions 예시**
```yaml
name: Test bizmob_chatbot2
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Run tests
      run: |
        cd bizmob_chatbot2
        python run_tests.py
```

## 📞 **지원 및 문의**

### **테스트 관련 이슈**
- GitHub Issues에 "test:" 라벨과 함께 보고
- 구체적인 오류 내용과 실행 환경 포함

### **기능 개선 제안**
- GitHub Discussions에서 토론
- 테스트 케이스 추가 제안 포함

---

**이 가이드는 bizmob_chatbot2의 모든 테스트 기능을 이해하고 실행하는 데 도움이 됩니다.**
**테스트 실행 중 문제가 발생하면 위의 문제 해결 섹션을 참조하세요.**

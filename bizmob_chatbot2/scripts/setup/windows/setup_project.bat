@echo off
echo ========================================
echo BizMob Chatbot 프로젝트 초기 설정
echo ========================================
echo.

REM 디렉토리 생성
echo [1/6] 필요한 디렉토리 생성 중...
if not exist "logs\app" mkdir "logs\app"
if not exist "logs\error" mkdir "logs\error"
if not exist "logs\access" mkdir "logs\access"
if not exist "vector_db\chroma" mkdir "vector_db\chroma"
if not exist "vector_db\embeddings" mkdir "vector_db\embeddings"
if not exist "vector_db\faiss" mkdir "vector_db\faiss"
if not exist "vector_db\metadata" mkdir "vector_db\metadata"
if not exist "uploads\documents" mkdir "uploads\documents"
if not exist "uploads\code" mkdir "uploads\code"
if not exist "uploads\data" mkdir "uploads\data"
if not exist "uploads\images" mkdir "uploads\images"
if not exist "uploads\temp" mkdir "uploads\temp"
echo ✓ 디렉토리 생성 완료

REM Python 가상환경 생성
echo [2/6] Python 가상환경 생성 중...
python -m venv venv
if %errorlevel% neq 0 (
    echo 오류: Python 가상환경 생성 실패
    pause
    exit /b 1
)
echo ✓ 가상환경 생성 완료

REM 가상환경 활성화
echo [3/6] 가상환경 활성화 중...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo 오류: 가상환경 활성화 실패
    pause
    exit /b 1
)
echo ✓ 가상환경 활성화 완료

REM pip 업그레이드
echo [4/6] pip 업그레이드 중...
python -m pip install --upgrade pip
echo ✓ pip 업그레이드 완료

REM 의존성 설치
echo [5/6] 의존성 설치 중...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo 경고: 일부 패키지 설치 실패, requirements_multiformat.txt로 재시도...
    pip install -r requirements_multiformat.txt
)
echo ✓ 의존성 설치 완료

REM 환경 설정 파일 생성
echo [6/6] 환경 설정 파일 생성 중...
if not exist .env (
    if exist env_example.txt (
        copy env_example.txt .env
        echo ✓ .env 파일 생성 완료
    ) else (
        echo 경고: env_example.txt 파일이 없습니다
    )
) else (
    echo ✓ .env 파일이 이미 존재합니다
)

echo.
echo ========================================
echo 프로젝트 초기 설정 완료!
echo ========================================
echo.
echo 생성된 구조:
echo - logs/ (로그 디렉토리)
echo - vector_db/ (벡터 데이터베이스)
echo - uploads/ (파일 업로드 디렉토리)
echo - venv/ (Python 가상환경)
echo.
echo 다음 단계:
echo 1. .env 파일을 편집하여 필요한 설정을 입력하세요
echo 2. run_server_windows.bat로 서버를 시작하세요
echo 3. 또는 run_tests_windows.bat로 테스트를 실행하세요
echo.
pause

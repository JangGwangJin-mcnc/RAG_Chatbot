@echo off
echo ========================================
echo BizMob Chatbot 초기 의존성 설치
echo ========================================
echo.

REM Python 가상환경 생성
echo [1/5] Python 가상환경 생성 중...
python -m venv venv
if %errorlevel% neq 0 (
    echo 오류: Python 가상환경 생성 실패
    pause
    exit /b 1
)
echo ✓ 가상환경 생성 완료

REM 가상환경 활성화
echo [2/5] 가상환경 활성화 중...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo 오류: 가상환경 활성화 실패
    pause
    exit /b 1
)
echo ✓ 가상환경 활성화 완료

REM pip 업그레이드
echo [3/5] pip 업그레이드 중...
python -m pip install --upgrade pip
echo ✓ pip 업그레이드 완료

REM 기본 의존성 설치
echo [4/5] 기본 의존성 설치 중...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo 경고: 일부 패키지 설치 실패, requirements_multiformat.txt로 재시도...
    pip install -r requirements_multiformat.txt
)
echo ✓ 의존성 설치 완료

REM 환경 변수 파일 생성
echo [5/5] 환경 설정 파일 생성 중...
if not exist .env (
    copy env_example.txt .env
    echo ✓ .env 파일 생성 완료
) else (
    echo ✓ .env 파일이 이미 존재합니다
)

echo.
echo ========================================
echo 초기 설정 완료!
echo ========================================
echo.
echo 다음 단계:
echo 1. .env 파일을 편집하여 필요한 설정을 입력하세요
echo 2. run_server_windows.bat로 서버를 시작하세요
echo.
pause

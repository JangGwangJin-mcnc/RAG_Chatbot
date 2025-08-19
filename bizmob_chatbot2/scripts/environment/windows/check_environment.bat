@echo off
echo ========================================
echo BizMob Chatbot 환경 상태 확인
echo ========================================
echo.

echo [1/5] Python 설치 상태 확인...
python --version >nul 2>&1
if %errorlevel% equ 0 (
    python --version
    echo ✓ Python이 설치되어 있습니다
) else (
    echo ✗ Python이 설치되어 있지 않습니다
    echo   Python 3.8 이상을 설치해주세요
    pause
    exit /b 1
)

echo.
echo [2/5] pip 설치 상태 확인...
python -m pip --version >nul 2>&1
if %errorlevel% equ 0 (
    python -m pip --version
    echo ✓ pip가 설치되어 있습니다
) else (
    echo ✗ pip가 설치되어 있지 않습니다
    pause
    exit /b 1
)

echo.
echo [3/5] 가상환경 상태 확인...
if exist "venv\Scripts\activate.bat" (
    echo ✓ 가상환경이 존재합니다
    echo   경로: %cd%\venv
) else (
    echo ✗ 가상환경이 존재하지 않습니다
    echo   setup_project.bat을 실행하여 생성하세요
)

echo.
echo [4/5] 의존성 패키지 확인...
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo   가상환경 활성화됨
    echo   설치된 패키지:
    pip list --format=columns | findstr /i "streamlit langchain chromadb"
) else (
    echo   가상환경이 없어 확인할 수 없습니다
)

echo.
echo [5/5] 프로젝트 구조 확인...
if exist "main.py" (
    echo ✓ main.py 파일이 존재합니다
) else (
    echo ✗ main.py 파일이 존재하지 않습니다
)

if exist "requirements.txt" (
    echo ✓ requirements.txt 파일이 존재합니다
) else (
    echo ✗ requirements.txt 파일이 존재하지 않습니다
)

if exist ".env" (
    echo ✓ .env 파일이 존재합니다
) else (
    echo ✗ .env 파일이 존재하지 않습니다
    if exist "env_example.txt" (
        echo   env_example.txt 파일을 .env로 복사하세요
    )
)

echo.
echo ========================================
echo 환경 상태 확인 완료
echo ========================================
echo.
echo 권장 사항:
if not exist "venv\Scripts\activate.bat" (
    echo - setup_project.bat을 실행하여 초기 설정을 완료하세요
)
if not exist ".env" (
    echo - .env 파일을 생성하고 필요한 설정을 입력하세요
)
echo - quick_start.bat으로 서버를 시작하세요
echo.
pause

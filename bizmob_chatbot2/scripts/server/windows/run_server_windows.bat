@echo off
chcp 65001 >nul
title bizmob_chatbot2 Streamlit 서버

echo 🚀 bizmob_chatbot2 Streamlit 서버 실행
echo ========================================

REM 현재 디렉토리 확인
echo 📁 현재 디렉토리: %CD%

REM Python 설치 확인
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python이 설치되지 않았습니다.
    echo 💡 Python 3.8+를 설치해주세요: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✅ Python 설치 확인됨
python --version

REM pip 설치 확인
pip --version >nul 2>&1
if errorlevel 1 (
    echo ❌ pip이 설치되지 않았습니다.
    echo 💡 pip을 설치해주세요.
    pause
    exit /b 1
)

echo ✅ pip 설치 확인됨
pip --version

REM 의존성 설치 확인
echo.
echo 📦 의존성 설치 확인 중...
pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo ⚠️ streamlit이 설치되지 않았습니다. 설치를 진행합니다...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ❌ 의존성 설치에 실패했습니다.
        pause
        exit /b 1
    )
) else (
    echo ✅ streamlit이 이미 설치되어 있습니다.
)

REM 포트 확인
echo.
echo 🔌 서버 포트 확인 중...
netstat -an | findstr :8501 >nul 2>&1
if not errorlevel 1 (
    echo ⚠️ 포트 8501이 이미 사용 중입니다.
    echo 💡 다른 포트를 사용하거나 기존 서버를 종료해주세요.
    echo.
    echo 사용 중인 프로세스:
    netstat -ano | findstr :8501
    echo.
    pause
    exit /b 1
) else (
    echo ✅ 포트 8501이 사용 가능합니다.
)

REM 서버 실행
echo.
echo 🌐 Streamlit 서버를 시작합니다...
echo 💡 브라우저에서 http://localhost:8501 으로 접속하세요
echo 💡 서버를 종료하려면 Ctrl+C를 누르세요
echo.
echo ========================================
echo 🚀 서버 시작 중...
echo ========================================

REM Streamlit 서버 실행
python -m streamlit run main.py --server.port 8501 --server.address localhost

REM 서버 종료 후 처리
echo.
echo ⏹️ 서버가 종료되었습니다.
pause

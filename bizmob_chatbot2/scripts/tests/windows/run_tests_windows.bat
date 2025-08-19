@echo off
chcp 65001 >nul
echo 🚀 bizmob_chatbot2 윈도우 테스트 실행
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
) else (
    echo ✅ streamlit이 이미 설치되어 있습니다.
)

REM 기본 테스트 실행
echo.
echo 🔧 기본 테스트 실행 중...
python run_simple_test.py

REM 테스트 결과 확인
if errorlevel 1 (
    echo.
    echo ❌ 기본 테스트가 실패했습니다.
    echo 💡 문제 해결 방법:
    echo   1. 누락된 파일/디렉토리 확인
    echo   2. 의존성 재설치: pip install -r requirements.txt
    echo   3. Python 경로 설정 확인
) else (
    echo.
    echo 🎉 기본 테스트가 성공했습니다!
    echo.
    echo 💡 다음 단계:
    echo   1. python run_tests.py - 전체 테스트 실행
    echo   2. streamlit run main.py - 애플리케이션 실행
)

echo.
echo 테스트 완료. 아무 키나 누르면 종료됩니다.
pause >nul

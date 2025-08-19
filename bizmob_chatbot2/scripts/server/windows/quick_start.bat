@echo off
echo ========================================
echo BizMob Chatbot 빠른 시작
echo ========================================
echo.

REM 가상환경 활성화
echo 가상환경 활성화 중...
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo ✓ 가상환경 활성화 완료
) else (
    echo 오류: 가상환경이 없습니다. setup_project.bat을 먼저 실행하세요.
    pause
    exit /b 1
)

REM 서버 시작
echo.
echo Streamlit 서버를 시작합니다...
echo 브라우저가 자동으로 열립니다.
echo 서버를 중지하려면 Ctrl+C를 누르세요.
echo.
streamlit run main.py

pause

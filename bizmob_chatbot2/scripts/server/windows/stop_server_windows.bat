@echo off
chcp 65001 >nul
title bizmob_chatbot2 서버 종료

echo 🛑 bizmob_chatbot2 Streamlit 서버 종료
echo ========================================

REM 포트 8501에서 실행 중인 프로세스 확인
echo 🔍 포트 8501에서 실행 중인 프로세스를 확인합니다...
netstat -ano | findstr :8501 >nul 2>&1

if errorlevel 1 (
    echo ✅ 포트 8501에서 실행 중인 서버가 없습니다.
    pause
    exit /b 0
)

echo ⚠️ 포트 8501에서 실행 중인 프로세스가 발견되었습니다:
netstat -ano | findstr :8501

echo.
echo 🛑 서버를 종료하시겠습니까? (Y/N)
set /p choice=

if /i "%choice%"=="Y" (
    echo.
    echo 🔄 서버 종료 중...
    
    REM 포트 8501에서 실행 중인 모든 프로세스 종료
    for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8501') do (
        echo 프로세스 ID %%a 종료 중...
        taskkill /PID %%a /F >nul 2>&1
        if errorlevel 1 (
            echo ❌ 프로세스 %%a 종료 실패
        ) else (
            echo ✅ 프로세스 %%a 종료 완료
        )
    )
    
    echo.
    echo 🔍 서버 종료 확인 중...
    timeout /t 2 >nul
    
    netstat -ano | findstr :8501 >nul 2>&1
    if errorlevel 1 (
        echo ✅ 모든 서버가 성공적으로 종료되었습니다.
    ) else (
        echo ⚠️ 일부 서버가 여전히 실행 중일 수 있습니다.
        echo 💡 수동으로 확인해주세요.
    )
) else (
    echo.
    echo ℹ️ 서버 종료가 취소되었습니다.
)

echo.
echo 작업 완료. 아무 키나 누르면 종료됩니다.
pause >nul

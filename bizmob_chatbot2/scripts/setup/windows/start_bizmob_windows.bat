@echo off
chcp 65001 >nul
title bizmob_chatbot2 통합 실행

echo 🚀 bizmob_chatbot2 통합 실행 메뉴
echo ========================================
echo.
echo 선택하세요:
echo 1. 기본 테스트 실행
echo 2. 전체 테스트 실행
echo 3. 서버 시작
echo 4. 서버 종료
echo 5. 모든 테스트 실행 후 서버 시작
echo 6. 종료
echo.
set /p choice="번호를 입력하세요 (1-6): "

if "%choice%"=="1" (
    echo.
    echo 🔧 기본 테스트 실행을 시작합니다...
    call run_simple_test.bat
    goto menu
)

if "%choice%"=="2" (
    echo.
    echo 🧪 전체 테스트 실행을 시작합니다...
    python run_tests.py
    echo.
    pause
    goto menu
)

if "%choice%"=="3" (
    echo.
    echo 🌐 서버를 시작합니다...
    call run_server_windows.bat
    goto menu
)

if "%choice%"=="4" (
    echo.
    echo 🛑 서버를 종료합니다...
    call stop_server_windows.bat
    goto menu
)

if "%choice%"=="5" (
    echo.
    echo 🔄 모든 테스트 실행 후 서버를 시작합니다...
    echo.
    echo 1단계: 기본 테스트 실행
    call run_simple_test.bat
    if errorlevel 1 (
        echo ❌ 기본 테스트가 실패했습니다. 서버를 시작할 수 없습니다.
        pause
        goto menu
    )
    
    echo.
    echo 2단계: 전체 테스트 실행
    python run_tests.py
    if errorlevel 1 (
        echo ❌ 전체 테스트가 실패했습니다. 서버를 시작할 수 없습니다.
        pause
        goto menu
    )
    
    echo.
    echo 3단계: 서버 시작
    call run_server_windows.bat
    goto menu
)

if "%choice%"=="6" (
    echo.
    echo 👋 프로그램을 종료합니다.
    exit /b 0
)

echo.
echo ❌ 잘못된 선택입니다. 1-6 사이의 숫자를 입력해주세요.
pause
goto menu

:menu
cls
echo 🚀 bizmob_chatbot2 통합 실행 메뉴
echo ========================================
echo.
echo 선택하세요:
echo 1. 기본 테스트 실행
echo 2. 전체 테스트 실행
echo 3. 서버 시작
echo 4. 서버 종료
echo 5. 모든 테스트 실행 후 서버 시작
echo 6. 종료
echo.
set /p choice="번호를 입력하세요 (1-6): "

if "%choice%"=="1" (
    echo.
    echo 🔧 기본 테스트 실행을 시작합니다...
    call run_simple_test.bat
    goto menu
)

if "%choice%"=="2" (
    echo.
    echo 🧪 전체 테스트 실행을 시작합니다...
    python run_tests.py
    echo.
    pause
    goto menu
)

if "%choice%"=="3" (
    echo.
    echo 🌐 서버를 시작합니다...
    call run_server_windows.bat
    goto menu
)

if "%choice%"=="4" (
    echo.
    echo 🛑 서버를 종료합니다...
    call stop_server_windows.bat
    goto menu
)

if "%choice%"=="5" (
    echo.
    echo 🔄 모든 테스트 실행 후 서버를 시작합니다...
    echo.
    echo 1단계: 기본 테스트 실행
    call run_simple_test.bat
    if errorlevel 1 (
        echo ❌ 기본 테스트가 실패했습니다. 서버를 시작할 수 없습니다.
        pause
        goto menu
    )
    
    echo.
    echo 2단계: 전체 테스트 실행
    python run_tests.py
    if errorlevel 1 (
        echo ❌ 전체 테스트가 실패했습니다. 서버를 시작할 수 없습니다.
        pause
        goto menu
    )
    
    echo.
    echo 3단계: 서버 시작
    call run_server_windows.bat
    goto menu
)

if "%choice%"=="6" (
    echo.
    echo 👋 프로그램을 종료합니다.
    exit /b 0
)

echo.
echo ❌ 잘못된 선택입니다. 1-6 사이의 숫자를 입력해주세요.
pause
goto menu

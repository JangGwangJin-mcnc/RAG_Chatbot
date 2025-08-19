@echo off
title BizMob Chatbot 관리 도구
color 0A

:menu
cls
echo.
echo  ╔══════════════════════════════════════════════════════════════╗
echo  ║                    BizMob Chatbot 관리 도구                    ║
echo  ╠══════════════════════════════════════════════════════════════╣
echo  ║                                                              ║
echo  ║  1. 프로젝트 초기 설정 (전체)                                ║
echo  ║  2. 의존성 패키지만 설치                                     ║
echo  ║  3. 환경 상태 확인                                           ║
echo  ║  4. 빠른 서버 시작                                           ║
echo  ║  5. 서버 시작 (기존)                                         ║
echo  ║  6. 테스트 실행                                              ║
echo  ║  7. 프로젝트 정리                                           ║
echo  ║  8. 도움말 보기                                             ║
echo  ║  0. 종료                                                     ║
echo  ║                                                              ║
echo  ╚══════════════════════════════════════════════════════════════╝
echo.
set /p choice="원하는 작업을 선택하세요 (0-8): "

if "%choice%"=="1" goto setup_project
if "%choice%"=="2" goto install_deps
if "%choice%"=="3" goto check_env
if "%choice%"=="4" goto quick_start
if "%choice%"=="5" goto start_server
if "%choice%"=="6" goto run_tests
if "%choice%"=="7" goto cleanup
if "%choice%"=="8" goto help
if "%choice%"=="0" goto exit
goto invalid

:setup_project
cls
echo 프로젝트 초기 설정을 시작합니다...
call setup_project.bat
goto menu

:install_deps
cls
echo 의존성 패키지 설치를 시작합니다...
call install_dependencies.bat
goto menu

:check_env
cls
echo 환경 상태를 확인합니다...
call check_environment.bat
goto menu

:quick_start
cls
echo 빠른 서버 시작을 실행합니다...
call quick_start.bat
goto menu

:start_server
cls
echo 기존 서버 시작 스크립트를 실행합니다...
call run_server_windows.bat
goto menu

:run_tests
cls
echo 테스트를 실행합니다...
call run_tests_windows.bat
goto menu

:cleanup
cls
echo 프로젝트 정리를 시작합니다...
call cleanup.bat
goto menu

:help
cls
echo.
echo  ╔══════════════════════════════════════════════════════════════╗
echo  ║                          도움말                              ║
echo  ╠══════════════════════════════════════════════════════════════╣
echo  ║                                                              ║
echo  ║  1. 프로젝트 초기 설정: 전체 프로젝트 구조와 의존성 설치    ║
echo  ║  2. 의존성 패키지만 설치: Python 패키지만 설치              ║
echo  ║  3. 환경 상태 확인: Python, pip, 가상환경 상태 점검         ║
echo  ║  4. 빠른 서버 시작: 가상환경 활성화 후 서버 시작            ║
echo  ║  5. 서버 시작: 기존 서버 시작 스크립트 실행                 ║
echo  ║  6. 테스트 실행: 프로젝트 테스트 실행                       ║
echo  ║  7. 프로젝트 정리: 가상환경, 로그, 캐시 파일 정리          ║
echo  ║                                                              ║
echo  ║  처음 사용하는 경우: 1번 선택 후 4번으로 서버 시작          ║
echo  ║  문제 발생 시: 3번으로 환경 확인 후 7번으로 정리            ║
echo  ║                                                              ║
echo  ╚══════════════════════════════════════════════════════════════╝
echo.
pause
goto menu

:invalid
echo.
echo 잘못된 선택입니다. 0-8 사이의 숫자를 입력하세요.
timeout /t 2 >nul
goto menu

:exit
cls
echo.
echo BizMob Chatbot 관리 도구를 종료합니다.
echo 감사합니다!
echo.
timeout /t 2 >nul
exit

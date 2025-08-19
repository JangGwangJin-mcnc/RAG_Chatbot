@echo off
echo ========================================
echo BizMob Chatbot 프로젝트 정리
echo ========================================
echo.

echo 이 스크립트는 다음 항목들을 정리합니다:
echo - Python 가상환경 (venv/)
echo - 로그 파일들 (logs/)
echo - 임시 파일들 (uploads/temp/)
echo - 캐시 파일들
echo.

set /p confirm="정말로 정리하시겠습니까? (y/N): "
if /i not "%confirm%"=="y" (
    echo 정리가 취소되었습니다.
    pause
    exit /b 0
)

echo.
echo [1/5] 가상환경 정리 중...
if exist "venv" (
    echo   가상환경 삭제 중...
    rmdir /s /q "venv"
    echo ✓ 가상환경 정리 완료
) else (
    echo ✓ 가상환경이 이미 존재하지 않습니다
)

echo.
echo [2/5] 로그 파일 정리 중...
if exist "logs" (
    echo   로그 파일 삭제 중...
    for /d %%d in (logs\*) do (
        del /q "%%d\*.*" 2>nul
    )
    echo ✓ 로그 파일 정리 완료
) else (
    echo ✓ 로그 디렉토리가 존재하지 않습니다
)

echo.
echo [3/5] 임시 파일 정리 중...
if exist "uploads\temp" (
    echo   임시 파일 삭제 중...
    del /q "uploads\temp\*.*" 2>nul
    echo ✓ 임시 파일 정리 완료
) else (
    echo ✓ 임시 파일 디렉토리가 존재하지 않습니다
)

echo.
echo [4/5] Python 캐시 파일 정리 중...
echo   __pycache__ 디렉토리 삭제 중...
for /r . %%d in (__pycache__) do (
    if exist "%%d" (
        rmdir /s /q "%%d" 2>nul
    )
)
echo ✓ Python 캐시 파일 정리 완료

echo.
echo [5/5] 기타 임시 파일 정리 중...
if exist ".pytest_cache" (
    rmdir /s /q ".pytest_cache"
    echo ✓ pytest 캐시 정리 완료
)
if exist ".coverage" (
    del ".coverage"
    echo ✓ coverage 파일 정리 완료
)
echo ✓ 기타 임시 파일 정리 완료

echo.
echo ========================================
echo 프로젝트 정리 완료!
echo ========================================
echo.
echo 정리된 항목:
echo - Python 가상환경
echo - 로그 파일들
echo - 임시 파일들
echo - 캐시 파일들
echo.
echo 다음 단계:
echo - setup_project.bat을 실행하여 프로젝트를 재설정하세요
echo.
pause

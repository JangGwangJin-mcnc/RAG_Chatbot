# BizMob Chatbot 프로젝트 정리 스크립트
# PowerShell 실행 정책: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "BizMob Chatbot 프로젝트 정리" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "이 스크립트는 다음 항목들을 정리합니다:" -ForegroundColor White
Write-Host "- Python 가상환경 (venv/)" -ForegroundColor White
Write-Host "- 로그 파일들 (logs/)" -ForegroundColor White
Write-Host "- 임시 파일들 (uploads/temp/)" -ForegroundColor White
Write-Host "- 캐시 파일들" -ForegroundColor White
Write-Host ""

$confirm = Read-Host "정말로 정리하시겠습니까? (y/N)"
if ($confirm -ne "y" -and $confirm -ne "Y") {
    Write-Host "정리가 취소되었습니다." -ForegroundColor Yellow
    Read-Host "계속하려면 Enter를 누르세요"
    exit 0
}

try {
    Write-Host ""
    Write-Host "[1/5] 가상환경 정리 중..." -ForegroundColor Yellow
    if (Test-Path "venv") {
        Write-Host "  가상환경 삭제 중..." -ForegroundColor White
        Remove-Item -Path "venv" -Recurse -Force
        Write-Host "✓ 가상환경 정리 완료" -ForegroundColor Green
    } else {
        Write-Host "✓ 가상환경이 이미 존재하지 않습니다" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "[2/5] 로그 파일 정리 중..." -ForegroundColor Yellow
    if (Test-Path "logs") {
        Write-Host "  로그 파일 삭제 중..." -ForegroundColor White
        Get-ChildItem -Path "logs" -Directory | ForEach-Object {
            Get-ChildItem -Path $_.FullName -File | Remove-Item -Force
        }
        Write-Host "✓ 로그 파일 정리 완료" -ForegroundColor Green
    } else {
        Write-Host "✓ 로그 디렉토리가 존재하지 않습니다" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "[3/5] 임시 파일 정리 중..." -ForegroundColor Yellow
    if (Test-Path "uploads\temp") {
        Write-Host "  임시 파일 삭제 중..." -ForegroundColor White
        Get-ChildItem -Path "uploads\temp" -File | Remove-Item -Force
        Write-Host "✓ 임시 파일 정리 완료" -ForegroundColor Green
    } else {
        Write-Host "✓ 임시 파일 디렉토리가 존재하지 않습니다" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "[4/5] Python 캐시 파일 정리 중..." -ForegroundColor Yellow
    Write-Host "  __pycache__ 디렉토리 삭제 중..." -ForegroundColor White
    Get-ChildItem -Path . -Recurse -Directory -Name "__pycache__" | ForEach-Object {
        Remove-Item -Path $_ -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Host "✓ Python 캐시 파일 정리 완료" -ForegroundColor Green

    Write-Host ""
    Write-Host "[5/5] 기타 임시 파일 정리 중..." -ForegroundColor Yellow
    if (Test-Path ".pytest_cache") {
        Remove-Item -Path ".pytest_cache" -Recurse -Force
        Write-Host "✓ pytest 캐시 정리 완료" -ForegroundColor Green
    }
    if (Test-Path ".coverage") {
        Remove-Item -Path ".coverage" -Force
        Write-Host "✓ coverage 파일 정리 완료" -ForegroundColor Green
    }
    Write-Host "✓ 기타 임시 파일 정리 완료" -ForegroundColor Green

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "프로젝트 정리 완료!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "정리된 항목:" -ForegroundColor White
    Write-Host "- Python 가상환경" -ForegroundColor White
    Write-Host "- 로그 파일들" -ForegroundColor White
    Write-Host "- 임시 파일들" -ForegroundColor White
    Write-Host "- 캐시 파일들" -ForegroundColor White
    Write-Host ""
    Write-Host "다음 단계:" -ForegroundColor White
    Write-Host "- setup_project.ps1을 실행하여 프로젝트를 재설정하세요" -ForegroundColor Yellow
    Write-Host ""

} catch {
    Write-Host "오류 발생: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "스크립트 실행을 중단합니다." -ForegroundColor Red
    exit 1
}

Read-Host "계속하려면 Enter를 누르세요"

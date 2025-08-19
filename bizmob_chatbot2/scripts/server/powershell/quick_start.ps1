# BizMob Chatbot 빠른 시작 스크립트
# PowerShell 실행 정책: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "BizMob Chatbot 빠른 시작" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

try {
    # 가상환경 활성화
    Write-Host "가상환경 활성화 중..." -ForegroundColor Yellow
    if (Test-Path "venv\Scripts\Activate.ps1") {
        & "venv\Scripts\Activate.ps1"
        Write-Host "✓ 가상환경 활성화 완료" -ForegroundColor Green
    } else {
        throw "가상환경이 없습니다. setup_project.ps1을 먼저 실행하세요."
    }

    # 서버 시작
    Write-Host ""
    Write-Host "Streamlit 서버를 시작합니다..." -ForegroundColor Green
    Write-Host "브라우저가 자동으로 열립니다." -ForegroundColor White
    Write-Host "서버를 중지하려면 Ctrl+C를 누르세요." -ForegroundColor White
    Write-Host ""
    
    streamlit run main.py

} catch {
    Write-Host "오류 발생: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "스크립트 실행을 중단합니다." -ForegroundColor Red
    exit 1
}

Read-Host "계속하려면 Enter를 누르세요"

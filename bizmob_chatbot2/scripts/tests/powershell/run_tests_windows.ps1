# bizmob_chatbot2 윈도우 PowerShell 테스트 실행 스크립트

# UTF-8 인코딩 설정
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "🚀 bizmob_chatbot2 윈도우 테스트 실행" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# 현재 디렉토리 확인
Write-Host "📁 현재 디렉토리: $PWD" -ForegroundColor Cyan

# Python 설치 확인
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✅ Python 설치 확인됨" -ForegroundColor Green
    Write-Host "   $pythonVersion" -ForegroundColor White
} catch {
    Write-Host "❌ Python이 설치되지 않았습니다." -ForegroundColor Red
    Write-Host "💡 Python 3.8+를 설치해주세요: https://www.python.org/downloads/" -ForegroundColor Yellow
    Read-Host "아무 키나 누르면 종료됩니다"
    exit 1
}

# pip 설치 확인
try {
    $pipVersion = pip --version 2>&1
    Write-Host "✅ pip 설치 확인됨" -ForegroundColor Green
    Write-Host "   $pipVersion" -ForegroundColor White
} catch {
    Write-Host "❌ pip이 설치되지 않았습니다." -ForegroundColor Red
    Write-Host "💡 pip을 설치해주세요." -ForegroundColor Yellow
    Read-Host "아무 키나 누르면 종료됩니다"
    exit 1
}

# 의존성 설치 확인
Write-Host "`n📦 의존성 설치 확인 중..." -ForegroundColor Cyan
try {
    $streamlitInfo = pip show streamlit 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ streamlit이 이미 설치되어 있습니다." -ForegroundColor Green
    } else {
        throw "streamlit not found"
    }
} catch {
    Write-Host "⚠️ streamlit이 설치되지 않았습니다. 설치를 진행합니다..." -ForegroundColor Yellow
    pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ 의존성 설치에 실패했습니다." -ForegroundColor Red
        Read-Host "아무 키나 누르면 종료됩니다"
        exit 1
    }
}

# 기본 테스트 실행
Write-Host "`n🔧 기본 테스트 실행 중..." -ForegroundColor Cyan
try {
    python run_simple_test.py
    if ($LASTEXITCODE -eq 0) {
        Write-Host "`n🎉 기본 테스트가 성공했습니다!" -ForegroundColor Green
        Write-Host "`n💡 다음 단계:" -ForegroundColor Cyan
        Write-Host "  1. python run_tests.py - 전체 테스트 실행" -ForegroundColor White
        Write-Host "  2. streamlit run main.py - 애플리케이션 실행" -ForegroundColor White
    } else {
        throw "Test failed"
    }
} catch {
    Write-Host "`n❌ 기본 테스트가 실패했습니다." -ForegroundColor Red
    Write-Host "`n💡 문제 해결 방법:" -ForegroundColor Yellow
    Write-Host "  1. 누락된 파일/디렉토리 확인" -ForegroundColor White
    Write-Host "  2. 의존성 재설치: pip install -r requirements.txt" -ForegroundColor White
    Write-Host "  3. Python 경로 설정 확인" -ForegroundColor White
}

Write-Host "`n테스트 완료. 아무 키나 누르면 종료됩니다." -ForegroundColor Cyan
Read-Host

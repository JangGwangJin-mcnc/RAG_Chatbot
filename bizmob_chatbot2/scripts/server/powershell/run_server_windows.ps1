# bizmob_chatbot2 윈도우 PowerShell 서버 실행 스크립트

# UTF-8 인코딩 설정
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# 콘솔 제목 설정
$Host.UI.RawUI.WindowTitle = "bizmob_chatbot2 Streamlit 서버"

Write-Host "🚀 bizmob_chatbot2 Streamlit 서버 실행" -ForegroundColor Green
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

# 포트 확인
Write-Host "`n🔌 서버 포트 확인 중..." -ForegroundColor Cyan
try {
    $portCheck = netstat -an | Select-String ":8501"
    if ($portCheck) {
        Write-Host "⚠️ 포트 8501이 이미 사용 중입니다." -ForegroundColor Yellow
        Write-Host "💡 다른 포트를 사용하거나 기존 서버를 종료해주세요." -ForegroundColor Yellow
        Write-Host "`n사용 중인 프로세스:" -ForegroundColor Cyan
        netstat -ano | Select-String ":8501"
        Write-Host ""
        Read-Host "아무 키나 누르면 종료됩니다"
        exit 1
    } else {
        Write-Host "✅ 포트 8501이 사용 가능합니다." -ForegroundColor Green
    }
} catch {
    Write-Host "⚠️ 포트 확인 중 오류가 발생했습니다." -ForegroundColor Yellow
}

# 서버 실행
Write-Host "`n🌐 Streamlit 서버를 시작합니다..." -ForegroundColor Cyan
Write-Host "💡 브라우저에서 http://localhost:8501 으로 접속하세요" -ForegroundColor White
Write-Host "💡 서버를 종료하려면 Ctrl+C를 누르세요" -ForegroundColor White
Write-Host "`n========================================" -ForegroundColor Green
Write-Host "🚀 서버 시작 중..." -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

try {
    # Streamlit 서버 실행
    python -m streamlit run main.py --server.port 8501 --server.address localhost
} catch {
    Write-Host "`n❌ 서버 실행 중 오류가 발생했습니다." -ForegroundColor Red
    Write-Host "오류 내용: $($_.Exception.Message)" -ForegroundColor Red
} finally {
    Write-Host "`n⏹️ 서버가 종료되었습니다." -ForegroundColor Cyan
    Read-Host "아무 키나 누르면 종료됩니다"
}

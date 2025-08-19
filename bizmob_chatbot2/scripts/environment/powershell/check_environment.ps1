# BizMob Chatbot 환경 상태 확인 스크립트
# PowerShell 실행 정책: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "BizMob Chatbot 환경 상태 확인" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

try {
    # Python 설치 상태 확인
    Write-Host "[1/5] Python 설치 상태 확인..." -ForegroundColor Yellow
    try {
        $pythonVersion = python --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host $pythonVersion -ForegroundColor Green
            Write-Host "✓ Python이 설치되어 있습니다" -ForegroundColor Green
        } else {
            throw "Python 실행 실패"
        }
    } catch {
        Write-Host "✗ Python이 설치되어 있지 않습니다" -ForegroundColor Red
        Write-Host "  Python 3.8 이상을 설치해주세요" -ForegroundColor Red
        exit 1
    }

    # pip 설치 상태 확인
    Write-Host ""
    Write-Host "[2/5] pip 설치 상태 확인..." -ForegroundColor Yellow
    try {
        $pipVersion = python -m pip --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host $pipVersion -ForegroundColor Green
            Write-Host "✓ pip가 설치되어 있습니다" -ForegroundColor Green
        } else {
            throw "pip 실행 실패"
        }
    } catch {
        Write-Host "✗ pip가 설치되어 있지 않습니다" -ForegroundColor Red
        exit 1
    }

    # 가상환경 상태 확인
    Write-Host ""
    Write-Host "[3/5] 가상환경 상태 확인..." -ForegroundColor Yellow
    if (Test-Path "venv\Scripts\Activate.ps1") {
        Write-Host "✓ 가상환경이 존재합니다" -ForegroundColor Green
        Write-Host "  경로: $(Get-Location)\venv" -ForegroundColor White
    } else {
        Write-Host "✗ 가상환경이 존재하지 않습니다" -ForegroundColor Red
        Write-Host "  setup_project.ps1을 실행하여 생성하세요" -ForegroundColor Yellow
    }

    # 의존성 패키지 확인
    Write-Host ""
    Write-Host "[4/5] 의존성 패키지 확인..." -ForegroundColor Yellow
    if (Test-Path "venv\Scripts\Activate.ps1") {
        & "venv\Scripts\Activate.ps1"
        Write-Host "  가상환경 활성화됨" -ForegroundColor Green
        Write-Host "  설치된 패키지:" -ForegroundColor White
        pip list --format=columns | Select-String -Pattern "streamlit|langchain|chromadb" -CaseSensitive:$false
    } else {
        Write-Host "  가상환경이 없어 확인할 수 없습니다" -ForegroundColor Yellow
    }

    # 프로젝트 구조 확인
    Write-Host ""
    Write-Host "[5/5] 프로젝트 구조 확인..." -ForegroundColor Yellow
    if (Test-Path "main.py") {
        Write-Host "✓ main.py 파일이 존재합니다" -ForegroundColor Green
    } else {
        Write-Host "✗ main.py 파일이 존재하지 않습니다" -ForegroundColor Red
    }

    if (Test-Path "requirements.txt") {
        Write-Host "✓ requirements.txt 파일이 존재합니다" -ForegroundColor Green
    } else {
        Write-Host "✗ requirements.txt 파일이 존재하지 않습니다" -ForegroundColor Red
    }

    if (Test-Path ".env") {
        Write-Host "✓ .env 파일이 존재합니다" -ForegroundColor Green
    } else {
        Write-Host "✗ .env 파일이 존재하지 않습니다" -ForegroundColor Red
        if (Test-Path "env_example.txt") {
            Write-Host "  env_example.txt 파일을 .env로 복사하세요" -ForegroundColor Yellow
        }
    }

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "환경 상태 확인 완료" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "권장 사항:" -ForegroundColor White
    
    if (-not (Test-Path "venv\Scripts\Activate.ps1")) {
        Write-Host "- setup_project.ps1을 실행하여 초기 설정을 완료하세요" -ForegroundColor Yellow
    }
    if (-not (Test-Path ".env")) {
        Write-Host "- .env 파일을 생성하고 필요한 설정을 입력하세요" -ForegroundColor Yellow
    }
    Write-Host "- quick_start.ps1으로 서버를 시작하세요" -ForegroundColor White
    Write-Host ""

} catch {
    Write-Host "오류 발생: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "스크립트 실행을 중단합니다." -ForegroundColor Red
    exit 1
}

Read-Host "계속하려면 Enter를 누르세요"

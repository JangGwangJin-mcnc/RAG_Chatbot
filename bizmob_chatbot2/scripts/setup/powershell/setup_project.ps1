# BizMob Chatbot 프로젝트 초기 설정 스크립트
# PowerShell 실행 정책: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "BizMob Chatbot 프로젝트 초기 설정" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

try {
    # 디렉토리 생성
    Write-Host "[1/6] 필요한 디렉토리 생성 중..." -ForegroundColor Yellow
    $directories = @(
        "logs\app", "logs\error", "logs\access",
        "vector_db\chroma", "vector_db\embeddings", "vector_db\faiss", "vector_db\metadata",
        "uploads\documents", "uploads\code", "uploads\data", "uploads\images", "uploads\temp"
    )
    
    foreach ($dir in $directories) {
        if (-not (Test-Path $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
    }
    Write-Host "✓ 디렉토리 생성 완료" -ForegroundColor Green

    # Python 가상환경 생성
    Write-Host "[2/6] Python 가상환경 생성 중..." -ForegroundColor Yellow
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        throw "Python 가상환경 생성 실패"
    }
    Write-Host "✓ 가상환경 생성 완료" -ForegroundColor Green

    # 가상환경 활성화
    Write-Host "[3/6] 가상환경 활성화 중..." -ForegroundColor Yellow
    & "venv\Scripts\Activate.ps1"
    if ($LASTEXITCODE -ne 0) {
        throw "가상환경 활성화 실패"
    }
    Write-Host "✓ 가상환경 활성화 완료" -ForegroundColor Green

    # pip 업그레이드
    Write-Host "[4/6] pip 업그레이드 중..." -ForegroundColor Yellow
    python -m pip install --upgrade pip
    Write-Host "✓ pip 업그레이드 완료" -ForegroundColor Green

    # 의존성 설치
    Write-Host "[5/6] 의존성 설치 중..." -ForegroundColor Yellow
    pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        Write-Host "경고: 일부 패키지 설치 실패, requirements_multiformat.txt로 재시도..." -ForegroundColor Yellow
        pip install -r requirements_multiformat.txt
    }
    Write-Host "✓ 의존성 설치 완료" -ForegroundColor Green

    # 환경 설정 파일 생성
    Write-Host "[6/6] 환경 설정 파일 생성 중..." -ForegroundColor Yellow
    if (-not (Test-Path ".env")) {
        if (Test-Path "env_example.txt") {
            Copy-Item "env_example.txt" ".env"
            Write-Host "✓ .env 파일 생성 완료" -ForegroundColor Green
        } else {
            Write-Host "경고: env_example.txt 파일이 없습니다" -ForegroundColor Yellow
        }
    } else {
        Write-Host "✓ .env 파일이 이미 존재합니다" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "프로젝트 초기 설정 완료!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "생성된 구조:" -ForegroundColor White
    Write-Host "- logs/ (로그 디렉토리)" -ForegroundColor White
    Write-Host "- vector_db/ (벡터 데이터베이스)" -ForegroundColor White
    Write-Host "- uploads/ (파일 업로드 디렉토리)" -ForegroundColor White
    Write-Host "- venv/ (Python 가상환경)" -ForegroundColor White
    Write-Host ""
    Write-Host "다음 단계:" -ForegroundColor White
    Write-Host "1. .env 파일을 편집하여 필요한 설정을 입력하세요" -ForegroundColor White
    Write-Host "2. run_server_windows.ps1로 서버를 시작하세요" -ForegroundColor White
    Write-Host "3. 또는 run_tests_windows.ps1로 테스트를 실행하세요" -ForegroundColor White
    Write-Host ""

} catch {
    Write-Host "오류 발생: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "스크립트 실행을 중단합니다." -ForegroundColor Red
    exit 1
}

Read-Host "계속하려면 Enter를 누르세요"

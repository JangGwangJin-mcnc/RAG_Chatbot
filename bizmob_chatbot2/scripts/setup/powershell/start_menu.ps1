# BizMob Chatbot 관리 도구 (PowerShell)
# PowerShell 실행 정책: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

function Show-Menu {
    Clear-Host
    Write-Host ""
    Write-Host " ╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
    Write-Host " ║                    BizMob Chatbot 관리 도구                    ║" -ForegroundColor Cyan
    Write-Host " ╠══════════════════════════════════════════════════════════════╣" -ForegroundColor Cyan
    Write-Host " ║                                                              ║" -ForegroundColor Cyan
    Write-Host " ║  1. 프로젝트 초기 설정 (전체)                                ║" -ForegroundColor White
    Write-Host " ║  2. 의존성 패키지만 설치                                     ║" -ForegroundColor White
    Write-Host " ║  3. 환경 상태 확인                                           ║" -ForegroundColor White
    Write-Host " ║  4. 빠른 서버 시작                                           ║" -ForegroundColor White
    Write-Host " ║  5. 서버 시작 (기존)                                         ║" -ForegroundColor White
    Write-Host " ║  6. 테스트 실행                                              ║" -ForegroundColor White
    Write-Host " ║  7. 프로젝트 정리                                           ║" -ForegroundColor White
    Write-Host " ║  8. 도움말 보기                                             ║" -ForegroundColor White
    Write-Host " ║  0. 종료                                                     ║" -ForegroundColor White
    Write-Host " ║                                                              ║" -ForegroundColor Cyan
    Write-Host " ╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
    Write-Host ""
}

function Show-Help {
    Clear-Host
    Write-Host ""
    Write-Host " ╔══════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
    Write-Host " ║                          도움말                              ║" -ForegroundColor Cyan
    Write-Host " ╠══════════════════════════════════════════════════════════════╣" -ForegroundColor Cyan
    Write-Host " ║                                                              ║" -ForegroundColor Cyan
    Write-Host " ║  1. 프로젝트 초기 설정: 전체 프로젝트 구조와 의존성 설치    ║" -ForegroundColor White
    Write-Host " ║  2. 의존성 패키지만 설치: Python 패키지만 설치              ║" -ForegroundColor White
    Write-Host " ║  3. 환경 상태 확인: Python, pip, 가상환경 상태 점검         ║" -ForegroundColor White
    Write-Host " ║  4. 빠른 서버 시작: 가상환경 활성화 후 서버 시작            ║" -ForegroundColor White
    Write-Host " ║  5. 서버 시작: 기존 서버 시작 스크립트 실행                 ║" -ForegroundColor White
    Write-Host " ║  6. 테스트 실행: 프로젝트 테스트 실행                       ║" -ForegroundColor White
    Write-Host " ║  7. 프로젝트 정리: 가상환경, 로그, 캐시 파일 정리          ║" -ForegroundColor White
    Write-Host " ║                                                              ║" -ForegroundColor Cyan
    Write-Host " ║  처음 사용하는 경우: 1번 선택 후 4번으로 서버 시작          ║" -ForegroundColor Yellow
    Write-Host " ║  문제 발생 시: 3번으로 환경 확인 후 7번으로 정리            ║" -ForegroundColor Yellow
    Write-Host " ║                                                              ║" -ForegroundColor Cyan
    Write-Host " ╚══════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
    Write-Host ""
    Read-Host "계속하려면 Enter를 누르세요"
}

function Setup-Project {
    Write-Host "프로젝트 초기 설정을 시작합니다..." -ForegroundColor Green
    & ".\setup_project.ps1"
}

function Install-Dependencies {
    Write-Host "의존성 패키지 설치를 시작합니다..." -ForegroundColor Green
    & ".\install_dependencies.ps1"
}

function Check-Environment {
    Write-Host "환경 상태를 확인합니다..." -ForegroundColor Green
    & ".\check_environment.ps1"
}

function Quick-Start {
    Write-Host "빠른 서버 시작을 실행합니다..." -ForegroundColor Green
    & ".\quick_start.ps1"
}

function Start-Server {
    Write-Host "기존 서버 시작 스크립트를 실행합니다..." -ForegroundColor Green
    & ".\run_server_windows.ps1"
}

function Run-Tests {
    Write-Host "테스트를 실행합니다..." -ForegroundColor Green
    & ".\run_tests_windows.ps1"
}

function Cleanup-Project {
    Write-Host "프로젝트 정리를 시작합니다..." -ForegroundColor Green
    & ".\cleanup.ps1"
}

# 메인 루프
do {
    Show-Menu
    $choice = Read-Host "원하는 작업을 선택하세요 (0-8)"
    
    switch ($choice) {
        "1" { Setup-Project }
        "2" { Install-Dependencies }
        "3" { Check-Environment }
        "4" { Quick-Start }
        "5" { Start-Server }
        "6" { Run-Tests }
        "7" { Cleanup-Project }
        "8" { Show-Help }
        "0" { 
            Write-Host ""
            Write-Host "BizMob Chatbot 관리 도구를 종료합니다." -ForegroundColor Green
            Write-Host "감사합니다!" -ForegroundColor Green
            Write-Host ""
            Start-Sleep -Seconds 2
            break
        }
        default { 
            Write-Host ""
            Write-Host "잘못된 선택입니다. 0-8 사이의 숫자를 입력하세요." -ForegroundColor Red
            Start-Sleep -Seconds 2
        }
    }
    
    if ($choice -ne "0") {
        Write-Host ""
        Read-Host "메뉴로 돌아가려면 Enter를 누르세요"
    }
} while ($choice -ne "0")

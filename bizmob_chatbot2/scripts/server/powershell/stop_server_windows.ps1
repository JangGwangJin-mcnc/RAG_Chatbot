# bizmob_chatbot2 윈도우 PowerShell 서버 종료 스크립트

# UTF-8 인코딩 설정
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# 콘솔 제목 설정
$Host.UI.RawUI.WindowTitle = "bizmob_chatbot2 서버 종료"

Write-Host "🛑 bizmob_chatbot2 Streamlit 서버 종료" -ForegroundColor Red
Write-Host "========================================" -ForegroundColor Red

# 포트 8501에서 실행 중인 프로세스 확인
Write-Host "🔍 포트 8501에서 실행 중인 프로세스를 확인합니다..." -ForegroundColor Cyan

try {
    $runningProcesses = netstat -ano | Select-String ":8501"
    
    if (-not $runningProcesses) {
        Write-Host "✅ 포트 8501에서 실행 중인 서버가 없습니다." -ForegroundColor Green
        Read-Host "아무 키나 누르면 종료됩니다"
        exit 0
    }
    
    Write-Host "⚠️ 포트 8501에서 실행 중인 프로세스가 발견되었습니다:" -ForegroundColor Yellow
    $runningProcesses | ForEach-Object { Write-Host "   $_" -ForegroundColor White }
    
    Write-Host "`n🛑 서버를 종료하시겠습니까? (Y/N)" -ForegroundColor Red
    $choice = Read-Host
    
    if ($choice -eq "Y" -or $choice -eq "y") {
        Write-Host "`n🔄 서버 종료 중..." -ForegroundColor Cyan
        
        # 포트 8501에서 실행 중인 모든 프로세스 종료
        $runningProcesses | ForEach-Object {
            $processInfo = $_ -split '\s+'
            $pid = $processInfo[-1]
            
            if ($pid -match '^\d+$') {
                Write-Host "프로세스 ID $pid 종료 중..." -ForegroundColor Yellow
                try {
                    $process = Get-Process -Id $pid -ErrorAction SilentlyContinue
                    if ($process) {
                        Stop-Process -Id $pid -Force
                        Write-Host "✅ 프로세스 $pid 종료 완료" -ForegroundColor Green
                    } else {
                        Write-Host "⚠️ 프로세스 $pid를 찾을 수 없습니다" -ForegroundColor Yellow
                    }
                } catch {
                    Write-Host "❌ 프로세스 $pid 종료 실패: $($_.Exception.Message)" -ForegroundColor Red
                }
            }
        }
        
        Write-Host "`n🔍 서버 종료 확인 중..." -ForegroundColor Cyan
        Start-Sleep -Seconds 2
        
        $remainingProcesses = netstat -ano | Select-String ":8501"
        if (-not $remainingProcesses) {
            Write-Host "✅ 모든 서버가 성공적으로 종료되었습니다." -ForegroundColor Green
        } else {
            Write-Host "⚠️ 일부 서버가 여전히 실행 중일 수 있습니다." -ForegroundColor Yellow
            Write-Host "💡 수동으로 확인해주세요." -ForegroundColor Yellow
        }
    } else {
        Write-Host "`nℹ️ 서버 종료가 취소되었습니다." -ForegroundColor Cyan
    }
    
} catch {
    Write-Host "❌ 서버 종료 중 오류가 발생했습니다: $($_.Exception.Message)" -ForegroundColor Red
}

Write-Host "`n작업 완료. 아무 키나 누르면 종료됩니다." -ForegroundColor Cyan
Read-Host

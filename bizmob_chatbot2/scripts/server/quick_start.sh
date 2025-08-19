#!/bin/bash

# BizMob Chatbot 빠른 시작 스크립트
# Linux/Unix/macOS 환경용

set -e

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

echo "========================================"
echo "BizMob Chatbot 빠른 시작"
echo "========================================"
echo

# 가상환경 활성화
log_info "가상환경 활성화 중..."
if [ -d "venv/bin" ]; then
    source venv/bin/activate
    log_success "가상환경 활성화 완료"
else
    log_error "가상환경이 없습니다. setup_project.sh을 먼저 실행하세요."
    echo "  ./scripts/setup/setup_project.sh"
    exit 1
fi

# 서버 시작
echo
log_info "Streamlit 서버를 시작합니다..."
echo "브라우저가 자동으로 열립니다."
echo "서버를 중지하려면 Ctrl+C를 누르세요."
echo

streamlit run main.py

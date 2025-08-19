#!/bin/bash

# BizMob Chatbot 서버 실행 스크립트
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
echo "BizMob Chatbot 서버 시작"
echo "========================================"
echo

# 가상환경 확인 및 활성화
if [ ! -d "venv/bin" ]; then
    log_error "가상환경이 없습니다. 먼저 초기 설정을 완료하세요:"
    echo "  ./scripts/setup/setup_project.sh"
    exit 1
fi

log_info "가상환경 활성화 중..."
source venv/bin/activate
log_success "가상환경 활성화 완료"

# Streamlit 설치 확인
log_info "Streamlit 설치 확인 중..."
if ! python -c "import streamlit" 2>/dev/null; then
    log_error "Streamlit이 설치되어 있지 않습니다."
    echo "다음 명령어로 설치하세요:"
    echo "  pip install streamlit"
    deactivate
    exit 1
fi

# 포트 확인
PORT=${1:-8501}
log_info "포트 $PORT 사용 확인 중..."

if command -v netstat &> /dev/null; then
    if netstat -tuln | grep ":$PORT " > /dev/null; then
        log_warning "포트 $PORT가 이미 사용 중입니다."
        echo "다른 포트를 사용하거나 기존 프로세스를 종료하세요."
        deactivate
        exit 1
    fi
elif command -v ss &> /dev/null; then
    if ss -tuln | grep ":$PORT " > /dev/null; then
        log_warning "포트 $PORT가 이미 사용 중입니다."
        echo "다른 포트를 사용하거나 기존 프로세스를 종료하세요."
        deactivate
        exit 1
    fi
fi

log_success "포트 $PORT 사용 가능"

# 서버 시작
echo
log_info "Streamlit 서버를 시작합니다..."
echo "  URL: http://localhost:$PORT"
echo "  서버를 중지하려면 Ctrl+C를 누르세요"
echo

# 환경 변수 설정
export STREAMLIT_SERVER_PORT=$PORT
export STREAMLIT_SERVER_ADDRESS="0.0.0.0"

# 서버 실행
streamlit run main.py --server.port $PORT --server.address "0.0.0.0"

# 가상환경 비활성화
deactivate

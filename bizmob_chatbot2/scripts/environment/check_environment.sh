#!/bin/bash

# BizMob Chatbot 환경 상태 확인 스크립트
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
echo "BizMob Chatbot 환경 상태 확인"
echo "========================================"
echo

# Python 설치 상태 확인
log_info "[1/5] Python 설치 상태 확인..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    echo "$PYTHON_VERSION"
    log_success "Python이 설치되어 있습니다"
else
    log_error "Python이 설치되어 있지 않습니다"
    echo "  Python 3.8 이상을 설치해주세요"
    exit 1
fi

# pip 설치 상태 확인
echo
log_info "[2/5] pip 설치 상태 확인..."
if command -v pip3 &> /dev/null; then
    PIP_VERSION=$(pip3 --version)
    echo "$PIP_VERSION"
    log_success "pip가 설치되어 있습니다"
else
    log_error "pip가 설치되어 있지 않습니다"
    exit 1
fi

# 가상환경 상태 확인
echo
log_info "[3/5] 가상환경 상태 확인..."
if [ -d "venv/bin" ]; then
    log_success "가상환경이 존재합니다"
    echo "  경로: $(pwd)/venv"
else
    log_error "가상환경이 존재하지 않습니다"
    echo "  ./scripts/setup/setup_project.sh을 먼저 실행하세요"
fi

# 의존성 패키지 확인
echo
log_info "[4/5] 의존성 패키지 확인..."
if [ -d "venv/bin" ]; then
    source venv/bin/activate
    echo "  가상환경 활성화됨"
    echo "  설치된 패키지:"
    pip list | grep -E "(streamlit|langchain|chromadb)" || echo "    관련 패키지가 설치되지 않았습니다"
    deactivate
else
    echo "  가상환경이 없어 확인할 수 없습니다"
fi

# 프로젝트 구조 확인
echo
log_info "[5/5] 프로젝트 구조 확인..."
if [ -f "main.py" ]; then
    log_success "main.py 파일이 존재합니다"
else
    log_error "main.py 파일이 존재하지 않습니다"
fi

if [ -f "requirements.txt" ]; then
    log_success "requirements.txt 파일이 존재합니다"
else
    log_error "requirements.txt 파일이 존재하지 않습니다"
fi

if [ -f ".env" ]; then
    log_success ".env 파일이 존재합니다"
else
    log_error ".env 파일이 존재하지 않습니다"
    if [ -f "env_example.txt" ]; then
        echo "  env_example.txt 파일을 .env로 복사하세요"
    fi
fi

echo
echo "========================================"
echo "환경 상태 확인 완료"
echo "========================================"
echo
echo "권장 사항:"
if [ ! -d "venv/bin" ]; then
    echo "- ./scripts/setup/setup_project.sh을 실행하여 초기 설정을 완료하세요"
fi
if [ ! -f ".env" ]; then
    echo "- .env 파일을 생성하고 필요한 설정을 입력하세요"
fi
echo "- ./scripts/server/run_server.sh으로 서버를 시작하세요"
echo

#!/bin/bash

# BizMob Chatbot 초기 의존성 설치 스크립트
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
echo "BizMob Chatbot 초기 의존성 설치"
echo "========================================"
echo

# Python 가상환경 생성
log_info "[1/5] Python 가상환경 생성 중..."
python3 -m venv venv
if [ $? -ne 0 ]; then
    log_error "Python 가상환경 생성 실패"
    exit 1
fi
log_success "가상환경 생성 완료"

# 가상환경 활성화
log_info "[2/5] 가상환경 활성화 중..."
source venv/bin/activate
if [ $? -ne 0 ]; then
    log_error "가상환경 활성화 실패"
    exit 1
fi
log_success "가상환경 활성화 완료"

# pip 업그레이드
log_info "[3/5] pip 업그레이드 중..."
python -m pip install --upgrade pip
log_success "pip 업그레이드 완료"

# 기본 의존성 설치
log_info "[4/5] 기본 의존성 설치 중..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    log_warning "일부 패키지 설치 실패, requirements_multiformat.txt로 재시도..."
    pip install -r requirements_multiformat.txt
fi
log_success "의존성 설치 완료"

# 환경 변수 파일 생성
log_info "[5/5] 환경 설정 파일 생성 중..."
if [ ! -f ".env" ]; then
    if [ -f "env_example.txt" ]; then
        cp env_example.txt .env
        log_success ".env 파일 생성 완료"
    else
        log_warning "env_example.txt 파일이 없습니다"
    fi
else
    log_success ".env 파일이 이미 존재합니다"
fi

echo
echo "========================================"
echo "초기 설정 완료!"
echo "========================================"
echo
echo "다음 단계:"
echo "1. .env 파일을 편집하여 필요한 설정을 입력하세요"
echo "2. ./scripts/server/run_server.sh로 서버를 시작하세요"
echo

deactivate

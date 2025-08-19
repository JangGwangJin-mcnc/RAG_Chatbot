#!/bin/bash

# BizMob Chatbot 프로젝트 정리 스크립트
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
echo "BizMob Chatbot 프로젝트 정리"
echo "========================================"
echo

echo "이 스크립트는 다음 항목들을 정리합니다:"
echo "- Python 가상환경 (venv/)"
echo "- 로그 파일들 (logs/)"
echo "- 임시 파일들 (uploads/temp/)"
echo "- 캐시 파일들"
echo

read -p "정말로 정리하시겠습니까? (y/N): " confirm
if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    echo "정리가 취소되었습니다."
    exit 0
fi

echo

# 가상환경 정리
log_info "[1/5] 가상환경 정리 중..."
if [ -d "venv" ]; then
    log_info "  가상환경 삭제 중..."
    rm -rf venv
    log_success "가상환경 정리 완료"
else
    log_success "가상환경이 이미 존재하지 않습니다"
fi

# 로그 파일 정리
echo
log_info "[2/5] 로그 파일 정리 중..."
if [ -d "logs" ]; then
    log_info "  로그 파일 삭제 중..."
    find logs -type f -name "*.log" -delete 2>/dev/null || true
    log_success "로그 파일 정리 완료"
else
    log_success "로그 디렉토리가 존재하지 않습니다"
fi

# 임시 파일 정리
echo
log_info "[3/5] 임시 파일 정리 중..."
if [ -d "uploads/temp" ]; then
    log_info "  임시 파일 삭제 중..."
    rm -f uploads/temp/*
    log_success "임시 파일 정리 완료"
else
    log_success "임시 파일 디렉토리가 존재하지 않습니다"
fi

# Python 캐시 파일 정리
echo
log_info "[4/5] Python 캐시 파일 정리 중..."
log_info "  __pycache__ 디렉토리 삭제 중..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
log_success "Python 캐시 파일 정리 완료"

# 기타 임시 파일 정리
echo
log_info "[5/5] 기타 임시 파일 정리 중..."
if [ -d ".pytest_cache" ]; then
    rm -rf .pytest_cache
    log_success "pytest 캐시 정리 완료"
fi
if [ -f ".coverage" ]; then
    rm .coverage
    log_success "coverage 파일 정리 완료"
fi
log_success "기타 임시 파일 정리 완료"

echo
echo "========================================"
echo "프로젝트 정리 완료!"
echo "========================================"
echo
echo "정리된 항목:"
echo "- Python 가상환경"
echo "- 로그 파일들"
echo "- 임시 파일들"
echo "- 캐시 파일들"
echo
echo "다음 단계:"
echo "- ./scripts/setup/setup_project.sh을 실행하여 프로젝트를 재설정하세요"
echo

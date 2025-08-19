#!/bin/bash

# BizMob Chatbot 프로젝트 초기 설정 스크립트
# Linux/Unix/macOS 환경용

set -e  # 오류 발생 시 스크립트 중단

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 로그 함수
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

echo "========================================"
echo "BizMob Chatbot 프로젝트 초기 설정"
echo "========================================"
echo

# Python 설치 확인
log_info "Python 설치 상태 확인 중..."
if ! command -v python3 &> /dev/null; then
    log_error "Python3가 설치되어 있지 않습니다."
    log_info "다음 명령어로 Python3를 설치하세요:"
    echo "  Ubuntu/Debian: sudo apt-get install python3 python3-venv python3-pip"
    echo "  CentOS/RHEL: sudo yum install python3 python3-pip"
    echo "  macOS: brew install python3"
    exit 1
fi

PYTHON_VERSION=$(python3 --version)
log_success "Python 버전: $PYTHON_VERSION"

# 디렉토리 생성
log_info "[1/6] 필요한 디렉토리 생성 중..."
directories=(
    "logs/app" "logs/error" "logs/access"
    "vector_db/chroma" "vector_db/embeddings" "vector_db/faiss" "vector_db/metadata"
    "uploads/documents" "uploads/code" "uploads/data" "uploads/images" "uploads/temp"
)

for dir in "${directories[@]}"; do
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        log_info "  생성됨: $dir"
    fi
done
log_success "디렉토리 생성 완료"

# Python 가상환경 생성
log_info "[2/6] Python 가상환경 생성 중..."
if [ -d "venv" ]; then
    log_warning "가상환경이 이미 존재합니다. 기존 환경을 제거하시겠습니까? (y/N)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        rm -rf venv
        log_info "기존 가상환경 제거됨"
    else
        log_info "기존 가상환경 유지"
    fi
fi

if [ ! -d "venv" ]; then
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        log_error "Python 가상환경 생성 실패"
        exit 1
    fi
    log_success "가상환경 생성 완료"
fi

# 가상환경 활성화
log_info "[3/6] 가상환경 활성화 중..."
source venv/bin/activate
if [ $? -ne 0 ]; then
    log_error "가상환경 활성화 실패"
    exit 1
fi
log_success "가상환경 활성화 완료"

# pip 업그레이드
log_info "[4/6] pip 업그레이드 중..."
python -m pip install --upgrade pip
log_success "pip 업그레이드 완료"

# 의존성 설치
log_info "[5/6] 의존성 설치 중..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    if [ $? -ne 0 ]; then
        log_warning "일부 패키지 설치 실패, requirements_multiformat.txt로 재시도..."
        if [ -f "requirements_multiformat.txt" ]; then
            pip install -r requirements_multiformat.txt
        else
            log_error "requirements_multiformat.txt 파일이 없습니다"
        fi
    fi
else
    log_error "requirements.txt 파일이 없습니다"
    exit 1
fi
log_success "의존성 설치 완료"

# 환경 설정 파일 생성
log_info "[6/6] 환경 설정 파일 생성 중..."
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
echo "프로젝트 초기 설정 완료!"
echo "========================================"
echo
echo "생성된 구조:"
echo "- logs/ (로그 디렉토리)"
echo "- vector_db/ (벡터 데이터베이스)"
echo "- uploads/ (파일 업로드 디렉토리)"
echo "- venv/ (Python 가상환경)"
echo
echo "다음 단계:"
echo "1. .env 파일을 편집하여 필요한 설정을 입력하세요"
echo "2. ./scripts/server/run_server.sh로 서버를 시작하세요"
echo "3. 또는 ./scripts/tests/run_tests.sh로 테스트를 실행하세요"
echo
echo "가상환경 활성화: source venv/bin/activate"
echo "가상환경 비활성화: deactivate"
echo

# 가상환경 비활성화
deactivate

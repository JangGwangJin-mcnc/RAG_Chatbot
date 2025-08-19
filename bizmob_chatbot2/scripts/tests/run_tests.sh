#!/bin/bash

# BizMob Chatbot 테스트 실행 스크립트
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
echo "BizMob Chatbot 테스트 실행"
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

# pytest 설치 확인
log_info "pytest 설치 확인 중..."
if ! python -c "import pytest" 2>/dev/null; then
    log_warning "pytest가 설치되어 있지 않습니다. 설치 중..."
    pip install pytest
fi

# 테스트 실행
echo
log_info "테스트를 실행합니다..."
echo "테스트 디렉토리: tests/"

# 테스트 파일 존재 확인
if [ ! -d "tests" ]; then
    log_warning "tests 디렉토리가 없습니다."
    echo "기본 테스트를 생성합니다..."
    
    # 기본 테스트 파일 생성
    mkdir -p tests
    cat > tests/test_basic.py << 'EOF'
import sys
import os

def test_python_version():
    """Python 버전 확인"""
    assert sys.version_info >= (3, 8), "Python 3.8 이상이 필요합니다"

def test_imports():
    """필수 패키지 import 확인"""
    try:
        import streamlit
        assert True
    except ImportError:
        assert False, "streamlit을 import할 수 없습니다"
    
    try:
        import langchain
        assert True
    except ImportError:
        assert False, "langchain을 import할 수 없습니다"

def test_project_structure():
    """프로젝트 구조 확인"""
    assert os.path.exists("main.py"), "main.py 파일이 없습니다"
    assert os.path.exists("requirements.txt"), "requirements.txt 파일이 없습니다"

if __name__ == "__main__":
    test_python_version()
    test_imports()
    test_project_structure()
    print("기본 테스트 통과!")
EOF
    
    log_success "기본 테스트 파일 생성 완료"
fi

# 테스트 실행
log_info "테스트 실행 중..."
python -m pytest tests/ -v --tb=short

if [ $? -eq 0 ]; then
    log_success "모든 테스트가 통과했습니다!"
else
    log_warning "일부 테스트가 실패했습니다."
fi

echo
log_info "테스트 완료"

# 가상환경 비활성화
deactivate

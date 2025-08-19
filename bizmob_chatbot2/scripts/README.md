# BizMob Chatbot 스크립트 사용법

이 디렉토리에는 BizMob Chatbot 프로젝트의 초기 설정과 실행을 위한 스크립트들이 **기능별**로 정리되어 있습니다.

## 📁 **디렉토리 구조**

```
scripts/
├── setup/                    # 프로젝트 초기 설정
│   ├── windows/             # Windows 배치 파일
│   │   ├── setup_project.bat
│   │   ├── start_menu.bat
│   │   └── start_bizmob_windows.bat
│   ├── powershell/          # PowerShell 스크립트
│   │   ├── setup_project.ps1
│   │   └── start_menu.ps1
│   └── setup_project.sh     # Linux/Unix/macOS 쉘 스크립트
├── dependencies/             # 의존성 패키지 설치
│   ├── windows/
│   │   └── install_dependencies.bat
│   ├── powershell/
│   │   └── install_dependencies.ps1
│   └── install_dependencies.sh
├── environment/              # 환경 상태 확인
│   ├── windows/
│   │   └── check_environment.bat
│   ├── powershell/
│   │   └── check_environment.ps1
│   └── check_environment.sh
├── server/                   # 서버 실행 및 관리
│   ├── windows/
│   │   ├── run_server_windows.bat
│   │   ├── quick_start.bat
│   │   └── stop_server_windows.bat
│   ├── powershell/
│   │   ├── run_server_windows.ps1
│   │   ├── quick_start.ps1
│   │   └── stop_server_windows.ps1
│   └── quick_start.sh
├── tests/                    # 테스트 실행
│   ├── windows/
│   │   └── run_tests_windows.bat
│   ├── powershell/
│   │   └── run_tests_windows.ps1
│   └── run_tests.sh
└── cleanup/                  # 프로젝트 정리
    ├── windows/
    │   └── cleanup.bat
    ├── powershell/
    │   └── cleanup.ps1
    └── cleanup.sh
```

## 🚀 **사용 방법**

### **Windows 사용자**

#### **1. 통합 메뉴 (권장)**
```cmd
# 더블클릭으로 실행
scripts\setup\windows\start_menu.bat
```

#### **2. 개별 실행**
```cmd
# 초기 설정
scripts\setup\windows\setup_project.bat

# 의존성 설치
scripts\dependencies\windows\install_dependencies.bat

# 환경 확인
scripts\environment\windows\check_environment.bat

# 서버 시작
scripts\server\windows\quick_start.bat

# 테스트 실행
scripts\tests\windows\run_tests_windows.bat

# 프로젝트 정리
scripts\cleanup\windows\cleanup.bat
```

### **PowerShell 사용자**

#### **1. 통합 메뉴 (권장)**
```powershell
# 실행 정책 설정 후 실행
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\scripts\setup\powershell\start_menu.ps1
```

#### **2. 개별 실행**
```powershell
# 초기 설정
.\scripts\setup\powershell\setup_project.ps1

# 의존성 설치
.\scripts\dependencies\powershell\install_dependencies.ps1

# 환경 확인
.\scripts\environment\powershell\check_environment.ps1

# 서버 시작
.\scripts\server\powershell\quick_start.ps1

# 테스트 실행
.\scripts\tests\powershell\run_tests_windows.ps1

# 프로젝트 정리
.\scripts\cleanup\powershell\cleanup.ps1
```

### **Linux/Unix/macOS 사용자**

#### **1. 실행 권한 부여**
```bash
# 모든 쉘 스크립트에 실행 권한 부여
chmod +x scripts/*.sh
chmod +x scripts/*/*.sh
```

#### **2. 개별 실행**
```bash
# 초기 설정
./scripts/setup/setup_project.sh

# 의존성 설치
./scripts/dependencies/install_dependencies.sh

# 환경 확인
./scripts/environment/check_environment.sh

# 서버 시작
./scripts/server/quick_start.sh

# 테스트 실행
./scripts/tests/run_tests.sh

# 프로젝트 정리
./scripts/cleanup/cleanup.sh
```

## 🎯 **권장 실행 순서**

### **첫 번째 실행 (초기 설정)**
1. **초기 설정**: `setup_project.*` 실행
2. **환경 설정**: `.env` 파일 편집
3. **서버 시작**: `quick_start.*` 실행

### **일상적인 사용**
- **빠른 시작**: `quick_start.*` 실행
- **환경 점검**: `check_environment.*` 실행
- **문제 해결**: `cleanup.*` → `setup_project.*` 재실행

## ⚠️ **주의사항**

### **Windows**
- PowerShell 실행 정책 설정 필요
- 관리자 권한이 필요할 수 있음

### **Linux/Unix/macOS**
- Python3 및 pip3 설치 필요
- 실행 권한 부여 필요
- 가상환경 활성화/비활성화 자동 처리

## 🔧 **문제 해결**

### **가상환경 활성화 실패**
- Python 설치 상태 확인
- PATH 환경변수 확인

### **패키지 설치 실패**
- 인터넷 연결 확인
- pip 업그레이드
- requirements_multiformat.txt로 재시도

### **권한 오류**
- 관리자 권한으로 실행
- 실행 정책 확인 (PowerShell)

## 📞 **지원**

문제가 발생하면 다음을 확인하세요:
1. Python 버전 (3.8 이상 권장)
2. pip 버전 (최신 버전 권장)
3. 시스템 권한
4. 인터넷 연결 상태
5. 실행 정책 (PowerShell)

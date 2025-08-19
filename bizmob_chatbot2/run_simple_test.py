#!/usr/bin/env python3
"""
간단한 테스트 실행 스크립트
기본적인 기능 테스트만 실행합니다.
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_basic_imports():
    """기본 모듈 import 테스트"""
    print("🔍 기본 모듈 import 테스트...")
    
    try:
        # 핵심 모듈 import 테스트
        from utils.ollama_utils import OllamaUtils
        print("  ✅ OllamaUtils import 성공")
        
        from services.file_service import FileService
        print("  ✅ FileService import 성공")
        
        from services.search_service import SearchService
        print("  ✅ SearchService import 성공")
        
        print("✅ 모든 기본 모듈 import 성공!")
        return True
        
    except ImportError as e:
        print(f"❌ 모듈 import 실패: {e}")
        return False
    except Exception as e:
        print(f"❌ 예상치 못한 오류: {e}")
        return False

def test_directory_structure():
    """디렉토리 구조 테스트"""
    print("\n📁 디렉토리 구조 테스트...")
    
    required_dirs = [
        'core',
        'services', 
        'ui',
        'utils',
        'config',
        'tests',
        'docs',
        'static',
        'uploads',
        'vector_db'
    ]
    
    missing_dirs = []
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"  ✅ {dir_name}/ 디렉토리 존재")
        else:
            print(f"  ❌ {dir_name}/ 디렉토리 누락")
            missing_dirs.append(dir_name)
    
    if missing_dirs:
        print(f"❌ 누락된 디렉토리: {', '.join(missing_dirs)}")
        return False
    else:
        print("✅ 모든 필수 디렉토리가 존재합니다!")
        return True

def test_file_existence():
    """필수 파일 존재 테스트"""
    print("\n📄 필수 파일 존재 테스트...")
    
    required_files = [
        'main.py',
        'requirements.txt',
        'README.md',
        'utils/ollama_utils.py',
        'services/file_service.py',
        'services/search_service.py',
        'tests/test_chat_page.py',
        'tests/test_admin_page.py',
        'tests/test_vector_db.py',
        'tests/test_file_upload.py'
    ]
    
    missing_files = []
    for file_path in required_files:
        full_path = project_root / file_path
        if full_path.exists():
            print(f"  ✅ {file_path} 파일 존재")
        else:
            print(f"  ❌ {file_path} 파일 누락")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ 누락된 파일: {', '.join(missing_files)}")
        return False
    else:
        print("✅ 모든 필수 파일이 존재합니다!")
        return True

def main():
    """메인 테스트 실행"""
    print("🚀 bizmob_chatbot2 기본 테스트 시작")
    print("=" * 50)
    
    tests = [
        ("기본 모듈 Import", test_basic_imports),
        ("디렉토리 구조", test_directory_structure),
        ("필수 파일 존재", test_file_existence)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔧 {test_name} 테스트 실행 중...")
        if test_func():
            passed += 1
            print(f"✅ {test_name} 테스트 통과")
        else:
            print(f"❌ {test_name} 테스트 실패")
    
    print("\n" + "=" * 50)
    print(f"📊 테스트 결과: {passed}/{total} 통과")
    
    if passed == total:
        print("🎉 모든 기본 테스트가 통과했습니다!")
        print("\n💡 다음 단계:")
        print("  1. python run_tests.py - 전체 테스트 실행")
        print("  2. streamlit run main.py - 애플리케이션 실행")
        return True
    else:
        print("⚠️ 일부 테스트가 실패했습니다.")
        print("\n🔧 문제 해결 방법:")
        print("  1. 누락된 파일/디렉토리 확인")
        print("  2. 의존성 설치: pip install -r requirements.txt")
        print("  3. Python 경로 설정 확인")
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️ 테스트가 사용자에 의해 중단되었습니다.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 예상치 못한 오류가 발생했습니다: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

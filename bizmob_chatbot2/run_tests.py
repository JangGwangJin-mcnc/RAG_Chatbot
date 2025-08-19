#!/usr/bin/env python3
"""
bizmob_chatbot2 테스트 실행 스크립트
모든 기능별 테스트를 실행하고 결과를 보고합니다.
"""

import sys
import time
import traceback
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from tests.test_chat_page import ChatPageTester
from tests.test_admin_page import AdminPageTester
from tests.test_vector_db import VectorDBTester
from tests.test_file_upload import FileUploadTester

def run_all_tests():
    """모든 테스트를 실행합니다."""
    print("🚀 bizmob_chatbot2 테스트 시작")
    print("=" * 60)
    
    test_results = {}
    
    # 1. 채팅 페이지 테스트
    print("\n📱 채팅 페이지 테스트 실행 중...")
    try:
        chat_tester = ChatPageTester()
        chat_results = chat_tester.run_all_tests()
        test_results['chat_page'] = chat_results
        print("✅ 채팅 페이지 테스트 완료")
    except Exception as e:
        print(f"❌ 채팅 페이지 테스트 실패: {e}")
        test_results['chat_page'] = {'success': False, 'error': str(e)}
    
    # 2. 관리자 페이지 테스트
    print("\n⚙️ 관리자 페이지 테스트 실행 중...")
    try:
        admin_tester = AdminPageTester()
        admin_results = admin_tester.run_all_tests()
        test_results['admin_page'] = admin_results
        print("✅ 관리자 페이지 테스트 완료")
    except Exception as e:
        print(f"❌ 관리자 페이지 테스트 실패: {e}")
        test_results['admin_page'] = {'success': False, 'error': str(e)}
    
    # 3. 벡터 DB 테스트
    print("\n🗄️ 벡터 DB 테스트 실행 중...")
    try:
        vector_tester = VectorDBTester()
        vector_results = vector_tester.run_all_tests()
        test_results['vector_db'] = vector_results
        print("✅ 벡터 DB 테스트 완료")
    except Exception as e:
        print(f"❌ 벡터 DB 테스트 실패: {e}")
        test_results['vector_db'] = {'success': False, 'error': str(e)}
    
    # 4. 파일 업로드 테스트
    print("\n📁 파일 업로드 테스트 실행 중...")
    try:
        upload_tester = FileUploadTester()
        upload_results = upload_tester.run_all_tests()
        test_results['file_upload'] = upload_results
        print("✅ 파일 업로드 테스트 완료")
    except Exception as e:
        print(f"❌ 파일 업로드 테스트 실패: {e}")
        test_results['file_upload'] = {'success': False, 'error': str(e)}
    
    # 결과 요약
    print("\n" + "=" * 60)
    print("📊 테스트 결과 요약")
    print("=" * 60)
    
    total_tests = 0
    passed_tests = 0
    
    for category, results in test_results.items():
        if results.get('success'):
            category_tests = results.get('total_tests', 0)
            category_passed = results.get('passed_tests', 0)
            total_tests += category_tests
            passed_tests += category_passed
            
            print(f"\n{category.upper()}:")
            print(f"  총 테스트: {category_tests}")
            print(f"  통과: {category_passed}")
            print(f"  실패: {category_tests - category_passed}")
            
            if results.get('details'):
                for test_name, test_result in results['details'].items():
                    status = "✅" if test_result['success'] else "❌"
                    print(f"    {status} {test_name}: {test_result['message']}")
        else:
            print(f"\n{category.upper()}: ❌ 테스트 실행 실패")
            print(f"  오류: {results.get('error', 'Unknown error')}")
    
    print(f"\n🎯 전체 결과: {passed_tests}/{total_tests} 테스트 통과")
    
    if passed_tests == total_tests:
        print("🎉 모든 테스트가 통과했습니다!")
        return True
    else:
        print("⚠️ 일부 테스트가 실패했습니다.")
        return False

if __name__ == "__main__":
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️ 테스트가 사용자에 의해 중단되었습니다.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 예상치 못한 오류가 발생했습니다: {e}")
        traceback.print_exc()
        sys.exit(1)

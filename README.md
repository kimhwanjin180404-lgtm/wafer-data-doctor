# Wafer Data Doctor v2

반도체 Wafer 측정 데이터를 업로드하면 Lot별 수율, 이상치, Wafer map, 엔지니어링 액션 리포트를 자동 생성하는 AI Agent 예시입니다.

## 변경 사항
- 상단 물약 아이콘 제거
- Wafer SVG 아이콘 및 SK hynix AI Agent 텍스트 배지 추가
- PASS/WARN/FAIL 비율을 모두 표시하도록 수정
- AI 리포트 문장에서 WARN 의미와 Z-score 의미 보완
- 도입 효과 탭 추가
- 과제용 더미 데이터 수율을 더 현실적인 수준으로 조정

## 구성 파일
- `app.py` : Streamlit 앱 코드
- `sample_wafer_data.csv` : 과제용 더미 Wafer 측정 데이터
- `requirements.txt` : 실행에 필요한 Python 라이브러리 목록

## 주의사항
본 앱은 과제용 데모이며 실제 사내 데이터, 내부 공정 조건, 장비 로그는 포함하지 않습니다.

## v3 변경 사항
- 사이드바 하단에 `Made by Hwan Jin Kim` 문구 추가
- `Outlier Candidates`를 `Z-score Outlier`로 명확화
- `주요 Defect Type`을 `주요 Defect Type 분포`로 수정
- Defect Type은 입력 데이터 라벨 집계, Z-score Outlier는 통계 기반 이상치 후보임을 분리 설명
- 이상치 후보 표에 `Max_Z_Parameter`, `Max_Abs_Z`, `Zscore_Diagnosis` 컬럼 추가
- 추천 액션을 업로드 데이터의 Lot별 Leakage, Ion, SS, Fail Rate에 따라 더 동적으로 반영

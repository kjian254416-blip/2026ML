# 반도체 제조 공정 센서 데이터를 활용한 불량(Fail) 조기 예측

기계학습실습 기말 개별 프로젝트 · UCI SECOM 데이터셋

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 문제 | 반도체 공정 센서 590개 측정값으로 최종 검사 결과(Pass/Fail) 예측 |
| 데이터 | UCI SECOM (1,567개 웨이퍼, 센서 590개, Fail 약 7%) |
| 핵심 과제 | 결측치, 상수·중복 센서, 이상치, 클래스 불균형, 변수 수 대비 적은 샘플 |
| 평가 방식 | 시간 순서 기준 앞 80% 학습 / 뒤 20% 최종 평가, 학습 데이터 안에서는 Stratified 5-Fold 교차검증 |
| 평가지표 | PR-AUC(모델 선택), Fail 클래스 F1·Recall·Precision, ROC-AUC |

## 2. 폴더 구조

```
<저장소이름>/
├── README.md
├── SECOM_fail_prediction.ipynb   # 전체 분석 코드 (이 파일 하나만 실행하면 됨)
├── data/
│   ├── secom.data                # 센서 측정값 (1567 x 590, 공백 구분, 결측은 NaN)
│   └── secom_labels.data         # 라벨(-1=Pass, 1=Fail)과 측정 시각
└── outputs/                      # 실행하면 자동 생성 (그래프, 실험 기록, 최종 결과표)
```

## 3. 실행 방법 (Google Colab 기준)

1. Colab(https://colab.research.google.com) 접속 → **파일 → 노트북 열기 → GitHub** 탭
2. 이 저장소 주소 `https://github.com/<GitHub아이디>/<저장소이름>` 입력 → `SECOM_fail_prediction.ipynb` 선택
3. 상단 메뉴 **런타임 → 모두 실행** 클릭

- 노트북의 두 번째 셀이 이 저장소를 자동으로 `git clone`한 뒤 그 폴더로 이동해서 `data/` 폴더의 데이터를 읽습니다. 따로 업로드할 파일은 없습니다.
- 데이터 파일을 찾지 못하면 UCI 저장소에서 자동으로 내려받습니다.
- 필요한 라이브러리(xgboost, lightgbm, shap, missingno)가 없으면 첫 번째 셀에서 자동 설치합니다.
- 전체 실행 시간: Colab 기본 CPU 런타임 기준 약 10~15분 (GPU 불필요)
- 빠르게 동작만 확인하려면 세 번째 셀의 `QUICK = False`를 `True`로 바꾸면 탐색 범위가 줄어듭니다.

## 4. 분석 흐름

1. **EDA**: 타깃 불균형(정확도의 함정), 칼럼별 결측 비율, 상수 칼럼, 이상치, 중복 센서, 시간에 따른 불량률
2. **문제 설계**: 시간 순서 기반 train/test 분할 (과거로 학습 → 미래 예측)
3. **전처리 Pipeline** (교차검증 fold마다 학습 데이터로만 기준 계산 → 정보 누수 방지)
   결측 칼럼 제거 → 상수 칼럼 제거 → RobustScaler → 결측 대체(median / KNNImputer) → IQR clip → 상관계수 기반 중복 센서 제거 → (선택) 요일·근무조 One-hot
4. **실험**: 전처리 비교(E0~E7) → 모델 비교(로지스틱 회귀, 결정트리, 랜덤포레스트, 엑스트라트리, GradientBoosting, XGBoost, LightGBM) → 변수 선택 → GridSearchCV 튜닝 → Soft Voting 앙상블
5. **threshold 결정**: 학습 데이터 교차검증 예측 확률로 F1 최대 지점 선택
6. **최종 평가**: test 데이터에서 기준선(전부 Pass, 기본 로지스틱 회귀)과 비교
7. **해석**: SHAP으로 불량 판단에 영향이 큰 센서 확인

## 5. 결과

| 모델 | PR-AUC | ROC-AUC | F1(Fail) | Recall(Fail) |
|---|---|---|---|---|
| Dummy (전부 Pass) | | | 0 | 0 |
| Baseline 로지스틱 회귀 | | | | |
| 최종 모델 | | | | |

(실행 후 `outputs/final_test_results.csv`의 값으로 채움)

## 6. 데이터 출처

- McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository.
  https://archive.ics.uci.edu/dataset/179/secom
- License: CC BY 4.0

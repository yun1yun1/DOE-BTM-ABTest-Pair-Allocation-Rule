# 실험조건별로 가장 좋은 비교쌍 배정 정책: 점수 MSE 기준 실험

tester마다 아는 item이 다르고 질문 수와 item별 노출 횟수가 제한된 쌍대비교 조사에서, 선호도 점수의 평균제곱오차(MSE)를 가장 작게 만드는 배정 정책을 실험조건별로 비교한다. 상위 폴더의 수업 보고서는 순위 오차를 다루며, 이 폴더의 코드와 결과는 그와 별개다.

## 실행하기

Linux, Python 3.12 이상, AVX2를 지원하는 CPU, g++이 필요하다.

```bash
pip install -r ../requirements.txt matplotlib
cd mse_study && mkdir -p results
python test_engine.py            # 따로 작성한 Python 구현과 조사 730건 대조
python tie_check.py              # 배정이 갈린 조사가 동점에 가까운 쌍 때문인지 확인
python theory.py 2               # 이론: 작은 문제의 최적 정책
python experiments.py 0a 2       # 연결: 자원 조합 48개의 연결 확률
python experiments.py 0b 2       # 전환 임계값
python experiments.py 1 2        # 1차 선별 (실험조건 11개)
cp selected_stage2.json results/ && python experiments.py 3 2     # 2차 선별
cp selected_final.json summary/design4.json results/ && python experiments.py 4 2   # 확장 (실험조건 192개)
python experiments.py size 2     # tester가 아는 item의 수
cp summary/confirm_plan.json summary/design5.json results/ && python experiments.py 5 2   # 확인 (새 조건 96개, 비교 10개)
python experiments.py bias 2     # 참 선호도를 고정한 분산과 편향
python score_range.py            # 점수 범위와 MSE의 관계
python review_metric.py          # MSE와 RMSE 중 무엇으로 골라도 결론이 같은지
python diagnose.py               # 초반 과대추정의 추적
python exchange_check.py 2       # 계획을 다듬는 교환 횟수(0, 16, 64, 256)에 따른 MSE
python plan_check.py             # 교환 64번으로 얻는 개선량이 4,096번의 몇 %인지
```

숫자 2는 동시에 실행할 프로세스 수다. 코어 2개에서 전체 실행에 10시간 넘게 걸린다. 실험조건별 결과는 `results/`에 따로 저장되며, 중단한 뒤 같은 명령을 다시 실행하면 끝나지 않은 실험조건부터 이어진다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `engine.cpp` | 조사 한 건을 실행하는 엔진. 자료 생성, 제약 검사, Firth 추정, 배정 규칙, 전환 판정 |
| `btsim.py` | 엔진을 부르는 Python 함수, 실험조건과 정책의 정의, 집합 크기 보정 |
| `runner.py` | 병렬 실행과 저장 |
| `experiments.py` | 모든 실험, 추천 수 사례, 편향 분해의 설계 |
| `theory.py` | T1, T2의 정확한 기대 MSE (`../code/finite_risk.py` 사용) |
| `test_engine.py` | 같은 난수와 동점 규칙으로 `../code/btplan`과 비교 |
| `analyze1.py`, `analyze3.py`, `analyze4.py`, `analyze5.py` | 실험별 요약과 검정 |
| `latex_tables.py`, `figures.py` | 보고서의 표와 그림 |
| `check_report.py` | 보고서 본문에 쓴 수치를 저장된 결과에서 다시 계산해 대조 |
| `tie_check.py`, `score_range.py`, `review_metric.py` | 배정이 갈린 조사의 점검, 점수 범위 보정과 평가 지표의 검토 |
| `refresh_conn.py` | 연결 강도 규칙만 다시 실행 (반올림 오류를 고친 뒤 사용) |
| `diagnose.py`, `timing.py` | 초반 과대추정의 추적, 조사 한 건의 계산 시간 |
| `summary/` | 보고서에 쓴 요약표(CSV, JSON) |

## 난수와 재현

참 선호도, 비교 가능 집합, 잠재 응답, 동점 처리에 쓰는 난수는 (시드, 반복 번호, tester, 쌍)만으로 정해진다. 그래서 같은 반복의 모든 정책은 같은 조사를 만난다. 같은 컴파일러와 CPU에서는 결과가 그대로 재현된다. 다른 CPU에서는 부동소수점 반올림이 달라 동점에 가까운 쌍의 선택이 바뀔 수 있으며, 이때 조사별 값은 달라져도 평균의 차이는 표준오차 안에 있어야 한다.

## 추천 수 사례

`experiments.py case`는 `private/counts.txt`를 읽는다. 100명 중 각 item을 추천한 사람 수를 한 줄에 하나씩 적은 파일이다. 원자료는 저장소에 넣지 않았다.

## 버전 2에서 바뀐 점

- Stage1을 노출 순, 비교 횟수 순, 무작위 순 세 규칙으로 다시 정의했다. 셋 모두 이어지지 않은 item을 먼저 잇는다.
- 노출 제약에 평균보다 1, 2만큼 느슨한 수준을 넣었다.
- tester가 아는 item의 수를 item 수에 대한 비율이 아니라 개수로 정하고, 5개부터 전부까지 바꾸었다.
- 실험조건을 144개에서 192개로 늘리고, 확인 실험에 새 실험조건 96개를 더했다.
- 연결 강도 규칙의 고유값 계산에서 반올림 때문에 개선량이 상한을 넘는 오류를 고쳤다. 버전 1의 결과에는 영향이 거의 없었다.

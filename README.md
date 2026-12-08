# LG AIMERS 7기 | 식음업장 메뉴 수요 예측

메뉴별 지난 28일의 판매량으로 다음 7일의 판매량을 예측합니다. 9개 업장의 193개 업장·메뉴 조합으로 구성된 실제 학습 데이터 102,676행을 분석하고, 요일 베이스라인부터 트리 모델과 시계열 신경망까지 같은 기간에서 비교했습니다. [DACON 예선 과제](https://dacon.io/competitions/official/236559/overview/description)

## 데이터에서 확인한 패턴

| 관측 | 피처와 실험 |
| --- | --- |
| 전체 학습 데이터에서 판매량 0이 52.6%. 학습 구간에서 연회장의 0 비율은 66.0% | 최근 28일의 판매 발생률과 마지막 판매 후 경과일. 판매 여부와 양수 수량을 분리한 CatBoost |
| 주말 메뉴·일자 평균 판매량은 포레스트릿에서 평일의 1.97배, 연회장에서 0.53배 | 요일, 주말, 같은 요일의 최근 4회 판매량. 업장별로 검증 |
| 양수 판매일의 중앙값은 5개, 90백분위는 60개. 판매 상위 10개 메뉴가 전체 수량의 34.9% | 수량의 크기 차이를 고려해 MAE, Tweedie, 로그 수량 예측을 비교 |

업장과 메뉴별 패턴은 2024-05-18까지의 데이터에서 계산했습니다. 판매가 0인 이유를 구분하려면 운영일과 품절 기록이 필요합니다. [EDA 노트북](notebooks/00_eda.ipynb) · [도메인과 피처 설계](docs/domain_notes.md)

## 시계열 검증

2024-05-19부터 2024-06-15까지 겹치지 않는 7일 구간 4개를 평가했습니다. 모델은 첫 구간 직전까지 학습하고, 각 구간마다 직전 28일을 입력으로 사용합니다. Optuna는 그보다 앞선 3주에서 설정을 고릅니다.

예선은 실제 판매가 양수인 행의 SMAPE를 평가하고 업장별 가중치를 사용합니다. 로컬 검증에는 양수 행을 사용합니다. 예선의 업장 가중치는 비공개이며, 로컬 지표는 각 업장의 SMAPE를 동일 가중치로 평균한 값입니다. 담하·미라시아 평균과 전체 관측일 MAE도 같이 기록했습니다. [공식 평가 규칙](https://dacon.io/competitions/official/236559/overview/rules)

| 설정 | 업장 평균 양수 SMAPE ↓ | 담하·미라시아 평균 ↓ | 전체 MAE ↓ |
| --- | ---: | ---: | ---: |
| 같은 요일 최근 4회 평균 | 0.7057 | 0.7815 | 5.280 |
| LightGBM 기본 lag | 0.6701 | 0.7054 | 6.989 |
| LightGBM MAE | 0.8186 | 0.8966 | 4.809 |
| LightGBM Tweedie | 0.5981 | 0.6594 | 5.010 |
| LightGBM Tweedie · 같은 요일 블록 제거 | 0.5962 | 0.6504 | 5.168 |
| CatBoost 로그 수량 회귀 | 0.6935 | 0.7492 | 4.888 |
| CatBoost Hurdle | 0.6033 | 0.6587 | 4.928 |
| LightGBM Tweedie + Optuna | 0.5986 | 0.6526 | 5.157 |
| LSTM | 0.7185 | 0.8192 | 5.130 |
| TCN | 0.7476 | 0.8384 | 5.272 |
| 경량 N-HiTS | 0.7533 | 0.8161 | 5.521 |
| PatchTST 계열 | 0.7455 | 0.8104 | 5.329 |
| iTransformer 계열 | 0.8285 | 0.8665 | 5.103 |
| TimeXer 계열 | 0.7651 | 0.8320 | 5.061 |
| WPMixer 계열 | 0.7651 | 0.8501 | 5.399 |

- LightGBM의 기본 lag에 파생변수를 더하자 양수 SMAPE가 **0.6701 → 0.5981**로 낮아졌습니다. 최근 7일 평균은 전체 Gain의 54.7%를 차지했습니다. 검증 TreeSHAP에서는 판매 간헐성 피처가 기여 절댓값 합의 22.7%를 차지했고, 달력을 뺐을 때 SMAPE가 0.0389 증가했습니다.
- 같은 요일 평균은 기준 모델에서 유효했습니다. LightGBM에서는 해당 블록을 빼도 SMAPE가 비슷했고, week lag와 달력 변수로 일부 신호가 겹칠 가능성이 있습니다.
- CatBoost에서 판매 여부와 수량을 나눠 예측하자 SMAPE가 **0.6935 → 0.6033**으로 낮아졌습니다. Optuna 설정은 담하·미라시아 평균을 낮췄고, 9개 업장 평균은 기본 설정과 비슷했습니다.

신규 신경망 중 PatchTST 계열의 양수 SMAPE가 **0.7455**, TimeXer 계열의 전체 MAE가 **5.061**로 각 지표에서 가장 낮았습니다. 전체 실험에서 가장 낮은 양수 SMAPE는 **0.5962**를 기록한 LightGBM Tweedie 설정입니다. [모델 구조와 비교 해석](docs/modern_forecasters.md)

[전체 실험 결과](reports/backtest.csv) · [피처 중요도](reports/lightgbm_importance.csv) · [블록 제거 실험](reports/lightgbm_ablation.csv) · [업장별 결과](reports/backtest_by_venue.csv)

## 노트북

| 노트북 | 학습 내용 |
| --- | --- |
| [00 · EDA](notebooks/00_eda.ipynb) | 데이터 품질, 업장별 요일 패턴, 간헐적 판매와 수량 분포 |
| [01 · 요일 베이스라인](notebooks/01_seasonal_baseline.ipynb) | 최근 7일 평균, 전주 판매량, 같은 요일 4회 평균 |
| [02 · LightGBM](notebooks/02_lightgbm.ipynb) | 직접 다중 시점 예측, MAE·Tweedie, Gain, 검증 TreeSHAP, 5개 블록 ablation |
| [03 · CatBoost](notebooks/03_catboost.ipynb) | 로그 수량 회귀와 판매 여부·수량 분리 |
| [04 · LightGBM + Optuna](notebooks/04_lightgbm_optuna.ipynb) | 시간 순서로 분리한 8-trial 튜닝 |
| [05 · LSTM](notebooks/05_lstm.ipynb) | 공식 베이스라인 기반의 글로벌 다중 출력 모델 |
| [06 · TCN](notebooks/06_tcn.ipynb) | 인과 팽창 합성곱과 잔차 학습 |
| [07 · 경량 N-HiTS](notebooks/07_nhits.ipynb) | 다중 해상도 풀링, backcast와 계층적 보간 |
| [08 · PatchTST 계열](notebooks/08_patchtst.ipynb) | 7일 패치와 주차 간 self-attention |
| [09 · iTransformer 계열](notebooks/09_itransformer.ipynb) | 판매·관측 마스크·달력 변수 토큰 간 self-attention |
| [10 · TimeXer 계열](notebooks/10_timexer.ipynb) | 주간 판매 패치와 달력 변수의 cross-attention |
| [11 · WPMixer 계열](notebooks/11_wpmixer.ipynb) | 2단계 Haar 분해, 패치 혼합과 역변환 |

## 실행

Python 3.10 또는 3.11 환경에서 의존성을 설치합니다.

```bash
python -m pip install -r requirements.txt
```

`data/`에 대회 학습 파일, 평가 입력과 제출 양식을 둔 뒤 저장소 루트나 `notebooks/`에서 노트북을 위에서부터 실행합니다. 각 모델의 `runs/<노트북 이름>/`에 전체·업장별·예측일별 지표와 70행의 제출 CSV를 생성합니다. [입력 구조와 데이터 출처](data/README.md)

## 참고한 구현

- 데이터 구조, 28일 입력과 LSTM 및 LightGBM 접근. [Rlearnchan/aimers](https://github.com/Rlearnchan/aimers)
- 간헐적 판매 처리, 판매 여부·수량 분리, 경량 N-HiTS 아이디어. [pyuns2o/LGAimers_7th](https://github.com/pyuns2o/LGAimers_7th)
- 예선 LSTM의 28일 입력과 7일 다중 출력 구조. [DACON 공식 베이스라인](https://dacon.io/competitions/official/236559/codeshare)
- 다중 해상도 풀링과 계층적 보간. [N-HiTS 논문](https://arxiv.org/abs/2201.12886)

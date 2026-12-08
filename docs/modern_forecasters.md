# 최근 시계열 모델을 28일 입력에 적용하기

모델의 토큰이나 시간 해상도를 바꾸면 짧은 판매 이력을 읽는 방식이 달라집니다. 논문의 핵심 구조를 공통 PyTorch 학습 흐름에 적용해 7일 예측을 비교했습니다.

| 모델 | 이번 실험의 입력과 구조 | 코드 | 출처 |
| --- | --- | --- | --- |
| PatchTST 계열 | 7일 판매 패치와 관측 마스크를 임베딩하고 주차 간 self-attention을 적용 | [08 PatchTST](../notebooks/08_patchtst.ipynb) | [ICLR 2023](https://openreview.net/forum?id=Jbdc0vTOcol) |
| iTransformer 계열 | 변수별 28일 이력을 토큰으로 만들고 판매량 토큰에서 7일을 예측. 예측 날짜의 달력으로 일별 보정 | [09 iTransformer](../notebooks/09_itransformer.ipynb) | [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html) |
| TimeXer 계열 | 판매 패치의 요약 토큰이 과거와 미래 달력 변수의 토큰을 cross-attention으로 읽음 | [10 TimeXer](../notebooks/10_timexer.ipynb) | [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0113ef4642264adc2e6924a3cbbdf532-Abstract-Conference.html) |
| WPMixer 계열 | Haar 웨이블릿 두 단계로 판매량을 분해하고 성분별 Patch Mixer의 예측을 역변환 | [11 WPMixer](../notebooks/11_wpmixer.ipynb) | [AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/34156) |

## 실험과 결과 해석

- 네 모델 모두 2024-05-18까지 학습하고 2024-05-19부터 2024-06-15까지의 7일 구간 네 개에서 평가했습니다. 기존 신경망과 같은 12 epoch, batch size 256, seed 42로 실행했습니다. 공통 손실은 로그 수량에서 같은 요일 평균에 대한 잔차를 학습하는 Smooth L1입니다.
- iTransformer와 TimeXer에는 예측할 때 확보할 수 있는 요일·주말·연중 주기·고정 공휴일을 제공합니다. 결과에는 달력 입력과 네트워크 구조의 차이가 함께 반영됩니다. 각 메뉴·구간은 자기 이력으로 예측합니다.
- 신규 모델 중 PatchTST는 양수 SMAPE가 가장 낮았고, TimeXer는 전체 관측일 MAE가 가장 낮았습니다. TimeXer의 MAE는 5.061, LSTM의 MAE는 5.130입니다. 전체 모델의 양수 SMAPE는 LightGBM Tweedie의 같은 요일 블록 제거 설정이 0.5962로 가장 낮았습니다. [전체 지표](../reports/backtest.csv) · [업장별 지표](../reports/backtest_by_venue.csv)

## 사전학습 시계열 모델 자료

| 모델 | 특징 | 공식 링크 |
| --- | --- | --- |
| Chronos-2 | 사전학습된 120M 모델로 단변량·다변량·외생변수 기반 zero-shot 예측을 지원 | [Amazon 모델 카드](https://huggingface.co/amazon/chronos-2) |
| TimesFM 3.0 | 과거와 미래 외생변수를 처리하는 다변량 zero-shot 모델. 공개 가중치는 별도의 비상업용 라이선스 적용 | [Google 모델 카드](https://huggingface.co/google/timesfm-3.0-pytorch) |

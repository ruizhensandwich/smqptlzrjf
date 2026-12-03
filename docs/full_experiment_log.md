# 전체 실험·변경 이력 (2026-11-18 ~ 2026-12-03)

7조, 2026 신호 및 시스템 2차 챌린지(딥러닝 음성 잡음 제거). 작성 2026-12-03, 기준 커밋 `c519377`.

## 0. 범위와 출처

- **커밋**: `git log --reverse --stat` 전체 94개(8절).
- **학습 실행**: 로컬 `runs/`의 실행 폴더 20개 전부(`history.csv`, `summary.json`, `config.json`, `guard.json`)와 `results/training_runs.csv` 17줄.
- **채점 기록**: `results/experiments.csv` 154줄(채점 77건 × 입력·출력 두 줄), `results/model_board.md` 18개 모델.
- **리포트**: `results/mix_study/report.md`·`pcs_report.md`·`ratio_report.md`, `results/stage5/report.md`, `results/stage6/report.md`·`l_slot.md`, `results/stage7/mslot.md`·`ratio.md`, `CLAUDE.md` "현재 기록".
- 점수는 모두 PESQ-WB 평균이다. 검증셋 순서는 따로 적지 않으면 **validation / 새 잡음 / 어려운 / 저역 / tau / taulow**.
- 실행 폴더 이름의 시각: 로컬 실행(11-21)은 한국 시간, GPU 장비 실행(11-22 이후)은 UTC다(한국 시간 = +9시간). 커밋 시각은 한국 시간.
- **이 문서에 없는 것**: epoch마다의 전체 곡선은 `runs/<실행>/history.csv`에 있다(여기에는 0 epoch·선택·마지막 줄만 옮겼다). 파일별 점수는 `runs/mix_study/scores*/`와 `results/runs/`에 있다.
- **기록이 약한 항목**(커밋·리포트가 아니라 `CLAUDE.md`나 로컬 메모에만 있음): 팀원 v10·v23 패키지 감사(11-27, 11-29), ZipEnhancer 채점(12-01), 형식 점검 세부값. 해당 줄에 표시했다.

## 1. 날짜별 타임라인

| 날짜 | 한 일 | 결과·결정 |
|---|---|---|
| 11-18 | 저장소 생성 | |
| 11-21 | 학습·채점·제출 하네스, 배포 예제 MaskCNN 재현(CPU 9.8분) | validation 1.692, 배포 가중치와 비트 단위로 같음. 모델 비교표·청취 도구 추가 |
| 11-22 | MP-SENet 이식, 판별기 학습, 동적 재혼합. 배선 확인 2 epoch → 처음부터 학습(L4 11시간) | validation 3.132 / train 3.303. 재혼합 재료 1,296개 점검(6개 제외) |
| 11-22~23 | 말소리 속도 변환 실험 | 3.113, 효과 없음 |
| 11-23 | MP-SENet DNS 공개 가중치 채점, 이어 학습(29 epoch). 새 잡음 검증셋(ESC-50 fold 5) | 공개 3.176 / 새 잡음 3.336, 이어 학습 3.318 / 3.333(새 잡음 이득 0). 조교 답변: 외부 데이터 허용, pretrained는 미확인 |
| 11-24 | ESC-50 fold 1~4 잡음 풀, 처음부터 학습(103 epoch) | validation 3.043(−0.089) / 새 잡음 3.055(+0.228) |
| 11-25 | Zeroth 음성 풀(105명 6,096개), Zeroth 학습(39 epoch에서 중단). **1회차 제출**(mpsenet_esc 100 epoch). 어려운 검증셋. xLSTM-SENet·TF-Locoformer·MossFormerGAN 채점 | Zeroth 효과 안 보임. 1회차 validation 3.023. 조교 답변: pretrained·후처리·외부 데이터 모두 허용 |
| 11-26 | 2차 공지 반영. 형식 점검, 앞뒤 무음 대비책(절대 기준 → 상대 기준, 여유·페이드는 되돌림). 저역 검증셋. 잔향 천장 측정. SEMamba 순수 PyTorch 이식. TF-Locoformer = MERL 공식 가중치 확인 | 1회차 히든 전달. SEMamba 3.085 / 3.233. PCS 적용·검증 결정 |
| 11-26~27 | 3단계 섞기 연구(정렬·음량·87개 조합·결합 방식). 4단계 PCS 검증. 공개 가중치만으로 2회차 후보 | L0.5+F0.2+M0.3 크기 평균 3.407 / 3.537 / 2.558 / 3.220, PCS 0.5 → 3.476 / 3.602 / 2.635 / 3.317. SEMamba 제외. 팀원 v10 패키지 불채택(메모) |
| 11-27 | 5단계 하네스(0 epoch 채점, `select_by`, EMA, 보간 도구). 실험 1(낮은 SNR)·2(ESC-50) | 실험 2 채택 방향(3.505 / 3.654 / 2.663 / 3.350) |
| 11-28 | 대조군 재채점, 실험 3(Zeroth), 실험 4(판별기 없음)·5(공개 판별기) | Zeroth 무이득, 무작위 판별기 무기여, 공개 판별기 소폭 이득 |
| 11-29 | 실험 6(판별기 항 0.2)·7(위상 항 0.1)·8(잔향 30 %). WiSE-FT. TAU 검증셋 도구. 팀원 v23 패키지 감사(메모). **2회차 제출** | 실험 8 EMA 채택(reverb 1.806 → 1.992). 2회차 validation 3.511 |
| 11-30 | TAU 첫 채점. 섞는 비율 재탐색(36개) | tau 3.595 / taulow 2.618. 비율 0.5/0.2/0.3 유지. EQ는 넣되 맨 마지막(결정) |
| 12-01 | 칸 단위 결합 상한. 히든 점수 기록. TF-Locoformer 이어 학습 경로. L4 시운전. ZipEnhancer 채점. VM 디스크 정리. RunPod 이주 | 1회차 히든 2.464, 2회차 3.1501. ZipEnhancer 불채택 |
| 12-02 | 6-A 본학습(15 epoch). 손해 파일 원인 분석. L 자리 채점(E·A·X·Y·Z) | 6-A EMA 단독 3.413 / 3.582. L 자리 = 보간 0.85(결정) |
| 12-03 | MP-SENet babble 실험. 7단계(M 판정, 비율·대역 탐색, 제출 경로 일치). `weights/submission.pt` 교체. 6-B disc·wide | babble 탈락, 비율·대역 변화 없음, 6-B 둘 다 무이득. 현재 가중치 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643 |

## 2. 학습 실행 전체 목록 (실행 폴더 20개)

"한 가지 변경"은 대조 설정 대비 바꾼 것. epoch는 `끝난 epoch / 선택 epoch`. 시간은 분.

| # | 실행 폴더 | 설정 | 한 가지 변경(대조) | epoch | 시간 | 종료 | 판정 |
|---|---|---|---|---|---|---|---|
| 1 | 20261121-175901_baseline_repro | mask_cnn_baseline | 배포 노트북 재현(CPU, seed 42) | 109 / 89 | 9.8 | 조기 종료 | 기준선. 11-25까지 제출 가중치 |
| 2 | 20261122-090054_mpsenet_wiring | mpsenet(2 epoch) | 배선 확인용 | 2 / 2 | 30.3 | 최대 epoch | 확인용(채택 대상 아님, `training_runs.csv`에 없음) |
| 3 | 20261122-004414_mpsenet_remix50 | mpsenet | MP-SENet 처음부터, 재혼합 50 % | 116 / 115 | 657.6 | 수동 중단 | 보관(`mpsenet_remix50.pt`). 새 잡음에서 DNS 계열보다 0.5 낮음 |
| 4 | 20261122-123052_mpsenet_speed | mpsenet_speed | + 속도 변환 0.9~1.1배(#3) | 115 / 111 | 661.0 | 수동 중단 | 탈락: 효과 없음(흔들림 안) |
| 5 | 20261123-070731_mpsenet_dns_ft | mpsenet_pretrained_dns | DNS 공개 가중치에서 시작, lr 1e-4(#3) | 29 / 29 | 165.7 | 조기 종료 | 당시 최고. 5단계에서 대조군으로 재평가: 앙상블에서는 validation만 오름 |
| 6 | 20261124-030714_mpsenet_esc | mpsenet_esc | 재혼합 잡음 절반 ESC-50 fold 1~4(#3) | 103 / 103 | 627.4 | 수동 중단(사용자) | **1회차 제출**(100 epoch 저장본) |
| 7 | 20261124-225346_mpsenet_zeroth | mpsenet_zeroth | 재혼합 말소리 절반 Zeroth(#6) | 39 / 39 | 238.2 | 수동 중단(사용자) | 결론 없음: 39 epoch까지 효과 안 보임 |
| 8 | 20261127-051401_ft_lowsnr | mpsenet_ft_lowsnr | 실험 1: 재혼합 SNR [−10, 15](#5 설정) | 16 / 11 | 118.8 | 조기 종료 | 탈락: 처음 듣는 잡음의 낮은 SNR이 안 오름 |
| 9 | 20261127-071257_ft_esc | mpsenet_ft_esc | 실험 2: 재혼합 잡음 절반 ESC-50(#5 설정) | 22 / 22 | 162.6 | 조기 종료 | 채택 → 이후 실험의 기준 |
| 10 | 20261127-141554_ft_esc_zeroth | mpsenet_ft_esc_zeroth | 실험 3: + Zeroth 말소리, min_delta 0.003(#9) | 40 / 32 | 298.4 | 최대 epoch | 탈락: 이득 없음(babble −0.032) |
| 11 | 20261128-033210_ft_esc_nodisc | mpsenet_ft_esc_nodisc | 실험 4: 판별기 없음(#9) | 32 / 31 | 219.1 | 조기 종료 | 탈락: 실험 2와 같음 |
| 12 | 20261128-082301_ft_esc_pdisc | mpsenet_ft_esc_pdisc | 실험 5: SEMamba 공개 판별기에서 시작(#9) | 32 / 22 | 240.2 | 조기 종료 | 채택 → 실험 6의 기준 |
| 13 | 20261128-153107_ft_esc_pdisc_metric02 | …_metric02 | 실험 6: 판별기 항 0.05 → 0.2(#12) | 34 / 24 | 257.6 | 조기 종료 | 채택(잔향이 없다면 이쪽이 0.004 높음) |
| 14 | 20261128-210107_ft_esc_pdisc_pha01 | …_pha01 | 실험 7: 위상 항 0.3 → 0.1(#12) | 22 / 20 | 167.3 | 조기 종료 | 탈락: 이득 없음 |
| 15 | 20261129-043018_ft_rir | …_metric02_rir | 실험 8: 전체의 30 %에 잔향(#13) | 38 / 28 | 284.8 | 조기 종료 | **채택: M 자리(EMA)**, 2회차·현재 가중치 |
| 16 | 20261202-081818_tfloco_6a | tflocoformer_ft_6a | 6-A: TF-Locoformer 첫 이어 학습, 잔향 20 % | 15 / 7 | 98.5 | 조기 종료 | **채택: L 자리(EMA를 공개와 0.85 보간)** |
| 17 | 20261202-151258_mpsenet_ft_babble | mpsenet_ft_babble | 전체의 18 %에 Zeroth 배경 말소리(#15 EMA에서 시작) | 8 / 0 | 21.8 | 조기 종료 | 탈락: 앙상블에서 reverb 손해(7단계) |
| 18 | 20261203-033416_tfloco_6b_disc | tflocoformer_ft_6b_disc | 6-B: metric 판별기만(6-A EMA에서 시작) | 6 / 3 | 47.3 | **감시 중단**(alpha 4.2 dB 초과 2 epoch) | 탈락: 이득이 흔들림 수준, babble 하락 |
| 19 | 20261203-042816_tfloco_6b_wide | tflocoformer_ft_6b_wide | 6-B: wide 잡음 30 %만 | 0 | 1.8 | 실패(CUDA 메모리 부족) | 무효: 앞 실행의 남은 프로세스가 GPU 점유 → 감시 도구 수정 |
| 20 | 20261203-052015_tfloco_6b_wide | tflocoformer_ft_6b_wide | 위와 같음(재실행) | 5 / 0 | 38.0 | 조기 종료 | 탈락: 전 묶음이 0 epoch 이하 |

참고: `training_runs.csv`는 #18의 종료 사유를 `max_epochs`로 적고 있다(감시로 멈춘 뒤 마무리하려고 `max_epochs`를 6으로 고쳐 닫았기 때문). 실제 사유는 `guard.json`의 alpha 조건이다. #17은 `training_runs.csv`에 줄이 없다(Pod에서 돌린 뒤 history·summary만 가져옴).

### 2.1 공통 설정

| 묶음 | 실행 | 주요 설정 |
|---|---|---|
| MaskCNN | #1 | 손실 log_mag_l1, lr 1e-3, 배치 16, patience 20, min_delta 0.001 |
| MP-SENet 처음부터 | #3, 4, 6, 7 | 2.26M, 손실 mpsenet + metric 판별기, AdamW lr 5e-4(지수 감쇠 0.99), 배치 4, 구간 2초, 재혼합 50 %(SNR −5~20), patience 25, min_delta 0.01, 선택 = validation |
| MP-SENet 이어 학습(5단계) | #5, 8~15 | 시작 `weights/pretrained/mpsenet_dns.pt`, lr 1e-4, 최대 40 epoch, patience 10, min_delta 0.01(#10만 0.003). #8부터 선택 = 새 잡음 + hard:newlow, EMA 0.999, 0 epoch 채점 |
| MP-SENet babble | #17 | 시작 실험 8 EMA, lr 5e-5, 최대 30, patience 8, min_delta 0.003, 재혼합 60 %(train 35 / ESC-50 35 / babble 30 %, babble SNR 5~15), 잔향 30 % |
| TF-Locoformer(6단계) | #16, 18~20 | 14.97M 전부 학습, 손실 tflocoformer(압축 크기 0.9 / 위상 0.3 / 압축 복소 0.2 / 파형 L1 0.2), AdamW, 코사인, 배치 2 × 누적 2, 기울기 제한 5, EMA 0.999, 선택 = 새 잡음 + hard:newlow, `guard_run.py`. 6-A: lr 5e-5, 30 epoch 기준, patience 8, min_delta 0.01. 6-B: lr 2e-5, 12 epoch 기준, patience 5, min_delta 0.003 |

## 3. 학습 실행별 점수 변화 (`history.csv`)

### 3.1 11-25 이전 (선택 = validation)

| 실행 | 첫 epoch val | 선택 epoch val / 새 잡음 | 마지막 val | 16비트 재채점(val / train / 새 잡음) |
|---|---|---|---|---|
| baseline_repro | 1.467 | ep89 1.692 | 1.691 | 1.692 / 1.878 / 1.543 |
| mpsenet_wiring | 1.661 | ep2 1.689 | 1.689 | - |
| mpsenet_remix50 | 1.880 | ep115 3.132 | 3.097 | 3.132 / 3.303 / 2.827 |
| mpsenet_speed | 1.890 | ep111 3.113 | 3.099 | 3.113 / 3.284 / 2.888 |
| mpsenet_dns_ft | 3.157 | ep29 3.318 | 3.318 | 3.318 / 3.457 / 3.333 |
| mpsenet_esc | 1.913 / 1.832 | ep103 3.043 / 3.055 | 3.043 | 3.043 / 3.212 / 3.055 (ep75 2.969 / 3.126 / 2.998, ep100 3.023 / 3.197 / 3.052) |
| mpsenet_zeroth | 1.847 / 1.756 | ep39 2.824 / 2.826 | 2.824 | 2.824 / 2.922 / 2.826 |

### 3.2 5단계: MP-SENet 이어 학습 (0 epoch = 공개 가중치: val 3.176 / 새 잡음 3.336 / newlow 2.502 / 선택 점수 2.919)

값은 val / 새 잡음 / newlow / 선택 점수. EMA 줄은 EMA 선택 점수가 최고인 epoch.

| 실험 | raw 선택 | EMA 최고 | 마지막 epoch(raw) |
|---|---|---|---|
| 1 lowsnr | ep11 3.269 / 3.389 / 2.500 / 2.944 | ep3 3.276 / 3.434 / 2.544 / 2.989 | ep16 3.269 / 3.300 / 2.402 / 2.851 |
| 2 esc | ep22 3.308 / 3.471 / 2.608 / 3.040 | ep22 3.293 / 3.455 / 2.600 / 3.027 | 같음(ep22) |
| 3 esc_zeroth | ep32 3.307 / 3.467 / 2.617 / 3.042 | ep33 3.304 / 3.464 / 2.609 / 3.037 | ep40 3.306 / 3.461 / 2.612 / 3.036 |
| 4 nodisc | ep31 3.315 / 3.477 / 2.599 / 3.038 | ep32 3.312 / 3.465 / 2.601 / 3.033 | ep32 3.293 / 3.444 / 2.590 / 3.017 |
| 5 pdisc | ep22 3.333 / 3.493 / 2.637 / 3.065 | ep32 3.335 / 3.491 / 2.633 / 3.062 | ep32 3.333 / 3.476 / 2.616 / 3.046 |
| 6 metric02 | ep24 3.345 / 3.502 / 2.666 / 3.084 | ep33 3.346 / 3.509 / 2.663 / 3.086 | ep34 3.333 / 3.493 / 2.650 / 3.072 |
| 7 pha01 | ep20 3.326 / 3.491 / 2.625 / 3.058 | ep21 3.334 / 3.487 / 2.627 / 3.057 | ep22 3.322 / 3.477 / 2.630 / 3.054 |
| 8 rir | ep28 3.333 / 3.477 / 2.623 / 3.050 | ep38 3.329 / 3.470 / 2.623 / 3.046 | ep38 3.307 / 3.450 / 2.592 / 3.021 |

### 3.3 6단계와 babble (기록 묶음 포함)

값은 val / 새 잡음 / newlow / tau / taulow / babble / reverb / 선택 점수. "-"는 그 실행에서 재지 않은 묶음.

| 실행 | 줄 | 점수 | alpha_db |
|---|---|---|---|
| 6-A | 0 epoch(공개) | 3.297 / 3.423 / 2.702 / 3.364 / - / 3.156 / - / 3.063 | - |
| | raw ep7(선택) | 3.403 / 3.564 / 2.784 / 3.444 / - / 3.171 / - / 3.174 | 3.31 |
| | EMA ep7 | 3.413 / 3.582 / 2.801 / 3.454 / - / 3.247 / - / 3.192 | |
| | raw ep15(마지막) | 3.404 / 3.544 / 2.775 / 3.396 / - / 3.115 / - / 3.160 | 4.06 |
| babble | 0 epoch(실험 8 EMA, 선택) | 3.329 / 3.470 / 2.623 / 3.352 / 2.347 / 2.844 / 2.422 / 3.046 | |
| | EMA ep1(EMA 선택 최고) | 3.326 / 3.471 / 2.618 / 3.348 / 2.344 / 2.874 / 2.408 / 3.044 | |
| | raw ep8(마지막) | 3.300 / 3.458 / 2.597 / 3.337 / 2.335 / 3.020 / 2.363 / 3.028 | |
| 6-B disc | 0 epoch(6-A EMA) | 3.413 / 3.582 / 2.801 / 3.454 / 2.485 / 3.247 / 2.240 / 3.192 | - |
| | raw ep3(선택) | 3.433 / 3.600 / 2.812 / 3.468 / 2.508 / 3.181 / 2.260 / 3.206 | 3.86 |
| | EMA ep5 | 3.422 / 3.586 / 2.810 / 3.443 / 2.499 / 3.204 / 2.285 / 3.198 | |
| | raw ep6(마지막) | 3.411 / 3.573 / 2.808 / 3.418 / 2.494 / 3.204 / 2.269 / 3.191 | 4.34 |
| 6-B wide(재실행) | 0 epoch(선택) | 3.413 / 3.582 / 2.801 / 3.454 / 2.485 / 3.247 / 2.240 / 3.192 | - |
| | EMA ep1 | 3.411 / 3.579 / 2.800 / 3.441 / 2.482 / 3.243 / 2.248 / 3.189 | |
| | raw ep5(마지막) | 3.420 / 3.577 / 2.797 / 3.435 / 2.481 / 3.196 / 2.240 / 3.187 | 3.66 |

`CLAUDE.md`의 babble 4 epoch raw(babble 3.046)·8 epoch EMA(3.022), 6-B disc EMA 6 epoch 값은 같은 `history.csv`의 다른 줄이다.

## 4. 학습 없는 실험(채점·분석), 날짜순

### 4.1 11-25 이전

| 날짜 | 실험 | 결과 | 판정 |
|---|---|---|---|
| 11-22 | 재혼합 재료 점검(`check_mixing.py`) | 1,296개 지연 0·SNR 오차 0.002 dB 이내, 6개 제외 | 재혼합 사용 |
| 11-23 | MP-SENet DNS 공개 가중치 그대로 | 3.176 / 새 잡음 3.336 / train 2.980 | 이후 M의 시작 가중치 |
| 11-23 | 새 잡음 검증셋 첫 채점(5개 모델) | baseline 1.543, remix50 2.827, speed 2.888, DNS 3.336, DNS 이어 학습 3.332 | 과제 데이터만 학습한 모델은 새 잡음에서 0.5 낮음 |
| 11-25 | 팀원 xLSTM-SENet(57 epoch) | 2.849 / 새 잡음 2.586, mpsenet_esc와 평균하면 새 잡음 −0.06~−0.08 | 불채택 |
| 11-25 | 어려운 검증셋 첫 채점(6개 모델) | round1 1.959, DNS 공개 2.308, DNS 이어 학습 2.322, 잔향은 모두 1.6 근처 | DNS 계열로 전환 |
| 11-25~26 | TF-Locoformer(MERL DNS 가중치) 그대로 | 3.297 / 3.424 / 어려운 2.463 / 저역 3.131 / train 3.083 | L 멤버 |
| 11-25~26 | MossFormerGAN 그대로 | 3.135 / 3.273 / 2.314(reverb 1.79) / 저역 2.932 | F 멤버 |
| 11-26 | 파형 평균 섞기 첫 시도(음량 보정 전) | 0.6/0.2/0.2 = 3.435 / 3.545 / 2.534 | 3단계에서 다시 측정 |

### 4.2 11-26 이후

| 날짜 | 실험 | 설정 | 결과(validation / 새 잡음 / 어려운 / 저역) | 판정·사유 |
|---|---|---|---|---|
| 11-26 | 형식 점검 | 음량·직류·길이·앞뒤 무음 | 음량·직류·길이 영향 없음. 앞뒤 무음 1초: MP-SENet −0.54, TF-Locoformer −0.34, MossFormerGAN −0.09 | 대비책 필요 |
| 11-26 | 무음 대비책 ① 절대 기준 −55 dBFS | 앞뒤 0.1초 이상 조용하면 0으로 | 무음은 회복, 30 dB 작게 녹음한 파일 −0.15~−0.18 | 교체 |
| 11-26 | 무음 대비책 ② 상대 기준(90 % 지점 − 40 dB) | | 30 dB 작은 파일 +0.04~+0.06, 과제 파일 1,460개 중 0개 발동 | **채택** |
| 11-26 | 무음 대비책 ③ 여유 40 ms + 페이드 10 ms | | 여유 −0.07~−0.39, 페이드 −0.02 | 되돌림 |
| 11-26 | 저역 검증셋 | 3묶음 492개 | TF-Locoformer 3.131, DNS 이어 학습 2.975, round1 2.670, 섞기 3.207 | 저역 잡음 자체는 약점 아님, 낮은 SNR이 약점 |
| 11-26 | 잔향 천장 측정(모델 없이) | 잔향만 있는 말소리 대 마른 clean | 1.687, 지연 0 | 검증셋 유지. 낮은 점수는 잔향 제거 능력 몫 |
| 11-26 | TF-Locoformer 가중치 대조 | MERL 공식 파일과 비교 | 텐서 174개 비트 단위 동일 | 출처 확정 |
| 11-26 | SEMamba(순수 PyTorch Mamba) 그대로 | VCTK-Demand + DNS-2020 가중치 | 3.085 / 3.233 / 2.241 / 2.791 | 3단계에서 제외 |
| 11-26~27 | 3단계 정렬 진단 | 4종 검증셋 1,476개 | 네 모델 모두 지연 0·극성 같음 | 보정 불필요 |
| 11-26~27 | 3단계 음량 진단 | TF-Locoformer 출력 | 약 3.5 dB 작음. 파일별 배율로 SNR 9.12 → 20.66 dB, PESQ 변화 없음 | `level="proj"` 채택 |
| 11-26~27 | 3단계 조합 87개(파형 평균) | L·M·F·S, 0.1 단위 | L0.5+F0.2+M0.3 3.394 / 3.528 / 2.537 / 3.199 | 주력 조합 |
| 11-27 | 3단계 결합 방식 | 크기 평균 + L 위상 | 3.407 / 3.537 / 2.558 / 3.220(+0.009~+0.021) | **채택** |
| 11-27 | SEMamba 추가 여부 | F+L+M에 S | +0.000 / +0.003 / −0.002 / −0.016, 잔향 164개 중 42개 출력 꺼짐 | **제외** |
| 11-27 | 4단계 PCS(56개 설정) | 강도 0.25~1.0, 위치·음량 처리 | 0.5: 3.476 / 3.602 / 2.635 / 3.317, SNR 20.31 → 13.54 dB | **PCS 0.5 채택** |
| 11-27 | 팀원 v10 패키지 감사(메모) | 신경망 4개 앙상블 + recovery | 어려운 조건·새 잡음 낮은 SNR에서 이득 없음 | 불채택 |
| 11-27~29 | 5단계 M 자리 채점 | 실험 1~8을 앙상블 + PCS 0.5에 넣음 | 5절 표 | 실험 8 EMA |
| 11-29 | WiSE-FT(실험 6·8 × 0.25 / 0.5 / 0.75) | 공개와 보간 | 앙상블에서 공개 쪽으로 갈수록 하락(−0.005~−0.012) | 탈락 |
| 11-29 | 팀원 v23 패키지 감사(메모, `runs/v23_audit/`) | 22대역 고정 EQ 포함 | 우리 실험 6 EMA 앙상블보다 PESQ +0.37~+0.66, 대부분 EQ 몫, SNR 1.8 dB | EQ는 넣되 맨 마지막(11-30 결정), 3회차 제외 |
| 11-29~30 | TAU 검증셋 첫 채점 | tau·taulow 각 164개 | 2회차 후보 3.595 / 2.618, 공개 앙상블 3.562 / 2.577 | 이어 학습 이득이 ESC-50 밖에서도 남음 |
| 11-30 | 비율 재탐색(36개 조합, 6종) | M = 실험 8 EMA | 최고 0.4/0.2/0.4 = +0.004 / +0.003 / +0.016 / +0.001 / 0.000 / +0.002 | 0.5/0.2/0.3 유지(면이 평평) |
| 12-01 | 칸 단위 softmax 결합 상한 | clean을 본 상한 | 3.838 / 3.956 / 3.294 / 3.708 / tau 3.899 / taulow 3.063 | 구상 단계(후처리, 마지막에) |
| 12-01 | 6-A 시운전(L4) | 0 epoch 대조, 메모리·시간 | 3.2971 / 3.4235 통과, 2초·배치 2 → 15.45 GB, step당 1.4초 | 본학습 가능 |
| 12-01 | ZipEnhancer 제로샷(메모) | 공식 파이프라인 | 3.080 / 3.256 / 2.277 / 2.875 / tau 3.155 / taulow 2.212 | 불채택 |
| 12-01 | RunPod 이주 확인 | RTX 4090 | 0 epoch 값 재현, step당 0.4초 | 이주 |
| 12-02 | 6-A 손해 파일 분석 | tooth_brushing 1개 −1.02 | 120 Hz 아래 충격음 통과, 저역만 바꾸면 3.847 | 일반적 약점 아님 |
| 12-02 | 6-A L 자리 채점 | E·A·X·Y·Z, 위상 진단, 팀원 후처리 호환 | 5절 표 | **보간 0.85** |
| 12-03 | 7단계 M 판정 | babble 후보 3개 | babble +0.031~+0.045, reverb −0.011~−0.023(구간 0 아래) | 실험 8 EMA 유지 |
| 12-03 | 7단계 비율·대역 탐색 | 전역 36개 + 3대역 64개, 화자 기준 OOF | 최고가 기준 그 자체, OOF −0.001 | 0.5/0.2/0.3, 대역별 비율 없음 |
| 12-03 | 제출 경로 일치 | `se.inference.enhance` 대 채점 경로 | 16비트 최대 1단계 차, PESQ 넷째 자리까지 같음 | 통과 |

## 5. 앙상블 기준 점수 변화

앙상블 = L 0.5 + F 0.2 + M 0.3, 크기 평균 + L 위상 + PCS 0.5. 한 자리만 바꾼 값.

### 5.1 M 자리 (L = 공개 TF-Locoformer; validation / 새 잡음 / 어려운 / 저역)

| M 자리 | 점수 | 공개 대비 | 판정 |
|---|---|---|---|
| MP-SENet DNS 공개 | 3.476 / 3.602 / 2.635 / 3.317 | 기준 | 11-27 후보 |
| 대조군 `mpsenet_dns_ft` | 3.511 / 3.612 / 2.630 / 3.326 | validation만 +0.035 | 탈락 |
| 실험 1 lowsnr | 3.504 / 3.637 / 2.652 / 3.332 | | 탈락 |
| 실험 2 esc | 3.505 / 3.654 / 2.663 / 3.350 | +0.029 / +0.052 / +0.027 / +0.034 | 채택 |
| 실험 3 esc_zeroth | 3.504 / 3.647 / 2.655 / 3.347 | | 탈락 |
| 실험 4 nodisc EMA | 3.506 / 3.655 / 2.658 / 3.353 | | 탈락 |
| 실험 5 pdisc EMA | 3.511 / 3.660 / 2.665 / 3.360 | +0.035 / +0.058 / +0.030 / +0.044 | 채택 |
| 실험 6 metric02 EMA | 3.515 / 3.663 / 2.671 / 3.366 | +0.040 / +0.061 / +0.036 / +0.049 | 채택 |
| 실험 7 pha01 EMA | 3.510 / 3.660 / 2.664 / 3.359 | | 탈락 |
| **실험 8 rir EMA** | **3.511 / 3.659 / 2.708 / 3.362**(reverb 1.992) | +0.035 / +0.056 / +0.073 / +0.046 | **최종 M** |

### 5.2 L 자리 (M = 실험 8 EMA; 6종)

| L 자리 | 점수 | reverb / babble | 판정 |
|---|---|---|---|
| 공개(2회차) | 3.511 / 3.659 / 2.708 / 3.362 / 3.595 / 2.618 | 1.992 / 3.306 | 이전 |
| E: 6-A EMA | 3.531 / 3.676 / 2.836 / 3.376 / 3.594 / 2.636 | 2.474 / 3.292 | tau −0.001, babble −0.014 |
| X: 보간 0.5 | 3.537 / 3.688 / 2.751 / 3.393 / 3.618 / 2.643 | 2.075 / 3.335 | 잔향 이득이 작음 |
| Y: 보간 0.7 | 3.537 / 3.687 / 2.791 / 3.393 / 3.613 / 2.646 | 2.236 / - | |
| **Z: 보간 0.85** | **3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643** | 2.386 / 3.312 | **최종 L(사용자 결정 12-02)** |
| A: 6-A raw | 모든 곳에서 EMA 이하 | | 탈락 |

## 6. 제출 가중치와 히든 점수

| 시점 | `weights/submission.pt` | validation | 새 잡음 | 어려운 | 저역 | tau | taulow | train | 히든 |
|---|---|---|---|---|---|---|---|---|---|
| ~11-25 | MaskCNN 재현 | 1.692 | 1.543 | - | - | - | - | 1.878 | - |
| 1회차(11-25, `submission-1` `b922a40`) | mpsenet_esc 100 epoch | 3.023 | 3.052 | 1.959 | 2.670 | - | - | 3.197 | **2.464**(테스트셋 수정 전 3.12) |
| 11-27 후보(미제출) | 공개 가중치 앙상블 + PCS 0.5 | 3.476 | 3.602 | 2.635 | 3.317 | 3.562 | 2.577 | 3.225 | - |
| 2회차(11-29, `submission-2` `f4c8621`) | + M = 실험 8 EMA | 3.511 | 3.659 | 2.708 | 3.362 | 3.595 | 2.618 | 3.472 | **3.1501** |
| 현재(12-03 교체, 미제출) | + L = 보간 0.85 | 3.536 | 3.683 | 2.822 | 3.387 | 3.605 | 2.643 | 3.579 | - |

## 7. 채점 기록 요약

`results/experiments.csv`의 채점 77건(날짜별): 11-21 5건(예제·기준선), 11-22 5건, 11-23 9건(DNS 가중치, 새 잡음 5개 모델), 11-24 3건, 11-25 22건(Zeroth, 75·100 epoch, 어려운 6개 모델, TF-Locoformer, MossFormerGAN), 11-26 11건(SEMamba, 저역, 공개 앙상블), 11-29 4건(tau·taulow), 11-30 5건(2회차 가중치), 12-02 4건(6-A), 12-03 9건(mix_r3, 6-B disc, 6-B wide). 5단계·섞기·PCS·비율·L 자리·7단계의 점수는 `experiments.csv`가 아니라 `runs/mix_study/scores*/`와 각 리포트에 있다.

모델 비교표(`results/model_board.md`, validation 164개, 16비트 출력):

| # | 태그 | Val PESQ | 새 잡음 | Val SNR | 0 dB | 15 dB | Train PESQ | 학습(epoch/선택) | 날짜 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline_repro | 1.692 | 1.543 | 13.06 | 1.297 | 1.957 | 1.878 | 109 / 89 | 11-21 |
| 2 | mpsenet_remix50 | 3.132 | 2.827 | 18.40 | 2.369 | 3.503 | 3.303 | 116 / 115 | 11-22 |
| 3 | mpsenet_speed | 3.113 | 2.888 | 18.15 | 2.365 | 3.506 | 3.284 | 115 / 111 | 11-22 |
| 4 | mpsenet_dns_ft | 3.318 | 3.333 | 19.82 | 2.677 | 3.673 | 3.457 | 29 / 29 | 11-23 |
| 5 | mpsenet_dns_pretrained | 3.176 | 3.336 | 18.25 | 2.498 | 3.531 | 2.980 | - | 11-23 |
| 6 | mpsenet_esc | 3.043 | 3.055 | 17.99 | 2.263 | 3.430 | 3.212 | 103 / 103 | 11-24 |
| 7 | mpsenet_zeroth | 2.824 | 2.826 | 17.03 | 2.038 | 3.220 | 2.922 | 39 / 39 | 11-25 |
| 8 | mpsenet_esc_ep75 | 2.969 | 2.998 | 17.85 | 2.191 | 3.360 | 3.126 | 103 / 75 | 11-25 |
| 9 | mpsenet_esc_ep100 | 3.022 | 3.052 | 18.01 | 2.234 | 3.407 | 3.197 | 103 / 100 | 11-25 |
| 10 | mossformergan_pretrained | 3.135 | 3.273 | 18.94 | 2.428 | 3.475 | 2.946 | - | 11-25 |
| 11 | tflocoformer_dns_v8 | 3.297 | 3.424 | 9.12 | 2.671 | 3.611 | 3.083 | - | 11-25 |
| 12 | semamba_vd | 3.085 | 3.233 | 17.51 | 2.454 | 3.385 | 2.966 | - | 11-26 |
| 13 | mix_lfm_mag_pcs05 | 3.476 | 3.602 | 13.54 | 2.838 | 3.794 | 3.225 | - | 11-26 |
| 14 | mix_lfm_mag_pcs05_ft_rir | 3.511 | 3.659 | 13.46 | 2.901 | 3.812 | 3.472 | - | 11-30 |
| 15 | tfloco_6a | 3.403 | 3.564 | 8.79 | 2.756 | 3.710 | 3.490 | 15 / 7 | 12-02 |
| 16 | tfloco_6a_ema | 3.413 | - | 8.67 | 2.747 | 3.717 | - | 15 / 7 | 12-02 |
| 17 | mix_r3 | 3.536 | 3.683 | 13.82 | 2.923 | 3.836 | 3.579 | - | 12-03 |
| 18 | tfloco_6b_disc | 3.433 | 3.600 | 7.76 | 2.809 | 3.741 | 3.517 | 6 / 3 | 12-03 |

비교표에 없는 것: 5단계 실험 1~8의 멤버 단독 줄, babble 실행, 6-B wide(0 epoch가 선택되어 6-A EMA와 같은 가중치).

## 8. 커밋 이력 전체 (94개, 오래된 순)

| # | 날짜·시간 | 해시 | 변경 규모 | 작업 내용(커밋 메시지) |
|---|---|---|---|---|
| 1 | 2026-11-18 20:44 | `2870c4e` | 1개 파일, +1 / −0 | Initial commit |
| 2 | 2026-11-21 17:59 | `4fa1e9d` | 38개 파일, +2812 / −1 | Harness for the 2nd challenge: MaskCNN baseline, train/evaluate/denoise, submission tools |
| 3 | 2026-11-21 17:59 | `aede8a3` | 1개 파일, +5 / −3 | pre-push hook: skip Python shortcuts that do not run (Windows Store python3) |
| 4 | 2026-11-21 18:04 | `8783822` | 1개 파일, +1 / −1 | CLAUDE.md: drop the cloud project id (personal detail, not needed in a public repo) |
| 5 | 2026-11-21 18:10 | `59ad3e0` | 4개 파일, +8 / −0 | Baseline reproduced with train.py: identical to the course example, now the submission weights |
| 6 | 2026-11-21 18:20 | `2c6a7d1` | 9개 파일, +399 / −18 | Model board: every evaluated model side by side, with strengths and weaknesses |
| 7 | 2026-11-21 18:35 | `4953d02` | 7개 파일, +286 / −4 | Listening tool: spectrograms, PESQ/SNR and WAVs of models side by side |
| 8 | 2026-11-22 09:31 | `06d3e84` | 20개 파일, +2492 / −56 | MP-SENet: model, metric-discriminator training and dynamic remixing |
| 9 | 2026-11-22 09:52 | `d76210b` | 1개 파일, +4 / −0 | train.py: TF32 and cuDNN autotune on GPU |
| 10 | 2026-11-22 20:59 | `56b8d5e` | 5개 파일, +16 / −5 | MP-SENet trained from scratch: validation PESQ 3.132 (train 3.303), baseline 1.692 |
| 11 | 2026-11-22 21:10 | `c2aa2b1` | 2개 파일, +117 / −0 | Keep the MP-SENet weights (validation PESQ 3.132) and their training curve |
| 12 | 2026-11-22 21:15 | `ee2c5a7` | 6개 파일, +99 / −27 | Speed perturbation of the speech in remixed items; config mpsenet_aug |
| 13 | 2026-11-22 21:18 | `f871865` | 1개 파일, +3 / −2 | train.py: no nested quotes in an f-string (Python 3.10 on the GPU VM) |
| 14 | 2026-11-22 21:30 | `d37f750` | 1개 파일, +18 / −0 | configs/mpsenet_speed.json: speed perturbation only (remix stays 0.5), one change per run |
| 15 | 2026-11-23 08:37 | `7b254fa` | 6개 파일, +125 / −1 | MP-SENet with speed perturbation: validation 3.113 / train 3.284, no gain over 3.132 / 3.303 |
| 16 | 2026-11-23 11:52 | `a1057a9` | 2개 파일, +19 / −1 | CLAUDE.md: MP-SENet results, agreed stop conditions and working rules; ignore the local handoff note |
| 17 | 2026-11-23 14:20 | `eae6b7f` | 1개 파일, +2 / −0 | CLAUDE.md: external data allowed for training; validation shares every noise recording with train |
| 18 | 2026-11-23 14:43 | `6c63469` | 1개 파일, +1 / −1 | CLAUDE.md: public pretrained weights allowed as a training start point |
| 19 | 2026-11-23 15:19 | `f5cc710` | 10개 파일, +116 / −10 | MP-SENet: load the authors' published DNS checkpoint (source_axes), init_weights for fine-tuning |
| 20 | 2026-11-23 16:07 | `1e5794c` | 1개 파일, +1 / −1 | train.py: init_weights path from HERE (ROOT is not defined in this file) |
| 21 | 2026-11-23 17:21 | `17df12d` | 3개 파일, +12 / −5 | MP-SENet authors' DNS checkpoint as published: validation 3.176 / train 2.980 without any course data |
| 22 | 2026-11-23 22:03 | `37c0ca4` | 7개 파일, +51 / −6 | Fine-tuned DNS checkpoint: validation 3.318 / train 3.457 (29 epochs, early stopping) |
| 23 | 2026-11-23 22:20 | `79b90e4` | 1개 파일, +1 / −1 | CLAUDE.md: the TA's answer covers external data only; pretrained weights wait for confirmation before any submission |
| 24 | 2026-11-23 22:21 | `02ef259` | 1개 파일, +2 / −1 | CLAUDE.md: the TA allowed external data only; pretrained weights stay out of submissions until confirmed |
| 25 | 2026-11-23 23:11 | `4ea5144` | 5개 파일, +287 / −11 | newnoise split: validation speech with ESC-50 fold 5 noise, scored by evaluate.py, shown on the model board |
| 26 | 2026-11-23 23:57 | `a6711b8` | 5개 파일, +37 / −15 | newnoise scores of all five models: course-only MP-SENet 2.83, DNS checkpoint 3.34 with or without fine-tuning |
| 27 | 2026-11-24 11:52 | `514834f` | 8개 파일, +266 / −6 | External noise pool (ESC-50 folds 1-4) for remixing; newnoise PESQ logged every epoch |
| 28 | 2026-11-24 12:02 | `466d687` | 2개 파일, +19 / −7 | External noise pool: drop clips that share a source recording with fold 5, and clips below -60 dB |
| 29 | 2026-11-24 13:44 | `c26f09c` | 1개 파일, +1 / −0 | CLAUDE.md: big decisions are the user's; show the issue and one or two alternatives first |
| 30 | 2026-11-24 22:43 | `9fdeaa2` | 7개 파일, +120 / −0 | MP-SENet with ESC-50 noise in the remix: newnoise 3.055 (+0.23), validation 3.043 (-0.09) against mpsenet_remix50 |
| 31 | 2026-11-25 01:21 | `2f8900e` | 1개 파일, +37 / −0 | tools/fetch_resumable.sh: resume a large download until size and gzip check pass, fail loudly otherwise |
| 32 | 2026-11-25 02:31 | `1225956` | 1개 파일, +47 / −0 | tools/fetch_segments.sh: parallel byte ranges for servers that are slow per connection, verified like fetch_resumable.sh |
| 33 | 2026-11-25 07:37 | `f5c2e58` | 5개 파일, +290 / −3 | External speech pool: Zeroth-Korean clips of speakers without background noise as clean targets (data.external_speech) |
| 34 | 2026-11-25 07:42 | `bc1d8cf` | 2개 파일, +6 / −0 | README, CLAUDE.md: Zeroth-Korean speech pool (105 speakers, 6,096 clips; 10 noisy speakers left out) |
| 35 | 2026-11-25 07:50 | `b353cc7` | 1개 파일, +19 / −0 | configs/mpsenet_zeroth.json: mpsenet_esc with Zeroth-Korean speech in half of the remixed items |
| 36 | 2026-11-25 07:53 | `fc05122` | 2개 파일, +16 / −2 | External speech: never scale a clip past full scale; the SNR follows the level actually used |
| 37 | 2026-11-25 12:11 | `967d461` | 8개 파일, +60 / −1 | MP-SENet with Zeroth-Korean speech in the remix, stopped at epoch 39: validation 2.824, newnoise 2.826; same as mpsenet_esc at that point |
| 38 | 2026-11-25 13:19 | `d307495` | 35개 파일, +5007 / −11 | Round 1 prepared: mpsenet_esc at epoch 75 as submission weights (validation 2.969, train 3.126, newnoise 2.998) |
| 39 | 2026-11-25 13:45 | `b922a40` | 16개 파일, +1514 / −1502 | Round 1 weights: mpsenet_esc at epoch 100 (validation 3.023, train 3.197, newnoise 3.052); train.py keeps every epoch's weights |
| 40 | 2026-11-25 14:00 | `baa4048` | 1개 파일, +1 / −1 | tools/check_submission.py: accept a Windows interpreter path as --python (shlex.split dropped its backslashes) |
| 41 | 2026-11-25 15:08 | `7b61038` | 2개 파일, +3 / −3 | Round 1 submitted on Learn Us (2026-11-25) |
| 42 | 2026-11-25 21:43 | `5d6da3d` | 4개 파일, +40 / −6 | Pretrained weights, post-processing and outside data allowed (TA, 2026-11-25) |
| 43 | 2026-11-25 21:52 | `c6bae39` | 1개 파일, +1 / −1 | CLAUDE.md: drop the rule against 1st-challenge techniques (any means allowed); post-processing method to be chosen later |
| 44 | 2026-11-25 23:00 | `aeb64c0` | 5개 파일, +235 / −1 | Hard validation split (low SNR, unseen noise at low SNR, babble, reverb): DNS-based models lead round 1 by 0.29-0.65 except under reverb |
| 45 | 2026-11-26 00:57 | `0a394e3` | 1개 파일, +2 / −2 | CLAUDE.md: the hidden test set's speakers and noise are not announced (only 'harder than the first challenge'); validation and the hard split are both main measures |
| 46 | 2026-11-26 03:02 | `df7ff41` | 16개 파일, +2847 / −1 | MossFormerGAN_SE_16K (ClearerVoice, Apache-2.0) ported and scored: validation 3.135, newnoise 3.273, hard 2.314 (reverb 1.79, best of all); tools/format_check.py |
| 47 | 2026-11-26 03:04 | `ea50f53` | 1개 파일, +9 / −0 | CLAUDE.md: MossFormerGAN, model mixes and format check results |
| 48 | 2026-11-26 10:07 | `e763b71` | 9개 파일, +346 / −128 | Harness follows the 2nd challenge notice (2026-11-26) |
| 49 | 2026-11-26 10:26 | `8ecfcd2` | 1개 파일, +3 / −1 | CLAUDE.md: round-1 hidden score was 3.12 before the TA made the test set harder, about 2.4 after |
| 50 | 2026-11-26 11:12 | `fbea52e` | 2개 파일, +92 / −2 | Quiet-edge guard: leading/trailing runs (>= 0.1 s) of frames below -55 dBFS are not enhanced and written as zeros; no course file triggers it |
| 51 | 2026-11-26 11:14 | `20433d2` | 1개 파일, +2 / −1 | CLAUDE.md: quiet-edge guard added |
| 52 | 2026-11-26 14:08 | `0eb687d` | 3개 파일, +189 / −1 | Lowband split (tools/make_lowband.py): validation speech with unseen low-frequency noise (ESC-50 fold 5 clips with >= 50 % of power below 300 Hz, synthetic brown/low-pass/hum) at the file's SNR and at -5/0 dB |
| 53 | 2026-11-26 14:15 | `c2ecb14` | 1개 파일, +3 / −1 | CLAUDE.md: the teammate's TF-Locoformer weights are bit-identical to MERL's published DNS checkpoint |
| 54 | 2026-11-26 14:47 | `e76fba4` | 3개 파일, +26 / −10 | Quiet-edge guard: threshold relative to the file's own loud level (40 dB below its 90th-percentile frame) instead of -55 dBFS, which cut the real edges of quietly recorded files; CLAUDE.md: lowband results and guard check |
| 55 | 2026-11-26 15:28 | `a6b7f0c` | 10개 파일, +838 / −5 | TF-Locoformer (MERL, DNS 2020 weights) scored as is: validation 3.297, train 3.083, newnoise 3.424 |
| 56 | 2026-11-26 20:07 | `0d30d39` | 3개 파일, +75 / −9 | Quiet-edge guard: keep 40 ms of the quiet run on each cut side and fade the output over 10 ms at the cut; pop test; CLAUDE.md: reverb ceiling (1.687 without dereverberation, no lag), PCS decision, SEMamba pre-check |
| 57 | 2026-11-26 21:30 | `8a9d338` | 19개 파일, +847 / −55 | SEMamba (authors' VCTK-Demand + DNS-2020 weights) with Mamba in plain PyTorch, scored as is: validation 3.085, newnoise 3.233, hard 2.241, lowband 2.791; quiet-edge margin and fade dropped after the VM format check (-0.22 to -0.39 with a 40 ms margin), pop test kept |
| 58 | 2026-11-27 00:09 | `592c5b8` | 4개 파일, +511 / −1 | Mix study (tools/mix_study.py): no lag or polarity difference between the four DNS models; TF-Locoformer is 3.5 dB too quiet (SNR 9.1 -> 20.7 dB with a per-file gain, PESQ unchanged); best public-weights mix L0.5+F0.2+M0.3 = 3.394 / 3.528 / 2.537 / 3.199, magnitude average with TF-Locoformer phase 3.407 / 3.537 / 2.558 / 3.220; SEMamba adds nothing; CLAUDE.md: decision criteria (GPU scores and 95 MB only) |
| 59 | 2026-11-27 00:20 | `0017d3d` | 2개 파일, +27 / −0 | SEMamba left out of the final mix: no gain on three splits, -0.016 on lowband, and near-silent output on 42 of 164 reverberant files; reasons recorded in CLAUDE.md and results/mix_study/report.md; main candidate L0.5+F0.2+M0.3 magnitude average |
| 60 | 2026-11-27 01:13 | `eac06d2` | 3개 파일, +328 / −2 | PCS study: PESQ up on all four splits at every strength (main mix +0.07 / +0.07 / +0.08 / +0.10 at half strength) at the cost of 3 to 8 dB of SNR; applying it on the averaged magnitude equals the waveform post-step |
| 61 | 2026-11-27 02:26 | `f8bfca7` | 14개 파일, +328 / −41 | Submission candidate from public weights only: TF-Locoformer 0.5 (level corrected) + MossFormerGAN 0.2 + MP-SENet DNS 0.3, STFT magnitude mean with TF-Locoformer phase, PCS 0.5: validation 3.476, newnoise 3.602, hard 2.635, lowband 3.317 through the submission path; ensemble combine=mag/pcs, tflocoformer level, se/pcs.py, requirements |
| 62 | 2026-11-27 14:10 | `4f46ec1` | 10개 파일, +499 / −31 | Stage 5 harness: start weights scored as epoch 0, selection and early stopping by train.select_by (newnoise + hard:newlow for fine-tuning), weight average saved and scored every epoch (train.ema_decay), tools/interpolate.py for WiSE-FT; configs for experiment 1 (remix SNR -10..15 dB) and 2 (ESC-50 folds 1-4) |
| 63 | 2026-11-27 22:26 | `ca80aff` | 7개 파일, +77 / −7 | Stage 5 first gate: MP-SENet DNS fine-tuned with remix SNR -10..15 dB (exp 1) and with ESC-50 folds 1-4 noise (exp 2); as the MP-SENet member of the main mix + PCS 0.5, exp 2 gives 3.505 / 3.654 / 2.663 / 3.350 against 3.476 / 3.602 / 2.635 / 3.317 with public weights; exp 1 does not help unseen noise at low SNR |
| 64 | 2026-11-27 22:52 | `984b03a` | 1개 파일, +20 / −0 | Stage 5 experiment 3 config: experiment 2 (ESC-50) plus Zeroth speech for half of the remixed items, min_delta 0.003 |
| 65 | 2026-11-28 05:30 | `887418b` | 5개 파일, +56 / −0 | Stage 5 control and experiment 3: mpsenet_dns_ft in the main mix + PCS 0.5 gains on validation only (3.511 / 3.612 / 2.630 / 3.326); adding Zeroth speech to experiment 2 gives no gain (3.504 / 3.647 / 2.655 / 3.347 against 3.505 / 3.654 / 2.663 / 3.350, babble -0.032) |
| 66 | 2026-11-28 12:34 | `f58297c` | 7개 파일, +144 / −0 | Stage 5 discriminator comparison: init_discriminator setting (discriminator can start from a file), SEMamba's published metric discriminator converted, configs for experiment 4 (no discriminator) and 5 (published discriminator), both one change against experiment 2 |
| 67 | 2026-11-28 22:45 | `982de6b` | 5개 파일, +73 / −1 | Stage 5 discriminator comparison: without the discriminator the mix scores equal experiment 2; starting the discriminator from SEMamba's published weights gives a small consistent gain (EMA in the mix + PCS 0.5: 3.511 / 3.660 / 2.665 / 3.360, +0.006 / +0.006 / +0.003 / +0.010 over experiment 2) |
| 68 | 2026-11-29 00:35 | `8ee3024` | 6개 파일, +161 / −5 | Stage 5 loss-weight experiments: loss_weights setting (per-term weights of the MP-SENet generator loss in training, source weights by default), configs for experiment 6 (metric term 0.05 -> 0.2) and 7 (phase term 0.3 -> 0.1), both one change against experiment 5 |
| 69 | 2026-11-29 10:07 | `141da4a` | 5개 파일, +71 / −1 | Stage 5 loss weights: metric term 0.2 gives a small consistent gain over experiment 5 (EMA in the mix + PCS 0.5: 3.515 / 3.663 / 2.671 / 3.366, +0.004 / +0.004 / +0.006 / +0.005, SNR -0.05 dB); phase term 0.1 gives no gain (3.510 / 3.660 / 2.664 / 3.359) |
| 70 | 2026-11-29 13:33 | `d464316` | 6개 파일, +265 / −6 | Stage 5 experiment 8 prep: reverberation in training (data.reverb_prob, data.reverb_rt60; image-source room responses in se/rir.py with the direct sound at sample 0, target = dry speech), config = experiment 6 plus 30 % reverberated items at RT60 0.2-0.6 s |
| 71 | 2026-11-29 21:40 | `bd7b29b` | 7개 파일, +61 / −0 | Stage 5 experiment 8 (reverberation in training) and new submission candidate |
| 72 | 2026-11-29 22:39 | `742f473` | 6개 파일, +521 / −1 | Held-out noise splits from the teammate's repository (gaga00-gaga00/tiantian): tools/make_tau_split.py (tau, taulow: validation speech with TAU Urban Acoustic Scenes 2019 noise, scoring only, never for training), tools/make_snr_sweep.py, tools/robustness_report.py; evaluate.py --split tau / taulow / snrsweep; test for the scene and location plan |
| 73 | 2026-11-29 23:41 | `f4c8621` | 11개 파일, +3459 / −68 | Round 2 submission: mix of three published models with PCS 0.5, MP-SENet member fine-tuned with ESC-50 noise and reverberation |
| 74 | 2026-11-30 00:13 | `4d83b65` | 3개 파일, +12 / −0 | TAU held-out noise scores: submission candidate tau 3.595 / taulow 2.618 against the published-weights mix 3.562 / 2.577 (paired +0.033 [+0.018, +0.050] and +0.041 [+0.030, +0.055]); TAU row in the README outside-data table (scoring only) |
| 75 | 2026-11-30 16:33 | `dfbc8f9` | 2개 파일, +3 / −3 | Round 2 submitted on 2026-11-29 (submission-2, f4c8621) |
| 76 | 2026-12-01 09:31 | `6a56d9e` | 7개 파일, +334 / −17 | Mixing ratio re-search and per-bin softmax ceiling; round 2 weights on the model board |
| 77 | 2026-12-01 09:43 | `1e5ad45` | 1개 파일, +282 / −0 | Status report of 2026-11-30: models, post-processing plan, VM data, experiments and lessons, outside weights and data, discriminator, next steps |
| 78 | 2026-12-01 10:30 | `98ca693` | 3개 파일, +6 / −2 | Round 2 hidden-test PESQ 3.1501 |
| 79 | 2026-12-01 10:43 | `d6da055` | 3개 파일, +8 / −5 | Round 1 hidden-test PESQ 2.464 |
| 80 | 2026-12-01 13:33 | `b741025` | 8개 파일, +873 / −57 | TF-Locoformer fine-tuning path (stage 6, experiment A config), not trained yet |
| 81 | 2026-12-01 15:30 | `18e63d7` | 1개 파일, +6 / −0 | Stage 6-A trial run on the VM (no training yet): epoch-0 check passes (validation 3.2971 / new noise 3.4235), L4 memory and step-time measurements, ZipEnhancer zero-shot scores (validation 3.080 / new noise 3.256, not adopted), VM disk cleanup |
| 82 | 2026-12-01 17:45 | `36c6294` | 1개 파일, +5 / −0 | Move training to RunPod: network volume in EU-RO-1 and an RTX 4090 pod, data copied from the GCP VM and verified by checksum, environment on the pod's local disk (import from the network volume took 38 s), pytest and the stage 6-A epoch-0 check reproduce the L4 values (validation 3.2971 / new noise 3.423), 0.4 s per step |
| 83 | 2026-12-02 17:03 | `3aa8d6c` | 4개 파일, +217 / −13 | Stage 6-A run settings: cosine over 30 epochs, early stop after 8 stale epochs, best and last weights only; tools/guard_run.py stops a run on alpha_db outside 2.6-4.2 dB for 2 epochs, validation or new noise 0.05 below epoch 0 for 3 epochs, or a loss or score that is not finite |
| 84 | 2026-12-02 19:06 | `d463435` | 4개 파일, +80 / −0 | Stage 6-A: TF-Locoformer fine-tuned with ESC-50 noise and 20 % reverberation, early stop at epoch 15, epoch 7 chosen: alone validation 3.413 / new noise 3.582 / newlow 2.801 / tau 3.454 / babble 3.247 with the averaged weights against 3.297 / 3.423 / 2.702 / 3.364 / 3.156 published; score in the ensemble not measured yet |
| 85 | 2026-12-02 20:04 | `b46f18b` | 7개 파일, +267 / −1 | Stage 6-A follow-up: the one file that lost passes a sub-120 Hz thump the published weights suppress (not fixed by weight interpolation); 6-A on the model board; tools/stage6_score.py for the L-slot comparison (alone, phase swap, ensemble, teammate post filter); draft config for Zeroth speech and babble |
| 86 | 2026-12-02 22:17 | `0d4497a` | 3개 파일, +207 / −1 | Stage 6-A in the ensemble's L slot: gains alone (+0.09 to +0.24) shrink to about +0.02 in the ensemble except reverberation (1.992 -> 2.474 with the averaged weights); interpolated weights 0.5/0.7 are better on every set without reverberation, keep less of the reverberation gain; new phase is better than the old; order holds under the teammate's post filter |
| 87 | 2026-12-03 00:01 | `e0e2a4d` | 11개 파일, +641 / −25 | MP-SENet babble experiment prepared (not trained yet): data.remix_recipes (speech, noise and SNR range chosen together per remixed item), tools/make_babble.py (3-8 Zeroth talkers of the training pool at once; the hard set's babble talkers are refused), configs/mpsenet_ft_babble.json (experiment 8 EMA + 18 % of the items under babble at 5-15 dB), --dry-steps for runs with the metric discriminator; L slot candidate fixed: interpolation 0.85 |
| 88 | 2026-12-03 00:39 | `5db4877` | 3개 파일, +39 / −0 | MP-SENet babble experiment: early stop at epoch 8, epoch 0 (experiment 8's averaged weights) stays selected; alone only the babble subset rises (+0.18 to +0.20), every other set equal or slightly lower, tau and taulow do not move; score in the ensemble not measured yet; experiment 8's own history: raw converged, averaged weights still rising by 0.001 per epoch |
| 89 | 2026-12-03 11:09 | `3e00601` | 6개 파일, +753 / −5 | Stage 7 tools: band-wise ensemble weights in the submission path (three bands with smooth crossovers, se/bands.py, make_ensemble --band-weights), tools/stage7.py (M slot verdict with a fixed adoption rule, weight search judged out of fold by validation speaker on validation, tau and taulow only, parity of the scoring path with se.inference on the built file), tests |
| 90 | 2026-12-03 11:22 | `03e8355` | 4개 파일, +92 / −0 | Stage 7 results: M stays experiment 8's averaged weights (babble candidates gain +0.03 to +0.045 on babble in the ensemble and lose 0.011 to 0.023 on reverberation, interval below 0); weights stay 0.5 / 0.2 / 0.3 and no band weights (the reference is the best of 36 global and 64 band settings on validation, tau and taulow; out of fold no gain); scoring path and submission path agree within one 16-bit step with equal PESQ on 5 files |
| 91 | 2026-12-03 12:01 | `f36a50c` | 14개 파일, +630 / −25 | Submission weights replaced by the verified round-3 candidate (TF-Locoformer 0.85 interpolation in the L slot; smoke test of denoise.py on 3 files); stage 6-B prepared, not trained: metric discriminator for losses of named terms with a discriminator-only warm-up and a ramp of the generator term, wide-noise recipes (flat, high-band or steady speech-band noises of the train set and ESC-50 folds 1-4, steady synthetic noise), configs/tflocoformer_ft_6b.json, tests |
| 92 | 2026-12-03 12:14 | `f3f6ea3` | 3개 파일, +107 / −29 | Stage 6-B split into two experiments, one change each against 6-A (user decision): tflocoformer_ft_6b_disc (metric discriminator with warm-up and ramp, data as 6-A) and tflocoformer_ft_6b_wide (30 % wide noise, no discriminator); same start weights and schedule |
| 93 | 2026-12-03 13:40 | `59cdf54` | 8개 파일, +144 / −25 | Stage 6-B first session: discriminator-only run stopped by the guard at epoch 6 (alpha above 4.2 dB; gains of +0.01 to +0.02 within epoch noise, babble lower); wide-noise run failed of GPU memory held by helpers of the stopped run; guard now stops the whole process group; board rows for the new submission weights and the disc run |
| 94 | 2026-12-03 15:07 | `c519377` | 5개 파일, +141 / −92 | Stage 6-B wide-noise run: early stop at epoch 5, epoch 0 (6-A averaged weights) stays selected, every set equal or slightly lower; neither 6-B change beats 6-A, the L slot stays the 0.85 interpolation |

태그: `submission-1` = `b922a40`, `submission-2` = `f4c8621`.

## 9. 아직 커밋·기록되지 않은 것

- 이 문서는 아직 커밋하지 않았다(`docs/status_report_2026-12-03.md`는 `c519377`에 들어 있다).
- `weights/pretrained/mpsenet_vb.pt`는 git이 추적하지 않는 로컬 파일이고 어떤 기록에도 쓰임이 없다.
- 3회차 회차 기록(`evaluate.py --round 3`, `release.py`, 내역서)은 하지 않았다. 앙상블 파일 안의 L 멤버 경로가 `runs/wise/…`로 적혀 있어 `weights/candidates/` 경로로 다시 만들어 같은 텐서인지 확인해야 한다.
- 재지 않은 것: 6-B wide의 broadband_noise·hf_channel 범주별 점수, 6-B disc의 앙상블 L 자리 점수, `snrsweep` 검증셋, 실험별 seed 간 흔들림(모든 실험이 seed 하나).

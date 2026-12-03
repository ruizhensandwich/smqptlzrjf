# 7단계 B: 전역 비율과 3대역 비율 (OOF 교차검증)

멤버: Z = TF-Locoformer 보간 0.85, F = MossFormerGAN, R = MP-SENet. 크기 평균 + Z 위상 + PCS 0.5. 목적함수 = validation, tau, taulow의 평균 PESQ의 평균. newnoise, hard, lowband는 최적화에 쓰지 않고 고른 설정의 점수만 본다(새 잡음·newlow는 학습 잡음과 같은 ESC-50). OOF = validation 화자 5명 중 한 명을 빼고 고른 설정을 그 화자의 파일로 채점.

## 1. 전역 비율 (0.1 단위, L 0.3 이상, 36개)

| 설정 | validation | tau | taulow | 목적함수 |
|---|---|---|---|---|
| global F0.2+R0.3+Z0.5 (기준) | 3.5356 | 3.6055 | 2.6429 | 3.2613 |
| global F0.2+R0.2+Z0.6 | 3.5331 | 3.6064 | 2.6429 | 3.2608 |
| global F0.3+R0.2+Z0.5 | 3.5300 | 3.6066 | 2.6420 | 3.2595 |
| global F0.1+R0.3+Z0.6 | 3.5346 | 3.6020 | 2.6410 | 3.2592 |
| global F0.1+R0.4+Z0.5 | 3.5350 | 3.5988 | 2.6379 | 3.2573 |
| global F0.3+R0.3+Z0.4 | 3.5297 | 3.6035 | 2.6383 | 3.2572 |
| global F0.2+R0.4+Z0.4 | 3.5330 | 3.6003 | 2.6366 | 3.2566 |
| global F0.3+R0.1+Z0.6 | 3.5251 | 3.6047 | 2.6370 | 3.2556 |

- 전체 데이터 최고: `global F0.2+R0.3+Z0.5` (기준 대비 목적함수 +0.0000)
- 화자별로 고른 설정: speaker007 → `global F0.2+R0.3+Z0.5`, speaker015 → `global F0.2+R0.3+Z0.5`, speaker016 → `global F0.2+R0.2+Z0.6`, speaker037 → `global F0.2+R0.3+Z0.5`, speaker040 → `global F0.2+R0.3+Z0.5`
- OOF − 기준(0.5/0.2/0.3): -0.001 [-0.001, -0.000] 37/53
- **판정: 기준 비율 유지** (OOF 차이의 95 % 구간이 0 위일 때만 채택)

## 2. 3대역 비율 (중심 `global F0.2+R0.3+Z0.5`, 대역마다 중심 또는 한 멤버 쪽으로 0.2 기울임, 64개)

대역: 0~300 / 300~3400 / 3400~8000 Hz, 경계는 raised cosine(200~400 Hz, 3200~3600 Hz).

| 설정 | validation | tau | taulow | 목적함수 |
|---|---|---|---|---|
| global F0.2+R0.3+Z0.5 (중심) | 3.5356 | 3.6055 | 2.6429 | 3.2613 |
| bands low F0.2+R0.3+Z0.5 | mid F0.2+R0.3+Z0.5 | high F0.1+R0.2+Z0.7 | 3.5350 | 3.6050 | 2.6427 | 3.2609 |
| bands low F0.2+R0.3+Z0.5 | mid F0.2+R0.3+Z0.5 | high F0.1+R0.5+Z0.4 | 3.5357 | 3.6047 | 2.6402 | 3.2602 |
| bands low F0.2+R0.3+Z0.5 | mid F0.2+R0.3+Z0.5 | high F0.4+R0.2+Z0.4 | 3.5324 | 3.6037 | 2.6430 | 3.2597 |
| bands low F0.1+R0.2+Z0.7 | mid F0.2+R0.3+Z0.5 | high F0.2+R0.3+Z0.5 | 3.5336 | 3.6052 | 2.6378 | 3.2589 |
| bands low F0.1+R0.2+Z0.7 | mid F0.2+R0.3+Z0.5 | high F0.1+R0.2+Z0.7 | 3.5331 | 3.6047 | 2.6377 | 3.2585 |
| bands low F0.4+R0.2+Z0.4 | mid F0.2+R0.3+Z0.5 | high F0.2+R0.3+Z0.5 | 3.5322 | 3.6034 | 2.6381 | 3.2579 |
| bands low F0.2+R0.3+Z0.5 | mid F0.1+R0.2+Z0.7 | high F0.2+R0.3+Z0.5 | 3.5323 | 3.6011 | 2.6401 | 3.2579 |

- 전체 데이터 최고: `global F0.2+R0.3+Z0.5` (중심 대비 목적함수 +0.0000)
- 화자별로 고른 설정: speaker007 → `global F0.2+R0.3+Z0.5`, speaker015 → `global F0.2+R0.3+Z0.5`, speaker016 → `global F0.2+R0.3+Z0.5`, speaker037 → `global F0.2+R0.3+Z0.5`, speaker040 → `global F0.2+R0.3+Z0.5`
- OOF − 중심: +0.000 [+0.000, +0.000] 0/0
- **판정: 대역별 비율 쓰지 않음**

## 3. 고른 설정의 전체 점수 (모니터링 포함)

| 설정 | validation | newnoise | hard | lowband | tau | taulow | hard:lowsnr | hard:newlow | hard:babble | hard:reverb |
|---|---|---|---|---|---|---|---|---|---|---|
| global F0.2+R0.3+Z0.5 (기준, 전역 최고, 대역 최고, 최종) | 3.536 | 3.683 | 2.822 | 3.387 | 3.605 | 2.643 | 2.662 | 2.930 | 3.312 | 2.386 |

| 차이 (− 기준) | validation | newnoise | hard | lowband | tau | taulow | hard:lowsnr | hard:newlow | hard:babble | hard:reverb |
|---|---|---|---|---|---|---|---|---|---|---|

**최종 설정: `global F0.2+R0.3+Z0.5`**

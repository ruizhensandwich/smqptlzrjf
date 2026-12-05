# 딥러닝 음성 잡음 제거 — 2026 신호 및 시스템 2차 챌린지 (7조)

16 kHz 모노 음성의 배경 잡음을 PyTorch 딥러닝 모델로 줄입니다.
`input/`의 모든 WAV를 처리해 `output/` 바로 아래에 같은 파일명으로 저장합니다.

## 실행 방법 (추론)

**실행 환경:** **Python 3.12** (3.12.16에서 확인), Windows·macOS·Linux. GPU가 없어도 CPU로 실행됩니다.
**필요한 패키지와 버전** (`requirements.txt`, 새 가상환경에서 설치를 확인한 버전): torch 2.15.0, numpy 2.5.5, scipy 1.18.1, soundfile 0.14.0, einops 0.8.2, rotary-embedding-torch 0.6.1, packaging 26.3 (뒤의 셋은 제출 가중치에 들어 있는 TF-Locoformer·MossFormerGAN 모델 코드에 필요).

```bash
pip install -r requirements.txt
python denoise.py
```

- 저장소 최상위 폴더에서 실행합니다. `input/`의 `*.wav`를 모두 읽어 `output/<같은 파일명>.wav`로 씁니다.
- 출력은 입력과 같은 표본률(16 kHz), 채널 수(모노), 표본 수, 포맷(PCM_16)입니다.
- 추론 중 추가 다운로드는 없습니다.
- **모델·가중치 경로:** `weights/submission.pt`. 이 파일에 모델 이름과 설정, 가중치가 함께 들어 있어 다른 설정 파일이 필요 없습니다. 가중치는 일반 git 파일(100 MB 미만)이라 Git LFS 없이 `git clone`만으로 받아집니다.
- **경로 수정:** 개인 PC의 절대 경로를 고칠 곳은 없습니다. 모든 경로는 `denoise.py` 위치 기준입니다. 다른 폴더를 쓰려면 `python denoise.py --input <입력 폴더> --output <출력 폴더>`를 쓰면 됩니다.
- 처리할 수 없는 파일이 있으면 원본을 그대로 복사해, 입력마다 출력이 하나씩 반드시 생깁니다.
- `--device cuda`로 GPU를 쓸 수 있고, 기본값 `auto`는 GPU가 있으면 GPU를 씁니다.

## 제출 가중치의 학습 정보

<!-- reproduce:start -->
| 항목 | 값 |
|---|---|
| 제출 회차 | 2회차 (`submission-2`) |
| 모델 | `ensemble`: 아래 3개 모델이 같은 입력을 각각 처리하고, STFT(창 400, 이동 100) **크기를 고정 비율로 평균**하고 위상은 모델 1의 것을 씁니다. 그 뒤 후처리 PCS(Perceptual Contrast Stretching)를 강도 0.5로 적용합니다 (모든 파일에 같은 비율·같은 강도). 파라미터 합계 20,365,357개 |
| 가중치 파일 | `weights/submission.pt` (78.18 MB, 모든 모델의 가중치와 설정 포함) |
| 선택 가중치의 검증 점수 | 제출 경로(16비트 WAV) Validation PESQ-WB 3.5114 |
| 만드는 명령 | `python tools/make_ensemble.py --members weights/candidates/tflocoformer_v8.pt weights/pretrained/mossformergan_se16k.pt weights/candidates/mpsenet_ft_esc_pdisc_metric02_rir_ema.pt --weights 0.5 0.2 0.3 --member-set 0:level=proj --combine mag --phase-member 0 --pcs 0.5 --out weights/submission.pt` |
| 모델 1 (비율 0.5) | `tflocoformer` · `weights/candidates/tflocoformer_v8.pt` · 파라미터 14,973,346개 · 추가 설정 {"level": "proj"} · 공개 사전학습 가중치를 그대로 사용 (이어 학습 없음) · TF-Locoformer, MERL's published DNS Challenge (Interspeech 2020) checkpoint: https://github.com/merlresearch/tf-locoformer (Apache-2.0), egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth (Git LFS, 59,972,116 bytes, sha256 6ffa518f2b73bed289e38349366eb777c94b9130acc32bf4c085cb049d9d1666). Taken from a teammate's noise_reduction_deep_v8.zip (member 'dns_head.pt'); all 174 tensors checked bit-identical to the published file on 2026-11-26. Used as is (no fine-tuning). |
| 모델 2 (비율 0.2) | `mossformer_gan_se` · `weights/pretrained/mossformergan_se16k.pt` · 파라미터 3,128,639개 · 공개 사전학습 가중치를 그대로 사용 (이어 학습 없음) · ClearerVoice-Studio MossFormerGAN_SE_16K (huggingface.co/alibabasglab/MossFormerGAN_SE_16K rev dcb1b20, last_best_checkpoint.pt, Apache-2.0), weights unchanged, generator only; trained by its authors on DNS-4, WHAM!, internal data with 30 % reverberant mixtures |
| 모델 3 (비율 0.3) | `mpsenet` · `weights/candidates/mpsenet_ft_esc_pdisc_metric02_rir_ema.pt` · 파라미터 2,263,372개 · 이 저장소에서 이어 학습 (`20261129-043018_ft_rir`) |
| 모델 3 시작 가중치 | `weights/pretrained/mpsenet_dns.pt`에서 이어 학습 (공개 사전학습 가중치, 출처: yxlu-0102/MP-SENet best_ckpt/g_best_dns (MIT), unchanged weights) |
| 모델 3 seed | 1234 |
| 모델 3 학습 epoch | **38 epoch의 가중치 이동 평균(EMA) 선택** |
| 모델 3 제출 가중치의 선택 근거 | 학습 중 newnoise + hard:newlow 평균 PESQ-WB가 가장 높은 epoch (0 epoch = 시작 가중치 그대로 포함) (학습 중 Validation PESQ-WB 3.3291, 선택 점수 3.0464) |
| 모델 3 학습 설정 | batch_size=4, lr=0.0001, adam_betas=[0.8, 0.99], weight_decay=0.01, max_epochs=40, min_epochs=10, patience=10, min_delta=0.01, lr_factor=0.5, lr_patience=5, min_lr=1e-05, optimizer=adamw, scheduler=exponential, lr_gamma=0.99, select_by=['newnoise', 'hard:newlow'], ema_decay=0.999, discriminator=metric, init_discriminator=weights/pretrained/metric_discriminator_semamba.pt, loss_weights={'metric': 0.2}, data.segment_seconds=2.0, data.remix_prob=0.5, data.remix_snr_db=[-5.0, 20.0], data.gain_db=[0.0, 0.0], data.speed_factors=[], data.speed_prob=0.0, data.external_noise=esc50, data.external_noise_prob=0.5, data.external_speech=, data.external_speech_prob=0.0, data.reverb_prob=0.3, data.reverb_rt60=[0.2, 0.6] |
| 모델 3 외부 데이터 | ESC-50 fold 1~4 잡음 (재혼합 항목의 50%) · 학습에만 사용, 출처·사용 범위는 아래 외부 데이터 표 |
| 모델 3 학습 명령 | `python train.py --config configs/mpsenet_ft_esc_pdisc_metric02_rir.json` |
| 모델 3 학습 환경 | PyTorch 2.14.1+cu130, cuda |
<!-- reproduce:end -->

## 제출 기록

<!-- submissions:start -->
팀명: **7조** · 저장소: https://github.com/ruizhensandwich/smqptlzrjf

| 회차 | 태그 | 커밋 | 런어스 제출일 | 모델 | Validation PESQ | Validation SNR (dB) | Train PESQ | Train SNR (dB) | 히든 테스트 PESQ |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `submission-1` | `b922a40` | 2026-11-25 | MP-SENet (2.26M), 처음부터 학습: 동적 재혼합 50 % + 외부 잡음 ESC-50 fold 1~4, 100 epoch 가중치 | 3.022 | 18.01 | 3.197 | 18.12 | 2.464 |
| 2 | `submission-2` | `f4c8621` | 2026-11-29 | 공개 사전학습 모델 3개 섞기(TF-Locoformer 0.5 + MossFormerGAN 0.2 + MP-SENet 0.3, STFT 크기 평균) + PCS 0.5. MP-SENet은 DNS 공개 가중치에서 이어 학습(ESC-50 fold 1~4 잡음, 잔향 증강) | 3.511 | 13.46 | 3.472 | 13.16 | 3.150 |

평가할 코드 버전 = 해당 회차 **태그**가 가리키는 커밋 (`git checkout <태그>`). 점수는 `denoise.py`가 쓰는 16비트 WAV 그대로 채점한 Validation 164개·Train 1,296개 전체의 파일별 평균이며, 상세 결과는 [`results/submissions/`](results/submissions/) (train은 `roundN/train/`).
<!-- submissions:end -->

## 학습과 평가 (재현)

데이터(`train/`, `validation/`)는 수강생 녹음이라 저장소에 올리지 않습니다. 배포 폴더의 두 폴더를 `data/` 아래에 복사하거나, 환경 변수 `DATA_ROOT`를 두 폴더가 들어 있는 위치로 지정하세요.

```bash
pip install -r requirements-dev.txt        # Windows는 pesq를 conda-forge로: conda install -c conda-forge pesq=0.0.4
python train.py --config configs/mask_cnn_baseline.json --tag baseline
python evaluate.py --weights runs/<run_id>/best.pt --split all --tag baseline
python tools/promote.py runs/<run_id>      # 그 가중치를 weights/submission.pt로

python train.py --config configs/mpsenet.json --tag mpsenet     # MP-SENet (GPU 권장)
python train.py --resume runs/<run_id>                          # 중단된 학습 이어서
```

- `train.py`: 매 epoch 학습 1,296쌍 → 검증 164개 전체의 손실과 평균 PESQ-WB. **검증 PESQ가 가장 높은 epoch의 가중치**를 고르고, 일정 기간 개선이 없으면 조기 종료합니다. 기록은 `runs/<run_id>/`와 `results/training_runs.csv`에 남습니다. 모델, 손실, 옵티마이저, 학습률 일정, 판별기 사용 여부, 데이터 옵션은 모두 `configs/*.json` 한 파일에 적습니다.
- **동적 재혼합**(`data.remix_prob`): 학습 쌍의 잡음(`noisy − clean`)을 다른 학습 발화에 무작위 SNR로 다시 섞어, 같은 데이터에서 화자·잡음·SNR 조합을 늘립니다. 학습 데이터만 쓰고, 메모리에서만 섞으며 파일로 저장하지 않습니다. `tools/check_mixing.py`가 `noisy − clean`이 실제로 깨끗한 잡음인지(위치 어긋남, 음량 차, SNR 일치, 무음) 파일마다 확인하고, 기준을 벗어난 파일은 재료에서 뺍니다. 결과는 [`results/mixing_check/`](results/mixing_check/)에 있습니다.
- `evaluate.py`: `denoise.py`와 같은 코드로 만든 16비트 출력을 clean과 비교해 PESQ-WB와 SNR을 잽니다. 결과는 `results/experiments.csv`에 기록합니다.
- **새 잡음 검증셋**(`tools/make_newnoise.py --fetch` → `evaluate.py --split newnoise`): 배포 validation의 잡음 녹음은 모두 train에도 들어 있어(화자만 새로움), validation PESQ로는 처음 듣는 잡음에서의 성능을 알 수 없습니다. 그래서 validation의 clean 164개와 SNR은 그대로 두고 잡음만 과제 데이터에 없는 것(ESC-50 fold 5)으로 바꾼 검증셋을 따로 채점합니다. 비교표의 "새 잡음 PESQ" 열입니다.
- `tools/spectrogram.py`: 같은 파일에 대해 Noisy·Clean·각 모델 출력의 스펙트로그램(같은 축·색 범위)과 PESQ/SNR, 같은 재생 게인의 WAV를 `results/listening/<시각>/index.html` 한 페이지로 만듭니다. 결과에는 수강생 녹음이 들어 있어 저장소에 올리지 않습니다.
- `tools/model_board.py`: 지금까지 평가한 모든 모델의 비교표(PESQ 기록, SNR·조건별 점수, 일반화 차, 학습·추론 비용, 장점·단점)를 [`results/model_board.md`](results/model_board.md)에 씁니다. `train.py`·`evaluate.py` 출력 끝에도 표시됩니다.
- 리눅스 GPU 서버(GCP, RunPod): `bash setup.sh` 한 번이면 학습 환경이 준비됩니다.

## 사용한 공개 코드

| 이 저장소의 파일 | 출처 | 버전 | 라이선스 | 사용 방식 |
|---|---|---|---|---|
| `se/arch/mpsenet.py`, `se/arch/metric_discriminator.py`, `se/losses.py`의 `mpsenet`, `se/trainers.py`의 `MetricGANTrainer` | [yxlu-0102/MP-SENet](https://github.com/yxlu-0102/MP-SENet) (Lu, Ai, Ling, Interspeech 2023) | 커밋 `89932cf` (2025-05-19, 이식한 2026-11-22의 최신 커밋) | MIT | 모델·판별기·손실·학습 순서를 이식. 1회차는 공개된 학습 가중치를 쓰지 않고 이 과제의 train 데이터로 처음부터 학습했고, 2회차의 MP-SENet 멤버는 아래 `weights/pretrained/mpsenet_dns.pt`에서 이어 학습했다. 바꾼 점은 각 파일 첫머리에 기록 |
| `weights/pretrained/mpsenet_dns.pt` | 같은 저장소의 `best_ckpt/g_best_dns` (저자 공개 가중치, DNS Challenge 데이터로 학습) | 커밋 `89932cf`의 파일 | MIT (`weights/pretrained/LICENSE.MP-SENet`) | 가중치 값은 그대로 두고 이 저장소의 파일 형식으로만 변환(`tools/promote.py --state-dict`). 이어 학습의 출발점(`configs/mpsenet_pretrained_dns.json`, 2회차 제출 멤버의 `configs/mpsenet_ft_esc_pdisc_metric02_rir.json`의 `init_weights`)으로 쓴다. 이 가중치는 원본 코드의 축 순서로 학습됐으므로 모델 설정 `source_axes: true`가 필요하다 |
| `se/arch/xlstm_senet/` (`generator.py`, `codec_module.py`, `xlstm_block.py`, `vision_lstm.py`, `vision_lstm_util.py`, `lsigmoid.py`, `stfts.py`, `mamba_init.py`) | [NikolaiKyhne/xLSTM-SENet](https://github.com/NikolaiKyhne/xLSTM-SENet) (Kühne, Østergaard, Jensen, Tan, Interspeech 2025). `mamba_init.py`는 같은 저장소에 들어 있는 mamba_ssm의 `_init_weights` | 커밋 `e195b64` | MIT (`se/arch/xlstm_senet/LICENSE`), `mamba_init.py`는 Apache-2.0 (`LICENSE_mamba`) | 모델 코드를 그대로 두고(import 한 줄만 수정) `__init__.py`에서 이 저장소의 `enhance()` 인터페이스로 감쌌다. 공개된 학습 가중치는 쓰지 않았다. 가중치 `weights/candidates/xlstm_ep57.pt`는 팀원이 과제 train 데이터만으로 무작위 초기값에서 학습한 것(57 epoch, 재혼합 50 %, 외부 데이터 없음)을 `tools/promote.py --state-dict … --model xlstm_senet`으로 형식만 바꾼 것이다 |
| `se/arch/mossformer_gan_se/` (모델 코드), `weights/pretrained/mossformergan_se16k.pt` (가중치) | [modelscope/ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)의 `clearvoice/models/mossformer_gan_se/`, 가중치는 [alibabasglab/MossFormerGAN_SE_16K](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K) `last_best_checkpoint.pt` (Wang 외, arXiv 2506.19398). 저자들이 공개·비공개 대규모 데이터(DNS-4 음성, DNS-4·WHAM!·자체 잡음, 합성 실내 응답으로 30 % 잔향)로 학습 | 코드 커밋 `6b3774d`, `rotary_embedding_torch.py`는 rotary-embedding-torch 0.9.2(Phil Wang) | Apache-2.0 (`se/arch/mossformer_gan_se/LICENSE`), rotary는 MIT (`LICENSE_rotary`) | 모델 코드는 import 네 줄만 고치고(`# [patch]`) `__init__.py`에서 원본 추론 절차를 그대로 옮겨 `enhance()`로 감쌌다. 원본 코드와 출력 차이 16비트 0.006단계 이하로 확인. 가중치는 값을 바꾸지 않고 생성기만 이 저장소 형식으로 변환(`tools/promote.py --state-dict … --model mossformer_gan_se`) |
| `se/arch/tflocoformer/` (모델 코드), `weights/candidates/tflocoformer_v8.pt` (가중치) | [merlresearch/tf-locoformer](https://github.com/merlresearch/tf-locoformer) (Saijo, Wichern, Germain, Pan, Le Roux, IWAENC 2024). 가중치는 같은 저장소의 `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth`, 저자들이 DNS Challenge (Interspeech 2020) 데이터로 학습 | 가중치 파일 sha256 `6ffa518f…` (59,972,116 B). 모델 코드 `tflocoformer_separator.py`는 팀원 패키지를 거쳐 들어와 원 저장소 파일과의 대조는 아직 하지 않음. 실행에 rotary-embedding-torch 0.6.1, packaging 필요(`requirements.txt`) | Apache-2.0 (`se/arch/tflocoformer/LICENSE.md`) | `__init__.py`에서 입력을 표준편차 1로 맞추고 STFT 256/128 → 모델 → 역변환하는 `enhance()`로 감쌌다. 가중치는 값을 바꾸지 않고 이 저장소 형식으로만 변환(텐서 174개가 공개 파일과 비트 단위로 같음을 확인). 과제 데이터로 학습하지 않았다. 이 가중치는 말소리를 입력보다 약 3.5 dB 작게 내놓으므로(크기에 무관한 손실로 학습됨), 섞을 때는 `level="proj"`로 출력 음량을 맞춘다: 파일마다 출력을 noisy 입력에 최소제곱으로 맞추는 배율(1.35~1.65로 제한, clean은 쓰지 않음)을 곱한다. PESQ는 그대로이고 Validation SNR이 9.12 → 20.66 dB가 된다. 2회차 제출 가중치의 모델 1(비율 0.5)이며 `level="proj"`로 쓴다 |
| `se/arch/semamba/` (모델 코드), `weights/pretrained/semamba_vd.pt` (가중치) | [RoyChao19477/SEMamba](https://github.com/RoyChao19477/SEMamba) (Chao 외, IEEE SLT 2024)의 `models/`. 가중치는 같은 저장소의 `ckpts/vd.pth`, 저자들이 VCTK-Demand와 DNS-2020 데이터로 학습(README 표기). Mamba 블록의 계산식은 [state-spaces/mamba](https://github.com/state-spaces/mamba)의 참조 구현(`selective_scan_ref`, `mamba_simple.py`, `rms_norm_ref`)을 따랐다 | 커밋 `750ff5d` (2025-06-05). 가중치 파일 sha256 `e0c2db3f…` (9,142,810 B) | 코드 MIT (`se/arch/semamba/LICENSE`, MP-SENet·CMGAN 기반 고지 포함). 가중치의 라이선스는 저장소에 따로 적혀 있지 않다. mamba는 Apache-2.0 | `generator.py`·`codec_module.py`·`lsigmoid.py`·`stfts.py`는 그대로, `mamba_block.py`는 두 곳만 수정(`# [patch]`). 원본이 쓰는 `mamba_ssm` 패키지는 CUDA가 있어야 설치되므로, 같은 가중치 이름·모양을 쓰는 순수 PyTorch 구현(`mamba_torch.py`)을 새로 써서 CPU에서도 돌게 했다. `__init__.py`에서 원본 추론 절차를 `enhance()`로 감쌌다. 가중치는 값을 바꾸지 않고 형식만 변환(`tools/promote.py --state-dict … --model semamba`). 과제 데이터로 학습하지 않았다. 실행에 einops 필요. 섞기 검증에서 이득이 없어(저역 잡음 검증셋에서 손해, 잔향 입력 164개 중 42개에서 출력이 거의 꺼짐) 섞는 가중치에서 뺐다([`results/mix_study/report.md`](results/mix_study/report.md)). 현재 제출 가중치에는 쓰지 않는다 |
| `weights/pretrained/metric_discriminator_semamba.pt` (판별기 가중치, 학습에서만 사용) | [RoyChao19477/SEMamba](https://github.com/RoyChao19477/SEMamba)의 `ckpts/pretrained_discriminator.pth` (MetricGAN 판별기, 구조는 `se/arch/metric_discriminator.py`와 같음). 학습 데이터는 저장소에 적혀 있지 않다 | 커밋 `750ff5d`. 파일 sha256 `3c46621f…` (747,574 B) | 코드 MIT (`se/arch/semamba/LICENSE`). 가중치의 라이선스는 저장소에 따로 적혀 있지 않다 | 값은 그대로 두고 `{state_dict, source}` 형식으로만 저장. 이어 학습(`configs/mpsenet_ft_esc_pdisc.json`, 2회차 제출 멤버의 `configs/mpsenet_ft_esc_pdisc_metric02_rir.json`의 `init_discriminator`)에서 판별기의 출발점으로만 쓴다. 판별기는 제출 가중치에 들어가지 않고 추론에 쓰이지 않는다 |
| `se/arch/bsrnn.py` (모델 코드, 가중치는 저장소에 없음) | [espnet/espnet](https://github.com/espnet/espnet)의 `espnet2/enh/layers/bsrnn.py` (BSRNN: Yu, Chen, Luo, Gu, Weng, Interspeech 2023; Yu, Luo, ICASSP 2023; ESPnet의 코드는 [sungwon23/BSRNN](https://github.com/sungwon23/BSRNN)을 옮긴 것). 채점에 쓴 가중치는 [wyz/vctk_dns2020_whamr_bsrnn_medium_noncausal](https://huggingface.co/wyz/vctk_dns2020_whamr_bsrnn_medium_noncausal)의 `97epoch.pth`, 공개자가 VCTK+DEMAND·DNS 2020·WHAMR!(약 157시간)로 학습 | ESPnet master (2026-12-03에 읽음). 가중치 파일 sha256 `d868e8df…` (67,803,273 B) | 코드 Apache-2.0, 가중치 CC BY 4.0 | 비인과·그룹 정규화 설정에 필요한 클래스만 같은 가중치 이름으로 옮기고, ESPnet 향상 모델이 분리기 앞뒤에서 하는 처리(입력을 표준편차로 나눔, 20 ms 창·10 ms 이동 STFT, 역변환, 되곱함)를 `enhance()`로 다시 썼다. ESPnet 패키지의 출력과 대조하지는 못했다. 이 가중치는 출력이 입력보다 약 24배 커서 `level="proj"`로 음량을 맞춘다. 가중치를 그대로 채점만 했다: 단독 Validation 2.562, 현재 앙상블에 넣거나 멤버와 바꾸면 6종 검증셋 모두에서 낮아져([`results/bsrnn_trial.md`](results/bsrnn_trial.md)) **쓰지 않는다**. 제출 가중치에 들어 있지 않고 학습에도 쓰지 않았다 |
| `se/arch/tfgridnet.py` (모델 코드, 가중치는 저장소에 없음) | [kohei0209/espnet](https://github.com/kohei0209/espnet)의 `urgent2025` 가지([espnet/espnet](https://github.com/espnet/espnet)의 포크), `espnet2/enh/separator/tfgridnetv3_separator.py` (TF-GridNet: Wang, Cornell, Choi, Lee, Kim, Watanabe, IEEE/ACM TASLP 2023, ICASSP 2023). 채점에 쓴 가중치는 [kohei0209/tfgridnet_urgent25](https://huggingface.co/kohei0209/tfgridnet_urgent25)의 `exp/enh_train_enh_tfgridnet_dm_raw/valid.loss.ave_5best.pth`, URGENT 2025 챌린지 기준 모델(그 챌린지의 학습 데이터로 학습, 잡음·잔향·대역 제한·클리핑 등 포함) | `urgent2025` 가지 (2026-12-03에 읽음). 가중치 파일 sha256 `8350b6f8…` (34,192,512 B) | 코드 Apache-2.0, 가중치 CC BY 4.0 | 마이크 하나·출력 하나에 필요한 클래스만 같은 가중치 이름으로 옮기고, ESPnet 향상 모델이 분리기 앞뒤에서 하는 처리(입력을 표준편차로 나눔, 16 kHz에서 512/256 STFT, 역변환, 되곱함)를 `enhance()`로 다시 썼다. ESPnet 패키지의 출력과 대조하지는 못했다. 이 가중치는 출력이 약 5.3 dB 작아 `level="proj"`로 음량을 맞춘다. 가중치를 그대로 채점만 했다: 단독 Validation 3.036, 현재 앙상블에 넣거나 멤버와 바꾸면 잔향 묶음만 오르고 나머지 검증셋은 낮아져([`results/tfgridnet_trial.md`](results/tfgridnet_trial.md)) **쓰지 않는다**. 제출 가중치에 들어 있지 않고 학습에도 쓰지 않았다 |
| `se/pcs.py` (PCS: Perceptual Contrast Stretching), `se/models.py`의 `ensemble`에서 사용 | 기법은 Chao, Yu, Fu, Lu, Tsao, "Perceptual Contrast Stretching on Target Feature for Speech Enhancement" (Interspeech 2022). 대역별 계수표 PCS400(201개)은 [RoyChao19477/SEMamba](https://github.com/RoyChao19477/SEMamba)의 `models/pcs400.py` | 커밋 `750ff5d` | MIT (`se/arch/semamba/LICENSE`) | 계수표 값만 가져오고 적용 코드는 새로 썼다. 원본과 다른 점: (1) 강도 0.5(계수 = 1 + 0.5 × (원래 계수 − 1)), (2) 파일의 피크를 1로 본 크기에서 적용하고 되돌려 녹음 음량과 무관하게 같은 세기로 걸리게 함, (3) 결과의 피크를 1로 맞추는 대신 적용 전 출력에 최소제곱으로 음량을 맞춤, (4) 완성된 파형이 아니라 섞은 STFT 크기에 바로 적용. 네 검증셋에서 PESQ +0.07~+0.10, SNR −3~−8 dB([`results/mix_study/pcs_report.md`](results/mix_study/pcs_report.md)). 학습에는 쓰지 않는다(추론 후처리) |

외부 데이터 (저장소에 올리지 않음, 받는 방법은 각 도구의 `--fetch`). 1회차는 학습 중 가중치 선택(epoch 선택)에 배포 Validation만 썼습니다. 2회차의 MP-SENet 멤버는 처음 듣는 잡음에서의 성능으로 고르려고 epoch 선택과 조기 종료를 ESC-50 **fold 5**로 만든 두 검증 묶음(새 잡음 검증셋, 어려운 검증셋의 newlow)의 평균 PESQ로 했고 (설정 `train.select_by`), 배포 Validation PESQ는 함께 기록했습니다. fold 5는 학습 입력으로는 쓰지 않았습니다. 앙상블의 비율·결합 방식·PCS 강도와 멤버 채택은 배포 Validation과 아래 검증셋들의 점수를 함께 보고 정했습니다. 잔향 증강의 실내 응답은 외부 데이터가 아니라 `se/rir.py`가 계산해 만든 것입니다.

| 데이터 | 출처·버전 | 라이선스 | 사용 범위 | 학습에 사용 | 검증에 사용 |
|---|---|---|---|---|---|
| ESC-50 (환경음, 50종 × 40개) | [karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50) 커밋 `33c8ce9` (Piczak, ACM MM 2015) | CC BY-NC 3.0 | **fold 1~4** (1,600개) | 재혼합 잡음 풀. `tools/make_external_noise.py --fetch`, 설정 `data.external_noise: "esc50"`, `data.external_noise_prob`만큼의 재혼합 항목이 과제 잡음 대신 이 잡음을 쓴다(`configs/mpsenet_esc.json`, 1회차 제출 가중치; `configs/mpsenet_ft_esc_pdisc_metric02_rir.json`, 2회차 제출의 MP-SENet 멤버) | 쓰지 않음 |
| ESC-50 | 같음 | CC BY-NC 3.0 | **fold 5** (400개) | **쓰지 않음** | "새 잡음" 검증셋 `data/newnoise/`(`tools/make_newnoise.py`: validation 말소리 164개 + 같은 SNR)과 어려운 검증셋의 newlow 묶음(−5/0 dB). 비교용 채점, 그리고 2회차 MP-SENet 멤버의 epoch 선택·조기 종료 기준(이 두 묶음의 평균 PESQ) |
| Zeroth-Korean (한국어 낭독 음성, 화자 115명, 16 kHz) | [OpenSLR 40](https://www.openslr.org/40/) `zeroth_korean.tar.gz` (Jo & Lee, Atlas Guide·Gridspace) | CC BY 4.0 | 배경 잡음이 없는 **105명**, 화자당 최대 60개의 3초 구간(6,096개). 배경 잡음이 있는 10명(말소리와 바닥 잡음의 간격 중앙값 45 dB 미만)은 학습에서 뺐다 | 재혼합 항목의 clean 말소리. `tools/make_external_speech.py`, 설정 `data.external_speech: "zeroth"`, `data.external_speech_prob` (실험 `configs/mpsenet_zeroth.json`) | 학습에서 뺀 10명은 어려운 검증셋의 babble 묶음(3~6명 동시 발화)에만 |
| TAU Urban Acoustic Scenes 2019 (도시 소음 10장면, 10초 녹음, 48 kHz) | [Zenodo 2589280](https://zenodo.org/records/2589280) development 묶음 `audio.3`·`7`·`11`·`15`·`19` (Mesaros, Heittola, Virtanen) | 비상업 학술용(데이터셋 고유 라이선스) | 장면별 16~17개, 녹음에서 3초 구간 164개 | **쓰지 않음** | 처음 듣는 잡음 검증셋 `data/tau/`(validation 말소리 164개 + 같은 SNR)와 `data/taulow/`(같은 잡음을 −5/0 dB로), `tools/make_tau_split.py`. 가중치 선택에는 쓰지 않고 채점만 |
| 어려운 검증셋 `data/hard/` | 위 두 데이터와 배포 validation으로 만든 것(`tools/make_hardset.py`) | – | validation 말소리 164개 × 4묶음(lowsnr·newlow·babble·reverb) | 쓰지 않음 | 비교용 채점만 (`evaluate.py --split hard`) |

참고 문헌 목록은 [`docs/references.json`](docs/references.json)에 있습니다.

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `denoise.py` | 제출용 추론: `input/` → `output/` |
| `weights/submission.pt` | 제출 가중치 (모델 설정 포함) |
| `se/` | 모델 등록(`models.py`), 손실(`losses.py`), 학습 단계(`trainers.py`), 데이터(`data.py`), 추론(`inference.py`), 채점(`metrics.py`) |
| `se/arch/` | 공개 코드에서 이식한 모델 (파일 하나에 모델 하나, 첫머리에 출처와 라이선스) |
| `train.py`, `evaluate.py`, `compare.py` | 학습, 채점, 두 실험 비교 |
| `configs/` | 실험 설정 (모델 구조, 학습 하이퍼파라미터) |
| `results/` | 실험 기록(`experiments.csv`, `training_runs.csv`), 모델 비교표(`model_board.md`), 회차별 제출 결과(`submissions/roundN/`) |
| `tools/` | 제출 기록·태그(`release.py`), 제출 전 점검(`check_submission.py`), 가중치 지정(`promote.py`), 모델 비교표(`model_board.py`), 스펙트로그램·청취(`spectrogram.py`), 공개 전 보안 검사(`secret_scan.py`) |

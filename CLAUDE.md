# 딥러닝 음성 잡음 제거 — 2026 신호 및 시스템 2차 챌린지 (7조)

PyTorch 딥러닝 모델로 16 kHz 모노 음성의 잡음을 줄인다. 순위 = 히든 테스트셋 파일별 **PESQ-WB 평균**
(재제출 시 검증 완료된 제출 중 최고 점수). 데이터·분할은 1차와 같다 (train 1,296쌍·화자 35명,
validation 164쌍·화자 5명, 3초, 잡음 범주 23개, SNR 0/5/10/15 dB).
저장소: https://github.com/ruizhensandwich/smqptlzrjf (공개, 조교가 clone해서 실행). 배포 노트북:
`~/Downloads/deep_learning_noise_reduction_challenge/` (MaskCNN 예제, 배포 가중치 validation 1.692).

## 일정·평가 (2차 챌린지 공지, 사용자 전달 2026-11-26)
- 챌린지 11-18 ~ **12-13** (KST, `tools/common.py` `DEADLINE`), **최종 보고서 12-14 마감**, 결과 이의 신청 12-14부터.
- **12-07 ~ 12-13에는 제출 횟수 제한이 완화된다**(사용자 전달 2026-12-03, 허용 횟수와 결과 공개 주기는 아직 모름). `check_submission.py`의 주 1회 점검은 그 주에 맞게 고쳐야 한다.
- 히든 테스트 **483개**, 배포 train·validation에 **없는 잡음도 포함**. 순위 = 파일별 PESQ-WB 평균(파일마다 같은 가중치), 보조 = SNR.
  리더보드는 검증을 마친 제출 중 팀별 최고 점수.
- 최종 성적 = 순위 점수 + 최종 보고서(알고리즘 이해, 실험·검증의 충실성, 결과 해석의 타당성).
- **최종 보고서:** A4 10쪽 내외, 본문 맑은 고딕·나눔고딕 같은 글꼴 11 pt 통일. 담을 것:
  1. 진행 과정(초기 접근, 회차별 변경과 이유, 기대에 못 미친 실험에서 확인한 점)
  2. 알고리즘(Noisy → 복원 음성의 처리 과정, 입력 표현·모델 구조·손실·후처리 중 중요했던 선택과 이유, 흐름도·구조도)
  3. 데이터와 학습 설정(학습·검증 데이터 구성, 전처리·증강, 주요 설정, 모델·가중치 선택 기준, 외부 자료 출처·범위)
  4. 실험 결과와 분석(같은 Validation 조건에서 예제 모델·이전 제출·주요 실험·최종 모델의 PESQ-WB·SNR 표, 대표 사례의 처리 전후 스펙트로그램과 청취: 줄어든 잡음, 말소리 보존, 성능이 떨어진 조건)
  5. 한계와 개선 방향(취약한 잡음 조건, 다음 개선 방법), 최종 제출 커밋·태그, 참고 문헌
  → 그래서 모든 실험은 `--note`에 무엇을 왜 바꿨는지 남기고, 기대에 못 미친 실험도 결과를 기록한다(보고서 1·4절 재료).
- **매 제출 전 확인 8항목**은 `tools/check_submission.py`가 공지 번호 그대로 점검한다(아래 "제출 절차").

## 절대 규칙
- **PESQ를 높이는 수단은 가리지 않는다** (조교 답변, 사용자 전달 2026-11-25): 공개 pretrained 가중치, 후처리, 외부 데이터 모두 허용. 지킬 것은 제출 입출력 계약, 추론 중 다운로드 금지(가중치는 저장소 안에), 출처·라이선스 표기(README "사용한 공개 코드"·외부 데이터 표와 내역서).
- 후처리에 쓸 기법은 사용자가 정한다(2026-11-25). **PCS를 적용·검증하기로 했다**(사용자 결정 2026-11-26). 검증셋 전체에서 고르게 오르는지 강도별로 확인한 뒤에 제출 경로에 넣는다. **다대역 고정 EQ(팀원 패키지의 22대역 EQ)도 넣기로 했다. 단, 후처리는 모델 작업이 끝난 뒤 맨 마지막에 넣는다**(사용자 결정 2026-11-30): 그 전에는 제출 경로에 넣지 않고 적용·강도 튜닝도 하지 않는다. 그 밖의 후처리는 넣지 않는다.
- **제출 입출력:** `input/`의 모든 WAV → `output/` **바로 아래** 같은 파일명, 16 kHz 모노, 입력과 같은 표본 수(포맷도 PCM_16 유지). 누락·추가 WAV·형식 오류·PESQ 오류 = 점수 보류. 처리 실패 시 원본 복사로라도 출력. 절대 경로 금지(`Path(__file__)` 기준).
- **추론은 `weights/submission.pt` 하나로.** 추론 중 다운로드 금지. 가중치 파일 95 MB 이하(GitHub 100 MB 한도).
- **런타임(denoise.py)은 noisy만 읽는다.** clean은 학습(`train.py`)과 채점(`evaluate.py`, `tools/`)에서만.
- **공개 금지:** `data/`(수강생 녹음), 모든 음성 파일, `docs/ai_usage/`(내역서), 인증 정보(서비스 계정 키, SSH 키, 토큰, `.env`). `.gitignore` + `tools/secret_scan.py`(pre-push 훅, `git config core.hooksPath .githooks`)로 막는다.
- **외부 공개 데이터(음성·잡음)를 학습에 쓸 수 있다** (조교 답변 2026-11-23, 공지 2026-11-26). 저장소에는 올리지 않고, README 외부 데이터 표에 **출처·버전, 라이선스, 사용 범위(분할·폴드), 학습에 쓴 방식, 검증에 쓴 방식**을 각각 적는다(공지). 새 외부 데이터를 쓰면 그 표에 한 줄을 추가하고 `tools/check_submission.py`의 `OUTSIDE_DATA`에 설정 이름 → README 표기 이름을 넣는다.
- **공개 코드·사전학습 가중치는 출처, 버전(커밋·파일), 적용 방식**을 README "사용한 공개 코드" 표에 적는다(공지).
- **실행 안내(공지):** README에 Python 버전(3.12), 패키지와 버전, 설치·추론 명령. `requirements.txt`는 확인한 버전을 `==`로 고정한다(torch 2.15.0, numpy 2.5.5, scipy 1.18.1, soundfile 0.14.0). 제출 모델이 다른 패키지(예: `einops`)를 쓰면 버전과 함께 추가하고 `check_submission.py`로 새 환경 설치를 확인한다. 가중치는 100 MB 미만이라 Git LFS를 쓰지 않는다(쓰게 되면 점검 3이 LFS 포인터를 잡는다).
- **공개 pretrained 가중치는 제출에 써도 된다** (조교 답변, 2026-11-25. 그 전 11-23에는 미확인이라 제출에서 뺐다). 쓰면 출처·라이선스·그 가중치의 학습 데이터를 README의 "사용한 공개 코드" 표와 내역서에 적는다. 이어 학습한 가중치는 `release.py`가 README 재현 블록에 "시작 가중치"(설정의 `init_weights`와 그 파일의 `source`)를 자동으로 적고, `check_submission.py` 7c가 README에 그 파일의 출처가 있는지 본다. 받은 원본 가중치는 이 저장소 형식으로 바꿔(`tools/promote.py --state-dict`) `weights/pretrained/`에 둔다(95 MB 이하).
- **validation은 새 화자만 잰다.** validation의 잡음 원본(NOISEX-92 14개, Nonspeech 47개)은 전부 train에도 있다(2026-11-23 확인). 새 잡음에 대한 일반화는 **새 잡음 검증셋**(`data/newnoise/`: validation clean 164개 + 같은 SNR + ESC-50 fold 5 잡음, `tools/make_newnoise.py`)으로 따로 잰다. **ESC-50 fold 5는 학습에 절대 쓰지 않는다**(외부 잡음으로 학습할 때는 fold 1~4나 다른 출처).
- **학습은 매 epoch의 가중치를 남긴다** (`train.save_every_epoch`, 기본값 true, `runs/<id>/epoch_NNNN.pt`; 사용자 요청 2026-11-25: 87 epoch를 고르고 싶었지만 저장본이 없었다).
- **가중치 선택은 validation PESQ 최고 epoch** (공지 권장). validation과 어려운 검증셋(`data/hard/`)을 둘 다 주요 지표로 본다(사용자 결정 2026-11-26). 히든 테스트는 483개이고 배포 데이터에 없는 잡음도 들어 있다(공지 2026-11-26). 화자 구성은 알려지지 않았고, 조교는 "1차보다 어렵다"고 했다. 그래서 새 잡음 검증셋·어려운 검증셋의 점수를 validation과 함께 본다. README에는 제출 가중치의 **선택 근거**를 적는다(`release.py`가 설정의 `selection` 또는 "Validation PESQ 최고 epoch"를 재현 블록에 쓴다).
- **5단계 이어 학습의 가중치 선택·조기 종료는 '새 잡음 + 어려운 newlow'** (사용자 결정 2026-11-27): 설정 `train.select_by: ["newnoise", "hard:newlow"]`(두 묶음 평균 PESQ의 평균, 기본값은 `["validation"]`). validation PESQ는 기록만 한다. `init_weights`가 있으면 시작 가중치를 0 epoch로 먼저 채점해 첫 `best.pt`로 둔다(못 넘으면 공개 가중치가 선택됨). `train.ema_decay > 0`이면 가중치 이동 평균을 `epoch_NNNN_ema.pt`·`best_ema.pt`로 저장하고 매 epoch 같이 채점한다(학습 자체는 바뀌지 않음). **이어 학습한 멤버의 채택은 단독 점수가 아니라 기존 앙상블(L 0.5 + F 0.2 + M 0.3 크기 평균 + PCS 0.5)에 넣었을 때의 4종 검증셋 점수로 판단한다.** 주의: 두 선택 묶음은 모두 ESC-50 fold 5라, fold 1~4로 학습한 실행에 유리하게 보일 수 있다.
- **AI 참고 문헌은 실재·내용을 직접 확인한 것만.** `docs/references.json`의 `checked_by`는 사람이 채운다.
- push: 일반 커밋과 제출 태그는 Claude가 push한다(사용자 요청). 런어스 비밀글 제출은 팀장이 직접.

## 환경 / 명령
로컬(Windows): conda 환경 `se2` (Python 3.12, conda-forge pesq 0.0.4, torch 2.15.0+cpu — 배포 노트북과 같은 버전). numpy BLAS는 **OpenBLAS**로 둔다: conda-forge MKL은 LLVM OpenMP(libomp)를 불러 torch의 libiomp5md와 충돌한다(OMP Error #15, matplotlib 그림에서 발생).
`PYTHONIOENCODING=utf-8 conda run --no-capture-output -n se2 python <script>`
GPU 서버(GCP 서울 리전 L4/T4 할당량 1 — 프로젝트는 로컬 `gcloud config get project`, 또는 RunPod): `bash setup.sh` → `source .venv/bin/activate`. 긴 학습은 `tmux` 안에서. Spot이 끊기면 `python train.py --resume runs/<id>`. `--resume`은 run 폴더의 `config.json`만 읽는다(`--config`·`--set`과 함께 쓰면 오류). 손으로 멈춘 실행을 마무리하려면 그 `config.json`의 `max_epochs`를 끝난 epoch로 바꾸고 `--resume`.

| 목적 | 명령 |
|---|---|
| 테스트 | `python -m pytest -q` |
| 학습 (끝나면 자동 채점 + 모델 비교표) | `python train.py --config configs/X.json --tag T [--set train.lr=5e-4] --note "..."` |
| 이어서 학습 | `python train.py --resume runs/<run_id>` |
| 공개 가중치와 이어 학습 가중치 사이 보간 (WiSE-FT) | `python tools/interpolate.py --base weights/pretrained/X.pt --tuned runs/<id>/best.pt --alpha 0.25 0.5 0.75 --out runs/wise/X_{alpha}.pt` (alpha = 이어 학습 쪽 비율, `epoch_NNNN_ema.pt`도 가능) |
| 재혼합 재료 확인 (noisy − clean이 깨끗한 잡음인지) | `python tools/check_mixing.py` → `results/mixing_check/` |
| 채점 (16비트 출력 기준) | `python evaluate.py --weights runs/<id>/best.pt --split all --tag T` |
| 새 잡음 검증셋 만들기 / 채점 | `python tools/make_newnoise.py [--fetch]` → `data/newnoise/` / `python evaluate.py --weights W --split newnoise --tag T` (`--split all`은 있으면 함께 채점) |
| 어려운 검증셋 만들기 / 채점 | `python tools/make_hardset.py` → `data/hard/` (validation 말소리 164개 × 4묶음: lowsnr·newlow·babble·reverb, ESC-50 fold 5와 Zeroth 제외 화자 10명 필요) / `python evaluate.py --weights W --split hard --tag T --no-board` (묶음별 한 줄) |
| 외부 잡음 풀(학습용, ESC-50 fold 1~4) | `python tools/make_external_noise.py [--fetch]` → `data/external/esc50/train_noise_16k.npy` (설정 `data.external_noise`, `data.external_noise_prob`) |
| 외부 음성 풀(학습용 clean, Zeroth-Korean) | `python tools/make_external_speech.py [--min-range-db 45 --per-speaker 60]` → `data/external/zeroth/train_speech_16k.npy` + `speakers.csv` (설정 `data.external_speech`, `data.external_speech_prob`). 원본은 VM의 `data/external/zeroth/full/`에만 있다 |
| 처음 듣는 잡음 검증셋(TAU Urban Acoustic Scenes 2019, 비상업 학술용, **학습에 절대 쓰지 않음**; 팀원 저장소 gaga00-gaga00/tiantian에서 가져옴 2026-11-29) | `python tools/make_tau_split.py --fetch` → `data/tau/`(원래 SNR) / `--low` → `data/taulow/`(−5/0 dB) / `--list`. 10장면 164개, 원본 묶음 약 8.7 GB(VM). 채점 `evaluate.py --split tau\|taulow --no-board` (장면별 한 줄) |
| 같은 말소리·잡음의 SNR 곡선(과제 잡음 대 TAU, −5~15 dB, 1,640개) | `python tools/make_snr_sweep.py` → `data/snrsweep/`, 채점 `evaluate.py --split snrsweep --no-board` |
| 처음 듣는 잡음 비교표(validation·새 잡음·tau·taulow·어려운, 짝지은 차이 95 % 구간) | `python tools/robustness_report.py --model 이름=가중치 ... --ref 이름 [--out results/robustness.md]` (각 split을 먼저 채점) |
| 모델 비교표 (모든 모델의 PESQ·장단점) | `python tools/model_board.py` → `results/model_board.md` |
| 스펙트로그램·청취 비교 | `python tools/spectrogram.py --models runs/<A> runs/<B> [--pick diverse\|worst\|best --n 4]` / `<segment_id> ...` / `--noisy any.wav [--clean ref.wav]` → `results/listening/<time>/index.html` (학생 녹음 포함: git 제외·공개 금지) |
| 두 실행 비교 | `python compare.py <runA> <runB> [--split train]` |
| 섞기 연구 (멤버 출력 저장 → 정렬·음량 진단 → 조합·결합 방식 비교, VM) | `python tools/mix_study.py dump --members L=W1 M=W2 …` → `align` → `gain --member L [--score]` → `mix --grid --gain L:proj:1.484:1.35:1.65` → `mix --combos … --method mag` → `report` (`runs/mix_study/`) |
| 여러 모델을 한 가중치 파일로 (출력 파형의 고정 비율 평균) | `python tools/make_ensemble.py --members A.pt B.pt --weights 0.7 0.3 --out weights/candidates/E.pt` (모델 `ensemble`, 비율은 validation으로 큰 단위만 고른다) |
| 다른 곳에서 학습한 가중치 들여오기 | `python tools/promote.py --state-dict X.pt --model xlstm_senet --source "..." --out weights/candidates/Y.pt` |
| 제출 가중치 지정 | `python tools/promote.py runs/<run_id>` → `weights/submission.pt` |
| 공개 전 보안 검사 | `python tools/secret_scan.py` |
| N회차 제출 결과 | `python evaluate.py --round N` → `results/submissions/roundN/` (+ `train/`) |
| 제출 기록·README | `python tools/release.py prepare N --summary "..."` → 커밋 → `release.py tag N` → `release.py push N` |
| 제출 전 확인 | `python tools/check_submission.py --round N` |
| AI 활용 내역서 | `python tools/build_ai_usage.py docs/ai_usage/roundN.json [--check]` |
| 참고 문헌 DOI 확인 | `python tools/check_refs.py --write` |

## 구조
- `se/`: `models.py`(MODELS 레지스트리, 모델은 `enhance(noisy[B,T]) -> [B,T]`), `losses.py`(LOSSES, `loss(model, noisy, clean)`), `config.py`(기본값 = 배포 노트북, 모르는 키는 오류), `data.py`(DATA_ROOT 또는 `data/`, 파형 캐시), `checkpoint.py`(가중치+모델 설정+학습 정보를 한 파일에), `inference.py`(denoise와 evaluate가 공유, 16비트로 쓰고 다시 읽은 값으로 채점), `metrics.py`.
- `se/arch/`: 공개 코드에서 이식한 모델(파일 하나에 모델 하나, 첫머리에 출처·라이선스·바꾼 점). `se/trainers.py`: 한 epoch 학습(`Trainer` = 손실 하나, `MetricGANTrainer` = PESQ 예측 판별기 포함). 설정의 `discriminator`·`data.*`(구간 자르기, 동적 재혼합)·`train.optimizer/scheduler`로 고른다. 기본값은 배포 노트북 그대로.
- `se/arch/semamba/`: SEMamba(공개 코드 + 순수 PyTorch Mamba `mamba_torch.py` + `enhance()` 래퍼, `einops` 필요). 추론만 한다.
- `se/arch/xlstm_senet/`: xLSTM-SENet(공개 코드 그대로 + `__init__.py`의 `enhance()` 래퍼, `einops` 필요). 이 저장소에서는 추론만 한다(학습은 팀원의 별도 하네스에서 했고 그 학습 코드는 이 저장소에 없다). `se/models.py`의 `ensemble`은 여러 모델을 한 파일에 담아 출력을 평균한다.
- 새 모델: `se/arch/<이름>.py` → `se/models.py`의 MODELS에 한 줄(손실이 새로 필요하면 `se/losses.py`) → `configs/<이름>.json` → train → evaluate. MP-SENet 계열(analysis/forward/synthesis 인터페이스)은 손실 `mpsenet`과 판별기를 그대로 쓴다.
- 동적 재혼합(`se/data.py` `RemixedSpeech`): train 쌍의 잡음(noisy − clean)을 다른 train 발화에 무작위 SNR로 섞는다. train 데이터만, 메모리에서만. 재료 기준은 `REMIX_LIMITS`(2026-11-22 확인: 1,296개 모두 지연 0·SNR 오차 0.002 dB 이내, 잡음이 대부분 무음인 6개만 제외).
- `train.py`는 `data/newnoise/`가 있으면 매 epoch 새 잡음 PESQ도 재서 `history.csv`의 `newnoise_pesq`에 적는다. 가중치 선택은 `train.select_by`(기본 validation)가 정하고, 거기 적힌 묶음(`hard:newlow` → `hard_newlow_pesq`)과 선택 점수(`select_pesq`), EMA 점수(`ema_*`)도 같은 파일에 적힌다. `se/ema.py` = 가중치 이동 평균.
- `results/experiments.csv`(채점 기록), `results/training_runs.csv`(학습 기록), `results/model_board.csv`·`.md`(모델 비교표), `results/submissions/roundN/` 커밋함. `runs/`는 git 제외.
- **모델 비교표**(`tools/model_board.py`): validation 전체를 채점한 모든 모델을 한 표에 (Val PESQ·ΔPESQ·SNR, 0 dB·15 dB·hard, 입력보다 나빠진 파일 비율, Train PESQ, 일반화 차 = train 개선 − validation 개선, 학습 epoch·시간, 추론 속도) + 모델별 장점·단점(다른 모델 대비 자동 판정, 잡음 범주는 train 기준). evaluate.py와 train.py 출력 끝에 찍힌다. 같은 가중치는 한 줄.
- `submissions.json`과 README의 `<!-- submissions -->`·`<!-- reproduce -->` 블록은 `release.py`가 쓴다. 직접 편집 금지.
- `docs/ai_usage/`: 1차 양식 `template.hwpx` 그대로(2차 새 양식 없음). Part 3~6 제목만 딥러닝에 맞춤.

## 실험 프로토콜
1. 설정 파일 하나 = 실험 하나. `--note`에 무엇을 바꿨는지.
2. `train.py`(validation PESQ로 epoch 선택) → 끝나면 자동으로 `evaluate.py --split all`(train 1,296 + validation 164 전체, 16비트 출력) → 모델 비교표.
3. **사용자에게 새 모델 결과를 보고할 때는 응답 맨 끝에 `results/model_board.md`의 비교표 전체를 붙인다** (사용자 요청, 2026-11-21).
4. `compare.py`로 SNR·난이도·잡음 범주별로 손해 보는 그룹이 없는지 본다(평균만 보지 말 것). `tools/spectrogram.py --pick worst`로 손해 본 파일을 보고 듣는다(공지: 잡음 감소와 말소리 보존을 소리·스펙트로그램으로 확인).
5. `pytest` 통과 후 커밋.

## 제출 절차 (팀당 주 1회, 최초 제출은 횟수 제외)
1. `pytest` 통과 → `tools/promote.py runs/<id>` → `weights/submission.pt`
2. `evaluate.py --round N` → `release.py prepare N --summary "..."`
3. `docs/ai_usage/roundN.json` → `build_ai_usage.py`. 공지가 요구하는 내용: 사용한 AI 모델과 목적, 핵심 질문과 답변 요약(cases), 모델 구조·학습 방법의 핵심 원리와 선택 이유(algorithm; 최초는 선택한 이유, 이후는 이전 회차 대비 달라진 점), AI 제안을 직접 검증·수정한 부분(cases.verify), 변경 전후 **Validation** PESQ-WB·SNR(results.rows, Validation 행 2개 이상: `round{N-1}` vs `roundN`), 직접 확인한 문헌·외부 코드·사전학습 가중치·데이터의 출처와 활용 부분(references, external_code). AI를 쓰지 않은 회차는 미사용 사실과 직접 한 실험·검증 결과.
4. 커밋 → `release.py tag N` → `release.py push N` (secret scan 후 main + 태그 push)
5. `check_submission.py --round N` → READY. **공지의 "매 제출 전 확인" 8항목을 같은 번호로 점검한다:**
   1 requirements.txt의 패키지·버전 표기 + 새 가상환경 설치 · 2 제출 태그를 **GitHub에서 새로 clone**해 README 명령(`python denoise.py`)으로 실행 ·
   3 가중치·설정 포함, 95 MB 이하, Git LFS 포인터가 아닌 실제 파일 · 4 추론 코드에 개인 PC 절대 경로·다운로드 없음 ·
   5 `input/`의 모든 WAV → `output/` 바로 아래 같은 이름 하나씩 · 6 16 kHz·모노·48,000 표본, 입력과 같은 형식(6+ 재채점 = 저장 결과) ·
   7 GitHub 공개 접근, 태그 GitHub = 로컬, README의 팀명·회차·태그, Python·패키지 버전, 가중치 경로, 학습 설정·선택 근거·Validation 결과, 외부 코드·데이터·가중치의 출처·범위 ·
   8 이번 버전의 Validation·Train 결과(코드 지문 일치)와 AI 활용 내역서. 그 밖에 공개 범위(보안 검사)와 주 1회 제출 횟수.
6. 팀장이 런어스 → 질의응답 비밀글: 저장소 링크 + 태그 `submission-N`(커밋 해시) + 내역서 hwpx
7. `release.py submitted N`, 리더보드 공개 후 `release.py leaderboard N --pesq X`

## 현재 기록
- 배포 예제 MaskCNN(seed 42, 109 epoch 중 89 epoch 선택): validation 1.692 (노트북 float 채점).
- 이 저장소의 `train.py`로 CPU 재현(2026-11-21, `runs/20261121-175901_baseline_repro`, 9.8분): 109 epoch 모두 손실·PESQ 차이 0, 선택 가중치가 배포 가중치와 비트 단위로 같음(2026-11-25까지 `weights/submission.pt`였음).
  16비트 출력 채점: **validation 1.6922 / SNR 13.06 dB, train 1.8776 / 13.11 dB** (입력 1.395 / 1.470). train 개선 +0.41 대 validation +0.30.
  약점(스펙트로그램): 저역 잡음(바람·차량 실내)을 지울 때 300 Hz 아래 말소리 배음까지 지운다 — validation에서 가장 손해 본 3개 파일(traffic 15 dB −0.61, wind 15 dB −0.56, volvo 5 dB −0.45)이 모두 이 경우.
- MP-SENet(`se/arch/mpsenet.py`, 2.26M, 크기는 마스킹·위상은 매핑)을 처음부터 학습(2026-11-22, GCP L4 11시간,
  `configs/mpsenet.json` + 재혼합 50 %, 116 epoch 중 115 epoch 선택): **validation 3.132 / SNR 18.40 dB,
  train 3.303** (일반화 차 +0.094). validation 164개 전부 베이스라인보다 좋고 입력보다 나빠진 파일 0개.
  약점: 넓은 대역의 정상 잡음(hf_channel 2.35, broadband 2.45)과 0 dB(2.37).
  가중치는 `weights/candidates/mpsenet_remix50.pt`에 보관. (`weights/submission.pt`는 2026-11-25에 mpsenet_esc 100 epoch로 바뀜, 아래 참고.)
- 같은 설정에 말소리 속도 변환(0.9~1.1배)만 추가(`configs/mpsenet_speed.json`): validation 3.113 / train 3.284,
  일반화 차 +0.095. epoch 간 흔들림(±0.02) 안이라 **효과 없음**.
- MP-SENet 저자 공개 가중치(DNS Challenge 학습, `weights/pretrained/mpsenet_dns.pt`, 모델 설정 `source_axes: true` 필요)를
  그대로 채점(2026-11-23): **validation 3.176 / train 2.980**. 과제 데이터를 본 적 없는 모델이 train보다 validation에서
  0.27 더 개선한다(validation이 더 쉬운 묶음).
- 그 가중치를 과제 train으로 이어 학습(`configs/mpsenet_pretrained_dns.json`, lr 1e-4, L4 2.8시간, 29 epoch에서 조기 종료,
  29 epoch 선택): **validation 3.318 / SNR 19.82 dB, train 3.457** (일반화 차 +0.063). 현재 최고.
  가중치는 `weights/candidates/mpsenet_dns_ft.pt`. 공개 가중치 대비 validation +0.14, train +0.48: 오른 폭의 대부분이
  train의 화자·잡음에 맞춘 것이라, 새 잡음에서 이득인지는 아직 재지 않았다(새 잡음 검증셋 필요).
- 새 잡음 검증셋 첫 채점(2026-11-23, 입력 1.519): baseline 1.543(+0.02, 62개가 입력보다 나쁨), mpsenet_remix50 **2.827**,
  mpsenet_speed 2.888, DNS 공개 가중치 그대로 **3.336**, DNS 이어 학습 3.332. 과제 데이터만으로 학습한 모델은 새 잡음에서
  DNS 계열보다 0.5 낮다(validation에서는 0.04~0.19 차). 이어 학습은 새 잡음에서 이득 0(순간 잡음 −0.25, 0 dB 2.75 → 2.42):
  validation +0.14는 아는 잡음에 맞춘 몫이었다. DNS 계열 점수는 ESC-50과 DNS 잡음이 둘 다 Freesound 출처라 조금 유리할 수 있다.
- 외부 잡음을 섞어 처음부터 학습(`configs/mpsenet_esc.json`, 2026-11-24, L4 10.5시간, 103 epoch에서 사용자 지시로 중단,
  103 epoch 선택): 재혼합 항목의 절반(전체의 25 %)이 ESC-50 fold 1~4 잡음. **validation 3.043 / 새 잡음 3.055 / train 3.212**.
  mpsenet_remix50 대비 새 잡음 **+0.228**(95 % 구간 +0.16~+0.30, 109개 개선·46개 악화), validation **−0.089**(164개 중 135개 악화,
  모든 SNR·난이도에서 고르게). DNS 공개 가중치(새 잡음 3.336)까지는 아직 0.28. 학습 내내 validation과 새 잡음 곡선이 붙어 갔다
  (상관 0.97, validation 최고 epoch를 골라도 새 잡음 최고와 0.005 차). 가중치는 `weights/candidates/mpsenet_esc.pt`.
  주의: 학습 잡음과 검증 잡음이 같은 ESC-50의 다른 fold(같은 50종)라 새 잡음 이득이 실제보다 크게 보일 수 있다.
- 외부 음성 풀 준비(2026-11-25, 아직 학습에 쓰지 않음): Zeroth-Korean(OpenSLR 40, CC BY 4.0) 22,720개 전체를 VM에서 측정.
  말소리−바닥 잡음 간격의 화자별 중앙값이 45 dB 미만인 10명(174, 183, 189, 194, 197, 203, 204, 206, 209, 217)을 제외(사용자 결정),
  넘친 파일 340개 제외, 화자당 최대 60개 → **105명, 3초 구간 6,096개**(VM에만 있음, 558 MB). 재혼합 항목의 말소리를 이 풀로 바꾸고
  크기는 원래 항목의 clean에 맞춘다. 비율과 섞을 잡음은 사용자 결정 대기.
- Zeroth 음성을 섞어 처음부터 학습(`configs/mpsenet_zeroth.json`, 2026-11-25, L4 4시간, **39 epoch에서 사용자 지시로 조기 중단**,
  39 epoch 선택): 재혼합 항목의 절반(전체의 25 %)이 Zeroth 말소리. **validation 2.824 / 새 잡음 2.826 / train 2.922**.
  다 돌린 모델과 견줄 수 없다. 같은 시점의 mpsenet_esc와 비교(35~39 epoch 평균): validation 2.805 대 2.806, 새 잡음 2.791 대 2.809,
  train 2.821 대 2.780. **39 epoch까지는 효과가 보이지 않는다**(차이가 epoch 간 흔들림 안). 결론을 내려면 60 epoch 이상이 필요하다
  (`runs/…_mpsenet_zeroth/last.pt`가 VM과 로컬에 있어 이어 학습 가능, 단 run의 config.json에서 max_epochs·min_epochs를 39로 바꿔 둠).
  가중치는 `weights/candidates/mpsenet_zeroth.pt`. 사용자가 38 epoch에서 중단시켰고, 실행을 마무리하다 Claude의 실수로 1 epoch가 더 돌았다.
- **1회차 제출 준비(2026-11-25, 사용자 결정): `weights/submission.pt` = mpsenet_esc의 100 epoch** (`weights/candidates/mpsenet_esc_ep100.pt`).
  처음에는 과적합 징후(약 88 epoch부터 train PESQ만 오름) 전의 저장본인 75 epoch로 준비했다가(validation 2.969 / train 3.126 / 새 잡음 2.998,
  `mpsenet_esc_ep75.pt`), 87 epoch 저장본이 없음을 확인한 뒤 사용자가 100 epoch로 바꿨다(25 epoch마다 저장한 것 중 마지막).
  16비트 채점: **validation 3.023 / SNR 18.01 dB, train 3.197, 새 잡음 3.052**.
  `results/submissions/round1/` 기록, README 블록 갱신, 내역서 `docs/ai_usage/round1.json` 작성, 태그 `submission-1`(`b922a40`) push,
  저장소 공개, `check_submission.py --round 1` READY(14개 항목 PASS, 재채점 3.0225 = 저장값)까지 끝(2026-11-25).
  남은 것: `docs/references.json`의 `checked_by`(사람), 리더보드 공개 후 `release.py leaderboard 1 --pesq X`.
- **2회차 후보(pretrained 허용 후):** `weights/candidates/mpsenet_dns_ft.pt`(DNS 공개 가중치에서 이어 학습) validation 3.318 / 새 잡음 3.333 / train 3.457,
  공개 가중치 그대로 validation 3.176 / 새 잡음 3.336. 1회차(3.023 / 3.052)보다 validation +0.30, 새 잡음 +0.28.
- 팀원의 xLSTM-SENet(과제 train만, 재혼합 50 %, 57 epoch, 사전학습 없음)을 들여와 채점(2026-11-25): validation 2.849(팀원 값 2.8493 재현),
  새 잡음 **2.586**. 같은 조건의 MP-SENet(57 epoch 2.945)보다 낮고 추론은 약 6배 느리다. mpsenet_esc와 출력 평균(7:3)은
  75 epoch 기준 validation 3.006(+0.04) / 새 잡음 2.922(−0.08), 103 epoch 기준(8:2) 3.060(+0.02) / 2.998(−0.06): **새 잡음에서 손해라 제출에 쓰지 않는다**(사용자 결정).
  가중치 `weights/candidates/xlstm_ep57.pt`는 기록용(평균 파일은 `tools/make_ensemble.py`로 다시 만든다).
- 히든 테스트(1회차, mpsenet_esc 100 epoch): 조교가 테스트셋을 어렵게 고치기 **전 3.12, 고친 뒤 2.464**(사용자 전달 2026-11-26, 정확한 값은 2026-12-01).
  수정 전 점수는 validation 3.02와 비슷하다. validation은 원래 테스트셋을 잘 예측했고, −0.66은 조교가 더한 어려움 몫이다.
  round1 기준 어려운 검증셋(1.96)이 validation보다 1.06 낮고 수정 후 히든은 0.56 낮다. 수정 후 히든은 그 사이, 약 절반 지점이다(한 점뿐이라 대략).
- **어려운 검증셋**(`tools/make_hardset.py`, 2026-11-25): validation 말소리 164개마다 한 가지만 바꾼 4묶음 656개.
  lowsnr = 같은 쌍의 잡음을 −5/0 dB로, newlow = ESC-50 fold 5를 −5/0 dB로, babble = Zeroth 제외 화자 10명 중 3~6명의 동시 발화(원래 SNR),
  reverb = 합성 잔향(RT60 0.3~0.8 s) + 원래 잡음, 기준은 잔향 없는 clean. 입력 1.206. 결과(전체 / lowsnr / newlow / babble / reverb):
  round1 1.959 / 1.99 / 2.10 / 2.18 / 1.58, mpsenet_esc(103) 1.968, remix50 1.886, zeroth(39) 1.773,
  **DNS 공개 가중치 2.308 / 2.27 / 2.50 / 2.83 / 1.63, DNS 이어 학습 2.322 / 2.37 / 2.44 / 2.85 / 1.63**.
  DNS 계열이 잔향 말고 모든 묶음에서 round1보다 +0.29~+0.65(babble 최대, 164개 중 152개). 이어 학습 대 공개 가중치: lowsnr +0.10(과제 잡음),
  newlow −0.06(새 잡음, 95 % 구간 −0.12~−0.01), babble·reverb 차이 없음. **잔향은 모든 모델이 1.6 근처로 못 다룬다.**
  round1은 어느 묶음에서도 2.4보다 낮아 이 검증셋은 히든 테스트보다 어렵다(순위 비교용).
- **MossFormerGAN_SE_16K**(ClearerVoice, Apache-2.0, `weights/pretrained/mossformergan_se16k.pt`, 2026-11-26): 원본 추론과 출력 차 16비트 0.006단계 이하.
  그대로 채점 validation 3.135 / 새 잡음 3.273 / train 2.946 / 어려운 검증셋 2.314(lowsnr 2.20, newlow 2.47, babble 2.80, **reverb 1.79 = 전 모델 최고**).
- **출력 평균 섞기**(2026-11-26, 비율은 TF-Locoformer / DNS 이어 학습 / MossFormerGAN / MP-SENet DNS): 단독 최고 TF-Locoformer 3.297 / 3.424 / 2.463.
  0.7/0.3/0/0 = 3.437 / 3.532 / 2.514, **0.6/0.2/0.2/0 = 3.435 / 3.545 / 2.534**(reverb 1.69), 0.6/0.2/0/0.2 = 3.440 / 3.551 / 2.530.
  셋 이상 섞기는 둘보다 +0.01~0.02(흔들림 수준). TF-Locoformer 가중치(`weights/candidates/tflocoformer_v8.pt`, 팀원 v8 패키지에서 꺼냄)는 **MERL 공식 공개 가중치와 같다**(2026-11-26 확인):
  merlresearch/tf-locoformer(Apache-2.0)의 `egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth`(Git LFS, 59,972,116 B, sha256 6ffa518f…)를 받아 비교, 텐서 174개(14.97M 파라미터) 모두 비트 단위로 같음.
  학습 데이터는 DNS Challenge (Interspeech 2020). 파일 안 `source` 문구도 이 내용으로 고쳤다(파일 지문 e918dc511e4e → 890edb443399, 채점 기록의 지문도 바꿈).
- **형식 점검**(`tools/format_check.py`, `--n 0`은 VM에서): 음량(30 dB 작게, 최대), 직류 성분, 12·30초 이어 붙이기는 영향 없음(TF-Locoformer만 30초 −0.05).
  **앞뒤 무음은 크게 손해**: MP-SENet DNS 0.25초 −0.34, 1초 −0.54, 3초 −1.01, TF-Locoformer 1초 −0.34, MossFormerGAN 1초 −0.09. −70 dBFS 잡음을 붙여도 비슷.
  그 파일의 실제 잡음을 앞뒤에 붙이면 영향 없음. 과제 noisy 1,460개에는 조용한 시작 구간이 하나도 없다(가장 조용한 20 ms 중앙값 −37 dB).
  테스트 파일도 같은 방식으로 만들었다면 이 문제는 히든 점수와 무관하다. **대비책을 넣었다**(사용자 결정 2026-11-26, `se/inference.py` `quiet_edges`):
  앞뒤로 **그 파일의 큰 소리(프레임 크기 90 % 지점)보다 40 dB 넘게 조용한** 20 ms 프레임이 0.1초 이상 이어지면 그 부분은 모델에 넣지 않고 0으로 쓴다.
  처음에는 절대 기준(−55 dBFS)이었는데 VM 확인에서 무음·−70 dBFS 잡음은 완전히 회복(세 모델 모두 base와 같음)했지만 30 dB 작게 녹음한 파일의 진짜 앞뒤를 잘라 −0.15~−0.18 손해라 상대 기준으로 바꿨다.
  과제 파일의 앞뒤는 큰 소리보다 최대 25 dB 아래라 1,460개 중 걸리는 파일 0개(30 dB 작게 해도 0개, 출력 그대로).
- **저역 잡음 검증셋**(`tools/make_lowband.py`, `data/lowband/`, 2026-11-26): validation 말소리 164개 × 3묶음. esc_low = ESC-50 fold 5 중 300 Hz 아래 에너지 50 % 이상인 95개(헬리콥터·천둥·세탁기·엔진·바람 등)를 원래 SNR로,
  synth_low = 인공 저역 잡음(브라운·저역 통과·엔진 웅웅거림)을 원래 SNR로, esc_low_snr = esc_low를 −5/0 dB로. 입력 1.494.
  결과(전체 / esc_low / synth_low / esc_low_snr): TF-Locoformer 3.131 / 3.395 / 3.476 / 2.522, DNS 이어 학습 2.975 / 3.178 / 3.506 / 2.242, MossFormerGAN 2.932 / 3.208 / 3.333 / 2.253, round1 2.670 / 2.939 / 3.204 / 1.868,
  **섞기 0.6/0.2/0.2 = 3.207 / 3.459 / 3.624 / 2.538**, 0.7/0.3 = 3.197 / 3.439 / 3.633 / 2.519.
  **처음 듣는 저역 잡음 자체는 약점이 아니다**(같은 SNR에서 validation보다 높다. PESQ-WB는 100 Hz 아래를 거의 보지 않는다). 약점은 낮은 SNR: −5 dB 2.27, 0 dB 2.80(섞기 기준).
- **잔향 묶음 점검**(2026-11-26, 로컬, 모델 없이): `room_response`는 직접음이 0번 표본이라 지연이 없다(같은 RT60로 다시 만든 164개에서 상호상관 최대 위치 0이 155개, 나머지 9개는 ±4표본 이내 = 무작위 꼬리 탓).
  **잡음 없이 잔향만 있는 말소리를 마른 clean과 비교한 PESQ = 평균 1.687**(RT60 0.30~0.45 s 1.93, 0.45~0.60 s 1.75, 0.60~0.80 s 1.47; 직접음 대 잔향 비 +4.9~+2.4 dB), 잡음까지 더한 입력 1.226.
  즉 모델들의 1.58~1.79는 "잡음은 다 지웠지만 잔향은 못 지운" 천장과 같다. 낮은 점수는 지연이 아니라 잔향 제거 능력(과 마른 clean 기준) 몫이고, MossFormerGAN(1.79)만 천장을 조금 넘는다. 검증셋은 그대로 둔다(사용자 결정).
- **무음 처리 보완 시도 → 되돌림**(2026-11-26): 기준(프레임 크기 90 % 지점 − 40 dB)은 백분위라 파일의 10 %보다 짧은 충격음에 움직이지 않는다(테스트 추가, 이것만 남김).
  잘린 쪽에 조용한 구간 40 ms를 남겨 모델에 넣고 출력에 10 ms 페이드를 넣어 봤으나 **손해라 뺐다**. VM `format_check`(164개, 앞뒤 무음 1초 / −70 dBFS 잡음 1초):
  여유 40 ms가 있으면 MP-SENet DNS −0.22 / −0.21, TF-Locoformer −0.39 / −0.31, SEMamba −0.32 / −0.36, MossFormerGAN −0.07 / −0.04 (여유 없으면 모두 0.00). **입력 앞에 무음이 40 ms만 있어도 이 모델들은 크게 손해 본다.**
  페이드만 남긴 경우도 −0.02(MP-SENet, 로컬 12개): 자르는 자리가 첫 큰 프레임이라 페이드가 실제 신호를 깎는다. `se/inference.py`는 원래 자르기 그대로다.
  같은 측정에서 상대 기준은 확인됐다: 30 dB 작게 녹음한 파일이 +0.04~+0.06(절대 기준 때 −0.15~−0.18).
- **2회차 이후 방향**(사용자 결정 2026-11-26): DNS 계열 사전학습 가중치 기반, **PCS(Perceptual Contrast Stretching) 적용·검증**(후처리 기법 결정), Zeroth 음성을 섞은 낮은 SNR 이어 학습(+MetricGAN, EMA, WiSE-FT). VM의 Zeroth 원본 파일(10 GB)은 지우지 않는다.
- **SEMamba**(2026-11-26, `se/arch/semamba/`, 모델 이름 `semamba`, `weights/pretrained/semamba_vd.pt` 8.70 MB): RoyChao19477/SEMamba(MIT, 커밋 `750ff5d`)의 `ckpts/vd.pth`
  (9,142,810 B, sha256 e0c2db3f…, **VCTK-Demand + DNS-2020 학습**, 순수 DNS 가중치는 없음. 가중치 라이선스는 따로 적혀 있지 않다)를 값 그대로 변환. STFT 400/100/400, TFMamba 4개, 채널 64.
  `mamba-ssm`은 CUDA·nvcc가 있어야 설치되어(우리 VM에도 nvcc가 없어 빌드 실패) 제출에 쓸 수 없다 → **Mamba를 순수 PyTorch로 새로 썼다**(`mamba_torch.py`, 가중치 이름·모양 동일).
  대조(VM, validation 164개): 원 저장소 코드 + 번들 `mamba_ssm` 1.2.2 소스(참조 스캔 `selective_scan_ref`, RMSNorm은 triton 커널)와 **PESQ 3.0850 대 3.0850**(파일별 최대 차 0.0013), 파형 차 16비트 평균 2단계·최대 10단계. CUDA 커널 자체와는 대조하지 못했다.
  CPU 속도(로컬 8스레드, 3초 파일): `torch.jit.script` 순차 루프 3.9초, Python 루프 4.9초, 병렬 접두 스캔은 스캔만 약 12배 느림(연산량 log₂L배, 캐시 초과) → 순차 루프 채택. GPU 0.5초.
  **그대로 채점: validation 3.085 / 새 잡음 3.233 / train 2.966 / 어려운 2.241(lowsnr 2.25, newlow 2.52, babble 2.68, reverb 1.52) / 저역 2.791(esc_low 3.11, synth_low 2.95, esc_low_snr 2.31).**
  DNS 계열 넷 중 validation·새 잡음·저역에서 가장 낮다(MP-SENet DNS 3.176 / 3.336, MossFormerGAN 3.135 / 3.273, TF-Locoformer 3.297 / 3.424). newlow만 MP-SENet DNS(2.50)·MossFormerGAN(2.47)과 같은 수준. 인공 저역 잡음(synth_low 2.95)이 특히 약하다(다른 모델 3.33~3.51). 섞기에서의 가치는 아직 재지 않았다(3단계).
  `ckpts/pretrained_discriminator.pth`(747,574 B, 텐서 34개)는 `se/arch/metric_discriminator.py`의 `MetricDiscriminator`에 strict로 그대로 읽힌다(스크래치패드에만 있음, 학습 데이터 미표기).
  SEMamba++(Eddieyjlee/SEMambapp, Interspeech 2026)는 VCTK + LibriTTS로 학습한 음성 복원 모델이라 DNS 계열이 아니다(보류).
- **VM Zeroth 원본 확인**(2026-11-26): `data/external/zeroth/full/`에 flac 22,720개(압축 파일 안의 개수와 같음)·화자 115명, 무작위 300개 모두 열림. 압축 파일(9.7 GB)과 학습 풀(559 MB)도 그대로. 디스크 여유 38 GB.
- **3단계: 정렬·음량·섞기 연구**(2026-11-26~27, `tools/mix_study.py`, 표 전체는 `results/mix_study/report.md`, 파일별 점수는 `runs/mix_study/scores/`). 멤버 L = TF-Locoformer, M = MP-SENet DNS, F = MossFormerGAN, S = SEMamba, 모두 공개 가중치 그대로.
  - **지연·극성 보정은 필요 없다**: 4종 검증셋 1,476개에서 네 모델 모두 clean과 지연 0·극성 같음(어려운 검증셋만 3 %가 ±1표본, 잔향·동시 발화 묶음), 모델끼리는 99.8~100 % 지연 0.
  - **TF-Locoformer는 출력이 약 3.5 dB 작다**(clean에 맞추는 배율의 중앙값 1.48, train 1~99 % 구간 1.43~1.67). 비교표의 Val SNR 9.12 dB는 이 때문이고 PESQ는 음량을 보지 않아 그대로였다.
    보정(SNR validation / 새 잡음 / 어려운 / 저역): 없음 9.12 / 9.19 / 7.56 / 8.64, 고정 1.484배 20.16 / 21.41 / 13.02 / 17.76, **파일별 자동 배율(g = <noisy, y> / <y, y>, [1.35, 1.65]로 제한, 출력이 무음이면 1.484) 20.66 / 22.07 / 13.09 / 17.98**, clean 기준(상한) 20.72 / 22.11 / 13.58 / 18.06. PESQ 변화 0.0001 이하.
    자동 배율은 SNR이 낮을수록 위로 치우친다(−5 dB 중앙값 +5 %, 어려운 검증셋 최대 2.38배) → 제한이 필요하다. 클리핑: 고정 배율은 어려운 검증셋 3개(0.46 %), 자동 배율 1개(0.15 %, 피크 1.003), 나머지 검증셋 0개(최대 피크 0.89).
    **아직 `se/arch/tflocoformer`에 넣지 않았다**(연구 도구에서만 적용, 넣을지는 사용자 결정). 이전 섞기 "0.6/0.2/0.2"는 L이 0.68배로 들어가 실제로는 약 0.5/0.25/0.25였다.
  - 저역 검증셋 빈칸: MP-SENet DNS 공개 가중치 2.940(esc_low 3.22, synth_low 3.32, esc_low_snr 2.28).
  - **조합(L 음량 보정 후 파형 평균, 0.1 단위 87개 조합, 비율은 validation + 새 잡음으로 선택; PESQ validation / 새 잡음 / 어려운 / 저역)**: L 단독 3.297 / 3.424 / 2.463 / 3.131,
    L0.5+M0.5 3.383 / 3.506 / 2.515 / 3.172, L0.6+F0.4 3.360 / 3.495 / 2.522 / 3.182, L0.6+S0.4 3.350 / 3.482 / 2.498 / 3.104,
    **L0.5+F0.2+M0.3 3.394 / 3.528 / 2.537 / 3.199**(SNR 20.14 / 21.91 / 12.84 / 17.66), L0.4+F0.2+M0.3+S0.1 3.394 / 3.530 / 2.535 / 3.184.
    L+M 대비 F 추가: +0.011 / +0.021 / +0.021 / +0.027(새 잡음·어려운·저역에서 95 % 구간이 0 위). F+L+M 대비 S 추가: +0.000 / +0.003 / −0.002 / **−0.016**(저역 구간 −0.023~−0.008) → SEMamba는 이득이 없고 저역에서 손해.
    섞으면 SNR은 L 단독보다 0.2~0.5 dB 낮다(L의 SNR이 가장 높아서). 음량 보정 전후로 같은 실효 비율이면 PESQ는 같다(보정 없는 0.6/0.2/0.2 = 3.392 / 3.528 / 2.537 / 3.200).
  - **결합 방식: STFT(400/100) 크기 가중 평균 + L의 위상이 파형 평균보다 일관되게 낫다**(같은 비율). L0.5+F0.2+M0.3: **3.407 / 3.537 / 2.558 / 3.220**, 차이 +0.014 / +0.009 / +0.021(구간 +0.017~+0.025) / +0.021(+0.013~+0.029), SNR도 +0.01~+0.17 dB.
    네 조합 모두 같은 방향(+0.009~+0.026). 0 dB·−5 dB에서 이득이 크다(어려운 −5 dB 2.356 → 2.390). 크기 평균용 비율은 따로 찾지 않았다. 4개 조합 크기 평균은 3.413 / 3.544 / 2.561 / 3.210.
    잔향 묶음은 섞어도 1.68~1.70(천장 1.69 근처), L 단독 1.57.
  - **SEMamba는 최종 앙상블에서 뺀다**(사용자 결정 2026-11-27, 근거 전문은 `results/mix_study/report.md` 끝). 순수 PyTorch 구현은 원본 참조 스캔과 평균 PESQ가 소수 넷째 자리까지 같다(3.0850).
    그런데 (1) 주력 조합에 넣으면 validation·새 잡음·어려운은 0, **저역은 −0.016(95 % 구간 −0.023~−0.008)**이고 다른 조합에서도 저역은 늘 손해(−0.003~−0.027),
    (2) **잔향 묶음 164개 중 42개에서 출력이 거의 꺼진다**(출력 SNR 0.5 dB 미만. TF-Locoformer 3, MP-SENet 1, MossFormerGAN 0). 원래 SNR 5~15 dB인 파일들이라 낮은 SNR 탓이 아니라 잔향 입력 탓이다. 용량·속도는 사유가 아니다.
  - **주력 후보 확정**(사용자 결정 2026-11-27): **L 0.5 + F 0.2 + M 0.3, STFT 크기 평균 + TF-Locoformer 위상, L 음량 보정**. 제출 경로(`se/arch/tflocoformer`, `se/models.py`)에는 4단계 PCS 검증 뒤 한 번에 넣는다.
- **4단계: PCS 검증**(2026-11-27, `tools/mix_study.py pcs`, 표 전체 `results/mix_study/pcs_report.md`). PCS400(계수 1.0~1.4를 log1p(크기)에 곱함, SEMamba 저장소의 표)을 주력 조합(LFM = L 0.5 + F 0.2 + M 0.3 크기 평균 + L 위상)과 L 단독에 적용. PCS 뒤 음량은 PCS 전 출력에 최소제곱으로 맞춤(원본의 피크 1 정규화는 쓰지 않음).
  - **PESQ는 네 검증셋 모두에서 일관되게 오른다**(56개 설정 전부 95 % 구간이 0 위). **대가는 SNR**이다.
    LFM, 스펙트럼 안·피크 정규화·계수 축소 방식(PESQ validation / 새 잡음 / 어려운 / 저역, 괄호 = SNR):
    PCS 없음 3.407 / 3.537 / 2.558 / 3.220 (20.31 / 21.92 / 12.96 / 17.80), 강도 0.25 3.451 / 3.579 / 2.605 / 3.281 (16.92 / 17.57 / 11.59 / 15.37),
    **강도 0.5 3.476 / 3.602 / 2.635 / 3.317 (13.54 / 13.84 / 9.80 / 12.57)**, 0.75 3.474 / 3.598 / 2.646 / 3.331 (11.04 / 11.21 / 8.29 / 10.39), 1.0(원본 PCS) 3.458 / 3.585 / 2.642 / 3.327 (9.16 / 9.28 / 7.05 / 8.69).
    validation·새 잡음은 0.5에서 최대이고 1.0에서는 다시 내려간다. 어려운·저역은 0.75~1.0까지 조금 더 오른다. PESQ가 낮아지는 파일은 강도 0.25에서 3~6 %, 0.5에서 5~10 %, 0.75에서 12~21 %, 1.0에서 19~37 %.
  - SNR 구간별: 강도 0.5는 −5 dB(+0.06~+0.08)부터 15 dB(+0.06~+0.10)까지 모든 구간에서 이득. 묶음별로는 잔향이 가장 크게 오르고(1.681 → 1.811, 강도 1.0이면 1.900), babble은 강도가 세면 이득이 줄어든다(0.5 +0.059, 1.0 +0.018, 나빠진 파일 46 %).
  - **적용 위치는 차이가 없다**: 평균한 크기에 바로(Hann, ISTFT 한 번) 대 완성된 파형에 원본 방식(Hamming) = 차이 0.002 이하. **음량 처리**: 피크 정규화(피크 1로 맞춰 적용 후 되돌림)는 같은 강도에서 음량 그대로보다 조금 세게 걸릴 뿐(0.5 peak ≈ 0.6~0.75 asis) 최고점은 같다. 피크 정규화는 작게 녹음된 파일에도 같은 세기로 걸리므로 이쪽을 쓴다.
    **강도 정의**: 계수 축소와 선형 혼합은 같은 곡선 위에 있다(혼합 0.25 ≈ 계수 0.4).
  - 클리핑(피크가 16비트 최대값을 넘는 파일): 강도 0.5에서 validation 0.61 %, 새 잡음 0 %, 저역 0 %, 어려운 2.59 %(어려운 검증셋은 noisy 피크를 0.99로 맞춰 만든 파일). 점수는 클리핑된 출력 기준이다.
  - L 단독 + PCS 0.5 = 3.381 / 3.502 / 2.552 / 3.240: 섞기의 이득(+0.08~+0.10)은 PCS 뒤에도 그대로 남는다.
  - 아직 제출 경로에 넣지 않았다. 강도와 SNR 손실의 맞교환은 사용자 결정 대기.
- **2회차 제출 후보**(2026-11-27, 사용자 결정): `weights/candidates/mix_lfm_mag_pcs05.pt`(78.17 MB) = TF-Locoformer 0.5(음량 보정 `level="proj"`) + MossFormerGAN 0.2 + MP-SENet DNS 0.3,
  STFT 크기 평균 + TF-Locoformer 위상 + **PCS 강도 0.5**. 공개 가중치만 쓰고 과제 데이터로 학습한 부분이 없다. 만드는 명령:
  `python tools/make_ensemble.py --members weights/candidates/tflocoformer_v8.pt weights/pretrained/mossformergan_se16k.pt weights/pretrained/mpsenet_dns.pt --weights 0.5 0.2 0.3 --member-set 0:level=proj --combine mag --phase-member 0 --pcs 0.5 --out weights/candidates/mix_lfm_mag_pcs05.pt`
  - 제출 경로(`evaluate.py`, 16비트 출력) 재채점이 4단계 표와 같다: **validation 3.476 / 13.54 dB, 새 잡음 3.602 / 13.84, 어려운 2.635 / 9.80(lowsnr 2.58, newlow 2.87, babble 3.29, reverb 1.81), 저역 3.317 / 12.57, train 3.225 / 13.16**. 1회차 대비 validation +0.45, 새 잡음 +0.55, 어려운 +0.68.
  - 형식 점검: 30 dB 작게 +0.033, 최대 음량 −0.008, 앞뒤 무음·−70 dBFS 0.000, 12초 −0.015, 30초 −0.016, 직류 +0.005.
  - 코드: `se/arch/tflocoformer`의 `level`(기본 "none" = 공개 모델 그대로), `se/models.py` `Ensemble`의 `combine="mag"`·`phase_member`·`pcs`, `se/pcs.py`. `requirements.txt`에 einops 0.8.2, rotary-embedding-torch 0.6.1, packaging 26.3 추가(새 Python 3.12 venv에서 설치 후 `denoise.py --weights` 실행 확인).
    피크가 최대값을 넘는 출력은 쓰기 전에 [−1, 32767/32768]로 잘린다(테스트 `tests/test_mix_pcs.py`, 정수 넘침 없음).
  - **아직 `weights/submission.pt`는 1회차 그대로다.** 제출하려면 `tools/promote.py`가 아니라 이 파일을 `weights/submission.pt`로 두고 "제출 절차" 2번부터(`evaluate.py --round 2` …). README 재현 블록과 `check_submission.py` 7c(시작 가중치 출처)는 ensemble 멤버 표기를 처리하는지 제출 때 확인.
- **5단계 첫 관문: MP-SENet DNS 이어 학습 두 실험**(2026-11-27, 표 전체 `results/stage5/report.md`). 대조 설정 `mpsenet_pretrained_dns`에서 데이터 설정 하나씩만 바꿈, 선택 = 새 잡음 + newlow(0 epoch 2.919), EMA 0.999.
  실험 1 `configs/mpsenet_ft_lowsnr.json`(재혼합 SNR [-10, 15]): 16 epoch 중 11 선택, 선택 점수 2.944. 실험 2 `configs/mpsenet_ft_esc.json`(재혼합 잡음 절반이 ESC-50 fold 1~4): 22 epoch 중 22 선택, 3.040.
  - **주력 앙상블 + PCS 0.5의 M 자리에 넣은 점수(validation / 새 잡음 / 어려운 / 저역)**: 공개 가중치 3.476 / 3.602 / 2.635 / 3.317, 실험 1 3.504 / 3.637 / 2.652 / 3.332, **실험 2 3.505 / 3.654 / 2.663 / 3.350**(차이 +0.029 / +0.052 / +0.027 / +0.034, 95 % 구간 모두 0 위, SNR +0.1~0.2 dB). EMA는 best와 0.003 이내.
  - 실험 2는 모든 묶음에서 실험 1 이상이고 ESC-50이 아닌 babble(+0.044)·synth_low(+0.040)에서도 오른다. 실험 1은 처음 듣는 잡음의 낮은 SNR(newlow +0.004, esc_low_snr +0.003, 새 잡음 0 dB −0.020)이 오르지 않았다. 잔향은 둘 다 −0.007(그대로).
  - 기존 `mpsenet_dns_ft`(SNR [-5, 20])를 앙상블에 넣은 점수는 재지 않아, 실험 1의 이득이 SNR 범위 덕인지 이어 학습 자체의 몫인지는 가르지 못했다.
  - 멤버 단독: 실험 2 3.308 / 3.471 / 2.395 / 3.050(공개 가중치 3.176 / 3.336 / 2.308 / 2.940). 가중치 `weights/candidates/mpsenet_ft_{lowsnr,esc}{,_ema}.pt`. 실험 2는 EMA가 끝까지 오르던 중에 조기 종료됐다. 제출 후보는 아직 `mix_lfm_mag_pcs05.pt` 그대로(다음 단계는 사용자 결정 대기).
- **5단계 대조군과 실험 3(Zeroth)**(2026-11-28, `results/stage5/report.md` 뒷부분). 앙상블 + PCS 0.5의 M 자리 점수(validation / 새 잡음 / 어려운 / 저역):
  대조군 `mpsenet_dns_ft` 3.511 / 3.612 / 2.630 / 3.326 = **validation만 오른다**(+0.035; 새 잡음 +0.010·어려운 −0.006·저역 +0.009는 구간이 0 포함, newlow −0.044, synth_low +0.064).
  실험 1은 대조군보다 새 잡음 +0.025, 어려운 +0.022(선택 기준도 달라 SNR 하향만의 효과는 아님), 실험 2는 +0.043 / +0.033 / 저역 +0.025.
  실험 3 `configs/mpsenet_ft_esc_zeroth.json`(실험 2 + 재혼합 말소리 절반 Zeroth, min_delta 0.003, 40 epoch 중 32 선택, 선택 점수 3.042): **3.504 / 3.647 / 2.655 / 3.347, 실험 2 대비 −0.002 / −0.007 / −0.008 / −0.003**
  (babble −0.032, 구간 −0.043~−0.022; 같은 22 epoch끼리도 같음). **Zeroth 추가는 이득이 없다.** 선택 점수는 25 epoch 이후 3.02~3.04에서 정체. 가중치 `weights/candidates/mpsenet_ft_esc_zeroth{,_ema}.pt`.
- **5단계 판별기 비교**(2026-11-28, `results/stage5/report.md` 끝). 실험 2에서 판별기만 바꿈(조기 종료 기준 동일). 설정 `init_discriminator`(판별기를 파일에서 시작, `se/trainers.py`).
  실험 4 `configs/mpsenet_ft_esc_nodisc.json`(판별기 없음, 32 epoch 중 31 선택, 선택 점수 3.038)과 실험 5 `configs/mpsenet_ft_esc_pdisc.json`
  (SEMamba 공개 판별기 `weights/pretrained/metric_discriminator_semamba.pt`에서 시작, 32 epoch 중 22 선택, 3.065, EMA 3.062). 앙상블 + PCS 0.5의 M 자리(validation / 새 잡음 / 어려운 / 저역):
  실험 4 EMA 3.506 / 3.655 / 2.658 / 3.353 = **실험 2와 같다**(어려운만 −0.005): 무작위 판별기는 이어 학습에서 거의 기여하지 않는다.
  **실험 5 EMA 3.511 / 3.660 / 2.665 / 3.360** = 실험 2 대비 +0.006 / +0.006 / +0.003 / +0.010(95 % 구간 모두 0 위, 크기는 작음), 공개 가중치 앙상블 대비 +0.035 / +0.058 / +0.030 / +0.044.
  멤버 단독 3.335 / 3.491 / 2.415 / 3.094(실험 2 대비 +0.02~+0.045). 공개 판별기는 우리 STFT 입력에서 PESQ 목표와 상관 0.84. 실험 5 EMA는 `weights/candidates/mpsenet_ft_esc_pdisc_ema.pt`(이후 실험 6이 조금 더 낫다, 아래).
  제출 후보 교체와 다음 단계(WiSE-FT, 잔향 증강)는 사용자 결정 대기.
- **5단계 손실 가중치**(2026-11-29, `results/stage5/report.md` 끝). 실험 5에서 생성기 손실 가중치 하나씩만 바꿈(설정 `loss_weights`, 학습 손실에만 적용, 조기 종료 기준 동일).
  실험 6 `configs/mpsenet_ft_esc_pdisc_metric02.json`(판별기 항 0.05 → 0.2, 34 epoch 중 24 선택, 선택 점수 3.084, EMA 3.086)과 실험 7 `configs/mpsenet_ft_esc_pdisc_pha01.json`(위상 항 0.3 → 0.1, 22 epoch 중 20 선택, 3.058).
  앙상블 + PCS 0.5의 M 자리(validation / 새 잡음 / 어려운 / 저역): **실험 6 EMA 3.515 / 3.663 / 2.671 / 3.366** = 실험 5 EMA 대비 +0.004 / +0.004 / +0.006 / +0.005(95 % 구간 모두 0 위, 0 dB·lowsnr에서 +0.01~+0.016, SNR은 −0.05 dB), 공개 가중치 앙상블 대비 +0.040 / +0.061 / +0.036 / +0.049.
  실험 7 EMA 3.510 / 3.660 / 2.664 / 3.359 = 실험 5와 같거나 조금 낮다(−0.001 / −0.000 / −0.002 / −0.001): **위상 항을 줄여도 이득이 없다.** 멤버 단독 실험 6 EMA 3.346 / 3.508 / 2.429 / 3.117.
  **MP-SENet 멤버의 현재 최선은 실험 6 EMA**(`weights/candidates/mpsenet_ft_esc_pdisc_metric02_ema.pt`). 각 실험은 seed 하나뿐이라 0.005 수준 차이의 seed 간 흔들림은 재지 않았다. torch-pesq 손실은 보류(사용자 결정). 제출 후보 교체와 다음 단계는 사용자 결정 대기.
- **5단계 잔향 증강과 제출 후보 교체**(2026-11-29, `results/stage5/report.md` 끝). 실험 8 `configs/mpsenet_ft_esc_pdisc_metric02_rir.json` = 실험 6 + 전체 항목의 30 %에 잔향(`se/rir.py` 영상법 방 응답 512개, RT60 0.2~0.6 s, 직접음 0번 표본, 목표 = 마른 clean; 검증 잔향 묶음과 다른 생성기). 38 epoch 중 28 선택, 선택 점수 3.050(EMA 3.046).
  앙상블 + PCS 0.5의 M 자리(validation / 새 잡음 / 어려운 / 저역): **실험 8 EMA 3.511 / 3.659 / 2.708 / 3.362** = 실험 6 EMA 대비 −0.004 / −0.005 / **+0.037** / −0.003. **reverb 1.806 → 1.992(+0.186)**, babble −0.031, SNR −0.2~−0.3 dB. 공개 가중치 앙상블 대비 +0.035 / +0.056 / +0.073 / +0.046.
  멤버 단독 3.329 / 3.470 / 2.574 / 3.090: **reverb 1.628 → 2.422(+0.79)**, babble −0.16, 잔향 없는 셋 −0.02~−0.04. 앙상블에서 +0.19만 남는 것은 M 비율이 0.3이고 L·F가 잔향을 못 지우기 때문(TF-Locoformer로 옮길 근거).
  **WiSE-FT(공개 가중치와 0.25 / 0.5 / 0.75 보간)는 앙상블에서 이득이 없다**: 실험 6·8 모두 공개 쪽으로 갈수록 내려간다(0.75에서 −0.005~−0.012). 단독으로는 실험 6 × 0.75가 +0.01~+0.02 높지만 앙상블에서는 낮다.
  **승자 = 실험 8 EMA, 제출 후보 = `weights/candidates/mix_lfm_mag_pcs05_ft_rir.pt`(78.18 MB), `weights/submission.pt`도 이 파일로 교체**(이전 = `mpsenet_esc_ep100.pt`). 히든 테스트에 잔향이 없다면 실험 6 EMA가 0.004쯤 낫다(되돌리려면 M 자리에 `mpsenet_ft_esc_pdisc_metric02_ema.pt`로 `make_ensemble.py`).
  교체 뒤 점검: 네트워크 없이 `denoise.py` 10개 처리, 이름·16 kHz·모노·48,000 표본·PCM_16 유지, NaN 없음, VM 출력과 16비트 최대 2단계 차, CPU 파일당 약 39초·GPU 약 0.8초, pytest 80개. **회차 기록(`evaluate.py --round 2`, `release.py`, 내역서)은 아직 안 했다.** 제출 때 README에 ESC-50 fold 1~4(학습), SEMamba 판별기(시작 가중치), 공개 가중치 세 개의 출처가 들어가는지 확인한다.
  청음 파일은 `results/listening/stage5_rir/`(git 제외). MP-SENet 튜닝은 여기서 끝, 다음은 TF-Locoformer와 새 구조(사용자 결정).
- **2회차 제출 준비**(2026-11-29, 사용자 결정): `weights/submission.pt` = `mix_lfm_mag_pcs05_ft_rir.pt`. `evaluate.py --round 2`(VM GPU, 로컬과 코드 지문 같음): **validation 3.511 / 13.46 dB, train 3.472 / 13.16 dB**(개선 폭 train +2.00, validation +2.12).
  `release.py`의 앙상블 재현 블록을 고쳤다(결합 방식·위상·PCS, 멤버별 시작 가중치·선택 근거·학습 설정·외부 데이터; `check_submission.py`는 멤버별 출처도 확인). README 본문의 "epoch 선택은 Validation만" 문장을 2회차에 맞게 수정. 내역서 `docs/ai_usage/round2.json`.
  **`check_submission.py`는 VM에서 돌린다**(사용자 지시: CPU 말고 GPU. 이 가중치는 CPU에서 파일당 약 39초): VM에 GitHub을 새로 clone한 폴더 + `docs/ai_usage/`·`docs/references.json` 복사 + `DATA_ROOT` + `--python`에 uv로 받은 Python 3.12(`~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12`).
- 히든 테스트(2회차, `mix_lfm_mag_pcs05_ft_rir.pt`): **3.1501**(사용자 전달 2026-12-01, `submissions.json`에 기록).
- **TAU 검증셋 첫 채점**(2026-11-29~30, 팀원 저장소 gaga00-gaga00/tiantian의 도구를 가져옴. TAU Urban Acoustic Scenes 2019 도시 소음 10장면, 학습에 쓴 적 없는 출처, ESC-50·Freesound와 무관). `data/tau/`(원래 SNR, 입력 1.754)·`data/taulow/`(−5/0 dB, 입력 1.135)는 VM에만 있다(원본 5묶음 8.7 GB 포함, 디스크 여유 6.6 GB). `samples.csv` sha256이 팀원 값과 같다(0246d225…, ccd82463…).
  제출 후보 `mix_lfm_mag_pcs05_ft_rir.pt`: **tau 3.595 / SNR 13.51 dB, taulow 2.618 / 10.29 dB**(−5 dB 2.246, 0 dB 2.955). 공개 가중치 앙상블 `mix_lfm_mag_pcs05.pt`: tau 3.562, taulow 2.577. 차이 **+0.033(95 % 구간 +0.018~+0.050, 116개 개선·48개 악화) / +0.041(+0.030~+0.055, 127·37)**: 이어 학습의 이득이 ESC-50이 아닌 잡음에서도 남는다(새 잡음에서는 +0.056이었다).
  tau는 validation(3.511)·새 잡음(3.659)과 같은 수준이라 처음 듣는 잡음 자체는 약점이 아니다. 약점은 낮은 SNR의 공항(taulow 1.90)·쇼핑몰(2.11)·보행자 거리(2.35)·도로(2.36)·지하철역(2.36), 강한 쪽은 버스(3.47)·지하철(3.19). 입력보다 나빠진 파일은 tau 0 %, taulow 0.6 %. `snrsweep`은 아직 만들지 않았다(사용자 결정: 나중에). `train.select_by`에는 tau를 넣지 않았다.
- **섞는 비율 다시 찾기**(2026-11-30, `tools/ratio_grid.py`, 표 `results/mix_study/ratio_report.md`): MP-SENet 멤버가 실험 8 EMA로 바뀐 뒤 처음으로 비율을 다시 찾았다(크기 평균 + L 위상 + PCS 0.5, 0.1 단위 36개 조합, 6종 검증셋).
  **비율 면이 평평해서 0.5/0.2/0.3을 그대로 둔다.** 최고 L0.4+F0.2+R0.4 = 기준 대비 validation +0.004 / 새 잡음 +0.003 / 어려운 +0.016 / 저역 +0.001 / tau 0.000 / taulow +0.002, SNR −0.1~−0.2 dB.
  어려운 +0.016은 전부 잔향 몫(reverb 1.992 → 2.075, babble −0.021). R을 0.7까지 올리면 reverb 2.253이지만 babble −0.09, tau −0.02.
  파일마다 최선의 비율을 clean을 보고 고른 상한 = 고정 비율 대비 +0.025(validation)~+0.07(어려운): 비율만 파일별로 바꾸는 스태킹의 천장이 낮다. `mix_study`의 멤버 출력에 R과 tau·taulow가 추가됐다(VM).
- **칸 단위(T-F) softmax 결합의 상한**(2026-12-01, `tools/ratio_grid.py --oracle`, 표 `results/mix_study/ratio_report.md` 뒷부분). 사용자 구상: 후처리 단계에서 고정 비율 대신 시간·주파수 칸마다 softmax 가중치로 멤버 크기를 섞는 "병렬 스태킹".
  clean을 보고 계산한 상한(칸마다 clean 크기를 세 멤버의 [최소, 최대]로 자름, L 위상, PCS 0.5): **validation 3.838(+0.326) / 새 잡음 3.956(+0.298) / 어려운 3.294(+0.586) / 저역 3.708(+0.345) / tau 3.899(+0.304) / taulow 3.063(+0.445)**, reverb 1.992 → 2.925.
  칸마다 한 멤버만 고르는 경우도 같은 값이다. clean 크기 + L 위상(크기만 고치는 방법의 상한)은 4.27~4.35(어려운 3.98). 상한일 뿐이고 실제 결합기의 이득은 재지 않았다. **후처리이므로 모델 작업 뒤 마지막 단계에 한다**(사용자 결정). 결합기 학습에는 세 멤버가 모두 본 적 없는 데이터가 필요하다(MP-SENet 멤버는 과제 train과 ESC-50 fold 1~4를 봤다).
- **6단계 준비: TF-Locoformer 이어 학습 경로**(2026-12-01, 로컬 구현, VM 미실행). 설정 `configs/tflocoformer_ft_6a.json`(6-A: 실험 8의 데이터 구성 + 잔향 20 %, 판별기 없음).
  손실 `tflocoformer`(`se/losses.py`: 압축 크기 0.9 / 위상 0.3 / 압축 복소 0.2 / 파형 L1 0.2, STFT 400/100, fp32, 일관성 항 없음)는 `alpha * 출력`을 clean과 비교한다. alpha = clean에 맞추는 최소제곱 배율(기울기 없음, [0.5, 3.0], 무음이면 1.484)이라 손실이 출력 음량을 건드리지 않는다(추론·앙상블의 `level="proj"` 관례 유지). epoch마다 `alpha_db`·`out_rms`가 `history.csv`에 남는다.
  새 설정(`se/config.py`): `train.freeze`(이름 접두사, 예 `["separator.conv"]`; 학습 범위는 모델 설정이 아니다. 기본은 위치 주파수 32개만 빼고 전부 학습 = 14,973,314개), `scheduler: cosine` + `warmup_steps`, `grad_clip`, `accum_steps`(스케줄·EMA는 optimizer step 기준), `grad_checkpoint`, `watch`(기록 전용 묶음: tau·taulow·hard:babble 등, `select_by`와 겹치면 오류, 난수 흐름도 건드리지 않음), `expect_epoch0` + `expect_tolerance`(0 epoch 점수가 기대값과 다르면 첫 step 전에 중단).
  `python train.py --config C --dry-steps N [--dry-files K --dry-grad-steps G]`: 실행 폴더·채점 없이 N step, 항별 값·비중·기울기, alpha, 출력 RMS, step 시간, GPU 메모리를 찍는다(K > 0이면 같은 train 파일 K개 반복 = 과적합 확인).
  로컬 드라이런(CPU, train 파일 2개, 2초): 6-A 그대로 6 step에서 항별 비중 mag 2 % / **pha 91 %** / com 6 % / time 1 %, 가중 기울기 크기 0.17~0.39 / **0.86~0.90** / 0.24 / 0.026, 전체 0.95~1.05(제한 5.0에 안 걸림). warmup 4로 줄인 24 step 과적합: 손실 0.893 → 0.757(−15.2 %, 매 step 감소; mag −23 %, pha −14 %, com −29 %, time −11 %), alpha +3.34 → +3.58 dB, 출력 RMS −2.8 %.
  남은 확인: 0 epoch 대조(3.297 / 3.424)는 VM에서 학습 시작 때 실제로 걸린다. alpha가 조금씩 올라가는 경향(24 step에 +0.24 dB)은 본학습 기록에서 지켜본다(`level="proj"`의 제한은 1.35~1.65배 = 2.6~4.3 dB). 배치 2 × 누적 2는 L4 메모리를 재기 전의 임시값.
- **6-A 시운전(VM, 2026-12-01, 본학습은 하지 않음)**. `train.py --epoch0-only`: 0 epoch **validation 3.2971 / 새 잡음 3.4235**(기대 3.297 / 3.424, 통과), newlow 2.702, tau 3.364, babble 3.156, 5묶음 채점 303초. VM pytest 99개 통과.
  L4 실측(실제 배치, fp32; 구간 / 배치 / 체크포인팅 → 피크 VRAM, step당): 2초 / 2 / 끔 → **15.45 GB, 1.4초**(1 epoch 648 step 약 15분), 2초 / 4 / 끔 → 메모리 부족, 2초 / 4 / 켬 → 6.35 GB, 3.6초(약 19분), 2초 / 8 / 켬 → 12.43 GB, 7.2초(약 19분), 2초 / 16 / 켬 → 부족, 3초 / 2 / 끔 → 부족, 3초 / 4 / 켬 → 9.36 GB, 5.5초(약 30분), 3초 / 8 / 켬 → 18.47 GB, 10.9초(약 29분). 체크포인팅은 메모리를 약 1/5로 줄이고 표본당 시간은 약 1.3배. 매 epoch 채점(EMA 포함)이 약 10분 더 든다.
  실제 배치의 항별 비중(배치 4): pha 70~90 %, 가중 기울기 pha 0.83~2.60 / mag 0.22~0.89 / com 0.18~0.59 / time 0.02~0.06. 80 step 중 기울기 크기가 5를 넘은 것 3번(최대 17.0). alpha는 배치마다 +0.67~+4.37 dB(낮은 SNR 항목에서 작다), 20 step 평균 2.48 → 2.74 → 2.80 → 3.08 dB(warmup 중이라 가중치는 거의 안 움직였고 배치 구성의 영향이 크다).
- **ZipEnhancer 제로샷**(2026-12-01, ModelScope `iic/speech_zipenhancer_ans_multiloss_16k_base`, Apache-2.0, 2.04M, DNS Challenge 2020만으로 학습, 공식 파이프라인 그대로, VM의 `~/zipenv`; 이 저장소에는 넣지 않았다): **validation 3.080 / 새 잡음 3.256 / tau 3.155 / taulow 2.212 / 어려운 2.277(lowsnr 2.24, newlow 2.49, babble 2.79, reverb 1.59) / 저역 2.875**. 공개 모델 중 SEMamba와 함께 가장 낮은 쪽이다(TF-Locoformer 3.297 / 3.424 / 어려운 2.463).
  validation의 broadband_noise(10개) 2.396, hf_channel(4개) 2.610: 제출 앙상블(2.757 / 2.784)보다 낮아 그 약점을 메우지 못한다. 출력 음량이 달라 SNR은 2.8 dB로 나온다(PESQ와 무관). 파일별 점수는 로컬 `runs/_transfer/trial_results.tgz`.
- VM 디스크(2026-12-01): 탈락 실험 4개(lowsnr, esc_zeroth, nodisc, pha01)의 epoch 가중치와 섞기 연구 멤버 출력(`runs/mix_study/<split>/*.npy`, 점수 JSON은 유지)을 지워 여유 37 GB. 멤버 출력이 다시 필요하면 `mix_study.py dump`로 만든다.
- **RunPod 이주**(2026-12-01, 사용자 결정): Network Volume `se-data`(50 GB, **EU-RO-1**, ID `b32brbvrsp`, 월 $3.50) + Pod `se-4090`(RTX 4090 24 GB, Secure On-Demand $0.89/hr, 템플릿 PyTorch 2.8 / CUDA 13.2 / Ubuntu 24.04, Python 3.12). Network Volume은 Secure Cloud 전용이고 그 데이터센터에 묶인다(이날 4090 재고 High는 EU-RO-1뿐, 5090은 전 데이터센터 재고 없음).
  저장소는 `/workspace/smqptlzrjf`(GCP VM의 저장소 폴더 전체 16 GB를 rsync, 파일 11,612개 체크섬 차이 0; **Zeroth 원본 10 GB와 VM의 `.venv`는 옮기지 않았다**, VM 홈의 스크립트·로그는 `/workspace/gcp_home`). 접속: 로컬 `ssh runpod`(`~/.ssh/config`, 키 `~/.ssh/runpod_ed25519`; Pod를 새로 띄우면 IP·포트를 고친다).
  **가상환경은 네트워크 저장소에 두지 않는다**: `/workspace`에 두면 `import torch`가 38초(로컬 디스크 2.4초). `/workspace/install_env.sh`가 `/opt/se-venv`(컨테이너 디스크, Pod를 지우면 사라짐)에 설치하고 저장소의 `.venv`를 그쪽 링크로 만든다 → **새 Pod마다 `bash /workspace/install_env.sh` 한 번**(약 3분). torch 2.15.0+cu132, numpy 2.5.5, scipy 1.18.1(GCP VM은 torch 2.14.1 / Python 3.10이었다).
  확인: pytest 99개 통과, 6-A 0 epoch **validation 3.2971 / 새 잡음 3.423 / newlow 2.702 / tau 3.364 / babble 3.156**(L4 값과 같음). 6-A 그대로(2초 / 배치 2 / 체크포인팅 끔) **step당 0.4초, 피크 15.75 GB**(L4 1.4초의 약 3.5배 빠름, 1 epoch 648 step 약 4.5분 + 채점). GCP VM `se-l4`는 정지 상태로 남겨 두었다(디스크 100 GB 유지).
  Pod는 콘솔에서 **Stop**으로 멈춘다(정지 중 요금 $0, Volume 요금만; `/workspace` 밖은 지워지므로 다시 켜면 `install_env.sh`부터). 다시 켤 때 그 장비의 GPU가 비어 있어야 하고, 없으면 같은 Volume으로 새 Pod를 배포한다.
- **6-A 본학습**(2026-12-02, 새 Pod `se-4090-migration` `nv734orhtipc2q`, 표 전체 `results/stage6/report.md`). 사용자 결정: 잔향 20 %, 2초, 손실 그대로, 코사인 30 epoch 기준, `patience` 8, **epoch별 가중치는 남기지 않음**(`best`·`best_ema`·`last`만), `tools/guard_run.py`로 실행(alpha_db 2 epoch 연속 4.2 초과 또는 2.6 미만, validation·새 잡음이 0 epoch보다 0.05 이상 낮은 상태 3 epoch, NaN이면 중단).
  **15 epoch에서 조기 종료, raw·EMA 모두 7 epoch 선택**(98.5분, epoch당 약 6.5분, 감시 조건에는 안 걸림). 멤버 단독(validation / 새 잡음 / newlow / tau / babble): 0 epoch 3.297 / 3.423 / 2.702 / 3.364 / 3.156, raw 3.403 / 3.564 / 2.784 / 3.444 / 3.171, **EMA 3.413 / 3.582 / 2.801 / 3.454 / 3.247**(+0.116 / +0.159 / +0.099 / +0.090 / +0.091; validation 짝 차이 95 % 구간 +0.071~+0.165). train 3.490(공개 3.083): train +0.41 대 validation +0.11.
  처음 듣는 잡음 쪽은 5~7 epoch가 최고이고 그 뒤 내려가며 validation만 계속 오른다. babble은 EMA 4 epoch 3.289가 최고, 이후 하락(raw 14 epoch 3.032). alpha_db 3.13 → 3.80 → 3.31(7 epoch) → 4.07(14 epoch): 뒤로 갈수록 출력이 작아진다. broadband_noise 2.506 → 2.608, hf_channel 2.583 → 2.640(EMA). tooth_brushing 1개가 −1.02.
  **앙상블 L 자리 점수(채택 기준), 어려운 전체·저역·taulow, 위상 진단, WiSE-FT는 아직 재지 않았다.** 가중치는 Pod `runs/20261202-081818_tfloco_6a/`와 로컬 같은 경로(git 제외)에 있고 `weights/candidates/`에는 아직 넣지 않았다.
  Pod의 저장소 폴더에는 git 기록이 없어 바뀐 파일은 scp로 넣는다. 직접 SSH 주소는 프록시(`<pod>-…@ssh.runpod.io`, `-tt` 필요)로 들어가 `$RUNPOD_PUBLIC_IP`·`$RUNPOD_TCP_PORT_22`를 읽으면 나온다. 옛 Pod `se-4090`(`9hj7hwc2koufrz`)은 정지 상태로 남아 있다.
- **6-A 후속 로컬 점검**(2026-12-02, `results/stage6/report.md` 뒷부분). tooth_brushing 1개의 −1.02는 **120 Hz 아래의 짧은 충격음(2.10~2.20초)을 이어 학습한 가중치가 그대로 통과시킨 것**이다(공개 가중치는 그 대역을 항상 −20 dB로 누른다). EMA 출력의 0~300 Hz만 공개 것으로 바꾸면 3.847로 회복. 과억제·음량·위상 문제가 아니고 WiSE-FT 0.5 / 0.7 / 0.85로도 줄지 않는다(2.77~2.78).
  WiSE-FT 후보 `runs/wise/tfloco_6a_ema_{0.5,0.7,0.85}.pt`. L 자리 채점 도구 `tools/stage6_score.py`(멤버 이름 L = 공개, E = EMA, A = raw, X/Y/Z = 보간, F, R; 단독·위상 진단·앙상블 + PCS 0.5·팀원 후처리 호환) → `results/stage6/l_slot.md`, Pod용 실행 스크립트는 로컬 `runs/_transfer/6a/run_stage6_score.sh`. **아직 실행 전.**
  모델 비교표에 6-A가 빠졌던 이유: 비교표는 `evaluate.py`가 돈 장비의 `results/model_board.csv`에만 줄이 붙는다. 다른 장비에서 채점한 실행은 `results/runs/<실행>/`을 가져온 뒤 `python tools/model_board.py --add <실행>`으로 넣는다.
  `configs/drafts/mpsenet_ft_zeroth_babble.json`은 초안이다(읽히지 않는 키 포함, babble 풀·`remix_recipes` 코드 필요, TAU는 넣지 않음).
- **6-A L 자리 채점**(2026-12-02, Pod `hucj9bwfn5ur6i`, 표 전체 `results/stage6/l_slot.md`, 요약 `results/stage6/report.md` 끝). 후보 E = 7 epoch EMA, A = raw, X / Y / Z = 공개와 EMA의 보간 0.5 / 0.7 / 0.85. 앙상블(후보 0.5 + F 0.2 + R 0.3, 크기 평균 + 후보 위상 + PCS 0.5; validation / 새 잡음 / 어려운 / 저역 / tau / taulow):
  공개 L(현재 제출) 3.511 / 3.659 / 2.708 / 3.362 / 3.595 / 2.618(reverb 1.992, babble 3.306), **E 3.531 / 3.676 / 2.836 / 3.376 / 3.594 / 2.636**(reverb **2.474**, babble 3.292), **X 3.537 / 3.688 / 2.751 / 3.393 / 3.618 / 2.643**(reverb 2.075, babble 3.335), Y 3.537 / 3.687 / 2.791 / 3.393 / 3.613 / 2.646(reverb 2.236), Z 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643(reverb 2.386). raw는 모든 곳에서 EMA 이하.
  단독 이득(+0.09~+0.24)은 앙상블에서 +0.02 안팎으로 줄고, 잔향만 크게 남는다(E 어려운 +0.127, 구간 +0.109~+0.147). E는 tau −0.001·babble −0.014. 보간 X·Y는 잔향 없는 묶음 전부에서 E보다 낫고 6종 모두 구간이 0 위(+0.018~+0.031)지만 잔향 이득은 비율만큼만 남는다. broadband_noise·hf_channel은 앙상블에서 +0.01~+0.03.
  위상: 새 위상이 옛 위상보다 낫다(새 크기 + 옛 위상 −0.012~−0.029). 저역 검증셋도 오른다(tooth_brushing의 저역 충격음은 일반적 약점이 아님). 팀원 후처리(PCS 0.418 + EQ, 조정 없음)를 얹어도 순서는 같고 차이는 줄어든다(X 6종 모두 0 위, E는 tau −0.012).
  비율은 다시 찾지 않았다. **제출 후보는 아직 그대로다(L 자리 교체와 후보 선택은 사용자 결정 대기).** 멤버 출력은 Pod `runs/mix_study/`(L, A, E, X, Y, Z, F, R), 파일별 점수는 로컬 `runs/mix_study/scores_stage6/`.
- **L 자리 후보 = 보간 0.85**(사용자 결정 2026-12-02): `runs/wise/tfloco_6a_ema_0.85.pt`(공개 0.15 + 6-A EMA 0.85, 로컬·Pod, git 제외). 앙상블 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643, reverb 2.386. **제출 후보는 아직 2회차 그대로**: 3회차(12-06 예정)는 M 추가 학습과 주파수 대역별 앙상블 비율 탐색까지 마친 뒤 한 번에 교체한다. 후처리는 PCS 0.5만, **EQ는 3회차에 넣지 않는다**(사용자 결정).
- **MP-SENet babble 실험 준비**(2026-12-03, 학습 전, `results/stage6/report.md` 끝). `configs/mpsenet_ft_babble.json`: 실험 8 EMA에서 시작, 전체 항목의 18 %가 과제 말소리 + Zeroth 배경 말소리(SNR 5~15 dB), 나머지 82 %는 실험 8의 비율(녹음 40 / train 잡음 재혼합 21 / ESC-50 21), 잔향 30 %. Zeroth는 잡음으로만 쓰고 TAU는 쓰지 않는다. lr 5e-5, 최대 30 epoch, patience 8, min_delta 0.003, 선택 새 잡음 + newlow, watch tau·hard:babble·hard:reverb, 매 epoch 가중치 저장(채택은 앙상블 M 자리 점수로).
  새 코드: `tools/make_babble.py`(음성 풀 105명 중 3~8명을 겹친 2,000개 → `data/external/zeroth/babble_noise_16k.npy`, 잡음 풀 이름 `babble_zeroth`; 어려운 검증셋 babble 화자 10명 = `se.data.HELD_OUT_ZEROTH_SPEAKERS`는 도구와 로더가 거부), `data.remix_recipes`(재혼합 항목별 {share, speech: course|zeroth, noise: train|esc50|babble_zeroth, snr_db}, `external_noise`·`external_speech`와 함께 쓰면 오류), `--dry-steps`가 판별기 설정에서도 동작(시간·메모리만). 제출에 쓰게 되면 README 외부 데이터 표에 Zeroth-Korean(배경 말소리) 줄을 넣는다.
  Pod(`9cefwojh4sji6v`) 점검: Zeroth 풀 6,096개·105명 그대로, babble 풀 생성, pytest 114개, 시운전 step당 0.30초·피크 13.57 GB·1 epoch 약 1.6분(채점 제외). 실행 스크립트는 로컬 `runs/_transfer/babble/run_babble.sh`(`check` | `train`, Pod `/workspace/`). `configs/drafts/mpsenet_ft_zeroth_babble.json`은 이 설정으로 대체된 옛 초안이다.
- **MP-SENet babble 실험 결과**(2026-12-03, Pod `9cefwojh4sji6v`, 실행 `20261202-151258_mpsenet_ft_babble`, 표 `results/stage6/report.md` 끝): **8 epoch 조기 종료, 선택 = 0 epoch(실험 8 EMA 그대로)**, 21.8분(epoch당 약 2.7분). 단독 점수(validation / 새 잡음 / newlow / tau / taulow / babble / reverb): 0 epoch 3.329 / 3.470 / 2.623 / 3.352 / 2.347 / 2.844 / 2.422, 4 epoch raw 3.316 / 3.469 / 2.601 / 3.349 / 2.346 / **3.046** / 2.356, 8 epoch EMA 3.309 / 3.462 / 2.595 / 3.339 / 2.336 / **3.022** / 2.378.
  **babble 묶음만 +0.18~+0.20 오르고 나머지는 전부 같거나 조금 낮다**(reverb −0.04~−0.07, newlow −0.02~−0.03). tau·taulow(사람 말소리가 깔린 장면 포함)는 오르지 않아, babble 이득이 같은 Zeroth 낭독 음성에 맞춘 몫일 수 있다. 실험 8은 raw 기준 수렴, EMA는 epoch당 +0.001로 느려지던 중이었다.
  **앙상블 M 자리 점수는 아직 재지 않았다**(채택 기준). epoch별 가중치는 Volume의 실행 폴더에만 있다(로컬에는 history·summary·best.pt). `taulow`를 이 설정의 watch에 추가했다.
  Pod 자동 정지: `run_babble.sh`의 종료 훅이 모든 종료에서 정지시키고, 로컬 감시의 신호가 30초 끊기면 내려받기를 기다리지 않는다. 이번에는 내려받는 동안 신호를 보내지 않아 `best_ema.pt`를 받기 전에 정지됐다 → 다음에는 내려받기와 신호를 따로 돌린다.
- **7단계: M 확정·비율 탐색·제출 경로 일치 검증**(2026-12-03, Pod `qtgxa4n58kkqw9`, `tools/stage7.py`, 표 `results/stage7/mslot.md`·`ratio.md`). 앙상블 = L(보간 0.85) 0.5 + F 0.2 + M 0.3, 크기 평균 + L 위상 + PCS 0.5, EQ 없음.
  - **M = 실험 8 EMA로 확정**(자동 판정: validation·tau·taulow·reverb에서 구간 전체가 0 아래면 탈락, babble 이득의 구간이 0 위여야 채택). 후보 babble 4 raw / babble 8 EMA / 둘의 0.5 보간은 앙상블에서 babble +0.045 / +0.044 / +0.031(구간 0 위)이지만 **reverb −0.023 / −0.015 / −0.011(구간 전체가 0 아래, 164개 중 155개 악화)**로 모두 탈락. 나머지 묶음은 ±0.005 이내. babble 실험은 여기서 닫는다.
  - **비율은 0.5 / 0.2 / 0.3 그대로, 대역별 비율은 쓰지 않는다.** 목적함수는 validation·tau·taulow만(새 잡음·어려운·저역은 모니터링), OOF는 validation 화자 5명 기준(6종 검증셋이 모두 같은 validation 발화 164개라 파일 단위로 나누면 샌다). 전역 36개 중 전체 데이터 최고가 기준 그 자체(2위 L0.6+F0.2+M0.2 −0.0005), OOF − 기준 −0.001. 3대역(0~300 / 300~3400 / 3400~8000 Hz, 대역마다 중심 또는 한 멤버 쪽 0.2 기울임, 64개)도 최고가 중심 그 자체이고 다섯 폴드 모두 중심을 골랐다. 비율 면이 평평하다는 11-30의 결론이 L·M이 바뀐 뒤에도 같다.
  - **제출 경로 일치**: 결정대로 만든 앙상블 파일(`make_ensemble.py`, L에 `level=proj`)을 `se.inference.enhance`(denoise.py가 부르는 함수)로 돌린 결과와 채점 경로(저장된 멤버 출력 + `stage7.mix`)가 validation 5개에서 **16비트 최대 1단계 차, PESQ 소수 넷째 자리까지 같음**(비트 단위 동일은 아님: float32 대 float64). pytest에도 작은 모델로 같은 대조(전역·3대역)와 음량 보정 수식 대조가 있다.
  - **3회차 후보 파일**: 로컬 `runs/_transfer/stage7/mix_r3_candidate.pt`(78.17 MB, git 제외) = `tfloco_6a_ema_0.85.pt`(level proj) 0.5 + MossFormerGAN 0.2 + 실험 8 EMA 0.3, 크기 평균 + L 위상 + PCS 0.5. 점수(validation / 새 잡음 / 어려운 / 저역 / tau / taulow): **3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643**(reverb 2.386, babble 3.312), 현재 제출(2회차) 3.511 / 3.659 / 2.708 / 3.362 / 3.595 / 2.618. **`weights/submission.pt`는 아직 2회차 그대로**(교체는 사용자 결정). 제출하려면 L 가중치(`runs/wise/tfloco_6a_ema_0.85.pt`)를 `weights/candidates/`에 넣고 README에 6-A 학습 설정·보간 출처가 들어가는지 확인한다.
  - 새 코드: `se/bands.py`(3대역 마스크), `Ensemble`의 `band_weights`(주지 않으면 이전과 같음), `make_ensemble.py --band-weights`. Pod 정지: 로컬이 내려받는 동안에도 신호를 따로 보내고, 완료 표시 뒤 로컬이 바로 정지시킨다(Pod 쪽 백업은 완료 표시 30초 뒤 또는 신호 120초 단절). 이번에 정상 동작했다(결과 묶음·후보 파일·babble `best_ema.pt` 모두 수신).
- **공식 기준 가중치 교체**(2026-12-03, 사용자 결정): `weights/submission.pt` = 7단계에서 검증한 `mix_r3_candidate.pt`(81,970,635 B = 78.17 MB, sha256 c6b22378…61703) = `tfloco_6a_ema_0.85.pt`(level proj) 0.5 + MossFormerGAN 0.2 + 실험 8 EMA 0.3, 크기 평균 + L 위상 + PCS 0.5. 이전 것(2회차, sha256 a927dd9d…, `weights/candidates/mix_lfm_mag_pcs05_ft_rir.pt`와 같은 파일)은 `weights/backups/submission_prev.pt`(git 제외). L 가중치 두 개를 저장소에 넣었다: `weights/candidates/tfloco_6a_ema.pt`(6-A 7 epoch EMA), `tfloco_6a_ema_0.85.pt`(보간).
  스모크 테스트: `denoise.py`(CPU)로 validation 3개 → 3개 모두 처리, 16 kHz·모노·48,000 표본·PCM_16, NaN 없음, PESQ 1.28 → 4.47 / 1.18 → 3.20 / 1.67 → 4.32.
  **남은 것**: (1) 앙상블 파일 안의 L 멤버 경로 문제는 같은 날 재조립으로 해결했다(아래 "제출 가중치 재조립"). (2) **모델 비교표에는 아직 없다**: `evaluate.py --split all`이 GPU에서 돌아야 한다(6-B Pod 스크립트의 첫 단계에 넣음). (3) main의 README 재현 블록은 3회차 기록 전까지 2회차 내용이다(태그 `submission-2`는 그대로).
- **6-B 준비**(2026-12-03, 학습 전). `configs/tflocoformer_ft_6b.json`: 6-A EMA(`weights/candidates/tfloco_6a_ema.pt`)에서 시작, 6-A 대비 두 가지를 함께 바꾼다(사용자 요청): **(1) metric 판별기**(SEMamba 공개 판별기에서 시작, 생성기 항 0.05) + 워밍업, **(2) wide 잡음 30 %**. 잔향 20 % 유지. lr 2e-5, 코사인 12 epoch, patience 5, min_delta 0.003, 매 epoch raw·EMA 저장, 선택 새 잡음 + newlow, watch tau·taulow·babble·reverb, 0 epoch 기대값 3.413 / 3.582.
  - 데이터(전체 항목 중): 녹음 그대로 40 %, train 잡음 재혼합 15 %, ESC-50 fold 1~4 15 %, **train_wide 12 %**(train 잡음 중 wide 348개), **esc50_wide 9 %**(ESC-50 fold 1~4 중 452개), **synth_wide 9 %**(항목마다 만드는 정상 합성 잡음: 기울기 ±6 dB/oct, 고역, 채널 대역), wide는 SNR −5~15 dB.
  - **wide의 정의**(`se/data.py` `WIDE_LIMITS`, `noise_profile`·`is_wide`): 평탄도 0.3 이상, 또는 3.5 kHz 위 에너지 비중 0.3 이상, 또는 말소리 대역의 정상 잡음(프레임 레벨 표준편차 1 dB 이하 + 300~3400 Hz 비중 0.5 이상 + 평탄도 0.05 이상). **hf_channel은 고주파 잡음이 아니다**(3.5 kHz 위 에너지 0.6 %, 300~3400 Hz에 97 %, 단파 무선 채널 잡음): 고역 기준으로는 하나도 안 잡혀 셋째 기준을 넣었다. train의 broadband_noise 73개·hf_channel 37개가 전부 선별된다.
  - 새 학습기 `MetricTermsTrainer`(`se/trainers.py`): 항 이름이 있는 손실(tflocoformer) + 판별기. 누적·기울기 제한·코사인·EMA는 그대로, 판별기 입력은 clean과 alpha × 출력의 압축 크기. `train.disc_warmup_batches`(생성기 첫 step 전에 판별기만 학습, 6-B는 324 = 반 epoch), `train.metric_ramp_batches`(생성기 항을 0에서 선형 증가, 648 = 1 epoch), `train.disc_lr`(5e-5). `--dry-steps`는 판별기가 있으면 시간·메모리 방식으로 돈다.
  - 로컬 확인: pytest 132개, CPU 2 step 시운전(손실·판별기·ramp 값 정상). Pod 스크립트 로컬 `runs/_transfer/6b/run_6b.sh`(`check` = 파일·테스트·5 step 시운전, `train` = 새 제출 가중치의 비교표 채점 → `guard_run.py` 학습 → 묶음 → 정지; 정지는 7단계 방식). 한 번에 두 가지를 바꾸므로 결과가 좋아도 어느 쪽 몫인지는 가르지 못한다.
- **6-B 첫 실행**(2026-12-03, Pod `1iap54we1osdvp`, `results/stage6/report.md` 끝). 사용자 결정으로 6-B를 두 실험으로 나눴다(각각 6-A 대비 하나만 바꿈, 시작 가중치 6-A EMA·일정 같음): `configs/tflocoformer_ft_6b_disc.json`(metric 판별기만)과 `configs/tflocoformer_ft_6b_wide.json`(wide 잡음 30 %만, 판별기 없음). 합친 설정 `tflocoformer_ft_6b.json`은 지웠다.
  - **disc**(`20261203-033416_tfloco_6b_disc`): **6 epoch에서 감시 조건으로 중단**(alpha_db 3.44 → 3.58 → 3.86 → 4.10 → 4.27 → 4.34, 2 epoch 연속 4.2 초과 = 출력이 계속 작아진다), 47분. raw 3 epoch 선택(선택 점수 3.206, 0 epoch 3.192), EMA 5 epoch(3.198).
    단독(validation / 새 잡음 / newlow / tau / taulow / babble / reverb): 0 epoch 3.413 / 3.582 / 2.801 / 3.454 / 2.485 / 3.247 / 2.240, **raw 3 epoch 3.433 / 3.600 / 2.812 / 3.468 / 2.508 / 3.180 / 2.259**, EMA 6 epoch 3.422 / 3.583 / 2.810 / 3.439 / 2.502 / 3.204 / 2.284.
    이득은 raw 기준 +0.01~+0.02(epoch 간 흔들림 수준), EMA는 +0.00~+0.02이고 tau −0.015, **babble −0.04~−0.07**, reverb +0.02~+0.04. train PESQ는 3.23 → 3.31로 계속 오른다. 판별기 항은 0.183 → 0.162로 줄었다. **이대로는 채택 근거가 없다**(앙상블 L 자리 점수는 재지 않았다). epoch별 가중치는 Volume에 있다.
  - **wide 첫 시도는 돌지 못했다**(`20261203-042816_tfloco_6b_wide`, CUDA 메모리 부족). 원인: 감시 도구가 disc 학습 프로세스만 멈춰 GPU 메모리 17.9 GB가 잡힌 채 다음 실행이 시작됐다(남은 프로세스는 로그에서 직접 확인하지 못했고 학습의 보조 프로세스로 추정). **고침**: `tools/guard_run.py` `stop_tree`(학습을 별도 세션으로 띄우고 프로세스 그룹 전체를 종료, 테스트는 POSIX에서만 돈다), Pod 스크립트는 각 실행 전에 GPU가 비었는지 확인하고 끝난 단계는 건너뛴다.
  - **wide 재실행**(같은 날, Pod `39rxnpoaxajp60`, `20261203-052015_tfloco_6b_wide`): **5 epoch 조기 종료, 선택 = 0 epoch(6-A EMA 그대로)**, 감시 조건에는 안 걸림(alpha_db 3.42 → 3.66).
    단독(validation / 새 잡음 / newlow / tau / taulow / babble / reverb): 0 epoch 3.413 / 3.582 / 2.801 / 3.454 / 2.485 / 3.247 / 2.240, raw 5 epoch 3.419 / 3.577 / 2.796 / 3.434 / 2.480 / 3.196 / 2.239, EMA 5 epoch 3.415 / 3.572 / 2.796 / 3.425 / 2.478 / 3.205 / 2.255.
    **모든 묶음이 0 epoch와 같거나 조금 낮다**(새 잡음 −0.005~−0.03, tau −0.02~−0.065, babble −0.04~−0.10). wide 잡음 30 %는 이득이 없다. validation의 broadband_noise·hf_channel 범주별 점수는 재지 않았다(자동 채점은 선택된 0 epoch 가중치로 돌았다; epoch별 가중치는 Volume에 있다).
    reverb는 wide에서 오르지 않았다(+0.00~+0.015) → disc의 reverb +0.02~+0.04는 판별기 쪽 몫일 가능성이 있다(seed 하나, 흔들림 수준).
  - **6-B 결론: 두 변경 모두 6-A EMA를 넘지 못했다. L 자리는 보간 0.85 그대로다.**
  - 새 제출 가중치의 비교표 채점(`mix_r3`): **validation 3.536 / 13.82 dB, train 3.579 / 13.69 dB, 새 잡음 3.683 / 14.20 dB**(7단계 값과 같음). 모델 비교표에 `mix_r3`·`tfloco_6b_disc` 추가.
- **제출 가중치 재조립**(2026-12-03): `weights/submission.pt`를 `weights/candidates/` 경로의 멤버로 다시 만들었다(`weights/candidates/mix_r3.pt`와 같은 파일, 81,949,735 B = 78.15 MB, sha256 c9fc3075…). 이전 파일(c6b22378…, 로컬 `runs/_transfer/stage7/mix_r3_candidate.pt`)과 텐서 1,486개·모델 설정이 모두 같고, 달라진 것은 `meta`의 L 멤버 경로(`runs/wise/…` → `weights/candidates/tfloco_6a_ema_0.85.pt`)뿐이다. `denoise.py`(CPU) validation 3개 처리 확인. 채점 기록·비교표의 `mix_r3` 줄은 이전 지문(c6b22378b4fe)으로 남아 있다(3회차 `evaluate.py --round 3`이 새 지문으로 다시 적는다).
  만드는 명령: `python tools/make_ensemble.py --members weights/candidates/tfloco_6a_ema_0.85.pt weights/pretrained/mossformergan_se16k.pt weights/candidates/mpsenet_ft_esc_pdisc_metric02_rir_ema.pt --weights 0.5 0.2 0.3 --member-set 0:level=proj --combine mag --phase-member 0 --pcs 0.5 --out weights/candidates/mix_r3.pt`
- **BSRNN 도입 검토**(2026-12-03, 문헌·공개 자료 조사만, 채점하지 않음): 공식 코드·가중치는 없다. 조건에 맞는 공개 가중치는 ESPnet `wyz/vctk_dns2020_whamr_bsrnn_medium_noncausal`(CC BY 4.0, 16.9M, 67.8 MB, VCTK+DEMAND·DNS-2020·WHAMR! 약 157시간) 하나이고, 모델 카드의 DNS-2020 no-reverb PESQ-WB가 3.34다(같은 시험셋의 발표값: TF-Locoformer 3.72, MP-SENet 3.62, MossFormerGAN 3.57; 논문의 3.45~3.53짜리 가중치는 공개되지 않았다). 카드의 잔향·불일치 조건 점수도 낮다(WHAMR! 2.34, REVERB 2.19, CHiME-4 1.66). URGENT 2026 기준 모델의 BSRNN은 151 MB라 한도를 넘는다.
  **직접 채점**(같은 날, 사용자 요청 "채점만 해보기"): ESPnet 코드를 `se/arch/bsrnn.py`로 옮겼다(모델 이름 `bsrnn`, 텐서 688개 strict 로드, 16.89M; ESPnet 패키지와의 출력 대조는 하지 못했다). 출력이 입력보다 약 24배(27.5 dB) 커서 `level="proj"`(배율 0.038~0.047 제한)를 넣었다. 지연 0. 로컬 CPU(파일당 1.3초), 16비트 출력:
  **validation 2.562 / SNR 15.94 dB, 새 잡음 2.645 / 17.17 dB, 저역 2.271**(esc_low 2.494, synth_low 2.686, esc_low_snr 1.634). 어려운·tau는 재지 않았다(로컬에 데이터 없음). 공개 모델 중 가장 낮다(SEMamba 3.085 / 3.233 / 2.791, ZipEnhancer 3.080 / 3.256 / 2.875, TF-Locoformer 3.297 / 3.424 / 3.131). 가중치는 로컬 `runs/trial/bsrnn_espnet_medium{,_proj}.pt`(git 제외)에만 있다. 반정밀도(float16) 저장은 파일 8개에서 PESQ 차이 0.002 이하.
  **앙상블 채점**(같은 날, Pod `39rxnpoaxajp60`, 7단계 채점 경로, 표 `results/bsrnn_trial.md`, 파일별 점수 로컬 `runs/mix_study/scores_bsrnn/`, 스크립트 `runs/_transfer/bsrnn/bsrnn_score.py`; 멤버 이름 K). 단독 6종: 2.562 / 2.646 / 1.876 / 2.271 / tau 2.579 / taulow 1.691(reverb 1.660, babble 2.299). 기준(Z 0.5 + F 0.2 + R 0.3 + PCS 0.5) 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643 대비:
  K 0.1 추가(나머지 비례 축소) −0.011 / −0.022 / −0.016 / −0.016 / −0.006 / −0.009, K 0.2 추가 −0.031 / −0.050 / −0.039 / −0.040 / −0.018 / −0.026, K 0.3 추가 −0.059 / −0.084 / −0.067 / −0.071 / −0.039 / −0.051, F 대신 K −0.030 / −0.046 / −0.027 / −0.037 / −0.025 / −0.036, R 대신 K −0.070 / −0.093 / −0.092 / −0.083 / −0.047 / −0.068. **6종 모두 95 % 구간 전체가 0 아래이고 비율을 올릴수록 더 내려간다.** 유일한 이득은 F 대신 K일 때 reverb +0.024(구간 +0.011~+0.036)뿐이고 같은 구성의 newlow는 −0.084다. **채택하지 않는다.** 이식 코드(`se/arch/bsrnn.py`, `MODELS`의 `bsrnn`, `tests/test_bsrnn.py`)는 기록용으로 남긴다(사용자 결정 2026-12-03, SEMamba와 같은 취급). README "사용한 공개 코드" 표에 출처·라이선스·불채택 사유를 적었다. 추가 패키지는 필요 없다.
- **모델 체급을 올릴 방법 문헌 조사**(2026-12-03, 조사 에이전트 3개의 보고, Claude가 원문을 다시 열어 확인하지는 않았다; 아무것도 실행하지 않음). 요지:
  (1) **TF-Locoformer(DNS-2020 PESQ-WB 3.72)보다 발표 점수가 높은 공개 가중치는 찾지 못했다.** 새 계열 후보는 URGENT 계열뿐: TF-GridNet URGENT 2025 기준 모델(`kohei0209/tfgridnet_urgent25`, CC BY 4.0, 약 8.5M·34 MB, 순수 PyTorch·ESPnet, 잡음+잔향 학습, DNS 점수 미발표), NVIDIA RE-USE(9.6M·38.6 MB, 마른 목표로 잔향 학습, `mamba-ssm` 필요 → 순수 PyTorch 이식 필요, 판본에 따라 비상업 라이선스). MERL은 DNS용 TF-Locoformer를 medium 하나만 공개했다.
  (2) **구조를 바꿔 얻는 이득은 작다**: 1단이 강하면 2단 정제망은 0~+0.05(1단 출력으로 뒷단을 학습해 내려간 사례도 있음), 생성형 정제는 PESQ를 못 올린다. 칸 단위 결합망은 손실에 PESQ 항이 있을 때 +0.25(GAP-URGENet, 강한 가지 + 약한 가지), 없을 때 −0.07. URGENT 2025 PESQ 1위는 약 1억 파라미터 단일 판별 모델(한도 밖).
  (3) **학습 기법**: 판별기는 일치 조건 +0.07~+0.16, 불일치 조건 0 또는 음수(우리 실험 4~7·6-B와 같음). torch-pesq 소량 가중 단기 미세조정은 강한 모델에서 +0.03~+0.04(TS-URGENet), 가중치를 키우면 SI-SDR 급락·인공음. 잡음은 시간보다 **종류 수**가 처음 듣는 잡음에 듣는다(2412.14890, 2506.23859). 잔향 목표는 채점 기준과 맞아야 한다(마른 목표 대 초기 반사음 목표 0.3 PESQ 차, 우리 선택과 같음). SSL 특징·RemixIT·LoRA·앙상블 증류는 PESQ 근거 없음.
  **결정**(사용자 2026-12-03): **모델 작업을 계속한다. 후처리(병렬 스태킹 = 칸 단위 결합망, EQ, PCS 재조정)는 지금 하지 않고 계속 맨 뒤에 둔다.** 병렬 스태킹은 학습이 필요한 작은 망이지만 12-01 분류대로 후처리에 속한다(모델 작업 중에는 먼저 제안하지 않는다). **다음 모델 작업은 TF-GridNet(URGENT 2025 기준 모델) 채점이다**(사용자 결정, 새 세션에서 시작). 그 뒤 후보(학습 잡음 종류 늘리기, MossFormerGAN 이어 학습, seed 평균)는 결과를 보고 정한다. 인계 내용은 로컬 `HANDOFF.md`.
  **95 MB는 GitHub의 파일 하나 한도(100 MB)에서 온 우리 기준이다**(공지의 제한이 아님). 필요하면 반정밀도 저장(78 → 약 39 MB, 앙상블 점수 유지 여부 미측정)이나 파일 분할로 늘릴 수 있다. Git LFS는 쓰지 않는다.
- **TF-GridNet(URGENT 2025 기준 모델) 채점**(2026-12-03, Pod `39rxnpoaxajp60`, 7단계 채점 경로, 표 `results/tfgridnet_trial.md`, 파일별 점수 로컬 `runs/mix_study/scores_tfgridnet/`, 스크립트 `runs/_transfer/tfgridnet/`; 멤버 이름 T). 가중치 `kohei0209/tfgridnet_urgent25`(Hugging Face, CC BY 4.0)의 `exp/enh_train_enh_tfgridnet_dm_raw/valid.loss.ave_5best.pth`(34,192,512 B, sha256 8350b6f8…276e), 코드는 ESPnet 포크 `kohei0209/espnet` `urgent2025` 가지의 `tfgridnetv3_separator.py`(Apache-2.0)를 `se/arch/tfgridnet.py`로 옮김(모델 이름 `tfgridnet`, 텐서 270개 strict 로드, 8.52M, STFT 512/256; ESPnet 패키지와의 출력 대조는 하지 못했다). 출력이 약 1.83배(5.3 dB) 작아 `level="proj"`(1.65~2.05 제한)를 넣었다. 지연 0.
  단독(validation / 새 잡음 / 어려운 / 저역 / tau / taulow): **3.036 / 3.139 / 2.248 / 2.827 / 3.132 / 2.094**(lowsnr 2.094, newlow 2.302, babble 2.613, **reverb 1.982**), SNR 19.14 / 20.84 / 11.71 / 16.63 / 19.98 / 12.14. 잔향 없는 묶음은 공개 모델 중 낮은 쪽(SEMamba 3.085 / 3.233, TF-Locoformer 3.297 / 3.424)이고, reverb만 이어 학습하지 않은 공개 모델 중 최고다(MossFormerGAN 1.79).
  앙상블(기준 Z 0.5 + F 0.2 + R 0.3 + PCS 0.5 = 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643, reverb 2.386) 대비: T 0.1 추가 −0.003 / −0.008 / −0.001 / −0.004 / −0.002 / −0.006, T 0.2 추가 −0.013 / −0.022 / −0.011 / −0.014 / −0.009 / −0.019, T 0.3 추가 −0.027 / −0.041 / −0.027 / −0.030 / −0.021 / −0.038, **F 대신 T −0.013 / −0.021 / +0.006 / −0.011 / −0.018 / −0.024**, R 대신 T −0.038 / −0.047 / −0.052 / −0.040 / −0.026 / −0.050.
  **이득은 reverb뿐이다**: F 대신 T일 때 +0.060(구간 +0.050~+0.070, 164개 중 139개 개선), 추가할 때 +0.009~+0.012. 그 대가로 validation·새 잡음·저역·tau·taulow는 0.2 이상에서 95 % 구간 전체가 0 아래이고(taulow −0.019~−0.050), 비율을 올릴수록 내려간다. R 대신 넣으면 reverb도 −0.096. SNR은 거의 같다(±0.1 dB). **채택 근거가 없다**(BSRNN과 같은 모양: 단독 점수가 0.5 낮은 멤버는 섞어도 손해). `weights/submission.pt`는 그대로. 가중치는 로컬 `runs/trial/tfgridnet_urgent25{,_proj}.pt`(git 제외)에만 있다. 추가 패키지는 필요 없다. 다음 모델 작업 후보(학습 잡음 종류 늘리기, MossFormerGAN 이어 학습, seed 평균)는 사용자 결정 대기.
- **8단계 F1: MossFormerGAN 첫 이어 학습**(2026-12-03, 사용자 결정, Pod `potnpxpbpmm103`, 실행 `20261203-125025_mossgan_f1`, 표 `results/stage8/f_slot.md`, 파일별 점수 로컬 `runs/mix_study/scores_f1/`, 스크립트 `runs/_transfer/f1/`). `configs/mossformergan_ft_f1.json`: 공개 가중치에서 시작, 데이터는 실험 8과 같음(녹음 50 % / train 잡음 재혼합 25 % / ESC-50 fold 1~4 25 %, 잔향 30 %), 손실은 6-A의 `tflocoformer`(alpha × 출력), 판별기 없음, AdamW 5e-5·코사인 20 epoch, 선택 새 잡음 + newlow. 새 코드: `se/arch/mossformer_gan_se`의 `train_forward`(추론 경로와 출력 차 1e-5 이하, `tests/test_mossformer_train.py`).
  메모리: 2초 한 개에 11.1 GB, 두 개는 24 GB에 안 들어가 **배치 1 × 누적 4**(한 개당 0.9초, 1 epoch 채점 포함 12.8분). 0 epoch 3.135 / 3.273(기대값과 같음).
  **6 epoch에서 감시 조건으로 중단**(alpha_db −0.44 → 0.86 → 1.43 → 1.48 → 2.10 → 2.26, 2 dB를 2 epoch 연속 초과 = 출력이 계속 작아진다), 61분. raw 6 epoch(G)·EMA 5 epoch(H) 선택.
  단독(validation / 새 잡음 / 어려운 / 저역 / tau / taulow, reverb): 공개 F 3.135 / 3.273 / 2.314 / 2.932 / 3.255 / 2.266, 1.789 → G 3.210 / 3.344 / 2.441 / 2.940 / 3.248 / 2.247, **2.241** → H 3.226 / 3.361 / 2.437 / 2.971 / 3.290 / 2.273, 2.150. **단독 SNR이 크게 내려갔다**(validation 18.94 → G 10.31 / H 13.26 dB): 출력 음량이 clean에서 벗어난 몫이다.
  **앙상블 F 자리**(Z 0.5 + 후보 0.2 + R 0.3 + PCS 0.5, 기준 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643, reverb 2.386) 대비: G −0.006 / −0.005 / +0.009 / −0.013 / −0.016 / −0.014, **reverb +0.072**(구간 +0.061~+0.082); H −0.004 / −0.003 / +0.007 / −0.008 / −0.011 / −0.011, reverb +0.059; H를 0.3으로(Z 0.4) −0.008 / −0.011 / +0.001 / −0.020 / −0.015 / −0.019, reverb +0.082. **reverb만 오르고 validation·새 잡음·저역·tau·taulow·babble·newlow는 95 % 구간 전체가 0 아래**(크기는 −0.003~−0.016). **이대로는 채택하지 않는다.** `weights/submission.pt` 그대로.
  가르지 못한 것: 단독 PESQ는 올랐는데 앙상블에서 내려간 이유가 (a) 출력이 작아져 크기 평균에서 실효 비율·스펙트럼이 틀어진 탓인지, (b) 이어 학습으로 F가 다른 멤버와 비슷해져 섞는 이득이 준 탓인지. (a)는 G·H 출력에 음량 보정(`proj`)을 걸어 다시 섞어 보면 싸게 확인된다(멤버 출력은 Volume `runs/mix_study/<split>/{G,H}.npy`). 손실이 alpha로 음량을 풀어 주는 것은 TF-Locoformer용 관례이고 음량이 맞는 MossFormerGAN에는 맞지 않았다(다음에는 alpha = 1 고정). 가중치는 로컬·Volume의 실행 폴더(git 제외), epoch별 가중치는 Volume. 다음 단계는 사용자 결정 대기.
  **음량 보정 재채점**(같은 날, 사용자 결정, Pod `p4oadtdg0f2glj`, CPU 채점만, 표 `results/stage8/f_slot_level.md`, 스크립트 `runs/_transfer/f1/f1_level.py`): **원인은 음량이 아니다((a) 기각).** 출력은 거의 일정한 배율로 작다(clean에 맞추는 배율의 validation 중앙값 G 1.384 = +2.82 dB, H 1.217 = +1.70 dB, 5~95 % 구간 G 1.35~1.43; 공개 F는 0.9985). 고정 배율만 곱해도 단독 SNR은 회복된다(validation G 10.31 → 18.95, H 13.26 → 19.12 dB; 공개 F 18.94), 단독 PESQ는 그대로.
  그런데 앙상블 F 자리 점수는 보정해도 같거나 조금 더 낮다: H 고정 배율 −0.005 / −0.005 / +0.006 / −0.010 / −0.011 / −0.012(reverb +0.062), H 파일별 배율(noisy 기준, 제한) −0.005 / −0.005 / +0.005 / −0.012 / −0.011 / −0.013, **H clean 기준(상한) −0.005 / −0.005 / +0.006 / −0.009 / −0.011 / −0.012**; G는 보정하면 −0.007 / −0.008 / +0.007 / −0.016~−0.020 / −0.019 / −0.017로 보정 전보다 낮다. 여섯 구성 모두 잔향 없는 묶음의 95 % 구간이 0 아래.
  **결론: F1은 채택하지 않는다. F 자리는 공개 가중치 그대로.** 단독 +0.07~+0.09가 앙상블에서 −0.005~−0.012가 되는 것은 음량이 아니라 멤버 구성 쪽 몫으로 보인다(세 멤버가 같은 과제·ESC-50 데이터로 이어 학습됨; 직접 재지는 않았다). 얻은 것은 reverb +0.06뿐이고, 같은 맞교환은 L 자리 보간 비율이나 R 비율로도 얻을 수 있다(11-30·12-02 기록). 음량을 고정해 재학습해도 이 결과가 바뀔 근거는 없다.
  주의: 결과 묶음을 풀면서 Pod의 `results/experiments.csv`·`model_board.csv`·`model_board.md`·`training_runs.csv`가 로컬 파일을 덮어썼다(커밋 전, `git checkout -- <네 파일>`로 되돌리면 된다; 이 실행은 감시 중단이라 비교표 줄이 없다).
- **9단계 W1: TF-Locoformer + WHAM! 잡음**(2026-12-03~04, 사용자 결정 "잡음 종류 늘리기", Pod `ylcpqcl058z5f3`, 실행 `20261203-164832_tfloco_w1`, 표 `results/stage9/l_slot.md`, 파일별 점수 로컬 `runs/mix_study/scores_w1/`, 스크립트 `runs/_transfer/w1/`). `configs/tflocoformer_ft_w1.json` = 6-A에서 재혼합 잡음 구성만 바꿈(전체 항목 중 과제 잡음 25 % / ESC-50 fold 1~4 12.5 % / **WHAM! 12.5 %**; 6-A는 25 / 25), 나머지(공개 가중치에서 시작, 잔향 20 %, 손실, 일정, 선택 기준)는 같다.
  WHAM! 잡음(http://wham.whisper.ai/, **CC BY-NC 4.0**, 압축 16.9 GB, 16 kHz 2채널; 샌프란시스코 만 지역 44곳의 카페·식당·술집·사무실·공원 약 80시간): `tools/make_wham_noise.py`가 학습 분할 `tr` 20,000개 파일 중 10,000개에서 첫 채널 3초씩 뽑는다 → `data/external/wham/train_noise_16k.npy`(916 MB, Volume에만 있음, 압축 파일은 지움), 잡음 풀 이름 `wham`(로더가 csv의 split이 전부 `tr`인지 확인). `check_submission.py` `OUTSIDE_DATA`에 `wham` → "WHAM!"을 넣었다. 제출에 쓰게 되면 README 외부 데이터 표에 한 줄을 넣는다.
  **16 epoch 조기 종료, raw 8 epoch(P)·EMA 13 epoch(N) 선택**, 120분, 감시 조건에는 안 걸림(alpha_db 3.18 → 3.69 → 3.46(9 epoch) → 4.29(16 epoch): 6-A처럼 뒤로 갈수록 출력이 작아진다). 0 epoch 3.2971 / 3.423(기대값과 같음).
  단독(validation / 새 잡음 / 어려운 / 저역 / tau / taulow, babble, reverb): 6-A EMA(E) 3.413 / 3.582 / 2.705 / 3.228 / 3.454 / 2.485, 3.246, 2.240 → **N 3.434 / 3.583 / 2.727 / 3.215 / 3.446 / 2.485, 3.280, 2.286**, P 3.421 / 3.573 / 2.716 / 3.211 / 3.437 / 2.483, 3.266, 2.281.
  **앙상블 L 자리**(후보 0.5 + F 0.2 + R 0.3 + PCS 0.5): N 대 E = +0.006 / −0.005 / +0.013 / −0.009 / **tau −0.004(구간 −0.010~+0.002) / taulow −0.003(−0.009~+0.004)**, reverb +0.048, babble +0.003. **WHAM!을 넣어도 처음 듣는 잡음(tau·taulow·새 잡음)은 오르지 않는다.** 오른 것은 reverb뿐이고, EMA의 reverb는 같은 7 epoch에서 6-A와 같다(2.232 대 2.240) → 잡음 종류가 아니라 더 늦은 epoch를 고른 몫으로 보인다(seed 하나, 따로 가르지는 않았다).
  보간 **Q = 공개 0.15 + W1 EMA 0.85**: 3.545 / 3.683 / 2.856 / 3.388 / 3.609 / 2.647(reverb 2.505, babble 3.317), 현재 제출(Z = 6-A 보간 0.85) 대비 **+0.010(구간 +0.006~+0.014) / −0.000 / +0.034 / +0.000 / +0.003 / +0.004, reverb +0.119(+0.103~+0.136, 164개 중 149개 개선)**, 나머지 묶음은 ±0.005 이내로 구간이 0 포함, 내려간 묶음 없음. SNR은 −0.0~−0.07 dB. Q 가중치는 Volume `runs/wise/`에만 있다(로컬에는 W1의 best·best_ema·last; `tools/interpolate.py`로 다시 만들 수 있다).
  **L 자리는 바꾸지 않는다**(사용자 결정 2026-12-04): `weights/submission.pt`는 그대로이고 W1·Q는 채택하지 않는다(WHAM!은 제출에 들어가지 않으므로 README 외부 데이터 표에도 넣지 않는다). 비교표 줄은 Pod의 `results/`에만 있다(가져오지 않음).
- **3회차 제출 후보 = `weights/candidates/mix_r3.pt`**(사용자 결정 2026-12-04): 현재 `weights/submission.pt`와 같은 파일(81,949,735 B, sha256 c9fc3075…4aa, 둘 다 커밋됨)이다. 이후 실험으로 `weights/submission.pt`를 바꾸더라도 이 파일은 그대로 두고, 되돌릴 때는 이 파일을 `weights/submission.pt`로 복사한다. 아직 제출하지 않았다(제출 시점은 사용자 결정). 다음 모델 작업은 **낮은 SNR을, 높은 SNR 손해 없이** 올리는 실험으로 좁힌다(사용자 지시).
- **팀원 저장소 Hero 점검**(2026-12-04, 원격 `hero` = gaga00-gaga00/Hero, 가지 `crowd`·`pcs-curve-tta`·`human-pool`; 안내는 `hero/crowd:HERO.md`, 결과 원문 `analysis/*_result.txt`). 기준은 우리 2회차 파일(같은 blob)이고 현재 가중치(mix_r3)로 잰 것은 없다.
  팀원 주장: (1) PCS 곡선(STFT 칸 30 = 1.2 kHz 아래 늘림 ×1.5, 위 ×0.5, 강도 0.5 유지) + 부호 뒤집기 TTA = validation +0.023 / 어려운 +0.036 / tau +0.010 / taulow +0.023, **SNR −2.6 dB**(13.46 → 10.8), TTA 몫은 +0.004~+0.012(train 화자 −0.007), 시간 2배. (2) MP-SENet(실험 8)의 외부 잡음 절반을 Nonspeech 사람 소리 21종으로: 단독은 떼어 둔 군중 5종 +0.04 / +0.07, 앙상블(M 0.3)에서는 +0.005(재실행 대조 대비; 우리 실험 8 EMA 대비로는 약 +0.002, babble +0.013). (3) 60 epoch 연장은 단독 Zeroth 화자 세트 −0.02~−0.08. (4) 히든 2.464 / 3.150을 함께 맞추는 것은 "군중 소리 + 약 2 dB 낮은 SNR"뿐.
  로컬 확인: 가중치 4개의 sha256·epoch·기록 일치, 구조는 실험 8 EMA와 같음. 코드 변경은 기본값에서 동작이 같게 짜여 있으나 **우리 main에 그대로는 안 얹힌다**(`se/models.py`·`tools/make_ensemble.py`는 `band_weights`, `se/data.py`는 babble·wham 풀과 충돌, 손으로 합쳐야 함).
  **과제 데이터는 Nonspeech 100종 중 사람 소리 26종(N1~N17 군중, 기침·코골이·웃음·하품·울음)만 빼고 74종을 전부 쓰고, NOISEX-92 15종 중 babble만 뺐다**(로컬 목록으로 확인). 공지의 "배포 데이터에 없는 잡음"이 이 27종일 가능성을 뒷받침하는 구조적 근거다(팀원 진단과 독립, 증명은 아님; NOISEX babble은 팀원 풀에 없다).
  현재 가중치로 다시 잰 것(로컬 CPU, validation 20개만, 팀원 코드가 아니라 설명대로 새로 구현, 기준 3.646 / 14.03 dB): 곡선 +0.009 [−0.020, +0.034](15개 개선, SNR 11.37), 곡선 + TTA +0.017 [−0.018, +0.049], TTA만 +0.006, M 자리에 사람 소리 40 epoch +0.005 [+0.001, +0.012]·60 epoch +0.006 [+0.003, +0.010]·대조 +0.001. 방향은 팀원 값과 같지만 20개라 곡선·TTA는 구간이 0을 포함한다. **어려운·tau·군중 세트는 로컬에 없어 재지 못했다(Pod 필요).**
  판단(Claude 권고, 결정은 사용자): PCS 곡선·TTA는 후처리라 맨 뒤 단계에서 EQ·PCS 강도와 함께 다시 잰다(지금은 넣지 않음). 사람 소리 재료는 TF-Locoformer 6-A에 넣어 볼 가치가 있다(W1과 같은 틀, 학습 1회). 다른 화자 감시 세트(Zeroth + TAU)는 `watch`에 넣을 만하다. `mag_under` 손실과 M 교체는 보류.
- **10단계 H1 준비: TF-Locoformer + 사람 소리**(2026-12-04, 사용자 결정 "준비해", 학습 전). `configs/tflocoformer_ft_h1.json` = 6-A에서 재혼합 잡음 구성만 바꿈(전체 항목 중 과제 잡음 25 % / ESC-50 fold 1~4 12.5 % / **사람 소리 12.5 %**; W1과 같은 틀, 감시 묶음도 W1과 같음).
  잡음 풀 이름 `human`(`data/external/nonspeech/train_noise_16k.npy`, 21종 × 76 = 1,596개 3초 창, 피크 0.5): `tools/make_human_noise.py --zip data/external/nonspeech/Nonspeech.zip --fetch`(Wayback 보관본 10 MB). 팀원의 `esc50+human` 합친 풀 대신 우리 `remix_recipes` 방식으로 다시 썼다(재료·떼어 둔 5종은 팀원 것 그대로: `se.data.HUMAN_SOUNDS`, `HELD_OUT_HUMAN` = N1·N3·N7·N11·N12, 로더가 거부). NOISEX-92 babble은 넣지 않았다(한 번에 하나, 출처도 따로 구해야 함).
  **군중 확인 묶음 `crowd`**(`make_human_noise.py --split` → `data/crowd/`, validation 말소리 164개 + 떼어 둔 군중 5종, 원래 SNR − 2 dB, `evaluate.py --split crowd`): 기존 6종에는 군중 소리가 없어 이 묶음이 없으면 이득이 보이지 않는다. 팀원의 `holdout_val`과 같은 설계지만 잡음 구간은 다르다.
  Pod 스크립트 로컬 `runs/_transfer/h1/`(`run_h1.sh prep` = 내려받기·풀·crowd 묶음·현재 제출 가중치의 crowd 점수·Z E F R 출력, `check` = 테스트·5 step 시운전·채점 예행, `train` = 감시 학습 → 보간 0.85 → L 자리 채점(6종 + crowd; 멤버 U = EMA, V = raw, W = 보간) → 묶음 → 정지; `fetch_h1.sh`). 로컬 pytest 152개 통과. **풀 생성·시운전은 로컬에서 하지 못했다**(압축 파일을 받지 않음; 압축 안의 파일 이름이 `n1.wav` 꼴이라는 것은 팀원 문서 기준). 제출에 쓰게 되면 README 외부 데이터 표에 "100 Nonspeech Sounds" 줄(`check_submission.py` `OUTSIDE_DATA`에 등록함).
- **10단계 seed 실험: 6-A를 seed만 바꿔 두 번 더**(2026-12-04, 사용자 결정, Pod `da7bdvyk4ozih6` → 재채점 `1ctotitzlxttby`, 표 `results/stage10/l_slot.md`, 파일별 점수 로컬 `runs/mix_study/scores_seed/`, 스크립트 `runs/_transfer/seed/`). `configs/tflocoformer_ft_6a_s2.json`·`_s3.json` = 6-A에서 `train.seed`만 2 / 3(6-A는 1234).
  seed 2 `20261204-005702_tfloco_6a_s2`: 14 epoch에서 감시 조건으로 중단(alpha_db 4.21 → 4.32), raw·EMA 12 epoch 선택(선택 점수 3.169 / 3.186). seed 3 `20261204-024527_tfloco_6a_s3`: 16 epoch(조기 종료와 감시 중단이 같은 epoch), raw·EMA 16 epoch 선택(3.176 / 3.187). 6-A는 7 epoch 선택이었다: **두 실행은 더 늦은 epoch가 골라져 seed만의 차이가 아니다.**
  멤버 이름: E = 6-A EMA, B / C = seed 2 / 3 EMA, D = 세 EMA 가중치의 평균(`runs/wise/tfloco_6a_mean3.pt`), U = 공개 0.15 + D 0.85(`tfloco_6a_mean3_0.85.pt`), V / W = seed 2 / 3의 보간 0.85, O = Z·V·W를 멤버 셋으로(각 1/6). 앙상블 L 자리(후보 0.5 + F 0.2 + R 0.3 + PCS 0.5; validation / 새 잡음 / 어려운 / 저역 / tau / taulow, babble, reverb):
  Z(현재 제출) 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643, 3.312, 2.386 → V 3.540 / 3.679 / 2.846 / 3.382 / 3.598 / 2.644, 3.287, 2.505 → W 3.541 / 3.680 / 2.847 / 3.385 / 3.597 / 2.644, 3.278, 2.514 → **U 3.541 / 3.683 / 2.846 / 3.388 / 3.603 / 2.648, 3.300, 2.483** → O 3.540 / 3.683 / 2.840 / 3.386 / 3.601 / 2.646, 3.300, 2.461.
  **seed 간 흔들림(L 자리, 보간 0.85 세 개의 최대−최소)**: validation 0.006, 새 잡음 0.004, 저역 0.006, tau 0.008, taulow 0.001, lowsnr 0.003, newlow 0.003, babble 0.034, reverb 0.128(babble·reverb 차이는 선택 epoch 차이와 같은 방향: 늦을수록 reverb ↑·babble ↓). 잔향·babble을 빼면 **0.01 미만**이다 → 지금까지의 0.005 수준 차이(실험 5~7 등)는 seed 흔들림과 같은 크기다.
  **가중치 평균의 효과(U 대 Z)**: validation +0.005(구간 +0.003~+0.008), 새 잡음 −0.000, 저역 +0.000, tau −0.002, **taulow +0.005(+0.000~+0.009), lowsnr +0.006(+0.002~+0.009), newlow +0.002(구간 0 포함)**, babble −0.012(−0.019~−0.006), reverb +0.097(+0.084~+0.110), 어려운 +0.023(잔향 몫). 평균은 개별 실행보다 낫다(D 대 B·C: 잔향 말고 전부 +0.003~+0.03, 구간 0 위). 그러나 **낮은 SNR 이득은 +0.002~+0.006으로 작고**, 얻은 것의 대부분은 reverb이며 babble이 조금 내려간다. 멤버 셋으로 쓰는 O는 U보다 같거나 낮다(reverb −0.022).
  채점 실수와 수정: 첫 채점에서 B·C·W가 7단계 babble 후보의 옛 출력 파일(같은 이름)로 계산됐다(`mix_study.py dump`는 있는 파일을 건너뛴다). I·J·S라는 빈 이름으로 다시 저장해 재채점했다(위 값은 재채점 값). **새 멤버 이름은 `runs/mix_study/<split>/`에 없는 이름인지 먼저 확인한다**(Volume에 지금 있는 이름: A B C D E F G H I J K L N P Q R S T U V W X Y Z와 Gc·Go·Gp·Hc·Ho·Hp).
  Pod 정지: 로컬 내려받기 작업이 13:05(한국 시각)부터 Pod에 닿지 못해 10분 뒤 포기했고(원인 미상, Pod는 그때 학습 중이었다), 파이프라인은 14:01에 정상 종료한 뒤 신호 단절 규칙으로 스스로 꺼졌다. 결과는 Volume에서 나중에 받았다. 가중치는 로컬 실행 폴더와 `runs/wise/tfloco_6a_mean3{,_0.85}.pt`(git 제외). **`weights/submission.pt`는 그대로다**(U로 바꿀지는 사용자 결정 대기).
- **11단계: 6-A를 3초 통째로**(2026-12-04~05, 사용자 결정, Pod `soks952hc0622r`, 실행 `20261204-123619_tfloco_c3`, 표 `results/stage11/l_slot.md`, 파일별 점수 로컬 `runs/mix_study/scores_c3/`, 스크립트 `runs/_transfer/c3/`). `configs/tflocoformer_ft_c3.json` = 6-A(seed 1234)에서 `data.segment_seconds` 2 → 3과 `grad_checkpoint`(메모리 때문, 실제 피크 7.0 GB)만 바꿈. epoch당 약 11분(2초는 약 7분).
  **15 epoch에서 감시 조건으로 중단**(alpha_db 3.24 → 3.05(6 epoch) → 4.26 → 4.37), raw·EMA 모두 11 epoch 선택(선택 점수 3.188 / 3.193), 168분. 0 epoch 3.2971 / 3.423(기대값과 같음).
  멤버 이름: T3 = EMA, T3r = raw, T3w = 공개 0.15 + T3 0.85(`runs/wise/tfloco_c3_ema_0.85.pt`); 2초 쪽은 E / I / J = seed 1234 / 2 / 3 EMA, Z / V / S = 그 보간 0.85. 앙상블 L 자리(후보 0.5 + F 0.2 + R 0.3 + PCS 0.5; validation / 새 잡음 / 어려운 / 저역 / tau / taulow, lowsnr, newlow, babble, reverb):
  Z(현재 제출) 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643, 2.662, 2.930, 3.312, 2.386 → **T3w 3.549 / 3.686 / 2.851 / 3.391 / 3.610 / 2.651, 2.681, 2.939, 3.293, 2.489**.
  T3w 대 Z: validation **+0.014(구간 +0.008~+0.020)**, 새 잡음 +0.003, 저역 +0.003, tau +0.004(셋 다 구간 0 포함), **taulow +0.008(+0.003~+0.013), lowsnr +0.019(+0.011~+0.029), newlow +0.009(+0.004~+0.014)**, babble −0.019(−0.029~−0.010), reverb +0.104, SNR ±0.05 dB. validation SNR별: 0 dB +0.028, 5 dB +0.030, 10 dB +0.004, **15 dB +0.007(손해 없음)**.
  **2초 seed 셋 모두보다 높다**(T3w 대 V / S: validation +0.009 / +0.008, 새 잡음 +0.007 / +0.006, 저역 +0.009 / +0.006, tau +0.011 / +0.013, taulow +0.007 / +0.007, lowsnr +0.018 / +0.016, newlow +0.012 / +0.009; 구간 거의 모두 0 위). 2초 seed 간 흔들림(Z·V·S 최대−최소)은 같은 묶음에서 0.001~0.008이다. V(12 epoch 선택)와는 선택 epoch가 비슷해 epoch 차이 몫은 작다(reverb −0.015, babble +0.005).
  이득은 낮은 SNR 쪽(validation 0·5 dB, lowsnr)에 몰려 있고 크기는 +0.01~+0.03이다. 3초 실행은 seed 하나뿐이다. 10단계의 가중치 평균 U(3.541 / 3.683 / 2.846 / 3.388 / 3.603 / 2.648)와는 짝 비교를 하지 않았다(평균값으로는 babble −0.007 말고 전부 T3w 이상).
  Pod 정지: 로컬 신호가 23:59(한국 시각)부터 닿지 않았고 파이프라인은 00:40에 정상 종료(`C3_PIPELINE_OK`) 뒤 신호 단절 규칙으로 꺼졌다(seed 때와 같은 현상, 원인 미상). 결과는 새 Pod `asc1psgmt48red`로 Volume에서 받았다(체크섬 일치, Pod 정지 확인). 가중치는 로컬 실행 폴더와 `runs/wise/`(git 제외), epoch별 가중치는 Volume. 감시 중단이라 모델 비교표 줄은 없다. **`weights/submission.pt`는 그대로다**(L 자리를 T3w로 바꿀지는 사용자 결정 대기).
- **12단계 P1 준비: TF-Locoformer + 미분 가능한 PESQ 손실 항**(2026-12-05, 사용자 결정 "그렇게 하자", 학습 전). 이전에 보류했던 torch-pesq를 한 번 시도한다. `configs/tflocoformer_ft_p1.json` = 6-A에서 손실만 `tflocoformer_pesq`로 바꿈(기존 네 항 + `tpesq` 0.05; seed 1234·공개 가중치 시작·데이터·일정·선택 기준은 6-A 그대로, 기록 묶음은 seed 실험과 같음).
  새 코드 `se/pesq_loss.py`: torch-pesq 0.1.2(audiolabs, MIT, PyPI 휠 sha256 6f3fa836…)의 계산·표를 옮긴 것(학습 전용, 추론은 불러오지 않음, 추가 패키지 없음). 원본은 `torchaudio`·`torchtyping`·`typeguard`가 필요하고 IIR 필터가 GPU에서 표본마다 도는 Python 루프라, 두 필터를 주파수 영역 곱으로 바꾸고 제자리 수정과 0에서 기울기가 무한대인 근호(왜곡이 전혀 없는 구간)를 고쳤다. `se/losses.py`의 `tflocoformer_pesq`(항 이름 `tpesq`, clean 대 alpha × 출력, 값 = raw PESQ가 4.5에서 모자란 만큼: PESQ 3.5에서 약 1.3, 2.5에서 약 2.1), `tests/test_pesq_loss.py` 7개.
  대조(로컬, validation 4개 중 1개 + 멤버 출력 16개 = 57쌍): 원본 패키지 코드를 그대로 돌린 값(필터는 scipy의 정확한 재귀)과 **최대 차 0.010·평균 0.002**, 실제 PESQ-WB와 **상관 0.995(순위 상관 0.992), 평균 차 0.05**(판별기의 0.84보다 훨씬 가깝다; 멤버 출력에서는 실제보다 +0.06~+0.08 높게 나온다). 기울기 유한(같은 신호 쌍 포함), 호출당 약 10 ms(CPU).
  로컬 시운전(CPU, train 파일 2개, 가중치 0.05): 항별 값 비중 mag 2 % / pha 85 % / com 5 % / time 1 % / **tpesq 6 %**, 가중 기울기 크기 mag 0.17~0.21 / pha 0.88~0.90 / com 0.24 / time 0.026 / **tpesq 0.23~0.27**(com 항과 같은 크기, 위상 항의 약 30 %), 전체 0.95~0.97, alpha 변화 없음. PESQ는 두 입력의 음량을 스스로 맞추므로 이 항도 출력 음량을 붙잡지 못한다(감시 조건 그대로).
  **판정 방법**(사용자와 합의): 앙상블 L 자리 + PCS 0.5 점수를 6-A의 seed 세 번(1234 / 2 / 3)의 범위와 비교한다. 잔향·babble 말고는 seed 흔들림이 0.01 미만이었으므로 **그 범위 안이면 "효과가 있어도 0.01보다 작다"로 결론**(채택 안 함). 범위를 넘으면 validation·tau·taulow의 짝지은 구간, SNR 하락(0.5 dB 이내), 손해 본 파일 청취로 채택을 판단한다. P1은 6-A와 seed가 같아 Pe 대 E, Pw 대 Z가 직접 비교다.
  Pod 스크립트 로컬 `runs/_transfer/p1/`(`run_p1.sh check` = 파일·멤버 이름 중복 확인·테스트·Pod에서 PESQ 손실 대 실제 PESQ·5 step 시운전·채점 예행, `train` = 감시 학습 → 보간 0.85 → L 자리 채점(멤버 Pe = EMA, Pr = raw, Pw = 보간) → `results/stage12/l_slot.md` → 묶음 → 정지; `fetch_p1.sh`). 로컬 pytest 160개 통과. 제출에 쓰게 되면 README "사용한 공개 코드" 표에 torch-pesq 줄을 넣는다.
  **첫 시도는 돌지 못했다**(2026-12-05, Pod `xh3cne7a1tom3r`, 사용자 결정 가중치 0.05, 실행 `20261204-173232_tfloco_p1`): Pod 점검은 통과했지만(PESQ 손실 대 실제 PESQ 상관 0.997·평균 차 0.03~0.05, 실제 배치에서 tpesq 값 비중 7~17 %, 걸음당 1.9초·15.8 GB) 본실행이 0 epoch 채점(3.2971 / 3.423, 기대값과 같음) 직후 첫 학습 걸음에서 죽었다(`RuntimeError: Inference tensors cannot be saved for backward`). 원인은 Claude의 코드: PESQ 손실의 표와 필터 응답이 처음 쓰일 때 만들어지는데, 본실행에서는 그 첫 사용이 추론 모드 안(시작 가중치의 validation 손실)이었다. 시운전은 0 epoch 채점을 하지 않아 잡지 못했다. **고침**: `se/pesq_loss.py`·`se/losses.py`가 표·응답을 항상 `torch.inference_mode(False)` 안에서 만든다, 재현 테스트 추가(`test_first_use_inside_inference_mode_does_not_break_training`), Pod 점검에 같은 순서(추론 모드 먼저 → 학습 걸음) 확인 추가. 로컬 pytest 161개 통과. Pod는 파이프라인 규칙대로 스스로 꺼졌다(약 20분 사용, 얻은 결과 없음). 고친 파일은 Pod에 아직 보내지 않았다. **재실행은 Pod를 다시 켜야 한다.**
- **12단계 P1 결과: PESQ 손실 항은 듣는다, 다만 실행이 4 epoch에서 끊겼다**(2026-12-05, Pod `4zgp1z9ur6tgw4`, 실행 `20261204-174917_tfloco_p1`, 표 `results/stage12/l_slot.md`, 파일별 점수 로컬 `runs/mix_study/scores_p1/`). 0 epoch 3.2971 / 3.423(기대값과 같음). **4 epoch에서 감시 조건으로 중단**: alpha_db 2.90 → 2.92 → 2.26 → 1.74(2 epoch 연속 2.6 미만 = 출력이 **커진다**; 지금까지의 실행들은 반대로 작아졌다). PESQ는 두 입력의 음량을 스스로 맞추므로 이 항이 음량을 한쪽으로 밀 수 있고, 기존 손실도 alpha로 음량을 풀어 주어 붙잡는 항이 없다. 30.8분, raw·EMA 모두 4 epoch 선택(선택 점수 3.234 / 3.237; 6-A는 끝까지 가서 3.174 / 3.192).
  **같은 epoch의 6-A(같은 seed)와 단독 비교**(raw, validation / 새 잡음 / newlow / tau / babble): 2 epoch 3.425 / 3.602 / 2.804 / 3.477 / 3.270 대 3.349 / 3.539 / 2.724 / 3.420 / 3.186, **4 epoch 3.479 / 3.623 / 2.846 / 3.513 / 3.281 대 3.378 / 3.549 / 2.752 / 3.420 / 3.200**(+0.10 / +0.07 / +0.09 / +0.09 / +0.08). tpesq 항은 1.81 → 1.52로 내려갔다.
  **앙상블 L 자리**(후보 0.5 + F 0.2 + R 0.3 + PCS 0.5; validation / 새 잡음 / 어려운 / 저역 / tau / taulow, lowsnr, newlow, babble, reverb): Z(현재 제출) 3.536 / 3.683 / 2.822 / 3.387 / 3.605 / 2.643, 2.662, 2.930, 3.312, 2.386 → **Pw(공개 0.15 + P1 EMA 0.85) 3.548 / 3.697 / 2.770 / 3.399 / 3.623 / 2.663, 2.674, 2.944, 3.341, 2.122**, Pe(EMA) 3.548 / 3.699 / 2.791 / 3.398 / 3.620 / 2.665, Pr(raw 4 epoch) 3.550 / 3.690 / 2.858 / 3.375 / 3.609 / 2.659(reverb 2.522).
  **판정(합의한 방법)**: Pw는 잔향 없는 모든 묶음에서 6-A seed 세 번(Z·V·S)의 범위 **밖(위)**이다: validation +0.006, 새 잡음 +0.014, 저역 +0.012, tau +0.017, taulow +0.019, lowsnr +0.009, newlow +0.014, babble +0.029(가장 높은 seed 대비). Pw 대 Z 짝 차이도 전부 구간이 0 위: +0.012(+0.007~+0.018) / +0.014 / 저역 +0.012 / tau +0.017 / **taulow +0.020(+0.014~+0.026)** / lowsnr +0.012 / newlow +0.014 / babble +0.029. SNR −0.08~−0.13 dB(기준 0.5 dB 이내). EMA끼리(Pe 대 E)는 +0.016 / +0.022 / 저역 +0.022 / tau +0.026 / taulow +0.030 / babble +0.048.
  **reverb는 크게 낮다**: Pw 2.122(Z 2.386, −0.264, 164개 중 160개 악화), 어려운 전체 −0.052. 원인은 손실 항이 아니라 **일찍 끊긴 실행의 EMA**로 보인다: EMA 0.999는 4 epoch(1,296 걸음) 뒤에도 공개 가중치가 약 27 % 남아 있고(EMA reverb 단독 1.858), 같은 실행의 raw는 reverb 단독 2.346·L 자리 2.522로 6-A seed들과 같은 수준이다. 실행이 끝까지 갔다면 EMA reverb가 따라왔을 것으로 보이지만 재지 못했다.
  **이대로는 채택하지 않는다**(reverb 손해, 중단된 실행). `weights/submission.pt` 그대로. 손해 본 파일 청취는 하지 않았다. 가중치는 로컬 실행 폴더(best·best_ema·last)와 `runs/wise/tfloco_p1_ema_0.85.pt`(git 제외), 멤버 출력 Pe·Pr·Pw는 Volume. 감시 중단이라 모델 비교표 줄은 없다. Pod는 결과 수신 뒤 스스로 꺼졌다(접속 거부 확인).
  다음 후보(사용자 결정 대기): (가) 같은 설정을 감시 하한만 풀어 끝까지 돌린다(학습은 그대로, 한 가지만 다름; 출력이 커진 만큼 앙상블의 `level="proj"` 제한 1.35~1.65를 이 가중치의 실제 배율에 맞춰야 한다), (나) 손실의 alpha를 고정해 기존 항이 음량을 붙잡게 한다(F1에서 얻은 교훈과 같은 방향이지만 6-A 대비 두 가지가 바뀐다), (다) 3초 구간(11단계, 낮은 SNR +0.01~+0.03)과 합친다.
- 학습 곡선의 모양: 60 epoch쯤 3.0, 80 epoch 이후 시간당 +0.03 이하, 막바지에 train만 오르고 validation이 멈춤.
  중단 조건은 `min_delta 0.01`, `patience 25`, `min_epochs 40`, `max_epochs 150`(사용자와 합의), 끝나면 VM 정지.

## 작업 방식 (사용자 요청, 2026-11-22)
- 실험은 한 번에 하나만 바꾼다.
- 로컬 CPU에서는 pytest와 파일 몇 개짜리 확인만. 학습과 전체 채점은 GPU VM에서.
- **모델·섞기 조합의 판단 기준**(사용자 결정 2026-11-26): **GPU 기준 성능(PESQ, 보조 SNR)과 가중치 95 MB 한도만 본다.** CPU 추론 시간(예: SEMamba 3초 파일당 3.9초)은 제약이 아니다(채점 환경은 GPU로 본다). 득실을 따질 때 CPU 속도를 단점으로 들지 않는다.
  단, **설치에 CUDA 커널 컴파일(`nvcc`)이 필요한 패키지(`mamba-ssm`, `causal-conv1d` 등)는 계속 쓰지 않는다**(`pip install -r requirements.txt`가 깨질 위험). 그런 모델은 순수 PyTorch 구현으로만 들인다. 코드는 CPU에서도 돌아야 한다(README 약속, 느려도 됨).
- 일반화가 최우선이다(히든 테스트는 1차보다 어렵다). validation 0.0x 차이보다 과적합 여부를 본다.
- **큰 결정은 사용자가 내린다** (사용자 요청, 2026-11-24). 학습 시작, 비율·설정 변경, 새 기법·데이터 도입 전에는 "시작할까요?"만 묻지 말고, 사용자가 판단할 핵심 쟁점과 대안 1~2개(각각의 득실)와 Claude의 권고를 먼저 보여 주고 결정을 기다린다. 사용자가 질문하면 코드를 고치기 전에 왜 그렇게 돌아가는지부터 쉬운 말로 설명한다.
- GPU VM은 Python 3.10이다. 학습을 시작하기 전에 VM에서 pytest와 `py_compile`을 돌린다.

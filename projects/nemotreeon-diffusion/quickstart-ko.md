# NemoTreeon Diffusion 연구 재현 패키지 — 여기서 시작하세요

**NemoTreeon Diffusion**는 Nemotron diffusion이 만든 위치별 후보를 AR singleton 전이 정보로 보정하고, 제한된 후보 트리를 AR로 검증하는 training-free 연구 프로토타입입니다. 신경망 추가 학습은 없으며 PCA 추정과 이전 개발 설정 선택은 수행했습니다.

이 프로젝트에는 실행 코드, **동일한 64.5MiB 전이 조회표**, 정확한 평가 질문, 선택된 원본 생성 기록, 고정 설정, 기대 결과, 방법론 그림을 넣었습니다. 원래 서버의 절대 경로에 의존하지 않습니다. **약17GB 모델·제공 LoRA와 Python 환경은 포함하지 않고 고정 revision으로 내려받습니다.**

## 1. 가장 빠른 확인: GPU·모델 없이 저장된 결과 검산

저장소를 쓰기 가능한 경로에 복제하고 `projects/nemotreeon-diffusion/`에서 실행합니다. 아래 출력 폴더는 새 경로여야 합니다.

```bash
source env.sh
env -u HOME python3 scripts/verify_package.py
env -u HOME python3 scripts/reproduce_metrics.py --output results/offline-replay
```

기대 결과는 `PASS: exact question-level replay of 20 method/task cells`입니다. 원본 JSONL에서 질문별 반복 평균, TPF, TPS, 정확도, EOS 및 출력 일치를 다시 계산합니다. GPU 추론을 다시 했다는 뜻은 아닙니다. 원래 bootstrap CI는 `evidence/`의 비교 보고서에 있습니다. 이 검산은 점추정치를 다시 계산합니다. R1 MATH primary MathVerify+EOS의346/384도 별도 파일로 검산합니다.

## 2. GPU에서 실제 동작 확인

검증한 환경은 **Linux x86_64, Python3.11, NVIDIA A10080GB, PyTorch2.7.1+cu118, Transformers5.0.0, PEFT0.18.1**입니다. 다른 하드웨어에서 같은 TPS나 모든 token의 완전 일치를 보장하지 않습니다. CUDA11.8용 PyTorch와 호환되는 NVIDIA driver가 필요합니다.

```bash
# Python3.11 경로가 다르면 PYTHON_BIN=/절대/경로/python3.11 을 앞에 지정
bash scripts/bootstrap.sh
source env.sh
env -u HOME python scripts/doctor.py
env -u HOME python scripts/download_model.py
env -u HOME python scripts/selfcheck.py

# 먼저 사용 가능한 GPU를 확인한 뒤 선택
nvidia-smi
CUDA_VISIBLE_DEVICES=0 env -u HOME python scripts/run_benchmark.py \
  --profile smoke-fp32 --require-ar-match --output results/smoke-fp32
```

`smoke-fp32`는 GSM1+MATH1 질문에 대해 선형 B64 / q-tree / NemoTreeon Diffusion을 각각128token까지만 생성하고 같은 정밀도의 순차 AR와 비교합니다. `COMPLETED`가 생기고 `AR_MISMATCHES.json`이 빈 배열이면 통과입니다. **짧은 cap의 smoke 정확도·TPS는 논문 결과가 아닙니다.**

기존 모델 복사본을 재사용하려면 먼저 확인합니다.

```bash
env -u HOME python scripts/download_model.py --verify-existing /data/models/Nemotron-Labs-Diffusion-8B
export NEMOTREEON_MODEL_DIR=/data/models/Nemotron-Labs-Diffusion-8B
```

모델 ID는 `nvidia/Nemotron-Labs-Diffusion-8B`, revision은 `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc`입니다. 모델·tokenizer·제공 LoRA를 포함한 파일 목록과 SHA256은 `provenance/MODEL_FILES.json`에 고정했습니다. 모델 로딩에는 이 고정 revision의 custom model code를 사용합니다.

## 3. 전체 비교 재실행

원본 Nemotron 대비 결과는 **트리 없는 linear_spec 재현** B32/B64와 NemoTreeon Diffusion을 비교합니다. B32는 원본 기본 block_length이고 B64는 NemoTreeon Diffusion의 H64와 draft horizon을 맞춘 대조입니다. AR 검증 입력64위치와 트리128노드는 계산량이 다릅니다. 순차 AR은 출력 감사용이며 이 속도 baseline과 다릅니다.

| profile | 표본 | backbone / output head | 비교 방법 | 용도 |
|---|---|---|---|---|
| `smoke-fp32` | GSM1+MATH1 | FP32 / native | B64, q-tree, NemoTreeon Diffusion | 기능 감사, cap128 |
| `smoke-fp16` | GSM1+MATH1 | FP16 / FP32 | B64, q-tree, NemoTreeon Diffusion | 저정밀 기능 감사 |
| `smoke-bf16` | GSM1+MATH1 | BF16 / **native BF16** | B64, q-tree, NemoTreeon Diffusion | 저정밀 기능 감사 |
| `c2-fp16` | GSM128+MATH64 | FP16 / FP32 | B32, B64, q-tree, NemoTreeon Diffusion | 원본 baseline 비교, cap4096, 2반복 |
| `c2-bf16` | 같은 C2 질문 | BF16 / **native BF16** | B32, B64, q-tree, NemoTreeon Diffusion | 원본 baseline 비교, 2반복 |
| `r1-fp32` | 새 GSM128+MATH384 | FP32 / native, TF32 off | q-tree, NemoTreeon Diffusion | q-tree 대비 추가 이득, 2반복 |

**조건 표기 정정:** 앞서 작성한 일부 시각화의 공통 문구와 달리, 원래 C2 BF16의 출력 head는 FP32가 아니라 native BF16입니다. 원자료 metadata와 이 패키지의 profile은 이를 정확히 반영합니다. 저장된 TPF·정확도 수치는 바뀌지 않았습니다.

한 GPU에서 전체 C2를 실행합니다.

```bash
CUDA_VISIBLE_DEVICES=0 env -u HOME python scripts/run_benchmark.py \
  --profile c2-fp16 --output results/c2-fp16
```

여러 GPU에서는 사용 직전 상태를 확인해 유휴 장치에 질문 shard를 배분할 수 있습니다. 이 스크립트는 다른 프로세스를 종료하지 않습니다.

```bash
env -u HOME python scripts/launch_shards.py \
  --profile c2-fp16 --gpus auto --output results/c2-fp16-multi
# 정밀도별 실행은 별도 output으로 유지
env -u HOME python scripts/launch_shards.py \
  --profile c2-bf16 --gpus auto --output results/c2-bf16-multi
env -u HOME python scripts/launch_shards.py \
  --profile r1-fp32 --gpus auto --ar-audit --output results/r1-fp32-multi
```

`--gpus 0,1,2,3`처럼 장치를 직접 지정할 수도 있습니다. FP32는60GB 이상, 저정밀은40GB 이상 free VRAM과 거의 유휴 상태를 요구하는 보수적 launch 조건입니다. 이는 모든 모델·장비에서의 최소 메모리 정리가 아닙니다. 두 전체 실험을 같은 GPU에 겹쳐 실행하지 마세요. 전체 실행 시간은 모델·cap·장비·선택 GPU 수에 따라 달라집니다.

## 4. 어떤 결과가 재현되어야 하나요?

**기존 C2 선형 B64 대비 저장된 점추정**입니다. 원본 scorer의 Acc이며 EOS는 요구하지 않습니다.

| 조건 | 과제 | TPF B64→NemoTreeon Diffusion | Acc B64→NemoTreeon Diffusion | TPS NemoTreeon Diffusion/B64 | 전체 token 출력 일치 |
|---|---|---|---|---|---|
| FP16 / FP32-head | GSM128 | 5.333→7.168 | 94.53%→94.53% | 1.29245× | 119/128 |
| FP16 / FP32-head | MATH64 | 6.810→8.826 | 60.94%→60.94% | 1.21836× | 55/64 |
| BF16 / native-head | GSM128 | 5.910→7.566 | 92.97%→92.19% | 1.22265× | 50/128 |
| BF16 / native-head | MATH64 | 6.510→8.506 | 62.50%→64.06% | 1.23798× | 20/64 |

출력·EOS·답안 길이가 달라질 수 있으므로 위 TPS만으로 동일 출력 가속이나 품질 보존을 주장하지 않습니다. 완료 정답(정답 AND EOS), cap, 출력 차이도 함께 확인해야 합니다. FP16 GSM의 원본 Acc는 같지만 완료 정답은120→119였습니다. MATH의 원본 regex scorer와 symbolic scorer는 다르며 섞지 않습니다.

**R1 FP32의 별도 확인:** q-tree 대비 GSM TPF7.695→7.935, TPS+2.93%; MATH TPF8.439→8.718, TPS+3.11%. 같은 정밀도의 q-tree/NemoTreeon Diffusion/순차 AR는512/512 출력이 같았습니다. 이 약3%를 원래 선형 baseline 대비로 바꿔 부르면 안 됩니다. R1에는 원래 선형 baseline의 역사적 직접 비교 수치가 없습니다.

TPF는 `총 생성 token / 전체 encoder 호출 수(prefill + diffusion draft + AR verify)`입니다. 한 AR 검증에서 확정한 token 수와는 다릅니다. 두 repeat는 질문 내 평균으로 처리하며 독립 표본 N을 늘리지 않습니다.

## 5. 해석과 실행 구현의 범위

8개 decoder 모듈은 원본 frozen 소스 그대로입니다. 경로·질문 I/O·실행기는 공유용으로 분리했습니다. 원래 C2는9방법/추가 control bank, R1은4방법/추가 control bank와 원래 scheduler에서 측정됐습니다. 이 convenience runner는 필요한 방법만 로드하고 새 순서 균형을 사용합니다. 따라서 **같은 방법·같은 질문을 재실행하는 빠른 경로**이며 원래 전체 controller의 TPS를 비트 단위로 복제하는 도구는 아닙니다. 저장된 원자료의 정확한 집계 재현은1번 경로를 사용하세요.

이 프로젝트는 고정 방법과 C2·R1 평가를 재현합니다. 추가 샘플·다른 GPU 결과를 원래의 사전 확인 표본으로 합치지 않습니다. 최초성·SOTA·모든 강한 대조 우위는 미확정입니다.

## 6. 추가 명령

```bash
# 저장된 결과의 bar plot 생성
env -u HOME python scripts/plot_metrics.py \
  --metrics results/offline-replay/metrics.json --output results/plots

# 새 run/shard 합치기 (single run도 동일)
env -u HOME python scripts/summarize_run.py \
  --input results/c2-fp16 --output results/c2-fp16-summary

# MATH symbolic 채점은 원본 scorer와 별도로 실행
env -u HOME python -m pip install -r requirements-eval.txt
env -u HOME python scripts/score_math_verify.py \
  --input results/r1-fp32-multi --output results/r1-math-verify

# 조회표를 처음부터 다시 만들고 싶을 때만 (기본은 동봉된 frozen bank 사용)
CUDA_VISIBLE_DEVICES=0 env -u HOME python scripts/rebuild_bank.py --output rebuilt-bank
# 새 표로 실험할 때: export NEMOTREEON_BANK_ROOT="$NEMOTREEON_ROOT/rebuilt-bank"
```

새 bank는 같은 PCA(q1056, niter2, rank128, seed20261122) recipe지만 하드웨어·선형대수 구현에 따라 byte-identical하지 않을 수 있습니다. `scripts/selfcheck.py`는 동봉된 원래 bank를 검사합니다.

함께 읽을 파일은 `method.md`, `figures/NemoTreeon_Diffusion.pdf`, `evidence/`, `validation.md`. 업스트림 코드/모델의 원래 라이선스는 `licenses/`에 함께 제공합니다.

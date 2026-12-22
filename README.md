# 비전인식-맥락 연계형 온디바이스 파이프라인

실시간 주행 영상을 입력으로 받아 객체를 검출하고, 의미 기반 특징 벡터와 CNN-GRU 시계열 모델을 통해 주행 맥락을 해석하는 저장소다. 기본 목적은 **온디바이스에서 바로 실행 가능한 경량 파이프라인**을 제공하고, 이후 멀티모달 데이터셋 자동 구축으로 확장 가능한 기반을 만드는 것이다.

![파이프라인 개요](docs/assets/readme_pipeline_overview.svg)

## 개요
이 프로젝트는 아래 흐름으로 동작한다.

1. `YOLOv8n`으로 `person / vehicle / bike`를 검출한다.
2. 검출 결과를 `16차원 의미 특징 벡터`로 변환한다.
3. 최근 `8프레임`을 `CNN-GRU`에 입력해 맥락을 예측한다.
4. 하이브리드 룰 게이트로 최종 태그를 보정한다.
5. UI에서 순수 모델 예측과 최종 하이브리드 결과를 함께 확인한다.

## 2026-12 엣지 트랙: 온디바이스 수집 시점 큐레이션(진행 중)

현장 장치(Jetson Orin Nano)에서 카메라 스트림을 받아 실시간으로 학습 데이터를 고르는 경로를 실측한다. 계획은 [docs/41](docs/41_엣지트랙_계획.md)에 있다.
- 스트리밍 CARE(`src/vcp/edge/`): 고정 메모리(보관 ≤ R+K 클립)로 동작하며, 사후 선별과 같은 선택을 한다(테스트 `tests/test_edge_streaming.py`).
- 보드 실측 키트: [scripts/edge/README_JETSON.md](scripts/edge/README_JETSON.md). 결과는 `experiments/exp_200_edge/results/`에 쌓는다.
- 사전 등록 [docs/42](docs/42_엣지_사전등록.md), 클라우드 시뮬레이션 결과 [docs/43](docs/43_엣지_시뮬레이션_결과.md), 보드 전 사전 예측(문헌 기반 시뮬레이터) [docs/44](docs/44_엣지_시뮬레이터_사전예측.md), 선행 연구 포지셔닝 [docs/45](docs/45_엣지_선행연구_포지셔닝.md), IoT-J 확장 사전 등록 [docs/46](docs/46_IoTJ_확장_사전등록.md)과 결과 [docs/47](docs/47_IoTJ_확장_결과보고.md), 시드 확장 사전 등록 [docs/48](docs/48_시드확장_사전등록.md)과 결과 [docs/49](docs/49_시드확장_결과보고.md), 무작위 대비 우월성 사전 등록 [docs/50](docs/50_무작위대비_우월성_사전등록.md)과 결과 [docs/51](docs/51_무작위대비_우월성_결과보고.md), 원고 초안 `paper/manuscript_esl_ko.md`(ESL), `paper/manuscript_iotj_ko.md`(IoT-J)
  - 다중 장치 분산 선별 F1~F4 모두 달성: 장치 64대가 각자 고른 경우와 중앙 선별의 성공률 차이는 +0.001(95% CI [−0.026, +0.026])이다.
  - 엣지 ONNX 점수 = 클라우드 점수(최대 오차 2.3e-6). 실주행 영상 20,400프레임에서 사후 선별과 비트 일치했다.
  - 보드 실측(E1~E7)은 대기 중이다.
- ESL 레터 한국어 초안: [paper/manuscript_esl_ko.md](paper/manuscript_esl_ko.md)
- 목표 학술지: IEEE Embedded Systems Letters(선행) → IEEE IoT-J/FGCS(메인).

## 2026-10 핵심 지표(KPI) 기반 4단계 사전 등록 검증(v3·v4)

원고는 7개 핵심 지표(K1~K7, [docs/33](docs/33_v3_핵심지표_벤치마크_개선계획.md)) 중심으로 구성했다. 실험은 단계마다 사전 등록한 뒤 실행했다.

| 단계 | 내용 | 사전 등록 | 핵심 결과 |
|---|---|---|---|
| 1단계 v3 | 벤치마크 수정, 특징 토큰 정책, 공유 저장소 비교 | [docs/34](docs/34_v3_사전등록.md) | K1~K7 모두 미달 |
| 2단계 v4(새 테스트) | 원인 진단 → 정책 블록(P2·P3·T1·P4·P6·P7) → 개발 세트 선택 | [docs/37](docs/37_v4_사전등록.md) | K1·K3·K6 달성 |
| 3단계(세 번째 테스트) | 3차 심사 요구 분석 확증(K6 분해, K4 정화·동등성, 블록 제거, AMR 시드 10) | [docs/39](docs/39_세번째테스트_사전등록.md) | K1·K2·K3·K6 달성, K4·K5 미달 |
| 4단계(새 학습 시드·네 번째 평가) | 학습 시드 독립 반복 | [docs/40](docs/40_네번째평가_새학습시드_사전등록.md) | K1·K2·K3·K6 재현, K4 미달 |

해석은 사전 등록 규칙대로 적었다.
- K1·K3 달성은 정책 개선의 성과다. v4 − v3 차이는 +0.13~0.16이다.
- CARE − 무작위는 3단계·4단계 모두 유의하다. 점수기 출력을 학습에 쓰지 않는 조건의 효과는 단계마다 갈려 **불안정**으로 적었다.
- 점수기의 고유 기여(K4)는 네 번의 확증 모두 미달이다.
- K6는 지시문 수치 목표 추출(P6)과 잔차 제어(P7)로 달성했다. 학습 언어 경로의 기여(H-L)는 미지지이며, 점추정은 반대 방향이다.

추가 정보
- 결과 위치: `experiments/exp_120_vla_v3/summary/`, `experiments/exp_130_vla_v4/summary/`(`v4_kpi.json`, `third_kpi.json`, `fourth_kpi.json`, 보조 `supp_round4.json`·`supp_round5.json`)
- 재현 명령
  - `bash scripts/run_vla_v3.sh`
  - `bash scripts/run_vla_v4.sh prepare dev robotdev`
  - `bash scripts/run_vla_v4.sh main lang robot comma report explore`
  - `bash scripts/run_vla_v4.sh third robot3 commap5 thirdreport`
  - `bash scripts/run_vla_v4.sh fourth fourthreport p5dev`
  - 원고: `python scripts/build_vla_paper.py`
- 심사: 3차(Major) → 4차(Minor) → 5차(Minor, 추가 실험 불필요). 보고서·답변서는 `paper/review/`에 있다(round3~5).

## 2026-10 VLA 연계 논문(v2): 수집 시점 큐레이션 CARE

차량·이동로봇이 저장 예산 안에서 무엇을 남겨야 VLA 정책이 희소 위험 상황에서 실패하지 않는지를, **선별 데이터로 학습한 소형 VLA 정책의 폐루프 성능**으로 검증했다.

- 원고: [paper/manuscript_vla_ko.md](paper/manuscript_vla_ko.md) — 자동 생성, 원천은 `paper/sections_vla/`
- 계획·인터페이스: [docs/28](docs/28_VLA_논문_재설계_계획.md), [docs/28a](docs/28a_VLA_모듈_인터페이스_계약.md)
- 모듈 문서: [docs/29 시뮬레이터·폐루프](docs/29_VLA_시뮬레이터_폐루프.md), [docs/30 큐레이션 방법](docs/30_큐레이션_방법_정의.md), [docs/31 VLA-lite 정책](docs/31_VLA_lite_정책.md)
- 결과 요약: `experiments/exp_110_vla_curation/summary/`(표 `tables/vla_*.md`, 그림 `figures/`, 수치 `vla_stats.json`)
- 재현
  - 실험: `bash scripts/run_vla_curation.sh` — 단계별 캐시, CPU 4코어 기준 약 15시간
  - 집계: `python -m vcp.experiments.vla_report`
  - 원고: `python scripts/build_vla_paper.py`

### 주요 결과

심사 2회를 반영했다. 설계·분석 계획은 [사전 등록](docs/32_확증실험_사전등록.md)으로 고정했다. 시뮬레이터는 1차원 종방향 제어이며, 정책은 약 52만 파라미터의 VLA-lite다.

| 결과 | 내용 | 근거 수준 |
|---|---|---|
| 위험 편향 붕괴 | 위험 표본만 늘리는 선별은 정책을 '항상 감속'으로 붕괴시킨다. 대상: 감속 트리거, 맥락 이벤트, GT 오라클, 정책 손실 기반 오프라인 선별. 2% 예산에서 무작위보다 성공률이 0.54~0.62 낮다(계층 CI가 0을 포함하지 않음) | 견고(주행·AMR 폐루프, 실영상 개루프 트레이드오프) |
| CARE vs 무작위(주행 2%) | 사전 등록 확증 실험(새 시드 7개, 새 평가 세트)에서 +0.146 [95% CI +0.071, +0.223] | 확증 |
| CARE vs 무작위(주행 1%, AMR 2%, 5~10%) | 유의하지 않음 | 미확증 |
| 맥락 점수기 고유 기여 | 같은 비율 저장소 + 다른 점수(트리거·오라클·불확실성) 대비 우위가 Holm 보정 후 유의하지 않음 | 판별 안 됨 |
| 개루프 지표 | 전체 개루프 오차는 폐루프와 강한 상관($r_s$=−0.95). 위험 구간만의 오차는 예산 2% 안에서 오히려 역상관($r_s$=+0.72) | 탐색 |
| 언어 절제 | 초기 속도로 지시 정보가 누출되어 측정 불가 | 한계 |

심사 기록: [1차 의견](paper/review/review_round1_ko.md)·[대응](paper/review/response_round1_ko.md), [2차 의견](paper/review/review_round2_ko.md)·[대응](paper/review/response_round2_ko.md)

## 2026-10 개정 요약
2026-03 제출본을 재검토해 평가 누수·라벨 순환·FPS 의존 특징 문제를 확인하고, 아래 항목을 추가했다. 상세는 [단계별 계획](docs/25_연구고도화_단계별계획.md), [실험 프로토콜](docs/27_실험프로토콜_자동실험.md), [피지컬 AI/VLA 연계](docs/26_피지컬AI_로봇_VLA_연계.md), [자동 실험 결과](experiments/exp_100_paper_suite/summary/RESULTS.md), [논문 원고](paper/manuscript_ko.md)를 참고한다.

| 항목 | 내용 |
|---|---|
| 특징 v2 | IoU 추적 + Δt 정규화 + 박스 크기 변화율 기반 역 TTC (FPS 불변) |
| 합성 데이터 | 물리 기반 주행/실내 이동로봇 시나리오, GT 물리량 라벨(특징과 독립) |
| 실데이터 | comma.ai speedchallenge 실주행 영상 + 속도 센서 라벨 |
| 자동 실험 | 에피소드/시간 블록 분할, 검증셋 전용 튜닝, 다중 시드, 이벤트 지표, CI |
| VLA 연계 | 행동 head, 한/영 맥락 서술, 예산 기반 큐레이션, LeRobot v2 구조 내보내기 |
| 클라우드 실행 | `--device auto`, `--no-display` headless 실행 |

### 주요 재평가 결과 (자동 실험, 상세: [RESULTS.md](experiments/exp_100_paper_suite/summary/RESULTS.md))
- 성능을 좌우한 것은 특징 설계다: 같은 구조에서 v1→v2로 바꾸면 macro-F1이 합성 0.506→0.580, 실주행(10-fold) 0.302→0.442.
- 의미 기반 채널 그룹과 하이브리드 룰 게이트는 macro-F1 개선을 보이지 않았다(2026-03 주장 수정).
- v1+v2 결합 + 창 16: 합성 최고 macro-F1 0.650, 실주행 최고 제동 AUROC 0.782.
- 저장 예산 20%에서 모델 기반 큐레이션이 제동 프레임 46%를 회수(무작위 20%).
- 수치는 GPU 없는 클라우드 CPU에서 측정했으며 Jetson Orin Nano는 미측정.

### 클라우드/서버(화면 없음)에서 실행
```bash
python -m pip install -e . && python -m pip install onnx onnxruntime pyarrow matplotlib koreanize-matplotlib
python run_final_model.py --source <영상.mp4> --no-display --device auto \
    --save-video artifacts/run.mp4 --output-jsonl artifacts/run.jsonl
```

### 논문 실험 전체 자동 실행
```bash
bash scripts/run_paper_suite.sh          # 공개 데이터 다운로드 → 검출 → 합성 데이터 생성 → 실험 → 리포트 → 원고
bash scripts/run_paper_suite.sh --quick  # 스모크 테스트
```

## 핵심 기능
| 기능 | 설명 |
|---|---|
| 실시간 추론 | mp4 또는 웹캠을 입력으로 받아 즉시 동작 |
| 경량 detector | YOLOv8n 기반 3클래스 검출 |
| 맥락 인식 | 16차원 의미 특징 + CNN-GRU |
| 하이브리드 보정 | boundary, ROI, looming, motion 기반 최종 보정 |
| 검수 루프 | 브레이크 구간 검수 UI 제공 |
| GitHub 실행성 | 상대경로 기반 실행, 최소 체크포인트 포함 |

## 저장소 구성
| 경로 | 용도 |
|---|---|
| `run_final_model.py` | 가장 빠른 단일 실행 파일 |
| `src/vcp/` | 파이프라인 본체 코드 |
| `models/checkpoints/` | 실행용 최소 체크포인트 |
| `configs/` | 런타임/학습 설정 |
| `launchers/` | Windows 배치 실행 파일 |
| `data/annotations/context/` | 수동 맥락 라벨 원본 |
| `tests/` | 회귀 테스트 |
| `docs/` | 한국어 설계 문서 |
| `tasks/` | 작업 이력 및 체크리스트 |
| `src/vcp/features/` | 검출 박스 → 의미 특징(v1 호환, v2 제안) |
| `src/vcp/sim/` | 물리 기반 합성 시나리오(주행/AMR) |
| `src/vcp/experiments/` | 자동 실험 스위트, 지표, 리포트 |
| `src/vcp/vla/` | VLA 연계(언어 서술, 큐레이션, 내보내기) |
| `experiments/exp_100_paper_suite/summary/` | 자동 실험 결과(추적) |
| `paper/` | 논문 원고(자동 생성) |

## 빠른 시작
### 1. 설치
```powershell
cd C:\yolstm
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

### 2. 바로 실행
```powershell
cd C:\yolstm
.\.venv\Scripts\python.exe run_final_model.py
```

기본 동작은 다음과 같다.
- `data/raw/videos/people_braking.mp4`가 있으면 해당 영상을 사용한다.
- 영상이 없으면 자동으로 `webcam:0`으로 전환한다(`--no-display` 모드에서는 오류로 종료).
- `--source`, `--device`, `--conf` 등 명령행 인자로 상단 설정을 덮어쓸 수 있다.

## 입력 소스 변경
`run_final_model.py`의 `--source` 인자(또는 상단 `DEFAULT_SOURCE`)로 지정한다.

| 사용 방식 | 설정 |
|---|---|
| mp4 파일 | `--source path/to/video.mp4` |
| 웹캠 | `--source webcam:0` |

## 화면에서 확인할 수 있는 정보
- YOLO 검출 박스
- `pure model`: 순수 CNN-GRU 예측
- `hybrid final`: 룰 게이트 적용 최종 태그
- `boundary`
- `brake_warning / hard_brake_risk / front_vehicle_follow` 확률
- `roi / center / looming / occlusion / motion_delta`

키 입력:
- `space`: 재생/일시정지
- `s`: 현재 화면 저장
- `q`: 종료

## 보조 실행 명령
### 최종 하이브리드 UI
```powershell
.\.venv\Scripts\python.exe -m vcp.tools.final_hybrid_model_ui
```

### 브레이크 구간 검수 UI
```powershell
.\.venv\Scripts\python.exe -m vcp.tools.brake_review_ui
```

### YOLO 3클래스 학습
```powershell
.\.venv\Scripts\python.exe -m vcp.tools.train_yolo_nano --data configs/datasets/yolo3cls_merged.yaml --model models/pretrained/yolov8n.pt --epochs 150 --final-epochs 20 --imgsz 640 --batch 16 --device 0 --optimizer Adam --patience 20 --project experiments/exp_011_yolo3cls_training/runs --name yolov8n_3cls_from_pretrained
```

### Temporal 학습
```powershell
.\.venv\Scripts\python.exe -m vcp.tools.train_temporal_gru --dataset-dir data/processed/<dataset_dir> --epochs 24 --batch-size 256 --hidden-dim 96 --cnn-channels 24 --device cuda:0 --project experiments/temporal_runs --name temporal_run
```

## 테스트
```powershell
cd C:\yolstm
.\.venv\Scripts\python.exe -m pytest -q
```

## 포함된 실행용 체크포인트
| 파일 | 용도 |
|---|---|
| `models/checkpoints/yolo3cls_best.pt` | 3클래스 detector |
| `models/checkpoints/temporal_final_best.pt` | 최종 temporal 모델 |
| `models/checkpoints/literature_temporal_best.pt` | 비교용 문헌형 temporal 모델 |
| `configs/hybrid_rule_params.json` | 하이브리드 룰 파라미터 |

## 문서 인덱스
추천 순서로 읽으면 된다.

1. [프로젝트 개요](docs/00_프로젝트개요.md)
2. [시스템 아키텍처](docs/01_시스템아키텍처.md)
3. [모델 설계](docs/03_모델설계.md)
4. [실험 방법](docs/05_실험방법.md)
5. [브레이크 리뷰 UI](docs/17_브레이크리뷰UI.md)
6. [최종 하이브리드 모델 UI](docs/20_최종하이브리드모델UI.md)
7. [연구 고도화 단계별 계획](docs/25_연구고도화_단계별계획.md)
8. [피지컬 AI · 로봇 · VLA 연계](docs/26_피지컬AI_로봇_VLA_연계.md)
9. [실험 프로토콜과 자동 실험](docs/27_실험프로토콜_자동실험.md)

## 저장소 정책
- 대용량 데이터셋, 실험 산출물, 영상 파일은 저장소에 포함하지 않는다.
- 실행에 필요한 최소 체크포인트만 `models/checkpoints/`에 포함한다.
- 문서와 코드 주석은 한국어 기준으로 유지한다.
- 학습 경로와 배포 경로는 분리 설계를 유지한다.

## 변경 이력
최근 변경 내용은 [CHANGELOG.md](CHANGELOG.md)에서 관리한다.

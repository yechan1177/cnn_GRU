# Jetson Orin Nano 실측 키트(docs/41)

이 키트는 온디바이스 CARE 파이프라인을 실제 보드에서 측정합니다. 측정 단계는 다음과 같습니다.

**카메라 프레임 → 검출(YOLOv8n) → 특징(v1v2) → 점수기(CNN-GRU) → 스트리밍 선별 → (선택) 클립 저장·정책 추론**

결과 JSON을 저장소에 푸시하면 분석과 원고 반영은 클라우드 세션에서 이어 합니다.

## 1. 준비(한 번)
```bash
git clone <이 저장소> && cd cnn_GRU && git checkout claude/magical-faraday-8wqdto
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install numpy pyyaml pillow onnx ultralytics pytest
```
- PyTorch·torchvision·onnxruntime-gpu는 **JetPack 버전에 맞는 NVIDIA 제공 휠**을 설치합니다.
  - 기준 문서: Ultralytics "NVIDIA Jetson" 가이드, NVIDIA Jetson AI Lab pip 인덱스
  - PyPI의 일반 `torch`는 Jetson GPU를 쓰지 못합니다.
- 확인:
  ```bash
  python3 -c "import torch,onnxruntime as o;print(torch.cuda.is_available(),o.get_available_providers())"
  ```
  `True`와 `CUDAExecutionProvider`(가능하면 `TensorrtExecutionProvider`)가 보여야 합니다.

## 2. 모델 준비
```bash
PYTHONPATH=src python3 scripts/edge/export_onnx.py --out edge_models      # 점수기·정책 ONNX
# 검출기 TensorRT 엔진(보드에서 직접 만들어야 함)
yolo export model=models/checkpoints/yolo3cls_best.pt format=engine half=True imgsz=640 && mv models/checkpoints/yolo3cls_best.engine yolo3cls_640_fp16.engine
yolo export model=models/checkpoints/yolo3cls_best.pt format=engine half=True imgsz=320 && mv models/checkpoints/yolo3cls_best.engine yolo3cls_320_fp16.engine
# (선택) INT8: 보정 데이터 yaml이 필요합니다. 없으면 건너뜁니다.
# yolo export model=models/checkpoints/yolo3cls_best.pt format=engine int8=True data=<calib.yaml> imgsz=640 && mv models/checkpoints/yolo3cls_best.engine yolo3cls_640_int8.engine
```

## 3. 측정
전력 모드마다 한 번씩 돌립니다. 모드 번호는 `nvpmodel -q`로 확인하세요(보드·JetPack마다 다릅니다).
```bash
sudo nvpmodel -m <모드> && sudo jetson_clocks
bash scripts/edge/run_matrix.sh 25W      # 인자는 결과 파일 이름에 붙는 모드 이름
```
- 기본 900프레임(15fps 기준 1분)입니다. `FRAMES=1800 bash ...`로 늘릴 수 있습니다.
- tegrastats가 있으면 전력(mW), RAM, GPU 사용률을 함께 기록합니다(sudo 없이 실행되는지 확인).
- 각 조합은 처리 시작 전 10초 동안 대기 전력을 먼저 잽니다(`power_idle`, E4 증가분 기준). `--idle-s 0`으로 끌 수 있습니다.
- 마지막에 `tests/test_edge_streaming.py`를 보드에서 돌려 `<보드>_<모드>_e5_pytest.txt`에 저장합니다(E5, 사후 선별과 비트 일치).
- 목표와 판정 규칙은 docs/42에 미리 고정되어 있습니다.
- `trt640_fp16_scorercpu`(점수기 CPU)와 `trt640_fp16_scorercpu_s2`(점수기 2프레임마다, 사이 값 유지)는 docs/42 뒤에 추가한 E2 대안 조합입니다. 시뮬레이터 예측과 추가 이유는 docs/44에 있습니다. 주 판정은 docs/42대로 `trt640_fp16`으로 합니다.
- 실제 주행 영상으로 재려면 `bench_pipeline.py --source video --video <파일>`을 쓰세요.

## 3b. 학습 점수기로 하는 추가 확인(선택, 각 수 분)
학습한 점수기 ONNX(보정 온도 포함)와 확인 자료는 `models/edge/`에 들어 있습니다.
```bash
# (1) 엣지 점수 = 클라우드 점수: 풀 에피소드 20개를 프레임 단위로 흘려 오차를 기록
PYTHONPATH=src python3 scripts/edge/check_score_parity.py --scorer models/edge/scorer_w16_trained.onnx \
    --fixture models/edge/parity_fixture.npz --providers CUDAExecutionProvider,CPUExecutionProvider --tag <보드>_<모드>
# (2) 실주행 영상(comma.ai speedchallenge) 스트림 시연: 디코딩→검출→점수→스트리밍 선별, 사후 선별과 비트 일치 확인
mkdir -p data/raw/comma_speedchallenge && cd data/raw/comma_speedchallenge
curl -L -o train.txt https://raw.githubusercontent.com/commaai/speedchallenge/master/data/train.txt
curl -L -o train.mp4 https://media.githubusercontent.com/media/commaai/speedchallenge/master/data/train.mp4
cd ../../..
PYTHONPATH=src python3 scripts/edge/comma_stream_demo.py --video data/raw/comma_speedchallenge/train.mp4 \
    --speed data/raw/comma_speedchallenge/train.txt --scorer models/edge/scorer_w16_trained.onnx \
    --detector yolo3cls_640_fp16.engine --device 0 --tag <보드>_<모드>
```
- `comma_stream_demo.py`는 20 fps 영상 20,400프레임 전체를 처리합니다. `--max-frames`로 줄일 수 있습니다.
- 결과는 `experiments/exp_200_edge/results/<태그>_score_parity.json`, `<태그>_comma_stream.json`에 저장됩니다.

## 4. 결과 올리기
```bash
git add experiments/exp_200_edge/results/
git commit -m "Jetson 실측 결과(<모드>)" && git push origin claude/magical-faraday-8wqdto
```

## 5. 결과 JSON 항목
| 항목 | 내용 |
|---|---|
| `stages` | 단계별 지연(평균, p50, p95, p99, 최대, ms) |
| `realtime` | 카메라 주기 대비 여유도와 주기 초과 비율 |
| `throughput_fps` | 처리율 |
| `memory` | 최대 RSS, GPU 최대 할당 |
| `power` | tegrastats 평균·최대 |
| `selection` | 예산, 보관 최대 클립 수, 저장 비율 |
| `device` | 보드, L4T, nvpmodel, 라이브러리 버전 |

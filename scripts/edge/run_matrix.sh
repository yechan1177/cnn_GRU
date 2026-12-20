#!/usr/bin/env bash
# Jetson 실측 조합 실행(docs/41). 결과: experiments/exp_200_edge/results/<보드>_<전력모드>_<조합>.json
# 사용: bash scripts/edge/run_matrix.sh [전력모드 이름, 예: 25W]   (전력 모드는 미리 sudo nvpmodel로 설정)
set -euo pipefail
PY=${PY:-python3}
MODE=${1:-unknown}
FR=${FRAMES:-900}
export PYTHONPATH=${PYTHONPATH:-src}
BOARD=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null | tr ' ' '_' | tr -cd '[:alnum:]_' || echo device)
M=edge_models
D=models/checkpoints/yolo3cls_best.pt
[ -f $M/scorer_w16.onnx ] || $PY scripts/edge/export_onnx.py --out $M
run() { echo "== $1"; $PY scripts/edge/bench_pipeline.py --frames $FR --tag "${BOARD}_${MODE}_$1" "${@:2}"; }
# 1) 검출기 정밀도·입력 크기 (점수기·선별 포함, 정책 제외)
run pt640_fp32      --detector $D --imgsz 640 --device 0
run pt640_fp16      --detector $D --imgsz 640 --device 0 --half
[ -f yolo3cls_640_fp16.engine ] && run trt640_fp16 --detector yolo3cls_640_fp16.engine --imgsz 640
[ -f yolo3cls_640_int8.engine ] && run trt640_int8 --detector yolo3cls_640_int8.engine --imgsz 640
[ -f yolo3cls_320_fp16.engine ] && run trt320_fp16 --detector yolo3cls_320_fp16.engine --imgsz 320
# 1b) 문헌 기반 시뮬레이터(docs/44)가 GPU 점수기의 E2 미달을 예측해 추가한 조합(주 조합 + 점수기 CPU). docs/42 주 조합 판정은 그대로 두고 함께 보고한다
[ -f yolo3cls_640_fp16.engine ] && run trt640_fp16_scorercpu --detector yolo3cls_640_fp16.engine --imgsz 640 --providers CPUExecutionProvider
[ -f yolo3cls_640_fp16.engine ] && run trt640_fp16_scorercpu_s2 --detector yolo3cls_640_fp16.engine --imgsz 640 --providers CPUExecutionProvider --scorer-stride 2
# 2) 점수기 실행 장치(CPU vs GPU)
run scorer_cpu --detector $D --imgsz 640 --device 0 --half --providers CPUExecutionProvider
# 3) 정책 탑재 추론까지(제어 주기 = 카메라 프레임마다)
run full_policy --detector $D --imgsz 640 --device 0 --half --policy $M/policy_v4.onnx
# 4) 클립 저장(디스크 쓰기) 포함
run full_store --detector $D --imgsz 640 --device 0 --half --policy $M/policy_v4.onnx --store-dir /tmp/care_clips
# 5) 검출 없이 점수기·선별·정책만(경량 경로 상한)
run no_detector --detector "" --policy $M/policy_v4.onnx
# 6) E5 정확성: 보드 수치 환경에서 스트리밍 = 사후 선별 비트 일치 테스트(docs/42)
OUT=experiments/exp_200_edge/results/${BOARD}_${MODE}_e5_pytest.txt
$PY -m pytest -q tests/test_edge_streaming.py > "$OUT" 2>&1 && echo "E5 통과" || echo "E5 실패(내용: $OUT)"
echo "완료: experiments/exp_200_edge/results/"

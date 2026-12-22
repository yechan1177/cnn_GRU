"""실주행 영상(comma.ai speedchallenge) 스트림에서 온디바이스 CARE 시연(docs/41 3절 항목).

목적(시스템 시연, 판정 지표 아님)
1. 실영상을 프레임 순서대로 흘리면서 검출 → 특징 → 학습 점수기(ONNX) → 스트리밍 선별을 온라인으로 돌린다.
2. 같은 키를 쓰면 스트리밍 선택이 사후 선별 `select_shared`와 같은지(비트 일치) 시드 5개에서 확인한다.
3. 단계별 지연을 기록한다. 이 스크립트를 클라우드 CPU에서 돌리면 기준선이고, 보드에서 돌리면 보드 실측이다.
4. 탐색(사전 등록 밖): 선택 클립의 제동 프레임 비율을 무작위와 비교한다. 제동 라벨은 속도 센서에서만 만든다.
   점수기는 합성 데이터로 학습했으며, 실영상 제동 예측은 이전에 우연 수준(AUROC 0.52, docs/33)이었다.

사용:
    PYTHONPATH=src python scripts/edge/export_onnx.py --out edge_models_trained \
        --scorer-ckpt experiments/exp_120_vla_v3/cache/scorer_driving.pt
    PYTHONPATH=src python scripts/edge/comma_stream_demo.py --video data/raw/comma_speedchallenge/train.mp4 \
        --speed data/raw/comma_speedchallenge/train.txt --scorer edge_models_trained/scorer_w16.onnx
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("comma_stream_demo")


def _entropy_norm(p: np.ndarray) -> float:
    q = np.clip(p, 1e-12, 1.0)
    return float(-(q * np.log(q)).sum() / np.log(len(q)))


def main() -> None:
    import cv2
    import onnxruntime as ort

    from vcp.edge import ClipScoreAccumulator, StreamingCARE, stream_select_mask
    from vcp.features import build_feature_extractor
    from vcp.features.base import Detection, FrameDetections
    from vcp.tools.build_comma_dataset import speed_labels
    from vcp.vla.curation import _shared_plan, clip_starts, select_shared

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="실영상 스트리밍 CARE 시연")
    ap.add_argument("--video", required=True)
    ap.add_argument("--speed", required=True, help="프레임별 속도(train.txt)")
    ap.add_argument("--detector", default="models/checkpoints/yolo3cls_best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--clip-len", type=int, default=30)
    ap.add_argument("--budget", type=float, default=0.02)
    ap.add_argument("--reservoir", type=float, default=0.9)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--max-frames", type=int, default=0, help="0이면 영상 전체")
    ap.add_argument("--tag", default="cloud_xeon4c_cpu")
    ap.add_argument("--out-dir", default="experiments/exp_200_edge/results")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(n_total, a.max_frames) if a.max_frames > 0 else n_total
    speed = np.asarray([float(x) for x in Path(a.speed).read_text().split()], dtype=np.float32)[:n]
    group = np.zeros(n, dtype=np.int64)  # 세션 1개(영상 하나 = 연속 주행 1회)
    seeds = [int(s) for s in a.seeds.split(",")]

    from ultralytics import YOLO

    det = YOLO(a.detector, task="detect")
    feat = build_feature_extractor("v1v2", conf_threshold=a.conf, max_det=30)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    scorer = ort.InferenceSession(a.scorer, sess_options=opts, providers=["CPUExecutionProvider"])

    # 온라인 선별(시드 0): 세션 길이 n을 미리 알고 K를 정한다(사후 선별과 같은 규칙). 저장소 키 = 사후 선별 순열의 순위
    starts0, k0, _, perm0 = _shared_plan(a.budget, group, a.clip_len, np.random.default_rng(1000 + seeds[0]), a.reservoir)
    keys0 = np.empty(len(starts0))
    keys0[perm0] = np.arange(len(starts0), dtype=float)
    online = StreamingCARE(k0, a.reservoir, np.random.default_rng(0))
    acc = ClipScoreAccumulator(a.clip_len, a.lam)
    start_set = {int(s): i for i, s in enumerate(starts0)}

    e_arr = np.zeros(n, np.float32)
    u_arr = np.zeros(n, np.float32)
    stages: dict[str, list[float]] = {k: [] for k in ("decode", "detector", "features", "scorer", "select", "total")}
    window: deque = deque(maxlen=16)
    cur: int | None = None
    t_wall = time.perf_counter()
    for t in range(n):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"프레임 {t} 디코딩 실패")
        t1 = time.perf_counter()
        r = det.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False, device=a.device)[0]
        boxes: list[Detection] = []
        if r.boxes is not None and len(r.boxes):
            xyxy, cls, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
            boxes = [Detection(float(x1), float(y1), float(x2), float(y2), int(c), float(p)) for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf)]
        t2 = time.perf_counter()
        h, w = frame.shape[:2]
        window.append(np.asarray(feat.update(FrameDetections(t, t / a.fps, w, h, boxes)), dtype=np.float32))
        t3 = time.perf_counter()
        win = np.stack(list(window), 0)
        if len(win) < 16:
            win = np.concatenate([np.zeros((16 - len(win), win.shape[1]), win.dtype), win], 0)  # 세션 시작은 0 벡터 패딩(학습·클라우드 점수화 규칙 window_index와 같음)
        p = scorer.run(None, {"features": win[None]})[0][0]
        e_arr[t], u_arr[t] = float(p[2] + p[3]), _entropy_norm(p)
        t4 = time.perf_counter()
        if t in start_set:
            acc.reset()
            cur = start_set[t]
        if cur is not None:
            s = acc.update(float(e_arr[t]), float(u_arr[t]))
            if s is not None:
                online.offer(cur, s, float(keys0[cur]))
                cur = None
        t5 = time.perf_counter()
        for k, v in zip(stages, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0)):
            stages[k].append(v)
        if (t + 1) % 2000 == 0:
            logger.info("%d/%d 프레임, 평균 %.1f ms", t + 1, n, 1000 * np.mean(stages["total"]))
    wall = time.perf_counter() - t_wall
    cap.release()
    online_sel = sorted(online.finalize())

    # 정확 일치: 시드마다 사후 선별과 스트리밍(같은 키) 비교
    exact: dict[str, Any] = {}
    for sd in seeds:
        rng_a, rng_b = np.random.default_rng(1000 + sd), np.random.default_rng(1000 + sd)
        off = select_shared(e_arr, a.budget, group, a.clip_len, rng_a, reservoir=a.reservoir, entropy=u_arr, lam=a.lam)
        st, _, _, perm = _shared_plan(a.budget, group, a.clip_len, rng_b, a.reservoir)
        keys = np.empty(len(st))
        keys[perm] = np.arange(len(st), dtype=float)
        stream, info = stream_select_mask(e_arr, a.budget, group, a.clip_len, np.random.default_rng(0), a.reservoir, entropy=u_arr, lam=a.lam, keys=keys)
        exact[str(sd)] = {"bit_equal": bool(np.array_equal(off, stream)), "k": info["k"], "peak_kept": info["peak_kept"], "r_plus_k": info["r"] + info["k"]}
    starts = clip_starts(group, a.clip_len)
    off0 = select_shared(e_arr, a.budget, group, a.clip_len, np.random.default_rng(1000 + seeds[0]), reservoir=a.reservoir, entropy=u_arr, lam=a.lam)
    online_mask = np.zeros(n, bool)
    for c in online_sel:
        online_mask[int(starts[c]) : int(starts[c]) + a.clip_len] = True
    exact["online_seed0_equals_offline"] = bool(np.array_equal(online_mask, off0))

    # 탐색: 제동 프레임 비율(속도 센서 라벨)
    y, _, _ = speed_labels(speed, a.fps)
    brake = y == 2
    explore: dict[str, Any] = {"brake_share_all": float(brake.mean())}
    for name, sc in (("care", e_arr), ("random_shared", None)):
        vals = []
        for sd in seeds:
            m = select_shared(sc, a.budget, group, a.clip_len, np.random.default_rng(1000 + sd), reservoir=a.reservoir, entropy=u_arr if sc is not None else None, lam=a.lam if sc is not None else 0.0)
            vals.append(float(brake[m].mean()))
        explore[name] = {"mean": float(np.mean(vals)), "per_seed": vals}
    try:
        from sklearn.metrics import roc_auc_score

        explore["e_brake_auroc"] = float(roc_auc_score(brake, e_arr)) if 0 < brake.sum() < n else None
    except Exception:  # noqa: BLE001
        explore["e_brake_auroc"] = None

    def summ(v: list[float]) -> dict[str, float]:
        x = np.asarray(v) * 1000.0
        return {"mean_ms": float(x.mean()), "p50_ms": float(np.percentile(x, 50)), "p95_ms": float(np.percentile(x, 95)), "p99_ms": float(np.percentile(x, 99)), "max_ms": float(x.max())}

    period = 1.0 / a.fps
    tot = np.asarray(stages["total"])
    res = {
        "tag": a.tag,
        "kind": "comma_stream_demo",
        "note": "시스템 시연. 클라우드 CPU면 기준선이며 엣지 근거가 아니다. 제동 비율은 탐색(사전 등록 밖)이다.",
        "host": platform.node(),
        "machine": platform.machine(),
        "frames": n,
        "fps_source": a.fps,
        "wall_s": wall,
        "throughput_fps": n / wall,
        "realtime_miss_rate": float((tot > period).mean()),
        "stages": {k: summ(v) for k, v in stages.items()},
        "selection_overhead_ratio": float((np.sum(stages["scorer"]) + np.sum(stages["select"])) / np.sum(stages["total"])),
        "budget": a.budget,
        "clip_len": a.clip_len,
        "reservoir": a.reservoir,
        "lam": a.lam,
        "exactness": exact,
        "explore_brake": explore,
    }
    out = Path(a.out_dir) / f"{a.tag}_comma_stream.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("저장: %s", out)
    print(json.dumps({k: res[k] for k in ("frames", "throughput_fps", "realtime_miss_rate", "selection_overhead_ratio", "exactness")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

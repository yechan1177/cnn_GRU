"""온디바이스 CARE 파이프라인 실측(docs/41): 카메라 프레임 → 검출(YOLOv8n) → 특징(v1v2) → 점수기(CNN-GRU)
→ 스트리밍 선별 → (선택) 클립 저장, (선택) VLA-lite 정책 추론.

단계별 지연(평균·p50·p95·p99), 종단 간 지연과 처리율, 최대 메모리(RSS, GPU), Jetson 전력(tegrastats)을 잰다.
결과 JSON은 장치·설정과 함께 기록한다. 같은 스크립트를 클라우드 CPU에서도 돌려 기준선으로 쓴다.

예(Jetson Orin Nano):
    sudo nvpmodel -m 0 && sudo jetson_clocks          # 전력 모드는 결과에 기록된다
    PYTHONPATH=src python scripts/edge/bench_pipeline.py \
        --detector models/checkpoints/yolo3cls_best.pt --imgsz 640 --half \
        --scorer edge_models/scorer_w16.onnx --policy edge_models/policy_v4.onnx \
        --frames 600 --source synthetic --tag orin_nano_640_fp16
결과: experiments/exp_200_edge/results/<tag>.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import resource
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("bench_pipeline")
STAGES = ("capture", "detector", "features", "scorer", "select", "store", "policy", "total")


# ----------------------------------------------------------------------
# 장치 정보와 전력 측정
# ----------------------------------------------------------------------
def device_info() -> dict[str, Any]:
    info: dict[str, Any] = {"machine": platform.machine(), "platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count()}
    for p, k in (("/proc/device-tree/model", "board"), ("/etc/nv_tegra_release", "l4t")):
        try:
            info[k] = Path(p).read_text(errors="ignore").strip("\x00\n ")[:200]
        except OSError:
            pass
    try:
        info["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout.strip()[:200]
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["ort_providers"] = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        pass
    return info


class Tegrastats:
    """tegrastats를 백그라운드로 읽어 전력(mW)·RAM(MB)·GPU 사용률을 모은다. Jetson이 아니면 아무것도 하지 않는다."""

    def __init__(self, interval_ms: int = 200) -> None:
        self.samples: list[dict[str, float]] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._interval = interval_ms

    def start(self) -> bool:
        try:
            self._proc = subprocess.Popen(["tegrastats", "--interval", str(self._interval)], stdout=subprocess.PIPE, text=True)
        except OSError:
            return False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return True

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            s: dict[str, float] = {"t": time.perf_counter()}
            m = re.search(r"RAM (\d+)/(\d+)MB", line)
            if m:
                s["ram_mb"] = float(m.group(1))
            m = re.search(r"GR3D_FREQ (\d+)%", line)
            if m:
                s["gpu_util"] = float(m.group(1))
            for name, val in re.findall(r"(VDD_[A-Z0-9_]+|VIN_SYS_5V0|POM_5V_IN) (\d+)mW", line):
                s[f"p_{name}"] = float(val)
            self.samples.append(s)

    def stop(self) -> dict[str, Any]:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if not self.samples:
            return {}
        keys = {k for s in self.samples for k in s if k != "t"}
        return {k: {"mean": float(np.mean([s[k] for s in self.samples if k in s])), "max": float(np.max([s[k] for s in self.samples if k in s]))} for k in sorted(keys)} | {"n_samples": len(self.samples)}


# ----------------------------------------------------------------------
# 입력 프레임
# ----------------------------------------------------------------------
def frame_source(kind: str, path: str | None, n: int, size: tuple[int, int]) -> Any:
    """프레임 생성기. synthetic은 매 프레임 다른 무작위 영상(디코딩 비용 없음), video는 OpenCV 디코딩."""

    if kind == "video":
        import cv2

        cap = cv2.VideoCapture(path)
        i = 0
        while i < n:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            i += 1
            yield frame
        cap.release()
        return
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    for i in range(n):
        yield np.roll(base, i * 3, axis=1)


# ----------------------------------------------------------------------
# 파이프라인
# ----------------------------------------------------------------------
class Pipeline:
    def __init__(self, a: argparse.Namespace) -> None:
        from vcp.edge import ClipScoreAccumulator, StreamingCARE
        from vcp.features import build_feature_extractor

        self.a = a
        self.det = None
        if a.detector:
            from ultralytics import YOLO

            self.det = YOLO(a.detector, task="detect")
        self.feat = build_feature_extractor("v1v2", conf_threshold=a.conf, max_det=30)
        self.window: deque = deque(maxlen=16)
        self.scorer = self._ort(a.scorer) if a.scorer else None
        self.policy = self._ort(a.policy) if a.policy else None
        self.acc = ClipScoreAccumulator(a.clip_len, lam=a.lam)
        n_clips = max(1, a.frames // a.clip_len)
        self.budget = max(1, int(round(a.budget * a.frames / a.clip_len)))
        self.store_dir = Path(a.store_dir) if a.store_dir else None
        self.clip_frames: list[np.ndarray] = []
        self.clip_id = 0
        self.evicted = 0
        self.sel = StreamingCARE(min(self.budget, n_clips), a.reservoir, np.random.default_rng(0), on_evict=self._evict)
        self.last_eu: tuple[float, float] = (0.0, 0.0)
        self.feat_hist: deque = deque(maxlen=15)
        self.speed_hist: deque = deque(maxlen=15)
        if self.store_dir:
            self.store_dir.mkdir(parents=True, exist_ok=True)

    def _ort(self, path: str) -> Any:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        order = [p for p in self.a.providers.split(",") if p in avail] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.a.ort_threads
        sess = ort.InferenceSession(path, sess_options=opts, providers=order)
        logger.info("ONNX %s 공급자: %s", Path(path).name, sess.get_providers())
        return sess

    def _evict(self, clip_id: int) -> None:
        self.evicted += 1
        if self.store_dir:
            p = self.store_dir / f"clip_{clip_id:06d}.npz"
            if p.exists():
                p.unlink()

    def step(self, t: int, frame: np.ndarray, tm: dict[str, list[float]]) -> None:
        from vcp.features.base import Detection, FrameDetections

        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        boxes: list[Detection] = []
        if self.det is not None:
            kw = {"half": True} if self.a.half else {}  # .engine은 내보낼 때 정밀도가 정해지므로 .pt에서만 의미가 있다
            r = self.det.predict(frame, imgsz=self.a.imgsz, conf=self.a.conf, verbose=False, device=self.a.device, **kw)[0]
            b = r.boxes
            if b is not None and len(b):
                xyxy, cls, conf = b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()
                boxes = [Detection(float(x1), float(y1), float(x2), float(y2), int(c), float(p)) for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf)]
        t1 = time.perf_counter()
        x = np.asarray(self.feat.update(FrameDetections(t, t / self.a.fps, w, h, boxes)), dtype=np.float32)
        self.window.append(x)
        t2 = time.perf_counter()
        e, u = self.last_eu
        if self.scorer is not None and t % self.a.scorer_stride == 0:  # s프레임마다 실행, 사이는 직전 값 유지(클라우드도 같은 규칙이면 선택이 같다, docs/44)
            win = np.stack(list(self.window), 0)
            if len(win) < 16:
                win = np.concatenate([np.zeros((16 - len(win), win.shape[1]), win.dtype), win], 0)  # 세션 시작은 0 벡터 패딩(학습·클라우드 점수화 규칙 window_index와 같음)
            p = self.scorer.run(None, {"features": win[None].astype(np.float32)})[0][0]
            e = float(p[2] + p[3])  # P(경고) + P(강한 제동)
            u = float(-(np.clip(p, 1e-12, 1) * np.log(np.clip(p, 1e-12, 1))).sum() / np.log(len(p)))
            self.last_eu = (e, u)
        t3 = time.perf_counter()
        if self.store_dir is not None:
            self.clip_frames.append(frame)
        s = self.acc.update(e, u)
        t4 = time.perf_counter()
        ts = t4
        if s is not None:
            if self.store_dir is not None:  # 클립 후보를 임시 저장(현장 장치의 링 버퍼 → 저장소 기록)
                np.savez(self.store_dir / f"clip_{self.clip_id:06d}.npz", frames=np.stack(self.clip_frames[-self.a.clip_len :]))
                self.clip_frames.clear()
            ts = time.perf_counter()
            self.sel.offer(self.clip_id, s)
            self.clip_id += 1
        t5 = time.perf_counter()
        if self.policy is not None and t % self.a.policy_every == 0:
            self.feat_hist.appendleft(x)
            feats = np.zeros((1, 8, 32), np.float32)
            hist = list(self.feat_hist)
            for k in range(8):
                feats[0, k] = hist[min(2 * k, len(hist) - 1)]
            small = np.ascontiguousarray(np.resize(frame, (64, 64, 3)).transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
            img = np.concatenate([small, small], 1)
            tok = np.zeros((1, 24), np.int64)
            self.policy.run(None, {"image": img, "tokens": tok, "proprio": np.zeros((1, 1), np.float32), "features": feats})
        t6 = time.perf_counter()
        tm["detector"].append(t1 - t0)
        tm["features"].append(t2 - t1)
        tm["scorer"].append(t3 - t2)
        tm["store"].append(ts - t4 if s is not None else 0.0)
        tm["select"].append((t5 - ts) + (t4 - t3))
        tm["policy"].append(t6 - t5)


def summarize(v: list[float]) -> dict[str, float]:
    a = np.asarray(v) * 1000.0
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max())}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="온디바이스 CARE 파이프라인 실측")
    ap.add_argument("--detector", default="models/checkpoints/yolo3cls_best.pt", help=".pt/.onnx/.engine, 빈 문자열이면 검출 생략")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true", help="FP16(.engine 또는 CUDA .pt)")
    ap.add_argument("--device", default=None, help="ultralytics device(예: 0, cpu)")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--scorer", default="edge_models/scorer_w16.onnx")
    ap.add_argument("--policy", default="", help="policy_v4.onnx를 주면 정책 추론도 잰다")
    ap.add_argument("--policy-every", type=int, default=1, help="정책 추론 간격(프레임)")
    ap.add_argument("--scorer-stride", type=int, default=1, help="점수기 실행 간격(프레임). 사이 프레임은 직전 점수 유지(docs/44)")
    ap.add_argument("--providers", default="TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider")
    ap.add_argument("--ort-threads", type=int, default=1)
    ap.add_argument("--source", choices=("synthetic", "video"), default="synthetic")
    ap.add_argument("--video", default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=15.0, help="카메라 프레임률(실시간 여유도 계산용)")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--idle-s", type=float, default=10.0, help="파이프라인 시작 전 대기 전력 측정 시간(초, E4 증가분 기준, docs/42). 0이면 생략")
    ap.add_argument("--clip-len", type=int, default=30)
    ap.add_argument("--budget", type=float, default=0.02)
    ap.add_argument("--reservoir", type=float, default=0.9)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--store-dir", default="", help="주면 후보 클립을 실제로 디스크에 쓰고 지운다(저장 비용 포함)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default="experiments/exp_200_edge/results")
    a = ap.parse_args()

    info = device_info()
    pipe = Pipeline(a)
    tm: dict[str, list[float]] = {k: [] for k in STAGES}
    frames = frame_source(a.source, a.video, a.frames + a.warmup, (a.width, a.height))
    power_idle: dict[str, Any] = {}
    if a.idle_s > 0:  # 모델 적재 뒤, 처리 시작 전 대기 전력(E4 기준선)
        tg_idle = Tegrastats()
        if tg_idle.start():
            time.sleep(a.idle_s)
            power_idle = tg_idle.stop()
    tg = Tegrastats()
    have_tg = False
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t_start = None
    tc = time.perf_counter()
    for i, frame in enumerate(frames):
        cap_t = time.perf_counter() - tc
        if i == a.warmup:  # 예열 뒤부터 측정
            tm = {k: [] for k in STAGES}
            have_tg = tg.start()
            t_start = time.perf_counter()
        t0 = time.perf_counter()
        pipe.step(i, frame, tm)
        tm["total"].append(time.perf_counter() - t0)
        tm["capture"].append(cap_t)
        tc = time.perf_counter()
    wall = time.perf_counter() - (t_start or time.perf_counter())
    chosen = pipe.sel.finalize()
    power = tg.stop() if have_tg else {}
    gpu_mem = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu_mem = torch.cuda.max_memory_allocated() / 2**20
    except Exception:  # noqa: BLE001
        pass
    n = len(tm["total"])
    stages = {k: summarize(v) for k, v in tm.items() if v and any(v)}
    period_ms = 1000.0 / a.fps
    res = {
        "tag": a.tag,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": info,
        "config": {k: v for k, v in vars(a).items()},
        "n_frames": n,
        "stages": stages,
        "throughput_fps": n / wall if wall > 0 else None,
        "realtime": {"camera_fps": a.fps, "period_ms": period_ms, "p95_total_ms": stages["total"]["p95_ms"], "headroom_p95": 1 - stages["total"]["p95_ms"] / period_ms, "deadline_miss_rate": float(np.mean(np.asarray(tm["total"]) * 1000 > period_ms))},
        "memory": {"peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, "rss_before_mb": rss0 / 1024.0, "gpu_peak_alloc_mb": gpu_mem},
        "power": power,
        "power_idle": power_idle,
        "selection": {"budget_clips": pipe.sel.budget_clips, "reservoir_clips": pipe.sel.r, "clips_seen": pipe.sel.n_seen, "chosen": len(chosen), "peak_kept_clips": pipe.sel.peak_kept, "evicted": pipe.evicted, "stored_frame_ratio": len(chosen) * a.clip_len / max(1, n)},
    }
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{platform.node()}_{a.imgsz}{'_fp16' if a.half else ''}"
    (out / f"{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    logger.info("총 지연 p95 %.2f ms (주기 %.1f ms), 처리율 %.1f fps, 결과 %s", stages["total"]["p95_ms"], period_ms, res["throughput_fps"] or 0, out / f"{tag}.json")


if __name__ == "__main__":
    main()

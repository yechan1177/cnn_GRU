from __future__ import annotations

"""문헌 기반 Jetson Orin Nano 파이프라인 시뮬레이터(docs/44).

목적: 보드 실측 전에 엣지 지표(E1·E2·E4·E7)의 **예측 분포**를 만든다. 예측을 사전 등록해 두고 보드 결과로 검증한다.
이 결과는 사전 등록 docs/42의 E 판정에 쓰지 않는다. E 판정은 보드 실측으로만 한다.

모형
- 단계 시간: 프레임 t의 단계 j 처리 시간 τ_{t,j} = μ_j(θ) · ε_{t,j}. ε는 평균 1의 로그정규 지터(변동계수 cv_j)다.
  드물게 생기는 지연 스파이크(GC·DVFS·열)를 확률 p_s, 크기 U[a, b] ms로 더한다.
- 평균 μ_j(θ)
  - GPU 검출 추론: μ_inf = L_lit(형식) · m_arch · a(입력 비율) · s(입력 크기) · g(전력 모드)
    - L_lit: Ultralytics 공개 벤치마크 YOLO11n, Orin Nano Super, 640, 추론만
    - m_arch: YOLOv8n/YOLO11n 비율. 같은 장치(Orin NX)의 공개 값 비교로 1.11~1.12였다
  - CPU 단계(전처리·후처리·특징·점수기·선별·정책·디코딩): μ = (클라우드 Xeon 실측 평균) · c · c_mode. c는 Xeon 대비 Cortex-A78AE 단일 스레드 감속비다.
- 실행 구조
  - seq: 한 스레드가 프레임마다 모든 단계를 차례로 돈다(현재 키트 `bench_pipeline.py`).
  - pipe: GPU 단계와 CPU 단계를 두 스레드로 겹친다(탐색 설계). 처리율은 max(GPU, CPU)로 정해진다.
- 카메라: 주기 T = 1/fps로 도착하고 버퍼는 1칸이다. 처리 중이면 새 프레임이 이전 대기 프레임을 덮어쓴다(드롭).
- 출력
  - E1형 서비스 시간: 키트 정의와 같다. 프레임 처리 시간이며 대기는 포함하지 않는다.
  - 드롭률, 도착→완료 지연
  - GPU·CPU 점유율
  - 전력 증가분 ΔP = u_gpu·ΔP_gpu + u_cpu·ΔP_cpu (모드 상한으로 자름)
- 불확실성: θ를 사전분포에서 S번 뽑는 몬테카를로다. 각 θ로 프레임 N개를 시뮬레이션한다.

모든 매개변수에 출처를 단다. `verified=False`는 문헌 값이 없어 가정한 범위다. 보고서에 [검증 필요]로 표시한다.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class Param:
    """사전분포 U[lo, hi](lo == hi면 고정값)와 출처."""

    lo: float
    hi: float
    source: str
    verified: bool

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return np.full(n, self.lo) if self.lo == self.hi else rng.uniform(self.lo, self.hi, n)


_UL_JP61 = "Ultralytics Jetson 가이드(v8.3.200 태그), Orin Nano Super, YOLO11n, 640, MAXN SUPER, JP6.1, Ultralytics 8.3.157, 추론만"
_CLOUD = "본 연구 클라우드 Xeon 2.3GHz 실측(exp_200_edge/results, 검출 분해는 comma 300프레임)"

PARAMS: dict[str, Param] = {
    # GPU 검출 추론(문헌 값 ±10%: 소프트웨어 판·JetPack 차이. YOLO26n 표 JP6.1 대비 JP7.2 차이가 PyTorch 외 ±15% 안)
    "inf_pt_fp32": Param(13.70 * 0.9, 13.70 * 1.1, _UL_JP61 + ": PyTorch 13.70 ms", True),
    "inf_trt_fp32": Param(7.44 * 0.9, 7.44 * 1.1, _UL_JP61 + ": TensorRT FP32 7.44 ms", True),
    "inf_trt_fp16": Param(4.53 * 0.9, 4.53 * 1.1, _UL_JP61 + ": TensorRT FP16 4.53 ms", True),
    "inf_trt_int8": Param(3.70 * 0.9, 3.70 * 1.1, _UL_JP61 + ": TensorRT INT8 3.70 ms", True),
    "pt_half_factor": Param(0.6, 1.0, "PyTorch FP16(--half)/FP32 추론 비. Jetson 공개 값 없음", False),
    "m_arch": Param(1.05, 1.20, "YOLOv8n/YOLO11n: Orin NX 공개 값 TRT FP32 8.9/7.94=1.12, PyTorch 14.3/12.9=1.11(Ultralytics v8.2.80·v8.3.200 태그). 본 검출기 8.2 GFLOPs(YOLOv8n 8.7)", True),
    "aspect_gamma": Param(0.5, 1.0, "직사각 입력(PyTorch 가변 크기) 화소 비 r에 대한 추론 시간 지수 r^γ. 공개 값 없음", False),
    "size320_factor": Param(0.35, 0.65, "320/640 추론 시간 비(GPU). 화소 비 0.25보다 크다고 가정. 클라우드 CPU 실측 0.355", False),
    "mode15w_gpu_factor": Param(1.3, 1.7, "원판 15W 모드 대비 MAXN SUPER 추론 시간 비. GPU 최대 클럭 1020 MHz(Ultralytics 비교표) 대 원판 625 MHz", False),
    # CPU 감속비
    "cpu_slowdown": Param(1.5, 3.0, "Xeon 2.3GHz 대비 Cortex-A78AE 1.7GHz 단일 스레드 감속비. 같은 작업 공개 비교 없음", False),
    "mode15w_cpu_factor": Param(1.13, 1.13, "CPU 최대 클럭 1.7 GHz(Super) 대 1.5 GHz(원판) 비 [원판 1.5 GHz 검증 필요]", False),
    # GPU 실행 점수기·정책(ONNX Runtime CUDA, 작은 모델은 커널 실행 오버헤드가 지배)
    "scorer_gpu_ms": Param(0.5, 3.0, "ORT CUDA EP 점수기(57k 파라미터 GRU) 1회 지연. 공개 값 없음", False),
    "policy_gpu_ms": Param(1.0, 4.0, "ORT CUDA EP v4 정책(569k 파라미터) 1회 지연. 공개 값 없음", False),
    # 지터·스파이크
    "gpu_cv": Param(0.03, 0.15, "GPU 추론 변동계수. 공개 값 없음", False),
    "spike_p": Param(0.0, 0.01, "프레임당 지연 스파이크 확률(GC·DVFS·열). 공개 값 없음", False),
    "spike_lo_ms": Param(5.0, 5.0, "스파이크 크기 하한(가정)", False),
    "spike_hi_ms": Param(30.0, 30.0, "스파이크 크기 상한(가정)", False),
    # 전력(모두 가정 범위)
    "p_idle_w": Param(4.0, 7.0, "개발 키트 대기 전력(모듈+캐리어). 공개 값 없음", False),
    "dp_gpu_full_w": Param(4.0, 9.0, "GPU 100% 점유 시 대기 대비 증가분, MAXN SUPER. 공개 값 없음", False),
    "dp_gpu_full_15w": Param(2.5, 6.0, "같은 값, 원판 15W 모드", False),
    "dp_cpu_core_w": Param(0.4, 1.0, "CPU 코어 하나 100% 점유 시 증가분. 공개 값 없음", False),
    "cap_maxn_w": Param(25.0, 25.0, "MAXN SUPER 상한을 25W로 둠 [검증 필요: MAXN SUPER는 고정 상한 없음]", False),
    "cap_15w_w": Param(15.0, 15.0, "nvpmodel 15W 모드 예산", True),
}

# 클라우드 실측 평균(ms)과 변동계수 근사(p95/평균에서 로그정규 역산). 디코딩은 comma 640×480 H.264
CLOUD_STAGE: dict[str, tuple[float, float]] = {
    "decode": (0.595, 1.756),
    "preprocess": (1.456, 1.968),  # comma 640×480 입력
    "postprocess": (0.818, 1.234),
    "features": (0.057, 0.090),
    "scorer_cpu": (0.382, 0.507),
    "select": (0.013, 0.033),
    "policy_cpu": (1.269, 1.902),
}


def _cv_from_p95(mean: float, p95: float) -> float:
    """로그정규 X(평균 1 정규화)에서 p95/평균 비로 변동계수를 근사한다."""

    r = max(p95 / mean, 1.0001)
    # 로그정규: p95/mean = exp(1.645σ − σ²/2). σ를 수치로 푼다
    lo, hi = 1e-4, 3.0
    for _ in range(60):
        s = 0.5 * (lo + hi)
        if math.exp(1.645 * s - 0.5 * s * s) < r:
            lo = s
        else:
            hi = s
    return math.sqrt(math.exp(s * s) - 1.0)


@dataclass(frozen=True, slots=True)
class EdgeConfig:
    """보드 실측 조합 1개(run_matrix.sh와 이름을 맞춘다)."""

    name: str
    det: str  # pt_fp32 | pt_fp16 | trt_fp16 | trt_int8 | none
    imgsz: int = 640
    width: int = 1280
    height: int = 720
    scorer_dev: str = "gpu"  # gpu | cpu (키트 기본 공급자 순서는 TRT→CUDA→CPU)
    scorer_stride: int = 1  # s프레임마다 점수기 실행, 사이는 직전 값 유지(docs/44 4절). 평균 비용 1/s로 상각
    policy: bool = False
    policy_dev: str = "gpu"
    decode: bool = False  # 합성 입력은 디코딩이 없다(키트 total에도 capture는 빠짐)


BOARD_MATRIX: tuple[EdgeConfig, ...] = (
    EdgeConfig("pt640_fp32", "pt_fp32"),
    EdgeConfig("pt640_fp16", "pt_fp16"),
    EdgeConfig("trt640_fp16", "trt_fp16"),
    EdgeConfig("trt640_int8", "trt_int8"),
    EdgeConfig("trt320_fp16", "trt_fp16", imgsz=320),
    EdgeConfig("trt640_fp16_scorercpu", "trt_fp16", scorer_dev="cpu"),
    EdgeConfig("trt640_fp16_scorercpu_s2", "trt_fp16", scorer_dev="cpu", scorer_stride=2),
    EdgeConfig("trt640_fp16_scorercpu_s3", "trt_fp16", scorer_dev="cpu", scorer_stride=3),
    EdgeConfig("scorer_cpu", "pt_fp16", scorer_dev="cpu"),
    EdgeConfig("full_policy", "pt_fp16", policy=True),
    EdgeConfig("no_detector", "none", policy=True),
)


def sample_theta(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    return {k: p.sample(rng, n) for k, p in PARAMS.items()}


def stage_means(th: dict[str, float], cfg: EdgeConfig, mode: str) -> dict[str, tuple[float, float, str]]:
    """단계별 (평균 ms, 변동계수, 자원 'gpu'|'cpu')."""

    if mode not in ("maxn_super", "15w"):
        raise ValueError(f"mode는 maxn_super 또는 15w: {mode}")
    c = th["cpu_slowdown"] * (th["mode15w_cpu_factor"] if mode == "15w" else 1.0)
    g = th["mode15w_gpu_factor"] if mode == "15w" else 1.0
    out: dict[str, tuple[float, float, str]] = {}
    pix_scale = (cfg.width * cfg.height) / (640 * 480)
    if cfg.decode:
        m, p95 = CLOUD_STAGE["decode"]
        out["decode"] = (m * c * pix_scale, _cv_from_p95(m, p95), "cpu")
    if cfg.det != "none":
        if cfg.det.startswith("pt"):
            base = th["inf_pt_fp32"] * (th["pt_half_factor"] if cfg.det == "pt_fp16" else 1.0)
            # PyTorch는 최소 패딩 직사각 입력(stride 32)
            h_in = math.ceil(cfg.imgsz * cfg.height / cfg.width / 32) * 32
            r = (cfg.imgsz * h_in) / (cfg.imgsz * cfg.imgsz)
            base *= r ** th["aspect_gamma"]
        else:
            base = th[f"inf_{cfg.det}"]  # 엔진은 고정 정사각 입력
        if cfg.imgsz == 320:
            base *= th["size320_factor"]
        out["det_infer"] = (base * th["m_arch"] * g, th["gpu_cv"], "gpu")
        m, p95 = CLOUD_STAGE["preprocess"]
        out["det_pre"] = (m * c * pix_scale ** 0.5, _cv_from_p95(m, p95), "cpu")  # 리사이즈 비용은 입력 화소에 대략 비례(지수 0.5로 완화)
        m, p95 = CLOUD_STAGE["postprocess"]
        out["det_post"] = (m * c, _cv_from_p95(m, p95), "cpu")
    for k in ("features", "select"):
        m, p95 = CLOUD_STAGE[k]
        out[k] = (m * c, _cv_from_p95(m, p95), "cpu")
    if cfg.scorer_dev == "gpu":
        out["scorer"] = (th["scorer_gpu_ms"] * g, th["gpu_cv"], "gpu")
    else:
        m, p95 = CLOUD_STAGE["scorer_cpu"]
        out["scorer"] = (m * c, _cv_from_p95(m, p95), "cpu")
    if cfg.scorer_stride > 1:
        m, cv, dev = out["scorer"]
        out["scorer"] = (m / cfg.scorer_stride, cv, dev)
    if cfg.policy:
        if cfg.policy_dev == "gpu":
            out["policy"] = (th["policy_gpu_ms"] * g, th["gpu_cv"], "gpu")
        else:
            m, p95 = CLOUD_STAGE["policy_cpu"]
            out["policy"] = (m * c, _cv_from_p95(m, p95), "cpu")
    return out


def _draw(rng: np.random.Generator, mean: float, cv: float, n: int) -> np.ndarray:
    s2 = math.log(1.0 + cv * cv)
    return mean * np.exp(rng.normal(-0.5 * s2, math.sqrt(s2), n))


def simulate_once(
    th: dict[str, float],
    cfg: EdgeConfig,
    mode: str,
    rng: np.random.Generator,
    fps: float = 15.0,
    n_frames: int = 900,
    arch: str = "seq",
) -> dict[str, float]:
    """매개변수 1세트로 프레임 n_frames개를 시뮬레이션한다."""

    st = stage_means(th, cfg, mode)
    n = n_frames
    gpu = np.zeros(n)
    cpu = np.zeros(n)
    for _, (m, cv, dev) in st.items():
        x = _draw(rng, m, cv, n)
        if dev == "gpu":
            gpu += x
        else:
            cpu += x
    spikes = rng.random(n) < th["spike_p"]
    cpu = cpu + spikes * rng.uniform(th["spike_lo_ms"], th["spike_hi_ms"], n)
    service = gpu + cpu  # 프레임 하나의 처리 시간(키트 E1 정의)
    period = 1000.0 / fps
    # 카메라 1칸 버퍼 이벤트 시뮬레이션
    arrivals = np.arange(n) * period
    done_lat = []
    dropped = 0
    t_free = 0.0  # seq: 스레드가 빌 때, pipe: CPU 스레드가 빌 때
    t_gpu_free = 0.0
    i = 0
    processed = 0
    while i < n:
        start = max(arrivals[i], t_free if arch == "seq" else t_gpu_free)
        # 시작 시점까지 새로 도착한 프레임이 있으면 최신 프레임으로 교체(이전 대기 프레임은 드롭)
        j = i
        while j + 1 < n and arrivals[j + 1] <= start:
            j += 1
        dropped += j - i
        i = j
        if arch == "seq":
            end = start + service[i]
            t_free = end
        else:  # pipe: GPU 단계 뒤 CPU 단계, 서로 다른 프레임을 겹쳐 처리
            g_end = start + gpu[i]
            t_gpu_free = g_end
            end = max(g_end, t_free) + cpu[i]
            t_free = end
        done_lat.append(end - arrivals[i])
        processed += 1
        i += 1
    wall = max(t_free, arrivals[-1] + period)
    u_gpu = float(gpu.sum() * processed / n / wall)
    u_cpu = float(cpu.sum() * processed / n / wall)
    lat = np.asarray(done_lat)
    return {
        "service_mean_ms": float(service.mean()),
        "service_p95_ms": float(np.percentile(service, 95)),
        "service_miss_rate": float((service > period).mean()),
        "e2e_p95_ms": float(np.percentile(lat, 95)),
        "drop_rate": dropped / n,
        "u_gpu": min(1.0, u_gpu),
        "u_cpu": min(1.0, u_cpu),
        "curation_ratio": float((st["scorer"][0] + st["select"][0]) / sum(v[0] for v in st.values())),
        "gpu_mean_ms": float(gpu.mean()),
        "cpu_mean_ms": float(cpu.mean()),
    }


def power_delta_w(th: dict[str, float], mode: str, u_gpu: float, u_cpu: float) -> float:
    """대기 대비 전력 증가분(W). CPU 점유는 단일 스레드 기준(코어 1개)."""

    dpg = th["dp_gpu_full_w"] if mode == "maxn_super" else th["dp_gpu_full_15w"]
    cap = th["cap_maxn_w"] if mode == "maxn_super" else th["cap_15w_w"]
    return float(min(u_gpu * dpg + u_cpu * th["dp_cpu_core_w"], cap - th["p_idle_w"]))


@dataclass
class MCResult:
    cfg: str
    mode: str
    arch: str
    rows: list[dict[str, float]] = field(default_factory=list)

    def summary(self, period_ms: float) -> dict[str, Any]:
        keys = [k for k in self.rows[0] if not k.startswith("theta_")]
        out: dict[str, Any] = {"cfg": self.cfg, "mode": self.mode, "arch": self.arch, "n_draws": len(self.rows)}
        for k in keys:
            v = np.array([r[k] for r in self.rows])
            out[k] = {"median": float(np.median(v)), "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
        sp95 = np.array([r["service_p95_ms"] for r in self.rows])
        miss = np.array([r["service_miss_rate"] for r in self.rows])
        out["prob_E1_achieved"] = float(((sp95 <= period_ms) & (miss <= 0.01)).mean())
        out["prob_E2_achieved"] = float((np.array([r["curation_ratio"] for r in self.rows]) <= 0.05).mean())
        return out


def monte_carlo(cfg: EdgeConfig, mode: str, n_draws: int = 500, seed: int = 0, arch: str = "seq", fps: float = 15.0, n_frames: int = 900) -> MCResult:
    rng = np.random.default_rng(seed)
    thetas = sample_theta(rng, n_draws)
    res = MCResult(cfg.name, mode, arch)
    for s in range(n_draws):
        th = {k: float(v[s]) for k, v in thetas.items()}
        r = simulate_once(th, cfg, mode, rng, fps=fps, n_frames=n_frames, arch=arch)
        r["delta_p_w"] = power_delta_w(th, mode, r["u_gpu"], r["u_cpu"])
        r.update({f"theta_{k}": v for k, v in th.items()})
        res.rows.append(r)
    return res


def spearman_sensitivity(res: MCResult, target: str = "service_p95_ms") -> dict[str, float]:
    """매개변수와 목표 지표의 스피어만 순위 상관(가정 매개변수 중 무엇이 예측을 좌우하는지)."""

    y = np.array([r[target] for r in res.rows])
    ry = np.argsort(np.argsort(y))
    out = {}
    for k in PARAMS:
        x = np.array([r[f"theta_{k}"] for r in res.rows])
        if np.ptp(x) == 0:
            continue
        rx = np.argsort(np.argsort(x))
        out[k] = float(np.corrcoef(rx, ry)[0, 1])
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))

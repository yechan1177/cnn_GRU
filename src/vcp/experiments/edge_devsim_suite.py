from __future__ import annotations

"""문헌 기반 Jetson 시뮬레이터 실행·사전 예측·보정(docs/44).

단계
- backtest: 시뮬레이터의 지터·마감 모형을 클라우드 실영상 실행(같은 실행의 단계 통계)으로 되짚는다.
- predict: 보드 실측 조합(run_matrix.sh)·전력 모드 2개의 예측 분포 → summary/devsim_predictions.json
  추가: 카메라 fps 스윕(순차 vs 파이프라인), 실영상 시연 조합(20 fps, 디코딩 포함), 에너지 손익분기 비트레이트
- calibrate: 보드 결과(exp_200_edge/results)가 있으면 예측 90% 구간 포함률과 중앙값 오차를 계산 → summary/devsim_calibration.json

예측은 사전 등록 대상이다. 보드 결과가 들어오기 전에 커밋한다.
"""

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..edge import devsim as D
from ..edge.energy import LteParams, evaluate

logger = logging.getLogger(__name__)
ROOT = Path("experiments/exp_220_edge_devsim")
MODES = ("maxn_super", "15w")
N_DRAWS = 1000
SEED = 2026


def _write(name: str, obj: Any) -> Path:
    d = ROOT / "summary"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def stage_backtest() -> dict[str, Any]:
    meas = json.loads(Path("experiments/exp_200_edge/results/cloud_xeon4c_cpu_comma_stream.json").read_text(encoding="utf-8"))
    S = meas["stages"]
    split = {"preprocess": 1.456, "postprocess": 0.818}  # 같은 기계 comma 300프레임 분해
    th = {k: (p.lo + p.hi) / 2 for k, p in D.PARAMS.items()}
    th.update(cpu_slowdown=1.0, m_arch=1.0)
    cloud = dict(D.CLOUD_STAGE)
    for k, src in (("decode", "decode"), ("features", "features"), ("scorer_cpu", "scorer")):
        cloud[k] = (S[src]["mean_ms"], S[src]["p95_ms"])
    inf_m = S["detector"]["mean_ms"] - split["preprocess"] - split["postprocess"]
    inf_p95 = S["detector"]["p95_ms"] - split["preprocess"] - split["postprocess"]
    cfg = D.EdgeConfig("cloud_comma", "pt_fp32", width=640, height=480, scorer_dev="cpu", decode=True)
    out: dict[str, Any] = {"measured": {"mean_ms": S["total"]["mean_ms"], "p95_ms": S["total"]["p95_ms"], "miss_rate": meas["realtime_miss_rate"]}, "sim": {}}
    saved = (D.CLOUD_STAGE, D.stage_means)
    try:
        D.CLOUD_STAGE = cloud  # type: ignore[misc]

        def sm(a: dict[str, float], b: D.EdgeConfig, c: str) -> dict[str, tuple[float, float, str]]:
            st = saved[1](a, b, c)
            st["det_infer"] = (inf_m, D._cv_from_p95(inf_m, inf_p95), "gpu")
            return st

        D.stage_means = sm  # type: ignore[assignment]
        for label, sp in (("no_spike", 0.0), ("spike_mid", 0.005)):
            th["spike_p"] = sp
            rng = np.random.default_rng(SEED)
            rs = [D.simulate_once(th, cfg, "maxn_super", rng, fps=20.0, n_frames=meas["frames"]) for _ in range(5)]
            out["sim"][label] = {k: float(np.mean([r[k] for r in rs])) for k in ("service_mean_ms", "service_p95_ms", "service_miss_rate")}
    finally:
        D.CLOUD_STAGE, D.stage_means = saved  # type: ignore[misc,assignment]
    _write("devsim_backtest.json", out)
    return out


def _breakeven_bitrate(delta_p_w: float, uplink_mbps: float = 5.0, budget: float = 0.02, tail: int = 0) -> float:
    """장치 처리 전력 증가분이 업로드 절감 에너지와 같아지는 영상 비트레이트(Mbps). 이보다 높으면 장치 선별이 에너지 이득."""

    lo, hi = 0.01, 200.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        r = evaluate(mid, uplink_mbps, budget, tail, proc_delta_w=delta_p_w)
        if r["net_j_saved"] < 0:
            lo = mid
        else:
            hi = mid
    return hi


def stage_predict() -> dict[str, Any]:
    out: dict[str, Any] = {
        "note": "문헌 기반 예측. docs/42 E 판정에 쓰지 않는다. 보드 결과 전에 커밋(사전 예측).",
        "params": {k: asdict(p) for k, p in D.PARAMS.items()},
        "n_draws": N_DRAWS,
        "seed": SEED,
        "board_matrix": [],
        "sensitivity": {},
        "fps_sweep": [],
        "comma": [],
        "energy": [],
    }
    for cfg in D.BOARD_MATRIX:
        for mode in MODES:
            res = D.monte_carlo(cfg, mode, n_draws=N_DRAWS, seed=SEED)
            s = res.summary(1000.0 / 15.0)
            s["config"] = asdict(cfg)
            out["board_matrix"].append(s)
            if cfg.name in ("pt640_fp16", "trt640_fp16", "full_policy") and mode == "maxn_super":
                out["sensitivity"][cfg.name] = {"service_p95_ms": D.spearman_sensitivity(res), "curation_ratio": D.spearman_sensitivity(res, "curation_ratio")}
            if mode == "maxn_super":
                dps = np.array([r["delta_p_w"] for r in res.rows])
                be = [_breakeven_bitrate(float(x)) for x in np.percentile(dps, [5, 50, 95])]
                out["energy"].append({"cfg": cfg.name, "delta_p_w": [float(x) for x in np.percentile(dps, [5, 50, 95])], "breakeven_mbps_uplink5_tail0": be})
        logger.info("예측 %s 완료", cfg.name)
    # 카메라 fps 스윕: 순차(키트) vs 파이프라인(탐색 설계)
    for name in ("pt640_fp16", "trt640_fp16", "full_policy"):
        cfg = next(c for c in D.BOARD_MATRIX if c.name == name)
        for fps in (15, 30, 45, 60, 90):
            for arch in ("seq", "pipe"):
                res = D.monte_carlo(cfg, "maxn_super", n_draws=300, seed=SEED, arch=arch, fps=float(fps))
                dr = np.array([r["drop_rate"] for r in res.rows])
                e2e = np.array([r["e2e_p95_ms"] for r in res.rows])
                out["fps_sweep"].append({"cfg": name, "fps": fps, "arch": arch, "drop_rate_median": float(np.median(dr)), "drop_rate_p95": float(np.percentile(dr, 95)), "e2e_p95_median_ms": float(np.median(e2e)), "prob_drop_le_1pct": float((dr <= 0.01).mean())})
    # 실영상 시연 조합(20 fps, 640×480, 디코딩 포함)
    for det in ("pt_fp16", "trt_fp16"):
        for sdev in ("gpu", "cpu"):
            cfg = D.EdgeConfig(f"comma_{det}_scorer{sdev}", det, width=640, height=480, scorer_dev=sdev, decode=True)
            for mode in MODES:
                s = D.monte_carlo(cfg, mode, n_draws=N_DRAWS, seed=SEED, fps=20.0).summary(50.0)
                s["config"] = asdict(cfg)
                out["comma"].append(s)
    _write("devsim_predictions.json", out)
    _write_table(out)
    return out


def _fmt(d: dict[str, float], nd: int = 1) -> str:
    return f"{d['median']:.{nd}f} [{d['p05']:.{nd}f}, {d['p95']:.{nd}f}]"


def _write_table(out: dict[str, Any]) -> None:
    L = ["# 문헌 기반 시뮬레이터 사전 예측(docs/44)", "", "중앙값 [5%, 95%]. 15 fps, 합성 입력 1280×720, 순차 실행(키트와 같음).", ""]
    L += ["| 조합 | 모드 | 처리 p95(ms) | P(E1) | 선별 비율 | P(E2) | ΔP(W) [검증 필요] |", "|---|---|---|---|---|---|---|"]
    for s in out["board_matrix"]:
        L.append(f"| {s['cfg']} | {s['mode']} | {_fmt(s['service_p95_ms'])} | {s['prob_E1_achieved']:.2f} | {_fmt(s['curation_ratio'], 3)} | {s['prob_E2_achieved']:.2f} | {_fmt(s['delta_p_w'], 2)} |")
    L += ["", "## 실영상 시연 조합(20 fps, 640×480, 디코딩 포함)", "", "| 조합 | 모드 | 처리 p95(ms) | 주기 초과 비율 | P(p95 ≤ 50 ms·초과 ≤ 1%) |", "|---|---|---|---|---|"]
    for s in out["comma"]:
        L.append(f"| {s['cfg']} | {s['mode']} | {_fmt(s['service_p95_ms'])} | {_fmt(s['service_miss_rate'], 3)} | {s['prob_E1_achieved']:.2f} |")
    L += ["", "## fps 스윕(MAXN SUPER): 드롭률 중앙값 / P(드롭 ≤ 1%)", "", "| 조합 | fps | 순차 | 파이프라인 |", "|---|---|---|---|"]
    rows = {(r["cfg"], r["fps"], r["arch"]): r for r in out["fps_sweep"]}
    for (cfg, fps, arch), r in sorted(rows.items()):
        if arch != "seq":
            continue
        p = rows[(cfg, fps, "pipe")]
        L.append(f"| {cfg} | {fps} | {r['drop_rate_median']:.3f} / {r['prob_drop_le_1pct']:.2f} | {p['drop_rate_median']:.3f} / {p['prob_drop_le_1pct']:.2f} |")
    L += ["", "## 에너지 손익분기 영상 비트레이트(업링크 5 Mbps, 꼬리 없음, β = 0.02)", "", "| 조합 | ΔP(W) 5/50/95% | 손익분기 Mbps 5/50/95% |", "|---|---|---|"]
    for e in out["energy"]:
        L.append(f"| {e['cfg']} | {' / '.join(f'{x:.2f}' for x in e['delta_p_w'])} | {' / '.join(f'{x:.2f}' for x in e['breakeven_mbps_uplink5_tail0'])} |")
    d = ROOT / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / "devsim_predictions.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def stage_calibrate() -> dict[str, Any]:
    """보드 결과와 예측 비교: 처리 p95가 예측 90% 구간 안에 드는 비율(포함률)과 중앙값 상대 오차."""

    pred = json.loads((ROOT / "summary" / "devsim_predictions.json").read_text(encoding="utf-8"))
    rows = []
    for p in sorted(Path("experiments/exp_200_edge/results").glob("*.json")):
        if p.name.startswith("cloud_") or "comma" in p.name or "parity" in p.name:
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        tag = d.get("tag", p.stem)
        cfg = next((c.name for c in D.BOARD_MATRIX if tag.endswith(c.name)), None)
        mode = "15w" if "15W" in tag.upper() and "MAXN" not in tag.upper() else "maxn_super"
        s = next((x for x in pred["board_matrix"] if x["cfg"] == cfg and x["mode"] == mode), None)
        if cfg is None or s is None:
            continue
        m = d["stages"]["total"]["p95_ms"]
        q = s["service_p95_ms"]
        rows.append({"file": p.name, "cfg": cfg, "mode": mode, "measured_p95_ms": m, "pred_median": q["median"], "pred_90": [q["p05"], q["p95"]], "inside": bool(q["p05"] <= m <= q["p95"]), "rel_err": (q["median"] - m) / m})
    out: dict[str, Any] = {"rows": rows}
    if rows:
        out["coverage_90"] = float(np.mean([r["inside"] for r in rows]))
        out["mape"] = float(np.mean([abs(r["rel_err"]) for r in rows]))
        out["criterion"] = "docs/44: 포함률 ≥ 0.8이고 중앙값 MAPE ≤ 0.30이면 시뮬레이터 검증 통과"
        out["passed"] = bool(out["coverage_90"] >= 0.8 and out["mape"] <= 0.30)
    else:
        out["note"] = "보드 결과 없음(판정 불가)"
    _write("devsim_calibration.json", out)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="문헌 기반 Jetson 시뮬레이터(docs/44)")
    ap.add_argument("stage", choices=["backtest", "predict", "calibrate"])
    a = ap.parse_args()
    {"backtest": stage_backtest, "predict": stage_predict, "calibrate": stage_calibrate}[a.stage]()


if __name__ == "__main__":
    main()

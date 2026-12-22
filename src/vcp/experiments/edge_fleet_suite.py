from __future__ import annotations

"""엣지 트랙 클라우드 시뮬레이션(사전 등록 docs/42 2·3절): 다중 장치 분산 선별 F1~F4와 에너지 모델 M1.

단계
- coordsel(탐색, docs/43): 서버 몫 조정 할당(quota="coordinated")으로 같은 분석 → summary/fleet_selection_coordinated.json
- selection: 장치 수 N ∈ {1, 2, …, 128}에서 선별 수준 통계(정책 학습 없음) → summary/fleet_selection.json
- closed: v4 정책을 full·random_shared·care·care_fleet16·care_fleet64로 학습해 새 test5에서 폐루프 평가
  학습·평가는 v4 스위트의 작업 캐시(exp_130/runs)를 그대로 쓴다.
- energy: 감도 범위 전체의 바이트·업로드 에너지 → summary/energy_model.json(보드 E4가 있으면 처리 에너지 포함)
- report: F1~F4 판정 → summary/fleet_kpi.json, 표 tables/fleet_kpi.md
"""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .vla_curation_suite import HAZARD_IDS, _json_default
from .vla_v4_suite import V4Config, _pool, _worker_init, expert_reference, job_key, make_job, prepare, run_jobs, success_of

logger = logging.getLogger(__name__)

ROOT = Path("experiments/exp_210_edge_fleet")
SEL_DEVICES = (1, 2, 4, 8, 16, 32, 64, 128)
CLOSED_METHODS = ("full", "random_shared", "care", "care_fleet16", "care_fleet64")
SEEDS = (0, 1, 2, 3, 4)
BUDGET = 0.02
VARIANT = "all_p7"
EVAL = "test5"
NI_MARGIN = -0.05
N_BOOT = 10000


def _summary_dir() -> Path:
    d = ROOT / "summary"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(name: str, obj: Any) -> Path:
    p = _summary_dir() / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    return p


def stage_selection(cfg: V4Config, quota: str = "local") -> dict[str, Any]:
    from ..edge.fleet import fleet_select_mask, selection_summary

    _worker_init({k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()})
    P = _pool(cfg)
    pool, s = P["pool"], P["scores"]
    v3c = cfg.v3()
    ep, y = pool["ep"], pool["y"]
    valid = P["clip"] >= 0
    out: dict[str, Any] = {"quota": quota, "pool": {"n_frames": int(len(ep)), "n_episodes": int(len(np.unique(ep))), "n_clip_frames": int(valid.sum())}, "lam": float(v3c.lam), "reservoir": float(v3c.reservoir), "budget": BUDGET, "rows": []}
    for seed in SEEDS:
        base = 1000 + seed
        central, _ = fleet_select_mask(s["event_score"], BUDGET, ep, cfg.clip_len, 1, base, float(v3c.reservoir), entropy=s["entropy"], lam=float(v3c.lam))
        for method in ("care", "random"):
            for n_dev in SEL_DEVICES:
                score = s["event_score"] if method == "care" else None
                m, info = fleet_select_mask(score, BUDGET, ep, cfg.clip_len, n_dev, base, float(v3c.reservoir), entropy=s["entropy"] if score is not None else None, lam=float(v3c.lam) if score is not None else 0.0, quota=quota)
                row = {"seed": seed, "method": method, "n_devices": n_dev, "k_total": info["k_total"], "r_total": info["r_total"], "eff_reservoir": info["r_total"] / max(1, info["k_total"]), "max_peak_kept": max([p for p in info["peak_kept_dev"] if p is not None], default=None), "max_k_dev": max(info["k_dev"])}
                row |= selection_summary(m, y, ep, HAZARD_IDS, ref_mask=central)
                out["rows"].append(row)
        logger.info("선별 분석 시드 %d 완료", seed)
    # local은 사전 등록(docs/42) 판정용, coordinated는 탐색(docs/43)
    _write("fleet_selection.json" if quota == "local" else f"fleet_selection_{quota}.json", out)
    return out


def closed_jobs(cfg: V4Config) -> list[dict[str, Any]]:
    return [make_job(cfg, VARIANT, m, BUDGET if m != "full" else 1.0, seed, EVAL) for m in CLOSED_METHODS for seed in SEEDS]


def stage_closed(cfg: V4Config) -> list[dict[str, Any]]:
    expert_reference(cfg, EVAL)
    return run_jobs(cfg, closed_jobs(cfg))


def stage_energy() -> dict[str, Any]:
    from ..edge.energy import grid

    delta = _board_power_delta()
    res = grid(proc_delta_w=delta["delta_w"] if delta else None)
    res["board_power"] = delta
    _write("energy_model.json", res)
    return res


def _board_power_delta() -> dict[str, Any] | None:
    """보드 실측(exp_200 결과)에서 주 조합의 입력 전력 증가분(W)을 읽는다. 없으면 None(docs/42 E4)."""

    res_dir = Path("experiments/exp_200_edge/results")
    cands = []
    for p in sorted(res_dir.glob("*.json")):
        if p.name.startswith("cloud_"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        pw, idle = d.get("power") or {}, d.get("power_idle") or {}
        key = next((k for k in ("p_VDD_IN", "p_VIN_SYS_5V0", "p_POM_5V_IN") if k in pw and k in idle), None)
        if key is None:
            continue
        cands.append({"file": p.name, "rail": key, "active_w": pw[key]["mean"] / 1000.0, "idle_w": idle[key]["mean"] / 1000.0})
    if not cands:
        return None
    pick = next((c for c in cands if "trt640_fp16" in c["file"]), None) or next((c for c in cands if "pt640_fp16" in c["file"]), cands[0])
    pick["delta_w"] = pick["active_w"] - pick["idle_w"]
    return pick


def _boot_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def stage_report(cfg: V4Config) -> dict[str, Any]:
    out: dict[str, Any] = {"prereg": "docs/42", "eval": EVAL, "variant": VARIANT, "budget": BUDGET, "seeds": list(SEEDS)}
    # 폐루프(F1·F2)
    paths = [cfg.runs / f"{job_key(j)}.json" for j in closed_jobs(cfg)]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths] if all(p.exists() for p in paths) else None
    if runs is not None:
        succ: dict[str, dict[int, float]] = {}
        for r in runs:
            succ.setdefault(r["job"]["method"], {})[int(r["job"]["seed"])] = success_of(cfg, r)
        out["success"] = {m: {"mean": float(np.mean(list(v.values()))), "per_seed": v} for m, v in succ.items()}
        ex = expert_reference(cfg, EVAL)
        from .vla_v3_report import episode_success

        out["expert_success"] = float(episode_success(ex["episodes"], ex).mean())
        rng = np.random.default_rng(2026)
        for name, m in (("F1", "care_fleet64"), ("F2", "care_fleet16")):
            diff = np.array([succ[m][s] - succ["care"][s] for s in SEEDS])
            lo, hi = _boot_ci(diff, rng)
            out[name] = {"method": m, "diff_mean": float(diff.mean()), "ci95": [lo, hi], "margin": NI_MARGIN, "achieved": bool(lo >= NI_MARGIN)}
        full = out["success"]["full"]["mean"]
        out["ratio_vs_full"] = {m: (v["mean"] / full if full > 0 else float("nan")) for m, v in out["success"].items()}
    else:
        out["F1"] = out["F2"] = {"achieved": None, "note": "폐루프 결과 없음(판정 불가)"}
    # 선별 수준(F3·F4)
    sel_p = _summary_dir() / "fleet_selection.json"
    if sel_p.exists():
        sel = json.loads(sel_p.read_text(encoding="utf-8"))
        rows = sel["rows"]
        n_frames = sel["pool"]["n_frames"]
        L = cfg.clip_len
        k_central = max(1, int(round(BUDGET * n_frames / L)))

        def mean_of(method: str, n: int, key: str) -> float:
            return float(np.mean([r[key] for r in rows if r["method"] == method and r["n_devices"] == n]))

        rand_central = mean_of("random", 1, "hazard_share")
        f3 = {n: mean_of("care", n, "hazard_share") / rand_central for n in SEL_DEVICES if n <= 64}
        out["F3"] = {"hazard_share_ratio_vs_random_central": f3, "threshold": 1.5, "achieved": bool(all(v >= 1.5 for v in f3.values()))}
        f4_ok = True
        f4: dict[int, Any] = {}
        for n in SEL_DEVICES:
            ks = [r["k_total"] for r in rows if r["method"] == "care" and r["n_devices"] == n]
            fr = [r["frame_ratio"] for r in rows if r["method"] == "care" and r["n_devices"] == n]
            tol = (n / 2) * L / n_frames
            ok = all(abs(k - k_central) <= n / 2 for k in ks) and all(abs(f - BUDGET) <= tol + 1e-12 for f in fr)
            f4[n] = {"k_total": sorted(set(ks)), "k_central": k_central, "frame_ratio": float(np.mean(fr)), "ok": ok}
            f4_ok &= ok
        out["F4"] = {"per_n": f4, "achieved": bool(f4_ok)}
        out["selection_table"] = {
            m: {n: {k: mean_of(m, n, k) for k in ("hazard_share", "hazard_episode_coverage", "jaccard_vs_central", "eff_reservoir", "frame_ratio")} for n in SEL_DEVICES}
            for m in ("care", "random")
        }
    _write("fleet_kpi.json", out)
    _write_table(out)
    return out


def _fmt(x: Any, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _write_table(out: dict[str, Any]) -> None:
    lines = ["# 다중 장치 분산 선별 결과(사전 등록 docs/42)", ""]
    if "success" in out:
        lines += ["| 방법 | 성공률 평균 | 전체 대비 |", "|---|---|---|"]
        for m in CLOSED_METHODS:
            if m in out["success"]:
                lines.append(f"| {m} | {_fmt(out['success'][m]['mean'])} | {_fmt(out['ratio_vs_full'][m])} |")
        lines.append("")
    for f in ("F1", "F2"):
        v = out.get(f, {})
        if "ci95" in v:
            lines.append(f"- {f}({v['method']} − care): 평균 {v['diff_mean']:+.3f}, 95% CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}], 한계 {v['margin']} → {'달성' if v['achieved'] else '미달'}")
        else:
            lines.append(f"- {f}: 판정 불가(폐루프 결과 없음)")
    if "selection_table" in out:
        lines += ["", "| 장치 수 N | CARE 위험 비율 | 무작위 위험 비율 | 위험 에피소드 포함률 | 중앙 대비 Jaccard | 유효 ρ |", "|---|---|---|---|---|---|"]
        for n in SEL_DEVICES:
            c, r = out["selection_table"]["care"][n], out["selection_table"]["random"][n]
            lines.append(f"| {n} | {_fmt(c['hazard_share'])} | {_fmt(r['hazard_share'])} | {_fmt(c['hazard_episode_coverage'])} | {_fmt(c['jaccard_vs_central'])} | {_fmt(c['eff_reservoir'])} |")
        lines.append("")
        lines.append(f"- F3(위험 비율 ≥ 중앙 무작위 × 1.5, N ≤ 64): {'달성' if out['F3']['achieved'] else '미달'}")
        lines.append(f"- F4(업로드 예산 준수): {'달성' if out['F4']['achieved'] else '미달'}")
    d = ROOT / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / "fleet_kpi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="엣지 다중 장치 시뮬레이션·에너지 모델(docs/42)")
    ap.add_argument("stage", choices=["selection", "coordsel", "closed", "energy", "report"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = V4Config(workers=a.workers)
    if a.stage in ("selection", "coordsel", "closed"):
        prepare(cfg)
    if a.stage == "selection":
        stage_selection(cfg)
    elif a.stage == "coordsel":
        stage_selection(cfg, quota="coordinated")
    elif a.stage == "closed":
        stage_closed(cfg)
    elif a.stage == "energy":
        stage_energy()
    else:
        stage_report(cfg)


if __name__ == "__main__":
    main()

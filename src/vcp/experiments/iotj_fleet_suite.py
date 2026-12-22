from __future__ import annotations

"""IoT-J 확장 실험(사전 등록 docs/46): 길이 상한만 아는 장치, 불균등 장치, 서버 몫 조정의 폐루프 확인.

단계
- selection: 불균등 장치 배정(로그정규 σ = 1)에서 몫 할당 4종(local, coordinated, two_phase, coordinated+webster)의
  선별 수준 통계와, 2단계 프로토콜 = 오라클 조정 할당 비트 일치 여부, 보관 상한 대비 메모리를 잰다.
  길이 상한 여유(slack) 0, 0.5, 1, 3도 함께 잰다 → summary/iotj_selection.json
- closed: v4 정책을 full·random_shared·care·care_fleet128·care_fleet128c·care_fleet128h로 학습해 새 test6에서
  폐루프 평가한다. 학습·평가는 v4 스위트의 작업 캐시(exp_130/runs)를 쓴다.
- report: H1~H5 판정 → summary/iotj_kpi.json, 표 tables/iotj_kpi.md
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

ROOT = Path("experiments/exp_230_iotj_fleet")
SEL_DEVICES = (1, 2, 4, 8, 16, 32, 64, 128)
SEL_CONFIGS = (  # (이름, quota, apportion)
    ("local", "local", "hamilton"),
    ("coordinated", "coordinated", "hamilton"),
    ("two_phase", "two_phase", "hamilton"),
    ("coordinated_webster", "coordinated", "webster"),
)
SLACKS = (0.0, 0.5, 1.0, 3.0)
SLACK_DEVICES = (16, 128)
CLOSED_METHODS = ("full", "random_shared", "care", "care_fleet128", "care_fleet128c", "care_fleet128h")
SEEDS = (0, 1, 2, 3, 4)
BUDGET = 0.02
VARIANT = "all_p7"
EVAL = "test6"
ASSIGN = "hetero"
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


def _mem(info: dict[str, Any]) -> dict[str, Any]:
    """보관 메모리: 오라클(실제 K_d + R_d)과 2단계 상한(K̄_d + R̄_d)의 장치 합, 실제 최대 보관 클립."""

    out: dict[str, Any] = {"mem_oracle": int(sum(info["k_dev"]) + sum(info["r_dev"]))}
    if info.get("k_cap_dev") is not None:
        out["mem_bound"] = int(sum(info["k_cap_dev"]) + sum(info["r_cap_dev"]))
    peaks = [p for p in info.get("peak_kept_dev", []) if p is not None]
    out["max_peak_kept"] = max(peaks, default=None)
    return out


def stage_selection(cfg: V4Config) -> dict[str, Any]:
    from ..edge.fleet import fleet_select_mask, selection_summary

    _worker_init({k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()})
    P = _pool(cfg)
    pool, s = P["pool"], P["scores"]
    v3c = cfg.v3()
    ep, y = pool["ep"], pool["y"]
    rho, lam = float(v3c.reservoir), float(v3c.lam)
    n = len(ep)
    k_glob = max(1, int(round(BUDGET * n / cfg.clip_len)))
    out: dict[str, Any] = {"prereg": "docs/46", "assign": ASSIGN, "pool": {"n_frames": int(n), "n_episodes": int(len(np.unique(ep)))}, "lam": lam, "reservoir": rho, "budget": BUDGET, "k_glob": k_glob, "r_glob": int(round(rho * k_glob)), "rows": [], "slack_rows": []}
    for seed in SEEDS:
        base = 1000 + seed
        central, _ = fleet_select_mask(s["event_score"], BUDGET, ep, cfg.clip_len, 1, base, rho, entropy=s["entropy"], lam=lam)
        for method in ("care", "random"):
            score = s["event_score"] if method == "care" else None
            kw = {"entropy": s["entropy"] if score is not None else None, "lam": lam if score is not None else 0.0, "assign": ASSIGN}
            for n_dev in SEL_DEVICES:
                masks: dict[str, np.ndarray] = {}
                for name, quota, app in SEL_CONFIGS:
                    m, info = fleet_select_mask(score, BUDGET, ep, cfg.clip_len, n_dev, base, rho, quota=quota, apportion_method=app, length_slack=1.0, **kw)
                    masks[name] = m
                    row = {"seed": seed, "method": method, "n_devices": n_dev, "config": name, "k_total": info["k_total"], "r_total": info["r_total"], "eff_reservoir": info["r_total"] / max(1, info["k_total"]), "max_k_dev": max(info["k_dev"]), "caps_binding": info.get("caps_binding")}
                    if n_dev > 1:
                        nf = np.asarray(info["n_frames_dev"])
                        row["dev_frames_cv"] = float(nf.std() / nf.mean())
                        row["n_empty_dev"] = int((nf == 0).sum())
                        row |= _mem(info)
                    row |= selection_summary(m, y, ep, HAZARD_IDS, ref_mask=central)
                    out["rows"].append(row)
                for row in out["rows"][-len(SEL_CONFIGS):]:
                    if row["config"] == "two_phase":
                        row["equal_to_oracle"] = bool(np.array_equal(masks["two_phase"], masks["coordinated"]))
        # 길이 상한 여유(slack)에 따른 메모리와 일치 여부(CARE만)
        for n_dev in SLACK_DEVICES:
            m_o, i_o = fleet_select_mask(s["event_score"], BUDGET, ep, cfg.clip_len, n_dev, base, rho, entropy=s["entropy"], lam=lam, quota="coordinated", assign=ASSIGN)
            for slack in SLACKS:
                m_t, i_t = fleet_select_mask(s["event_score"], BUDGET, ep, cfg.clip_len, n_dev, base, rho, entropy=s["entropy"], lam=lam, quota="two_phase", assign=ASSIGN, length_slack=slack)
                out["slack_rows"].append({"seed": seed, "n_devices": n_dev, "slack": slack, "equal_to_oracle": bool(np.array_equal(m_t, m_o)), "caps_binding": i_t["caps_binding"], **_mem(i_t)})
        logger.info("선별 분석 시드 %d 완료", seed)
    _write("iotj_selection.json", out)
    return out


def closed_jobs(cfg: V4Config) -> list[dict[str, Any]]:
    return [make_job(cfg, VARIANT, m, BUDGET if m != "full" else 1.0, seed, EVAL) for m in CLOSED_METHODS for seed in SEEDS]


def stage_closed(cfg: V4Config) -> list[dict[str, Any]]:
    expert_reference(cfg, EVAL)
    return run_jobs(cfg, closed_jobs(cfg))


def _boot_ci(diff: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def stage_report(cfg: V4Config) -> dict[str, Any]:
    out: dict[str, Any] = {"prereg": "docs/46", "eval": EVAL, "variant": VARIANT, "budget": BUDGET, "seeds": list(SEEDS)}
    paths = [cfg.runs / f"{job_key(j)}.json" for j in closed_jobs(cfg)]
    if all(p.exists() for p in paths):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        succ: dict[str, dict[int, float]] = {}
        for r in runs:
            succ.setdefault(r["job"]["method"], {})[int(r["job"]["seed"])] = success_of(cfg, r)
        out["success"] = {m: {"mean": float(np.mean(list(v.values()))), "per_seed": v} for m, v in succ.items()}
        ex = expert_reference(cfg, EVAL)
        from .vla_v3_report import episode_success

        out["expert_success"] = float(episode_success(ex["episodes"], ex).mean())
        rng = np.random.default_rng(2026)
        for name, a, b, kind in (("H1", "care_fleet128h", "care", "ni"), ("H2", "care_fleet128c", "care", "ni"), ("H3", "care_fleet128c", "care_fleet128", "sup")):
            diff = np.array([succ[a][s] - succ[b][s] for s in SEEDS])
            lo, hi = _boot_ci(diff, rng)
            ok = lo >= NI_MARGIN if kind == "ni" else lo > 0
            out[name] = {"a": a, "b": b, "kind": "비열등(하한 ≥ −0.05)" if kind == "ni" else "우월(하한 > 0)", "diff_mean": float(diff.mean()), "per_seed": diff.tolist(), "ci95": [lo, hi], "achieved": bool(ok)}
        full = out["success"]["full"]["mean"]
        out["ratio_vs_full"] = {m: (v["mean"] / full if full > 0 else float("nan")) for m, v in out["success"].items()}
    else:
        for h in ("H1", "H2", "H3"):
            out[h] = {"achieved": None, "note": "폐루프 결과 없음(판정 불가)"}
    sel_p = _summary_dir() / "iotj_selection.json"
    if sel_p.exists():
        sel = json.loads(sel_p.read_text(encoding="utf-8"))
        rows = sel["rows"]

        def mean_of(method: str, conf: str, n_dev: int, key: str) -> float:
            v = [r[key] for r in rows if r["method"] == method and r["config"] == conf and r["n_devices"] == n_dev and r.get(key) is not None]
            return float(np.mean(v)) if v else float("nan")

        tp = [r for r in rows if r["config"] == "two_phase" and r["n_devices"] > 1]
        eq = all(r["equal_to_oracle"] for r in tp)
        nobind = all(not r["caps_binding"] for r in tp)
        kexact = all(r["k_total"] == sel["k_glob"] for r in rows if r["config"] in ("coordinated", "two_phase", "coordinated_webster"))
        rexact = all(r["r_total"] == sel["r_glob"] for r in rows if r["config"] in ("coordinated", "two_phase", "coordinated_webster") and r["method"] == "care")
        out["H4"] = {"equal_to_oracle_all": eq, "caps_never_binding": nobind, "k_exact": kexact, "r_exact_care": rexact, "n_cases": len(tp), "achieved": bool(eq and nobind and kexact and rexact)}
        rand_central = mean_of("random", "local", 1, "hazard_share")
        h5 = {n: mean_of("care", "two_phase", n, "hazard_share") / rand_central for n in SEL_DEVICES}
        out["H5"] = {"hazard_share_ratio_vs_random_central": h5, "threshold": 1.5, "achieved": bool(all(v >= 1.5 for v in h5.values()))}
        out["selection_table"] = {
            conf: {m: {n: {k: mean_of(m, conf, n, k) for k in ("hazard_share", "hazard_episode_coverage", "eff_reservoir", "frame_ratio", "k_total", "dev_frames_cv", "n_empty_dev", "mem_oracle", "mem_bound", "max_peak_kept")} for n in SEL_DEVICES} for m in ("care", "random")}
            for conf, _, _ in SEL_CONFIGS
        }
        sr = sel["slack_rows"]
        out["slack"] = {
            f"{n}_{sl}": {
                "equal_to_oracle_all": all(r["equal_to_oracle"] for r in sr if r["n_devices"] == n and r["slack"] == sl),
                "mem_bound_over_oracle": float(np.mean([r["mem_bound"] / r["mem_oracle"] for r in sr if r["n_devices"] == n and r["slack"] == sl])),
            }
            for n in SLACK_DEVICES
            for sl in SLACKS
        }
    _write("iotj_kpi.json", out)
    _write_table(out)
    return out


def _fmt(x: Any, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _write_table(out: dict[str, Any]) -> None:
    lines = ["# IoT-J 확장 실험 결과(사전 등록 docs/46)", ""]
    if "success" in out:
        lines += ["| 방법 | 성공률 평균 | 전체 대비 |", "|---|---|---|"]
        for m in CLOSED_METHODS:
            if m in out["success"]:
                lines.append(f"| {m} | {_fmt(out['success'][m]['mean'])} | {_fmt(out['ratio_vs_full'][m])} |")
        lines.append("")
    for h in ("H1", "H2", "H3"):
        v = out.get(h, {})
        if "ci95" in v:
            lines.append(f"- {h}({v['a']} − {v['b']}, {v['kind']}): 평균 {v['diff_mean']:+.3f}, 95% CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] → {'달성' if v['achieved'] else '미달'}")
        else:
            lines.append(f"- {h}: 판정 불가(폐루프 결과 없음)")
    if "selection_table" in out:
        lines += ["", "불균등 장치(로그정규 σ = 1) 선별 수준, 시드 5개 평균. 칸: CARE 위험 비율 / 유효 ρ", "", "| 장치 수 N | 로컬 | 조정(Hamilton) | 2단계 | 조정(Webster) | 무작위(조정) | 장치 프레임 CV |", "|---|---|---|---|---|---|---|"]
        t = out["selection_table"]
        for n in SEL_DEVICES:
            cells = [f"{_fmt(t[c]['care'][n]['hazard_share'])} / {_fmt(t[c]['care'][n]['eff_reservoir'], 2)}" for c in ("local", "coordinated", "two_phase", "coordinated_webster")]
            lines.append(f"| {n} | " + " | ".join(cells) + f" | {_fmt(t['coordinated']['random'][n]['hazard_share'])} | {_fmt(t['coordinated']['care'][n]['dev_frames_cv'], 2)} |")
        lines.append("")
        h4 = out["H4"]
        lines.append(f"- H4(2단계 = 오라클 조정 할당, ΣK = K, ΣR = R, 상한 비구속): {'달성' if h4['achieved'] else '미달'} ({h4['n_cases']}개 경우)")
        lines.append(f"- H5(2단계 위험 비율 ≥ 중앙 무작위 × 1.5, 모든 N): {'달성' if out['H5']['achieved'] else '미달'}")
        lines += ["", "| 장치 수 N | 상한 여유 | 오라클 일치 | 보관 상한 / 오라클 보관 |", "|---|---|---|---|"]
        for key, v in out["slack"].items():
            n, sl = key.split("_")
            lines.append(f"| {n} | {sl} | {'예' if v['equal_to_oracle_all'] else '아니오'} | {_fmt(v['mem_bound_over_oracle'], 2)} |")
    d = ROOT / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / "iotj_kpi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="IoT-J 확장 실험(docs/46)")
    ap.add_argument("stage", choices=["selection", "closed", "report"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = V4Config(workers=a.workers)
    if a.stage in ("selection", "closed"):
        prepare(cfg)
    if a.stage == "selection":
        stage_selection(cfg)
    elif a.stage == "closed":
        stage_closed(cfg)
    else:
        stage_report(cfg)


if __name__ == "__main__":
    main()

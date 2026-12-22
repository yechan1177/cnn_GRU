from __future__ import annotations

"""무작위 대비 우월성 실험(사전 등록 docs/50).

docs/48·49의 비열등 한계(−0.05)는 무작위 선별과 중앙 CARE의 차이(약 0.03)보다 넓다.
그래서 비열등만으로는 분산 선별이 선별 이득을 지켰다고 말할 수 없다. 무작위 기준선을 시드 0~9로 채워 직접 비교한다.
시드 0~4의 무작위와 시드 0~9의 나머지 방법은 v4 작업 캐시(exp_130/runs)를 그대로 쓴다.

단계
- closed: test6·test5의 random_shared를 시드 5~9로 학습·평가(작업 10개)
- report: S0(주)·G0(전제)·S1~S4(보조) 판정 → summary/random_sup_kpi.json, tables/random_sup_kpi.md
"""

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .seed_ext_suite import ALL_SEEDS, BUDGET, NEW_SEEDS, VARIANT, boot_ci, t_ci
from .vla_curation_suite import _json_default
from .vla_v4_suite import V4Config, expert_reference, job_key, make_job, prepare, run_jobs, success_of

logger = logging.getLogger(__name__)

ROOT = Path("experiments/exp_250_random_sup")
RANDOM = "random_shared"
CENTRAL = "care"
EVALS = ("test6", "test5")
ALPHA = 0.05
# (이름, 방법, 평가 세트)
SECONDARY = (
    ("S1", "care_fleet128h", "test6"),
    ("S2", "care_fleet128c", "test6"),
    ("S3", "care_fleet64", "test5"),
    ("S4", "care_fleet16", "test5"),
)

Success = dict[tuple[str, str], np.ndarray]


def sup_jobs(cfg: V4Config, seeds: tuple[int, ...] = NEW_SEEDS) -> list[dict[str, Any]]:
    """새로 돌릴 작업: 평가 세트 두 개의 무작위 기준선 × 시드 5~9."""

    return [make_job(cfg, VARIANT, RANDOM, BUDGET, s, ev) for ev in EVALS for s in seeds]


def t_pvalue(diff: np.ndarray, n_grid: int = 20001) -> float:
    """짝 차이 평균 = 0의 양측 t 검정 p값. scipy 없이 t 밀도를 심프슨 적분한다."""

    n = len(diff)
    sd = float(diff.std(ddof=1))
    if sd == 0.0:
        return 1.0 if float(diff.mean()) == 0.0 else 0.0
    t = abs(float(diff.mean())) / (sd / math.sqrt(n))
    df = n - 1
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    x = np.linspace(0.0, t, n_grid)
    y = c * (1.0 + x**2 / df) ** (-(df + 1) / 2)
    area = (t / (n_grid - 1)) / 3.0 * float(y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())
    return float(min(1.0, max(0.0, 1.0 - 2.0 * area)))


def holm(pvalues: list[float]) -> list[float]:
    """Holm 보정 p값(입력 순서 유지)."""

    m = len(pvalues)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvalues[j])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def describe(diff: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """짝 차이 요약: 평균, 두 95% 구간, t 검정 p, 시드 묶음별 평균."""

    return {
        "diff_mean": float(diff.mean()),
        "per_seed": diff.tolist(),
        "boot_ci95": list(boot_ci(diff, rng)),
        "t_ci95": list(t_ci(diff)),
        "t_p": t_pvalue(diff),
        "n_positive": int((diff > 1e-12).sum()),
        "mean_seeds_0_4": float(diff[:5].mean()),
        "mean_seeds_5_9": float(diff[5:].mean()),
    }


def lower_above_zero(res: dict[str, Any]) -> bool:
    """부트스트랩과 t 구간의 하한이 모두 0보다 큰가."""

    return bool(min(res["boot_ci95"][0], res["t_ci95"][0]) > 0.0)


def evaluate(succ: Success) -> dict[str, Any]:
    """docs/50 판정. succ[(방법, 평가 세트)] = 시드 0~9 성공률."""

    rng = np.random.default_rng(2026)
    fleet = np.mean([succ[(m, ev)] for _, m, ev in SECONDARY], axis=0)
    # 두 평가 세트에 방법이 두 개씩이라 네 방법 평균의 짝은 두 세트 무작위의 평균이다.
    rand = np.mean([succ[(RANDOM, ev)] for ev in EVALS], axis=0)
    central = np.mean([succ[(CENTRAL, ev)] for ev in EVALS], axis=0)

    out: dict[str, Any] = {}
    out["S0"] = describe(fleet - rand, rng)
    out["S0"]["achieved"] = lower_above_zero(out["S0"])
    out["G0"] = describe(central - rand, rng)
    out["G0"]["achieved"] = lower_above_zero(out["G0"])

    for name, m, ev in SECONDARY:
        out[name] = describe(succ[(m, ev)] - succ[(RANDOM, ev)], rng)
        out[name].update({"method": m, "eval": ev})
    for (name, _, _), p in zip(SECONDARY, holm([out[n]["t_p"] for n, _, _ in SECONDARY])):
        out[name]["holm_p"] = p
        out[name]["achieved"] = bool(out["S0"]["achieved"] and p < ALPHA and lower_above_zero(out[name]))

    # 보고만 하는 값: 무작위 대비 이득의 절반 이상을 지켰는가.
    half = describe(fleet - 0.5 * (central + rand), rng)
    gain = float((central - rand).mean())
    half["retention"] = float((fleet - rand).mean()) / gain if gain != 0.0 else None
    out["retention_half"] = half
    return out


def load_success(cfg: V4Config) -> tuple[Success, list[str]]:
    """작업 캐시에서 필요한 성공률을 읽는다. 없는 파일은 이름을 모아 돌려준다."""

    need = [(RANDOM, ev) for ev in EVALS] + [(CENTRAL, ev) for ev in EVALS] + [(m, ev) for _, m, ev in SECONDARY]
    succ: Success = {}
    missing: list[str] = []
    for m, ev in need:
        vals: list[float] = []
        for s in ALL_SEEDS:
            p = cfg.runs / f"{job_key(make_job(cfg, VARIANT, m, BUDGET, s, ev))}.json"
            if p.exists():
                vals.append(success_of(cfg, json.loads(p.read_text(encoding="utf-8"))))
            else:
                missing.append(p.name)
        succ[(m, ev)] = np.array(vals)
    return succ, missing


def stage_closed(cfg: V4Config) -> list[dict[str, Any]]:
    for ev in EVALS:
        expert_reference(cfg, ev)
    return run_jobs(cfg, sup_jobs(cfg))


def stage_report(cfg: V4Config) -> dict[str, Any]:
    succ, missing = load_success(cfg)
    if missing:
        raise FileNotFoundError(f"결과 {len(missing)}개가 없어 판정하지 않는다: {missing[:3]}")
    out: dict[str, Any] = {"prereg": "docs/50", "variant": VARIANT, "budget": BUDGET, "seeds": list(ALL_SEEDS)}
    out.update(evaluate(succ))
    out["success"] = {f"{ev}/{m}": v.tolist() for (m, ev), v in succ.items()}
    d = ROOT / "summary"
    d.mkdir(parents=True, exist_ok=True)
    (d / "random_sup_kpi.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    _write_table(out)
    return out


def _write_table(out: dict[str, Any]) -> None:
    label = {"S0": "S0(주) 분산 선별 네 설정 평균 − 무작위", "G0": "G0(전제) 중앙 CARE − 무작위"}
    label.update({n: f"{n} {m} − 무작위({ev})" for n, m, ev in SECONDARY})
    lines = ["# 무작위 대비 우월성(사전 등록 docs/50)", "", "시드 0~9. 판정: 부트스트랩·t 구간 하한 모두 > 0, S1~S4는 S0 달성과 Holm p < 0.05도 필요", ""]
    lines += ["| 비교 | 평균 | 부트스트랩 95% CI | t 95% CI | t p | Holm p | 양수 시드 | 시드 0~4 | 시드 5~9 | 판정 |", "|---|---|---|---|---|---|---|---|---|---|"]

    def row(name: str, v: dict[str, Any], verdict: str) -> str:
        bl, bh = v["boot_ci95"]
        tl, th = v["t_ci95"]
        hp = f"{v['holm_p']:.3f}" if "holm_p" in v else "—"
        return (
            f"| {name} | {v['diff_mean']:+.3f} | [{bl:+.3f}, {bh:+.3f}] | [{tl:+.3f}, {th:+.3f}] | {v['t_p']:.4f} | {hp} | "
            f"{v['n_positive']}/10 | {v['mean_seeds_0_4']:+.3f} | {v['mean_seeds_5_9']:+.3f} | {verdict} |"
        )

    for k, lab in label.items():
        lines.append(row(lab, out[k], "달성" if out[k]["achieved"] else "미달"))
    h = out["retention_half"]
    lines.append(row("보고만: 분산 선별 − (중앙+무작위)/2", h, "—"))
    ret = "계산 불가" if h["retention"] is None else f"{h['retention']:.2f}"
    lines += ["", f"무작위 대비 이득의 유지 비율(점 추정): {ret}", "", "## 시드별 성공률", ""]
    lines += ["| 평가/방법 | " + " | ".join(str(s) for s in ALL_SEEDS) + " | 평균 |", "|---|" + "---|" * (len(ALL_SEEDS) + 1)]
    for k, v in out["success"].items():
        lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {float(np.mean(v)):.3f} |")
    d = ROOT / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / "random_sup_kpi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="무작위 대비 우월성 실험(docs/50)")
    ap.add_argument("stage", choices=["closed", "report"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = V4Config(workers=a.workers)
    if a.stage == "closed":
        prepare(cfg)
        stage_closed(cfg)
    else:
        stage_report(cfg)


if __name__ == "__main__":
    main()

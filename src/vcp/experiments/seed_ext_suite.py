from __future__ import annotations

"""비열등 판정 시드 확장(사전 등록 docs/48).

docs/42(test5)와 docs/46(test6)의 비열등 비교 네 개를 학습 시드 0~9로 다시 판정한다.
시드 0~4는 v4 작업 캐시(exp_130/runs)를 그대로 쓰고, 시드 5~9만 새로 학습·평가한다.

단계
- closed: test6(care, care_fleet128h, care_fleet128c)와 test5(care, care_fleet16, care_fleet64)를 시드 5~9로 학습·평가
- report: X1~X4 판정(부트스트랩과 t 구간의 하한이 모두 −0.05 이상이면 달성) → summary/seed_ext_kpi.json, tables/seed_ext_kpi.md
"""

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from .vla_curation_suite import _json_default
from .vla_v4_suite import V4Config, expert_reference, job_key, make_job, prepare, run_jobs, success_of

logger = logging.getLogger(__name__)

ROOT = Path("experiments/exp_240_seed_ext")
ALL_SEEDS = tuple(range(10))
NEW_SEEDS = (5, 6, 7, 8, 9)
BUDGET = 0.02
VARIANT = "all_p7"
NI_MARGIN = -0.05
N_BOOT = 10000
# t(0.975, df): scipy 없이 쓰려고 표로 둔다(df = 4, 9).
T975 = {4: 2.7764451052, 9: 2.2621571628}
# (이름, 방법, 기준, 평가 세트, 원래 사전 등록)
COMPARISONS = (
    ("X1", "care_fleet128h", "care", "test6", "docs/46 H1"),
    ("X2", "care_fleet128c", "care", "test6", "docs/46 H2"),
    ("X3", "care_fleet64", "care", "test5", "docs/42 F1"),
    ("X4", "care_fleet16", "care", "test5", "docs/42 F2"),
)


def ext_jobs(cfg: V4Config, seeds: tuple[int, ...] = NEW_SEEDS) -> list[dict[str, Any]]:
    """확장 대상 작업 목록. 평가 세트별로 (기준, 방법들) × 시드."""

    jobs: list[dict[str, Any]] = []
    for ev in ("test6", "test5"):
        methods = sorted({c[2] for c in COMPARISONS if c[3] == ev} | {c[1] for c in COMPARISONS if c[3] == ev})
        jobs += [make_job(cfg, VARIANT, m, BUDGET, s, ev) for m in methods for s in seeds]
    return jobs


def boot_ci(diff: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> tuple[float, float]:
    """시드 단위 재표집 부트스트랩 95% 백분위 구간."""

    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def t_ci(diff: np.ndarray) -> tuple[float, float]:
    """짝 차이 평균의 t 95% 구간(자유도 n−1)."""

    n = len(diff)
    if n - 1 not in T975:
        raise ValueError(f"t 분위수 표에 자유도 {n - 1}이 없다")
    m = float(diff.mean())
    se = float(diff.std(ddof=1)) / math.sqrt(n)
    h = T975[n - 1] * se
    return m - h, m + h


def judge(diff: np.ndarray, rng: np.random.Generator, margin: float = NI_MARGIN) -> dict[str, Any]:
    """docs/48 판정: 부트스트랩과 t 구간의 하한이 모두 margin 이상이면 달성."""

    b = boot_ci(diff, rng)
    t = t_ci(diff)
    return {
        "diff_mean": float(diff.mean()),
        "per_seed": diff.tolist(),
        "boot_ci95": list(b),
        "t_ci95": list(t),
        "n_positive": int((diff > 0).sum()),
        "achieved": bool(min(b[0], t[0]) >= margin),
    }


def stage_closed(cfg: V4Config) -> list[dict[str, Any]]:
    for ev in ("test6", "test5"):
        expert_reference(cfg, ev)
    return run_jobs(cfg, ext_jobs(cfg))


def stage_report(cfg: V4Config) -> dict[str, Any]:
    out: dict[str, Any] = {"prereg": "docs/48", "variant": VARIANT, "budget": BUDGET, "seeds": list(ALL_SEEDS), "margin": NI_MARGIN, "rule": "부트스트랩·t 구간 하한 모두 ≥ −0.05"}
    rng = np.random.default_rng(2026)
    for name, a, b, ev, orig in COMPARISONS:
        sa, sb = {}, {}
        missing = []
        for s in ALL_SEEDS:
            for meth, store in ((a, sa), (b, sb)):
                p = cfg.runs / f"{job_key(make_job(cfg, VARIANT, meth, BUDGET, s, ev))}.json"
                if p.exists():
                    store[s] = success_of(cfg, json.loads(p.read_text(encoding="utf-8")))
                else:
                    missing.append(p.name)
        if missing:
            out[name] = {"a": a, "b": b, "eval": ev, "orig": orig, "achieved": None, "missing": missing}
            continue
        diff = np.array([sa[s] - sb[s] for s in ALL_SEEDS])
        res = judge(diff, rng)
        res.update({"a": a, "b": b, "eval": ev, "orig": orig, "mean_seeds_0_4": float(diff[:5].mean()), "mean_seeds_5_9": float(diff[5:].mean()), "success_a": sa, "success_b": sb})
        out[name] = res
    d = ROOT / "summary"
    d.mkdir(parents=True, exist_ok=True)
    (d / "seed_ext_kpi.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    _write_table(out)
    return out


def _write_table(out: dict[str, Any]) -> None:
    lines = ["# 비열등 판정 시드 확장(사전 등록 docs/48)", "", "시드 0~9, 비열등 한계 −0.05, 판정: 부트스트랩·t 구간 하한 모두 ≥ −0.05", ""]
    lines += ["| 비교 | 원래 | 평가 | 평균 | 부트스트랩 95% CI | t 95% CI | 양수 시드 | 시드 0~4 평균 | 시드 5~9 평균 | 판정 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, a, b, ev, orig in COMPARISONS:
        v = out.get(name, {})
        if v.get("achieved") is None:
            lines.append(f"| {name} {a} − {b} | {orig} | {ev} | — | — | — | — | — | — | 판정 불가(결과 없음) |")
            continue
        bl, bh = v["boot_ci95"]
        tl, th = v["t_ci95"]
        lines.append(
            f"| {name} {a} − {b} | {orig} | {ev} | {v['diff_mean']:+.3f} | [{bl:+.3f}, {bh:+.3f}] | [{tl:+.3f}, {th:+.3f}] | {v['n_positive']}/10 | "
            f"{v['mean_seeds_0_4']:+.3f} | {v['mean_seeds_5_9']:+.3f} | {'달성' if v['achieved'] else '미달'} |"
        )
    d = ROOT / "tables"
    d.mkdir(parents=True, exist_ok=True)
    (d / "seed_ext_kpi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="비열등 판정 시드 확장(docs/48)")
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

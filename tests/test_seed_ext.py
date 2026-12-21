"""시드 확장(docs/48) 판정 도우미 테스트."""

from __future__ import annotations

import numpy as np
import pytest

from vcp.experiments.seed_ext_suite import COMPARISONS, NEW_SEEDS, ext_jobs, judge, t_ci
from vcp.experiments.vla_v4_suite import V4Config


def test_t_ci_matches_docs47_h1() -> None:
    # docs/47 3.1절 H1(시드 5개)의 t 구간 [−0.056, +0.042]
    d = np.array([0.013605442176870763, -0.0680272108843537, 0.006802721088435382, 0.03401360544217691, -0.020408163265306145])
    lo, hi = t_ci(d)
    assert lo == pytest.approx(-0.0557, abs=5e-4)
    assert hi == pytest.approx(0.0421, abs=5e-4)


def test_t_ci_rejects_unknown_df() -> None:
    with pytest.raises(ValueError):
        t_ci(np.zeros(7))


def test_judge_uses_more_conservative_lower_bound() -> None:
    rng = np.random.default_rng(0)
    tight = np.full(10, 0.01)
    tight[0] = 0.0  # 분산이 아주 작으면 두 구간 모두 한계 안
    assert judge(tight, rng)["achieved"] is True
    wide = np.array([0.1, -0.15, 0.1, -0.15, 0.1, -0.15, 0.1, -0.15, 0.1, 0.05])
    r = judge(wide, np.random.default_rng(0))
    assert r["achieved"] is (min(r["boot_ci95"][0], r["t_ci95"][0]) >= -0.05)
    assert r["achieved"] is False


def test_ext_jobs_cover_all_comparisons_and_new_seeds_only() -> None:
    cfg = V4Config(workers=1)
    jobs = ext_jobs(cfg)
    assert len(jobs) == 30
    assert {j["seed"] for j in jobs} == set(NEW_SEEDS)
    need = {(c[1], c[3]) for c in COMPARISONS} | {(c[2], c[3]) for c in COMPARISONS}
    assert {(j["method"], j["eval"]) for j in jobs} == need
    assert all(j["variant"] == "all_p7" and j["budget"] == 0.02 for j in jobs)

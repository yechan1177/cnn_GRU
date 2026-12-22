"""무작위 대비 우월성 실험(docs/50) 판정 도우미 테스트."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vcp.experiments.random_sup_suite import CENTRAL, EVALS, RANDOM, SECONDARY, evaluate, holm, sup_jobs, t_pvalue
from vcp.experiments.seed_ext_suite import T975
from vcp.experiments.vla_v4_suite import V4Config


def _succ(gain: dict[str, float], noise: float = 0.004) -> dict[tuple[str, str], np.ndarray]:
    """무작위 성공률 0.84에 방법별 이득을 더한 가짜 성공률."""

    rng = np.random.default_rng(1)
    out = {(RANDOM, ev): 0.84 + rng.normal(0, noise, 10) for ev in EVALS}
    out.update({(CENTRAL, ev): 0.84 + gain.get(CENTRAL, 0.0) + rng.normal(0, noise, 10) for ev in EVALS})
    out.update({(m, ev): 0.84 + gain.get(m, 0.0) + rng.normal(0, noise, 10) for _, m, ev in SECONDARY})
    return out


def test_t_pvalue_is_005_at_critical_value() -> None:
    z = np.array([-1.0, 1.0] * 5)
    z = z / z.std(ddof=1)
    d = z + T975[9] / math.sqrt(10)  # t 통계량이 임계값과 같아지는 자료
    assert t_pvalue(d) == pytest.approx(0.05, abs=1e-6)


def test_holm_known_values() -> None:
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_sup_jobs_only_new_random_runs() -> None:
    jobs = sup_jobs(V4Config(workers=1))
    assert len(jobs) == 10
    assert {(j["method"], j["eval"], j["seed"]) for j in jobs} == {(RANDOM, ev, s) for ev in EVALS for s in range(5, 10)}


def test_evaluate_detects_gain_and_pools_correctly() -> None:
    succ = _succ({CENTRAL: 0.04, **{m: 0.04 for _, m, _ in SECONDARY}})
    out = evaluate(succ)
    assert all(out[k]["achieved"] for k in ("S0", "G0", "S1", "S2", "S3", "S4"))
    each = np.mean([out[n]["per_seed"] for n, _, _ in SECONDARY], axis=0)
    assert out["S0"]["per_seed"] == pytest.approx(each.tolist())
    assert out["retention_half"]["retention"] == pytest.approx(1.0, abs=0.15)


def test_secondary_blocked_when_primary_fails() -> None:
    # 한 설정만 이득이 있고 나머지가 상쇄하면 주 가설이 미달이고, 보조 가설도 주장하지 않는다.
    out = evaluate(_succ({"care_fleet128h": 0.05, "care_fleet16": -0.06}))
    assert out["S0"]["achieved"] is False
    assert out["S1"]["holm_p"] < 0.05
    assert out["S1"]["achieved"] is False

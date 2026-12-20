from __future__ import annotations

"""문헌 기반 시뮬레이터(src/vcp/edge/devsim.py) 테스트."""

import math

import numpy as np
import pytest

from vcp.edge import devsim as D


def _mid() -> dict[str, float]:
    return {k: (p.lo + p.hi) / 2 for k, p in D.PARAMS.items()}


def test_cv_from_p95_roundtrip() -> None:
    cv = D._cv_from_p95(10.0, 13.0)
    x = D._draw(np.random.default_rng(0), 10.0, cv, 400000)
    assert x.mean() == pytest.approx(10.0, rel=0.01)
    assert np.percentile(x, 95) == pytest.approx(13.0, rel=0.02)


def test_every_param_has_source_and_valid_range() -> None:
    for k, p in D.PARAMS.items():
        assert p.lo <= p.hi and p.source, k


def test_trt_faster_than_pytorch_and_15w_slower() -> None:
    th = _mid()
    st = lambda name, mode: sum(v[0] for v in D.stage_means(th, next(c for c in D.BOARD_MATRIX if c.name == name), mode).values())
    assert st("trt640_fp16", "maxn_super") < st("pt640_fp16", "maxn_super") < st("pt640_fp32", "maxn_super")
    assert st("pt640_fp16", "15w") > st("pt640_fp16", "maxn_super")
    with pytest.raises(ValueError):
        D.stage_means(th, D.BOARD_MATRIX[0], "bad")


def test_queue_drops_when_overloaded_and_pipe_helps() -> None:
    th = _mid() | {"spike_p": 0.0, "gpu_cv": 0.01}
    cfg = next(c for c in D.BOARD_MATRIX if c.name == "pt640_fp32")
    slow = D.simulate_once(th, cfg, "15w", np.random.default_rng(0), fps=120.0, n_frames=600, arch="seq")
    pipe = D.simulate_once(th, cfg, "15w", np.random.default_rng(0), fps=120.0, n_frames=600, arch="pipe")
    ok = D.simulate_once(th, cfg, "maxn_super", np.random.default_rng(0), fps=5.0, n_frames=300, arch="seq")
    assert slow["drop_rate"] > 0.3 and pipe["drop_rate"] < slow["drop_rate"] and ok["drop_rate"] == 0.0
    assert math.isclose(ok["service_mean_ms"], ok["gpu_mean_ms"] + ok["cpu_mean_ms"], rel_tol=1e-9)


def test_power_capped() -> None:
    th = _mid()
    assert D.power_delta_w(th, "15w", 1.0, 1.0) <= th["cap_15w_w"] - th["p_idle_w"]
    assert D.power_delta_w(th, "maxn_super", 0.0, 0.0) == 0.0


def test_monte_carlo_deterministic() -> None:
    cfg = D.BOARD_MATRIX[2]
    a = D.monte_carlo(cfg, "maxn_super", n_draws=20, seed=1).summary(66.7)
    b = D.monte_carlo(cfg, "maxn_super", n_draws=20, seed=1).summary(66.7)
    assert a == b and 0.0 <= a["prob_E1_achieved"] <= 1.0

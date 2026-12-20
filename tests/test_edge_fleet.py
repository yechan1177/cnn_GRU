from __future__ import annotations

"""다중 장치 분산 선별(src/vcp/edge/fleet.py) 테스트."""

import numpy as np
import pytest

from vcp.edge.fleet import assign_devices, fleet_select_mask, selection_summary
from vcp.vla.curation import select_shared


def _toy(n_eps: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lens = rng.integers(90, 400, size=n_eps)
    group = np.repeat(np.arange(n_eps) + 100, lens)
    score = rng.random(len(group)).astype(np.float32)
    ent = rng.random(len(group)).astype(np.float32)
    y = rng.integers(0, 6, size=len(group))
    return group, score, ent, y


def test_assign_round_robin() -> None:
    group = np.array([5, 5, 7, 7, 7, 2, 9, 9])
    dev = assign_devices(group, 2)
    assert dev.tolist() == [0, 0, 1, 1, 1, 0, 1, 1]
    with pytest.raises(ValueError):
        assign_devices(group, 0)


def test_single_device_equals_central() -> None:
    group, score, ent, _ = _toy()
    m1, info = fleet_select_mask(score, 0.05, group, 30, 1, 1003, 0.9, entropy=ent, lam=0.5)
    ref = select_shared(score, 0.05, group, 30, np.random.default_rng(1003), reservoir=0.9, entropy=ent, lam=0.5)
    assert np.array_equal(m1, ref)
    assert info["k_total"] * 30 == int(ref.sum())


@pytest.mark.parametrize("n_dev", [2, 4, 8, 16])
@pytest.mark.parametrize("random_only", [False, True])
def test_fleet_budget_and_locality(n_dev: int, random_only: bool) -> None:
    group, score, ent, _ = _toy(seed=n_dev)
    beta, L = 0.05, 30
    m, info = fleet_select_mask(None if random_only else score, beta, group, L, n_dev, 7, 0.9, entropy=ent, lam=0.5)
    k_central = max(1, int(round(beta * len(group) / L)))
    assert abs(info["k_total"] - k_central) <= n_dev / 2  # 반올림 상한(F4)
    assert int(m.sum()) == info["k_total"] * L  # 클립은 서로 겹치지 않는다
    dev = assign_devices(group, n_dev)
    # 장치 d가 고른 프레임은 모두 장치 d의 에피소드 안에 있다(다른 장치 데이터를 보지 않는다)
    for d in range(n_dev):
        assert int((m & (dev == d)).sum()) == info["k_dev"][d] * L
    assert all(p <= k + r for p, k, r in zip(info["peak_kept_dev"], info["k_dev"], info["r_dev"]))


def test_fleet_deterministic() -> None:
    group, score, ent, _ = _toy()
    a, _ = fleet_select_mask(score, 0.05, group, 30, 4, 11, 0.9, entropy=ent, lam=0.5)
    b, _ = fleet_select_mask(score, 0.05, group, 30, 4, 11, 0.9, entropy=ent, lam=0.5)
    c, _ = fleet_select_mask(score, 0.05, group, 30, 4, 12, 0.9, entropy=ent, lam=0.5)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_selection_summary() -> None:
    group = np.array([0] * 4 + [1] * 4)
    y = np.array([2, 0, 0, 0, 0, 0, 0, 3])
    mask = np.array([1, 1, 0, 0, 0, 0, 0, 0], bool)
    s = selection_summary(mask, y, group, (2, 3), ref_mask=mask)
    assert s["hazard_share"] == 0.5 and s["hazard_episode_coverage"] == 0.5 and s["jaccard_vs_central"] == 1.0

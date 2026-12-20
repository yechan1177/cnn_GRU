"""스트리밍 CARE(docs/41) 검증: 사후 선별과의 정확 일치, 메모리 상한, 저장소 균일성, 삭제 콜백."""

from __future__ import annotations

import numpy as np
import pytest

from vcp.edge import ClipScoreAccumulator, StreamingCARE, stream_select_mask
from vcp.vla.curation import _shared_plan, clip_starts, select_shared


def _data(seed: int = 0, n_ep: int = 40, ep_len: int = 223):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_ep), ep_len)
    score = rng.random(len(group))
    ent = rng.random(len(group))
    return group, score, ent


@pytest.mark.parametrize("budget,res,lam", [(0.02, 0.9, 0.5), (0.05, 0.5, 0.0), (0.10, 0.0, 0.3), (0.02, 1.0, 0.0)])
def test_exact_match_with_offline_given_same_keys(budget: float, res: float, lam: float) -> None:
    group, score, ent = _data()
    clip_len = 30
    off = select_shared(score, budget, group, clip_len, np.random.default_rng(7), reservoir=res, entropy=ent, lam=lam)
    starts, k, r, perm = _shared_plan(budget, group, clip_len, np.random.default_rng(7), res)
    keys = np.empty(len(starts))
    keys[perm] = (np.arange(len(starts)) + 0.5) / len(starts)  # 순열 순위를 키로: 키 최솟값 R개 = perm[:R]
    on, info = stream_select_mask(score, budget, group, clip_len, np.random.default_rng(1), reservoir=res, entropy=ent, lam=lam, keys=keys)
    assert info["k"] == k and info["r"] == r
    assert np.array_equal(on, off)


def test_random_baseline_matches_offline_random_with_same_keys() -> None:
    group, _, _ = _data(1)
    off = select_shared(None, 0.05, group, 30, np.random.default_rng(3), reservoir=0.9)
    starts, k, r, perm = _shared_plan(0.05, group, 30, np.random.default_rng(3), 0.9)
    keys = np.empty(len(starts))
    keys[perm] = np.arange(len(starts)) / len(starts)
    on, _ = stream_select_mask(None, 0.05, group, 30, np.random.default_rng(0), reservoir=0.9, keys=keys)
    assert np.array_equal(on, off)


def test_memory_bound_and_selection_size() -> None:
    group, score, ent = _data(2)
    _, info = stream_select_mask(score, 0.03, group, 30, np.random.default_rng(0), reservoir=0.7, entropy=ent, lam=0.5)
    assert info["peak_kept"] <= info["k"] + info["r"]
    mask, info = stream_select_mask(score, 0.03, group, 30, np.random.default_rng(0), reservoir=0.7)
    assert mask.sum() == info["k"] * 30


def test_reservoir_is_uniform() -> None:
    """저장소(ρ=1, 점수 무시)는 클립마다 같은 확률 K/n로 뽑힌다."""

    n, k, trials = 50, 5, 4000
    counts = np.zeros(n)
    rng = np.random.default_rng(0)
    for _ in range(trials):
        sel = StreamingCARE(k, 1.0, rng)
        for c in range(n):
            sel.offer(c, 0.0)
        for c in sel.finalize():
            counts[c] += 1
    p = counts / trials
    assert np.allclose(p, k / n, atol=0.03)


def test_evicted_clips_are_reported_once_and_final_set_kept() -> None:
    rng = np.random.default_rng(0)
    evicted: list[int] = []
    sel = StreamingCARE(4, 0.5, rng, on_evict=evicted.append)
    scores = np.random.default_rng(1).random(30)
    for c, s in enumerate(scores):
        sel.offer(c, s)
        assert len(sel.kept()) <= 4 + 2
    chosen = sel.finalize()
    assert len(chosen) == 4 and len(set(chosen)) == 4
    assert sorted(evicted + chosen) == list(range(30))


def test_accumulator_matches_offline_clip_score() -> None:
    rng = np.random.default_rng(0)
    e, u = rng.random(90), rng.random(90)
    acc = ClipScoreAccumulator(30, lam=0.5)
    out = [s for s in (acc.update(a, b) for a, b in zip(e, u)) if s is not None]
    ref = [e[i : i + 30].max() + 0.5 * u[i : i + 30].mean() for i in (0, 30, 60)]
    assert np.allclose(out, ref)
    with pytest.raises(ValueError):
        StreamingCARE(0, 0.5, rng)
    sel = StreamingCARE(3, 0.0, rng)
    sel.offer("a", 1.0)
    with pytest.raises(ValueError):
        sel.offer("a", 2.0)


def test_clip_starts_consistency() -> None:
    group, score, _ = _data(3, n_ep=5, ep_len=95)
    mask, info = stream_select_mask(score, 0.5, group, 30, np.random.default_rng(0), reservoir=0.0)
    assert info["n_clips"] == len(clip_starts(group, 30))

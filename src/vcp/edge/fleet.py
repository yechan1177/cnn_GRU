from __future__ import annotations

"""다중 장치(fleet) 분산 선별 시뮬레이션(docs/42 2절).

장치 N대가 에피소드를 나눠 기록한다. 각 장치는 자기 스트림에서만 스트리밍 CARE(`stream_select_mask`)로 고른다.
선택분만 올리며, 업로드 데이터는 모든 장치 선택의 합집합이다.

- 장치 배정: 에피소드 순서대로 돌아가며 배정한다(i번째 에피소드 → 장치 i mod N).
- 장치 d의 예산: K_d = max(1, round(β·N_d/L)), R_d = round(ρ·K_d). N_d는 장치 d의 프레임 수다.
- 장치 난수: `default_rng([base_seed, N, d])`(장치마다 독립).
- 몫 할당(quota)
  - "local"(사전 등록 docs/42 기본): 장치가 자기 프레임 수로 K_d, R_d를 각자 반올림한다.
  - "coordinated"(탐색, docs/43): 서버가 전체 K = round(β·N/L), R = round(ρK)를 장치별 프레임 수에 비례해
    최대 나머지 방식으로 나눠 준다. ΣK_d = K, ΣR_d = R이 정확히 맞고 장치가 많아도 점수 몫이 사라지지 않는다.
    장치는 세션 길이(예상 프레임 수)를 서버에 알리고 몫을 받는다고 가정한다.
- N = 1은 중앙 선별이며, 사후 선별 `select_shared`와 같은 규칙이다. 다만 난수 소비가 다르므로 같은 선택이 되려면
  `central_rng`를 넘겨 `select_shared`를 직접 쓴다(`fleet_select_mask`의 n_devices = 1 경로).
"""

import logging
from typing import Any

import numpy as np

from .streaming import stream_select_mask

logger = logging.getLogger(__name__)


def assign_devices(group: np.ndarray, n_devices: int) -> np.ndarray:
    """프레임별 장치 번호 [N]. 에피소드(그룹)의 등장 순서대로 돌아가며 배정한다."""

    if n_devices < 1:
        raise ValueError(f"n_devices는 1 이상이어야 합니다: {n_devices}")
    group = np.asarray(group)
    _, first = np.unique(group, return_index=True)
    order = group[np.sort(first)]  # 등장 순서의 에피소드 번호
    dev_of = {int(g): i % n_devices for i, g in enumerate(order)}
    return np.fromiter((dev_of[int(g)] for g in group), dtype=np.int64, count=len(group))


def largest_remainder(total: int, weights: np.ndarray, cap: np.ndarray | None = None) -> np.ndarray:
    """정수 total을 weights에 비례해 나눈다(최대 나머지 방식, 합 = total). cap이 있으면 몫이 cap을 넘지 않게 넘친 몫을 다시 나눈다."""

    w = np.asarray(weights, dtype=float)
    if total < 0 or (w < 0).any():
        raise ValueError("total과 weights는 음수가 아니어야 합니다.")
    out = np.zeros(len(w), dtype=np.int64)
    if total == 0 or w.sum() == 0:
        return out
    exact = total * w / w.sum()
    out = np.floor(exact).astype(np.int64)
    rem = total - int(out.sum())
    order = np.lexsort((np.arange(len(w)), -(exact - out)))  # 나머지 큰 순, 동률은 앞 장치 우선
    out[order[:rem]] += 1
    if cap is not None:
        cap = np.asarray(cap, dtype=np.int64)
        if total > cap.sum():
            raise ValueError("total이 cap 합보다 큽니다.")
        while (out > cap).any():
            over = int((out - cap).clip(min=0).sum())
            out = np.minimum(out, cap)
            room = cap - out
            add = largest_remainder(over, np.where(room > 0, w, 0.0))
            out += np.minimum(add, room)
    return out


def fleet_select_mask(
    method_score: np.ndarray | None,
    budget_ratio: float,
    group: np.ndarray,
    clip_len: int,
    n_devices: int,
    base_seed: int,
    reservoir: float,
    entropy: np.ndarray | None = None,
    lam: float = 0.0,
    quota: str = "local",
) -> tuple[np.ndarray, dict[str, Any]]:
    """장치 N대가 각자 스트리밍 선별한 결과의 합집합 프레임 마스크와 장치별 통계를 반환한다.

    n_devices = 1이면 사후 선별 `select_shared`(rng = default_rng(base_seed))를 그대로 쓴다(중앙 선별 기준선).
    method_score가 None이면 무작위(저장소만) 선별이다.
    """

    group = np.asarray(group)
    n = len(group)
    if n_devices == 1:
        from ..vla.curation import _shared_plan, select_shared

        mask = select_shared(method_score, budget_ratio, group, clip_len, np.random.default_rng(base_seed), reservoir=reservoir, entropy=entropy, lam=lam)
        _, k, r, _ = _shared_plan(budget_ratio, group, clip_len, np.random.default_rng(base_seed), reservoir)
        return mask, {"n_devices": 1, "k_total": int(k), "r_total": int(r), "k_dev": [int(k)], "r_dev": [int(r)], "peak_kept_dev": [None]}
    if quota not in ("local", "coordinated"):
        raise ValueError(f"quota는 local 또는 coordinated여야 합니다: {quota}")
    dev = assign_devices(group, n_devices)
    k_q = r_q = None
    if quota == "coordinated":
        from ..vla.curation import clip_starts

        n_dev_frames = np.bincount(dev, minlength=n_devices)
        n_dev_clips = np.array([len(clip_starts(group[dev == d], clip_len)) for d in range(n_devices)])
        k_glob = min(int(n_dev_clips.sum()), max(1, int(round(budget_ratio * n / clip_len))))
        k_q = largest_remainder(k_glob, n_dev_frames, cap=n_dev_clips)
        r_q = largest_remainder(int(round(reservoir * k_glob)), k_q.astype(float), cap=k_q) if method_score is not None else k_q
    mask = np.zeros(n, dtype=bool)
    ks: list[int] = []
    rs: list[int] = []
    peaks: list[int] = []
    for d in range(n_devices):
        idx = np.where(dev == d)[0]  # 장치 d의 프레임(에피소드가 통째로 들어가므로 클립 경계가 전체 풀과 같다)
        if len(idx) == 0:
            ks.append(0)
            rs.append(0)
            peaks.append(0)
            continue
        rng = np.random.default_rng([int(base_seed), int(n_devices), int(d)])
        sub_score = None if method_score is None else np.asarray(method_score)[idx]
        sub_ent = None if entropy is None else np.asarray(entropy)[idx]
        if k_q is not None and k_q[d] == 0:
            ks.append(0)
            rs.append(0)
            peaks.append(0)
            continue
        m, info = stream_select_mask(
            sub_score, budget_ratio, group[idx], clip_len, rng, reservoir, entropy=sub_ent, lam=lam,
            k_clips=None if k_q is None else int(k_q[d]), r_clips=None if r_q is None else int(r_q[d]),
        )
        mask[idx[m]] = True
        ks.append(int(info["k"]))
        rs.append(int(info["r"]))
        peaks.append(int(info["peak_kept"]))
    return mask, {
        "n_devices": int(n_devices),
        "quota": quota,
        "k_total": int(sum(ks)),
        "r_total": int(sum(rs)),
        "k_dev": ks,
        "r_dev": rs,
        "peak_kept_dev": peaks,
    }


def selection_summary(mask: np.ndarray, y: np.ndarray, group: np.ndarray, hazard_ids: tuple[int, ...], ref_mask: np.ndarray | None = None) -> dict[str, float]:
    """선택 마스크의 요약: 프레임 비율, 위험 프레임 비율, 위험 에피소드 포함률, (기준 대비) Jaccard."""

    mask = np.asarray(mask, dtype=bool)
    hz = np.isin(np.asarray(y), hazard_ids)
    group = np.asarray(group)
    hz_eps = np.unique(group[hz])
    out = {
        "frame_ratio": float(mask.mean()),
        "n_frames": int(mask.sum()),
        "hazard_share": float(hz[mask].mean()) if mask.any() else float("nan"),
        "hazard_episode_coverage": float(np.isin(hz_eps, np.unique(group[mask & hz])).mean()) if len(hz_eps) else float("nan"),
    }
    if ref_mask is not None:
        ref = np.asarray(ref_mask, dtype=bool)
        union = (mask | ref).sum()
        out["jaccard_vs_central"] = float((mask & ref).sum() / union) if union else float("nan")
    return out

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
  - "two_phase"(docs/46): 장치가 세션 길이를 미리 모르는 경우의 2단계 프로토콜.
    1단계(세션 시작): 장치가 길이 상한 N̄_d를 알리면 서버가 보관 상한 K̄_d = ⌈β·N̄_d/L⌉ + 1,
    R̄_d = min(K̄_d, ⌈ρ·K̄_d⌉ + 1)을 돌려준다. 장치는 이 상한으로 힙을 유지한다(정리 3).
    2단계(세션 종료): 장치가 실제 프레임 수 N_d를 알리면 서버가 "coordinated"와 같은 규칙으로 K_d, R_d를 정한다.
    N_d ≤ N̄_d이면 최대 나머지 몫은 상한을 넘지 않으므로(docs/46 명제 1) 결과가 "coordinated"와 비트 단위로 같다.
- 장치 배정(assign): "round_robin"(기본) 또는 "hetero"(장치별 기록량이 다른 경우: 로그정규 가중치로 에피소드를 배정).
- 몫 배분 방식(apportion): "hamilton"(최대 나머지, 기본) 또는 "webster"(Sainte-Laguë 제수 방식, 예산 단조성 보장).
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


def assign_devices_hetero(group: np.ndarray, n_devices: int, seed: Any, sigma: float = 1.0) -> np.ndarray:
    """프레임별 장치 번호 [N]. 장치마다 로그정규 가중치 w_d ~ LogNormal(0, σ)를 뽑고, 에피소드를 w에 비례한 확률로 배정한다.

    장치별 기록량이 크게 다른 현장(가동 시간·주행 거리 차이)을 흉내 낸다. 같은 seed면 같은 배정이다.
    """

    if n_devices < 1:
        raise ValueError(f"n_devices는 1 이상이어야 합니다: {n_devices}")
    group = np.asarray(group)
    _, first = np.unique(group, return_index=True)
    order = group[np.sort(first)]
    rng = np.random.default_rng(seed)
    w = rng.lognormal(0.0, float(sigma), size=n_devices)
    dev = rng.choice(n_devices, size=len(order), p=w / w.sum())
    dev_of = {int(g): int(d) for g, d in zip(order, dev)}
    return np.fromiter((dev_of[int(g)] for g in group), dtype=np.int64, count=len(group))


def webster(total: int, weights: np.ndarray, cap: np.ndarray | None = None) -> np.ndarray:
    """정수 total을 weights에 비례해 Webster(Sainte-Laguë) 제수 방식으로 나눈다(합 = total).

    몫을 하나씩, 우선순위 w_d / (2a_d + 1)가 가장 큰 장치에 준다(동률은 앞 장치). cap에 닿은 장치는 건너뛴다.
    예산이 늘 때 어떤 장치의 몫도 줄지 않는다(Alabama 역설 없음, docs/45 6번).
    """

    import heapq

    w = np.asarray(weights, dtype=float)
    if total < 0 or (w < 0).any():
        raise ValueError("total과 weights는 음수가 아니어야 합니다.")
    out = np.zeros(len(w), dtype=np.int64)
    capv = None if cap is None else np.asarray(cap, dtype=np.int64)
    if capv is not None and total > int(capv.sum()):
        raise ValueError("total이 cap 합보다 큽니다.")
    heap = [(-w[d], d) for d in range(len(w)) if w[d] > 0 and (capv is None or capv[d] > 0)]
    heapq.heapify(heap)
    for _ in range(int(total)):
        if not heap:
            raise ValueError("배분할 수 있는 장치가 없습니다(가중치가 모두 0이거나 cap에 닿음).")
        _, d = heapq.heappop(heap)
        out[d] += 1
        if capv is None or out[d] < capv[d]:
            heapq.heappush(heap, (-w[d] / (2 * out[d] + 1), d))
    return out


def apportion(total: int, weights: np.ndarray, cap: np.ndarray | None = None, method: str = "hamilton") -> np.ndarray:
    """몫 배분 방식 선택: "hamilton"(최대 나머지) 또는 "webster"."""

    if method == "hamilton":
        return largest_remainder(total, weights, cap)
    if method == "webster":
        return webster(total, weights, cap)
    raise ValueError(f"apportion은 hamilton 또는 webster여야 합니다: {method}")


def two_phase_caps(bound_frames: np.ndarray, budget_ratio: float, clip_len: int, reservoir: float) -> tuple[np.ndarray, np.ndarray]:
    """2단계 프로토콜 1단계: 길이 상한 N̄_d에서 보관 상한 K̄_d = ⌈β·N̄_d/L⌉ + 1, R̄_d = min(K̄_d, ⌈ρ·K̄_d⌉ + 1)."""

    nb = np.asarray(bound_frames, dtype=float)
    k_cap = np.ceil(budget_ratio * nb / clip_len - 1e-9).astype(np.int64) + 1
    r_cap = np.minimum(k_cap, np.ceil(reservoir * k_cap - 1e-9).astype(np.int64) + 1)
    return k_cap, r_cap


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
    assign: str = "round_robin",
    apportion_method: str = "hamilton",
    length_slack: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """장치 N대가 각자 스트리밍 선별한 결과의 합집합 프레임 마스크와 장치별 통계를 반환한다.

    n_devices = 1이면 사후 선별 `select_shared`(rng = default_rng(base_seed))를 그대로 쓴다(중앙 선별 기준선).
    method_score가 None이면 무작위(저장소만) 선별이다.
    length_slack: "two_phase"에서 장치가 알리는 길이 상한 N̄_d = ⌈N_d·(1 + slack·U)⌉, U ~ U(0,1)
    (장치가 실제 길이의 최대 1 + slack배까지 넉넉히 신고한다).
    """

    group = np.asarray(group)
    n = len(group)
    if n_devices == 1:
        from ..vla.curation import _shared_plan, select_shared

        mask = select_shared(method_score, budget_ratio, group, clip_len, np.random.default_rng(base_seed), reservoir=reservoir, entropy=entropy, lam=lam)
        _, k, r, _ = _shared_plan(budget_ratio, group, clip_len, np.random.default_rng(base_seed), reservoir)
        return mask, {"n_devices": 1, "k_total": int(k), "r_total": int(r), "k_dev": [int(k)], "r_dev": [int(r)], "peak_kept_dev": [None]}
    if quota not in ("local", "coordinated", "two_phase"):
        raise ValueError(f"quota는 local, coordinated, two_phase 중 하나여야 합니다: {quota}")
    if assign == "round_robin":
        dev = assign_devices(group, n_devices)
    elif assign == "hetero":
        dev = assign_devices_hetero(group, n_devices, [int(base_seed), int(n_devices), 7])
    else:
        raise ValueError(f"assign은 round_robin 또는 hetero여야 합니다: {assign}")
    k_q = r_q = k_cap = r_cap = None
    caps_binding = False
    if quota in ("coordinated", "two_phase"):
        from ..vla.curation import clip_starts

        n_dev_frames = np.bincount(dev, minlength=n_devices)
        n_dev_clips = np.array([len(clip_starts(group[dev == d], clip_len)) for d in range(n_devices)])
        k_glob = min(int(n_dev_clips.sum()), max(1, int(round(budget_ratio * n / clip_len))))
        r_glob = int(round(reservoir * k_glob))
        if quota == "two_phase":
            u = np.random.default_rng([int(base_seed), int(n_devices), 99]).random(n_devices)
            bound = np.ceil(n_dev_frames * (1.0 + float(length_slack) * u)).astype(np.int64)
            k_cap, r_cap = two_phase_caps(bound, budget_ratio, clip_len, reservoir)
            k_q = apportion(k_glob, n_dev_frames, cap=np.minimum(n_dev_clips, k_cap), method=apportion_method)
            k_o = apportion(k_glob, n_dev_frames, cap=n_dev_clips, method=apportion_method)
            caps_binding = bool((k_q != k_o).any())
        else:
            k_q = apportion(k_glob, n_dev_frames, cap=n_dev_clips, method=apportion_method)
        if method_score is not None:
            rc = k_q if r_cap is None else np.minimum(k_q, r_cap)
            r_q = apportion(r_glob, k_q.astype(float), cap=rc, method=apportion_method)
            if r_cap is not None:
                r_o = apportion(r_glob, k_q.astype(float), cap=k_q, method=apportion_method)
                caps_binding = caps_binding or bool((r_q != r_o).any())
        else:
            r_q = k_q
        if caps_binding:
            logger.warning("2단계 프로토콜: 보관 상한이 몫을 제한했습니다(오라클 조정 할당과 다를 수 있음).")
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
            k_cap=None if k_cap is None else int(k_cap[d]), r_cap=None if r_cap is None else int(r_cap[d]),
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
        "assign": assign,
        "apportion": apportion_method,
        "n_frames_dev": np.bincount(dev, minlength=n_devices).tolist(),
        "k_cap_dev": None if k_cap is None else k_cap.tolist(),
        "r_cap_dev": None if r_cap is None else r_cap.tolist(),
        "caps_binding": caps_binding,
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

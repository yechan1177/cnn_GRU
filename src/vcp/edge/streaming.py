from __future__ import annotations

"""스트리밍 CARE: 카메라 스트림에서 고정 메모리로 수행하는 수집 시점 공유 저장소 선별(docs/41).

사후 선별 `vcp.vla.curation.select_shared`는 풀 전체(N 프레임)를 본 뒤 K개 클립을 고른다.
현장 장치는 풀을 모두 저장할 수 없으므로, 클립이 끝날 때마다 한 번씩 갱신하는 온라인 판본이 필요하다.

알고리즘(세션 예산 K, 저장소 비율 ρ, R = round(ρK))
- 클립 c가 끝나면 점수 s_c = max_{t∈c} e_t + λ·mean_{t∈c} u_t 와 난수 키 k_c ~ U(0,1)을 붙인다.
- 저장소 힙: 키가 가장 작은 R개 클립(최대 힙). 키 최솟값 R개는 균일 무작위 R-부분집합이다.
- 점수 힙: 점수가 가장 큰 K개 클립(최소 힙). 동률은 보조 난수로 깬다.
- 종료 시 선택 = 저장소 ∪ (점수 힙에서 저장소를 뺀 상위 K−R개).

정확성: 저장소 밖에서 점수 상위 K−R번째 안에 드는 클립 c보다 점수가 높은 클립은 저장소 밖 최대 K−R−1개와
저장소 최대 R개뿐이므로, c는 전체 점수 상위 K개 안에 있다. 따라서 점수 힙(상위 K개)만으로 사후 선별과
같은 집합을 얻는다. 같은 키(사후 선별의 순열 순위)를 주면 `select_shared`와 클립 집합이 일치한다
(테스트 `tests/test_edge_streaming.py`).

비용: 클립당 O(log K) 시간. 동시에 보관하는 클립은 두 힙의 합집합으로 최대 R + K ≤ 2K개다.
한 번 힙에서 밀려난 클립은 다시 들어오지 않으므로(키·점수가 고정) 밀려나는 즉시 삭제해도 된다.

길이 상한만 아는 경우(정리 3, docs/46): 세션 길이 N 대신 상한 N̄만 알면, 힙을 상한 예산 K̄ = K(N̄)과
R̄ = round(ρK̄)로 유지하다가 세션이 끝난 뒤 실제 K = K(N) ≤ K̄, R = round(ρK) ≤ R̄로 고른다(`flexible=True`,
`finalize(k, r)`). 키 최솟값 R개는 키 최솟값 R̄개의 부분집합이고, 저장소 밖 점수 상위 K−R개의 전체 점수 순위는
K ≤ K̄ 이내이므로 사후 선별과 같은 집합을 얻는다. 보관 상한은 R̄ + K̄이다.
"""

import heapq
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ClipScoreAccumulator:
    """프레임 단위로 클립 점수(최대 위험 점수 + λ·평균 불확실성)를 누적한다. 프레임당 O(1)."""

    clip_len: int
    lam: float = 0.0
    _n: int = 0
    _max_e: float = float("-inf")
    _sum_u: float = 0.0

    def __post_init__(self) -> None:
        if self.clip_len < 1:
            raise ValueError(f"clip_len은 1 이상이어야 합니다: {self.clip_len}")

    def update(self, e: float, u: float = 0.0) -> float | None:
        """프레임 점수를 넣고, 클립이 끝나면 클립 점수를, 아니면 None을 돌려준다. NaN 위험 점수는 최하위로 본다."""

        e = float(e)
        self._max_e = max(self._max_e, e if np.isfinite(e) else float("-inf"))
        self._sum_u += float(u) if np.isfinite(u) else 0.0
        self._n += 1
        if self._n < self.clip_len:
            return None
        score = self._max_e + self.lam * self._sum_u / self.clip_len
        self.reset()
        return score

    def reset(self) -> None:
        """에피소드(연속 구간) 경계에서 부르면 끝나지 않은 꼬리를 버린다(사후 선별의 clip_starts와 같다)."""

        self._n, self._max_e, self._sum_u = 0, float("-inf"), 0.0


@dataclass
class StreamingCARE:
    """고정 예산 K의 스트리밍 공유 저장소 선별기.

    Args:
        budget_clips: 세션 예산 K(클립 수). 세션 길이 N이 정해진 경우 K = max(1, round(β·N/L)).
        reservoir: 저장소 비율 ρ ∈ [0, 1]. R = round(ρK).
        rng: 키와 동률 난수 생성기.
        on_evict: 클립이 선택 후보에서 완전히 빠질 때 부르는 콜백(clip_id). 현장 장치는 여기서 저장 파일을 지운다.
        random_only: True면 점수를 무시한 무작위 기준선(키 최솟값 K개)이다.
    """

    budget_clips: int
    reservoir: float
    rng: np.random.Generator
    on_evict: Callable[[Any], None] | None = None
    random_only: bool = False
    reservoir_clips: int | None = None  # 저장소 크기 R을 직접 지정(다중 장치 몫 조정용). None이면 round(ρK)
    flexible: bool = False  # True면 budget_clips·R을 상한으로 보고 finalize(k, r)에서 실제 K·R을 정한다(정리 3)
    _res: list[tuple[float, int, Any]] = field(default_factory=list)  # 최대 힙: (−키, 순번, id)
    _top: list[tuple[float, float, int, Any]] = field(default_factory=list)  # 최소 힙: (점수, 동률 난수, 순번, id)
    _in_res: set = field(default_factory=set)
    _in_top: set = field(default_factory=set)
    _seq: int = 0
    n_seen: int = 0
    peak_kept: int = 0

    def __post_init__(self) -> None:
        if self.budget_clips < 1:
            raise ValueError(f"budget_clips는 1 이상이어야 합니다: {self.budget_clips}")
        if not 0.0 <= self.reservoir <= 1.0:
            raise ValueError(f"reservoir는 [0, 1] 범위여야 합니다: {self.reservoir}")
        k = self.budget_clips
        if self.reservoir_clips is not None and not 0 <= self.reservoir_clips <= k:
            raise ValueError(f"reservoir_clips는 [0, K] 범위여야 합니다: {self.reservoir_clips} (K={k})")
        if self.random_only:
            self.r = k
        elif self.reservoir_clips is not None:
            self.r = int(self.reservoir_clips)
        else:
            self.r = int(round(self.reservoir * k))
        self.k_fill = k - self.r

    # ------------------------------------------------------------------
    def offer(self, clip_id: Any, score: float, key: float | None = None) -> None:
        """끝난 클립 하나를 넣는다. key를 주면 그 값을 저장소 키로 쓴다(재현·검증용)."""

        if clip_id in self._in_res or clip_id in self._in_top:
            raise ValueError(f"같은 clip_id를 두 번 넣었습니다: {clip_id!r}")
        self.n_seen += 1
        self._seq += 1
        k = float(self.rng.random()) if key is None else float(key)
        s = float(score) if np.isfinite(score) else float("-inf")
        tie = float(self.rng.random())
        evicted: list[Any] = []
        if self.r > 0:
            if len(self._res) < self.r:
                heapq.heappush(self._res, (-k, self._seq, clip_id))
                self._in_res.add(clip_id)
            elif -self._res[0][0] > k:
                _, _, out = heapq.heapreplace(self._res, (-k, self._seq, clip_id))
                self._in_res.discard(out)
                self._in_res.add(clip_id)
                evicted.append(out)
        if self.k_fill > 0 or (self.flexible and not self.random_only):
            cap = self.budget_clips  # 정확성 보장을 위해 점수 상위 K개(유연 모드에서는 상한 K̄개)를 유지한다
            item = (s, tie, -self._seq, clip_id)
            if len(self._top) < cap:
                heapq.heappush(self._top, item)
                self._in_top.add(clip_id)
            elif item > self._top[0]:
                out = heapq.heapreplace(self._top, item)[3]
                self._in_top.discard(out)
                self._in_top.add(clip_id)
                evicted.append(out)
        if clip_id not in self._in_res and clip_id not in self._in_top:
            evicted.append(clip_id)  # 어느 힙에도 못 들어간 클립은 즉시 버린다
        for c in evicted:
            if c not in self._in_res and c not in self._in_top and self.on_evict is not None:
                self.on_evict(c)
        self.peak_kept = max(self.peak_kept, len(self._in_res | self._in_top))

    # ------------------------------------------------------------------
    def kept(self) -> set:
        """지금 보관 중인 클립 id(최대 R + K개)."""

        return self._in_res | self._in_top

    def finalize(self, k: int | None = None, r: int | None = None) -> list[Any]:
        """세션 종료 시 최종 선택(저장소 R개 + 저장소 밖 점수 상위 K−R개)을 돌려주고, 나머지는 evict한다.

        Args:
            k, r: 유연 모드(`flexible=True`)에서 세션이 끝난 뒤 정한 실제 예산 K와 저장소 크기 R.
                K ≤ budget_clips, R ≤ 보관 중인 저장소 상한, R ≤ K여야 한다. None이면 생성 때 값을 쓴다.
        """

        if (k is not None or r is not None) and not self.flexible:
            raise ValueError("k·r 재지정은 flexible=True에서만 쓸 수 있습니다.")
        k_fin = self.budget_clips if k is None else int(k)
        if self.random_only:
            r_fin = k_fin
        else:
            r_fin = self.r if r is None else int(r)
        if not (0 <= r_fin <= k_fin <= self.budget_clips) or r_fin > self.r:
            raise ValueError(f"종료 예산이 보관 상한을 넘습니다: k={k_fin}, r={r_fin}, 상한 K̄={self.budget_clips}, R̄={self.r}")
        res = [c for _, _, c in sorted(self._res, key=lambda t: -t[0])][:r_fin]
        res_set = set(res)
        ranked = [c for *_, c in sorted(self._top, reverse=True) if c not in res_set]
        fill = ranked[: k_fin - r_fin]
        chosen = res + fill
        if self.random_only and len(chosen) < k_fin:
            logger.info("세션 클립 수(%d)가 예산(%d)보다 적습니다.", self.n_seen, self.budget_clips)
        drop = self.kept() - set(chosen)
        if self.on_evict is not None:
            for c in drop:
                self.on_evict(c)
        return chosen


def stream_select_mask(
    method_score: np.ndarray | None,
    budget_ratio: float,
    group: np.ndarray,
    clip_len: int,
    rng: np.random.Generator,
    reservoir: float,
    entropy: np.ndarray | None = None,
    lam: float = 0.0,
    keys: np.ndarray | None = None,
    k_clips: int | None = None,
    r_clips: int | None = None,
    k_cap: int | None = None,
    r_cap: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """오프라인 배열을 프레임 순서대로 흘려 스트리밍 선별을 재현한다(검증·시뮬레이션용).

    세션 예산 K는 사후 선별과 같은 규칙(K = max(1, round(β·N/L)), 유효 클립 수로 상한)으로 미리 정한다.
    keys를 주면 클립 순서대로 저장소 키로 쓴다(사후 선별 순열과 맞춰 정확 일치를 검증할 때).
    k_clips·r_clips를 주면 예산 K와 저장소 R을 그 값으로 쓴다(서버가 장치별 몫을 나눠 주는 조정 할당, docs/43).
    k_cap·r_cap을 주면 세션 중에는 상한 K̄·R̄로 힙을 유지하고, 끝난 뒤 K·R로 고른다(정리 3, 2단계 프로토콜, docs/46).
    반환: (프레임 마스크, 정보 dict: k, r, n_clips, peak_kept, k_cap, r_cap).
    """

    from ..vla.curation import clip_starts

    group = np.asarray(group)
    n = len(group)
    starts = clip_starts(group, clip_len)
    n_clips = len(starts)
    if k_clips is not None:
        k = min(n_clips, int(k_clips))
    else:
        k = min(n_clips, max(1, int(round(budget_ratio * n / clip_len)))) if n_clips else 0
    mask = np.zeros(n, dtype=bool)
    if k == 0:
        return mask, {"k": 0, "r": 0, "n_clips": n_clips, "peak_kept": 0}
    r_fix = None if r_clips is None or method_score is None else min(int(r_clips), k)
    flexible = k_cap is not None
    if flexible:
        r_final = k if method_score is None else (int(round(reservoir * k)) if r_fix is None else r_fix)
        kc = int(k_cap)
        rc = kc if method_score is None else (int(round(reservoir * kc)) if r_cap is None else min(int(r_cap), kc))
        if k > kc or r_final > rc:
            raise ValueError(f"실제 몫이 세션 시작 때 정한 보관 상한을 넘습니다: K={k} > K̄={kc} 또는 R={r_final} > R̄={rc}")
        sel = StreamingCARE(kc, reservoir, rng, random_only=method_score is None, reservoir_clips=None if method_score is None else rc, flexible=True)
    else:
        sel = StreamingCARE(k, reservoir, rng, random_only=method_score is None, reservoir_clips=r_fix)
    acc = ClipScoreAccumulator(clip_len, lam if method_score is not None else 0.0)
    start_set = {int(s): i for i, s in enumerate(starts)}
    cur: int | None = None
    for t in range(n):
        if t in start_set:
            acc.reset()
            cur = start_set[t]
        if cur is None or t >= int(starts[cur]) + clip_len:
            cur = None
            continue
        e = 0.0 if method_score is None else float(method_score[t])
        u = 0.0 if entropy is None or method_score is None else float(entropy[t])
        s = acc.update(e, u)
        if s is not None:
            sel.offer(cur, s, None if keys is None else float(keys[cur]))
            cur = None
    chosen = sel.finalize(k, r_final) if flexible else sel.finalize()
    for c in chosen:
        mask[int(starts[c]) : int(starts[c]) + clip_len] = True
    r_out = r_final if flexible else sel.r
    return mask, {"k": k, "r": r_out, "n_clips": n_clips, "peak_kept": sel.peak_kept, "k_cap": sel.budget_clips, "r_cap": sel.r}

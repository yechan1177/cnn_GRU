from __future__ import annotations

"""데이터 절감·업로드 에너지 모델 M1(docs/42 3절).

모델 추정값이며 측정값이 아니다. 장치 1대의 1시간 운용을 기준으로 다음을 계산한다.
- 기록 바이트: 영상(비트레이트 b) + 프레임별 특징(32차원 float16)
- 업로드 바이트: 전체 업로드는 기록 바이트 전부다. CARE는 선택 클립의 영상과 특징에 프리롤 특징((H−1)·s 프레임)을 더한다.
- 셀룰러 업로드 에너지: Huang et al., "A Close Examination of Performance and Power Characteristics of 4G LTE Networks",
  MobiSys 2012의 LTE 업링크 전력 모델 P = α_u·t_u + β_0(α_u = 438.39 mW/Mbps, β_0 = 1288.04 mW)을 쓴다.
  묶음마다 RRC 꼬리 에너지(1060.04 mW × 11.576 s)를 더할 수 있다.
- 장치 처리 에너지: 보드 실측 E4(대기 대비 증가분)가 있을 때만 넣는다. 없으면 None으로 둔다(추정으로 채우지 않는다).

한계: 클립 단위로 자를 때 생기는 코덱 키프레임 추가 비용, 저장 장치 쓰기 에너지, 재전송은 넣지 않았다.
"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LteParams:
    """LTE 업링크 전력 모델 매개변수(Huang et al. 2012)."""

    alpha_u_mw_per_mbps: float = 438.39
    beta_mw: float = 1288.04
    tail_mw: float = 1060.04
    tail_s: float = 11.576


@dataclass(frozen=True, slots=True)
class StreamParams:
    """기록 스트림 매개변수."""

    fps: float = 15.0
    hours: float = 1.0
    clip_len: int = 30
    feat_dim: int = 32
    feat_bytes: int = 2  # float16
    preroll_frames: int = 14  # 특징 이력 (H−1)·s = 7·2


def upload_energy_j(n_bytes: float, uplink_mbps: float, n_bursts: int, lte: LteParams) -> float:
    """n_bytes를 처리량 uplink_mbps로 올릴 때의 에너지(J). 꼬리 에너지는 묶음 수만큼 더한다."""

    if n_bytes <= 0:
        return 0.0
    t_s = n_bytes * 8.0 / (uplink_mbps * 1e6)
    p_w = (lte.alpha_u_mw_per_mbps * uplink_mbps + lte.beta_mw) / 1000.0
    return p_w * t_s + n_bursts * lte.tail_mw / 1000.0 * lte.tail_s


def evaluate(
    bitrate_mbps: float,
    uplink_mbps: float,
    budget: float,
    tail_per_burst: int,
    stream: StreamParams = StreamParams(),
    lte: LteParams = LteParams(),
    proc_delta_w: float | None = None,
) -> dict[str, Any]:
    """설정 1개의 바이트·에너지 계산.

    묶음 규칙: 전체 업로드는 연속 전송 1묶음이다. CARE는 선택 클립마다 1묶음이다(꼬리 최악). tail_per_burst = 0이면 꼬리를 넣지 않는다.
    proc_delta_w: 파이프라인 동작 시 대기 대비 입력 전력 증가분(W, 보드 E4). 없으면 처리 에너지를 계산하지 않는다.
    """

    sec = stream.hours * 3600.0
    frames = stream.fps * sec
    k = max(1, int(round(budget * frames / stream.clip_len)))
    sel_frames = k * stream.clip_len
    video_full = bitrate_mbps * 1e6 / 8.0 * sec
    feat_per_frame = stream.feat_dim * stream.feat_bytes
    feat_full = feat_per_frame * frames
    full_bytes = video_full + feat_full
    care_bytes = video_full * sel_frames / frames + feat_per_frame * (sel_frames + k * stream.preroll_frames)
    e_full = upload_energy_j(full_bytes, uplink_mbps, tail_per_burst * 1, lte)
    e_care = upload_energy_j(care_bytes, uplink_mbps, tail_per_burst * k, lte)
    out: dict[str, Any] = {
        "bitrate_mbps": bitrate_mbps,
        "uplink_mbps": uplink_mbps,
        "budget": budget,
        "tail_per_burst": tail_per_burst,
        "k_clips": k,
        "bytes_full": full_bytes,
        "bytes_care": care_bytes,
        "byte_ratio": care_bytes / full_bytes,
        "upload_j_full": e_full,
        "upload_j_care": e_care,
        "upload_energy_ratio": e_care / e_full if e_full > 0 else float("nan"),
        "upload_j_saved": e_full - e_care,
        # 탐색(사전 등록 밖): 선택 클립을 세션 끝에 한 번에 올리는 일괄 업로드(꼬리 1회). 보관 상한 R+K가 일괄 전송을 가능하게 한다
        "upload_j_care_batched": upload_energy_j(care_bytes, uplink_mbps, tail_per_burst * 1, lte),
        # 전체 업로드가 1시간 안에 끝나려면 처리량 ≥ 비트레이트여야 한다(아니면 대기열이 쌓인다)
        "full_upload_feasible": uplink_mbps * 1e6 / 8.0 * sec >= full_bytes,
    }
    if proc_delta_w is not None:
        e_proc = proc_delta_w * sec
        out["proc_j"] = e_proc
        out["net_j_saved"] = e_full - e_care - e_proc
    else:
        out["proc_j"] = None
        out["net_j_saved"] = None
    return out


def grid(
    bitrates: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    uplinks: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0),
    budgets: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10),
    tails: tuple[int, ...] = (0, 1),
    proc_delta_w: float | None = None,
) -> dict[str, Any]:
    """사전 등록한 감도 범위 전체를 계산한다(docs/42 3절)."""

    rows = [evaluate(b, u, beta, t, proc_delta_w=proc_delta_w) for b in bitrates for u in uplinks for beta in budgets for t in tails]
    return {"lte": asdict(LteParams()), "stream": asdict(StreamParams()), "proc_delta_w": proc_delta_w, "rows": rows}

"""엣지(온디바이스) 트랙: 스트리밍 선별, 다중 장치 분산 선별, 에너지 모델, 실측 키트 지원(docs/41·42)."""

from .fleet import assign_devices, fleet_select_mask, selection_summary
from .streaming import ClipScoreAccumulator, StreamingCARE, stream_select_mask

__all__ = ["ClipScoreAccumulator", "StreamingCARE", "stream_select_mask", "assign_devices", "fleet_select_mask", "selection_summary"]

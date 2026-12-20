"""엣지(온디바이스) 트랙: 스트리밍 선별, 실측 키트 지원(docs/41)."""

from .streaming import ClipScoreAccumulator, StreamingCARE, stream_select_mask

__all__ = ["ClipScoreAccumulator", "StreamingCARE", "stream_select_mask"]

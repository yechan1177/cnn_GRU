from __future__ import annotations

"""에너지 모델 M1(src/vcp/edge/energy.py) 테스트."""

import pytest

from vcp.edge.energy import LteParams, evaluate, grid, upload_energy_j


def test_upload_energy_formula() -> None:
    lte = LteParams()
    # 1 MB를 8 Mbps로: 1초, 전력 (438.39·8 + 1288.04) mW
    e = upload_energy_j(1e6, 8.0, 0, lte)
    assert e == pytest.approx((438.39 * 8 + 1288.04) / 1000.0)
    assert upload_energy_j(1e6, 8.0, 2, lte) == pytest.approx(e + 2 * 1.06004 * 11.576)
    assert upload_energy_j(0, 8.0, 3, lte) == 0.0


@pytest.mark.parametrize("beta", [0.01, 0.02, 0.05, 0.10])
def test_byte_ratio_tracks_budget(beta: float) -> None:
    r = evaluate(2.0, 5.0, beta, 0)
    assert r["byte_ratio"] == pytest.approx(beta, rel=0.01)  # 프리롤 특징은 영상 대비 무시할 만큼 작다
    assert r["upload_energy_ratio"] == pytest.approx(r["byte_ratio"])  # 꼬리 없으면 에너지는 바이트에 비례
    assert r["proc_j"] is None and r["net_j_saved"] is None


def test_tail_and_processing_terms() -> None:
    r0, r1 = evaluate(2.0, 5.0, 0.02, 0), evaluate(2.0, 5.0, 0.02, 1)
    assert r1["upload_j_care"] > r0["upload_j_care"] and r1["upload_j_care_batched"] < r1["upload_j_care"]
    rp = evaluate(2.0, 5.0, 0.02, 0, proc_delta_w=2.0)
    assert rp["net_j_saved"] == pytest.approx(rp["upload_j_saved"] - 7200.0)
    assert len(grid()["rows"]) == 4 * 4 * 4 * 2

"""엣지 점수 경로와 클라우드 점수가 같은지 확인한다(엣지 = 클라우드 선택의 전제).

엣지 경로: 프레임 특징을 하나씩 받아 16프레임 창(deque, 세션 시작은 0 벡터 패딩)을 만들고 ONNX 점수기(학습 가중치 + 보정 온도)를 돌린다.
클라우드 경로: `score_pool`이 저장한 `scores_<domain>.npz`(PyTorch, `window_index` 0 패딩).
풀 에피소드 일부를 엣지 경로로 흘려 확률 최대 절대 오차와 사건 점수 오차를 기록한다. 보드에서도 그대로 돌릴 수 있다.

사용:
    PYTHONPATH=src python scripts/edge/check_score_parity.py --scorer edge_models_trained/scorer_w16.onnx \
        --pool experiments/exp_120_vla_v3/cache/pool_driving --scores experiments/exp_120_vla_v3/cache/scores_driving.npz
"""

from __future__ import annotations

import argparse
import json
import platform
from collections import deque
from pathlib import Path

import numpy as np


def main() -> None:
    import onnxruntime as ort

    from vcp.vla.pool import load_pool

    ap = argparse.ArgumentParser(description="엣지·클라우드 점수 일치 확인")
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--pool", default=None, help="풀 경로(확장자 제외). --fixture가 없을 때 필요")
    ap.add_argument("--scores", default=None)
    ap.add_argument("--fixture", default=None, help="풀 없이 확인할 때 쓰는 고정 자료(npz: X, ep, probs, event_score). 보드용")
    ap.add_argument("--make-fixture", default=None, help="고른 에피소드의 특징·클라우드 점수를 npz로 저장(클라우드에서 한 번)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--providers", default="CPUExecutionProvider")
    ap.add_argument("--tag", default="cloud_xeon4c_cpu")
    ap.add_argument("--out-dir", default="experiments/exp_200_edge/results")
    a = ap.parse_args()

    if a.fixture:
        fx = np.load(a.fixture)
        X, ep = fx["X"].astype(np.float32), fx["ep"]
        s = {"probs": fx["probs"], "event_score": fx["event_score"]}
    else:
        if not (a.pool and a.scores):
            raise SystemExit("--fixture 또는 --pool·--scores가 필요합니다.")
        pool, _ = load_pool(Path(a.pool))
        sc = np.load(a.scores)
        keep = np.isin(pool["ep"], np.unique(pool["ep"])[: a.episodes])
        X, ep = pool["X_v1v2"][keep].astype(np.float32), pool["ep"][keep]
        s = {"probs": sc["probs"][keep], "event_score": sc["event_score"][keep]}
        if a.make_fixture:
            Path(a.make_fixture).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.make_fixture, X=X.astype(np.float32), ep=ep, probs=s["probs"].astype(np.float32), event_score=s["event_score"].astype(np.float32))
    sess = ort.InferenceSession(a.scorer, providers=a.providers.split(","))
    eps = np.unique(ep)[: a.episodes]
    errs, eerrs = [], []
    for g in eps:
        rows = np.where(ep == g)[0]
        win: deque = deque(maxlen=16)
        for t in rows:
            win.append(X[t])
            w = np.stack(list(win), 0)
            if len(w) < 16:
                w = np.concatenate([np.zeros((16 - len(w), w.shape[1]), np.float32), w], 0)
            p = sess.run(None, {"features": w[None]})[0][0]
            errs.append(float(np.abs(p - s["probs"][t]).max()))
            eerrs.append(abs(float(p[2] + p[3]) - float(s["event_score"][t])))
    res = {
        "tag": a.tag,
        "kind": "score_parity",
        "machine": platform.machine(),
        "providers": sess.get_providers(),
        "episodes": int(len(eps)),
        "frames": len(errs),
        "max_abs_prob_err": float(np.max(errs)),
        "max_abs_event_err": float(np.max(eerrs)),
        "p99_abs_prob_err": float(np.percentile(errs, 99)),
    }
    out = Path(a.out_dir) / f"{a.tag}_score_parity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

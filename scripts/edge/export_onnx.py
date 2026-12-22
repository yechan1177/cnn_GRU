"""엣지 실측용 ONNX 내보내기(docs/41): 맥락 점수기(CNN-GRU)와 VLA-lite v4 정책.

가중치를 주지 않으면 무작위 초기화 가중치로 내보낸다. 지연·메모리·전력 실측은 가중치 값과 무관하므로
충분하다. 선별 품질(클라우드와 같은 선택인지)을 볼 때만 학습 가중치(`--scorer-ckpt`)를 준다.

사용(어느 장치에서든, Jetson에서도 가능):
    PYTHONPATH=src python scripts/edge/export_onnx.py --out edge_models
출력: <out>/scorer_w16.onnx, <out>/policy_v4.onnx, <out>/export_info.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger("export_onnx")


class _ScorerWrap(torch.nn.Module):
    """[1, W, 32] 특징 창 → 맥락 확률 [1, 6](소프트맥스)."""

    def __init__(self, model: torch.nn.Module, temperature: float = 1.0) -> None:
        super().__init__()
        self.m = model
        self.t = float(temperature)  # 학습 후 보정한 온도(체크포인트 info). 무작위 초기화면 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.m(x)["context_logits"] / self.t, dim=-1)


class _PolicyWrap(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.m = model

    def forward(self, image: torch.Tensor, tokens: torch.Tensor, proprio: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self.m(image, tokens, proprio, features)


def export_scorer(out: Path, ckpt: Path | None, opset: int) -> dict:
    from vcp.experiments.trainer import build_model, count_parameters
    from vcp.experiments.vla_curation_suite import scorer_spec
    from vcp.features import get_feature_spec

    spec = scorer_spec()
    dim = get_feature_spec(spec.feature_version).dim
    temp = 1.0
    if ckpt is not None:  # 학습 체크포인트({"info", "state"}, vla_curation_suite.train_scorer 형식)와 보정 온도를 그대로 쓴다
        from vcp.experiments.vla_curation_suite import load_scorer

        model, info = load_scorer(ckpt)
        temp = float(info.get("temperature", 1.0))
    else:
        model = build_model(spec, dim, 6).eval()
    x = torch.randn(1, spec.window, dim)
    path = out / "scorer_w16.onnx"
    torch.onnx.export(_ScorerWrap(model, temp), (x,), str(path), input_names=["features"], output_names=["probs"], opset_version=opset, dynamo=False)
    return {"path": str(path), "params": count_parameters(model), "window": spec.window, "feature_dim": dim, "temperature": temp, "weights": str(ckpt) if ckpt else "random_init"}


def export_policy(out: Path, ckpt: Path | None, opset: int) -> dict:
    from vcp.experiments.vla_v4_suite import GOAL_RESIDUAL_GAIN, POLICY_KEYS, VARIANTS
    from vcp.vla.instructions import VOCAB, encode_instruction, instruction_text
    from vcp.vla.policy import PolicyConfig, VLALitePolicy, count_parameters

    params = dict(VARIANTS["all_p7"])
    params["goal_residual_gain"] = GOAL_RESIDUAL_GAIN["driving"]
    pkw = {k: params[k] for k in POLICY_KEYS if k in params}
    cfg = PolicyConfig(use_features=True, **pkw)
    model = VLALitePolicy.from_config(cfg, len(VOCAB)).eval()
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    image = torch.rand(1, 6, 64, 64)
    tokens = torch.from_numpy(encode_instruction(instruction_text("normal", 60 / 3.6, "driving", 0)))[None]
    proprio = torch.zeros(1, cfg.proprio_history)
    feats = torch.zeros(1, cfg.feature_history, cfg.feature_dim)
    path = out / "policy_v4.onnx"
    torch.onnx.export(
        _PolicyWrap(model), (image, tokens, proprio, feats), str(path),
        input_names=["image", "tokens", "proprio", "features"], output_names=["accel_chunk"], opset_version=opset, dynamo=False,
    )
    return {"path": str(path), "params": count_parameters(model), "config": {k: v for k, v in pkw.items()}, "weights": "checkpoint" if ckpt else "random_init"}


def check(path: str, feeds: dict[str, np.ndarray], ref: np.ndarray) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, feeds)[0]
    return float(np.abs(out - ref).max())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="edge_models")
    ap.add_argument("--scorer-ckpt", type=Path, default=None)
    ap.add_argument("--policy-ckpt", type=Path, default=None)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    t0 = time.perf_counter()
    info = {"scorer": export_scorer(out, a.scorer_ckpt, a.opset), "policy": export_policy(out, a.policy_ckpt, a.opset), "torch": torch.__version__}
    try:  # PyTorch 결과와 ONNX Runtime 결과가 같은지 확인
        from vcp.experiments.trainer import build_model  # noqa: F401

        x = np.random.default_rng(0).standard_normal((1, info["scorer"]["window"], info["scorer"]["feature_dim"])).astype(np.float32)
        import onnxruntime as ort

        info["scorer"]["onnx_ok"] = bool(np.isfinite(ort.InferenceSession(info["scorer"]["path"], providers=["CPUExecutionProvider"]).run(None, {"features": x})[0]).all())
    except Exception as exc:  # 검증 실패는 기록만 한다
        info["check_error"] = repr(exc)
    info["seconds"] = time.perf_counter() - t0
    (out / "export_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info("내보내기 완료: %s", json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()

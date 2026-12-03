"""CPU regression tests for bilateral mirroring of clocked RDK_Dino kick ONNX policies."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts/mirror_rdk_dino_kick_onnx.py"
REPO_RIGHT_ONNX = ROOT / "training/rdk_dino/policies/ball_kick_right.onnx"
REPO_LEFT_ONNX = ROOT / "training/rdk_dino/policies/ball_kick_left.onnx"


def _load_mirror_module():
    spec = importlib.util.spec_from_file_location("mirror_rdk_dino_kick_onnx", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mirror_kick_onnx_right_to_left_and_roundtrip(tmp_path):
    mod = _load_mirror_module()
    left_out = tmp_path / "mirrored_left.onnx"
    roundtrip_out = tmp_path / "roundtrip_right.onnx"

    stats_l = mod.mirror_kick_onnx(REPO_RIGHT_ONNX, left_out)
    assert stats_l["hip_index"] == 8.0
    assert stats_l["max_act_diff"] < 1e-5
    assert stats_l["max_h_diff"] < 1e-6

    ref_meta = ort.InferenceSession(str(REPO_LEFT_ONNX), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    got_meta = ort.InferenceSession(str(left_out), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    assert set(got_meta) == set(ref_meta)
    assert got_meta["kicking_foot"] == "left"
    assert got_meta["policy_joint_reference"] == ref_meta["policy_joint_reference"]
    assert got_meta["default_joint_pos"] == ref_meta["default_joint_pos"]

    stats_r = mod.mirror_kick_onnx(left_out, roundtrip_out)
    assert stats_r["hip_index"] == 17.0
    assert stats_r["max_act_diff"] < 1e-5

    src = mod.KickPolicySession(ort.InferenceSession(str(REPO_RIGHT_ONNX), providers=["CPUExecutionProvider"]))
    rt = mod.KickPolicySession(ort.InferenceSession(str(roundtrip_out), providers=["CPUExecutionProvider"]))
    rng = np.random.default_rng(7)
    for _ in range(30):
        obs = rng.normal(0.0, 0.3, size=(61,)).astype(np.float32)
        obs[3:6] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        assert np.max(np.abs(src.act(obs) - rt.act(obs))) < 1e-5
        assert np.max(np.abs(src.h - rt.h)) < 1e-6

"""Algebraically mirror an RDK_Dino clocked ball-kick ONNX across left/right feet."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mjlab_microduck.rdk_dino.tasks.kick_policy import KickPolicySession, attach_clock
from mjlab_microduck.rdk_dino.tasks.kick_sequence_ppo import CLOCK_KEY, inspect_controlled_optimizer_clock
from mjlab_microduck.tasks.symmetry import _JOINT_PERM, _JOINT_SIGN, _OBS_PERM, _OBS_SIGN

EXPECTED_JOINT_NAMES = (
    "left_hip_yaw,left_hip_roll,left_hip_pitch,left_knee,left_ankle,"
    "neck_pitch,head_pitch,head_yaw,head_roll,"
    "right_hip_yaw,right_hip_roll,right_hip_pitch,right_knee,right_ankle"
)
EXPECTED_OBS_NAMES = (
    "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,"
    "command,head_command,body_command"
)


def _symmetry_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    obs_perm = np.asarray(_OBS_PERM, dtype=np.int64)
    obs_sign = np.asarray(_OBS_SIGN, dtype=np.float32)
    j_perm = np.asarray(_JOINT_PERM, dtype=np.int64)
    j_sign = np.asarray(_JOINT_SIGN, dtype=np.float32)
    # Involution & phase-clock invariants required for exact algebraic mirroring.
    if not np.array_equal(obs_perm[obs_perm], np.arange(61, dtype=np.int64)):
        raise ValueError("Observation permutation must be an involution")
    if not np.array_equal(obs_sign[obs_perm], obs_sign):
        raise ValueError("Observation signs must commute with observation permutation")
    if int(obs_perm[48]) != 48 or float(obs_sign[48]) != 1.0:
        raise ValueError("Kick phase slot obs[48] must remain invariant under mirroring")
    if not np.array_equal(j_perm[j_perm], np.arange(14, dtype=np.int64)):
        raise ValueError("Joint permutation must be an involution")
    if not np.array_equal(j_sign[j_perm], j_sign):
        raise ValueError("Joint signs must commute with joint permutation")
    return obs_perm, obs_sign, j_perm, j_sign


def _critic_symmetry_arrays() -> tuple[np.ndarray, np.ndarray]:
    """80D critic observation permutation and sign table matching RDK_Dino ball-kick critic."""
    j_perm = list(_JOINT_PERM)
    j_sign = list(_JOINT_SIGN)
    critic_perm = np.asarray(
        [0, 1, 2]                           # base_lin_vel
        + [3, 4, 5]                         # base_ang_vel
        + [6, 7, 8]                         # projected_gravity
        + [9 + j for j in j_perm]           # joint_pos (14)
        + [23 + j for j in j_perm]          # joint_vel (14)
        + [37 + j for j in j_perm]          # actions (14)
        + [51, 52, 53]                      # command (phase at 51)
        + [55, 54]                          # foot_air_time (left <-> right)
        + [57, 56]                          # foot_contact (left <-> right)
        + [61, 62, 63, 58, 59, 60]          # foot_contact_forces (left[3] <-> right[3])
        + [64, 65, 66, 67]                  # head_command (4)
        + [68, 69, 70, 71, 72, 73]          # body_command (6)
        + [74, 75, 76]                      # ball_position in base frame (3)
        + [77, 78, 79],                     # ball_velocity in base frame (3)
        dtype=np.int64,
    )
    critic_sign = np.asarray(
        [1.0, -1.0, 1.0]                    # base_lin_vel: negate vy
        + [-1.0, 1.0, -1.0]                 # base_ang_vel: negate roll, yaw
        + [1.0, -1.0, 1.0]                  # projected_gravity: negate gy
        + j_sign                            # joint_pos
        + j_sign                            # joint_vel
        + j_sign                            # actions
        + [1.0, -1.0, -1.0]                 # command (phase stays +1)
        + [1.0, 1.0]                        # foot_air_time
        + [1.0, 1.0]                        # foot_contact
        + [1.0, -1.0, 1.0, 1.0, -1.0, 1.0]  # foot_contact_forces: swap feet, negate fy
        + [1.0, 1.0, -1.0, -1.0]            # head_command
        + [1.0, -1.0, 1.0, -1.0, 1.0, -1.0] # body_command
        + [1.0, -1.0, 1.0]                  # ball_position: negate y
        + [1.0, -1.0, 1.0],                 # ball_velocity: negate vy
        dtype=np.float32,
    )
    if critic_perm.shape != (80,) or critic_sign.shape != (80,):
        raise ValueError("Critic symmetry tables must have length 80")
    if not np.array_equal(critic_perm[critic_perm], np.arange(80, dtype=np.int64)):
        raise ValueError("Critic permutation must be an involution")
    if not np.array_equal(critic_sign[critic_perm], critic_sign):
        raise ValueError("Critic signs must commute with critic permutation")
    return critic_perm, critic_sign


def _transform_param_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    obs_perm: torch.Tensor,
    obs_sign: torch.Tensor,
    j_perm: torch.Tensor,
    j_sign: torch.Tensor,
    c_perm: torch.Tensor,
    c_sign: torch.Tensor,
    apply_sign: bool,
) -> torch.Tensor:
    out = tensor.clone()
    if name == "actor.mlp.0.weight":
        out = out[:, obs_perm]
        if apply_sign:
            out = out * obs_sign[None, :].to(out.dtype)
    elif name == "actor.mlp.6.weight":
        out = out[j_perm, :]
        if apply_sign:
            out = out * j_sign[:, None].to(out.dtype)
    elif name == "actor.mlp.6.bias":
        out = out[j_perm]
        if apply_sign:
            out = out * j_sign.to(out.dtype)
    elif name == "actor.distribution.std_param":
        out = out[j_perm]
    elif name == "critic.mlp.0.weight":
        out = out[:, c_perm]
        if apply_sign:
            out = out * c_sign[None, :].to(out.dtype)
    return out


def mirror_kick_checkpoint(source_path: Path, output_path: Path) -> dict[str, str | int]:
    """Algebraically mirror a full RDK_Dino kick .pt checkpoint (actor, critic, normalizers, Adam)."""
    obs_perm_np, obs_sign_np, j_perm_np, j_sign_np = _symmetry_arrays()
    c_perm_np, c_sign_np = _critic_symmetry_arrays()
    obs_perm = torch.from_numpy(obs_perm_np)
    obs_sign = torch.from_numpy(obs_sign_np)
    j_perm = torch.from_numpy(j_perm_np)
    j_sign = torch.from_numpy(j_sign_np)
    c_perm = torch.from_numpy(c_perm_np)
    c_sign = torch.from_numpy(c_sign_np)

    saved = torch.load(source_path, map_location="cpu", weights_only=False)
    infos = deepcopy(saved.get("infos") or {})
    source_foot = infos.get("kicking_foot")
    if source_foot not in ("left", "right"):
        raise ValueError(f"Unsupported checkpoint kicking_foot: {source_foot!r}")
    target_foot = "left" if source_foot == "right" else "right"

    mirrored = deepcopy(saved)
    actor_sd = mirrored["actor_state_dict"]
    critic_sd = mirrored["critic_state_dict"]
    if tuple(actor_sd["obs_normalizer._mean"].shape) != (1, 61):
        raise ValueError(f"Expected 61D actor normalizer, got {tuple(actor_sd['obs_normalizer._mean'].shape)}")
    if tuple(critic_sd["obs_normalizer._mean"].shape) != (1, 80):
        raise ValueError(f"Expected 80D critic normalizer, got {tuple(critic_sd['obs_normalizer._mean'].shape)}")

    # Mirror actor & critic normalizers (mean flips sign; var & std permute only).
    actor_sd["obs_normalizer._mean"] = actor_sd["obs_normalizer._mean"][:, obs_perm] * obs_sign[None, :]
    actor_sd["obs_normalizer._var"] = actor_sd["obs_normalizer._var"][:, obs_perm]
    actor_sd["obs_normalizer._std"] = actor_sd["obs_normalizer._std"][:, obs_perm]
    critic_sd["obs_normalizer._mean"] = critic_sd["obs_normalizer._mean"][:, c_perm] * c_sign[None, :]
    critic_sd["obs_normalizer._var"] = critic_sd["obs_normalizer._var"][:, c_perm]
    critic_sd["obs_normalizer._std"] = critic_sd["obs_normalizer._std"][:, c_perm]

    # Mirror actor & critic MLP + std parameters.
    for role, sd in (("actor", actor_sd), ("critic", critic_sd)):
        for key, value in list(sd.items()):
            if key.startswith("obs_normalizer."):
                continue
            sd[key] = _transform_param_tensor(
                f"{role}.{key}",
                value,
                obs_perm=obs_perm,
                obs_sign=obs_sign,
                j_perm=j_perm,
                j_sign=j_sign,
                c_perm=c_perm,
                c_sign=c_sign,
                apply_sign=True,
            )

    # Mirror Adam moments (exp_avg flips sign with grad; exp_avg_sq permutes only).
    param_names = [
        f"{role}.{key}"
        for role, sd in (("actor", actor_sd), ("critic", critic_sd))
        for key in sd
        if not key.startswith("obs_normalizer.")
    ]
    opt_sd = mirrored["optimizer_state_dict"]
    param_ids = [pid for grp in opt_sd["param_groups"] for pid in grp["params"]]
    if len(param_ids) != len(param_names):
        raise ValueError(f"Optimizer parameter count mismatch: {len(param_ids)} vs {len(param_names)}")
    for pid, pname in zip(param_ids, param_names, strict=True):
        state = opt_sd["state"].get(pid)
        if state is None:
            continue
        state["exp_avg"] = _transform_param_tensor(
            pname,
            state["exp_avg"],
            obs_perm=obs_perm,
            obs_sign=obs_sign,
            j_perm=j_perm,
            j_sign=j_sign,
            c_perm=c_perm,
            c_sign=c_sign,
            apply_sign=True,
        )
        state["exp_avg_sq"] = _transform_param_tensor(
            pname,
            state["exp_avg_sq"],
            obs_perm=obs_perm,
            obs_sign=obs_sign,
            j_perm=j_perm,
            j_sign=j_sign,
            c_perm=c_perm,
            c_sign=c_sign,
            apply_sign=False,
        )

    infos["kicking_foot"] = target_foot
    infos["mirrored_seed_from"] = str(source_path.name)
    mirrored["infos"] = infos

    if CLOCK_KEY in mirrored:
        steps_per_update = int(mirrored[CLOCK_KEY]["steps_per_update"])
        inspect_controlled_optimizer_clock(mirrored, int(mirrored["iter"]) + 1, steps_per_update)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mirrored, output_path)
    return {"source_foot": source_foot, "target_foot": target_foot, "iter": int(mirrored["iter"])}


def _parse_csv_floats(value: str) -> np.ndarray:
    return np.asarray([float(item) for item in value.split(",") if item.strip()], dtype=np.float64)


def _validate_metadata(metadata: dict[str, str], j_perm: np.ndarray, j_sign: np.ndarray) -> str:
    source_foot = metadata.get("kicking_foot")
    if source_foot not in ("left", "right"):
        raise ValueError(f"Unsupported source kicking_foot metadata: {source_foot!r}")
    if metadata.get("joint_names") != EXPECTED_JOINT_NAMES:
        raise ValueError(f"Unexpected joint_names layout: {metadata.get('joint_names')!r}")
    if metadata.get("observation_names") != EXPECTED_OBS_NAMES:
        raise ValueError(f"Unexpected observation_names layout: {metadata.get('observation_names')!r}")
    for key in ("default_joint_pos", "policy_joint_reference"):
        raw = metadata.get(key)
        if not raw:
            raise ValueError(f"Missing required metadata key: {key}")
        vec = _parse_csv_floats(raw)
        if vec.shape != (14,):
            raise ValueError(f"Expected 14 values for {key}, got shape {vec.shape}")
        sym_err = float(np.max(np.abs(vec[j_perm] * j_sign - vec)))
        if sym_err > 1e-6:
            raise ValueError(f"{key} is not bilaterally symmetric (max error {sym_err:.3e})")
    scale = _parse_csv_floats(metadata.get("action_scale", "1.0"))
    if scale.size == 14:
        if not np.allclose(scale[j_perm], scale, atol=1e-6):
            raise ValueError("Per-joint action_scale is not bilaterally symmetric")
    elif scale.size != 1:
        raise ValueError(f"Unexpected action_scale length: {scale.size}")
    return source_foot


def _strip_completion_wrapper(model: onnx.ModelProto) -> None:
    graph = model.graph
    actor_nodes = [node for node in graph.node if not node.name.startswith("completion_")]
    if not actor_nodes:
        raise ValueError("No actor nodes remained after stripping completion wrapper")
    rewired = False
    for node in actor_nodes:
        for idx, name in enumerate(node.input):
            if name == "conditioned_obs":
                node.input[idx] = "obs"
                rewired = True
    if not rewired:
        raise ValueError("Expected clocked kick ONNX feeding 'conditioned_obs' into actor")

    del graph.node[:]
    graph.node.extend(actor_nodes)

    actor_inits = [init for init in graph.initializer if not init.name.startswith("completion_")]
    del graph.initializer[:]
    graph.initializer.extend(actor_inits)
    del graph.value_info[:]

    del graph.input[:]
    graph.input.append(helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 61]))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 14]))


def _gemm_trans_b(node: onnx.NodeProto) -> int:
    for attr in node.attribute:
        if attr.name == "transB":
            return int(helper.get_attribute_value(attr))
    return 0


def _mirror_actor_weights(
    model: onnx.ModelProto,
    obs_perm: np.ndarray,
    obs_sign: np.ndarray,
    j_perm: np.ndarray,
    j_sign: np.ndarray,
) -> None:
    graph = model.graph
    inits = {init.name: init for init in graph.initializer}

    # Trace input side: obs -> Sub(mean) -> Div(std) -> Gemm(W0, b0)
    obs_consumers = [n for n in graph.node if "obs" in n.input]
    if len(obs_consumers) != 1 or obs_consumers[0].op_type != "Sub":
        raise ValueError(f"Expected single Sub normalizer on 'obs', found {[n.op_type for n in obs_consumers]}")
    sub_node = obs_consumers[0]
    if sub_node.input[0] != "obs" or sub_node.input[1] not in inits:
        raise ValueError(f"Unexpected normalizer Sub inputs: {list(sub_node.input)}")
    mean_name = sub_node.input[1]

    sub_out = sub_node.output[0]
    div_consumers = [n for n in graph.node if sub_out in n.input]
    if len(div_consumers) != 1 or div_consumers[0].op_type != "Div":
        raise ValueError(f"Expected single Div normalizer after Sub, found {[n.op_type for n in div_consumers]}")
    div_node = div_consumers[0]
    if div_node.input[0] != sub_out or div_node.input[1] not in inits:
        raise ValueError(f"Unexpected normalizer Div inputs: {list(div_node.input)}")
    std_name = div_node.input[1]

    div_out = div_node.output[0]
    first_consumers = [n for n in graph.node if div_out in n.input]
    if len(first_consumers) != 1 or first_consumers[0].op_type != "Gemm":
        raise ValueError(f"Expected single Gemm layer after normalizer, found {[n.op_type for n in first_consumers]}")
    first_gemm = first_consumers[0]
    if first_gemm.input[0] != div_out or first_gemm.input[1] not in inits:
        raise ValueError(f"Unexpected first Gemm inputs: {list(first_gemm.input)}")
    if _gemm_trans_b(first_gemm) != 1:
        raise ValueError("Expected transB=1 on first actor Gemm")
    w0_name = first_gemm.input[1]

    # Trace output side: final Gemm(W_out, b_out) -> actions
    action_producers = [n for n in graph.node if "actions" in n.output]
    if len(action_producers) != 1 or action_producers[0].op_type != "Gemm":
        raise ValueError(f"Expected single Gemm producing 'actions', found {[n.op_type for n in action_producers]}")
    last_gemm = action_producers[0]
    if _gemm_trans_b(last_gemm) != 1:
        raise ValueError("Expected transB=1 on final actor Gemm")
    w_out_name = last_gemm.input[1]
    b_out_name = last_gemm.input[2] if len(last_gemm.input) >= 3 else None
    if w_out_name not in inits or (b_out_name is not None and b_out_name not in inits):
        raise ValueError(f"Missing final Gemm initializers: {list(last_gemm.input)}")

    mean = numpy_helper.to_array(inits[mean_name]).astype(np.float32, copy=True)
    std = numpy_helper.to_array(inits[std_name]).astype(np.float32, copy=True)
    w0 = numpy_helper.to_array(inits[w0_name]).astype(np.float32, copy=True)
    w_out = numpy_helper.to_array(inits[w_out_name]).astype(np.float32, copy=True)

    if mean.shape not in ((1, 61), (61,)) or std.shape != mean.shape:
        raise ValueError(f"Unexpected normalizer shapes: mean={mean.shape}, std={std.shape}")
    if np.any(std <= 0.0):
        raise ValueError("Normalizer std contains non-positive values")
    if w0.ndim != 2 or w0.shape[1] != 61:
        raise ValueError(f"Unexpected first Gemm weight shape: {w0.shape}")
    if w_out.ndim != 2 or w_out.shape[0] != 14:
        raise ValueError(f"Unexpected final Gemm weight shape: {w_out.shape}")

    mean_mir = (mean[..., obs_perm] * obs_sign).astype(np.float32)
    std_mir = std[..., obs_perm].astype(np.float32)
    w0_mir = (w0[:, obs_perm] * obs_sign[None, :]).astype(np.float32)
    w_out_mir = (w_out[j_perm, :] * j_sign[:, None]).astype(np.float32)

    replacements: dict[str, np.ndarray] = {
        mean_name: mean_mir,
        std_name: std_mir,
        w0_name: w0_mir,
        w_out_name: w_out_mir,
    }
    if b_out_name is not None:
        b_out = numpy_helper.to_array(inits[b_out_name]).astype(np.float32, copy=True)
        if b_out.shape != (14,):
            raise ValueError(f"Unexpected final Gemm bias shape: {b_out.shape}")
        replacements[b_out_name] = (b_out[j_perm] * j_sign).astype(np.float32)

    for idx, init in enumerate(graph.initializer):
        if init.name in replacements:
            graph.initializer[idx].CopyFrom(numpy_helper.from_array(replacements[init.name], name=init.name))


def verify_mirrored_onnx(source_path: Path, target_path: Path, n_random: int = 200, traj_steps: int = 60) -> dict[str, float]:
    obs_perm, obs_sign, j_perm, j_sign = _symmetry_arrays()
    src_sess = KickPolicySession(ort.InferenceSession(str(source_path), providers=["CPUExecutionProvider"]))
    dst_sess = KickPolicySession(ort.InferenceSession(str(target_path), providers=["CPUExecutionProvider"]))

    src_meta = src_sess.get_modelmeta().custom_metadata_map
    dst_meta = dst_sess.get_modelmeta().custom_metadata_map
    expected_foot = "left" if src_meta["kicking_foot"] == "right" else "right"
    expected_hip = 8 if expected_foot == "left" else 17
    if dst_meta.get("kicking_foot") != expected_foot:
        raise AssertionError(f"Expected kicking_foot={expected_foot}, got {dst_meta.get('kicking_foot')}")
    if dst_sess.hip_index != expected_hip:
        raise AssertionError(f"Expected hip_index={expected_hip}, got {dst_sess.hip_index}")

    # Metadata parity check (all keys identical except kicking_foot).
    src_other = {k: v for k, v in src_meta.items() if k != "kicking_foot"}
    dst_other = {k: v for k, v in dst_meta.items() if k != "kicking_foot"}
    if src_other != dst_other:
        diff_keys = sorted(set(src_other) ^ set(dst_other) | {k for k in src_other if src_other.get(k) != dst_other.get(k)})
        raise AssertionError(f"Unexpected metadata differences: {diff_keys}")

    rng = np.random.default_rng(42)
    max_act_diff = 0.0
    max_h_diff = 0.0

    # 1. Single-step check across diverse random obs and clock states (running & done).
    for i in range(n_random):
        obs = rng.normal(0.0, 0.5, size=(61,)).astype(np.float32)
        obs[3:6] = np.array([0.02 * rng.normal(), 0.02 * rng.normal(), -1.0], dtype=np.float32)
        obs[3:6] /= np.linalg.norm(obs[3:6])
        h_dst = np.array(
            [[[float(i % 105), float(rng.uniform(-0.4, 0.4)), float(i % 2), float(i % 2), float(i % 5 == 0)]]],
            dtype=np.float32,
        )
        h_src = h_dst.copy()
        h_src[0, 0, 1] = -h_dst[0, 0, 1]  # mirrored hip pitch has opposite sign
        c_zero = np.zeros((1, 1, 5), dtype=np.float32)

        src_sess.h, src_sess.c = h_src.copy(), c_zero.copy()
        dst_sess.h, dst_sess.c = h_dst.copy(), c_zero.copy()

        act_dst = dst_sess.act(obs)
        act_src = src_sess.act(obs[obs_perm] * obs_sign)
        act_ref = act_src[j_perm] * j_sign

        max_act_diff = max(max_act_diff, float(np.max(np.abs(act_dst - act_ref))))
        h_ref = src_sess.h.copy()
        h_ref[0, 0, 1] = -h_ref[0, 0, 1]
        max_h_diff = max(max_h_diff, float(np.max(np.abs(dst_sess.h - h_ref))))
        if not np.allclose(dst_sess.c, 0.0) or not np.allclose(src_sess.c, 0.0):
            raise AssertionError("Non-zero c_out detected")

    # 2. Multi-step recurrent rollout crossing excursion (>= 15 deg) -> quiet HOME -> done -> post-done.
    src_sess.reset()
    dst_sess.reset()
    for step in range(traj_steps):
        obs = np.zeros((61,), dtype=np.float32)
        obs[5] = -1.0
        if 5 <= step <= 20:
            obs[expected_hip] = np.float32(0.45 * np.sin((step - 5) / 15.0 * np.pi))
            obs[20:34] = rng.normal(0.0, 1.5, size=(14,)).astype(np.float32)
        elif step > 20:
            obs[6:20] = rng.normal(0.0, 0.03, size=(14,)).astype(np.float32)
            obs[20:34] = rng.normal(0.0, 0.05, size=(14,)).astype(np.float32)
        obs[0:3] = rng.normal(0.0, 0.04, size=(3,)).astype(np.float32)
        obs[34:48] = rng.normal(0.0, 0.2, size=(14,)).astype(np.float32)

        act_dst = dst_sess.act(obs)
        act_src = src_sess.act(obs[obs_perm] * obs_sign)
        act_ref = act_src[j_perm] * j_sign
        max_act_diff = max(max_act_diff, float(np.max(np.abs(act_dst - act_ref))))
        h_ref = src_sess.h.copy()
        h_ref[0, 0, 1] = -h_ref[0, 0, 1]
        max_h_diff = max(max_h_diff, float(np.max(np.abs(dst_sess.h - h_ref))))
        if dst_sess.completed != src_sess.completed:
            raise AssertionError(f"Completion mismatch at step {step}: dst={dst_sess.completed}, src={src_sess.completed}")

    if not dst_sess.completed:
        raise AssertionError("Synthetic recurrent trajectory did not trigger completion")
    if max_act_diff > 1e-5 or max_h_diff > 1e-6:
        raise AssertionError(f"Mirror equivalence exceeded tolerance: max_act_diff={max_act_diff:.3e}, max_h_diff={max_h_diff:.3e}")

    return {"max_act_diff": max_act_diff, "max_h_diff": max_h_diff, "hip_index": float(dst_sess.hip_index)}


def mirror_kick_onnx(source_path: Path, output_path: Path) -> dict[str, float]:
    obs_perm, obs_sign, j_perm, j_sign = _symmetry_arrays()
    model = onnx.load(str(source_path))
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    source_foot = _validate_metadata(metadata, j_perm, j_sign)
    target_foot = "left" if source_foot == "right" else "right"

    _strip_completion_wrapper(model)
    _mirror_actor_weights(model, obs_perm, obs_sign, j_perm, j_sign)

    metadata["kicking_foot"] = target_foot
    helper.set_model_props(model, metadata)
    attach_clock(model)
    onnx.checker.check_model(model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    return verify_mirrored_onnx(source_path, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Source clocked RDK_Dino kick ONNX or .pt checkpoint")
    parser.add_argument("output", type=Path, help="Destination mirrored kick ONNX or .pt checkpoint")
    args = parser.parse_args()

    if args.source.suffix == ".pt":
        info = mirror_kick_checkpoint(args.source, args.output)
        print(
            f"Exported mirrored checkpoint -> {args.output}\n"
            f"  {info['source_foot']} -> {info['target_foot']} (iter={info['iter']})"
        )
        return

    stats = mirror_kick_onnx(args.source, args.output)
    print(
        f"Exported mirrored ONNX -> {args.output}\n"
        f"  verified max_act_diff={stats['max_act_diff']:.3e}, "
        f"max_h_diff={stats['max_h_diff']:.3e}, hip_index={int(stats['hip_index'])}"
    )


if __name__ == "__main__":
    main()

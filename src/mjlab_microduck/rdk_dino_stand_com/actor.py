"""RDK_Dino 从零起身配方 v2 的决断式双侧承诺策略与单图 ONNX 导出器。

架构行为：
- 由观测第 4 维（projected_gravity_b[:, 1]，左侧低 > 0、右侧低 < 0）驱动倒地期光滑决断门控：
    side_commit = smooth_gate(gy, origin=0.009, slope=60.0)
- 同时由观测第 5 维（-projected_gravity_b[:, 2]，直立 ≈ 1、倒地 ≈ 0）驱动直立等变融合：
    upright = smooth_gate(-gz, origin=0.55, slope=3.3333333)
    side    = side_commit * (1 - upright) + 0.5 * upright
- 倒地/仰卧（-gz <= 0.55，倾角 >= 56.6°）：upright == 0 → 100% 沿用 [+0.52°, +1.47°] 窄承诺门控：
  - gy <= +0.52°（含 0° 平仰卧与全部右倾）→ 100% native，锚定右翻破僵且无内部反转；
  - gy >= +1.47°（全部 >= 1.5° 左倾）→ 100% reflected，精确双侧权重共享；
- 直立站稳（-gz >= 0.85，倾角 <= 31.8°）：upright == 1 → side == 0.5 → 精确严格左右等变
  0.5 * (native + reflected)，彻底消除直立微晃跨过 +0.5°..+1.5° 时的髋侧摆跳变与脚踝不对称偏置；
- update_normalization 仍同步喂入 [raw, M_o(raw)]，保持观测归一化统计量严格左右对称；
- 保持标准 61 维观测 → 14 路舵机动作单图 ONNX，直接兼容 RdkDinoOnPolicyRunner 与实机运行时。
"""

from __future__ import annotations

from copy import deepcopy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.utils import unpad_trajectories
from torch import nn

from mjlab_microduck.tasks.symmetry import (
    _JOINT_PERM,
    _JOINT_SIGN,
    _OBS_PERM,
    _OBS_SIGN,
)

ARCHITECTURE = "rdk_dino_stand_com_commit_v2"
ACTOR_OBS_DIM = 61
ACTION_DIM = 14
GRAVITY_Y_OBS_IDX = 4
GRAVITY_Z_OBS_IDX = 5
COMMIT_GATE_ORIGIN = 0.009  # ~+0.52 deg: flat supine (0 deg) and all right-tilted -> 100% native
COMMIT_GATE_SLOPE = 60.0    # smooth ramp over gy in [+0.009, +0.0257] (~+0.52 deg .. +1.47 deg)
UPRIGHT_BLEND_ORIGIN = 0.55  # -gz <= 0.55 (tilt >= 56.6 deg) -> 100% commit gate
UPRIGHT_BLEND_SLOPE = 1.0 / (0.85 - 0.55)  # smooth ramp over -gz in [0.55, 0.85] -> exact equivariance while standing


def smooth_gate(value: torch.Tensor, origin: float, slope: float) -> torch.Tensor:
    """C1 光滑单调门控：value <= origin 输出 0，value >= origin + 1/slope 输出 1。"""
    t = torch.clamp((value - origin) * slope, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class EquivariantMap(nn.Module):
    """缓存 61 维观测与 14 维动作的左右镜像置换和符号表（非持久化 buffer）。"""

    def __init__(self) -> None:
        super().__init__()
        if len(_OBS_PERM) != ACTOR_OBS_DIM or len(_OBS_SIGN) != ACTOR_OBS_DIM:
            raise ValueError("左右镜像映射需要完整的 61 维观测通道表")
        if len(_JOINT_PERM) != ACTION_DIM or len(_JOINT_SIGN) != ACTION_DIM:
            raise ValueError("左右镜像映射需要完整的 14 维动作通道表")
        self.register_buffer("obs_ids", torch.tensor(_OBS_PERM, dtype=torch.long), persistent=False)
        self.register_buffer("obs_sign", torch.tensor(_OBS_SIGN, dtype=torch.float32), persistent=False)
        self.register_buffer("act_ids", torch.tensor(_JOINT_PERM, dtype=torch.long), persistent=False)
        self.register_buffer("act_sign", torch.tensor(_JOINT_SIGN, dtype=torch.float32), persistent=False)

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """对 61 维观测做矢状面左右镜像，满足两次镜像为恒等映射。"""
        return obs.index_select(-1, self.obs_ids) * self.obs_sign.to(dtype=obs.dtype)

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """将镜像分支输出的 14 维关节目标增量映射回原左右坐标系。"""
        return actions.index_select(-1, self.act_ids) * self.act_sign.to(dtype=actions.dtype)


class BilateralCommitStandExport(nn.Module):
    """独立导出模块，将对称归一化、共享 MLP 与决断式双侧门控封入单张确定性 ONNX 图。"""

    is_recurrent = False
    input_names = ["obs"]
    output_names = ["actions"]

    def __init__(self, actor: "BilateralCommitStandActor") -> None:
        super().__init__()
        self.obs_normalizer = deepcopy(actor.obs_normalizer)
        self.mlp = deepcopy(actor.mlp)
        self.mapping = deepcopy(actor.mapping)
        self.deterministic_output = actor.distribution.as_deterministic_output_module()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        mirrored = self.mapping.mirror_obs(obs)
        native = self.mlp(self.obs_normalizer(obs))
        reflected = self.mapping.mirror_actions(self.mlp(self.obs_normalizer(mirrored)))
        side_commit = smooth_gate(
            obs[..., GRAVITY_Y_OBS_IDX : GRAVITY_Y_OBS_IDX + 1],
            COMMIT_GATE_ORIGIN,
            COMMIT_GATE_SLOPE,
        )
        upright = smooth_gate(
            -obs[..., GRAVITY_Z_OBS_IDX : GRAVITY_Z_OBS_IDX + 1],
            UPRIGHT_BLEND_ORIGIN,
            UPRIGHT_BLEND_SLOPE,
        )
        side = side_commit * (1.0 - upright) + 0.5 * upright
        mean = native * (1.0 - side) + reflected * side
        return self.deterministic_output(mean)

    def get_dummy_inputs(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, ACTOR_OBS_DIM),)

    @torch.jit.export
    def reset(self) -> None:
        pass


class BilateralCommitStandActor(MLPModel):
    """决断式双侧承诺高斯策略网络，兼容 RdkDinoOnPolicyRunner 与标准 PPO。"""

    recipe_name = ARCHITECTURE

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (
            self.obs_dim != ACTOR_OBS_DIM
            or self.distribution is None
            or self.distribution.input_dim != ACTION_DIM
        ):
            raise ValueError("BilateralCommitStandActor 要求 61 维 actor 观测与 14 维高斯动作分布")
        self.mapping = EquivariantMap()

    def _raw_obs(self, obs) -> torch.Tensor:
        return torch.cat([obs[name] for name in self.obs_groups], dim=-1)

    def update_normalization(self, obs) -> None:
        """同时用原始观测与镜像观测更新归一化器，保证统计量严格左右对称。"""
        if not self.obs_normalization:
            return
        raw = self._raw_obs(obs)
        mirrored = self.mapping.mirror_obs(raw)
        self.obs_normalizer.update(torch.cat((raw, mirrored), dim=0))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        del hidden_state
        if masks is not None:
            obs = unpad_trajectories(obs, masks)
        raw = self._raw_obs(obs)
        mirrored = self.mapping.mirror_obs(raw)
        native = self.mlp(self.obs_normalizer(raw))
        reflected = self.mapping.mirror_actions(self.mlp(self.obs_normalizer(mirrored)))
        side_commit = smooth_gate(
            raw[..., GRAVITY_Y_OBS_IDX : GRAVITY_Y_OBS_IDX + 1],
            COMMIT_GATE_ORIGIN,
            COMMIT_GATE_SLOPE,
        )
        upright = smooth_gate(
            -raw[..., GRAVITY_Z_OBS_IDX : GRAVITY_Z_OBS_IDX + 1],
            UPRIGHT_BLEND_ORIGIN,
            UPRIGHT_BLEND_SLOPE,
        )
        side = side_commit * (1.0 - upright) + 0.5 * upright
        mean = native * (1.0 - side) + reflected * side
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mean)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        del verbose
        return BilateralCommitStandExport(self)

    def as_jit(self) -> nn.Module:
        return BilateralCommitStandExport(self)

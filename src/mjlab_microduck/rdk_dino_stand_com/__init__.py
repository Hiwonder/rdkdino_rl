"""RDK_Dino 综合从零起身站立配方 v2（rdk_dino_stand_com）。

在 v1 基础上针对实机仰卧对称死锁与侧卧硬顶弹射完成结构性修复：
1. 决断式双侧承诺架构（BilateralCommitStandActor + 对称归一化）：
   - gy <= +0.035（<= +2.0°，含平仰卧 0° 及全右倾）100% 走原生分支，彻底消除平仰卧 0.5*(native+reflected) 代数死锁；
   - gy >= +0.085（>= +4.9°，左倾/左侧卧）100% 走镜像分支 M_a(f(M_o(o)))，保留完整双侧权重共享；
2. 统一 5° 承诺/越尾/锁定口径与扩展 45°–115° 三模态深侧撑复位；
3. 0.30 rad 外线性+二次目标超限重罚、侧/仰卧温和躯干冲击制动、低阈值防头支三脚架门控；
4. 加宽硬件域随机化：BAM 摩擦 (0.85, 1.60)、负载压降 (0.0, 0.30)、编码器零偏 ±0.025 rad。
"""

from .actor import (
    ARCHITECTURE,
    COMMIT_GATE_ORIGIN,
    COMMIT_GATE_SLOPE,
    UPRIGHT_BLEND_ORIGIN,
    UPRIGHT_BLEND_SLOPE,
    BilateralCommitStandActor,
    BilateralCommitStandExport,
    smooth_gate,
)
from .env_cfg import (
    DEFAULT_HYPERPARAMS,
    EXPERIMENT_NAME,
    TASK_ID,
    StandComHyperParams,
    make_stand_com_config,
    register_task,
)
from .stages import STAGES, StageSpec, validate_stages

__all__ = [
    "ARCHITECTURE",
    "COMMIT_GATE_ORIGIN",
    "COMMIT_GATE_SLOPE",
    "UPRIGHT_BLEND_ORIGIN",
    "UPRIGHT_BLEND_SLOPE",
    "DEFAULT_HYPERPARAMS",
    "EXPERIMENT_NAME",
    "STAGES",
    "TASK_ID",
    "BilateralCommitStandActor",
    "BilateralCommitStandExport",
    "StageSpec",
    "StandComHyperParams",
    "make_stand_com_config",
    "register_task",
    "smooth_gate",
    "validate_stages",
]

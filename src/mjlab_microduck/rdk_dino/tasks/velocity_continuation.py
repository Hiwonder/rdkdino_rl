"""RDK_Dino 行走策略（Velocity）同任务续训适配。

保持 ``Mjlab-Velocity-Flat-RDK_Dino`` 历史对齐基线与 61D 观测 / 14 路舵机契约不变，
在从 Wonderduck 第 222750 轮检查点续训至当前 RDK_Dino（70.stp + 最新称重模型）时
叠加三项物理修正：
  1. 重置根高对齐 70.stp 实测 HOME（115.154 mm ± 5 mm），消除旧基准 111.848 mm
     导致 83% 回合首帧双脚插入地下的问题；
  2. 质量与惯性 DR 扩展至 trunk_base / rear_module / head_roll（±10%），覆盖当前
     仿真 875.8 g 与实机整称 895 g 之间的 19.2 g 差额；
  3. 橡胶脚垫（0.4–1.5）与 44 个塑料脚壳/脚趾（0.15–0.55，priority=1）摩擦分离，
     并扩容接触缓冲（nconmax=128, contact_sensor_maxmatch=128）。
"""

from __future__ import annotations

import math

from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, SceneEntityCfg

from mjlab_microduck.rdk_dino.robot.rdk_dino_constants import (
    RDK_DINO_HOME_BASE_HEIGHT,
    get_rdk_dino_walk_continuation_spec,
)
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    GROUND_UPPER_FOOT_GEOMS,
)

# ── 可随实机补测数据直接替换的核心硬件参数 ────────────────────────────────────
FOOT_FRICTION_RANGE = (0.4, 1.5)
UPPER_FOOT_FRICTION_RANGE = (0.15, 0.55)
MASS_INERTIA_DR_BODIES = ("trunk_base", "rear_module", "head_roll")
MASS_INERTIA_DR_RANGE = (0.90, 1.10)
RESET_HEIGHT_HALF_WIDTH = 0.005
CONTINUATION_SIM_NCONMAX = 128
CONTINUATION_CONTACT_SENSOR_MAXMATCH = 128


def configure_velocity_continuation(cfg) -> None:
    """在已注册的 RDK_Dino 行走配置上叠加当前模型的物理与摩擦修正。"""
    # 1. 接触与传感器缓冲扩容（双脚 46 个凸包 + 5 个自碰撞件）。
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, CONTINUATION_SIM_NCONMAX)
    cfg.sim.contact_sensor_maxmatch = max(
        cfg.sim.contact_sensor_maxmatch, CONTINUATION_CONTACT_SENSOR_MAXMATCH
    )

    # 2. 对齐 70.stp 实测 HOME 高度，避免重置时双脚嵌入地面。
    cfg.events["reset_base"].params["pose_range"]["z"] = (
        RDK_DINO_HOME_BASE_HEIGHT - RESET_HEIGHT_HALF_WIDTH,
        RDK_DINO_HOME_BASE_HEIGHT + RESET_HEIGHT_HALF_WIDTH,
    )

    # 3. 扩展关键重刚体质量/惯性 DR，覆盖整机称重差额与头部/后舱偏差。
    mi_lo, mi_hi = MASS_INERTIA_DR_RANGE
    cfg.events["randomize_mass_inertia"].params["asset_cfg"].body_names = (
        MASS_INERTIA_DR_BODIES
    )
    cfg.events["randomize_mass_inertia"].params["alpha_range"] = (
        math.log(mi_lo) / 2.0,
        math.log(mi_hi) / 2.0,
    )

    # 4. 橡胶脚垫与 44 个塑料脚壳/脚趾摩擦分离：先由 spec_fn 赋予脚壳 priority=1，
    #    再通过独立 startup dr.geom_friction 随机化塑料摩擦区间，互不覆盖。
    cfg.scene.entities["robot"].spec_fn = get_rdk_dino_walk_continuation_spec
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_PAD_GEOMS
    cfg.events["foot_friction"].params["ranges"] = FOOT_FRICTION_RANGE
    cfg.events["upper_foot_friction"] = EventTermCfg(
        func=dr.geom_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=GROUND_UPPER_FOOT_GEOMS),
            "operation": "abs",
            "ranges": UPPER_FOOT_FRICTION_RANGE,
            "shared_random": True,
        },
    )

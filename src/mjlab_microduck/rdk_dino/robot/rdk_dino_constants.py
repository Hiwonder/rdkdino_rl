"""Robot configuration for the deployed rdk_dino training model."""

from __future__ import annotations

from dataclasses import fields, replace
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck.rdk_dino.actuator.fitted_bam import FittedBamActuatorCfg
from mjlab_microduck.rdk_dino.robot.resources import (
    ROBOT_DIRECTORY, ROBOT_XML, BAM_DEFAULT_KP_FW, home_joint_positions, require_current_calibration,
)
from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.rdk_dino.robot.rdk_dino_contact import (
    FOOT_PAD_GEOMS,
    GROUND_CONTACT_GEOMS,
    GROUND_UPPER_FOOT_GEOMS,
    SELF_COLLISION_GEOMS,
    SHELL_GROUND_CONTACT_GEOMS,
    add_ground_contacts,
    GROUND_FRICTION_PRIORITY_GEOMS,
    add_walk_contacts,
    add_full_contacts,
)


_ASSET_DIR = ROBOT_DIRECTORY
_ROBOT_XML = ROBOT_XML
_PARAMETERS_JSON = require_current_calibration()


def _required_asset(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"RDK_Dino training asset is missing: {path}. "
            "Run the deployment script before creating this task."
        )
    return path


def _get_shared_spec() -> mujoco.MjSpec:
    """Load the current public mechanical model."""
    require_current_calibration()
    return mujoco.MjSpec.from_file(str(_required_asset(_ROBOT_XML)))


def get_rdk_dino_walk_spec() -> mujoco.MjSpec:
    return add_walk_contacts(_get_shared_spec())


def get_rdk_dino_walk_continuation_spec() -> mujoco.MjSpec:
    """Walk contacts with plastic friction priority on upper-foot / toe geoms."""
    spec = add_walk_contacts(_get_shared_spec())
    for name in GROUND_UPPER_FOOT_GEOMS:
        geom = spec.geom(name)
        geom.priority = 1
        geom.friction[0] = SHELL_DEFAULT_FRICTION
    return spec


RDK_DINO_HOME_BASE_HEIGHT = float(
    ET.parse(_required_asset(_ROBOT_XML)).find("worldbody/body[@name='trunk_base']").get("pos").split()[2]
)


RDK_DINO_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos=home_joint_positions(),
    joint_vel={".*": 0.0},
)

# The actuator builder installs the calibrated firmware law only while loading
# this model, leaving the shared BAM registry unchanged for official tasks.
_REFERENCE_ACTUATOR = MICRODUCK_WALK_ROBOT_CFG.articulation.actuators[0]
_ACTUATORS = replace(
    FittedBamActuatorCfg(**{field.name: getattr(_REFERENCE_ACTUATOR, field.name)
                           for field in fields(_REFERENCE_ACTUATOR) if field.init}),
    motor_name=None,
    model=None,
    json_path=str(_PARAMETERS_JSON),
    kp_fw=BAM_DEFAULT_KP_FW,
    vin=7.7,
    # Cover the measured supply and BAM identification voltage envelope.
    vin_range=(6.4, 8.4),
    # Task command delays remain explicit; the selected public motor model
    # does not replace the task-specific delay contract.
    delay_min_lag=1,
    delay_max_lag=2,
)

RDK_DINO_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_rdk_dino_walk_spec,
    init_state=RDK_DINO_HOME_FRAME,
    # BAM computes in joint order; keep its ctrl IDs in that same order even
    # when the source XML declares actuators in a different order.
    sort_actuators=True,
    collisions=(),
    articulation=EntityArticulationInfoCfg(
        actuators=(_ACTUATORS,),
        soft_joint_pos_limit_factor=0.9,
    ),
)


def get_rdk_dino_contact_spec() -> mujoco.MjSpec:
    return add_ground_contacts(_get_shared_spec())


# Rigid plastic shells / head / guards / back-horn / hands / upper-foot plates
# have much lower floor friction than the rubber sole pads.
SHELL_DEFAULT_FRICTION = 0.30


def get_rdk_dino_supine_contact_spec() -> mujoco.MjSpec:
    return add_ground_contacts(_get_shared_spec(), shell_friction=SHELL_DEFAULT_FRICTION)


CONTACT_COLLISIONS = CollisionCfg(
    geom_names_expr=tuple(f"^{name}$" for name in (*GROUND_CONTACT_GEOMS.values(), *GROUND_UPPER_FOOT_GEOMS))
                    + tuple(f"^{name}$" for name in SELF_COLLISION_GEOMS.values()),
    # Explicit ground supports take precedence over internal-contact patterns.
    contype={**{f"^{name}$": 1 for name in (*GROUND_CONTACT_GEOMS.values(), *GROUND_UPPER_FOOT_GEOMS)},
             **{f"^{name}$": 2 for name in SELF_COLLISION_GEOMS.values()}},
    conaffinity={**{f"^{name}$": 3 for name in (*GROUND_CONTACT_GEOMS.values(), *GROUND_UPPER_FOOT_GEOMS)},
                **{f"^{name}$": 2 for name in SELF_COLLISION_GEOMS.values()}},
    condim=3,
    priority={f"^{name}$": 1 for name in GROUND_FRICTION_PRIORITY_GEOMS},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)
RDK_DINO_CONTACT_ROBOT_CFG = deepcopy(RDK_DINO_WALK_ROBOT_CFG)
RDK_DINO_CONTACT_ROBOT_CFG.spec_fn = get_rdk_dino_contact_spec
RDK_DINO_CONTACT_ROBOT_CFG.collisions = (CONTACT_COLLISIONS,)


def make_rdk_dino_contact_robot_cfg(
    *, delay_min_lag: int = 1, delay_max_lag: int = 2,
) -> EntityCfg:
    """Return rdk_dino contact geometry with an explicit actuator delay.

    The rdk_dino actuator recipe is the calibrated 1--2-step latency.  The
    official standup comparison needs a separate 3--6-step actuator variant;
    build it by replacing only the delayed actuator config so geometry,
    limits, and the observation/action contract remain identical.
    """
    if delay_min_lag < 0 or delay_max_lag < delay_min_lag:
        raise ValueError("actuator delay must satisfy 0 <= min <= max")
    cfg = deepcopy(RDK_DINO_CONTACT_ROBOT_CFG)
    actuator = replace(
        cfg.articulation.actuators[0],
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
    )
    cfg.articulation = replace(cfg.articulation, actuators=(actuator,))
    return cfg


def make_rdk_dino_supine_contact_robot_cfg(
    *,
    delay_min_lag: int = 3,
    delay_max_lag: int = 6,
    shell_friction: float = SHELL_DEFAULT_FRICTION,
) -> EntityCfg:
    """Return RDK_Dino ground-contact geometry with plastic shell friction.

    Keeps rubber sole pads (FOOT_PAD_GEOMS) separate from rigid plastic shells,
    head, guards, back-horn, hands, and upper-foot plates so supine recovery
    cannot exploit rubber-like μ=1.0 grip on smooth plastic surfaces.
    """
    if shell_friction <= 0.0:
        raise ValueError(f"shell_friction must be positive, got {shell_friction!r}")
    cfg = make_rdk_dino_contact_robot_cfg(
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
    )
    cfg.spec_fn = get_rdk_dino_supine_contact_spec
    supine_collisions = replace(
        CONTACT_COLLISIONS,
        friction={
            **{f"^{name}$": (1.0,) for name in FOOT_PAD_GEOMS},
            **{f"^{name}$": (float(shell_friction),) for name in SHELL_GROUND_CONTACT_GEOMS},
        },
    )
    cfg.collisions = (supine_collisions,)
    return cfg


def get_full_contact_spec() -> mujoco.MjSpec:
    return add_full_contacts(_get_shared_spec())


FULL_CONTACT_ROBOT_CFG = deepcopy(RDK_DINO_WALK_ROBOT_CFG)
FULL_CONTACT_ROBOT_CFG.spec_fn = get_full_contact_spec
# The shared spec builder applies the same masks and dimensions in CPU playback.
FULL_CONTACT_ROBOT_CFG.collisions = ()

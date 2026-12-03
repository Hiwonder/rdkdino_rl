"""Task contact selections on the current public robot geometry."""

import mujoco


_BASE_GROUND_CONTACT_GEOMS = {
    "trunk_base": "trunk_base_ground_collision",
    "left_hip_roll": "left_hip_roll_ground_collision",
    "right_hip_roll": "right_hip_roll_ground_collision",
    "left_knee": "left_knee_ground_collision",
    "right_knee": "right_knee_ground_collision",
    "left_foot": "left_foot_collision",
    "right_foot": "right_foot_collision",
    "head_roll": "head_roll_ground_collision",
    "mouth": "mouth_ground_collision",
    "head_bottom": "head_bottom_ground_collision",
}

# 分段外壳参与起身类任务的接触，并沿用其地面摩擦设置。
TRUNK_SHELL_GEOMS = tuple(
    f"trunk_shell_{side}_{section}_collision"
    for side in ("left", "right")
    for section in ("rear", "middle", "front")
)
BACK_HORN_GEOMS = tuple(f'rdk_back_horn_{part}_collision' for part in ('base', 'neck', 'cap'))
HAND_CONTACT_GEOMS = tuple(
    f"{side}_{part}_collision"
    for side in ("left", "right")
    for part in ("hand", "finger_01", "finger_02", "finger_03")
)
# 原有名称继续代表第一段，各支撑传感器通过同一分组累计其余分段。
HEAD_SECTIONS = tuple(f"rdk_{part}_{i}_collision" for part, count in
                      (("upper", 12), ("lower", 12), ("jaw", 4)) for i in range(1, count))
HEAD_DETAILS = ('rdk_crown_collision', 'rdk_rear_collision', 'rdk_insert_collision',
                'head_roll_full_face_collision')
GUARD_SECTIONS = {
    side: (f'{side}_hip_pitch_full_4_collision',
           *(f'rdk_{side}_guard_{i}_collision' for i in range(1, 16)))
    for side in ('left', 'right')
}
HEAD_GROUND_GEOMS = tuple(_BASE_GROUND_CONTACT_GEOMS[key] for key in ('head_roll', 'head_bottom', 'mouth')) + HEAD_SECTIONS + HEAD_DETAILS
COMPOUND_EXTRAS = (*HEAD_SECTIONS, *HEAD_DETAILS, *GUARD_SECTIONS['left'][1:], *GUARD_SECTIONS['right'][1:])
GROUND_CONTACT_GEOMS = {
    **_BASE_GROUND_CONTACT_GEOMS,
    "left_knee": "left_knee_self_collision_0",
    "right_knee": "right_knee_self_collision_0",
    "left_hip_pitch": "left_hip_pitch_full_4_collision",
    "right_hip_pitch": "right_hip_pitch_full_4_collision",
    **{name.removesuffix("_collision"): name for name in (*TRUNK_SHELL_GEOMS, *HAND_CONTACT_GEOMS, *BACK_HORN_GEOMS, *COMPOUND_EXTRAS)},
}
SELF_COLLISION_GEOMS = {
    "battery_cell": "battery_cell_self_collision",
    "power_board": "power_board_self_collision",
    "board_mount": "board_mount_self_collision",
}
# Walking keeps exactly the Stand shins and all three purple rear parts.
WALK_SELF_COLLISION_GEOMS = {
    'left_knee': 'left_knee_self_collision_0',
    'right_knee': 'right_knee_self_collision_0',
    **SELF_COLLISION_GEOMS,
}

FOOT_COLLISION_GEOMS = {
    side: (f'{side}_foot_collision', f'{side}_foot_upper_collision',
           *(f'rdk_{side}_foot_{part}_collision' for part in (
               *(f'{wall}_wall_{i}' for wall in ('neg', 'pos') for i in range(4)),
               'neg_ear', 'pos_ear', 'rear', 'rear_rib', 'middle_rib', 'front_rib', 'bridge',
               'front_0', 'front_1', 'front_2', 'toe_01', 'toe_02', 'toe_03')))
    for side in ('left', 'right')
}
GROUND_UPPER_FOOT_GEOMS = tuple(name for foot in FOOT_COLLISION_GEOMS.values() for name in foot[1:])
# Robot-side friction must also take effect below the floor's nominal value.
GROUND_FRICTION_PRIORITY_GEOMS = tuple(GROUND_CONTACT_GEOMS.values()) + GROUND_UPPER_FOOT_GEOMS
# Rubber foot pads vs rigid plastic shells/head/guards/back-horn/hands/upper foot plates.
FOOT_PAD_GEOMS = ("left_foot_collision", "right_foot_collision")
SHELL_GROUND_CONTACT_GEOMS = tuple(
    name for name in GROUND_FRICTION_PRIORITY_GEOMS if name not in FOOT_PAD_GEOMS
)


def foot_collision_geom_names(side):
    """按侧返回完整接触组，确保踢球、摩擦和行走均包含实物脚趾。"""
    if side not in FOOT_COLLISION_GEOMS:
        raise ValueError('Foot collision selection requires left or right')
    return FOOT_COLLISION_GEOMS[side]


# The user disabled the existing blue ankle brackets in every task profile.
DISABLED_CONTACT_GEOMS = tuple(
    f"{side}_ankle_full_1_collision" for side in ("left", "right")
)

HEAD_BODY_CLEARANCE_MARGIN = 0.002


def robot_geometries(spec):
    """Select only robot descendants, preserving independent scene props."""
    if spec.body('trunk_base') is None:
        raise ValueError('Shared robot XML is missing trunk_base')
    for geom in spec.geoms:
        body = geom.parent
        while body.name != 'world':
            if body.name == 'trunk_base':
                yield geom
                break
            body = body.parent


def add_ground_contacts(spec: mujoco.MjSpec, *, shell_friction: float = 1.0) -> mujoco.MjSpec:
    """Select Stand supports and internal self contacts on the current CAD."""
    if shell_friction <= 0.0:
        raise ValueError(f"shell_friction must be positive, got {shell_friction!r}")
    if spec.site("mouth_tip") is None:
        raise ValueError("Shared robot XML is missing the confirmed mouth_tip site")
    for geom in robot_geometries(spec):
        geom.contype = geom.conaffinity = 0
    for names, mask in ((GROUND_CONTACT_GEOMS.values(), (1, 3)),
                        (SELF_COLLISION_GEOMS.values(), (2, 2))):
        for name in names:
            geom = spec.geom(name)
            if geom is None:
                raise ValueError(f"Missing public Stand collision part: {name}")
            geom.contype, geom.conaffinity = mask
            geom.condim = 3
            geom.priority = 1 if name in GROUND_FRICTION_PRIORITY_GEOMS else 0
            geom.friction[0] = 1.0 if name in FOOT_PAD_GEOMS else shell_friction
    for name in GROUND_UPPER_FOOT_GEOMS:
        geom = spec.geom(name)
        if geom is None:
            raise ValueError(f'Missing public upper foot collision part: {name}')
        geom.contype, geom.conaffinity = 1, 3
        geom.priority = 1
        geom.friction[0] = shell_friction
    for side in ("left", "right"):
        for geom_name, mesh in (
            (f"{side}_hip_roll_ground_collision", f"c_{side}_hip_support"),
            (f"{side}_knee_self_collision_0", f"c_{side}_shin_support"),
        ):
            if spec.mesh(mesh) is None:
                raise ValueError(f"Missing public Stand contact mesh: {mesh}")
            # All meshes retain their source frames. In particular, the foot
            # keeps the ankle-to-foot transform and its observation site.
            spec.geom(geom_name).meshname = mesh
    return spec


def add_walk_contacts(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Use complete VelStand feet, Stand shins and its self-only rear region."""
    add_ground_contacts(spec)
    for name in GROUND_UPPER_FOOT_GEOMS:
        spec.geom(name).priority = 0
    feet = {name for names in FOOT_COLLISION_GEOMS.values() for name in names}
    internal = set(WALK_SELF_COLLISION_GEOMS.values())
    for geom in robot_geometries(spec):
        geom.contype = 1 if geom.name in feet else 2 if geom.name in internal else 0
        geom.conaffinity = 3 if geom.name in feet else 2 if geom.name in internal else 0
    return spec


def add_full_contacts(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Extend Stand contacts to all selected parts, keeping blue brackets off."""
    add_ground_contacts(spec)
    for name in GROUND_UPPER_FOOT_GEOMS:
        spec.geom(name).priority = 0
    # Compound Stand hips and shins already cover these single pieces.
    replaced = {f'{side}_{part}_full_1_collision'
                for side in ('left', 'right') for part in ('hip_roll', 'knee')}
    added = {'trunk_base_self_collision_0', 'trunk_base_self_collision_3',
             'left_foot_upper_collision', 'right_foot_upper_collision'}
    for name in added:
        if spec.geom(name) is None:
            raise ValueError(f'Missing full-contact part: {name}')
    for geom in spec.geoms:
        if geom.name in replaced or geom.name in DISABLED_CONTACT_GEOMS:
            continue
        if '_full_' in geom.name or geom.name in added:
            geom.contype, geom.conaffinity = 1, 3
            geom.condim = 1 if geom.name.endswith('_servo_collision') else 3
    # Filter mounting surfaces inside the hollow head, as in the previous full
    # profile, without disabling head contacts with the rest of the robot.
    spec.add_exclude(name='head_mount', bodyname1='neck_pitch', bodyname2='head_roll')
    spec.add_exclude(name='jaw_mount', bodyname1='neck_pitch', bodyname2='mouth')
    return spec

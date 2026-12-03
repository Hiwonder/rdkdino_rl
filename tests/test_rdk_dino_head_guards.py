"""核对 RDK_Dino 头部和腿护罩在实际接触配置中的外形和局部误碰。"""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial import ConvexHull


def load(path, name):
    """直接编译资源以便在 CPU 验证几何，无需初始化训练框架。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = load(Path(__file__).resolve().parents[1] / 'scripts/export_rdk_dino_collision_view.py', 'export_model')
RULES = load(EXPORT.ROOT / 'rdk_dino_contact.py', 'contact_rules')


def extent(points, directions):
    """固定朝向的平面初次接触仅由投影最大值决定，凸包顶点足以计算该值。"""
    pts = np.concatenate(points).astype(float)
    pts = pts[ConvexHull(pts).vertices]
    return np.concatenate([(pts @ chunk.T).max(0) for chunk in np.array_split(directions, 32)])


@pytest.mark.parametrize('profile', ['ground', 'full', 'walk'])
def test_head_guard_profiles_and_envelopes(profile):
    """覆盖看图发现的早碰、漏碰和下盖假接触，同时锁定行走配方的触地范围。"""
    spec = mujoco.MjSpec.from_file(str(EXPORT.SCENE))
    getattr(RULES, f'add_{profile}_contacts')(spec)
    probe = spec.worldbody.add_body(name='witness', mocap=True)
    probe.add_geom(name='probe_sphere', type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.0005, 0, 0], contype=1, conaffinity=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    data.mocap_pos[model.body('witness').mocapid[0]] = np.array([51.39893826, -37.52, 236.51315992])/1000
    mujoco.mj_forward(model, data)
    floor = model.geom('ground').id
    pid = model.geom('probe_sphere').id
    feet = {model.geom('left_foot_collision').id, model.geom('right_foot_collision').id}
    assert {next(g for g in c.geom if g != floor) for c in data.contact if floor in c.geom} == feet
    assert not any(pid in c.geom for c in data.contact)
    i = np.arange(10000) + .5
    z = 1 - 2*i/len(i)
    phi = np.pi*(3-np.sqrt(5))*i
    r = np.sqrt(1-z*z)
    dirs = np.vstack((np.column_stack((r*np.cos(phi), r*np.sin(phi), z)), np.eye(3), -np.eye(3)))
    for part in ('head', 'left', 'right'):
        visual, colliders = [], []
        for gid in range(model.ngeom):
            geom = model.geom(gid)
            name = geom.name
            is_visual = name.startswith('visual_')
            if part == 'head':
                if model.body(model.geom_bodyid[gid]).name not in ('head_roll', 'mouth'):
                    continue
            elif name not in (*RULES.GUARD_SECTIONS[part], f'visual_p_{part}_hip_pitch_05'):
                continue
            active = (model.geom_contype[gid] & model.geom_conaffinity[floor]) or (model.geom_conaffinity[gid] & model.geom_contype[floor])
            if is_visual or active:
                (visual if is_visual else colliders).append(EXPORT.mesh_arrays(model, data, gid, is_visual)[0])
        if profile == 'walk':
            assert visual and not colliders
            continue
        expected = (32 if profile == 'ground' else 33) if part == 'head' else 16
        assert len(colliders) == expected
        delta = extent(colliders, dirs) - extent(visual, dirs)
        print(profile, part, 'support error mm', float(delta.min()), float(delta.max()))
        assert abs(delta).max() < .7

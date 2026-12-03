"""用完整 RDK_Dino 外观重建头壳、嘴部和双腿护罩的接触外形。"""

from pathlib import Path

import numpy as np
import trimesh

from generate_rdk_dino_collision import fit_hull, write_obj

MESH_DIR = Path(__file__).resolve().parents[1] / 'src/mjlab_microduck/rdk_dino/robot/rdk_dino/meshes'
# 零件均处于所属刚体的局部坐标（米）。截面上的新顶点来自原始三角面。
PARTS = {
    'upper': ('cad63_p_head_roll_05',), 'lower': ('cad63_p_head_roll_06',),
    'jaw': ('cad63_p_mouth_01',), 'face': ('cad63_p_head_roll_01',),
    'tof': ('cad63_p_head_roll_03', 'cad63_p_head_roll_04'),
    'crown': ('cad63_head_top_crown',), 'rear': ('cad63_head_top_rear',),
    'insert': ('cad63_head_side_insert',),
    **{f'{side}_guard': (f'cad63_p_{side}_hip_pitch_05',) for side in ('left', 'right')},
}


def clip(mesh, origin, normal):
    """只截取原始三角面，分段凸包由这些三角面的顶点拟合。"""
    vertices, faces, _ = trimesh.intersections.slice_faces_plane(mesh.vertices, mesh.faces, normal, origin)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def slabs(mesh, axis, count):
    """沿当前小块的真实边界等距切分，保留内壁和外壁之间的台阶。"""
    direction = np.eye(3)[axis]
    used = mesh.vertices[np.unique(mesh.faces)]
    cuts = np.linspace(used[:, axis].min(), used[:, axis].max(), count + 1)
    for low, high in zip(cuts[:-1], cuts[1:], strict=True):
        yield clip(clip(mesh, (low - 1e-8) * direction, direction), (high + 1e-8) * direction, -direction)


def sections(mesh, part):
    """壳体沿周向、嘴部和侧护罩沿横截面分段，以保留装配间隙与各自的安装方向。"""
    if part in ('upper', 'lower'):
        for angle in np.arange(8) * np.pi / 4:
            first = np.array([-np.sin(angle), np.cos(angle), 0.])
            last = np.array([np.sin(angle + np.pi/4), -np.cos(angle + np.pi/4), 0.])
            wedge = clip(clip(mesh, np.zeros(3), first), np.zeros(3), last)
            if np.cos(angle + np.pi/8) > 0.85:
                yield from slabs(wedge, 2, 3)
            else:
                yield wedge
    elif part == 'jaw':
        yield from slabs(mesh, 1, 4)
    elif part.endswith('_guard'):
        for segment in slabs(mesh, 0, 4):
            for layer in slabs(segment, 1, 2):
                yield from slabs(layer, 2, 2)
    else:
        yield mesh


def main():
    """全部拟合通过误差检查后才写入模型，独立 OBJ 供训练和轻量回放共用。"""
    fits = []
    for part, sources in PARTS.items():
        original = trimesh.util.concatenate([trimesh.load_mesh(MESH_DIR / f'{name}.stl') for name in sources])
        for index, section in enumerate(sections(original, part)):
            vertices = np.unique(section.vertices[np.unique(section.faces)], axis=0)
            points, hull, error = fit_hull(vertices, tolerance=0.00065)
            fits.append((f'c_rdk_{part}_{index}', sources, points, hull, error))
    for name, sources, points, hull, error in fits:
        write_obj(MESH_DIR / f'{name}.obj', points, hull, source='RDK_Dino meters, ' + ', '.join(sources))
        print(f'{name}: {len(points)} vertices, {error * 1000:.3f} mm')


if __name__ == '__main__':
    main()

"""从 RDK_Dino 完整足部外观生成脚垫、分段脚壳与各趾的米制凸包。"""

import numpy as np
import trimesh

from generate_rdk_dino_collision import fit_detail_hull, fit_hull, write_obj
from generate_rdk_dino_head_guard_collisions import MESH_DIR, clip


def strips(mesh, axis, cuts):
    """用三角面与平面的交线作边界，使邻段共用同一切面。"""
    normal = np.eye(3)[axis]
    for value in cuts:
        origin = normal * value
        yield clip(mesh, origin, -normal)
        mesh = clip(mesh, origin, normal)
    yield mesh


def plate_sections(plate):
    """顺着前后壁、两侧耳板和中央加强筋切分，保留脚背空腔与趾间隙。"""
    base, walls = strips(plate, 2, [-.0215])
    yield 'plate', base
    outer, middle, inner = strips(walls, 1, [-.0115, .0115])
    for label, wall in (('neg', outer), ('pos', inner)):
        low, ear = strips(wall, 2, [-.005])
        for i, piece in enumerate(strips(low, 0, [-.008, .010, .028])):
            yield f'{label}_wall_{i}', piece
        yield f'{label}_ear', ear
    rear, rear_rib, middle_rib, front_rib, bridge, front = strips(
        middle, 0, [-.014, -.005, .005, .009, .028])
    for label, section in (('rear', rear), ('rear_rib', rear_rib), ('middle_rib', middle_rib),
                           ('front_rib', front_rib), ('bridge', bridge)):
        yield label, section
    for i, piece in enumerate(strips(front, 1, [-.007, .007])):
        yield f'front_{i}', piece


def main():
    """同批拟合通过后才落盘，左右两侧均从各自原件生成以保留装配差异。"""
    fits = []
    for side in ('left', 'right'):
        plate = f'cad63_p_{side}_ankle_01'
        pad = f'cad63_p_{side}_ankle_pad'
        sections = [(name, plate, part, .00035) for name, part in
                    plate_sections(trimesh.load_mesh(MESH_DIR / f'{plate}.stl'))]
        for part, source in [('pad', pad), *((f'toe_{i:02}', f'cad63_wm_{side}_toe_{i:02}') for i in (1, 2, 3))]:
            sections.append((part, source, trimesh.load_mesh(MESH_DIR / f'{source}.stl'), .00015 if part == 'pad' else .00025))
        for part, source, mesh, tolerance in sections:
            vertices = np.unique(mesh.vertices[np.unique(mesh.faces)], axis=0)
            fitter = fit_detail_hull if part.startswith('toe_') else fit_hull
            fits.append((f'c_rdk_{side}_foot_{part}', source, *fitter(vertices, tolerance)))
    for name, source, points, hull, error in fits:
        write_obj(MESH_DIR / f'{name}.obj', points, hull, source=f'{source}, ankle frame, meters')
        print(f'{name}: {len(points)} vertices, {error * 1000:.3f} mm')


if __name__ == '__main__':
    main()

"""从 RDK_Dino 完整背角外观生成独立的接触网格。"""
from pathlib import Path

import numpy as np
import trimesh

from generate_rdk_dino_collision import fit_detail_hull, write_obj

MESH_DIR = Path(__file__).resolve().parents[1] / 'src/mjlab_microduck/rdk_dino/robot/rdk_dino/meshes'
SOURCE = 'cad63_wm_back_horn.stl'


def main() -> None:
    """按安装法向分离两道台肩，防止单个凸包在细颈外侧产生虚假接触。"""
    mesh = trimesh.load_mesh(MESH_DIR / SOURCE)
    axis = -mesh.facets_normal[mesh.facets_area.argmax()]
    if axis[2] < 0.9:
        raise ValueError('背角底面方向与躯干装配坐标不一致')
    height = mesh.vertices @ axis
    height -= height.min()
    centroid_height = height[mesh.faces].mean(axis=1)
    # 台阶平面由相邻的两圈侧壁共同限定；跳过水平环面，以免把宽边算入细颈。
    bands = [('base', 0., .002), ('neck', .002, .004), ('cap', .004, np.inf)]
    fits = []
    for part, low, high in bands:
        side_faces = mesh.faces[(centroid_height > low + 1.e-7) & (centroid_height < high - 1.e-7)]
        points = mesh.vertices[np.unique(side_faces)]
        # 角冠是双曲率外表面，在 64 点预算内允许 0.30 mm 的平面残差。
        tolerance = .00030 if part == 'cap' else .00020
        fits.append((part, *fit_detail_hull(points, tolerance=tolerance, axis=axis)))
    for part, points, hull, error in fits:
        write_obj(MESH_DIR / f'c_rdk_back_horn_{part}.obj', points, hull, source=f'RDK_Dino meters, {SOURCE}, {part}')
        print(f'{part}: {len(points)} vertices, max plane error {error * 1000:.3f} mm')


if __name__ == '__main__':
    main()

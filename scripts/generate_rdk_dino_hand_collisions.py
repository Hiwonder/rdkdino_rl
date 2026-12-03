"""用装配在躯干局部坐标系下的 70 版手部 STL 重建八个轻量碰撞凸包。"""

import hashlib
from pathlib import Path

import numpy as np
import trimesh

from generate_rdk_dino_collision import fit_detail_hull, fit_hull, write_obj

MESH_DIR = (Path(__file__).resolve().parents[1] / "src/mjlab_microduck"
            / "rdk_dino/robot/rdk_dino/meshes")


def main() -> None:
    """按零件分别拟合以保留指间间隙，独立的物理网格也可供轻量回放共用。"""
    results = []
    for side in ("left", "right"):
        for part in ("hand", "finger_01", "finger_02", "finger_03"):
            name = f"{side}_{part}"
            source = MESH_DIR / f"cad63_wm_{name}.stl"
            vertices = np.asarray(trimesh.load_mesh(source).vertices)
            # 较大的掌壳允许 0.45 mm，指尖收紧到 0.20 mm，每件最多 64 个顶点。
            if part == "hand":
                points, hull, error = fit_hull(vertices, tolerance=0.00045)
            else:
                points, hull, error = fit_detail_hull(vertices, tolerance=0.00020)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            results.append((name, source.name, digest, points, hull, error))
    for name, filename, digest, points, hull, error in results:
        write_obj(MESH_DIR / f"c_{name}.obj", points, hull,
                  source=f"RDK_Dino meters, {filename} SHA-256 {digest}")
        print(f"{name}: {len(points)} vertices, max plane error {error * 1000:.3f} mm")


if __name__ == "__main__":
    main()

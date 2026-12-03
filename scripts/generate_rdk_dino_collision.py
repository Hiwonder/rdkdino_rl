"""从已核验的 RDK_Dino GLB 重建躯干外壳碰撞网格。"""

import argparse
import hashlib
import itertools
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

SOURCE_SHA256 = "c15cb18c57504e0305dbea5d3e018c250c701a422d217ffef7fc55c6bd32b8f3"
SHELLS = {"left": "visual_p_trunk_base_03", "right": "visual_p_trunk_base_02"}
# 切平面两边重叠 3 mm，以免在壳面的相邻凸包之间留下接触缝。
SECTIONS = {"rear": (-np.inf, -0.0645), "middle": (-0.0675, -0.0105), "front": (-0.0135, np.inf)}


def load_shells(path: Path) -> dict[str, np.ndarray]:
    """锁定模型版本和局部坐标，避免误用查看器的全局变换。"""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("RDK_Dino source GLB SHA-256 mismatch")
    magic, version, size, json_size, chunk = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, size, chunk) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("Invalid RDK_Dino GLB header")
    binary_offset = 28 + json_size
    if raw[binary_offset - 4:binary_offset] != b"BIN\0":
        raise ValueError("RDK_Dino GLB binary chunk is missing")
    glb = json.loads(raw[20:20 + json_size])
    trunk = next(node for node in glb["nodes"] if node["name"] == "body_trunk_base")
    children = {glb["nodes"][index]["name"]: glb["nodes"][index] for index in trunk["children"]}
    shells = {}
    for side, name in SHELLS.items():
        node = children[name]
        if (node["translation"], node["rotation"], node["scale"]) != ([0, 0, 0], [0, 0, 0, 1], [1, 1, 1]):
            raise ValueError(f"Unexpected link-local transform for {name}")
        primitive, = glb["meshes"][node["mesh"]]["primitives"]
        accessor = glb["accessors"][primitive["attributes"]["POSITION"]]
        view = glb["bufferViews"][accessor["bufferView"]]
        if accessor["type"] != "VEC3" or accessor["componentType"] != 5126 or "byteStride" in view:
            raise ValueError(f"Unexpected vertex format for {name}")
        offset = binary_offset + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        shells[side] = np.frombuffer(raw, "<f4", count=3 * accessor["count"], offset=offset).reshape(-1, 3)
    return shells


def fit_hull(points: np.ndarray, tolerance: float = 0.001) -> tuple[np.ndarray, ConvexHull, float]:
    """保留朝向极值和误差最大的顶点，以较少面数近似触地轮廓。"""
    exact = ConvexHull(points)
    vertices = points[exact.vertices]
    directions = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    selected = np.unique((vertices @ directions.T).argmax(axis=0))
    while True:
        kept = vertices[selected]
        hull = ConvexHull(kept)
        planes = hull.equations
        errors = (vertices @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        worst = int(errors.argmax())
        error = float(errors[worst])
        if error <= tolerance:
            return kept, hull, error
        if len(selected) >= 64:
            raise ValueError(f"Hull exceeds the {tolerance * 1000:g} mm plane-error budget: {error * 1000:.2f} mm")
        selected = np.append(selected, worst)


def fit_detail_hull(points: np.ndarray, tolerance: float, *, axis: np.ndarray | None = None
                    ) -> tuple[np.ndarray, ConvexHull, float]:
    """以有限的外扩换取较少的凸包顶点，限制细小接触件的提前触地与漏碰。"""
    vertices = points[ConvexHull(points).vertices]
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    radial = vertices - (lower + upper) / 2
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-15)
    # 两次投影均不增加相对原顶点的位移，背角各层也不会沿安装轴串入凹槽。
    candidates = np.clip(vertices + radial * (0.8 * tolerance), lower, upper)
    if axis is not None:
        axis = axis / np.linalg.norm(axis)
        heights = candidates @ axis
        source_heights = vertices @ axis
        candidates += np.outer(heights.clip(source_heights.min(), source_heights.max()) - heights, axis)

    def residuals(hull: ConvexHull) -> np.ndarray:
        """以完整原凸包上的最大平面外露量约束每次增删顶点。"""
        planes = hull.equations
        return (vertices @ planes[:, :3].T + planes[:, 3]).max(axis=1)

    directions = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    selected = np.unique((vertices @ directions[directions.any(axis=1)].T).argmax(axis=0))
    while True:
        kept = candidates[selected]
        hull = ConvexHull(kept)
        errors = residuals(hull)
        if errors.max() <= tolerance:
            break
        if len(selected) >= min(len(vertices), 64):
            raise ValueError(f"细节凸包在顶点预算内无法满足 {tolerance * 1000:g} mm 平面误差")
        errors[selected] = -np.inf
        selected = np.append(selected, errors.argmax())

    # 增点时的旧支撑点可能已被邻点替代；每轮只删除仍满足原精度的一个顶点。
    while len(kept) > 4:
        best_index, best_error = None, np.inf
        for index in range(len(kept)):
            try:
                trial = ConvexHull(np.delete(kept, index, axis=0))
            except QhullError:
                continue
            error = float(residuals(trial).max())
            if error < best_error:
                best_index, best_error = index, error
        if best_index is None or best_error > tolerance:
            break
        kept = np.delete(kept, best_index, axis=0)
    hull = ConvexHull(kept)
    return kept, hull, float(residuals(hull).max())


def write_obj(path: Path, points: np.ndarray, hull: ConvexHull, *,
              source: str = f"RDK_Dino trunk shell in meters, source GLB SHA-256 {SOURCE_SHA256}") -> None:
    """按凸包外法向排列三角面，供 MuJoCo 使用闭合网格。"""
    lines = [f"# {source}"]
    lines.extend(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in points)
    for (a, b, c), plane in zip(hull.simplices, hull.equations, strict=True):
        if np.dot(np.cross(points[b] - points[a], points[c] - points[a]), plane[:3]) < 0:
            b, c = c, b
        lines.append(f"f {a + 1} {b + 1} {c + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """先完成全部几何拟合，避免误差检查失败时产生半套网格。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_glb", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    results = []
    for side, vertices in load_shells(args.source_glb).items():
        for section, (low, high) in SECTIONS.items():
            points = vertices[(vertices[:, 0] >= low) & (vertices[:, 0] <= high)]
            results.append((f"cad63_trunk_shell_{side}_{section}.obj", *fit_hull(points)))
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, points, hull, error in results:
        write_obj(args.output_directory / name, points, hull)
        print(f"{name}: {len(points)} vertices, {len(hull.simplices)} faces, error {error * 1000:.2f} mm")


if __name__ == "__main__":
    main()

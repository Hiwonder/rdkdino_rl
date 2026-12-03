#!/usr/bin/env python3
"""用 CAD 源网格生成仅供 RDK Dino 原生窗口使用的轻量网格。"""

import argparse
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import fast_simplification
import numpy as np
from scipy.spatial import cKDTree
import trimesh

ROBOT_DIR = (Path(__file__).resolve().parents[1]
             / "src/mjlab_microduck/rdk_dino/robot/rdk_dino")
BOARD_MESHES = {"cad63_p_head_roll_x5_core", "cad63_p_head_roll_x5_carrier"}
MSH_HEADER = struct.Struct("<4i")


def load_surface(path):
    """在 CAD 局部坐标中简化，保留零件的装配坐标和原比例。"""
    if path.suffix == ".msh":
        data = path.read_bytes()
        vertices, normals, texcoords, faces = MSH_HEADER.unpack_from(data)
        if normals or texcoords:
            raise ValueError(f"预期无独立法线和 UV 的索引网格：{path}")
        vertex_data = np.frombuffer(data, dtype="<f4", count=3 * vertices, offset=16)
        face_data = np.frombuffer(data, dtype="<i4", count=3 * faces, offset=16 + 12 * vertices)
        mesh = trimesh.Trimesh(vertex_data.reshape(-1, 3), face_data.reshape(-1, 3))
    else:
        mesh = trimesh.load_mesh(path)
    mesh.apply_scale(1000.0)
    return mesh


def simplify_surface(source, target):
    """保留开口边界，避免在叠层或薄壳上产生跨边界的折面。"""
    vertices, faces = fast_simplification.simplify(
        source.vertices, np.ascontiguousarray(source.faces),
        target_count=target, agg=7.0, preserve_border=True,
    )
    surface = trimesh.Trimesh(vertices, faces, process=False)
    surface.update_faces(surface.unique_faces() & surface.nondegenerate_faces())
    surface.remove_unreferenced_vertices()
    return surface


def cluster_board(source, cell_mm):
    """按空间聚类简化密集的贴片器件，合并距离小于显示精度的顶点。"""
    cells = np.floor(source.vertices / cell_mm).astype(np.int32)
    _, lookup, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    vertices = np.column_stack([np.bincount(lookup, weights=axis) / counts
                                for axis in source.vertices.T])
    surface = trimesh.Trimesh(vertices, lookup[source.faces], process=False)
    surface.update_faces(surface.unique_faces() & surface.nondegenerate_faces())
    surface.remove_unreferenced_vertices()
    return surface


def measure_error(source, surface):
    """同时量化包围盒偏差和双向采样距离，防止细长外形或小零件消失。"""
    samples = [trimesh.sample.sample_surface(m, 50000, seed=742)[0] for m in (source, surface)]
    p99 = max(float(np.quantile(cKDTree(samples[i]).query(samples[1-i])[0], .99)) for i in (0, 1))
    return float(np.max(np.abs(source.bounds - surface.bounds))), p99


def generate(output):
    """仅替换无碰撞且只作显示的网格，保留所有原始 CAD 与仿真资产。"""
    robot = ET.parse(ROBOT_DIR / "mujoco/robot.xml")
    geoms = robot.findall(".//worldbody//geom")
    meshes = {node.get("name"): node for node in robot.findall("./asset/mesh")}
    visual = {geom.get("mesh") for geom in geoms if geom.get("group") == "2" and geom.get("mesh")}
    other = {geom.get("mesh") for geom in geoms if geom.get("group") != "2"
             or geom.get("contype") != "0" or geom.get("conaffinity") != "0"}
    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(visual - other):
        file = meshes[name].get("file")
        if not file:
            continue
        original = load_surface(ROBOT_DIR / "meshes" / file)
        board = name in BOARD_MESHES
        target = 15000 if board else 3500
        if len(original.faces) <= target:
            continue
        bound_limit, surface_limit = (0.55, 1.0) if board else (0.30, 0.65)
        if board:
            candidates = (cluster_board(original, cell) for cell in (0.70, 0.50, 0.35, 0.25))
        else:
            candidates = (simplify_surface(original, budget) for budget in (target, 2 * target)
                          if budget < len(original.faces))
        for candidate in candidates:
            bounds, p99 = measure_error(original, candidate)
            if bounds <= bound_limit and p99 <= surface_limit and len(candidate.faces) < len(original.faces):
                vertices = np.asarray(candidate.vertices * 1e-3, dtype="<f4")
                faces = np.asarray(candidate.faces, dtype="<i4")
                (output / (name + ".msh")).write_bytes(
                    MSH_HEADER.pack(len(vertices), 0, 0, len(faces)) + vertices.tobytes() + faces.tobytes())
                print(f"{name}: {len(original.faces)} -> {len(faces)}，包围盒 {bounds:.3f} mm，采样 P99 {p99:.3f} mm")
                break
        else:
            if board:
                raise ValueError(f"{name} 简化超出误差上限：包围盒 {bounds:.3f} mm，采样 P99 {p99:.3f} mm")
            continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROBOT_DIR / "meshes_lod")
    generate(parser.parse_args().output_dir)

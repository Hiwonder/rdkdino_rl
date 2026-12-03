"""从当前 RDK_Dino 三套接触配置导出叠加查看用的 HOME 姿态快照。"""

import gzip
import importlib.util
import json
from pathlib import Path
import struct
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'src/mjlab_microduck/rdk_dino/robot'
SCENE = ROOT / 'rdk_dino/mujoco/scene.xml'
CONTACT = ROOT / 'rdk_dino_contact.py'


def mesh_arrays(model, data, geom_id, visual):
    """将外观三角面和引擎的凸包图还原到同一世界系，保留毫米量纲。"""
    mesh = model.geom_dataid[geom_id]
    if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(f'需要为新几何类型添加导出规则: {model.geom(geom_id).name}')
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start:start + count]
    if visual:
        start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        faces = model.mesh_face[start:start + count]
    else:
        start = model.mesh_graphadr[mesh]
        if start < 0:
            raise ValueError(f'没有编译后的凸包: {model.mesh(mesh).name}')
        graph = model.mesh_graph[start:]
        nvert, nface = map(int, graph[:2])
        # mjModel 的凸包图依次存储顶点邻接起点、全局顶点号、邻接表及面的全局顶点号。
        first_face = 2 + 3 * nvert + 3 * nface
        faces = graph[first_face:first_face + 3 * nface].reshape(-1, 3)
        ids, local = np.unique(faces, return_inverse=True)
        if not np.array_equal(ids, np.sort(graph[2 + nvert:2 + 2*nvert])):
            raise ValueError(f'凸包索引无法还原: {model.mesh(mesh).name}')
        vertices, faces = vertices[ids], local.reshape(-1, 3)
    positions = (vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]) * 1000
    if not np.isfinite(positions).all() or faces.min() < 0 or faces.max() >= len(positions):
        raise ValueError('非法的编译网格')
    return positions.astype('<f4'), np.ascontiguousarray(faces, dtype='<u4')


def export(destination, *, scene=SCENE, contact_file=CONTACT):
    """按机器人自己的接触配置编译快照，同一姿态与网格只保存一次。"""
    entry = importlib.util.spec_from_file_location('contact', contact_file)
    contact = importlib.util.module_from_spec(entry)
    entry.loader.exec_module(contact)
    manifest = []
    geometry = {}
    payload = bytearray()
    for profile in ('ground', 'walk', 'full'):
        spec = mujoco.MjSpec.from_file(str(scene))
        getattr(contact, f'add_{profile}_contacts')(spec)
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
        mujoco.mj_forward(model, data)
        floor = model.geom('ground').id
        counts = {'floor': 0, 'self': 0}
        for index in range(model.ngeom):
            if model.geom_bodyid[index] == 0:
                continue
            name = model.geom(index).name
            visual = name.startswith('visual_')
            if not visual and not (model.geom_contype[index] or model.geom_conaffinity[index]):
                continue
            floor_hit = ((model.geom_contype[index] & model.geom_conaffinity[floor]) or
                         (model.geom_conaffinity[index] & model.geom_contype[floor]))
            role = 'visual' if visual else ('floor' if floor_hit else 'self')
            if not visual:
                counts[role] += 1
            key = (name, model.mesh(model.geom_dataid[index]).name, data.geom_xpos[index].tobytes(),
                   data.geom_xmat[index].tobytes())
            if key not in geometry:
                points, triangles = mesh_arrays(model, data, index, visual)
                item = dict(name=name, body=model.body(model.geom_bodyid[index]).name,
                            offset=len(payload), nv=len(points), nf=len(triangles), profiles={})
                geometry[key] = item
                manifest.append(item)
                payload.extend(points.tobytes()); payload.extend(triangles.tobytes())
            geometry[key]['profiles'][profile] = role
        print(profile, counts)
    header = json.dumps(manifest, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 4)
    with gzip.GzipFile(filename=str(destination), mode='wb', mtime=0) as stream:
        stream.write(struct.pack('<I', len(header))); stream.write(header); stream.write(payload)


if __name__ == '__main__':
    export(Path(sys.argv[1]))

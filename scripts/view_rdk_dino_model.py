"""在本机查看当前 RDK_Dino 的 HOME 外观和碰撞体。"""

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import mujoco
import numpy as np

from export_rdk_dino_collision_view import CONTACT, SCENE, export, mesh_arrays


FRONTEND = Path(__file__).with_name('rdk_dino_model_view')
PROJECT = FRONTEND.parents[1]
THREE = FRONTEND / 'node_modules/three'
HOST = '127.0.0.1'
ASSETS = {
    '/': (FRONTEND / 'index.html', 'text/html; charset=utf-8'),
    '/style.css': (FRONTEND / 'style.css', 'text/css; charset=utf-8'),
    '/main.js': (FRONTEND / 'main.js', 'text/javascript; charset=utf-8'),
    '/viewer.js': (FRONTEND / 'viewer.js', 'text/javascript; charset=utf-8'),
    '/vendor/three.module.js': (THREE / 'build/three.module.js', 'text/javascript'),
    '/vendor/three.core.js': (THREE / 'build/three.core.js', 'text/javascript'),
    '/vendor/OrbitControls.js': (THREE / 'examples/jsm/controls/OrbitControls.js', 'text/javascript'),
}


def geometry_center(points, faces):
    """闭合且绕向一致时积分体积，开口或拓扑不完整时用表面积估算质心。"""
    # 每条边应恰好出现两次，且相邻三角面的边方向相反。
    starts = faces.ravel().astype(np.uint64)
    ends = faces[:, [1, 2, 0]].ravel().astype(np.uint64)
    keys = (np.minimum(starts, ends) << np.uint64(32)) | np.maximum(starts, ends)
    order = keys.argsort()
    keys = keys[order]
    forwards = (starts < ends)[order]
    closed = (len(keys) % 2 == 0
              and np.array_equal(keys[::2], keys[1::2])
              and np.all(keys[1:-1:2] != keys[2::2])
              and np.all(forwards[::2] != forwards[1::2]))

    origin = points.mean(axis=0, dtype=np.float64)
    triangles = points[faces] - origin
    if closed:
        volumes = np.einsum('ij,ij->i', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]))
        total = volumes.sum()
        # 避免正负相互抵消时除以接近零的体积。
        if abs(total) > max(1e-9, 1e-6 * np.abs(volumes).sum()):
            center = (volumes @ triangles.sum(axis=1)) / (4 * total) + origin
            if np.all((points.min(axis=0) <= center) & (center <= points.max(axis=0))):
                return center.tolist(), 'volume'

    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    center = np.average(triangles.mean(axis=1), weights=areas, axis=0) + origin
    return center.tolist(), 'surface'


def add_part_masses(parts, model, data):
    """用记录中的刚体系定位质心，旧称重表按几何编号估算质心。"""
    record = PROJECT / 'rdk_dino_current_mass_new.md'
    if not record.is_file():
        return
    legacy_geoms = None
    for line in record.read_text(encoding='utf-8').splitlines():
        fields = line.split('|')
        if len(fields) != 4 and len(fields) < 9:
            continue
        title = fields[1].split('`', 2)
        if len(title) != 3 or '::' not in title[1]:
            continue
        body_name, label = title[1].split('::', 1)
        has_center = len(fields) >= 9
        if has_center:
            name = fields[3].strip().strip('`')
        else:
            if legacy_geoms is None:
                index = FRONTEND / 'rdk_dino_part_geoms.json'
                legacy_geoms = json.loads(index.read_text(encoding='utf-8'))
            name = legacy_geoms.get(title[1])
        if name not in parts:
            continue
        mass_g = float(fields[2])
        if not np.isfinite(mass_g) or mass_g <= 0:
            raise ValueError(f'器件质量记录无效：{name}')
        mass = {'mass_g': mass_g}
        if has_center:
            body_id = model.body(body_name).id
            local_mm = np.array([float(value) for value in fields[4:7]])
            if not np.isfinite(local_mm).all():
                raise ValueError(f'器件质心记录无效：{name}')
            world_mm = data.xmat[body_id].reshape(3, 3) @ local_mm + 1000 * data.xpos[body_id]
            mass['com_mm'] = world_mm.tolist()
        else:
            points, faces = mesh_arrays(model, data, model.geom(name).id, visual=True)
            mass['com_mm'], mass['com_method'] = geometry_center(points, faces)
        parts[name].update(label=label, mass=mass)


def part_details(scene=SCENE, add_masses=add_part_masses, collision_labels=None):
    """使用编译后的惯性坐标，并由各机器人提供该模型的器件记录。"""
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('home').id)
    mujoco.mj_forward(model, data)
    parts = {}
    for index in range(model.ngeom):
        name = model.geom(index).name
        if name.startswith('visual_'):
            material = model.geom_matid[index]
            rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[index]
            parts[name] = {'rgba': rgba.tolist()}
    add_masses(parts, model, data)

    bodies = {
        model.body(index).name: {
            'mass_g': float(model.body_mass[index] * 1000),
            'com_mm': (data.xipos[index] * 1000).tolist(),
        }
        for index in range(1, model.nbody)
        if model.body_mass[index] > 0
    }
    total_mass = mujoco.mj_getTotalmass(model)
    world_center = (model.body_mass[1:] @ data.xipos[1:]) * (1000 / total_mass)
    robot = {'mass_g': total_mass * 1000, 'com_mm': world_center.tolist()}
    details = dict(parts=parts, bodies=bodies, robot=robot)
    # 固定脚部等辅助帧的惯性记在刚性连接的父刚体上，整机累加时仍只计一次。
    body_aliases = {}
    for index in range(1, model.nbody):
        if model.body_mass[index] > 0:
            continue
        owner = model.body_parentid[index]
        while owner > 0 and model.body_weldid[owner] == model.body_weldid[index]:
            if model.body_mass[owner] > 0:
                body_aliases[model.body(index).name] = model.body(owner).name
                break
            owner = model.body_parentid[owner]
    if body_aliases:
        details['body_aliases'] = body_aliases
    if collision_labels:
        details['collision_labels'] = collision_labels
    return json.dumps(details, ensure_ascii=False, allow_nan=False).encode('utf-8')


def make_handler(snapshot, details, model_name='RDK Dino'):
    """共用一套页面资源，并在返回首页时写入当前模型名称。"""
    model_title = escape(model_name).encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            """以普通二进制返回 gzip，由浏览器按快照格式解压一次。"""
            route = urlsplit(self.path).path
            if route == '/model.bin.gz':
                payload, content_type = snapshot, 'application/octet-stream'
            elif route == '/part-details.json':
                payload, content_type = details, 'application/json; charset=utf-8'
            elif route in ASSETS:
                path, content_type = ASSETS[route]
                payload = path.read_bytes()
                if route == '/':
                    payload = payload.replace(b'RDK Dino', model_title)
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def main(*, model_name='RDK Dino', scene=SCENE, contact_file=CONTACT,
         add_masses=add_part_masses, default_port=8765, collision_labels=None):
    """按各模型的入口编译当前工作树，端口独立时可以同时对照两台机器人。"""
    parser = argparse.ArgumentParser(description=f'在本机查看当前 {model_name} 的 HOME 外观和碰撞体。')
    parser.add_argument('--port', type=int, default=default_port, help='本机 HTTP 端口，0 表示自动分配')
    args = parser.parse_args()
    for path, _ in ASSETS.values():
        if not path.is_file():
            if path.is_relative_to(THREE):
                parser.exit(1, '请先运行 npm ci --prefix scripts/rdk_dino_model_view\n')
            parser.exit(1, f'缺少前端资源 {path.name}\n')
    print(f'正在编译当前 {model_name} 的三套接触模型…', flush=True)
    with TemporaryDirectory(prefix='robot-model-view-') as directory:
        output = Path(directory) / 'model.bin.gz'
        export(output, scene=scene, contact_file=contact_file)
        snapshot = output.read_bytes()
    details = part_details(scene, add_masses, collision_labels)
    handler = make_handler(snapshot, details, model_name)
    with ThreadingHTTPServer((HOST, args.port), handler) as server:
        print(f'{model_name} 模型查看器 http://{HOST}:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()

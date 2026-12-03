import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const VIEW_DIRECTION = new THREE.Vector3(2.6, -2.1, 1.0).normalize();
const FLOOR = 0x4bd2d3;
const SELF = 0xb49aff;
const PICKED = 0xffc66e;
const COM_COLORS = { robot: 0xff80c7, body: 0xa4ed79, part: 0xffde84 };

// 快照使用连续的毫米坐标和三角面索引，直接映射缓冲区以避免复制大网格。
export async function loadMeshes(modelResponse) {
  if (!modelResponse.ok || !modelResponse.body) throw new Error('模型快照读取失败');
  const stream = modelResponse.body.pipeThrough(new DecompressionStream('gzip'));
  const buffer = await new Response(stream).arrayBuffer();
  if (buffer.byteLength < 4) throw new Error('模型快照不完整');
  const headerLength = new DataView(buffer).getUint32(0, true);
  const meshStart = 4 + headerLength;
  if (headerLength % 4 || meshStart > buffer.byteLength) throw new Error('模型快照头无效');
  const header = new TextDecoder().decode(new Uint8Array(buffer, 4, headerLength));
  const entries = JSON.parse(header);
  if (!Array.isArray(entries) || !entries.length) throw new Error('模型快照中没有构件');
  return entries.map((entry) => {
    const { nv, nf, offset } = entry;
    const start = meshStart + offset;
    const faceStart = start + 12 * nv;
    if (![nv, nf, offset].every(Number.isSafeInteger) || nv < 1 || nf < 1 ||
        offset < 0 || offset % 4 || faceStart + 12 * nf > buffer.byteLength) {
      throw new Error('模型快照中的网格范围无效');
    }
    return {
      ...entry,
      vertices: new Float32Array(buffer, start, 3 * nv),
      indices: new Uint32Array(buffer, faceStart, 3 * nf),
    };
  });
}

// 颜色按接触掩码区分，轮廓只勾出凸包的主要边，避免把三角化对角线当结构边。
function collisionStyle(color, opacity, edgeOpacity) {
  return {
    surface: new THREE.MeshStandardMaterial({ color, opacity, transparent: true, depthWrite: false }),
    edge: new THREE.LineBasicMaterial({ color, opacity: edgeOpacity, transparent: true, depthWrite: false }),
  };
}

// 用跟随相机的靶标显示内部质心，缩放时固定像素大小并保留底下的构件点选。
function createComLayer(scene, entries, { robot, bodies }) {
  const layer = new THREE.Group();
  scene.add(layer);
  const icon = document.createElement('canvas');
  icon.width = icon.height = 64;
  const ctx = icon.getContext('2d');
  ctx.beginPath();
  ctx.arc(32, 32, 21, 0, Math.PI * 2);
  for (const [x, y, dx, dy] of [[7, 32, 9, 0], [48, 32, 9, 0], [32, 7, 0, 9], [32, 48, 0, 9]]) {
    ctx.moveTo(x, y);
    ctx.lineTo(x + dx, y + dy);
  }
  ctx.strokeStyle = '#161923';
  ctx.lineWidth = 10;
  ctx.stroke();
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(32, 32, 5, 0, Math.PI * 2);
  ctx.fillStyle = '#fff';
  ctx.fill();
  const texture = new THREE.CanvasTexture(icon);
  texture.colorSpace = THREE.SRGBColorSpace;
  const materials = Object.fromEntries(Object.entries(COM_COLORS).map(([kind, color]) => [kind,
    new THREE.SpriteMaterial({ map: texture, color, depthWrite: false, depthTest: false, sizeAttenuation: false }),
  ]));

  // 同一类质心共用材质，单个标记只保存位置和屏幕大小。
  function addMarker(properties, kind, pixels) {
    const sprite = new THREE.Sprite(materials[kind]);
    sprite.position.fromArray(properties.com_mm);
    sprite.userData.pixels = pixels;
    sprite.renderOrder = 12;
    sprite.visible = false;
    layer.add(sprite);
    return sprite;
  }

  const total = robot ? addMarker(robot, 'robot', 30) : null;
  if (total) total.renderOrder = 13;
  const bodyMarkers = new Map(Object.entries(bodies).map(([name, mass]) => [name, addMarker(mass, 'body', 18)]));
  const partMarkers = new Map();
  for (const entry of entries) {
    if (entry.mass && !partMarkers.has(entry.name)) partMarkers.set(entry.name, addMarker(entry.mass, 'part', 13));
  }

  // 选中标记单独绘制，孤立视图里也能检查该器件或碰撞体所属刚体。
  const active = addMarker({ com_mm: [0, 0, 0] }, 'part', 28);
  active.renderOrder = 14;
  return {
    // 跟踪相机投影的垂直比例，避免放大细手指时标记盖住整件。
    resize(camera, height) {
      const unitsPerPixel = 2 / (height * camera.projectionMatrix.elements[5]);
      for (const sprite of layer.children) sprite.scale.setScalar(unitsPerPixel * sprite.userData.pixels);
    },
    // 选中标记替代同位置的小标记，碰撞几何跟随实际带惯性的刚体。
    apply({ comMode, selected, isolate }) {
      layer.visible = comMode !== 'off';
      if (!layer.visible) return;
      const selectedMarker = selected && (selected.name.startsWith('visual_')
        ? partMarkers.get(selected.name) : bodyMarkers.get(selected.inertialBody));
      if (total) total.visible = !isolate;
      for (const sprite of bodyMarkers.values()) sprite.visible = !isolate && comMode === 'bodies' && sprite !== selectedMarker;
      for (const sprite of partMarkers.values()) sprite.visible = !isolate && comMode === 'parts' && sprite !== selectedMarker;
      active.visible = Boolean(selectedMarker);
      if (selectedMarker) {
        active.position.copy(selectedMarker.position);
        active.material = selectedMarker.material;
      }
    },
  };
}

// 外观和碰撞体共享 HOME 世界系，模式切换只替换材质与可见性。
export function createViewer(container, entries, mass, onSelect) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
  renderer.setClearColor(0x000000, 0);
  renderer.domElement.setAttribute('aria-label', container.dataset.modelName + ' 三维模型');
  container.append(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, .2, 4000);
  camera.up.set(0, 0, 1);
  camera.position.copy(VIEW_DIRECTION).multiplyScalar(470);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.minDistance = 1.25;
  controls.maxDistance = 1800;

  const ground = new THREE.GridHelper(640, 32, 0x516989, 0x334663);
  ground.rotation.x = Math.PI / 2;
  ground.position.z = -.3;
  ground.material.transparent = true;
  ground.material.opacity = .55;
  ground.material.depthWrite = false;
  ground.renderOrder = -10;
  scene.add(ground, new THREE.HemisphereLight(0xe1eeff, 0x8494b9, 2.1));
  const key = new THREE.DirectionalLight(0xffffff, 2.3);
  key.position.set(260, -210, 370);
  const fill = new THREE.DirectionalLight(0xc4d7ff, 1.0);
  fill.position.set(-260, 180, 180);
  scene.add(key, fill);

  const fullBounds = new THREE.Box3();
  const pickedVisual = new THREE.MeshStandardMaterial({ color: PICKED, emissive: 0x302006, roughness: .65 });
  const contactStyles = {
    floor: { solo: collisionStyle(FLOOR, .80, .85), overlay: collisionStyle(FLOOR, .14, .43), muted: collisionStyle(FLOOR, .14, .22) },
    self: { solo: collisionStyle(SELF, .80, .85), overlay: collisionStyle(SELF, .18, .49), muted: collisionStyle(SELF, .14, .22) },
    picked: collisionStyle(PICKED, .93, 1),
  };
  const objects = new Map();
  for (const entry of entries) {
    const isVisual = entry.name.startsWith('visual_');
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(entry.vertices, 3));
    geometry.setIndex(new THREE.BufferAttribute(entry.indices, 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    fullBounds.union(geometry.boundingBox);

    const [red, green, blue, alpha] = entry.rgba ?? [.60, .68, .78, 1];
    const color = new THREE.Color().setRGB(red, green, blue, THREE.SRGBColorSpace);
    const normal = isVisual ? new THREE.MeshStandardMaterial({ color, roughness: .78, opacity: alpha, transparent: alpha < 1 }) : null;
    const ghost = normal?.clone();
    if (ghost) {
      ghost.transparent = true;
      ghost.depthWrite = false;
    }
    const mesh = new THREE.Mesh(geometry, normal ?? contactStyles.floor.overlay.surface);
    mesh.userData.entry = entry;
    let edges = null;
    if (!isVisual) {
      edges = new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 18), contactStyles.floor.overlay.edge);
      edges.renderOrder = 3;
      mesh.add(edges);
    }
    mesh.visible = false;
    scene.add(mesh);
    objects.set(entry, { mesh, edges, normal, ghost });
  }

  const comLayer = createComLayer(scene, entries, mass);
  let paint = 0;
  let pickVisual = true;
  const visibleVisuals = [];
  const visibleCollisions = [];

  // 视图稳定时停绘，减少静态检查时的 GPU 占用。
  function draw() {
    if (!paint) {
      paint = requestAnimationFrame(() => {
        paint = 0;
        renderer.render(scene, camera);
      });
    }
  }

  // 聚焦小件和全机复位都按实际包围盒计算距离，窄屏也能放下整机。
  function fit(entry = null) {
    const bounds = entry ? objects.get(entry).mesh.geometry.boundingBox : fullBounds;
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    const direction = entry ? camera.position.clone().sub(controls.target).normalize() : VIEW_DIRECTION;
    const vertical = THREE.MathUtils.degToRad(camera.fov / 2);
    const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
    const distance = Math.max(controls.minDistance, 1.06 * sphere.radius / Math.sin(Math.min(vertical, horizontal)));
    controls.target.copy(sphere.center);
    camera.position.copy(sphere.center).addScaledVector(direction, distance);
    controls.update();
    draw();
  }

  // 尺寸变化时同步投影与画布，鼠标射线始终对应当前显示比例。
  function resize() {
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    if (width / height < camera.aspect) {
      const scale = Math.max(1, (Math.min(1, camera.aspect) * height) / width);
      const distance = camera.position.distanceTo(controls.target);
      const offset = camera.position.clone().sub(controls.target).normalize();
      camera.position.copy(controls.target).addScaledVector(offset, Math.min(controls.maxDistance, distance * scale));
    }
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    comLayer.resize(camera, height);
    renderer.setSize(width, height, false);
    draw();
  }

  // 只让当前配置中可见的网格参与射线查询，可在叠加时优先点选任意一层。
  function apply(state) {
    const { mode, profile, pick, selected, isolate } = state;
    pickVisual = pick === 'visual';
    visibleVisuals.length = 0;
    visibleCollisions.length = 0;
    for (const [entry, object] of objects) {
      const role = entry.profiles[profile];
      const visual = role === 'visual';
      const active = !!role && (mode === 'overlay' || (mode === 'visual') === visual);
      const isPicked = entry === selected;
      const { mesh, edges, normal, ghost } = object;
      mesh.visible = active && (!isolate || isPicked);
      if (!mesh.visible) continue;
      if (visual) {
        const translucent = mode === 'overlay' || Boolean(selected);
        ghost.opacity = normal.opacity * (selected ? .32 : .60);
        mesh.material = isPicked ? pickedVisual : translucent ? ghost : normal;
        mesh.renderOrder = 1;
        visibleVisuals.push(mesh);
      } else {
        const style = isPicked ? contactStyles.picked : contactStyles[role][selected ? 'muted' : mode === 'overlay' ? 'overlay' : 'solo'];
        mesh.material = style.surface;
        edges.material = style.edge;
        mesh.renderOrder = isPicked ? 4 : 2;
        edges.renderOrder = isPicked ? 5 : 3;
        visibleCollisions.push(mesh);
      }
    }
    comLayer.apply(state);
    draw();
  }

  const ray = new THREE.Raycaster();
  const point = new THREE.Vector2();
  const pointerTarget = renderer.domElement;
  let press = null;
  pointerTarget.addEventListener('pointerdown', (event) => {
    // 非主指针会进入 OrbitControls 的缩放或平移手势，此时取消待点选。
    press = event.isPrimary && event.button === 0 ? { id: event.pointerId, x: event.clientX, y: event.clientY } : null;
  });
  // 用移动阈值区分绕转与点选，拖动即使回到起点也不会改动选中件。
  function moved(event) {
    return Math.hypot(event.clientX - press.x, event.clientY - press.y) > 5;
  }
  pointerTarget.addEventListener('pointermove', (event) => {
    if (press?.id === event.pointerId && moved(event)) press = null;
  });
  pointerTarget.addEventListener('pointercancel', () => { press = null; });
  pointerTarget.addEventListener('pointerup', (event) => {
    if (press?.id !== event.pointerId || moved(event)) {
      press = null;
      return;
    }
    press = null;
    const rect = pointerTarget.getBoundingClientRect();
    point.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height);
    camera.updateMatrixWorld();
    ray.setFromCamera(point, camera);
    const first = pickVisual ? visibleVisuals : visibleCollisions;
    const second = pickVisual ? visibleCollisions : visibleVisuals;
    const hit = ray.intersectObjects(first, false)[0] ?? ray.intersectObjects(second, false)[0];
    onSelect(hit?.object.userData.entry ?? null);
  });

  controls.addEventListener('change', draw);
  resize();
  fit();
  new ResizeObserver(resize).observe(container);
  return { apply, fit };
}

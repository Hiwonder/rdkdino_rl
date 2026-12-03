import { createViewer, loadMeshes } from './viewer.js';

const ROLE_LABELS = { visual: '外观', floor: '可触地', self: '仅自碰撞' };
const BODY_LABELS = {
  trunk_base: '躯干', rear_module: '后舱', neck_pitch: '颈部俯仰',
  head_pitch: '头部俯仰', head_yaw: '头部偏航', head_roll: '头部侧摆',
  head_bottom: '头部底盖', mouth: '下颚',
  hip_yaw: '髋部偏航', hip_roll: '髋部侧摆', hip_pitch: '髋部俯仰',
  knee: '膝部', ankle: '踝部', foot: '脚部',
};
const SIDE_LABELS = { left: '左', right: '右' };
const SEGMENT_LABELS = { front: '前段', middle: '中段', rear: '后段' };
const COM_METHOD_LABELS = { volume: '体积估算', surface: '表面估算' };
const integerFormat = new Intl.NumberFormat('zh-CN');
const massFormat = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 3 });
const comFormat = new Intl.NumberFormat('zh-CN', {
  minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: 'negative',
});
const ui = Object.fromEntries(Array.from(document.querySelectorAll('[id]'), (node) => [node.id, node]));
const toggles = Array.from(document.querySelectorAll('[data-profile], [data-mode], [data-pick], [data-com-mode]'));
const state = { mode: 'overlay', profile: 'ground', pick: 'visual', comMode: 'overview', selected: null, isolate: false };

// 保留小器件的称重精度，缺少实测值的器件仍可显示质心。
function massText(mass) {
  return Number.isFinite(mass?.mass_g) ? massFormat.format(mass.mass_g) + ' g' : '暂无记录';
}

// 同时显示坐标轴和估算方式，便于对应 HOME 姿态并判断坐标来源。
function comText(mass) {
  if (!mass?.com_mm) return '暂无记录';
  const coordinates = mass.com_mm.map((value, axis) => 'XYZ'[axis] + ' ' + comFormat.format(value)).join(' · ');
  const method = COM_METHOD_LABELS[mass.com_method];
  return coordinates + ' mm' + (method ? '（' + method + '）' : '');
}

// 保留刚体原名可查，同时让左右部位及其中文名能用于搜索。
function bodyLabel(name) {
  const side = /^(left|right)_(.+)$/.exec(name);
  return side ? SIDE_LABELS[side[1]] + (BODY_LABELS[side[2]] ?? side[2]) : BODY_LABELS[name] ?? name;
}

// 采用模型自己的碰撞体名称，通用分段规则继续覆盖 RDK Dino 的已有编号。
function labelFor(name, details, collisionLabels) {
  const label = details[name]?.label ?? collisionLabels[name];
  if (label) return label;
  const shell = /^trunk_shell_(left|right)_(front|middle|rear)_collision$/.exec(name);
  if (shell) return SIDE_LABELS[shell[1]] + '侧躯壳 · ' + SEGMENT_LABELS[shell[2]];
  const pad = /^(left|right)_foot_collision$/.exec(name);
  if (pad) return SIDE_LABELS[pad[1]] + '脚垫';
  return name;
}

// 视图与列表使用同一筛选规则，避免选到当前接触配置中停用的几何。
function isInView(entry) {
  const role = entry.profiles[state.profile];
  if (!role) return false;
  return state.mode === 'overlay' || (state.mode === 'visual') === (role === 'visual');
}

// 等待网格与标签同时就绪，避免用户在半载入时切换配置。
async function start() {
  const [entries, metadata] = await Promise.all([
    fetch('./model.bin.gz').then(loadMeshes),
    fetch('./part-details.json').then((response) => {
      if (!response.ok) throw new Error('结构件属性读取失败');
      return response.json();
    }),
  ]);
  const { parts: details = metadata, bodies = {}, robot,
    collision_labels: collisionLabels = {}, body_aliases: bodyAliases = {} } = metadata;
  for (const entry of entries) {
    entry.label = labelFor(entry.name, details, collisionLabels);
    entry.inertialBody = bodyAliases[entry.body] ?? entry.body;
    entry.rgba = details[entry.name]?.rgba;
    entry.mass = details[entry.name]?.mass;
    entry.searchText = [entry.label, entry.name, entry.body, bodyLabel(entry.body)].join(' ').toLowerCase();
  }
  if (robot) {
    ui['robot-mass'].textContent = massText(robot);
    ui['robot-com'].textContent = comText(robot);
    ui['mass-summary'].hidden = false;
  }
  const viewer = createViewer(ui.viewport, entries, { robot, bodies }, (entry) => select(entry, true));
  const rows = new Map();
  const openGroups = new Set([entries[0].body]);

  // 列表选择与三维点选复用同一个状态，选中件始终拥有唯一高亮。
  function select(entry, bringIntoView = false) {
    if (entry !== state.selected) state.isolate = false;
    state.selected = entry;
    updateSelection(bringIntoView);
  }

  // 保留搜索词与展开状态，让切换视图后可继续检查相同部位。
  function renderList() {
    const query = ui.search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    if (!query.length) {
      for (const group of ui['part-list'].querySelectorAll('details')) {
        if (group.dataset.filtered) continue;
        if (group.open) openGroups.add(group.dataset.body);
        else openGroups.delete(group.dataset.body);
      }
    }
    rows.clear();
    const groups = new Map();
    const counts = { visual: 0, floor: 0, self: 0 };
    for (const entry of entries) {
      if (!isInView(entry)) continue;
      const role = entry.profiles[state.profile];
      counts[role]++;
      if (!query.every((term) => entry.searchText.includes(term) || ROLE_LABELS[role].includes(term))) continue;
      if (!groups.has(entry.body)) groups.set(entry.body, []);
      groups.get(entry.body).push(entry);
    }
    const countsText = [];
    if (state.mode !== 'collision') countsText.push('外观 ' + counts.visual);
    if (state.mode !== 'visual') countsText.push('碰撞 ' + (counts.floor + counts.self));
    ui.count.textContent = countsText.join(' · ');

    const fragment = document.createDocumentFragment();
    for (const [body, parts] of groups) {
      const group = document.createElement('details');
      group.className = 'part-group';
      group.dataset.body = body;
      if (query.length) group.dataset.filtered = 'true';
      group.open = Boolean(query.length) || openGroups.has(body) || state.selected?.body === body;
      const heading = document.createElement('summary');
      heading.textContent = bodyLabel(body);
      const count = document.createElement('span');
      count.className = 'group-count';
      count.textContent = parts.length;
      heading.append(count);
      if (bodies[body]) {
        const mass = document.createElement('span');
        mass.className = 'group-mass';
        mass.textContent = massText(bodies[body]);
        mass.setAttribute('aria-label', '刚体质量 ' + mass.textContent);
        heading.append(mass);
      }
      group.append(heading);
      for (const entry of parts) {
        const role = entry.profiles[state.profile];
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'part';
        button.dataset.geom = entry.name;
        button.setAttribute('aria-pressed', String(entry === state.selected));
        button.setAttribute('aria-label', entry.label + '，' + ROLE_LABELS[role]);
        const marker = document.createElement('i');
        marker.className = 'dot ' + role;
        const text = document.createElement('span');
        text.className = 'part-text';
        const name = document.createElement('span');
        name.className = 'part-name';
        name.textContent = entry.label;
        text.append(name);
        if (entry.label !== entry.name) {
          const identifier = document.createElement('span');
          identifier.className = 'part-id';
          identifier.textContent = entry.name;
          text.append(identifier);
        }
        button.append(marker, text);
        if (Number.isFinite(entry.mass?.mass_g)) {
          const mass = document.createElement('span');
          mass.className = 'part-mass';
          mass.textContent = massText(entry.mass);
          button.append(mass);
          button.setAttribute('aria-label', button.getAttribute('aria-label') + '，' + mass.textContent);
        }
        button.addEventListener('click', () => select(entry));
        rows.set(entry, button);
        group.append(button);
      }
      fragment.append(group);
    }
    if (!groups.size) {
      const empty = document.createElement('p');
      empty.className = 'empty-list';
      empty.textContent = '当前视图没有匹配的构件。';
      fragment.append(empty);
    }
    ui['part-list'].replaceChildren(fragment);
  }

  // 碰撞代理显示所属刚体的惯性，固定帧同时保留原部位和质量归属。
  function updateSelection(bringIntoView = false) {
    viewer.apply(state);
    const entry = state.selected;
    for (const [part, row] of rows) row.setAttribute('aria-pressed', String(part === entry));
    ui['selection-empty'].hidden = Boolean(entry);
    ui['selection-details'].hidden = !entry;
    ui.isolate.setAttribute('aria-pressed', String(state.isolate));
    ui.isolate.textContent = state.isolate ? '恢复显示' : '仅显示选中件';
    const role = entry?.profiles[state.profile];
    const collision = Boolean(role && role !== 'visual');
    const bodyMass = collision ? bodies[entry.inertialBody] : undefined;
    const showCom = state.comMode !== 'off';
    ui['legend-com-robot'].hidden = !showCom || !robot || state.isolate;
    ui['legend-com-bodies'].hidden = !showCom || !(
      (state.comMode === 'bodies' && !state.isolate && Object.keys(bodies).length) || bodyMass
    );
    ui['legend-com-parts'].hidden = !showCom || !(
      (state.comMode === 'parts' && !state.isolate && entries.some((part) => part.mass)) || entry?.mass
    );
    if (!entry) return;
    const mass = collision ? bodyMass : entry.mass;
    ui['selection-mass-label'].textContent = collision ? '刚体质量' : '器件质量';
    ui['selection-com-label'].textContent = collision ? '刚体质心' : '器件质心';
    ui['selection-mass'].textContent = massText(mass);
    ui['selection-com'].textContent = comText(mass);
    ui['selection-role'].textContent = ROLE_LABELS[role];
    ui['selection-title'].textContent = entry.label;
    const partBody = bodyLabel(entry.body) + ' · ' + entry.body;
    const inertiaOwner = collision && entry.inertialBody !== entry.body
      ? ' · 惯性归属 ' + bodyLabel(entry.inertialBody) : '';
    ui['selection-body'].textContent = partBody + inertiaOwner;
    ui['selection-name'].textContent = entry.name;
    ui['selection-size'].textContent = integerFormat.format(entry.nv) + ' 顶点 · ' + integerFormat.format(entry.nf) + ' 三角面';
    const row = rows.get(entry);
    if (bringIntoView && row) {
      row.parentElement.open = true;
      row.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
  }

  // 同名几何可在两套配置中使用不同凸包，因此切换时重新解析选中件。
  function updateView() {
    const name = state.selected?.name;
    state.selected = entries.find((entry) => entry.name === name && isInView(entry)) ?? null;
    if (!state.selected) state.isolate = false;
    for (const button of toggles) {
      const [key, value] = Object.entries(button.dataset)[0];
      button.setAttribute('aria-pressed', String(state[key] === value));
    }
    ui['pick-control'].hidden = state.mode !== 'overlay';
    for (const part of ui.legend.children) {
      if (part.id.startsWith('legend-com-')) continue;
      const style = part.firstElementChild.classList;
      const visual = style.contains('visual');
      part.hidden = !style.contains('selected') && state.mode !== 'overlay' && (state.mode === 'visual') !== visual;
    }
    renderList();
    updateSelection();
  }

  for (const button of toggles) {
    button.disabled = false;
    const [key, value] = Object.entries(button.dataset)[0];
    button.addEventListener('click', () => {
      state[key] = value;
      if (key === 'mode' || key === 'profile') {
        updateView();
      } else {
        for (const option of toggles) {
          if (key in option.dataset) option.setAttribute('aria-pressed', String(option === button));
        }
        updateSelection();
      }
    });
  }
  ui.search.disabled = ui['fit-all'].disabled = false;
  ui.search.addEventListener('input', renderList);
  ui['fit-all'].addEventListener('click', () => viewer.fit());
  ui.clear.addEventListener('click', () => select(null));
  ui.focus.addEventListener('click', () => viewer.fit(state.selected));
  ui.isolate.addEventListener('click', () => {
    state.isolate = !state.isolate;
    updateSelection();
  });
  document.addEventListener('keydown', (event) => {
    if (!event.defaultPrevented && event.key === 'Escape' && state.selected &&
        (document.activeElement !== ui.search || !ui.search.value)) select(null);
  });
  updateView();
  ui.legend.hidden = false;
  ui['stage-status'].hidden = true;
}

start().catch((error) => {
  console.error(error);
  const status = ui['stage-status'];
  status.classList.add('error');
  status.textContent = '无法显示模型。请使用支持 WebGL 2 的浏览器并检查启动终端。' + error.message;
});

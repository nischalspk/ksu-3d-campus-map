// Flat vector basemaps (Base Map, Perspective View, Grayscale): a second, unlit scene drawn from
// data/vector.json and the grounds traced from the official KSU map. Colours are exact (no tone mapping).
import * as THREE from 'three';

export const BASEMAPS = [
  ['campus3d', '3D Campus'], ['base', 'Base Map'], ['persp', 'Perspective View'], ['gray', 'Grayscale'],
  ['aerial-l', 'Aerial with labels'], ['aerial', 'Aerial Imagery'],
];
export const isVector = (id) => id === 'base' || id === 'persp' || id === 'gray';
export const isTopDown = (id) => id !== 'campus3d' && id !== 'persp';

const COLOR = {
  land: '#f3f0ea', campus: '#cbdabc', green: '#d3e6bd', water: '#a9d3ee', parking: '#d9d9d9',
  casing: '#d6d2ca', road: '#ffffff', majorCasing: '#e0a860', major: '#fbd08a', path: '#ffffff', rail: '#b4b0a8',
  roof: '#dcd6cc', wall: '#bdb6aa', edge: '#b9b2a6', ksuRoof: '#1f6b45', ksuWall: '#154b31', ksuEdge: '#0d3a25',
  turf: '#8fbf6c', turfDark: '#2f6a3a', court: '#6d7076', track: '#7e7e82', dirt: '#dcc08f', line: '#ffffff',
  turfDark2: '#77a858', infield: '#77a858', mound: '#d9c29c', plaza: '#e9e2d3', pool: '#6fb4e6', gold: '#f2c230', outline: '#e3a81c', text: '#4a4a4a',
};
const gray = (hex) => {
  const c = new THREE.Color(hex), v = Math.round((0.3 * c.r + 0.59 * c.g + 0.11 * c.b) * 255);
  return `rgb(${v},${v},${v})`;
};

const MAJOR = /^(motorway|trunk|primary|secondary)(_link)?$/;
const WIDTH = { motorway: 18, trunk: 16, primary: 14, secondary: 12, tertiary: 10, residential: 8, unclassified: 8, service: 5 };

function builder() {
  const pos = [];
  const tri = (a, b, c) => pos.push(...a, ...b, ...c);
  return {
    pos, tri,
    polygon(rings, z = 0) {                // first ring is the outline, the others are holes
      const v = rings.map((r) => r.map(([x, y]) => new THREE.Vector2(x, y)));
      const all = v.flat();
      for (const f of THREE.ShapeUtils.triangulateShape(v[0], v.slice(1))) tri(...f.map((i) => [all[i].x, all[i].y, z]));
    },
    line(pts, width, z = 0, round = true) {
      const h = width / 2;
      for (let i = 1; i < pts.length; i++) {
        const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], L = Math.hypot(x1 - x0, y1 - y0) || 1;
        const nx = -(y1 - y0) / L * h, ny = (x1 - x0) / L * h;
        tri([x0 + nx, y0 + ny, z], [x0 - nx, y0 - ny, z], [x1 + nx, y1 + ny, z]);
        tri([x1 + nx, y1 + ny, z], [x0 - nx, y0 - ny, z], [x1 - nx, y1 - ny, z]);
      }
      if (round && width > 3) {
        for (const [x, y] of pts) {
          for (let k = 0; k < 8; k++) {
            const a = (k / 8) * Math.PI * 2, b = ((k + 1) / 8) * Math.PI * 2;
            tri([x, y, z], [x + h * Math.cos(a), y + h * Math.sin(a), z], [x + h * Math.cos(b), y + h * Math.sin(b), z]);
          }
        }
      }
    },
  };
}

// lettering on a canvas; with an aspect the text is squeezed into a band of that shape
function textMaterial(text, ink, halo, aspect, depth = false) {
  const c = document.createElement('canvas'), ctx = c.getContext('2d'), font = '800 44px system-ui, "Segoe UI", sans-serif';
  ctx.font = font;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  c.height = 60; c.width = aspect ? Math.round(60 * aspect) : w;
  ctx.font = font; ctx.textBaseline = 'middle'; ctx.textAlign = 'center';
  if (halo) { ctx.lineWidth = 9; ctx.lineJoin = 'round'; ctx.strokeStyle = halo; ctx.strokeText(text, c.width / 2, 31, c.width); }
  ctx.fillStyle = ink; ctx.fillText(text, c.width / 2, 31, c.width - 8);
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
  return new THREE.MeshBasicMaterial({ map, transparent: true, toneMapped: false, depthTest: depth, depthWrite: false });
}

// The same grounds and small structures in the lit 3D campus, laid over the terrain (local z-up).
const LIT = {
  turf: '#4c7a2f', turfDark: '#173f22', turfDark2: '#3f6a28', infield: '#4c7a2f', mound: '#a9885c', dirt: '#a9885c', court: '#3b4044', track: '#55565a',
  line: '#d9dcd6', gold: '#c79a22', plaza: '#a79f90', pool: '#2f6d93',
  tent: '#2f6f60', board: '#1d5c3a', pole: '#8d9296', lamp: '#d8dadc', dugout: '#1c4b32', shed: '#cfc9bd',
  panel: '#2a3f66', tank: '#3a78a8', brick: '#7d3f2e', iron: '#2b2b2b',
};
export function buildGrounds3D(features, groundZ) {
  const group = new THREE.Group(), mats = {};
  const mat = (k, offset) => (mats[k + offset] ||= new THREE.MeshStandardMaterial({
    color: LIT[k], roughness: 0.92, metalness: 0, side: THREE.DoubleSide,
    polygonOffset: offset > 0, polygonOffsetFactor: -offset, polygonOffsetUnits: -offset * 4,
  }));
  const flat = new Map();                       // one mesh per kind and layer
  const push = (k, layer, a, b, c) => {
    const key = `${k} ${layer}`;
    if (!flat.has(key)) flat.set(key, []);
    for (const [x, y] of [a, b, c]) flat.get(key).push(x, y, groundZ(x, y) + 0.22 + layer * 0.05);
  };
  const split = (k, layer, a, b, c) => {        // subdivide until the pieces follow the slope
    const d = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
    const ab = d(a, b), bc = d(b, c), ca = d(c, a), m = Math.max(ab, bc, ca);
    if (m <= 6) { push(k, layer, a, b, c); return; }
    const [p, q, r] = m === ab ? [a, b, c] : m === bc ? [b, c, a] : [c, a, b];
    const h = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
    split(k, layer, p, h, r); split(k, layer, h, q, r);
  };
  const LAYER = { infield: 4, mound: 5, plaza: 1, turfDark2: 1, turf: 2, turfDark: 3, dirt: 3, court: 3, track: 3, pool: 3, gold: 4, line: 5 };
  for (const f of features.areas || []) {
    const v = f.r.map((r) => r.map(([x, y]) => new THREE.Vector2(x, y))), all = v.flat();
    for (const t of THREE.ShapeUtils.triangulateShape(v[0], v.slice(1))) {
      split(f.k, LAYER[f.k] || 2, ...t.map((i) => [all[i].x, all[i].y]));
    }
  }
  for (const f of features.lines || []) {
    const b = builder();
    b.line(f.p, f.w, 0, false);
    for (let i = 0; i < b.pos.length; i += 9) {
      split(f.k, LAYER[f.k] || 5, [b.pos[i], b.pos[i + 1]], [b.pos[i + 3], b.pos[i + 4]], [b.pos[i + 6], b.pos[i + 7]]);
    }
  }
  const mesh = (pos, material) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, material);
    m.receiveShadow = true;
    group.add(m);
    return m;
  };
  for (const [key, pos] of flat) {
    const [k, layer] = key.split(' ');
    for (let i = 0; i < pos.length; i += 9) {   // every triangle faces up
      const ux = pos[i + 3] - pos[i], uy = pos[i + 4] - pos[i + 1], vx = pos[i + 6] - pos[i], vy = pos[i + 7] - pos[i + 1];
      if (ux * vy - uy * vx < 0) for (let j = 0; j < 3; j++) [pos[i + 3 + j], pos[i + 6 + j]] = [pos[i + 6 + j], pos[i + 3 + j]];
    }
    mesh(pos, mat(k, +layer));
  }
  const bodies = {};
  for (const s of features.solids || []) {
    if (s.vector) continue;                       // built as real geometry in the mesh
    const zs = s.p.map(([x, y]) => groundZ(x, y)), z0 = Math.min(...zs) + s.z0, z1 = z0 + s.h;
    const pos = (bodies[s.k] ||= []);
    const v = s.p.map(([x, y]) => new THREE.Vector2(x, y));
    for (const t of THREE.ShapeUtils.triangulateShape(v, [])) for (const i of t) pos.push(v[i].x, v[i].y, z1);
    const ccw = THREE.ShapeUtils.area(v) > 0;
    s.p.forEach((p, i) => {
      const [a, b] = ccw ? [p, s.p[(i + 1) % s.p.length]] : [s.p[(i + 1) % s.p.length], p];
      pos.push(a[0], a[1], z0, b[0], b[1], z0, b[0], b[1], z1, a[0], a[1], z0, b[0], b[1], z1, a[0], a[1], z1);
    });
  }
  for (const [k, pos] of Object.entries(bodies)) mesh(pos, mat(k, 0)).castShadow = true;
  for (const t of features.texts || []) {       // end-zone lettering
    const [ax, ay] = t.a, [bx, by] = t.b, len = Math.hypot(bx - ax, by - ay), ang = Math.atan2(by - ay, bx - ax);
    const g = new THREE.PlaneGeometry(len, t.h, 24, 6), p = g.attributes.position;
    const cx = (ax + bx) / 2, cy = (ay + by) / 2, cos = Math.cos(ang), sin = Math.sin(ang);
    for (let i = 0; i < p.count; i++) {
      const x = cx + p.getX(i) * cos - p.getY(i) * sin, y = cy + p.getX(i) * sin + p.getY(i) * cos;
      p.setXYZ(i, x, y, groundZ(x, y) + 0.62);
    }
    const ink = textMaterial(t.t, t.c || '#e8c030', null, len / t.h, true);
    Object.assign(ink, { polygonOffset: true, polygonOffsetFactor: -8, polygonOffsetUnits: -32 });
    group.add(new THREE.Mesh(g, ink));
  }
  return group;
}

export function buildVectorScene(data, features, boundary) {
  const scene = new THREE.Scene(), root = new THREE.Group();
  root.rotation.x = -Math.PI / 2;           // local (x, y, z) -> three (x, z, -y), as the 3D scene
  scene.add(root);
  const mats = {};
  const mat = (role, flat = true) => (mats[role] ||= new THREE.MeshBasicMaterial({
    color: COLOR[role], side: THREE.DoubleSide, toneMapped: false, depthTest: !flat, depthWrite: !flat,
  }));
  const add = (b, role, order, flat = true) => {
    if (!b.pos.length) return;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(b.pos, 3));
    const m = new THREE.Mesh(g, mat(role, flat));
    m.renderOrder = order; m.frustumCulled = false;
    root.add(m);
  };
  const area = (list, role, order) => { const b = builder(); for (const r of list || []) b.polygon(r); add(b, role, order); };

  const land = builder();
  land.polygon([[[-60000, -60000], [60000, -60000], [60000, 60000], [-60000, 60000]]]);
  add(land, 'land', 0);
  area((boundary || []).map((r) => [r]), 'campus', 1);
  area(data.green, 'green', 2);
  area(data.water, 'water', 3);
  area(data.parking, 'parking', 4);

  const roads = { casing: builder(), road: builder(), majorCasing: builder(), major: builder() };
  for (const r of data.roads) {
    const big = MAJOR.test(r.c), w = WIDTH[r.c.replace('_link', '')] || 6;
    roads[big ? 'majorCasing' : 'casing'].line(r.p, w + 2.2);
    roads[big ? 'major' : 'road'].line(r.p, w);
  }
  add(roads.casing, 'casing', 6); add(roads.majorCasing, 'majorCasing', 7);
  add(roads.road, 'road', 8); add(roads.major, 'major', 9);
  const paths = builder(), rail = builder();
  for (const p of data.paths) paths.line(p, 2.2);
  for (const p of data.rail) rail.line(p, 2, 0, false);
  add(paths, 'path', 10); add(rail, 'rail', 11);

  // grounds from the official campus map: fields, courts, track... in drawing order
  (features?.areas || []).forEach((f, i) => area([f.r], f.k, 12 + i * 0.001));
  (features?.lines || []).forEach((f, i) => { const b = builder(); b.line(f.p, f.w, 0, false); add(b, f.k, 13 + i * 0.001); });

  const extra = builder();
  for (const s of features?.solids || []) if (s.k !== 'pole' && s.k !== 'lamp') extra.polygon([s.p], s.z0 + s.h);
  add(extra, 'wall', 20, false);
  for (const t of features?.texts || []) {
    const [ax, ay] = t.a, [bx, by] = t.b, len = Math.hypot(bx - ax, by - ay);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(len, t.h), textMaterial(t.t, t.c || '#f6d44a', null, len / t.h, false));
    m.position.set((ax + bx) / 2, (ay + by) / 2, 0.15); m.rotation.z = Math.atan2(by - ay, bx - ax); m.renderOrder = 19;
    root.add(m);
  }

  // buildings: walls up to the measured height, roof on top, a fine outline round the roof
  const kinds = [{ roof: builder(), wall: builder(), edge: [] }, { roof: builder(), wall: builder(), edge: [] }];
  for (const b of data.buildings) {
    const K = kinds[b.k], h = b.h;
    K.roof.polygon(b.r, h);
    for (const ring of b.r) {
      ring.forEach(([x0, y0], i) => {
        const [x1, y1] = ring[(i + 1) % ring.length];
        K.wall.tri([x0, y0, 0], [x1, y1, 0], [x1, y1, h]);
        K.wall.tri([x0, y0, 0], [x1, y1, h], [x0, y0, h]);
        K.edge.push(x0, y0, h + 0.1, x1, y1, h + 0.1);
      });
    }
  }
  [['wall', 'roof', 'edge'], ['ksuWall', 'ksuRoof', 'ksuEdge']].forEach(([wall, roof, edge], k) => {
    add(kinds[k].wall, wall, 20, false);
    add(kinds[k].roof, roof, 21, false);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(kinds[k].edge, 3));
    mats[edge] = new THREE.LineBasicMaterial({ color: COLOR[edge], toneMapped: false });
    const l = new THREE.LineSegments(g, mats[edge]);
    l.renderOrder = 22; l.frustumCulled = false;
    root.add(l);
  });

  if (boundary) {                            // the campus outline, gold, on the ground
    const b = builder();
    for (const r of boundary) b.line([...r, r[0]], 5);
    add(b, 'outline', 14);
  }

  // street names, lying along the longest stretch of each named street near the campus
  const best = new Map();
  for (const r of data.roads) {
    if (!r.n) continue;
    for (let i = 1; i < r.p.length; i++) {
      const [x0, y0] = r.p[i - 1], [x1, y1] = r.p[i], L = Math.hypot(x1 - x0, y1 - y0);
      if (Math.abs(x0) < 1100 && Math.abs(y0 + 300) < 1200 && L > (best.get(r.n)?.L || 45)) best.set(r.n, { L, x0, y0, x1, y1 });
    }
  }
  for (const [n, s] of best) {
    const mat2 = textMaterial(n, COLOR.text, '#ffffff'), img = mat2.map.image;
    const H = 11, m = new THREE.Mesh(new THREE.PlaneGeometry(H * img.width / img.height, H), mat2);
    let ang = Math.atan2(s.y1 - s.y0, s.x1 - s.x0);
    if (ang > Math.PI / 2) ang -= Math.PI; else if (ang < -Math.PI / 2) ang += Math.PI;   // never upside down
    m.position.set((s.x0 + s.x1) / 2, (s.y0 + s.y1) / 2, 0.2);
    m.rotation.z = ang; m.renderOrder = 30;
    root.add(m);
  }

  return {
    scene,
    theme(id) {
      const g = id === 'gray';
      for (const [role, m] of Object.entries(mats)) m.color.set(g ? gray(COLOR[role]) : COLOR[role]);
      // on the gray map campus buildings still read darker than the town
      if (g) { mats.ksuRoof?.color.set('#6f6f6f'); mats.ksuWall?.color.set('#545454'); mats.outline?.color.set('#7d7d7d'); }
      scene.background = mats.land.color;
    },
  };
}

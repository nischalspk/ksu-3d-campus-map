// "Find a Route": walking and driving distance and time between campus places, over the
// OpenStreetMap roads and paths in data/routes.json (scripts/make_routes.py).
import * as THREE from 'three';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const WALK = 1, FWD = 2, BACK = 4, STEPS = 8;
const M_PER_MILE = 1609.344, MPH = 0.44704;
const SPEEDS = [[2.5, 'Slow walk'], [3.0, 'Average walk'], [3.5, 'Brisk walk'], [4.0, 'Fast walk']];
const COLOR = { walk: '#1e7bff', drive: '#a23bd6' };
// places the official map names but the 3D map has no building for (local metres, from the traced grounds)
const EXTRA = {
  'Track': [481, -968], 'Tennis Complex': [537, -1087], 'Baseball Field': [258, -1015], 'Football Practice Fields': [590, -1065],
  'Aquaculture Production Lab Water Reservoir': [161, -890],
};

export function campusPlaces(places, cards) {
  const byId = new Map(places.map((p) => [p.id, p]));
  const out = [], done = new Set();
  for (const c of cards || []) {
    const own = byId.get(c.place), near = byId.get(c.near);
    const xy = own?.anchor || c.pos || EXTRA[c.name] || near?.anchor;
    if (!xy) continue;                                    // farm buildings etc. with no known position
    if (own) done.add(own.id);
    out.push({ name: c.name, xy: [xy[0], xy[1]], note: !own && !c.pos && !EXTRA[c.name] ? `near ${near.name}` : c.cats[0] || '',
               alias: [own?.name, ...c.cats].join(' '), id: c.place || null });
  }
  for (const p of places) if (!done.has(p.id)) out.push({ name: p.name, xy: [p.anchor[0], p.anchor[1]], note: '', alias: '', id: p.id });
  return out;
}

// ---------- shortest paths -----------------------------------------------------------------------
class Heap {
  constructor() { this.a = []; }
  push(k, v) {
    const a = this.a; let i = a.push([k, v]) - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (a[p][0] <= k) break; a[i] = a[p]; i = p; }
    a[i] = [k, v];
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= a.length) break;
        if (c + 1 < a.length && a[c + 1][0] < a[c][0]) c++;
        if (a[c][0] >= last[0]) break;
        a[i] = a[c]; i = c;
      }
      a[i] = last;
    }
    return top;
  }
}

export function buildNetwork(data) {
  const xy = data.nodes, n = xy.length / 2;
  const graph = { walk: Array.from({ length: n }, () => []), stepless: Array.from({ length: n }, () => []), drive: Array.from({ length: n }, () => []) };
  for (const [a, b, d, flags, mph, walkCost, driveCost] of data.edges) {
    if (flags & WALK) {
      for (const [u, v] of [[a, b], [b, a]]) {
        const e = { v, d, cost: d * walkCost, t: 0 };
        graph.walk[u].push(e);
        if (!(flags & STEPS)) graph.stepless[u].push(e);
      }
    }
    for (const [u, v, ok] of [[a, b, flags & FWD], [b, a, flags & BACK]]) {
      if (ok) { const t = d / (mph * MPH); graph.drive[u].push({ v, d, cost: t * driveCost, t }); }
    }
  }
  return { xy, graph };
}

// Cheapest way from point A to point B. Both ends may join the network at any point close to them.
function search({ xy, graph }, kind, A, B) {
  const g = graph[kind], drive = kind === 'drive', footCost = drive ? 1 / (3 * MPH) : 3;   // off the mapped network costs extra, so ends stay short
  const ends = (P) => {
    const near = [];
    let best = Infinity;
    for (let i = 0; i < g.length; i++) {
      if (!g[i].length) continue;
      const d = Math.hypot(xy[2 * i] - P[0], xy[2 * i + 1] - P[1]);
      if (d < best) best = d;
      if (d < best + 60) near.push([i, d]);
    }
    return near.filter(([, d]) => d <= best + (drive ? 60 : 35));
  };
  const goals = new Map(ends(B)), cost = new Map(), from = new Map(), start = new Map(), heap = new Heap();
  for (const [i, d] of ends(A)) { cost.set(i, d * footCost); start.set(i, d); heap.push(d * footCost, i); }
  let bestCost = Infinity, bestNode = -1;
  while (heap.a.length) {
    const [c, u] = heap.pop();
    if (c >= bestCost) break;
    if (c > cost.get(u)) continue;
    if (goals.has(u) && c + goals.get(u) * footCost < bestCost) { bestCost = c + goals.get(u) * footCost; bestNode = u; }
    for (const e of g[u]) {
      const nc = c + e.cost;
      if (nc < (cost.get(e.v) ?? Infinity)) { cost.set(e.v, nc); from.set(e.v, [u, e]); heap.push(nc, e.v); }
    }
  }
  if (bestNode < 0) return null;
  const line = [];
  let u = bestNode, dist = 0, time = 0;
  for (;;) {
    line.push([xy[2 * u], xy[2 * u + 1]]);
    const step = from.get(u);
    if (!step) break;
    dist += step[1].d; time += step[1].t; u = step[0];
  }
  line.reverse();
  return { line, dist, time, legs: [[A, line[0]], [line.at(-1), B]], legDist: [start.get(u), goals.get(bestNode)] };
}

export function findRoute(net, A, B, { mph, avoidStairs }) {
  const walk = search(net, avoidStairs ? 'stepless' : 'walk', A, B), drive = search(net, 'drive', A, B);
  const out = {};
  if (walk) {
    const dist = walk.dist + walk.legDist[0] + walk.legDist[1];
    out.walk = { ...walk, total: dist, seconds: dist / (mph * MPH), onFoot: dist };
  }
  if (drive) {
    const onFoot = drive.legDist[0] + drive.legDist[1];
    out.drive = { ...drive, total: drive.dist + onFoot, seconds: drive.time + onFoot / (mph * MPH), onFoot };
  }
  return out;
}

export const miles = (m) => (m < 0.1 * M_PER_MILE ? `${Math.round((m * 3.28084) / 10) * 10} ft` : `${(m / M_PER_MILE).toFixed(2)} mi`);
export const minutes = (s) => (s < 45 ? 'under 1 min' : `${Math.max(1, Math.round(s / 60))} min`);

// ---------- panel and drawing ---------------------------------------------------------------------
// app: { places, loadNetwork, b2t, groundZ, camera, canvas, flat(), view(centre, radius), opened() }
export function initRoutes(app) {
  const $ = (id) => document.getElementById(id);
  const norm = (s) => s.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, ' ').trim();
  const places = app.places.map((p) => ({ ...p, n: norm(p.name), a: norm(p.alias) }));
  const ends = { from: null, to: null };
  let net = null, routes = null, shown = 'walk', picking = null, builtFlat = null;
  const scene = new THREE.Scene();
  const materials = [];
  const markers = ['from', 'to'].map((k) => {
    const el = document.createElement('div');
    el.className = `pin ${k}`; el.textContent = k === 'from' ? 'A' : 'B'; el.hidden = true;
    document.body.appendChild(el);
    return el;
  });

  // --- suggestion lists
  function matches(text) {
    const q = norm(text), sort = $('route-sort').value;
    const score = (p) => (!q ? 1 : p.n.startsWith(q) ? 4 : ` ${p.n}`.includes(` ${q}`) ? 3
      : q.split(' ').every((w) => p.n.includes(w)) ? 2 : q.split(' ').every((w) => `${p.n} ${p.a}`.includes(w)) ? 1 : 0);
    return places.map((p) => [score(p), p]).filter(([s]) => s)
      .sort((x, y) => (sort === 'name' ? 0 : y[0] - x[0]) || x[1].name.localeCompare(y[1].name)).map(([, p]) => p);
  }
  for (const end of ['from', 'to']) {
    const input = $(`route-${end}`), list = $(`route-${end}-list`);
    let items = [], sel = -1;
    const close = () => { list.hidden = true; sel = -1; };
    const render = () => {
      items = matches(ends[end]?.name === input.value ? '' : input.value);
      list.replaceChildren(...items.map((p) => {
        const li = document.createElement('li'); li.setAttribute('role', 'option');
        li.append(Object.assign(document.createElement('span'), { textContent: p.name }));
        if (p.note) li.append(Object.assign(document.createElement('small'), { textContent: p.note }));
        li.onpointerdown = (e) => { e.preventDefault(); set(end, p); close(); input.blur(); };
        return li;
      }));
      if (!items.length) list.append(Object.assign(document.createElement('li'), { className: 'none', textContent: 'No place by that name' }));
      list.hidden = false; sel = -1;
    };
    input.addEventListener('focus', () => { input.select(); render(); });
    input.addEventListener('input', () => { ends[end] = null; clearRoute(); render(); });
    input.addEventListener('blur', close);
    input.addEventListener('keydown', (e) => {
      e.stopPropagation();                                   // arrows and letters must not move the map
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        sel = Math.max(0, Math.min(items.length - 1, sel + (e.key === 'ArrowDown' ? 1 : -1)));
        [...list.children].forEach((li, i) => li.classList.toggle('sel', i === sel));
        list.children[sel]?.scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'Enter' && items.length) { set(end, items[Math.max(0, sel)]); close(); input.blur(); }
      else if (e.key === 'Escape') { close(); input.blur(); }
    });
    input.addEventListener('keyup', (e) => e.stopPropagation());
    $(`route-${end}-pick`).onclick = () => startPick(picking === end ? null : end);
  }

  function set(end, place) {
    ends[end] = place;
    $(`route-${end}`).value = place ? place.name : '';
    startPick(null);
    update();
  }
  function startPick(end) {
    picking = end;
    for (const k of ['from', 'to']) $(`route-${k}-pick`).classList.toggle('on', k === end);
    app.canvas.style.cursor = end ? 'crosshair' : '';
    $('route-hint').hidden = !end;
  }

  // a click (not a drag) on the map while picking: walk the view ray down to the ground
  let down = null;
  app.canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  app.canvas.addEventListener('pointerup', (e) => {
    if (!picking || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const r = app.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), app.camera);
    const o = ray.ray.origin, d = ray.ray.direction;
    const above = (s) => o.y + d.y * s - (app.flat() ? 0 : app.b2t(0, 0, app.groundZ(o.x + d.x * s, -(o.z + d.z * s))).y);
    let lo = 0, hi = 0;
    while (above(hi) > 0 && hi < 60000) { lo = hi; hi += Math.max(4, hi * 0.01); }
    if (above(hi) > 0) return;                               // clicked the sky
    for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (above(m) > 0) lo = m; else hi = m; }
    const x = o.x + d.x * hi, y = -(o.z + d.z * hi);
    const near = places.map((p) => [Math.hypot(p.xy[0] - x, p.xy[1] - y), p]).sort((a, b) => a[0] - b[0])[0];
    set(picking, { name: near && near[0] < 60 ? `Map point by ${near[1].name}` : 'Point on the map', xy: [x, y] });
  });

  // --- route
  function clearRoute() {
    routes = null;
    draw();
    $('route-results').replaceChildren();
    $('route-note').textContent = '';
  }
  async function update(refit = true) {
    clearRoute();
    const { from, to } = ends;
    if (!from || !to) { if (from || to) draw(); return; }
    const note = $('route-note');
    if (Math.hypot(from.xy[0] - to.xy[0], from.xy[1] - to.xy[1]) < 15) { note.textContent = 'Those two are the same spot. Pick a different destination.'; return; }
    try { net ||= buildNetwork(await app.loadNetwork()); } catch { note.textContent = 'The road data did not load. Try again.'; return; }
    if (ends.from !== from || ends.to !== to) return;
    const mph = +$('route-speed').value, avoidStairs = $('route-stairs').checked;
    routes = findRoute(net, from.xy, to.xy, { mph, avoidStairs });
    if (!routes[shown]) shown = shown === 'walk' ? 'drive' : 'walk';
    if (!routes[shown]) { note.textContent = 'No route found between those two places.'; return; }
    results();
    draw();
    if (refit) fit();
  }
  function results() {
    const box = $('route-results');
    box.replaceChildren(...['walk', 'drive'].map((k) => {
      const r = routes[k], b = document.createElement('button');
      b.className = `route-card ${k}${k === shown ? ' on' : ''}`;
      b.setAttribute('aria-pressed', String(k === shown));
      b.disabled = !r;
      b.innerHTML = '<span class="mode"></span><strong></strong><span class="dist"></span>';
      b.children[0].textContent = k === 'walk' ? 'Walk' : 'Drive';
      b.children[1].textContent = r ? minutes(r.seconds) : 'No route';
      b.children[2].textContent = r ? miles(r.total) : '';
      b.onclick = () => { shown = k; results(); draw(); fit(); };
      return b;
    }));
    const r = routes[shown];
    $('route-note').textContent = shown === 'walk'
      ? `Estimate on mapped paths and streets at ${$('route-speed').value} mph. Hills, crossing waits and doors are not counted.`
      : `${r.onFoot > 40 ? `Includes ${miles(r.onFoot)} on foot at the ends. ` : ''}Uses speed limits or typical speeds. Traffic, signals and parking are not counted.`;
  }

  // --- drawing: a white-edged line that stays visible through trees and buildings
  function ribbon(points, color, width, order, dashed) {
    const geo = new LineGeometry();
    geo.setPositions(points.flatMap((v) => [v.x, v.y, v.z]));
    const mat = new LineMaterial({ color, linewidth: width, dashed, dashSize: 5, gapSize: 4, depthTest: false, depthWrite: false, toneMapped: false, transparent: true });
    mat.resolution.set(innerWidth, innerHeight);
    materials.push(mat);
    const line = new Line2(geo, mat);
    if (dashed) line.computeLineDistances();
    line.renderOrder = order; line.frustumCulled = false; line.layers.enableAll();
    scene.add(line);
  }
  function draped(pts, flat) {
    const out = [];
    pts.forEach(([x, y], i) => {
      const [px, py] = pts[i - 1] || [x, y], n = Math.max(1, Math.ceil(Math.hypot(x - px, y - py) / 5));
      for (let k = i ? 1 : n; k <= n; k++) {
        const qx = px + ((x - px) * k) / n, qy = py + ((y - py) * k) / n;
        out.push(app.b2t(qx, qy, flat ? 0.5 : app.groundZ(qx, qy) + 1.2));
      }
    });
    return out;
  }
  function draw() {
    for (const o of [...scene.children]) { o.geometry.dispose(); o.material.dispose(); scene.remove(o); }
    materials.length = 0;
    builtFlat = app.flat();
    const r = routes?.[shown];
    if (!r) return;
    const path = draped(r.line, builtFlat);
    if (path.length > 1) { ribbon(path, '#ffffff', 10, 1, false); ribbon(path, COLOR[shown], 6, 2, false); }
    for (const leg of r.legs) {
      if (Math.hypot(leg[1][0] - leg[0][0], leg[1][1] - leg[0][1]) > 2) ribbon(draped(leg, builtFlat), COLOR[shown], 4, 3, true);
    }
  }
  function fit() {
    const r = routes?.[shown];
    if (!r) return;
    const pts = [...r.line, ends.from.xy, ends.to.xy];
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    app.view([cx, cy], Math.max(90, ...pts.map((p) => Math.hypot(p[0] - cx, p[1] - cy))));
  }

  // --- panel
  function open(toPlace) {
    $('top').hidden = true; $('route').hidden = false;
    app.opened();
    if (toPlace) set('to', toPlace);
    if (!ends.from && innerWidth > 760) $('route-from').focus();
  }
  function close() {
    $('route').hidden = true; $('top').hidden = false;
    ends.from = ends.to = null;
    $('route-from').value = $('route-to').value = '';
    startPick(null); clearRoute();
  }
  $('route-open').onclick = () => open();
  $('route-close').onclick = close;
  $('route-swap').onclick = () => {
    [ends.from, ends.to] = [ends.to, ends.from];
    [$('route-from').value, $('route-to').value] = [$('route-to').value, $('route-from').value];
    update(false);
  };
  for (const [v, label] of SPEEDS) {
    $('route-speed').appendChild(new Option(`${v.toFixed(1)} miles per hour (${label})`, v.toFixed(1), v === 3, v === 3));
  }
  $('route-speed').onchange = $('route-stairs').onchange = () => update(false);
  addEventListener('resize', () => { for (const m of materials) m.resolution.set(innerWidth, innerHeight); });

  const v = new THREE.Vector3();
  return {
    open: (id, name, xy) => open(places.find((p) => (id && p.id === id) || p.name === name) || (xy && { name, xy })),
    render(renderer) {
      if (app.flat() !== builtFlat) draw();
      for (const [i, end] of ['from', 'to'].entries()) {
        const p = ends[end];
        if (!p) { markers[i].hidden = true; continue; }
        v.copy(app.b2t(p.xy[0], p.xy[1], app.flat() ? 0.5 : app.groundZ(...p.xy) + 1.2)).applyMatrix4(app.camera.matrixWorldInverse);
        markers[i].hidden = v.z > -1;                        // behind the camera
        v.applyMatrix4(app.camera.projectionMatrix);
        markers[i].style.transform = `translate(${((v.x + 1) / 2) * innerWidth}px, ${((1 - v.y) / 2) * innerHeight}px)`;
      }
      if (!scene.children.length) return;
      const auto = renderer.autoClear;
      renderer.autoClear = false;
      renderer.setRenderTarget(null);
      renderer.clearDepth();
      renderer.render(scene, app.camera);
      renderer.autoClear = auto;
    },
  };
}

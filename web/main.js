// Kentucky State University 3D campus map: browser viewer (Three.js).
// Data comes from scripts/export_web.py in the scene's local frame (metres, x east, y north, z up).
// One root group turns that Z-up frame into Three.js's Y-up, so every mesh keeps its exported numbers;
// b2t() converts a single local point to Three.js world coordinates.
import * as THREE from 'three';
import { MapControls } from 'three/addons/controls/MapControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { initRoutes, campusPlaces } from './route.js?v=3';
import { BASEMAPS, isVector, isTopDown, buildVectorScene, buildGrounds3D } from './basemaps.js?v=3';

const DATA = 'data/';
const params = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const b2t = (x, y, z) => new THREE.Vector3(x, z, -y);
const t2b = (v) => [v.x, -v.z, v.y];

// ---------- loading ------------------------------------------------------------------------------
let loadDone = 0, loadTotal = 1;
function progress() {
  loadDone++;
  $('bar').style.width = `${Math.min(100, (100 * loadDone) / loadTotal)}%`;
}
// binary arrays arrive as base64 text (the host serves .txt, not .bin); decode to an ArrayBuffer
// every data request carries the page's version stamp (index.html's main.js?v=...), so an update is
// never mixed with files a browser cached from the last version
const VER = new URL(import.meta.url).searchParams.get('v') || '';
const dataUrl = (f) => DATA + f + (VER ? `?v=${VER}` : '');
const getBin = async (f) => {
  const s = (await (await fetch(dataUrl(f))).text()).trim();
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(s).buffer;
  const bin = atob(s), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return u.buffer;
};

const man = await (await fetch(dataUrl('manifest.json'), { cache: 'no-cache' })).json();
loadTotal = man.meshes.length + 9;
$('credits').textContent = man.credits;

// ---------- renderer, scene, camera --------------------------------------------------------------
// reversed depth (float, 1 at the near plane) keeps 0.3 m street sheets apart from the ground at 40 km
// and, unlike the logarithmic buffer it replaces, can be read back for ambient occlusion. Browsers
// without EXT_clip_control get the logarithmic buffer and no ambient occlusion.
let routing = null;                 // "Find a Route", set up once the places are known
const renderer = new THREE.WebGLRenderer({ antialias: true, reversedDepthBuffer: true, logarithmicDepthBuffer: true,
                                           powerPreference: 'high-performance' });
const maxPR = Math.min(window.devicePixelRatio || 1, 1.5);
let pixelRatio = maxPR;
renderer.setPixelRatio(pixelRatio);
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
document.body.prepend(renderer.domElement);
const aniso = renderer.capabilities.getMaxAnisotropy();

const scene = new THREE.Scene();
const root = new THREE.Group();
root.rotation.x = -Math.PI / 2;  // local (x, y, z) -> three (x, z, -y)
scene.add(root);

const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.5, 400000);

// ---------- sun, sky, haze -----------------------------------------------------------------------
const az = THREE.MathUtils.degToRad(man.sun.azimuth), el = THREE.MathUtils.degToRad(man.sun.elevation);
const toSun = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el));
// more sun and less sky than before, so the shaded side of a building reads as shade (the old balance
// lit both sides almost alike); flat ground gets about the same total light, so the photos keep their
// brightness. The sky's blue and the ground's warm bounce color the shade.
const sun = new THREE.DirectionalLight(0xffeccc, 3.7);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.6;
sun.shadow.radius = 2;
scene.add(sun, sun.target);
const hemi = new THREE.HemisphereLight(0x9db9df, 0x6e6450, 0.32);
sun.layers.enable(1); hemi.layers.enable(1);   // layer 1: what the flat aerial-imagery views show
scene.add(hemi);
const HAZE = new THREE.Color(0xc4d2e2);
scene.fog = new THREE.FogExp2(HAZE, 1 / 38000);

const texLoader = new THREE.TextureLoader();
// images are fetched and handed over as blob: URLs, which a hosted page's security policy always allows
const loadTex = async (f, srgb = true) => {
  const url = URL.createObjectURL(await (await fetch(dataUrl(f))).blob());
  return new Promise((ok) => texLoader.load(url, (t) => {
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = aniso;
    URL.revokeObjectURL(url);
    ok(t);
  }));
};

if (man.sky) {
  const sky = await loadTex(man.sky);
  sky.mapping = THREE.EquirectangularReflectionMapping;
  scene.background = sky;
  // turn the sky about the vertical so its sun sits at the measured azimuth. Three samples an
  // equirect at u = atan(d.z, d.x) / 2pi + 0.5; ?skyflip=1 swaps the turn's sign if it reads wrong.
  const phiSun = (man.sky_sun_u - 0.5) * 2 * Math.PI;
  const phiWant = Math.atan2(toSun.z, toSun.x);
  const turn = (params.get('skyflip') ? -1 : 1) * (phiSun - phiWant);
  scene.backgroundRotation.set(0, turn, 0);
  scene.environmentRotation.set(0, turn, 0);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(sky).texture;
  scene.environmentIntensity = 0.28;
  scene.backgroundIntensity = 1.0;
}
progress('sky');

// ---------- materials ----------------------------------------------------------------------------
// Aerial photo materials: like the Blender shader, each layer is an image over a known square and
// finer layers cover coarser ones. Sampled by local x/y, so no UVs are needed anywhere.
async function photoLayers(list) {
  return Promise.all(list.map(async (L) => ({ ...L, tex: await loadTex(L.file) })));
}
function photoMaterial(layers, { saturation = 1.08, roughness = 0.95, detail = null, official = false } = {}) {
  const m = new THREE.MeshStandardMaterial({ roughness, metalness: 0, side: THREE.DoubleSide });
  m.onBeforeCompile = (sh) => {
    let decl = 'varying vec2 vPhotoXY;\n';
    let code = 'vec3 photo = vec3(0.30, 0.34, 0.24);\n';
    let after = '';
    if (detail) {
      // close-range detail: real grass, asphalt grain, concrete slabs or brick pavers, as a brightness
      // pattern only (the photo keeps the colors). It fades in within ~90 m of the camera, where the
      // 0.2 m photo starts to look soft. Which pattern comes from the surface map (classify_ground.py):
      // the four nearest map cells are blended, so edges between surfaces are soft, not 0.4 m steps;
      // slabs and pavers turn to follow the nearest walkway. Off the map (and where the map says
      // "other"), it falls back to grass where the photo is green and asphalt elsewhere.
      const lumOf = (tex, coord, size, mean) =>
        `(dot(texture2D(${tex}, ${coord} / ${size.toFixed(2)}).rgb, vec3(0.2126, 0.7152, 0.0722)) / ${mean.toFixed(4)})`;
      sh.uniforms.detG = { value: detail.grass.tex }; sh.uniforms.detP = { value: detail.pave.tex };
      decl += 'uniform sampler2D detG; uniform sampler2D detP;\n';
      const S = detail.surf;
      if (S) {
        sh.uniforms.surfT = { value: S.tex }; sh.uniforms.detC = { value: S.concrete.tex }; sh.uniforms.detB = { value: S.brick.tex };
        sh.uniforms.surfR = { value: new THREE.Vector4(S.x_min, S.y_min, S.size, S.px) };
        decl += 'uniform sampler2D surfT; uniform sampler2D detC; uniform sampler2D detB; uniform vec4 surfR;\n' +
          // smooth value noise, to wobble the lookup so surface edges aren't 0.4 m stair steps
          'float sHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }\n' +
          'float sNoise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);\n' +
          '  return mix(mix(sHash(i), sHash(i + vec2(1, 0)), f.x), mix(sHash(i + vec2(0, 1)), sHash(i + vec2(1, 1)), f.x), f.y); }\n';
      }
      after = `{
        float d = length(vViewPosition);
        float nearF = 1.0 - smoothstep(20.0, 90.0, d);
        float g = ${lumOf('detG', 'vPhotoXY', detail.grass.size_m, detail.grass.mean)};
        float p = ${lumOf('detP', 'vPhotoXY', detail.pave.size_m, detail.pave.mean)};
        float green = smoothstep(0.005, 0.04, photo.g - 0.5 * (photo.r + photo.b));
        float other = mix(p, g, green);
        float det = other;
        ${S ? `
        vec2 jit = vec2(sNoise(vPhotoXY / 0.7), sNoise(vPhotoXY / 0.7 + 17.3)) - 0.5;
        vec2 tc = (vPhotoXY - surfR.xy) / surfR.z * surfR.w - 0.5 + jit * 1.3;
        if (tc.x > 0.0 && tc.y > 0.0 && tc.x < surfR.w - 1.0 && tc.y < surfR.w - 1.0) {
          ivec2 i0 = ivec2(floor(tc));
          vec2 f = fract(tc);
          // walkway direction from the nearest cell (0 = none)
          float ga = texelFetch(surfT, ivec2(floor(tc + 0.5)), 0).g * 255.0;
          float a = ga > 0.5 ? (ga - 1.0) / 254.0 * 3.14159265 : 0.0;
          vec2 along = vec2(cos(a), sin(a));
          vec2 rc = vec2(dot(vPhotoXY, along), dot(vPhotoXY, vec2(-along.y, along.x)));
          float c = ${lumOf('detC', 'rc', S.concrete.size_m, S.concrete.mean)};
          float b = ${lumOf('detB', 'rc', S.brick.size_m, S.brick.mean)};
          float v[5] = float[5](other, g, p, c, b);
          det = 0.0;
          float wA = 0.0, wC = 0.0;
          for (int k = 0; k < 4; k++) {
            ivec2 o = ivec2(k & 1, k >> 1);
            float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y);
            int cls = clamp(int(texelFetch(surfT, i0 + o, 0).r * 255.0 + 0.5), 0, 4);
            det += w * v[cls];
            wA += cls == 2 ? w : 0.0;
            wC += cls == 3 ? w : 0.0;
          }
          // the summer photo tints paving pink-brown; asphalt is grey and concrete nearly so (brightness,
          // stains and shadows stay)
          float sLum = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(sLum), wA * 0.75 + wC * 0.35);
        }` : ''}
        diffuseColor.rgb *= mix(1.0, clamp(det, 0.5, 1.6), nearF * 0.9);
      }\n`;
    }
    layers.forEach((L, i) => {
      L.tex.wrapS = L.tex.wrapT = THREE.ClampToEdgeWrapping;
      sh.uniforms[`pt${i}`] = { value: L.tex };
      sh.uniforms[`pr${i}`] = { value: new THREE.Vector3(L.x_min, L.y_min, L.size) };
      decl += `uniform sampler2D pt${i}; uniform vec3 pr${i};\n`;
      code += `{ vec2 uv = (vPhotoXY - pr${i}.xy) / pr${i}.z;
                 float inside = step(0.0, uv.x) * step(uv.x, 1.0) * step(0.0, uv.y) * step(uv.y, 1.0);
                 photo = mix(photo, texture2D(pt${i}, clamp(uv, 0.0, 1.0)).rgb, inside); }\n`;
    });
    code += `float lum = dot(photo, vec3(0.2126, 0.7152, 0.0722));
             diffuseColor.rgb = mix(vec3(lum), photo, ${saturation.toFixed(3)});\n` +
      // the official map's roofs: clean, light grey-lilac, with only a hint of the aerial photo's tone
      (official ? `diffuseColor.rgb = vec3(0.86, 0.85, 0.92) * mix(1.0, clamp(lum / 0.22, 0.75, 1.2), 0.3);\n` : '') + after;
    sh.vertexShader = 'varying vec2 vPhotoXY;\n' +
      sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvPhotoXY = position.xy;');
    sh.fragmentShader = decl + sh.fragmentShader.replace('#include <map_fragment>', code);
  };
  // three.js caches compiled shaders by the onBeforeCompile source, which is the same for every photo
  // material; without a key of their own the roofs got the ground's shader (layer count, detail,
  // surface map) and its missing textures
  m.customProgramCacheKey = () => `photo-${layers.length}-${saturation}-${detail ? 'd' : ''}${detail?.surf ? 's' : ''}${official ? 'o' : ''}`;
  return m;
}
const groundLayers = await photoLayers(man.textures.ground);   // coarse, medium, sharp
progress('aerial photos');
const roofLayers = await photoLayers(man.textures.roof);       // medium, sharp, 3-inch roofs
progress('roof photo');
let groundDetail = null;
if (man.detail) {
  const [g, p] = await Promise.all([loadTex(man.detail.grass.file), loadTex(man.detail.pave.file)]);
  for (const t of [g, p]) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  groundDetail = { grass: { ...man.detail.grass, tex: g }, pave: { ...man.detail.pave, tex: p } };
  const S = man.surfaces;
  if (S) {
    const [cls, conc, brk] = await Promise.all([loadTex(S.file, false), loadTex(S.concrete.file), loadTex(S.brick.file)]);
    // the surface map is read cell by cell (texelFetch): no filtering, no mipmaps, raw bytes
    cls.magFilter = cls.minFilter = THREE.NearestFilter; cls.generateMipmaps = false; cls.anisotropy = 1;
    for (const t of [conc, brk]) t.wrapS = t.wrapT = THREE.RepeatWrapping;
    groundDetail.surf = { ...S, tex: cls, concrete: { ...S.concrete, tex: conc }, brick: { ...S.brick, tex: brk } };
  }
}
const groundMat = photoMaterial(groundLayers, { detail: groundDetail });
const streetMat = photoMaterial(groundLayers, { detail: groundDetail });
const roofMat = photoMaterial(roofLayers, { saturation: 1.05, roughness: 0.8, official: true });
const flatMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, metalness: 0, side: THREE.DoubleSide });
// glass reflects the sky (scene.environment) over a dark interior
const glassMat = new THREE.MeshStandardMaterial({ color: 0x1c2733, roughness: 0.06, metalness: 0.35, envMapIntensity: 1.6,
                                                  side: THREE.DoubleSide });
// walls: real brick or plaster (Poly Haven, CC0) times the building's own color, darker at the foot of
// the wall where light is blocked (attribute aoh = height above the building's base, 0.1 m steps)
async function wallMaterial(key) {
  const [map, nor, rough] = await Promise.all([loadTex(`wall_${key}_diff.jpg`), loadTex(`wall_${key}_nor_gl.jpg`, false),
                                               loadTex(`wall_${key}_rough.jpg`, false)]);
  for (const t of [map, nor, rough]) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  const m = new THREE.MeshStandardMaterial({ map, normalMap: nor, roughnessMap: rough, vertexColors: true,
                                             color: new THREE.Color().setScalar(man.walls.gains[key]),
                                             normalScale: new THREE.Vector2(1.2, 1.2), side: THREE.DoubleSide });
  m.onBeforeCompile = (sh) => {
    sh.vertexShader = 'attribute float aoh;\nvarying float vAoh;\n' +
      sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvAoh = aoh * 25.5;');
    sh.fragmentShader = 'varying float vAoh;\n' + sh.fragmentShader.replace('#include <map_fragment>',
      '#include <map_fragment>\ndiffuseColor.rgb *= mix(0.5, 1.0, smoothstep(0.0, 3.0, vAoh));');
  };
  return m;
}
const [brickMat, plasterMat, stoneMat] = await Promise.all([wallMaterial('brick'), wallMaterial('plaster'), wallMaterial('stone')]);
progress('wall textures');
const KIND_MATS = [flatMat, roofMat, streetMat, glassMat, brickMat, plasterMat, stoneMat];

// ---------- terrain ------------------------------------------------------------------------------
const T = man.terrain;
const H = new Float32Array(await getBin(T.file));
progress('terrain');
function groundZ(x, y) {           // bilinear terrain height at local x, y
  const c = (x - T.x_min) / T.cell, r = (T.y_max - y) / T.cell;
  if (c < 0 || r < 0 || c >= T.cols - 1 || r >= T.rows - 1) return 0;
  const c0 = Math.floor(c), r0 = Math.floor(r), fc = c - c0, fr = r - r0;
  const h = (cc, rr) => H[rr * T.cols + cc];
  return (h(c0, r0) * (1 - fc) + h(c0 + 1, r0) * fc) * (1 - fr) + (h(c0, r0 + 1) * (1 - fc) + h(c0 + 1, r0 + 1) * fc) * fr;
}
// building footprints (1 m bits) so walking stops at walls instead of passing through them
const B = man.blocked;
const blockedBits = B ? new Uint8Array(await getBin(B.file)) : null;
function blocked(x, y) {
  if (!blockedBits) return false;
  const c = Math.floor((x + B.half) / B.cell), r = Math.floor((B.half - y) / B.cell);
  if (c < 0 || r < 0 || c >= B.n || r >= B.n) return false;
  return (blockedBits[r * B.row_bytes + (c >> 3)] >> (7 - (c & 7))) & 1;
}
const clear = (x, y, pad = 0.4) => !blocked(x, y) && !blocked(x + pad, y) && !blocked(x - pad, y) && !blocked(x, y + pad) && !blocked(x, y - pad);
function nearestOpen(x, y) {  // spiral out until a spot clear of buildings turns up
  if (clear(x, y)) return [x, y];
  for (let r = 2; r < 300; r += 2) for (let a = 0; a < 24; a++) {
    const px = x + r * Math.cos((a / 24) * 2 * Math.PI), py = y + r * Math.sin((a / 24) * 2 * Math.PI);
    if (clear(px, py, 1.5)) return [px, py];
  }
  return [x, y];
}
function terrainPatch(c0, c1, r0, r1, step) {
  const cols = []; for (let c = c0; c < c1; c += step) cols.push(c); cols.push(c1);
  const rows = []; for (let r = r0; r < r1; r += step) rows.push(r); rows.push(r1);
  const nx = cols.length, ny = rows.length;
  const pos = [], idx = [];
  for (const r of rows) for (const c of cols) pos.push(T.x_min + c * T.cell, T.y_max - r * T.cell, H[r * T.cols + c]);
  for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
    const nw = j * nx + i, ne = nw + 1, sw = nw + nx, se = sw + 1;
    idx.push(sw, se, ne, sw, ne, nw);
  }
  // skirts: a 6 m curtain under every edge hides cracks between tiles of different detail
  const edge = [];
  for (let i = 0; i < nx; i++) edge.push(i);
  for (let j = 1; j < ny; j++) edge.push(j * nx + nx - 1);
  for (let i = nx - 2; i >= 0; i--) edge.push((ny - 1) * nx + i);
  for (let j = ny - 2; j >= 0; j--) edge.push(j * nx);
  const base = pos.length / 3;
  edge.forEach((v) => pos.push(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2] - 6));
  for (let k = 0; k < edge.length - 1; k++) idx.push(edge[k], base + k, base + k + 1, edge[k], base + k + 1, edge[k + 1]);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
const TILE = 500;
const terrainTiles = [];
{
  const x1 = T.x_min + (T.cols - 1) * T.cell, y0 = T.y_max - (T.rows - 1) * T.cell;
  for (let tx = Math.floor(T.x_min / TILE); tx * TILE < x1; tx++) {
    for (let ty = Math.floor(y0 / TILE); ty * TILE < T.y_max; ty++) {
      const c0 = Math.max(0, Math.round((tx * TILE - T.x_min) / T.cell));
      const c1 = Math.min(T.cols - 1, Math.round(((tx + 1) * TILE - T.x_min) / T.cell));
      const r0 = Math.max(0, Math.round((T.y_max - (ty + 1) * TILE) / T.cell));
      const r1 = Math.min(T.rows - 1, Math.round((T.y_max - ty * TILE) / T.cell));
      if (c1 - c0 < 2 || r1 - r0 < 2) continue;
      const mesh = new THREE.Mesh(terrainPatch(c0, c1, r0, r1, 4), groundMat);
      mesh.receiveShadow = true;
      mesh.layers.enable(1);
      root.add(mesh);
      terrainTiles.push({ mesh, c0, c1, r0, r1, hi: null, cx: (tx + 0.5) * TILE, cy: (ty + 0.5) * TILE });
    }
  }
}
for (const [name, R] of Object.entries(man.rings)) {
  const buf = await getBin(R.file);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, 0, R.verts * 3), 3));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, R.verts * 12, R.tris * 3), 1));
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, groundMat);
  m.receiveShadow = name === 'mid';
  m.layers.enable(1);
  root.add(m);
}
progress('horizon');

// ---------- buildings, streets, landmarks ---------------------------------------------------------
let triCount = 0;
for (const M of man.meshes) {
  const buf = await getBin(M.file);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, 0, M.verts * 3), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buf, M.verts * 12, M.verts * 4), 4, true));
  // wall extras come only for the wall run [w0, w1); everything else gets zeros
  const [w0, w1] = M.walls || [0, 0], nw = w1 - w0;
  const uv = new Float32Array(M.verts * 2), aoh = new Uint8Array(M.verts).fill(255);
  if (nw > 0) {
    const off = M.verts * 16;
    uv.set(new Float32Array(buf.slice(off, off + nw * 8)), w0 * 2);
    aoh.set(new Uint8Array(buf, off + nw * 8, nw), w0);
  }
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('aoh', new THREE.BufferAttribute(aoh, 1, true));
  g.computeVertexNormals();  // non-indexed, so every triangle gets its own flat normal
  for (const [start, count, kind] of M.groups) g.addGroup(start, count, kind);
  const mesh = new THREE.Mesh(g, KIND_MATS);
  const streets = M.name === 'inner_streets';
  mesh.castShadow = !streets;   // street sheets float 0.3 m up; their edge shadows draw black lines
  mesh.receiveShadow = true;
  root.add(mesh);
  triCount += M.verts / 3;
  progress(M.name);
}

// ---------- trees --------------------------------------------------------------------------------
// Three detail levels per 500 m tile, picked by distance: leaf cards near, a solid crown in the
// middle distance, a 20-triangle crown far away. Shapes follow the Blender assets (~8.6 m at scale 1).
const leafDiff = await loadTex('leaves_diff.jpg');
const leafAlpha = await loadTex('leaves_alpha.png', false);
// oak bark and oak / maple branchlets (scripts/make_tree_textures.py): two branchlets side by side per
// leaf image, the bark one seamless tile ~0.9 m square
const [barkDiff, barkNor, oakDiff, oakAlpha, mapleDiff, mapleAlpha] = await Promise.all([
  loadTex('bark_oak_diff.jpg'), loadTex('bark_oak_nor_gl.jpg', false), loadTex('oak_leaves_diff.jpg'),
  loadTex('oak_leaves_alpha.png', false), loadTex('maple_leaves_diff.jpg'), loadTex('maple_leaves_alpha.png', false)]);
for (const t of [barkDiff, barkNor]) t.wrapS = t.wrapT = THREE.RepeatWrapping;
progress('leaves');
// Close-up trees sway in a light breeze (the whole tree bends a little, more toward the top, and leaf
// cards flutter), each tree on its own phase. Leaf cards keep the crown's outward normal on both sides
// (a double-sided card would otherwise turn its back side's normal inward and go dark), so a crown
// shades like a soft ball, lit on the sun side and dimmer inside (vertex color, darker toward the middle).
const treeTime = { value: 0 };
function treeShader(m, cards = false) {
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uTime = treeTime;
    sh.vertexShader = 'uniform float uTime;\n' + sh.vertexShader.replace('#include <begin_vertex>', `#include <begin_vertex>
      #ifdef USE_INSTANCING
      { float ph = instanceMatrix[3].x * 0.37 + instanceMatrix[3].y * 0.23;
        float h = max(0.0, transformed.z - 1.5);
        float sway = h * h * 0.0022;
        transformed.x += sway * sin(uTime * 1.1 + ph);
        transformed.y += sway * 0.7 * sin(uTime * 0.83 + ph * 1.7);
        ${cards ? 'transformed += normal * 0.05 * sin(uTime * 3.7 + ph + dot(position, vec3(2.1, 1.7, 1.3)));' : ''}
      }
      #endif`);
    if (cards) {
      sh.fragmentShader = sh.fragmentShader.replace('#include <normal_fragment_begin>',
        THREE.ShaderChunk.normal_fragment_begin.replace('float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;', 'float faceDirection = 1.0;'));
    }
  };
  m.customProgramCacheKey = () => (cards ? 'tree-cards' : 'tree');
  return m;
}
const barkMat = treeShader(new THREE.MeshStandardMaterial({ map: barkDiff, normalMap: barkNor, normalScale: new THREE.Vector2(1.6, 1.6),
                                                            color: 0xe8e0d6, roughness: 1 }));
const crownMat = treeShader(new THREE.MeshStandardMaterial({ color: 0x557f38, roughness: 0.85, flatShading: true }));
const coniferMat = treeShader(new THREE.MeshStandardMaterial({ color: 0x3c5c36, roughness: 0.9, flatShading: true }));
// the dark mass inside a close-up crown, so the sky doesn't show through where leaves are thin
const coreMat = treeShader(new THREE.MeshStandardMaterial({ color: 0x34501f, roughness: 0.95 }));
const coneCoreMat = treeShader(new THREE.MeshStandardMaterial({ color: 0x18261a, roughness: 1 }));
// alpha to coverage: leaf edges are smoothed by the 4x multisampling instead of cut hard
const leafMat = (map, alphaMap, color, roughness) => treeShader(new THREE.MeshStandardMaterial({
  map, alphaMap, alphaTest: 0.45, alphaToCoverage: true, side: THREE.DoubleSide, roughness, color, vertexColors: true }), true);
const oakMat = leafMat(oakDiff, oakAlpha, 0xffffff, 0.6);      // oak leaves are a little glossy
const mapleMat = leafMat(mapleDiff, mapleAlpha, 0xf4f8ee, 0.75);
// evergreen branches: the same sprigs, darker and bluer, laid out as drooping whorls
const needleMat = treeShader(new THREE.MeshStandardMaterial({ map: leafDiff, alphaMap: leafAlpha, alphaTest: 0.45, alphaToCoverage: true,
                                                              side: THREE.DoubleSide, roughness: 0.8, color: 0x6f8f78, vertexColors: true }), true);
const zUp = (g) => g.rotateX(Math.PI / 2);
// bark UVs: a cylinder's own UVs run once around and once along it; scale them so the 0.9 m bark tile
// keeps its size (whole repeats around, so the seam matches)
const BARK_TILE = 0.9;
function barkUV(g, rMean, length) {
  const uv = g.attributes.uv, ru = Math.max(1, Math.round((2 * Math.PI * rMean) / BARK_TILE)), rv = length / BARK_TILE;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * ru, uv.getY(i) * rv);
  return g;
}
function trunk() { return zUp(barkUV(new THREE.CylinderGeometry(0.18, 0.28, 3.2, 5, 1, true), 0.23, 3.2)).translate(0, 0, 1.6).toNonIndexed(); }
function crown(kind, detail, shrink = 1) {
  const [rad, cz, sz] = kind === 0 ? [3.0, 5.6, 1.15] : [2.3, 5.4, 1.45];
  const g = new THREE.IcosahedronGeometry(rad * shrink, detail);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {  // stretch and jitter like the Blender crowns
    const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
    p.setXYZ(i, x * (1 + 0.12 * Math.sin(y * 3.1)), y * (1 + 0.12 * Math.cos(x * 2.7)), z * sz);
  }
  g.deleteAttribute('uv');
  g.computeVertexNormals();
  return g.translate(0, 0, cz);
}
function conifer(detail) {
  const parts = [[1.2, 2.4, 3.6], [3.4, 1.9, 3.2], [5.4, 1.3, 3.2]].map(([z, r, h]) =>
    zUp(new THREE.ConeGeometry(r, h, detail ? 8 : 5)).translate(0, 0, z + h / 2).toNonIndexed());
  parts.forEach((g) => g.deleteAttribute('uv'));
  return mergeGeometries(parts);
}
const seeded = (seed) => { let s = seed; return () => ((s = (s * 16807) % 2147483647) / 2147483647); };
// the near-range parts are merged into one geometry, so each needs the same attributes: parts without
// their own get zero UVs and white vertex color
function fillAttrs(g) {
  const n = g.attributes.position.count;
  if (!g.attributes.uv) g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(n * 2), 2));
  if (!g.attributes.color) g.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(n * 3).fill(1), 3));
  return g;
}
const _Y = new THREE.Vector3(0, 1, 0);
function limb(a, b, r0, r1) {  // a tapered open cylinder from point a to point b
  const d = new THREE.Vector3().subVectors(b, a), L = d.length();
  const g = barkUV(new THREE.CylinderGeometry(r1, r0, L, 5, 1, true), (r0 + r1) / 2, L);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(_Y, d.normalize()));
  return g.translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2).toNonIndexed();
}
// cards from quads: corners q[0..3] with UVs, a normal and a shade per corner; `half` (0 or 1) picks
// one of the two branchlets in an oak or maple image, leaving it out uses the whole image
function cardGeometry(quads) {
  const pos = [], uv = [], nor = [], col = [];
  const quv = [[0, 0], [1, 0], [1, 1], [0, 1]];
  for (const { q, n, shade, tint, half } of quads) {
    for (const i of [0, 1, 2, 0, 2, 3]) {
      const u = half === undefined ? quv[i][0] : (half + quv[i][0]) / 2;
      pos.push(q[i].x, q[i].y, q[i].z); uv.push(u, quv[i][1]); nor.push(n.x, n.y, n.z);
      const s = shade[i];
      col.push(s * tint[0], s * tint[1], s * tint[2]);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  return g;
}
// Broadleaf, close up: the trunk runs up into the crown and splits into five limbs; ~120 smaller leaf
// sprigs fill the crown in depth (most near the surface), each shaded by how deep it sits and how high,
// over a dark inner mass. Shapes and sizes match the Blender crowns.
function broadleafNear(kind, seed) {
  const rnd = seeded(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
  // branchlet cards ~1.3 m: leaves come out at real size (oak 15-20 cm); more of them, as each card
  // is about 30% leaf
  const [rad, cz, sz, n, size] = kind === 0 ? [3.0, 5.6, 1.15, 230, 1.35] : [2.3, 5.4, 1.45, 190, 1.25];
  const wood = [zUp(barkUV(new THREE.CylinderGeometry(0.13, 0.3, cz, 7, 1, true), 0.22, cz)).translate(0, 0, cz / 2).toNonIndexed()];
  for (let k = 0; k < 5; k++) {
    const a = (k / 5) * 2 * Math.PI + rnd() * 0.6, z0 = 2.4 + rnd() * 1.4;
    const end = new THREE.Vector3(Math.cos(a) * rad * 0.7, Math.sin(a) * rad * 0.7, cz + (rnd() - 0.2) * rad * sz * 0.6);
    wood.push(limb(new THREE.Vector3(0, 0, z0), end, 0.11, 0.04));
  }
  const bark = mergeGeometries(wood);
  const quads = [];
  for (let k = 0; k < n; k++) {
    const d = new THREE.Vector3(gauss(), gauss(), 0); let dz = gauss(); dz = Math.abs(dz) * 0.25 + dz * 0.75; d.z = dz; d.normalize();
    const f = 0.55 + 0.45 * Math.sqrt(rnd());     // depth into the crown, 1 = surface
    const c = new THREE.Vector3(d.x * rad * f, d.y * rad * f, cz + d.z * rad * sz * f);
    const nrm = d.clone().add(new THREE.Vector3(gauss() * 0.35, gauss() * 0.35, gauss() * 0.35)).normalize();
    let t1 = Math.abs(nrm.z) < 0.9 ? new THREE.Vector3(0, 0, 1).cross(nrm).normalize() : new THREE.Vector3(1, 0, 0).cross(nrm).normalize();
    const ang = rnd() * Math.PI * 2;
    t1 = t1.clone().multiplyScalar(Math.cos(ang)).add(nrm.clone().cross(t1).multiplyScalar(Math.sin(ang))).normalize();
    const t2 = nrm.clone().cross(t1).normalize();
    const h = (size * (0.8 + rnd() * 0.4)) / 2;
    const corner = (a, b) => c.clone().addScaledVector(t1, a * h).addScaledVector(t2, b * h);
    const s = (0.42 + 0.58 * THREE.MathUtils.smoothstep(f, 0.55, 1.0)) * (0.88 + 0.12 * d.z);
    const v = 0.08 * (rnd() - 0.5);   // a little yellow or blue in some sprigs
    quads.push({ q: [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)], n: nrm, shade: [s, s, s, s], tint: [1 + v, 1, 1 - v],
                 half: rnd() < 0.5 ? 0 : 1 });
  }
  return { bark: fillAttrs(bark), core: fillAttrs(crown(kind, 1, 0.5).scale(1, 1, 0.8).translate(0, 0, 1.4)), cards: cardGeometry(quads) };
}
// Evergreen, close up: a straight trunk to the tip with whorls of drooping branch sprigs every ~0.4 m,
// long at the bottom and short at the top, around a dark cone that stands in for the dense middle.
// Each branch is dark at the trunk and light at its tip, as in a real spruce or pine.
function coniferNear(seed) {
  const rnd = seeded(seed);
  const bark = zUp(barkUV(new THREE.CylinderGeometry(0.05, 0.24, 8.8, 6, 1, true), 0.15, 8.8)).translate(0, 0, 4.4).toNonIndexed();
  const core = conifer(true); core.scale(0.42, 0.42, 0.9);
  const quads = [];
  const up = new THREE.Vector3(0, 0, 1);
  for (let z = 0.9; z < 8.7; z += 0.3 + rnd() * 0.06) {
    const t = Math.min(1, (z - 0.9) / 7.6), r = 0.3 + 2.4 * Math.pow(1 - t, 0.95);
    const m = Math.max(5, Math.round(11 - 5 * t));
    for (let k = 0; k < m; k++) {
      const a = (k / m) * 2 * Math.PI + rnd() * 0.5 + z * 1.3;
      const dir = new THREE.Vector3(Math.cos(a), Math.sin(a), 0);
      const droop = 0.2 + 0.3 * rnd() + 0.15 * (1 - t);
      const along = dir.clone().multiplyScalar(Math.cos(droop)).addScaledVector(up, -Math.sin(droop));
      const side = new THREE.Vector3(-Math.sin(a), Math.cos(a), 0);
      const roll = (rnd() - 0.5) * 0.5;
      const across = side.clone().multiplyScalar(Math.cos(roll)).addScaledVector(up, Math.sin(roll));
      const L = r * (1.0 + 0.25 * rnd()), W = Math.max(0.6, L * 0.95);
      const base = new THREE.Vector3(0, 0, z).addScaledVector(dir, 0.08);
      const tip = base.clone().addScaledVector(along, L);
      const q = [base.clone().addScaledVector(across, -W / 2), tip.clone().addScaledVector(across, -W / 2),
                 tip.clone().addScaledVector(across, W / 2), base.clone().addScaledVector(across, W / 2)];
      let nrm = new THREE.Vector3().crossVectors(along, across).normalize();
      if (nrm.z < 0) nrm.negate();
      nrm.addScaledVector(dir, 0.6).normalize();
      const low = 0.75 + 0.25 * t;   // lower branches sit in the tree's own shade
      quads.push({ q, n: nrm, shade: [0.35 * low, low, low, 0.35 * low], tint: [1, 1, 1] });
    }
  }
  // the leader: two crossed sprigs standing up at the tip
  for (const a of [0, Math.PI / 2]) {
    const s = new THREE.Vector3(Math.cos(a), Math.sin(a), 0).multiplyScalar(0.3);
    quads.push({ q: [new THREE.Vector3(0, 0, 8.0).sub(s), new THREE.Vector3(0, 0, 8.0).add(s), new THREE.Vector3(0, 0, 9.0).add(s),
                     new THREE.Vector3(0, 0, 9.0).sub(s)], n: up, shade: [0.7, 0.7, 1, 1], tint: [1, 1, 1] });
  }
  return { bark: fillAttrs(bark), core: fillAttrs(core), cards: cardGeometry(quads) };
}
function treeGeo(kind, level) {
  // the trunk keeps its bark UVs (the bark's relief map needs them), so the crown it merges with gets
  // matching attributes
  const tr = fillAttrs(trunk());
  if (level === 0) {
    // round crowns are oaks, the taller narrower ones maples
    const g = kind === 2 ? coniferNear(300) : broadleafNear(kind, 100 + kind);
    return { geo: mergeGeometries([g.bark, g.core, g.cards], true),
             mats: kind === 2 ? [barkMat, coneCoreMat, needleMat] : [barkMat, coreMat, kind === 0 ? oakMat : mapleMat] };
  }
  if (kind === 2) {
    if (level === 2) { const c = conifer(false); c.addGroup(0, c.attributes.position.count, 1); return { geo: c, mats: [barkMat, coniferMat] }; }
    return { geo: mergeGeometries([tr, fillAttrs(conifer(true))], true), mats: [barkMat, coniferMat] };
  }
  if (level === 2) {  // far: crown only (trunks are hidden under the canopy from up here)
    const c = crown(kind, 0); c.addGroup(0, c.attributes.position.count, 1);
    return { geo: c, mats: [barkMat, crownMat] };
  }
  return { geo: mergeGeometries([tr, fillAttrs(crown(kind, 1))], true), mats: [barkMat, crownMat] };
}
const TREE_GEO = [0, 1, 2].map((kind) => [0, 1, 2].map((level) => treeGeo(kind, level)));
const treeData = new Float32Array(await getBin(man.trees.file));
const treeTiles = new Map();
{
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3(), zAxis = new THREE.Vector3(0, 0, 1);
  const col = new THREE.Color();
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (const [start, count, kind, ti, tj] of man.trees.groups) {
    const key = `${ti},${tj}`;
    if (!treeTiles.has(key)) treeTiles.set(key, { cx: (ti + 0.5) * TILE, cy: (tj + 0.5) * TILE, levels: [[], [], []], level: -1 });
    const tile = treeTiles.get(key);
    for (let level = 0; level < 3; level++) {
      const { geo, mats } = TREE_GEO[kind][level];
      const im = new THREE.InstancedMesh(geo, mats, count);
      for (let i = 0; i < count; i++) {
        const o = (start + i) * 5;
        p.set(treeData[o], treeData[o + 1], treeData[o + 2]);
        q.setFromAxisAngle(zAxis, treeData[o + 4]);
        s.setScalar(treeData[o + 3]);
        im.setMatrixAt(i, m4.compose(p, q, s));
        // a light per-tree tint (it multiplies the leaf color), so woods aren't one flat green
        col.setHSL(0.2 + rnd() * 0.1, 0.25 + rnd() * 0.25, 0.68 + rnd() * 0.27);
        im.setColorAt(i, col);
      }
      im.castShadow = level < 2; im.receiveShadow = level === 0;
      im.visible = false;
      im.computeBoundingSphere();
      root.add(im);
      tile.levels[level].push(im);
    }
  }
}
progress('trees');

// ---------- grass --------------------------------------------------------------------------------
// Real blades on the lawns around the camera: one patch of clumps on a fixed 0.22 m grid (~52 m square)
// that follows the camera, drawn in a single call. The vertex shader does the placing, so nothing is
// rebuilt as you move: each clump's spot is jittered from its grid cell (stable as you walk), it gets
// blades only where the surface map says grass, its base sits on the terrain's own triangles, its color
// comes from the 0.2 m summer photo there (dry patches stay dry), and it shrinks away toward the edge
// of the patch. Blades sway in the trees' breeze, catch shadows, and the patch switches off up high.
// ~27k clumps x 14 blades = ~380k thin triangles; past ~10 m the ground's grass texture carries the look
const GRASS = { spacing: 0.22, half: 18, blades: 14, maxAbove: 45 };
let grass = null;
if (groundDetail?.surf) {
  const S = groundDetail.surf;
  const hTex = new THREE.DataTexture(H, T.cols, T.rows, THREE.RedFormat, THREE.FloatType);
  hTex.magFilter = hTex.minFilter = THREE.NearestFilter; hTex.needsUpdate = true;
  const cs = groundLayers.filter((L) => L.size <= 1000).slice(0, 4);   // the 0.2 m summer tiles
  // one clump: a few thin tapered blades (a triangle each) around its centre, heights relative (x 0.1 m)
  const rnd = seeded(41), pos = [], tt = [];
  for (let b = 0; b < GRASS.blades; b++) {
    const ox = (rnd() - 0.5) * GRASS.spacing * 0.9, oy = (rnd() - 0.5) * GRASS.spacing * 0.9;
    const yaw = rnd() * Math.PI * 2, w = 0.02 + rnd() * 0.018, h = 0.6 + rnd() * 0.6, lean = (rnd() - 0.5) * 0.5;
    const dx = Math.cos(yaw), dy = Math.sin(yaw);
    pos.push(ox - dx * w / 2, oy - dy * w / 2, 0, ox + dx * w / 2, oy + dy * w / 2, 0,
             ox - dy * lean * 0.1, oy + dx * lean * 0.1, h);
    tt.push(0, 0, 1);
  }
  const n = Math.ceil((2 * GRASS.half) / GRASS.spacing), off = new Float32Array(n * n * 2);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    off[(i * n + j) * 2] = i * GRASS.spacing - GRASS.half; off[(i * n + j) * 2 + 1] = j * GRASS.spacing - GRASS.half;
  }
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('aT', new THREE.Float32BufferAttribute(tt, 1));
  geo.setAttribute('iOff', new THREE.InstancedBufferAttribute(off, 2));
  geo.instanceCount = n * n;
  const u = {
    uCenter: { value: new THREE.Vector2() }, uCam: { value: new THREE.Vector2() }, uR: { value: GRASS.half }, uTime: treeTime,
    surfT: { value: S.tex }, surfR: { value: new THREE.Vector4(S.x_min, S.y_min, S.size, S.px) },
    hT: { value: hTex }, hR: { value: new THREE.Vector3(T.x_min, T.y_max, T.cell) },
  };
  cs.forEach((L, i) => { u[`cs${i}`] = { value: L.tex }; u[`csr${i}`] = { value: new THREE.Vector3(L.x_min, L.y_min, L.size) }; });
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.85, side: THREE.DoubleSide });
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, u);
    const sp = GRASS.spacing.toFixed(4);
    sh.vertexShader = `attribute vec2 iOff; attribute float aT;
      uniform vec2 uCenter; uniform vec2 uCam; uniform float uR; uniform float uTime;
      uniform sampler2D surfT; uniform vec4 surfR; uniform sampler2D hT; uniform vec3 hR;
      ${cs.map((_, i) => `uniform sampler2D cs${i}; uniform vec3 csr${i};`).join('\n')}
      varying vec3 vGrassCol; varying float vT;
      float gHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      // the terrain mesh's own surface: 4 m cells split along the SW-NE diagonal (as in terrainPatch)
      float terrainZ(vec2 p) {
        vec2 g = vec2((p.x - hR.x) / hR.z, (hR.y - p.y) / hR.z);
        ivec2 c0 = ivec2(floor(g)); vec2 f = g - vec2(c0);
        float nw = texelFetch(hT, c0, 0).r, ne = texelFetch(hT, c0 + ivec2(1, 0), 0).r;
        float sw = texelFetch(hT, c0 + ivec2(0, 1), 0).r, se = texelFetch(hT, c0 + ivec2(1, 1), 0).r;
        return f.x + f.y <= 1.0 ? nw + (ne - nw) * f.x + (sw - nw) * f.y
                                : se + (sw - se) * (1.0 - f.x) + (ne - se) * (1.0 - f.y);
      }
      vec3 photoAt(vec2 p) {
        vec3 c = vec3(0.12, 0.17, 0.06);
        ${cs.map((_, i) => `{ vec2 uv = (p - csr${i}.xy) / csr${i}.z;
          if (uv.x >= 0.0 && uv.y >= 0.0 && uv.x <= 1.0 && uv.y <= 1.0) c = textureLod(cs${i}, uv, 1.5).rgb; }`).join('\n')}
        return c;
      }
      ` + sh.vertexShader
      .replace('#include <beginnormal_vertex>', 'vec3 objectNormal = vec3(0.0, 0.0, 1.0);')   // lit like the lawn
      .replace('#include <begin_vertex>', `
        vec2 cellP = uCenter + iOff;
        vec2 cid = floor(cellP / ${sp} + 0.5);
        float r1 = gHash(cid), r2 = gHash(cid + 19.7), r3 = gHash(cid + 41.3);
        vec2 base = cellP + (vec2(r1, r2) - 0.5) * ${sp};
        ivec2 ci = ivec2(floor((base - surfR.xy) / surfR.z * surfR.w));
        bool inMap = ci.x >= 0 && ci.y >= 0 && ci.x < int(surfR.w) && ci.y < int(surfR.w);
        int sc = inMap ? int(texelFetch(surfT, ci, 0).r * 255.0 + 0.5) : -1;
        float d = length(base - uCam);
        // grass on lawns, and on the map's "unknown" ground: under tree crowns, where the photo can't
        // see the ground, campus is mostly lawn (roads and paths there are mapped, so they stay bare)
        float s = (sc == 1 || sc == 0 ? 1.0 : 0.0) * (1.0 - smoothstep(uR * 0.55, uR, d)) * (0.7 + 0.6 * r3);
        float on = step(0.001, s);
        float yaw = r1 * 6.2831853 + r2 * 3.0;
        mat2 R = mat2(cos(yaw), sin(yaw), -sin(yaw), cos(yaw));
        vec3 p = vec3(R * position.xy * on, position.z * 0.1 * s);
        p.xy += aT * 0.015 * on * vec2(sin(uTime * 1.9 + base.x * 0.7 + base.y * 0.3), cos(uTime * 1.4 + base.y * 0.6));
        vec3 transformed = vec3(base + p.xy, terrainZ(base) - 0.01 + p.z);
        vGrassCol = photoAt(base) * (0.9 + 0.2 * r3); vT = aT;`);
    sh.fragmentShader = 'varying vec3 vGrassCol; varying float vT;\n' + sh.fragmentShader
      // both faces keep the upward normal (a double-sided blade would otherwise point its back face's
      // normal into the ground and go black)
      .replace('#include <normal_fragment_begin>',
        THREE.ShaderChunk.normal_fragment_begin.replace('float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;', 'float faceDirection = 1.0;'))
      .replace('#include <color_fragment>',
      // the photo's lawn color, darker at the base (the blades shade each other), lighter at the tip
      // The aerial pixels average blades with soil and baked-in tree shade, so on their own they make
      // dark tufts; real blades in sun are lighter and greener. So: the photo's color, lifted, 40% of
      // the way to a healthy lawn green (dry patches still read yellower), darker at the base.
      '#include <color_fragment>\ndiffuseColor.rgb = mix(vGrassCol * 1.4, vec3(0.085, 0.14, 0.04), 0.4) * mix(0.8, 1.5, vT);');
  };
  mat.customProgramCacheKey = () => 'grass';
  const mesh = new THREE.Mesh(geo, mat);
  mesh.frustumCulled = false; mesh.receiveShadow = true;
  root.add(mesh);
  grass = { mesh, u, n };
}
// ---------- street furniture ---------------------------------------------------------------------
// Lamps, benches and bins from street_furniture.py (rule-placed on campus: OSM maps almost none here).
// Simple models made of boxes and cylinders, local Z up, +x = the way each faces (a bench faces its walk,
// a road lamp's arm reaches over its road); each kind is one instanced draw that casts shadows.
const FURN = (() => {
  const metal = new THREE.MeshStandardMaterial({ color: 0x1f2a24, roughness: 0.45, metalness: 0.6 });
  const steel = new THREE.MeshStandardMaterial({ color: 0x8c9093, roughness: 0.4, metalness: 0.7 });
  const wood = new THREE.MeshStandardMaterial({ color: 0x7a5638, roughness: 0.8 });
  const glass = new THREE.MeshStandardMaterial({ color: 0xf6efdf, roughness: 0.25, emissive: 0x2a2418 });
  const binGreen = new THREE.MeshStandardMaterial({ color: 0x24382b, roughness: 0.6, metalness: 0.3 });
  const box = (sx, sy, sz, x, y, z) => new THREE.BoxGeometry(sx, sy, sz).translate(x, y, z);
  const cyl = (r0, r1, h, z, seg = 10, x = 0, y = 0) =>
    new THREE.CylinderGeometry(r1, r0, h, seg).rotateX(Math.PI / 2).translate(x, y, z + h / 2);
  const cone = (r, h, z) => new THREE.ConeGeometry(r, h, 10).rotateX(Math.PI / 2).translate(0, 0, z + h / 2);
  // parts grouped by material: [[geometries...], material] -> one geometry with groups
  const model = (parts) => ({ geo: mergeGeometries(parts.map(([gs]) => mergeGeometries(gs)), true), mats: parts.map(([, m]) => m) });
  return {
    lamp: model([   // 8.5 m road lamp, arm and cobra head reaching 2 m over the road
      [[cyl(0.1, 0.065, 8.5, 0), cyl(0.2, 0.17, 0.5, 0), box(2.0, 0.07, 0.07, 1.0, 0, 8.35)], steel],
      [[box(0.62, 0.3, 0.16, 2.05, 0, 8.32)], steel],
      [[box(0.5, 0.22, 0.03, 2.05, 0, 8.23)], glass]]),
    lamp_post: model([   // 3.6 m campus post lamp with a lantern
      [[cyl(0.06, 0.05, 3.6, 0), cyl(0.14, 0.11, 0.55, 0), cone(0.26, 0.22, 4.1), cyl(0.03, 0.01, 0.18, 4.32)], metal],
      [[cyl(0.17, 0.2, 0.5, 3.6, 12)], glass]]),
    bench: model([   // 1.8 m park bench: wooden slats between cast-iron ends, facing +x
      [[box(0.5, 0.06, 0.45, -0.02, 0.82, 0.225), box(0.5, 0.06, 0.45, -0.02, -0.82, 0.225),
        box(0.05, 0.06, 0.48, -0.27, 0.82, 0.68), box(0.05, 0.06, 0.48, -0.27, -0.82, 0.68),
        box(0.5, 0.07, 0.04, -0.02, 0.82, 0.66), box(0.5, 0.07, 0.04, -0.02, -0.82, 0.66)], metal],
      [[box(0.12, 1.8, 0.035, -0.18, 0, 0.45), box(0.12, 1.8, 0.035, -0.04, 0, 0.45), box(0.12, 1.8, 0.035, 0.1, 0, 0.45),
        box(0.035, 1.8, 0.11, -0.28, 0, 0.62), box(0.035, 1.8, 0.11, -0.29, 0, 0.78)], wood]]),
    bin: model([   // round litter bin
      [[cyl(0.24, 0.26, 0.85, 0, 14), cyl(0.27, 0.27, 0.05, 0.85, 14)], binGreen]]),
  };
})();
const furniture = [];
if (man.furniture) {
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), zAxis = new THREE.Vector3(0, 0, 1);
  for (const [kind, rows] of Object.entries(man.furniture)) {
    const M = FURN[kind];
    if (!M || !rows.length) continue;
    const im = new THREE.InstancedMesh(M.geo, M.mats, rows.length);
    rows.forEach(([x, y, rot], i) => {
      im.setMatrixAt(i, m4.compose(p.set(x, y, groundZ(x, y)), q.setFromAxisAngle(zAxis, rot), one));
    });
    im.castShadow = true; im.receiveShadow = true;
    im.computeBoundingSphere();
    root.add(im);
    furniture.push(im);
  }
}
function updateGrass() {
  if (!grass) return;
  const [cx, cy, cz] = t2b(camera.position);
  grass.mesh.visible = cz - groundZ(cx, cy) < GRASS.maxAbove;
  if (!grass.mesh.visible) return;
  grass.u.uCenter.value.set(Math.floor(cx / GRASS.spacing) * GRASS.spacing, Math.floor(cy / GRASS.spacing) * GRASS.spacing);
  grass.u.uCam.value.set(cx, cy);
}

// ---------- controls -----------------------------------------------------------------------------
const fly = new MapControls(camera, renderer.domElement);
fly.enableDamping = true; fly.dampingFactor = 0.08;
fly.maxPolarAngle = THREE.MathUtils.degToRad(86);
fly.minDistance = 15; fly.maxDistance = 40000;
fly.zoomToCursor = true;
fly.listenToKeyEvents(window);
fly.keyPanSpeed = 25;
// the lock is requested on the canvas, so the controls must watch the canvas (watching document.body,
// they never saw the lock: no mouse-look, and walking waited for a lock they couldn't see)
const walk = new PointerLockControls(camera, renderer.domElement);
let mode = 'fly';
const keys = new Set();
addEventListener('keydown', (e) => {
  keys.add(e.code);
  // in walk mode the arrows and Space steer you: keep them from scrolling or pressing a focused button
  if (mode === 'walk' && /^(Arrow|Space)/.test(e.code)) { e.preventDefault(); document.activeElement?.blur?.(); }
});
addEventListener('blur', () => keys.clear());  // a key held while the window lost focus mustn't stay down
addEventListener('keyup', (e) => keys.delete(e.code));

function setFov(lens) {  // Blender lens (36 mm sensor across the width) -> vertical fov
  const h = 2 * Math.atan(18 / lens);
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(h / 2) / camera.aspect));
  camera.updateProjectionMatrix();
}
let tween = null;
function goTo(c) {
  if (mode !== 'fly') setMode('fly');
  const from = { p: camera.position.clone(), t: fly.target.clone(), fov: camera.fov };
  const to = { p: b2t(...c.location), t: b2t(...c.target) };
  const fovFrom = camera.fov; setFov(c.lens_mm || 35); let fovTo = camera.fov; camera.fov = fovFrom;
  if (isTopDown(basemap)) {
    to.p = overhead(to.t, to.p.distanceTo(to.t), fovTo);
    fovTo = TOP_FOV;
  }
  tween = { from, to, fovFrom, fovTo, t0: performance.now(), dur: 2200 };
}
const views = { campus: 'Campus', hero: 'Overview', hero_south: 'From the south', atwood: 'Atwood', hunter: 'Hunter Hall', capitol: 'State Capitol' };
for (const [k, label] of Object.entries(views)) {
  if (!man.cameras[k]) continue;
  const b = document.createElement('button'); b.textContent = label;
  b.onclick = () => { history.replaceState(null, '', '#' + k.replace('_', '-')); goTo(man.cameras[k]); };
  $('views').appendChild(b);
}

// every named KSU building (and Alumni Stadium) gets a view in the picker; the link remembers it (#bell-gym)
const places = man.places || [];
for (const p of places) {
  const o = document.createElement('option'); o.value = p.id; o.textContent = p.name;
  $('places').appendChild(o);
}
$('places').onchange = (e) => {
  const p = places.find((q) => q.id === e.target.value);
  if (!p) return;
  history.replaceState(null, '', '#' + p.id);
  goTo(p);
  if (typeof markActive === 'function') markActive(p.id);
  if (!e.fromCard) showCardForPlace(p.id);   // the building's info card, when the official map has one
  e.target.blur();  // so arrow keys pan the map again instead of changing the choice
};

// ---------- building labels ----------------------------------------------------------------------
// Game-style name tags standing on each roof: a badge with an icon picked from the name, a stem down
// to a pulsing marker. Drawn as HTML over the canvas (always readable), placed every frame; they fade
// with distance, nearer ones win when two would overlap, and clicking one flies there.
const ICON_PATHS = {
  library: 'M4 4h6a2 2 0 0 1 2 2v14a2 2 0 0 0-2-2H4zM20 4h-6a2 2 0 0 0-2 2v14a2 2 0 0 1 2-2h6z',
  sports: 'M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0zM7 6H4a3 3 0 0 0 3 4M17 6h3a3 3 0 0 1-3 4',
  student: 'M12 3l2.6 5.6 6 .7-4.5 4.1 1.2 6L12 16.4 6.7 19.4l1.2-6L3.4 9.3l6-.7z',
  health: 'M10 4h4v6h6v4h-6v6h-4v-6H4v-4h6z',
  tools: 'M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18l3 3 6.3-6.3a4 4 0 0 0 5.4-5.4l-2.6 2.6-2.4-.6-.6-2.4z',
  farm: 'M12 21c0-7 3-11 8-13-1 6-3 10-8 13zM12 21c0-5-2-8-7-10 1 5 3 8 7 10zM12 21V9',
  building: 'M4 21V7l8-4 8 4v14M9 21v-5h6v5M8 10h2M14 10h2M8 13h2M14 13h2',
  plaza: 'M6 21V3M6 4h11l-2.5 4L17 12H6',
};
const iconFor = (name) => {
  const n = name.toLowerCase();
  if (n.includes('library')) return 'library';
  if (/gym|stadium|exum/.test(n)) return 'sports';
  if (/student center|cafeteria/.test(n)) return 'student';
  if (n.includes('health')) return 'health';
  if (/maintenance|warehouse/.test(n)) return 'tools';
  if (/agricultur|extension/.test(n)) return 'farm';
  if (n.includes('plaza')) return 'plaza';
  return 'building';
};
const svgIcon = (k) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="${ICON_PATHS[k]}"/></svg>`;
const labelLayer = document.createElement('div'); labelLayer.id = 'labels';
document.body.appendChild(labelLayer);
// the name a tag shows, where the official map calls the place something longer
const TAG_NAMES = { 'Alumni Stadium': 'Alumni Stadium Complex', 'Nutrition Labratory': 'Nutrition Laboratory' };
const TAG_SPOTS = { 'Alumni Stadium': [301, -911, -11] };
const labels = places.filter((p) => p.anchor).map((p) => {
  const el = document.createElement('div'); el.className = 'tag';
  const card = document.createElement('button'); card.className = 'card'; card.title = p.name;
  card.innerHTML = `<span class="badge">${svgIcon(iconFor(p.name))}</span><span class="name"></span>`;
  card.querySelector('.name').textContent = TAG_NAMES[p.name] || p.name;
  card.onclick = () => { $('places').value = p.id; $('places').onchange({ target: $('places') }); };
  el.append(card, Object.assign(document.createElement('div'), { className: 'stem' }), Object.assign(document.createElement('div'), { className: 'dot' }));
  labelLayer.appendChild(el);
  return { p, el, pos: b2t(...(TAG_SPOTS[p.name] || p.anchor)), w: 0, h: 0 };
});
let basemap = 'campus3d', vector = null;
// the two aerial-imagery views differ only in the name tags
const labelsShown = () => basemap === 'aerial-l' || (basemap !== 'aerial' && labelsOn);
let labelsOn = true;
try { labelsOn = localStorage.getItem('ksu-map-labels') !== 'off'; } catch {}
function setLabels(on) {
  labelsOn = on; labelLayer.classList.toggle('off', !labelsShown()); $('labels-toggle').classList.toggle('on', on);
  try { localStorage.setItem('ksu-map-labels', on ? 'on' : 'off'); } catch {}
}
setLabels(labelsOn);
$('labels-toggle').onclick = () => setLabels(!labelsOn);
function markActive(id) { for (const L of labels) L.el.classList.toggle('active', L.p.id === id); }

// ---------- info cards and search ----------------------------------------------------------------
// 95 entries from Kentucky State University's official campus map (build_info_cards.py): name, the
// official categories, the published description, and the 3D place it is ("place") or stands beside
// ("near"). Clicking a building's tag or picking it from the list opens its card; the search box finds
// any entry by name, category or a word in its text ("financial aid" finds the ASB). All text goes in
// with textContent, never as HTML.
let info = null;
if (man.info) {
  try { info = await (await fetch(dataUrl(man.info))).json(); } catch { info = null; }
}
// photos of the buildings taken from the official map (import_official_photos.py): card name -> file in data/photos/
let photos = {};
try { photos = await (await fetch(dataUrl('photos.json'))).json(); } catch { photos = {}; }
const placeById = (id) => places.find((q) => q.id === id);
function showCardForPlace(id) {
  if (!info) return;
  const c = info.cards.find((k) => k.place === id) || info.cards.find((k) => k.near === id && /complex/i.test(k.name));
  if (c) openCard(c, false); else closeCard();
}
function closeCard() { $('info').classList.remove('open'); }
$('info-close').onclick = closeCard;
// a camera view onto a spot of its own (a statue, the fountain): from the south-east, ~70 m out
function viewOfPos([x, y]) {
  const z = groundZ(x, y);
  return { id: null, name: '', location: [x + 38, y - 48, z + 34], target: [x, y, z + 2], lens_mm: 35 };
}
function flyToPos(c) {
  history.replaceState(null, '', '#' + c.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, ''));
  goTo(viewOfPos(c.pos));
  markActive('lm:' + c.name);
}
function openCard(c, fly = true) {
  $('info-title').textContent = c.name;
  const cats = $('info-cats'); cats.replaceChildren();
  for (const k of c.cats) cats.appendChild(Object.assign(document.createElement('span'), { className: 'chip', textContent: k }));
  const body = $('info-body'); body.replaceChildren();
  if (photos[c.name]) {   // the real photo from the official map, with its credit
    const fig = document.createElement('figure'); fig.className = 'photo';
    const img = Object.assign(document.createElement('img'), { alt: `Photo of ${c.name}`, decoding: 'async' });
    img.onerror = () => fig.remove();
    img.src = dataUrl('photos/' + photos[c.name]);
    fig.append(img, Object.assign(document.createElement('figcaption'), { textContent: 'Photo: Kentucky State University (map.kysu.edu)' }));
    body.appendChild(fig);
  }
  let list = null;
  for (const para of c.text) {
    if (para.startsWith('- ')) {   // the Greek markers' "Chapter / Founder's Day / Motto" lines
      list = document.createElement('ul');
      for (const li of para.split('\n')) list.appendChild(Object.assign(document.createElement('li'), { textContent: li.replace(/^-\s*/, '') }));
      body.appendChild(list);
    } else {
      for (const line of para.split('\n')) {
        if (line.startsWith('- ')) {
          if (!list || list.parentNode !== body || body.lastChild !== list) { list = document.createElement('ul'); body.appendChild(list); }
          list.appendChild(Object.assign(document.createElement('li'), { textContent: line.slice(2) }));
        } else body.appendChild(Object.assign(document.createElement('p'), { textContent: line }));
      }
    }
  }
  if (!c.text.length) body.appendChild(Object.assign(document.createElement('div'), { className: 'empty',
    textContent: 'The official map has no description for this place yet.' }));
  const acts = $('info-actions'); acts.replaceChildren();
  const target = placeById(c.place || c.near);
  if (c.pos && !c.place) {
    const b = Object.assign(document.createElement('button'), { textContent: 'Fly here' });
    b.onclick = () => flyToPos(c);
    acts.appendChild(b);
  } else if (target) {
    const b = Object.assign(document.createElement('button'), { textContent: c.place ? 'Fly here' : `Fly to nearby ${target.name}` });
    b.onclick = () => flyToPlace(target);
    acts.appendChild(b);
  }
  if (c.place || c.pos || c.near) {
    const d = Object.assign(document.createElement('button'), { textContent: 'Directions to here' });
    d.onclick = () => routing?.open(c.place, c.name, c.pos);
    acts.appendChild(d);
  }
  const a = Object.assign(document.createElement('a'), { href: c.url, target: '_blank', rel: 'noopener', textContent: 'Open in official KSU map ↗' });
  acts.appendChild(a);
  $('info').classList.add('open');
  $('info').scrollTop = 0;
  if (fly && c.pos && !c.place) flyToPos(c);
  else if (fly && target) flyToPlace(target);
}
function flyToPlace(p) {
  $('places').value = p.id;
  $('places').onchange({ target: $('places'), fromCard: true });
}
// landmark tags: everything the official map places on its own (statues, fountain, entrances, Greek markers,
// Thorobred Hall...), smaller than the building tags, standing 4 m over the ground; a click opens its card
const LM_ICON = (c) => c.cats.includes('Greek Monuments') ? 'student' : c.cats.includes('Residential Housing') ? 'building'
  : /entrance|road|walkway/i.test(c.name) ? 'plaza' : 'landmark';
ICON_PATHS.landmark = 'M12 2l2.4 4.9 5.4.8-3.9 3.8.9 5.4L12 14.3 7.2 16.9l.9-5.4L4.2 7.7l5.4-.8zM8 21h8M12 17v4';
// lettering on the pedestrian walkway and the entrance gate, painted on canvas
for (const s of man.signs || []) {
  const [w, h] = s.size || [s.path.slice(1).reduce((sum, p, i) => sum + Math.hypot(p[0] - s.path[i][0], p[1] - s.path[i][1]), 0), s.h], canvas = document.createElement('canvas');
  canvas.width = 1024; canvas.height = Math.round((1024 * h) / w);
  const g = canvas.getContext('2d');
  g.fillStyle = s.bg || '#145c38'; g.fillRect(0, 0, canvas.width, canvas.height);
  g.fillStyle = s.ink; g.textAlign = 'center'; g.textBaseline = 'middle';
  s.lines.forEach((text, i) => {
    let size = (canvas.height / s.lines.length) * 0.74;
    const font = () => `700 ${size}px Georgia, serif`;
    g.font = font();
    while (g.measureText(text).width > canvas.width * 0.94) { size -= 2; g.font = font(); }
    g.fillText(text, canvas.width / 2, ((i + 0.5) * canvas.height) / s.lines.length);
  });
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
  const material = new THREE.MeshBasicMaterial({ map });                    // unlit, so it reads in shade
  if (s.path) {                                  // a band following a curve, read left to right along it
    const pos = [], uv = [], index = [];
    let run = 0;
    s.path.forEach(([x, y, z], i) => {
      if (i) run += Math.hypot(x - s.path[i - 1][0], y - s.path[i - 1][1]);
      for (const up of [0, 1]) { pos.push(...b2t(x, y, z + (up - 0.5) * h).toArray()); uv.push(run / w, up); }
      if (i) index.push(2 * i - 2, 2 * i, 2 * i - 1, 2 * i - 1, 2 * i, 2 * i + 1);
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(index);
    scene.add(new THREE.Mesh(geo, material));
    continue;
  }
  const sign = new THREE.Mesh(new THREE.PlaneGeometry(w, h), material);
  sign.position.copy(b2t(...s.at));
  sign.lookAt(b2t(s.at[0] + s.face[0], s.at[1] + s.face[1], s.at[2]));
  scene.add(sign);
}

if (info) {
  for (const c of info.cards) {
    if (!c.pos || c.place) continue;
    const [x, y] = c.pos;
    const el = document.createElement('div'); el.className = 'tag mini';
    const card = document.createElement('button'); card.className = 'card'; card.title = c.name;
    card.innerHTML = `<span class="badge">${svgIcon(LM_ICON(c))}</span><span class="name"></span>`;
    card.querySelector('.name').textContent = TAG_NAMES[c.name] || c.name.replace(/, Inc\.$/, '');
    card.onclick = () => openCard(c);
    el.append(card, Object.assign(document.createElement('div'), { className: 'stem' }), Object.assign(document.createElement('div'), { className: 'dot' }));
    labelLayer.appendChild(el);
    labels.push({ p: { id: 'lm:' + c.name, name: c.name }, el, pos: b2t(x, y, c.z ?? groundZ(x, y) + 4), w: 0, h: 0, mini: true });
  }
}

// ---------- walking-trail pins (the official map's walking-figure markers) -----------------------------
const trailLayer = document.createElement('div'); trailLayer.id = 'trailpins'; document.body.appendChild(trailLayer);
const trailPins = [];
let trailsOn = true;
try { trailsOn = localStorage.getItem('ksu-map-trails') !== 'off'; } catch {}
const PIN_SVG = '<svg viewBox="0 0 34 46" aria-hidden="true"><rect x="15.7" y="26" width="2.6" height="13" rx="1.3" fill="#f2c230"/><circle cx="17" cy="42" r="3.4" fill="#f2c230" stroke="#7a5a08" stroke-width=".8"/>'
  + '<circle cx="17" cy="15" r="13.4" fill="#0f5a35" stroke="#f2c230" stroke-width="2.6"/><circle cx="17" cy="15" r="10.6" fill="none" stroke="#1d8a50" stroke-width="1.2"/>'
  + '<g fill="#ffe07a" stroke="#ffe07a" stroke-linecap="round" stroke-linejoin="round" transform="translate(17 15.4) scale(.5) translate(-22 -21)">'
  + '<circle cx="23.5" cy="7.5" r="4.9" stroke="none"/><path d="M18.5 14 L27 13.2 L28.4 24.5 L19.4 25.4Z" stroke-width="1.6"/>'
  + '<path d="M12.2 15.6 Q12.8 13.4 18.2 13.6 L18.8 26 L13.4 26 Q10.4 21 12.2 15.6Z" stroke="none" fill="#f2c230"/>'
  + '<path d="M26.5 15.8 L31.5 22 L36 20.6" fill="none" stroke-width="3.4"/><path d="M21.6 24.6 L17.6 33.6 L13.4 38.6" fill="none" stroke-width="4"/>'
  + '<path d="M25 24.6 L28.2 31.4 L27.2 38.4" fill="none" stroke-width="4"/></g></svg>';
function setTrails(on) {
  trailsOn = on; trailLayer.style.display = on ? '' : 'none'; $('trails-toggle').classList.toggle('on', on);
  try { localStorage.setItem('ksu-map-trails', on ? 'on' : 'off'); } catch {}
}
$('trails-toggle').onclick = () => setTrails(!trailsOn);
try {
  const pins = await (await fetch(dataUrl('trail_pins.json'))).json();
  for (const t of pins) {
    const card = info?.cards.find((c) => c.name === t.trail);
    const el = document.createElement('button'); el.className = 'trailpin'; el.title = t.trail; el.innerHTML = PIN_SVG;
    el.onclick = () => card && openCard(card);
    trailLayer.appendChild(el);
    trailPins.push({ el, pos: b2t(t.xy[0], t.xy[1], groundZ(t.xy[0], t.xy[1]) + 0.3) });
  }
} catch { /* no pins file */ }
setTrails(trailsOn);
function updateTrailPins() {
  if (!trailsOn || !trailPins.length) return;
  const W = innerWidth, H = innerHeight;
  for (const P of trailPins) {
    _proj.copy(P.pos);
    if (isVector(basemap)) _proj.y = basemap === 'persp' ? 12 : 1;
    const back = _view.copy(_proj).applyMatrix4(camera.matrixWorldInverse).z > -1;
    const d = camera.position.distanceTo(P.pos);
    _proj.project(camera);
    if (back || Math.abs(_proj.x) > 1.1 || Math.abs(_proj.y) > 1.1 || d > 4500) { P.el.classList.add('hidden'); continue; }
    const s = THREE.MathUtils.clamp(1.15 - d / 1600, 0.5, 1.1);
    P.el.classList.remove('hidden');
    P.el.style.transform = `translate(${(((_proj.x + 1) / 2) * W - 17).toFixed(1)}px, ${(((1 - _proj.y) / 2) * H - 46 * s).toFixed(1)}px) scale(${s.toFixed(3)})`;
  }
}
if (info) {
  $('find').hidden = false;
  for (const k of info.categories) $('cats').appendChild(Object.assign(document.createElement('option'), { value: k, textContent: k }));
  const norm = (s) => s.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, ' ').trim();
  const idx = info.cards.map((c) => ({ c, name: norm(c.name), alias: norm([placeById(c.place)?.name, c.cats.join(' ')].join(' ')),
                                       text: norm(c.text.join(' ')) }));
  let shown = [], sel = -1;
  function render(items, emptyMsg) {
    const ul = $('results'); ul.replaceChildren(); shown = items; sel = -1;
    if (!items.length && emptyMsg) ul.appendChild(Object.assign(document.createElement('li'), { className: 'none', textContent: emptyMsg }));
    items.forEach(({ c }, i) => {
      const li = document.createElement('li'); li.setAttribute('role', 'option');
      li.appendChild(Object.assign(document.createElement('span'), { textContent: c.name }));
      const where = c.place || c.pos ? 'On the 3D map' : c.near ? `Near ${placeById(c.near).name}` : 'Official map only';
      li.appendChild(Object.assign(document.createElement('small'), { textContent: `${c.cats[0] || ''}${c.cats[0] ? ' · ' : ''}${where}` }));
      li.onclick = () => {   // fold the list away so the map shows; the category menu reopens it
        $('cats').value = ''; $('search').value = ''; render([]);
        openCard(c);
      };
      ul.appendChild(li);
    });
  }
  function search() {
    const q = norm($('search').value), cat = $('cats').value;
    if (!q && !cat) return render([]);
    const words = q ? q.split(' ') : [];
    const scored = [];
    for (const e of idx) {
      if (cat && !e.c.cats.includes(cat)) continue;
      let s = 0;
      for (const w of words) {
        if (e.name.split(' ').some((t) => t.startsWith(w))) s += 10;
        else if (e.alias.includes(w)) s += 6;
        else if (e.text.includes(w)) s += 2;
        else { s = -1; break; }   // every word has to match somewhere
      }
      if (s >= 0) scored.push({ ...e, s: s + (e.c.place || e.c.pos ? 1 : 0) });
    }
    scored.sort((a, b) => b.s - a.s || a.name.localeCompare(b.name));
    render(scored.slice(0, 40), 'Nothing found');
  }
  $('search').addEventListener('input', search);
  $('cats').onchange = () => { search(); $('cats').blur(); };
  $('search').addEventListener('keydown', (e) => {
    e.stopPropagation();   // typing here mustn't pan the map or walk
    const lis = [...$('results').querySelectorAll('li[role=option]')];
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      sel = Math.max(0, Math.min(lis.length - 1, sel + (e.key === 'ArrowDown' ? 1 : -1)));
      lis.forEach((li, i) => li.classList.toggle('sel', i === sel));
      lis[sel]?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'Enter' && shown.length) {
      openCard(shown[Math.max(0, sel)].c); $('search').blur();
    } else if (e.key === 'Escape') { $('search').value = ''; search(); $('search').blur(); }
  });
  $('search').addEventListener('keyup', (e) => e.stopPropagation());
}
const _proj = new THREE.Vector3();

// Walk mode: a tag sits on top of its building, and shows only if you can see that building (or spot).
const roofs = (man.buildings || []).map(([ridge, z, ...c]) => {
  const pts = [];
  for (let i = 0; i < c.length; i += 2) pts.push([c[i], c[i + 1]]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return { z, ridge, pts, box: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] };
});
const inside = ([x, y], pts) => pts.reduce((odd, [ax, ay], i) => {
  const [bx, by] = pts[(i + 1) % pts.length];
  return (ay > y) !== (by > y) && x < ax + ((bx - ax) * (y - ay)) / (by - ay) ? !odd : odd;
}, false);
// is the straight line from the eye (e) to a point (t), both local x, y, z, free of hills and other buildings?
function seen(e, t, own) {
  const dx = t[0] - e[0], dy = t[1] - e[1], dz = t[2] - e[2], len = Math.hypot(dx, dy);
  for (const r of roofs) {
    const [x0, y0, x1, y1] = r.box;
    if (r === own || Math.max(e[0], t[0]) < x0 || Math.min(e[0], t[0]) > x1 || Math.max(e[1], t[1]) < y0 || Math.min(e[1], t[1]) > y1) continue;
    for (let i = 0; i < r.pts.length; i++) {
      const [ax, ay] = r.pts[i], [bx, by] = r.pts[(i + 1) % r.pts.length];
      const den = dx * (by - ay) - dy * (bx - ax);
      if (!den) continue;
      const u = ((ax - e[0]) * (by - ay) - (ay - e[1]) * (bx - ax)) / den;    // along the sight line
      const v = ((ax - e[0]) * dy - (ay - e[1]) * dx) / den;                  // along the wall
      if (u > 0 && u < 1 && v >= 0 && v <= 1 && e[2] + dz * u < r.z) return false;
    }
  }
  for (const [ax, ay, bx, by, lo, hi] of man.screens || []) {      // the walkway over the road
    const den = dx * (by - ay) - dy * (bx - ax);
    if (!den) continue;
    const u = ((ax - e[0]) * (by - ay) - (ay - e[1]) * (bx - ax)) / den, v = ((ax - e[0]) * dy - (ay - e[1]) * dx) / den;
    if (u > 0 && u < 0.98 && v >= 0 && v <= 1 && e[2] + dz * u > lo && e[2] + dz * u < hi) return false;
  }
  for (let s = 6; s < len - 6; s += 4) {
    const u = s / len;
    if (e[2] + dz * u < groundZ(e[0] + dx * u, e[1] + dy * u) - 0.3) return false;
  }
  return true;
}
const _view = new THREE.Vector3();
function onRoof(L) {                                // which building is this tag on, if any
  if (L.roof === undefined) {
    L.at = t2b(L.pos);
    L.roof = roofs.find((r) => inside([L.at[0], L.at[1]], r.pts)) || null;
    if (!L.roof && L.mini) L.at = [L.at[0], L.at[1], L.at[2] - 2.5];    // monuments are low: point at them, not above
  }
  return L.roof;
}
// where a tag's dot goes on screen in walk mode, or null to hide it
function walkSpot(L, eye, W, H) {
  onRoof(L);
  const key = `${Math.round(eye[0])},${Math.round(eye[1])},${Math.round(eye[2])}`;
  if (L.key !== key) {                              // sight only changes when you move
    L.key = key;
    const r = L.roof, step = r ? Math.max(1, Math.floor(r.pts.length / 8)) : 1;
    const targets = r ? [[L.at[0], L.at[1], r.ridge + 0.5], ...r.pts.filter((_, i) => i % step === 0).map(([x, y]) => [x, y, r.z + 0.5])] : [L.at];
    L.sight = targets.some((t) => seen(eye, t, r));
  }
  if (!L.sight) return null;
  const screen = (x, y, z) => {
    _view.copy(b2t(x, y, z)).applyMatrix4(camera.matrixWorldInverse);
    if (_view.z > -2) return null;                  // behind you
    _view.applyMatrix4(camera.projectionMatrix);
    return [((_view.x + 1) / 2) * W, ((1 - _view.y) / 2) * H];
  };
  // the tag stands over the middle of the building, as high on screen as its ridge or its near eaves reach
  const mid = screen(L.at[0], L.at[1], L.roof ? L.roof.ridge : L.at[2]);
  if (!mid) return null;
  if (!L.roof) return mid;
  const pts = L.roof.pts.map(([x, y]) => screen(x, y, L.roof.z)).filter(Boolean);
  return pts.length ? [mid[0], Math.min(mid[1], ...pts.map((p) => p[1]))] : mid;
}

function updateLabels() {
  if (!labelsShown()) return;
  const W = innerWidth, H = innerHeight, placed = [];
  const lens = isTopDown(basemap) ? Math.tan(THREE.MathUtils.degToRad(TOP_FOV / 2)) / Math.tan(THREE.MathUtils.degToRad(27)) : 1;
  const order = labels.map((L) => ({ L, d: camera.position.distanceTo(L.pos) * lens }))
    // on foot, a building's name wins over a small monument's when the two would overlap
    .sort((a, b) => (mode === 'walk' ? !!a.L.mini - !!b.L.mini : 0) || a.d - b.d);
  order.forEach(({ L, d }, i) => {
    _proj.copy(L.pos);
    if (isVector(basemap)) _proj.y = basemap === 'persp' ? 12 : 1;     // the flat maps have no hills
    // behind the camera is judged in view space: with a reversed depth buffer, projected z doesn't tell
    const back = _view.copy(_proj).applyMatrix4(camera.matrixWorldInverse).z > -1;
    _proj.project(camera);
    let behind = back || Math.abs(_proj.x) > 1.2 || Math.abs(_proj.y) > 1.2;
    // landmark tags (statues, the fountain...) are small things: they show from closer in than buildings
    let far = (mode === 'walk' ? 900 : 3200) * (L.mini ? 0.45 : 1);
    if (mode === 'walk' && L.mini && !onRoof(L)) far = 90;     // a small monument: name it only when you're near
    const fade = THREE.MathUtils.clamp((far - d) / (far * 0.35), 0, 1);
    let spot = null;
    if (mode === 'walk' && fade > 0) {
      spot = walkSpot(L, t2b(camera.position), W, H);
      behind = !spot || spot[0] < -0.1 * W || spot[0] > 1.1 * W || spot[1] > H * 1.05;
    }
    if (behind || fade <= 0) { L.el.classList.add('hidden'); L.el.style.visibility = fade <= 0 || behind ? 'hidden' : ''; return; }
    if (!L.w) { L.w = L.el.offsetWidth || 160; L.h = L.el.offsetHeight || 60; }
    const s = THREE.MathUtils.clamp(1.12 - d / 2000, 0.62, 1.12);
    let x = ((_proj.x + 1) / 2) * W, y = ((1 - _proj.y) / 2) * H;
    if (spot) [x, y] = [spot[0], Math.max(spot[1], L.h * s + 6)];   // a roof above the view: keep the name on screen
    // the tag's bottom (the marker dot) sits on the roof point; skip it if a nearer tag covers that spot
    const r = { x0: x - (L.w * s) / 2 - 6, x1: x + (L.w * s) / 2 + 6, y0: y - L.h * s - 4, y1: y - L.h * s + 38 * s };
    const clash = placed.some((q) => r.x0 < q.x1 && r.x1 > q.x0 && r.y0 < q.y1 && r.y1 > q.y0);
    L.el.style.visibility = '';
    L.el.classList.toggle('hidden', clash);
    if (!clash) placed.push(r);
    L.el.style.opacity = fade.toFixed(2);
    L.el.style.zIndex = String(1000 - i);
    L.el.style.transform = `translate(${(x - L.w / 2).toFixed(1)}px, ${(y - L.h).toFixed(1)}px) scale(${s.toFixed(3)})`;
    L.el.style.transformOrigin = '50% 100%';
  });
}

function setMode(m) {
  if (m === 'walk' && basemap !== 'campus3d') setBasemap('campus3d');   // walking is for the 3D campus
  mode = m;
  $('mode-fly').classList.toggle('on', m === 'fly'); $('mode-walk').classList.toggle('on', m === 'walk');
  fly.enabled = m === 'fly';
  $('crosshair').style.display = m === 'walk' ? 'block' : 'none';
  if (m === 'walk') {
    // drop to the ground under the point you were looking at, facing the same way
    const [x, y] = nearestOpen(...t2b(fly.target));
    const dir = new THREE.Vector3().subVectors(fly.target, camera.position); dir.y = 0; dir.normalize();
    camera.position.copy(b2t(x, y, groundZ(x, y) + 1.7));
    camera.lookAt(camera.position.clone().add(dir));
    camera.fov = 60; camera.updateProjectionMatrix();
    walk.lock();
  } else {
    if (walk.isLocked) walk.unlock();
    const dir = new THREE.Vector3(); camera.getWorldDirection(dir); dir.y = 0; dir.normalize();
    const [x, y] = t2b(camera.position);
    fly.target.copy(b2t(x, y, groundZ(x, y)));
    camera.position.copy(fly.target).addScaledVector(dir, -120).add(new THREE.Vector3(0, 90, 0));
    camera.fov = 45; camera.updateProjectionMatrix();
  }
  updateHelp();
}
// the menu folds to its title so it doesn't cover the map; narrow screens start folded
function fold(on) {
  $('top').classList.toggle('folded', on);
  $('fold').textContent = on ? 'Menu' : 'Hide';
  $('fold').setAttribute('aria-expanded', String(!on));
}
$('fold').onclick = () => fold(!$('top').classList.contains('folded'));
fold(innerWidth < 760);
$('mode-fly').onclick = (e) => { e.currentTarget.blur(); setMode('fly'); };
$('mode-walk').onclick = (e) => { e.currentTarget.blur(); if (mode !== 'walk') setMode('walk'); else tryLock(); };
$('full').onclick = async () => {
  try { document.fullscreenElement ? await document.exitFullscreen() : await document.documentElement.requestFullscreen(); }
  catch { $('full').disabled = true; $('full').title = 'Full screen is not available here'; }
};
// Walking never depends on the mouse lock: the keys always move you, and while the mouse isn't locked
// you look around by dragging. The lock (mouse-look without dragging) is a bonus where the browser
// grants it; an embedded page, or a browser that refuses, just keeps drag-to-look.
let lockFailed = false;
function showHint(text, ms) {
  $('walkhinttext').textContent = text;
  $('walkhint').style.display = 'grid';
  clearTimeout(showHint.t);
  if (ms) showHint.t = setTimeout(() => { $('walkhint').style.display = 'none'; }, ms);
}
function lockRefused() {
  lockFailed = true;
  if (mode === 'walk') showHint('Drag to look · W A S D or arrows to walk', 3500);
}
document.addEventListener('pointerlockerror', lockRefused);
const tryLock = () => {
  if (lockFailed) return;
  try {
    const p = walk.domElement.requestPointerLock();
    if (p && p.catch) p.catch(lockRefused);
  } catch { lockRefused(); }
};
walk.lock = tryLock;
renderer.domElement.addEventListener('click', () => { if (mode === 'walk' && !walk.isLocked && !drag?.moved) tryLock(); });
walk.addEventListener('lock', () => { $('walkhint').style.display = 'none'; });
walk.addEventListener('unlock', () => {
  if (mode === 'walk') showHint('Click to look with the mouse · or drag to look · Esc again: nothing, F: fly', 4000);
});
let drag = null;
renderer.domElement.addEventListener('pointerdown', (e) => { if (mode === 'walk' && !walk.isLocked) drag = { x: e.clientX, y: e.clientY }; });
addEventListener('pointerup', () => { drag = null; });
addEventListener('pointermove', (e) => {
  if (!drag) return;
  const eu = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ');
  eu.y -= (e.clientX - drag.x) * 0.004;
  eu.x = THREE.MathUtils.clamp(eu.x - (e.clientY - drag.y) * 0.004, -1.45, 1.45);
  camera.quaternion.setFromEuler(eu);
  const moved = drag.moved || Math.abs(e.clientX - drag.x) + Math.abs(e.clientY - drag.y) > 3;
  drag = { x: e.clientX, y: e.clientY, moved };
});
addEventListener('keydown', (e) => { if (e.code === 'KeyF' && mode === 'walk') setMode('fly'); });
function updateHelp() {
  $('help').innerHTML = mode === 'fly'
    ? 'Drag: move · Right-drag: turn and tilt · Wheel: zoom · Arrows: pan'
    : 'Drag (or click, then move the mouse): look · W A S D / arrows: walk · Shift: run · Space: rise · F: fly';
}
updateHelp();

// ---------- level of detail, sun, adaptive resolution --------------------------------------------
function updateLOD() {
  const [cx, cy, cz] = t2b(camera.position);
  for (const t of terrainTiles) {
    const d = Math.hypot(t.cx - cx, t.cy - cy, cz - groundZ(cx, cy));
    const wantHi = d < 1100;
    if (wantHi && !t.hi) { t.hi = new THREE.Mesh(terrainPatch(t.c0, t.c1, t.r0, t.r1, 1), groundMat); t.hi.receiveShadow = true; t.hi.layers.enable(1); root.add(t.hi); }
    if (t.hi) t.hi.visible = wantHi;
    t.mesh.visible = !wantHi;
  }
  for (const tile of treeTiles.values()) {
    const d = Math.max(0, Math.hypot(tile.cx - cx, tile.cy - cy) - 350) + Math.max(0, cz - groundZ(cx, cy)) * 0.6;
    const level = d < 200 ? 0 : d < 700 ? 1 : 2;
    if (level !== tile.level) {
      tile.levels.forEach((ims, l) => ims.forEach((im) => (im.visible = l === level)));
      tile.level = level;
    }
  }
}
function updateSun() {
  // the shadow box follows what you're looking at: tight when close (sharp shadows), wide when high
  const focus = mode === 'fly' ? fly.target : camera.position;
  const dist = mode === 'fly' ? camera.position.distanceTo(fly.target) : 60;
  const half = THREE.MathUtils.clamp(dist * 0.9, 120, 2200);
  const cam = sun.shadow.camera;
  cam.left = -half; cam.right = half; cam.top = half; cam.bottom = -half;
  cam.near = 1; cam.far = 6000;
  cam.updateProjectionMatrix();
  // snap to shadow-map texels so shadows don't shimmer while moving
  const texel = (2 * half) / sun.shadow.mapSize.x;
  const f = focus.clone(); f.x = Math.round(f.x / texel) * texel; f.z = Math.round(f.z / texel) * texel;
  sun.target.position.copy(f);
  sun.position.copy(f).addScaledVector(toSun, 3000);
}
let frames = 0, tLast = performance.now(), fps = 60, slowAtFloor = 0;
function adaptResolution(now) {
  frames++;
  if (now - tLast < 1000) return;
  fps = (frames * 1000) / (now - tLast); frames = 0; tLast = now;
  // lower the resolution when the computer struggles, raise it back when there's room
  let pr = pixelRatio;
  if (params.get('fixedres')) { /* keep full resolution (screenshots) */ }
  else if (fps < 32) {
    // already at the lowest resolution and still slow: drop the ambient occlusion first (two slow
    // seconds in a row, so one hiccup doesn't turn it off)
    if (pr <= 0.5 && aoOn && aoParam !== '1') { slowAtFloor++; if (slowAtFloor >= 2) aoOn = false; }
    pr = Math.max(0.5, pr - 0.15);
  }
  else if (fps > 55) { pr = Math.min(maxPR, pr + 0.1); slowAtFloor = 0; }
  if (pr !== pixelRatio) { pixelRatio = pr; renderer.setPixelRatio(pr); if (gtao) sizeAO(); }
  const info = renderer.info.render;
  $('stats').innerHTML = `${fps.toFixed(0)} fps · ${Math.round((100 * pixelRatio) / maxPR)}% res${aoOn ? ' · AO' : ''}<br>${(info.triangles / 1e6).toFixed(2)} M triangles drawn`;
}

// ---------- ambient occlusion --------------------------------------------------------------------
// Soft contact shadows where walls meet the ground, in inside corners, between close buildings and
// under trees (GTAO, read from the frame's own depth, so the scene is drawn only once). The frame is
// drawn into an off-screen target, darkened by the AO, then tone-mapped to the screen. The radius grows
// with height, so from the air whole streets between buildings darken a little, not just wall feet.
// Turns itself off when the computer can't keep up (or ?ao=0; ?ao=1 keeps it on).
const aoParam = params.get('ao');
const aoAvailable = renderer.state.buffers.depth.getReversed() && aoParam !== '0';
let aoOn = aoAvailable;
let sceneRT = null, aoRT = null, gtao = null, outputPass = null, aoRadiusK = 0.04;
const _size = new THREE.Vector2();
function sizeAO() {
  renderer.getDrawingBufferSize(_size);
  const w = Math.max(1, Math.round(_size.x)), h = Math.max(1, Math.round(_size.y));
  sceneRT.setSize(w, h); aoRT.setSize(w, h);
  gtao.setSize(Math.max(1, Math.round(w / 2)), Math.max(1, Math.round(h / 2)));  // AO at half size: soft anyway
}
if (aoAvailable) {
  const depthTexture = new THREE.DepthTexture(1, 1, THREE.FloatType);
  sceneRT = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4, depthTexture });
  aoRT = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false });
  gtao = new GTAOPass(scene, camera, 1, 1, { depthTexture }, { radius: 3, distanceExponent: 1.4, thickness: 3,
                                                               distanceFallOff: 1, scale: 1.5, samples: 16 });
  gtao.blendIntensity = 0.85;
  outputPass = new OutputPass();   // AgX tone mapping and sRGB, as the plain render does
  outputPass.renderToScreen = true;
  sizeAO();
}
function renderFrame() {
  drawMap();
  routing?.render(renderer);
}
function drawMap() {
  if (isVector(basemap) && vector) { renderer.setRenderTarget(null); renderer.render(vector.scene, camera); return; }
  if (basemap !== 'campus3d') { renderer.setRenderTarget(null); renderer.render(scene, camera); renderBoundary(false); return; }
  if (!aoOn) { renderer.setRenderTarget(null); renderer.render(scene, camera); renderBoundary(false); return; }
  const dist = mode === 'fly' ? camera.position.distanceTo(fly.target) : 20;
  // thickness: how far behind a point (along the view) something may sit and still shade it; seen
  // from the air a wall's foot and its top differ by many metres, so it grows with the radius
  const r = THREE.MathUtils.clamp(dist * aoRadiusK, 2.5, 14);
  gtao.updateGtaoMaterial({ radius: r, thickness: r * 1.6 });
  renderer.setRenderTarget(sceneRT);
  renderer.render(scene, camera);
  gtao.render(renderer, aoRT, sceneRT);
  outputPass.render(renderer, null, aoRT);
  renderBoundary(true);
}

// ---------- basemap selector (bottom right) ------------------------------------------------------
const TOP_FOV = 18;                 // a narrow lens from high up reads almost like a flat map
function overhead(target, dist, fov) {     // same ground coverage, seen straight down with north up
  const k = Math.tan(THREE.MathUtils.degToRad(fov / 2)) / Math.tan(THREE.MathUtils.degToRad(TOP_FOV / 2));
  return target.clone().add(new THREE.Vector3(0, Math.max(150, dist * k), 0.01));
}
let vectorLoad = null;
async function loadVector() {
  vectorLoad ||= (async () => {
    const get = async (u) => (await fetch(u, { cache: 'no-cache' })).json();
    const data = await get(dataUrl('vector.json'));
    const features = man.features ? await get(dataUrl(man.features)).catch(() => null) : null;
    const rings = man.boundary ? (await get(dataUrl(man.boundary)).catch(() => null))?.rings : null;
    vector = buildVectorScene(data, features, rings);
  })().catch((e) => { vectorLoad = null; throw e; });
  return vectorLoad;
}
async function setBasemap(id) {
  if (id === basemap) return;
  if (isVector(id)) {
    try { await loadVector(); } catch { return; }
    vector.theme(id);
  }
  if (mode === 'walk') setMode('fly');
  tween = null;
  const was = basemap, wasTop = isTopDown(was);
  basemap = id;
  const top = isTopDown(id), t = fly.target, dist = camera.position.distanceTo(t);
  camera.layers.set(id === 'aerial' || id === 'aerial-l' ? 1 : 0);
  if (top && !wasTop) {
    camera.position.copy(overhead(t, dist, camera.fov));
    camera.fov = TOP_FOV; camera.updateProjectionMatrix();
  }
  fly.maxPolarAngle = top ? 0 : THREE.MathUtils.degToRad(86);
  fly.enableRotate = !top;
  fly.maxDistance = top ? 90000 : 40000;
  if (!top && wasTop) {                       // tilt back into a 3D view of the same ground
    setFov(35);
    const d = dist * Math.tan(THREE.MathUtils.degToRad(TOP_FOV / 2)) / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    camera.position.copy(t).add(new THREE.Vector3(0, d * 0.64, d * 0.77));
  }
  fly.update();
  labelLayer.classList.toggle('off', !labelsShown());
  document.body.classList.toggle('flatmap', isVector(id));
  markBasemap();
}
const mapsBtn = $('basemap-btn'), mapsList = $('basemap-list');
function markBasemap() {
  for (const li of mapsList.children) li.setAttribute('aria-selected', String(li.dataset.id === basemap));
  mapsBtn.querySelector('img').src = `data/basemaps/${basemap}.jpg`;
}
const openMaps = (on) => { mapsList.hidden = !on; mapsBtn.setAttribute('aria-expanded', String(on)); };
for (const [id, label] of BASEMAPS) {
  const li = document.createElement('li'); li.setAttribute('role', 'option'); li.dataset.id = id; li.tabIndex = 0;
  li.append(Object.assign(document.createElement('img'), { src: `data/basemaps/${id}.jpg`, alt: '' }),
            Object.assign(document.createElement('span'), { textContent: label }));
  li.onclick = () => { openMaps(false); setBasemap(id); };
  li.onkeydown = (e) => { if (e.code === 'Enter' || e.code === 'Space') { e.preventDefault(); li.onclick(); } };
  mapsList.appendChild(li);
}
mapsBtn.onclick = () => openMaps(mapsList.hidden);
addEventListener('keydown', (e) => { if (e.code === 'Escape') openMaps(false); });
markBasemap();
window.__setBasemap = setBasemap;

// ---------- find a route ---------------------------------------------------------------------------
routing = initRoutes({
  places: campusPlaces(places, info?.cards), b2t, groundZ, camera, canvas: renderer.domElement,
  loadNetwork: async () => (await fetch(dataUrl('routes.json'), { cache: 'no-cache' })).json(),
  flat: () => isVector(basemap),
  opened: () => { closeCard(); if (mode === 'walk') setMode('fly'); },
  view([x, y], radius) {                       // frame the whole route, looking from the south
    const lens = 35, wide = innerWidth > 760, panel = wide ? 355 : 0;
    const tanX = 18 / lens, tanY = tanX / camera.aspect;        // half-widths of the view per metre away
    const free = (innerWidth - panel) / innerWidth;             // the part the route panel does not cover
    const d = (radius * 1.25) / Math.min(tanX * free, tanY * (wide ? 1 : 0.5));
    // keep the route clear of the panel: to the right of it, or below it on a narrow screen
    const cx = x - d * tanX * (panel / innerWidth), cy = y + (wide ? 0 : d * tanY * 0.45);
    const z = isVector(basemap) ? 0 : groundZ(x, y);
    goTo({ location: [cx, cy - d * 0.6, z + d * 0.8], target: [cx, cy, z], lens_mm: lens });
  },
});
window.__route = routing;

// ---------- main loop ----------------------------------------------------------------------------
const clock = new THREE.Clock();
let lodTimer = 0;
// ---------- campus boundary: a glowing game-style line and light wall along the official outline ----------
// It is drawn after tone mapping (AgX would pale it), so with ambient occlusion on, hiding behind
// buildings and trees is worked out here from the scene's depth texture.
const edge = { uHeight: { value: 10 }, uHalf: { value: 2 }, uTime: treeTime, uDepth: { value: null },
               uRes: { value: new THREE.Vector2(1, 1) }, uManual: { value: 0 } };
const edgeScene = new THREE.Scene(), edgeRoot = new THREE.Group(), edgeMeshes = [];
edgeRoot.rotation.copy(root.rotation); edgeScene.add(edgeRoot);
if (man.features) {                              // fields, courts, ponds and small structures
  try { root.add(buildGrounds3D(await (await fetch(dataUrl(man.features), { cache: 'no-cache' })).json(), groundZ)); }
  catch (e) { console.warn('grounds not loaded', e); }
}
if (man.boundary) {
  let rings = [];
  try { rings = (await (await fetch(dataUrl(man.boundary), { cache: 'no-cache' })).json()).rings; } catch { /* no line */ }
  const wall = { pos: [], a: [], idx: [] }, strip = { pos: [], a: [], nrm: [], idx: [] };
  for (const ring of rings) {
    const pts = [];                       // the closed ring, resampled every few metres so it follows the hills
    ring.forEach((p, i) => {
      const q = ring[(i + 1) % ring.length], n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / 4));
      for (let k = 0; k < n; k++) pts.push([p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n]);
    });
    pts.push(pts[0]);
    let along = 0;
    const w0 = wall.pos.length / 3, s0 = strip.pos.length / 3;
    pts.forEach(([x, y], i) => {
      if (i) along += Math.hypot(x - pts[i - 1][0], y - pts[i - 1][1]);
      const a = pts[(i || pts.length - 1) - 1], b = pts[i < pts.length - 1 ? i + 1 : 1];
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / len, ny = (b[0] - a[0]) / len;
      const z = groundZ(x, y), slope = (groundZ(x + nx * 3, y + ny * 3) - groundZ(x - nx * 3, y - ny * 3)) / 6;
      for (const s of [0, 1]) { wall.pos.push(x, y, z - 0.3); wall.a.push(along, s); }
      for (const s of [-1, 1]) { strip.pos.push(x, y, z + 0.7); strip.a.push(along, s); strip.nrm.push(nx, ny, slope); }
    });
    for (let i = 0; i < pts.length - 1; i++) {
      for (const [g, o] of [[wall, w0], [strip, s0]]) { const k = o + i * 2; g.idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
    }
  }
  const geom = (g) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(g.pos, 3));
    geo.setAttribute('aEdge', new THREE.Float32BufferAttribute(g.a, 2));     // metres along, height or side
    if (g.nrm) geo.setAttribute('aNrm', new THREE.Float32BufferAttribute(g.nrm, 3));
    geo.setIndex(g.idx);
    return geo;
  };
  const glow = (isWall, strength, hidden, extra) => new THREE.ShaderMaterial({
    uniforms: { ...edge, uStrength: { value: strength }, uHidden: { value: hidden } },
    transparent: true, depthWrite: false, side: THREE.DoubleSide, ...extra,
    vertexShader: `
      #include <common>
      #include <logdepthbuf_pars_vertex>
      attribute vec2 aEdge; ${isWall ? '' : 'attribute vec3 aNrm;'}
      uniform float uHeight, uHalf;
      varying vec2 vEdge;
      void main() {
        vEdge = aEdge;
        vec3 p = position;
        ${isWall ? 'p.z += aEdge.y * uHeight;' : 'float off = aEdge.y * uHalf; p.xy += aNrm.xy * off; p.z += aNrm.z * off;'}
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `
      #include <common>
      #include <logdepthbuf_pars_fragment>
      uniform float uTime, uStrength, uHidden, uManual;
      uniform sampler2D uDepth;
      uniform vec2 uRes;
      varying vec2 vEdge;
      void main() {
        #include <logdepthbuf_fragment>
        float pulse = pow(fract((vEdge.x - uTime * 28.0) / 90.0), 6.0);       // streaks running round the edge
        vec3 gold = vec3(1.0, 0.52, 0.0), hot = vec3(1.0, 0.93, 0.35);
        ${isWall
          ? `float up = 1.0 - vEdge.y;
             float alpha = pow(up, 1.8) * (0.55 + 0.45 * pulse) + 0.10 * step(0.97, vEdge.y);
             vec3 col = mix(gold, hot, pow(up, 4.0) + pulse * 0.5);`
          : `float d = abs(vEdge.y);
             float core = 1.0 - smoothstep(0.3, 0.5, d);
             float alpha = max(core, pow(1.0 - d, 1.3) * 0.9);
             vec3 col = mix(gold, hot, min(1.0, core * 0.6 + pulse));`}
        if (uManual > 0.5) {   // reversed depth: a larger value is nearer
          float scene = texture2D(uDepth, gl_FragCoord.xy / uRes).x;
          if (scene > gl_FragCoord.z * 1.002) {
            // Show faintly through whatever stands right by the line (trees, a wall). A hill or a building far in
            // front hides it: the north edge runs 80 m down the bluff and must not be painted across the campus.
            float gap = 0.5 / gl_FragCoord.z - 0.5 / scene;          // metres between them (camera near = 0.5)
            alpha *= gap < 30.0 ? uHidden : 0.0;
          }
        }
        gl_FragColor = vec4(col, alpha * uStrength);
        #include <colorspace_fragment>
      }`,
  });
  const add = (geo, mat, order) => {
    const m = new THREE.Mesh(geo, mat);
    m.frustumCulled = false; m.renderOrder = order; m.layers.enable(1);
    edgeRoot.add(m); edgeMeshes.push(m);
    return m;
  };
  if (wall.pos.length) {
    const wg = geom(wall), sg = geom(strip);
    add(sg, glow(false, 1.0, 0.75), 6);
    add(wg, glow(true, 0.9, 0.4, { blending: THREE.AdditiveBlending }), 7);
  }
}
function renderBoundary(manual) {
  if (!edgeMeshes.length) return;
  edge.uManual.value = manual ? 1 : 0;
  if (manual) { edge.uDepth.value = sceneRT.depthTexture; edge.uRes.value.set(sceneRT.width, sceneRT.height); }
  for (const m of edgeMeshes) {
    m.material.depthTest = !manual;                 // the screen holds no scene depth after the AO passes
  }
  renderer.autoClear = false;
  renderer.render(edgeScene, camera);
  renderer.autoClear = true;
}
function updateBoundary() {       // taller and wider from far away, so it reads at any height
  const d = mode === 'fly' ? camera.position.distanceTo(fly.target) : 80;
  edge.uHeight.value = THREE.MathUtils.clamp(d * 0.014, 9, 24);
  edge.uHalf.value = THREE.MathUtils.clamp(d * 0.0065, 1.6, 17);
}

function tick(now) {
  const dt = Math.min(clock.getDelta(), 0.1);
  treeTime.value = now / 1000;
  if (tween) {
    const k = Math.min(1, (now - tween.t0) / tween.dur), e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    camera.position.lerpVectors(tween.from.p, tween.to.p, e);
    fly.target.lerpVectors(tween.from.t, tween.to.t, e);
    camera.fov = THREE.MathUtils.lerp(tween.fovFrom, tween.fovTo, e); camera.updateProjectionMatrix();
    if (k >= 1) tween = null;
  }
  if (mode === 'fly') fly.update();
  else {  // walk mode: the keys always move you, locked mouse or not
    const speed = (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 14 : 4.5) * dt;
    const before = camera.position.clone();
    if (keys.has('KeyW') || keys.has('ArrowUp')) walk.moveForward(speed);
    if (keys.has('KeyS') || keys.has('ArrowDown')) walk.moveForward(-speed);
    if (keys.has('KeyA') || keys.has('ArrowLeft')) walk.moveRight(-speed);
    if (keys.has('KeyD') || keys.has('ArrowRight')) walk.moveRight(speed);
    // walls: if the step lands in a building, keep whichever axis is free (slide along the wall)
    const [bx, by] = t2b(before), [nx, ny] = t2b(camera.position);
    const onGround = camera.position.y - b2t(0, 0, groundZ(nx, ny)).y < 4;  // hovering up high skips walls
    if (onGround && !clear(nx, ny)) {
      const [sx, sy] = clear(nx, by) ? [nx, by] : clear(bx, ny) ? [bx, ny] : [bx, by];
      const v = b2t(sx, sy, 0); camera.position.x = v.x; camera.position.z = v.z;
    }
    const [x, y, z] = t2b(camera.position);
    const g = groundZ(x, y) + 1.7;
    const lift = keys.has('Space') ? z + 12 * dt : Math.max(g, z - 20 * dt);
    camera.position.y = Math.max(g, lift);
  }
  lodTimer -= dt;
  if (lodTimer <= 0) { updateLOD(); lodTimer = 0.3; }
  updateSun();
  if (basemap === 'campus3d') updateGrass();
  updateBoundary();
  renderFrame();
  updateLabels();
  updateTrailPins();
  updateMapKit();
  adaptResolution(now);
  requestAnimationFrame(tick);
}

// north arrow + scale bar. North is +y in the campus frame, which is -z in the three.js scene. The arrow
// turns with the view; the bar is true at the point in the middle of the screen (perspective makes the
// scale differ elsewhere on the screen, so it follows the view's distance)
const mapkit = { rose: $('northrose'), line: $('scaleline'), l1: $('scalelabel'), l2: $('scalelabel2'), key: '', ang: 999 };
function niceLength(v) {
  const p = Math.pow(10, Math.floor(Math.log10(v))), f = v / p;
  return (f >= 5 ? 5 : f >= 2 ? 2 : 1) * p;
}
function updateMapKit() {
  const e = camera.matrixWorld.elements;                      // columns 0 and 1: the camera's right and up
  const ang = Math.round(Math.atan2(-e[2], -e[6]) * 1800 / Math.PI) / 10;   // degrees, 0.1 steps
  if (ang !== mapkit.ang) { mapkit.ang = ang; mapkit.rose.style.transform = `rotate(${ang}deg)`; }
  const dist = mode === 'fly' ? Math.max(1, camera.position.distanceTo(fly.target)) : 25;
  const mpp = 2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / innerHeight;   // metres per pixel
  const m = niceLength(mpp * 110), px = Math.round(m / mpp);
  const ft = m * 3.28084;
  const mi = ft >= 5280 / 2;
  const key = `${m}|${px}`;
  if (key === mapkit.key) return;
  mapkit.key = key;
  mapkit.line.style.width = `${px}px`;
  mapkit.l1.textContent = m >= 1000 ? `${m / 1000} km` : `${m} m`;
  mapkit.l2.textContent = mi ? `${(ft / 5280).toFixed(ft / 5280 < 1 ? 2 : 1)} mi` : `${Math.round(ft)} ft`;
}

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  if (gtao) sizeAO();
});

// start on the view named in the link (#atwood, #hero-south...), else the campus
const viewFromHash = () => {
  const h = location.hash.slice(1);
  const p = places.find((q) => q.id === h);
  if (p) { $('places').value = p.id; markActive(p.id); return p; }
  return man.cameras[h.replace('-', '_')];
};
addEventListener('hashchange', () => { const c = viewFromHash(); if (c) goTo(c); });
const start = viewFromHash() || man.cameras[params.get('view') || 'campus'];
camera.position.copy(b2t(...start.location)); fly.target.copy(b2t(...start.target)); setFov(start.lens_mm || 35);
fly.update(); updateLOD();
$('loading').style.opacity = 0; setTimeout(() => $('loading').remove(), 700);
requestAnimationFrame(tick);
window.__map = { scene, camera, renderer, fly, setMode, goTo, man, sun, hemi, gtao, grass, furniture,
                 get aoOn() { return aoOn; }, set aoOn(v) { aoOn = v && aoAvailable; },
                 get aoRadiusK() { return aoRadiusK; }, set aoRadiusK(v) { aoRadiusK = v; } };  // for debugging in the console

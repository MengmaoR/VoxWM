import * as THREE from '../vendor/three.module.min.js';
import { OrbitControls } from '../vendor/OrbitControls.js';

import { worldRecording, observerOverlay } from './world.js';

const worlds = [['ridge','Confluence Ridge'],['snow','Snowfield Citadels'],['valley','Rift Valley']];
const cases = [
  ['world_ridge', 'VoxWM', 'World Rollouts', 24],
  ['track_b_ep044_600f', 'VoxWM', 'Edit & Physics', 11],
  ['voxevolve_d1_190f', 'VoxEvolve', 'Water Flow', 12],
  ['voxevolve_d2_190f', 'VoxEvolve', 'Lava Spread', 12],
  ['voxevolve_d4_190f', 'VoxEvolve', 'Solidification', 12],
  ['voxgen_face9', 'VoxGen', 'Frontier', 0],
];
const cube = [48,48,48];
const volume = 48 ** 3;
const plane = new THREE.PlaneGeometry(1, 1);
const xyz = ([east, north, up]) => new THREE.Vector3(east, up, -north);
const asset = file => new URL('../media/3d/' + file, import.meta.url);
const fluid = type => type === 2 || type === 3;

async function loadScene(file, progress) {
  const response = await fetch(asset(file + '.bin'));
  if (!response.ok) throw Error('Scene unavailable');
  const total = Number(response.headers.get('content-length'));
  let received = 0;
  const meter = new TransformStream({
    transform(chunk, controller) {
      received += chunk.byteLength;
      if (total) progress(Math.round(100 * received / total));
      controller.enqueue(chunk);
    },
  });
  const stream = response.body.pipeThrough(meter).pipeThrough(new DecompressionStream('gzip'));
  const bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  const sep = bytes.indexOf(10);
  const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(0, sep)));
  const { views, palette, steps, count, ticks, gap } = meta;
  const colors = palette.map(([r,g,b]) => new THREE.Color((r << 16) + (g << 8) + b));
  const kinds = palette.map(entry => entry[3]);
  if (meta.updates) return {colors,kinds,...worldRecording(meta,bytes.subarray(sep+1))};
  const data = new DataView(bytes.buffer);
  let pos = sep + 1;
  const recordings = Array.from({ length: count }, () => {
    const initial = bytes.subarray(pos, pos + volume);
    pos += volume;
    const current = initial.slice();
    const rocks = new Uint8Array(volume);
    const deltas = Array.from({ length: steps }, () => {
      const count = data.getUint16(pos, true);
      pos += 2;
      const edits = [];
      for (let i = 0; i < count; i++, pos += 4) edits.push(data.getUint32(pos, true));
      return edits;
    });
    let at = 0;
    function seek(step) {
      let dirty = step < at;
      if (dirty) {
        current.set(initial);
        rocks.fill(0);
        at = 0;
      }
      while (at < step) {
        for (const edit of deltas[at++]) {
          const i = edit >>> 8;
          const id = edit & 255;
          // Only mark rock that formed directly from a fluid, never pre-existing stone.
          rocks[i] = kinds[id] === 4 && (rocks[i] || fluid(kinds[current[i]]));
          current[i] = id;
          dirty = true;
        }
      }
      return dirty;
    }
    return { initial, current, rocks, seek };
  });
  return { views, colors, kinds, recordings, steps, ticks, gap };
}

// One instance per exposed face. The exported arrays are [east, north, up].
const directions = [[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]].map(xyz);
const rotations = directions.map(normal => {
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal);
  return new THREE.Matrix4().makeRotationFromQuaternion(q);
});
const violet = new THREE.Color('#6D28D9');
const neutral = new THREE.Color('#f8fafc');
const blue = new THREE.Color('#008dff');
const orange = new THREE.Color('#ff5300');
const color = new THREE.Color();

function faceBatch(scene, water) {
  const material = new THREE.MeshLambertMaterial({ transparent: water, opacity: water ? .79 : 1 });
  let mesh;
  function allocate(count) {
    if (mesh) {
      scene.remove(mesh);
      mesh.dispose();
    }
    mesh = new THREE.InstancedMesh(plane, material, count);
    mesh.frustumCulled = false;
    scene.add(mesh);
  }
  allocate(water ? 4096 : 16384);

  return (faces, palette, fadeWater) => {
    if (faces.length > mesh.instanceMatrix.count) allocate(faces.length + 1024);
    if (water) material.opacity = fadeWater ? .48 : .79;
    mesh.count = faces.length;
    const { colors, kinds, recording, highlight, rock, view } = palette;
    const [nx,ny,nz] = view.shape || cube;
    const stride = ny*nz;
    const cells = recording.current;
    const ceiling = palette.slice + view.low[2];
    for (let j = 0; j < faces.length; j++) {
      const index = faces[j] >> 3;
      const d = faces[j] & 7;
      const x = Math.floor(index / stride), y = Math.floor(index / nz) % ny, z = index % nz;
      const n = directions[d];
      const matrix = rotations[d].setPosition(x+.5+n.x/2, z+.5+n.y/2, -y-.5+n.z/2);
      mesh.setMatrixAt(j, matrix);
      const id = recording.current[index];
      color.copy(colors[id]);
      if (highlight) {
        if (fluid(kinds[id])) color.copy(water ? blue : orange);
        else color.lerp(neutral, .65);
      }
      if (rock && recording.rocks[index]) color.copy(violet);
      // Coordinate-locked variation matches the palette atlas across all three panes.
      const shade = 1 + (((x * 757 + y * 971 + z * 163) % 29) - 14) * .006;
      // Dim creases at the base of cliffs and in the corners of each terrace.
      let neighbors = 0;
      if (d === 5 && z+1 < ceiling) {
        if (x > 0 && cells[index+1-stride]) neighbors++;
        if (x+1 < nx && cells[index+1+stride]) neighbors++;
        if (y > 0 && cells[index+1-nz]) neighbors++;
        if (y+1 < ny && cells[index+1+nz]) neighbors++;
      }
      const light = (d === 5 ? 1.08 : .97) * (1-neighbors*.13);
      mesh.setColorAt(j, color.multiplyScalar(shade*light));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  };
}

function chunkLines(view) {
  const points = [];
  const shape = view.dual ? [16,16,16] : view.shape || [view.size,view.size,view.size];
  const origins = view.dual ? [[4,16,0],[28,16,0]] : [view.low];
  for (const low of origins) {
    for (let axis = 0; axis < 3; axis++) {
      const b = (axis+1)%3, c = (axis+2)%3;
      for (let u = 0; u <= shape[b]; u += 16) for (let v = 0; v <= shape[c]; v += 16) {
        const start = low.slice();
        start[b] += u;
        start[c] += v;
        points.push(xyz(start));
        start[axis] += shape[axis];
        points.push(xyz(start));
      }
    }
  }
  return new THREE.BufferGeometry().setFromPoints(points);
}

function pane() {
  const scene = new THREE.Scene();
  const solids = faceBatch(scene, false);
  const water = faceBatch(scene, true);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xe6eef9, 1.35));
  const sun = new THREE.DirectionalLight(0xfff9ee, 2.12);
  scene.add(sun);
  const floor = new THREE.GridHelper(240, 60, 0xdce3ee, 0xe7ecf2);
  floor.material.transparent = true;
  floor.material.opacity = .58;
  scene.add(floor);
  const lines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({
    color: 0x334b73, transparent: true, opacity: .32, depthTest: false, depthWrite: false,
  }));
  lines.renderOrder = 2;
  scene.add(lines);
  const seam = new THREE.Mesh(plane, new THREE.MeshBasicMaterial({
    color: 0xdc2626, transparent: true, opacity: .17, depthWrite: false, depthTest: false,
    side: THREE.DoubleSide,
  }));
  seam.add(new THREE.LineSegments(new THREE.EdgesGeometry(plane), new THREE.LineBasicMaterial({
    color: 0xdc2626, transparent: true, opacity: .85, depthTest: false,
  })));
  seam.rotation.y = Math.PI/2;
  scene.add(seam);

  // A handful of new rock cells can be completely hidden under the lava.
  const marker = new THREE.InstancedMesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial({
    color: violet, transparent: true, depthTest: false, depthWrite: false,
  }), 2048);
  marker.frustumCulled = false;
  marker.renderOrder = 3;
  scene.add(marker);
  const transform = new THREE.Matrix4();
  const opaque = [], translucent = [];
  function update(options) {
    const { view, slice, kinds, recording, rock, showSeam, grid } = options;
    const [x0, y0, z0] = view.low;
    const [nx,ny,nz] = view.shape || cube;
    const stride = ny*nz;
    const x1 = view.shape ? nx : x0 + view.size, y1 = view.shape ? ny : y0 + view.size, z1 = z0 + slice;
    const cells = recording.current;
    opaque.length = translucent.length = marker.count = 0;
    for (let x = x0; x < x1; x++) for (let y = y0; y < y1; y++) for (let z = z0; z < z1; z++) {
      const i = (x*ny + y)*nz + z;
      const kind = kinds[cells[i]];
      if (!kind) continue;
      if (rock && recording.rocks[i] && marker.count < marker.instanceMatrix.count) {
        marker.setMatrixAt(marker.count++, transform.makeTranslation(x+.5, z+.5, -y-.5));
      }
      const faces = kind === 2 ? translucent : opaque;
      // Solid surfaces behind translucent water also need to be visible.
      const visible = n => !cells[n] || (kind !== 2 && kinds[cells[n]] === 2);
      const face = i << 3;
      if (x === x0 || visible(i-stride)) faces.push(face);
      if (x+1 === x1 || visible(i+stride)) faces.push(face+1);
      if (y === y0 || visible(i-nz)) faces.push(face+2);
      if (y+1 === y1 || visible(i+nz)) faces.push(face+3);
      if (z === z0 || visible(i-1)) faces.push(face+4);
      if (z+1 === z1 || visible(i+1)) faces.push(face+5);
    }
    marker.instanceMatrix.needsUpdate = true;
    solids(opaque, options);
    water(translucent, options, rock);
    lines.visible = grid;
    seam.visible = showSeam && z1 > 0;
    seam.position.set(32, z1/2, -24);
    seam.scale.set(48, z1, 1);
  }

  function frame(view) {
    floor.visible = !view.shape;
    floor.position.set(24, view.low[2]-.15, -24);
    lines.geometry.dispose();
    lines.geometry = chunkLines(view);
    lines.material.color.setHex(view.shape ? 0x85c7ff : 0x334b73);
    lines.material.opacity = view.shape ? .16 : .32;
    const eye = xyz(view.eye);
    sun.position.set(eye.x-eye.z, 2, eye.z+eye.x);
  }
  return { scene, update, frame };
}

function viewport(canvas, boxes, takeControl) {
  if (!window.DecompressionStream || !window.TransformStream) return null;
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: true });
  if (!gl) return null;
  const renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setScissorTest(true);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 300);
  const panes = boxes.map(pane);
  const observer = observerOverlay();
  panes[3].scene.add(observer.window);
  const target = new THREE.Vector3();
  const controls = boxes.map(box => {
    const orbit = new OrbitControls(camera, box);
    orbit.target = target;
    orbit.minZoom = .45;
    orbit.maxZoom = 10;
    orbit.rotateSpeed = .58;
    orbit.addEventListener('start', takeControl);
    orbit.addEventListener('change', redraw);
    return orbit;
  });
  let view, frames = [], pending;
  function draw() {
    pending = null;
    if (!view || !frames.length) return;
    panes.forEach(({ scene }, i) => {
      if (!frames[i][2] || !frames[i][3]) return;
      renderer.setViewport(...frames[i]);
      renderer.setScissor(...frames[i]);
      renderer.render(scene, camera);
      if (i === 3 && scene.visible) observer.draw(renderer, camera, frames[i][3]);
    });
  }
  function redraw() {
    if (!pending) pending = requestAnimationFrame(draw);
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);
    frames = boxes.map(box => [box.offsetLeft, h - box.offsetTop - box.offsetHeight,
      box.offsetWidth, box.offsetHeight]);
    if (!view) return;
    project();
  }
  function project() {
    const active = frames.find(rect => rect[2] && rect[3]);
    if (!active) return;
    const aspect = active[2] / active[3];
    const half = Math.max(view.span[0] / aspect, view.span[1]) * .54;
    camera.left = -half*aspect;
    camera.right = half*aspect;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    redraw();
  }
  const layout = new ResizeObserver(resize);
  layout.observe(canvas);
  layout.observe(boxes[0]);
  function track(pose) {
    Object.assign(view,pose);
    target.copy(xyz(pose.center));
    camera.position.copy(target).addScaledVector(xyz(pose.eye), 130);
    camera.lookAt(target);
    project();
  }
  function reset(next) {
    view = next;
    target.copy(xyz(view.center));
    camera.position.copy(target).addScaledVector(xyz(view.eye), 100);
    camera.zoom = 1;
    controls[0].update();
    panes.forEach((p,i) => { if (!!view.shape === (i === 3)) p.frame(view); });
    resize();
  }
  return { panes, reset, redraw, track, observer };
}

// Inline line icons keep the HUD independent of network assets and icon fonts.
const glyphs = {
  fullscreen: 'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5',
  shrink: 'M4 9h5V4m11 5h-5V4M9 20v-5H4m11 5v-5h5',
  reset: 'M3 11a9 9 0 1 1 2.4 7M3 5v6h6',
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4.5 2.6c-1 .6-1.5 1-1.5 2.4m0 3h.01',
  grid: 'M9 3 6 21M17.5 3l-3 18M4 8h17M3 16h17',
  active: 'M10 3c.7 6.9 1.9 8.3 8 9-6.1.7-7.3 2.1-8 9-.7-6.9-1.9-8.3-8-9 6.1-.7 7.3-2.1 8-9ZM19 2v6m-3-3h6',
  play: 'M7 4.7 19 12 7 19.3Z',
  pause: 'M6 5h4v14H6zm8 0h4v14h-4z',
  cube: 'M12 2 2.8 7v10l9.2 5 9.2-5V7L12 2Zm0 20V12L3 7m9 5 9-5',
};
function icon(name) {
  const fill = ['play', 'pause'].includes(name) ? 'currentColor' : 'none';
  return `<svg width="17" height="17" viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${glyphs[name]}"/></svg>`;
}

function fullscreen(frame, button) {
  function sync(expanded) {
    frame.classList.toggle('vox-expanded', expanded);
    const text = expanded ? 'Exit Fullscreen' : 'Fullscreen';
    button.innerHTML = icon(expanded ? 'shrink' : 'fullscreen') + `<span>${text}</span>`;
    button.setAttribute('aria-label', text);
    button.title = text;
  }
  // On mobile browsers without the element fullscreen API, expand in-page.
  function maximize(on) {
    document.documentElement.classList.toggle('vox-maximized', on);
    sync(on);
  }
  button.onclick = async () => {
    if (document.fullscreenElement === frame) return document.exitFullscreen();
    if (frame.classList.contains('vox-expanded')) return maximize(false);
    if (!document.fullscreenEnabled) return maximize(true);
    try { await frame.requestFullscreen(); } catch { maximize(true); }
  };
  document.addEventListener('fullscreenchange', () => sync(document.fullscreenElement === frame));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && document.documentElement.classList.contains('vox-maximized')) maximize(false);
  });
  sync(false);
}

export function init(root) {
  const defer = matchMedia('(max-width: 767px), (pointer: coarse) and (max-width: 1024px)').matches;
  root.innerHTML = `
    <div class="segmented vox-tabs" role="group" aria-label="Voxel scenes">${cases.map(([, , label], index) =>
      `<button type="button" data-scene="${index}" aria-pressed="false">${label}</button>`
    ).join('')}</div>
    <div class="vox-frame" aria-label="3D Voxel Explorer">
      <div class="vox-panes">
        <canvas aria-hidden="true"></canvas>
        ${Array.from({length: 3}, (_,i) => `
          <div class="vox-pane">
            ${i < 2 ? '<div class="vox-label vox-glass"></div>' : `
              <label class="vox-baselines vox-glass">
                Baseline
                <select aria-label="Baseline model">
                  <option hidden disabled>Dream-Cubed</option>
                  <option selected>PERSIST-S</option>
                  <option>PERSIST-XL</option>
                </select>
              </label>`}
            <div class="vox-screen" role="img"><img alt="" hidden></div>
            <div class="vox-sites"><span>Landmark</span><span>Fluids</span></div>
          </div>`).join('')}
        <div class="vox-solo" role="img"><img alt="" hidden></div>
      </div>
      <div class="segmented vox-worlds" role="group" aria-label="World">
        ${worlds.map(([,world],i)=>`<button type="button" aria-pressed="${!i}">${world}</button>`).join('')}
      </div>
      <div class="vox-header">
        <div class="vox-telemetry vox-glass">
          <i></i><output class="vox-status"></output>
          <span class="vox-loading" hidden>Loading 3D world · <b>0%</b></span>
        </div>
        <div class="vox-actions vox-glass">
          <button type="button" class="vox-fullscreen"></button>
          <button type="button" class="vox-reset" title="Reset View" aria-label="Reset View">${icon('reset')}<span>Reset View</span></button>
          <button type="button" class="vox-help" title="Controls" aria-label="Controls" aria-expanded="false" aria-controls="vox-instructions">${icon('help')}<span>Controls</span></button>
        </div>
        <aside id="vox-instructions" class="vox-glass" hidden>
          <div>Drag <strong>Orbit</strong></div><div>Scroll <strong>Zoom</strong></div><div>Right-Drag <strong>Pan</strong></div>
          <div class="vox-touch">Pinch <strong>Zoom</strong></div><div class="vox-touch">Two-finger drag <strong>Pan</strong></div>
          <small></small>
        </aside>
      </div>
      <div class="vox-controls vox-glass">
        <div class="vox-time">
          <button type="button" class="vox-play" aria-label="Play" title="Play">${icon('play')}</button>
          <input type="range" name="step" aria-label="Simulation step" min="0" max="479" value="0">
          <button class="vox-speed" type="button" aria-label="Playback speed">1×</button>
        </div>
        <label class="vox-slice">Y-Slice <input name="slice" type="range" min="1" max="48" value="48"></label>
        <div class="vox-options">
          <button type="button" name="highlight" aria-pressed="false">${icon('active')} Highlight Active</button>
          <button type="button" name="grid" aria-pressed="false">${icon('grid')} Chunk Grid</button>
        </div>
      </div>
      <button type="button" class="vox-launch" hidden>${icon('cube')} Launch 3D Viewer</button>
    </div>`;
  const get = selector => root.querySelector(selector);
  const all = selector => [...root.querySelectorAll(selector)];
  const frame = get('.vox-frame');
  const canvas = get('canvas');
  const boxes = all('.vox-screen');
  const labels = all('.vox-label');
  const play = get('.vox-play');
  const launch = get('.vox-launch');
  const status = get('.vox-status');
  const loading = get('.vox-loading');
  const { highlight, grid, step, slice } = Object.fromEntries(all('[name]').map(i => [i.name, i]));
  const isOn = option => option.getAttribute('aria-pressed') === 'true';
  const setOn = (option, value) => option.setAttribute('aria-pressed', value);
  const solo = get('.vox-solo');
  const worldsDock = get('.vox-worlds');
  const baseline = get('.vox-baselines select');
  const speed = get('.vox-speed');
  let stage, index, data, view, playback, start, progressTimer;
  let serial = 0, variant = 1, world = 0, rate = 1, tracking = true;
  let visible = false, wantsPlay = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  fullscreen(frame, get('.vox-fullscreen'));

  const help = get('.vox-help');
  const guide = get('#vox-instructions');
  function setHelp(open) {
    help.setAttribute('aria-expanded', open);
    guide.hidden = !open;
  }
  help.onclick = () => setHelp(guide.hidden);
  document.addEventListener('pointerdown', e => {
    if (!guide.hidden && !help.contains(e.target) && !guide.contains(e.target)) setHelp(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !guide.hidden) {
      setHelp(false);
      help.focus();
    }
  });

  function updateSlider(input) {
    input.style.setProperty('--ratio', 100 * input.value / Math.max(1, input.max) + '%');
  }
  const source = () => index === 0 ? 'world_' + worlds[world][0] : cases[index][0];
  const modelIndex = () => index === 5 ? 2 + variant : 1 + variant;
  const fps = () => cases[index][3] * rate;
  function refresh(force = true) {
    if (!data || !stage) return;
    const tick = +step.value;
    const active = isOn(highlight);
    const original = data.ticks?.[tick] ?? tick;
    updateSlider(step);
    updateSlider(slice);
    if (index === 0) {
      if (tracking) stage.track(data.pose(tick));
      stage.observer.seek(data.route, tick, isOn(grid));
      stage.redraw();
    }
    const missing = data.gap && original >= data.gap[0] && original < data.gap[1];
    boxes[2].classList.toggle('outside', !!missing);
    let dirty = false;
    const selection = index === 0 ? [0] : [0,1,modelIndex()];
    selection.forEach((model,i) => {
      const recording = data.recordings[model];
      if (!recording.seek(tick) && !force) return;
      dirty = true;
      stage.panes[index === 0 ? 3 : i].update({
        view, recording, colors:data.colors, kinds:data.kinds, slice:+slice.value,
        highlight:active && !!data.steps, rock:active && index === 4,
        grid:isOn(grid), showSeam:active && index === 5,
      });
    });
    const readout = index === 0 ? `${data.occupied.size} CHUNKS · ${(tick/24).toFixed(1)} s`
      : index === 1 ? `FRAME ${original+1} / 600 · ${(original/24).toFixed(1)} s`
      : index === 5 ? '48³ VOXELS' : `STEP ${tick} / 190 · ${(tick/12).toFixed(1)} s`;
    if (status.value !== readout) status.value = readout;
    if (dirty) stage.redraw();
  }

  function reset() {
    if (!data || !stage) return;
    tracking = true;
    if (index === 0) Object.assign(view,data.pose(+step.value));
    stage.reset(view);
    slice.value = slice.max;
    refresh();
  }

  function pause() {
    cancelAnimationFrame(playback);
    playback = null;
    play.title = 'Play';
    play.setAttribute('aria-label', 'Play');
    play.innerHTML = icon('play');
  }
  function advance(now) {
    const tick = Math.floor(Math.max(0,now-start)*fps()/1000) % (data.steps+1);
    if (+step.value !== tick) {
      step.value = tick;
      refresh(false);
    }
    playback = requestAnimationFrame(advance);
  }
  function resume() {
    if (!wantsPlay || !visible || document.hidden || !data?.steps || playback) return;
    start = performance.now() - (+step.value * 1000 / fps());
    play.title = 'Pause';
    play.setAttribute('aria-label','Pause');
    play.innerHTML = icon('pause');
    playback = requestAnimationFrame(advance);
  }
  play.onclick = () => {
    wantsPlay = !playback;
    if (!wantsPlay) pause();
    else resume();
  };
  speed.onclick = () => {
    rate = rate === 1 ? .5 : 1;
    speed.textContent = rate + '×';
    if (playback) start = performance.now() - (+step.value * 1000 / fps());
  };
  step.oninput = () => { wantsPlay = false; pause(); refresh(false); };
  slice.oninput = () => refresh();
  get('.vox-reset').onclick = reset;
  for (const option of [grid, highlight]) {
    option.onclick = () => { setOn(option, !isOn(option)); refresh(); };
  }
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) resume();
    else pause();
  }, { threshold:.08 }).observe(frame);
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); else resume(); });
  matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change', e => {
    wantsPlay = !e.matches;
    if (wantsPlay) resume(); else pause();
  });

  function preview(canLaunch) {
    pause();
    frame.classList.add('vox-preview');
    frame.classList.remove('vox-busy');
    launch.hidden = !canLaunch;
    if (index === 0) {
      const img = solo.querySelector('img');
      img.src = asset(source() + '.webp');
      img.hidden = false;
      status.value = 'PREVIEW';
    } else {
      status.value = 'PREVIEW';
      boxes.forEach((box, i) => {
        const img = box.querySelector('img');
        img.src = asset(source() + '_' + (i === 2 ? modelIndex() : i) + '.webp');
        img.hidden = false;
      });
    }
    loading.hidden = true;
  }

  function updateLabels() {
    const [,module,label] = cases[index];
    baseline.selectedIndex = variant;
    ['Ground Truth',module,baseline.options[variant].textContent].forEach((name,i) => {
      if (labels[i]) labels[i].textContent = name;
      boxes[i].setAttribute('aria-label',name + ' · ' + label);
    });
  }
  async function select(n) {
    const request = ++serial;
    const sameTimeline = n === index || ([2,3,4].includes(n) && [2,3,4].includes(index));
    const keepTime = sameTimeline && data ? +step.value : null;
    pause();
    clearTimeout(progressTimer);
    if (n !== index && !sameTimeline) variant = n === 5 ? 0 : 1;
    index = n;
    data = null;
    stage?.panes.forEach(({scene}) => scene.visible = false);
    boxes[2].classList.remove('outside');
    frame.classList.toggle('vox-world',n === 0);
    frame.classList.toggle('vox-dual',n === 1);
    worldsDock.hidden = n !== 0;
    solo.setAttribute('aria-label',worlds[world][1]);
    baseline.options[0].hidden = baseline.options[0].disabled = n !== 5;
    updateLabels();
    all('[data-scene]').forEach((b,i) => setOn(b,i === n));
    all('.vox-worlds button').forEach((b,i) => setOn(b,i === world));
    get('.vox-time').hidden = n === 5;
    guide.querySelector('small').textContent = n === 5
      ? 'Highlight Active shows the frontier seam in red.'
      : n === 0 ? 'Drag to take the camera. Reset View resumes the guided orbit.'
      : 'Highlight Active isolates water and lava.' + (n === 4 ? ' Violet marks new rock.' : '');
    if (!stage) return preview(stage === undefined);
    frame.classList.remove('vox-preview');
    frame.classList.add('vox-busy');
    launch.hidden = true;
    all('img').forEach(img => { img.hidden = true; });
    const progress = value => {
      if (request !== serial) return;
      loading.hidden = false;
      loading.querySelector('b').textContent = value + '%';
    };
    progress(0);
    try {
      const next = await loadScene(source(),progress);
      if (request !== serial || !stage) return;
      data = next;
    } catch {
      if (request === serial) preview(false);
      return;
    }
    stage.panes.forEach(({scene},i) => scene.visible = (i === 3) === (n === 0));
    view = data.views.at(-1);
    view.dual = n === 1;
    step.max = data.steps;
    step.value = keepTime ?? (wantsPlay ? 0 : data.steps);
    slice.max = n === 1 ? 16 : view.size;
    setOn(highlight,n === 5);
    setOn(grid,false);
    reset();
    frame.classList.remove('vox-busy');
    progress(100);
    progressTimer = setTimeout(() => { loading.hidden = true; },360);
    resume();
  }
  async function activate(n) {
    if (!stage) stage = viewport(canvas,[...boxes,solo],() => { tracking = false; });
    return select(n);
  }
  launch.onclick = () => activate(index);
  get('.vox-frame').addEventListener('show-recording',event => {
    if (index !== event.detail) select(event.detail);
  });
  all('[data-scene]').forEach((b,i) => b.onclick = () => { if (i !== index) select(i); });
  all('.vox-worlds button').forEach((b,i) => b.onclick = () => {
    if (i === world) return;
    world = i;
    select(0);
  });
  baseline.onchange = () => {
    variant = baseline.selectedIndex;
    updateLabels();
    if (data && stage) refresh();
    else if (frame.classList.contains('vox-preview')) preview(!launch.hidden);
  };
  canvas.addEventListener('webglcontextlost', () => {
    stage = null;
    preview(false);
  });
  return defer ? select(0) : activate(0);
}

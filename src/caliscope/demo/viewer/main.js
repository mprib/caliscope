import {
  AmbientLight,
  AxesHelper,
  Box3,
  BufferGeometry,
  CanvasTexture,
  Color,
  DirectionalLight,
  Float32BufferAttribute,
  GridHelper,
  Group,
  InstancedMesh,
  LineBasicMaterial,
  LineSegments,
  MathUtils,
  Matrix4,
  MeshStandardMaterial,
  PerspectiveCamera,
  Quaternion,
  Raycaster,
  Scene,
  SphereGeometry,
  Sprite,
  SpriteMaterial,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PlaybackClock, edgeSegments, framePoints, overlayFrame, validatePlayback } from './playback.js';

window.__caliscopeViewerLoaded = true;

const el = (id) => document.getElementById(id);
const viewport = el('viewport');
const scene = new Scene();
scene.background = new Color('#1e1e2e');
const camera = new PerspectiveCamera(42, 1, 0.01, 1000);
camera.up.set(0, 0, 1);

let renderer, controls;
let data, clock, renderedFrame = -1, grid;
let rigs = [];
let viewRigId = null;
let layers = [];
let activeCamera = null;
let cameraButtons = [];
const overlayShown = { boxes: true, points: true };

const pointer = new Vector2();
const raycaster = new Raycaster();
let hovering = false;
let pointerPixels = [0, 0];

const sphere = new SphereGeometry(1, 12, 8);
const matrix = new Matrix4();
const position = new Vector3();
const scale = new Vector3();
const rotation = new Quaternion();
const fitBox = new Box3();

function showError(error) {
  el('error').textContent = error.message || String(error);
  el('error').hidden = false;
}

try {
  renderer = new WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  viewport.prepend(renderer.domElement);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.screenSpacePanning = true;
  controls.addEventListener('start', () => { hovering = false; el('tooltip').hidden = true; });
  scene.add(new AmbientLight(0xffffff, 2.5));
  const light = new DirectionalLight(0xffffff, 3);
  light.position.set(2, -3, 6);
  scene.add(light);
  scene.add(new AxesHelper(0.75));
  new ResizeObserver(() => {
    const { width, height } = viewport.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height);
    camera.aspect = width / height;
    if (activeCamera) applyCameraProjection(activeCamera);
    else camera.updateProjectionMatrix();
    updateCameraFrame();
  }).observe(viewport);
} catch {
  showError(new Error('WebGL is unavailable. Open this viewer in a WebGL-capable browser.'));
}

function resetView() {
  if (!data) return;
  leaveCameraView();
  const center = fitBox.getCenter(new Vector3());
  const size = fitBox.getSize(new Vector3()).length();
  const radius = Math.max(size / 2, 0.5);
  const fov = Math.min(
    MathUtils.degToRad(camera.fov),
    2 * Math.atan(Math.tan(MathUtils.degToRad(camera.fov / 2)) * camera.aspect),
  );
  const distance = radius / Math.sin(fov / 2) * 1.15;
  camera.position.copy(center).addScaledVector(new Vector3(1.2, -1.6, 0.85).normalize(), distance);
  camera.near = 0.005;
  camera.far = Math.max(1000, distance * 100);
  camera.updateProjectionMatrix();
  controls.target.copy(center);
  controls.update();
}

function setLayerOpacity(inCameraView) {
  for (const layer of layers) {
    layer.mesh.material.transparent = inCameraView;
    layer.mesh.material.opacity = inCameraView ? 0.72 : 1;
    layer.mesh.material.needsUpdate = true;
    if (layer.lines) {
      layer.lines.material.transparent = inCameraView;
      layer.lines.material.opacity = inCameraView ? 0.82 : 1;
      layer.lines.material.needsUpdate = true;
    }
  }
}

function cameraRenderArea() {
  const width = viewport.clientWidth, height = viewport.clientHeight;
  if (!activeCamera) return { x: 0, y: 0, width, height };
  const [imageWidth, imageHeight] = activeCamera.image_size_px;
  const aspect = imageWidth / imageHeight;
  if (width / height > aspect) {
    const frameWidth = height * aspect;
    return { x: (width - frameWidth) / 2, y: 0, width: frameWidth, height };
  }
  const frameHeight = width / aspect;
  return { x: 0, y: (height - frameHeight) / 2, width, height: frameHeight };
}

function updateCameraFrame() {
  const frame = el('camera-frame');
  if (!activeCamera) { frame.hidden = true; return; }
  const { x, y, width, height } = cameraRenderArea();
  frame.style.left = `${x + 1}px`; frame.style.top = `${y + 1}px`;
  frame.style.width = `${Math.max(0, width - 2)}px`; frame.style.height = `${Math.max(0, height - 2)}px`;
  frame.hidden = false;
  const video = el('video-overlay');
  video.style.left = `${x}px`; video.style.top = `${y}px`; video.style.width = `${width}px`; video.style.height = `${height}px`;
  const overlay = el('track-overlay');
  overlay.style.left = `${x}px`; overlay.style.top = `${y}px`; overlay.style.width = `${width}px`; overlay.style.height = `${height}px`;
  overlay.width = Math.round(width * devicePixelRatio); overlay.height = Math.round(height * devicePixelRatio);
  drawTrackOverlay();
}

function drawTrackOverlay() {
  const overlay = el('track-overlay');
  const context = overlay.getContext('2d');
  context.clearRect(0, 0, overlay.width, overlay.height);
  const tracks = activeCamera && data?.camera_overlays && renderedFrame >= 0
    ? overlayFrame(data.camera_overlays, activeCamera.id, renderedFrame) : null;
  overlay.hidden = !tracks;
  if (!tracks) return;
  const [imageWidth] = activeCamera.image_size_px;
  const pxScale = overlay.width / imageWidth;
  context.lineWidth = 2 * devicePixelRatio;
  context.font = `600 ${11 * devicePixelRatio}px system-ui`;
  for (const track of tracks) {
    const color = track.color || '#f9e2af';
    context.strokeStyle = color;
    context.fillStyle = color;
    if (overlayShown.boxes && track.box) {
      const [x1, y1, x2, y2] = track.box.map(v => v * pxScale);
      context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.fillText(track.label, x1 + 4 * devicePixelRatio, Math.max(14 * devicePixelRatio, y1 - 5 * devicePixelRatio));
    }
    if (overlayShown.points && track.points) {
      for (const point of track.points) {
        if (!point) continue;
        context.beginPath();
        context.arc(point[0] * pxScale, point[1] * pxScale, 2.5 * devicePixelRatio, 0, 2 * Math.PI);
        context.fill();
      }
    }
  }
}

function applyCameraProjection(source) {
  const [[fx, , cx], [, fy, cy]] = source.intrinsics_px;
  const [width, height] = source.image_size_px;
  const r = source.world_to_camera_rotation;
  const t = source.world_to_camera_translation_m;
  // OpenCV (+X right, +Y down, +Z forward) -> Three.js (+X right, +Y up, -Z forward)
  const view = new Matrix4().set(
    r[0][0], r[0][1], r[0][2], t[0],
    -r[1][0], -r[1][1], -r[1][2], -t[1],
    -r[2][0], -r[2][1], -r[2][2], -t[2],
    0, 0, 0, 1,
  );
  const near = 0.005, far = 1000;
  camera.matrixAutoUpdate = false;
  camera.matrixWorldInverse.copy(view);
  camera.matrixWorld.copy(view).invert();
  camera.matrix.copy(camera.matrixWorld);
  camera.matrixWorldNeedsUpdate = false;
  camera.projectionMatrix.set(
    2 * fx / width, 0, 1 - 2 * cx / width, 0,
    0, 2 * fy / height, 2 * cy / height - 1, 0,
    0, 0, -(far + near) / (far - near), -2 * far * near / (far - near),
    0, 0, -1, 0,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

function updateCameraButtons() {
  cameraButtons.forEach(({ button, id }) => {
    button.setAttribute('aria-pressed', String(activeCamera?.id === id));
  });
}

function enterCameraView(source) {
  if (!source) return;
  activeCamera = source;
  controls.enabled = false;
  applyCameraProjection(source);
  updateCameraFrame();
  const video = el('video-overlay');
  if (source.video_url) {
    video.src = source.video_url;
    video.hidden = false;
    el('video-control').hidden = false;
    video.addEventListener('loadedmetadata', () => {
      const offset = data.video_offset_s || 0;
      video.currentTime = offset + data.times_s[Math.max(renderedFrame, 0)];
    }, { once: true });
  }
  setLayerOpacity(true);
  updateCameraButtons();
}

function leaveCameraView() {
  if (!activeCamera) return;
  activeCamera = null;
  const video = el('video-overlay');
  video.pause(); video.hidden = true; video.removeAttribute('src'); video.load();
  el('video-control').hidden = true;
  updateCameraFrame();
  el('track-overlay').hidden = true;
  camera.matrixAutoUpdate = true;
  camera.matrixWorldNeedsUpdate = true;
  camera.updateProjectionMatrix();
  controls.enabled = true;
  setLayerOpacity(false);
  updateCameraButtons();
}

function checkbox(parent, text, color, checked, onChange) {
  const label = document.createElement('label');
  label.className = 'layer';
  const input = document.createElement('input');
  input.type = 'checkbox'; input.checked = checked;
  input.addEventListener('change', () => { onChange(input.checked); inspectPoint(); });
  const swatch = document.createElement('span');
  swatch.className = 'swatch'; swatch.style.backgroundColor = color;
  label.append(input, swatch, document.createTextNode(text));
  parent.append(label);
}

function worldFromCamera(point, r) {
  return new Vector3(
    r[0][0] * point.x + r[0][1] * point.y + r[0][2] * point.z,
    r[1][0] * point.x + r[1][1] * point.y + r[1][2] * point.z,
    r[2][0] * point.x + r[2][1] * point.y + r[2][2] * point.z,
  );
}

function rigLabel(text, pos, color) {
  const canvas = document.createElement('canvas'); canvas.width = 256; canvas.height = 64;
  const ctx = canvas.getContext('2d');
  ctx.font = '600 24px system-ui'; ctx.textAlign = 'center'; ctx.fillStyle = color;
  ctx.fillText(text, 128, 38);
  const sprite = new Sprite(new SpriteMaterial({
    map: new CanvasTexture(canvas), depthTest: false, transparent: true,
  }));
  sprite.position.copy(pos); sprite.position.z += 0.14; sprite.scale.set(0.55, 0.14, 1);
  return sprite;
}

function createRig(rig) {
  const group = new Group();
  const vertices = [];
  const depth = rig.frustum_depth_m || 0.45;
  for (const source of rig.cameras) {
    const [width, height] = source.image_size_px;
    const [[fx, , cx], [, fy, cy]] = source.intrinsics_px;
    const centre = position.fromArray(source.center_m).clone();
    const corners = [[0, 0], [width, 0], [width, height], [0, height]].map(([u, v]) =>
      centre.clone().add(worldFromCamera(new Vector3((u - cx) / fx * depth, (v - cy) / fy * depth, depth), source.camera_to_world_rotation)),
    );
    for (const corner of corners) vertices.push(centre.x, centre.y, centre.z, corner.x, corner.y, corner.z);
    for (let i = 0; i < corners.length; i++) vertices.push(...corners[i].toArray(), ...corners[(i + 1) % corners.length].toArray());
    if (rig.show_labels !== false) group.add(rigLabel(source.id, centre, rig.color));
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(vertices, 3));
  group.add(new LineSegments(geometry, new LineBasicMaterial({ color: rig.color })));
  return group;
}

const viewRig = () => rigs.find(rig => rig.id === viewRigId) ?? rigs[0];

function loadPlayback(candidate) {
  validatePlayback(candidate);
  data = candidate;
  clock = new PlaybackClock(data.times_s, data.sampling_rate_hz);
  clock.speed = Number(el('speed').value);
  clock.loop = el('loop').checked;
  renderedFrame = -1;

  el('error').hidden = true;
  el('empty').hidden = true;
  el('title').textContent = data.title;
  el('summary').textContent = `${data.times_s.length} frames · ${data.sampling_rate_hz} Hz · ${clock.duration.toFixed(2)} s`;
  el('layers').replaceChildren();
  el('camera-buttons').replaceChildren();
  cameraButtons = [];

  layers = data.layers.map((source) => {
    const radius = source.point_radius_m || 0.022;
    const mesh = new InstancedMesh(sphere, new MeshStandardMaterial({ color: source.color, roughness: 0.65 }), source.labels.length);
    mesh.instanceMatrix.setUsage(35048); // DynamicDrawUsage
    mesh.visible = source.visible;
    scene.add(mesh);
    const layer = { source, mesh, radius };
    if (source.edges?.length) {
      layer.lines = new LineSegments(new BufferGeometry(), new LineBasicMaterial({ color: source.color }));
      layer.lines.visible = source.visible;
      scene.add(layer.lines);
    }
    mesh.userData.layer = layer;
    checkbox(el('layers'), source.name, source.color, source.visible, (checked) => {
      mesh.visible = checked;
      if (layer.lines) layer.lines.visible = checked;
    });
    return layer;
  });

  fitBox.makeEmpty();
  for (const layer of layers) {
    for (const frame of layer.source.positions) {
      for (const pt of frame) if (pt) fitBox.expandByPoint(position.fromArray(pt));
    }
  }

  if (data.rigs?.length) {
    el('view-rig').replaceChildren();
    rigs = [];
    for (const source of data.rigs) {
      const group = createRig(source);
      group.visible = source.visible !== false;
      scene.add(group);
      rigs.push({ id: source.id, name: source.name, cameras: source.cameras, group });
      checkbox(el('layers'), source.name, source.color, group.visible, (checked) => { group.visible = checked; });
      el('view-rig').append(new Option(source.name, source.id));
      for (const cam of source.cameras) fitBox.expandByPoint(position.fromArray(cam.center_m));
    }
    viewRigId = rigs[0].id;
    el('view-rig').value = viewRigId;
    el('camera-views').hidden = false;
    el('overlay-toggles').replaceChildren();
    if (data.camera_overlays) {
      checkbox(el('overlay-toggles'), 'Person boxes', '#f9e2af', overlayShown.boxes, (checked) => { overlayShown.boxes = checked; drawTrackOverlay(); });
      checkbox(el('overlay-toggles'), '2D keypoints', '#a6e3a1', overlayShown.points, (checked) => { overlayShown.points = checked; drawTrackOverlay(); });
    }
    rigs[0].cameras.forEach(({ id }) => {
      const button = document.createElement('button');
      button.type = 'button'; button.textContent = id;
      button.setAttribute('aria-pressed', 'false');
      button.addEventListener('click', () => {
        if (activeCamera?.id === id) resetView();
        else enterCameraView(viewRig().cameras.find(cam => cam.id === id));
      });
      el('camera-buttons').append(button);
      cameraButtons.push({ button, id });
    });
  }

  if (data.metrics?.length) {
    el('metrics-table').innerHTML = data.metrics.map(m => `<tr><td>${m.label}</td><td>${m.value}</td></tr>`).join('');
    el('metrics').hidden = false;
  }

  if (fitBox.isEmpty()) fitBox.set(new Vector3(-2, -2, 0), new Vector3(2, 2, 2));
  const size = fitBox.getSize(new Vector3());
  const gridSize = Math.max(8, Math.ceil(Math.max(size.x, size.y) * 1.6));
  grid = new GridHelper(gridSize, gridSize, '#45475a', '#313244');
  grid.rotation.x = Math.PI / 2;
  grid.position.set(Math.round(fitBox.getCenter(position).x), Math.round(position.y), 0);
  scene.add(grid);

  for (const id of ['play', 'previous', 'next', 'scrub', 'speed', 'loop', 'reset']) el(id).disabled = false;
  el('scrub').max = data.times_s.length - 1;
  resetView();
  clock.seek(0, performance.now());
  drawFrame(0);
  clock.play(performance.now());
}

function drawFrame(index) {
  if (index !== renderedFrame) {
    for (const layer of layers) {
      const points = framePoints(layer.source, index);
      points.forEach((pt, i) => {
        position.fromArray(pt || [0, 0, 0]);
        scale.setScalar(pt ? layer.radius : 0);
        matrix.compose(position, rotation, scale);
        layer.mesh.setMatrixAt(i, matrix);
      });
      layer.mesh.instanceMatrix.needsUpdate = true;
      layer.mesh.computeBoundingSphere();
      if (layer.lines) {
        layer.lines.geometry.dispose();
        layer.lines.geometry = new BufferGeometry();
        layer.lines.geometry.setAttribute('position', new Float32BufferAttribute(edgeSegments(layer.source.labels, layer.source.edges, points).flat(2), 3));
      }
    }
    renderedFrame = index;
    drawTrackOverlay();
    el('scrub').value = index;
    el('readout').textContent = `Frame ${data.source_frames[index]} · ${data.times_s[index].toFixed(2)} / ${data.times_s.at(-1).toFixed(2)} s`;
  }
  el('play').textContent = clock.playing ? 'Pause' : 'Play';
}

function inspectPoint() {
  const tooltip = el('tooltip');
  tooltip.hidden = true;
  if (!hovering || !data) return;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(layers.filter(l => l.mesh.visible).map(l => l.mesh));
  const hit = hits.find(h => framePoints(h.object.userData.layer.source, renderedFrame)[h.instanceId] !== null);
  if (!hit) return;
  const layer = hit.object.userData.layer.source;
  const pt = framePoints(layer, renderedFrame)[hit.instanceId];
  tooltip.textContent = `${layer.name} · ${layer.labels[hit.instanceId]}\nX ${pt[0].toFixed(3)}  Y ${pt[1].toFixed(3)}  Z ${pt[2].toFixed(3)} m`;
  tooltip.hidden = false;
  tooltip.style.left = `${Math.max(8, Math.min(pointerPixels[0] + 14, viewport.clientWidth - tooltip.offsetWidth - 8))}px`;
  tooltip.style.top = `${Math.max(8, Math.min(pointerPixels[1] + 14, viewport.clientHeight - tooltip.offsetHeight - 8))}px`;
}

viewport.addEventListener('pointermove', (event) => {
  const rect = viewport.getBoundingClientRect();
  pointerPixels = [event.clientX - rect.left, event.clientY - rect.top];
  const area = cameraRenderArea();
  const within = pointerPixels[0] >= area.x && pointerPixels[0] <= area.x + area.width && pointerPixels[1] >= area.y && pointerPixels[1] <= area.y + area.height;
  pointer.set((pointerPixels[0] - area.x) / area.width * 2 - 1, -(pointerPixels[1] - area.y) / area.height * 2 + 1);
  hovering = event.buttons === 0 && within;
});
viewport.addEventListener('pointerleave', () => { hovering = false; el('tooltip').hidden = true; });
el('view-rig').addEventListener('change', (event) => {
  viewRigId = event.target.value;
  if (activeCamera) {
    const id = activeCamera.id;
    leaveCameraView();
    enterCameraView(viewRig().cameras.find(cam => cam.id === id));
  }
});
el('reset').addEventListener('click', resetView);
el('video-opacity').addEventListener('input', (event) => { el('video-overlay').style.opacity = event.target.value; });
el('video-overlay').style.opacity = el('video-opacity').value;
el('play').addEventListener('click', () => {
  const now = performance.now();
  if (clock.playing) clock.pause(now);
  else { if (!clock.loop && clock.index === data.times_s.length - 1) clock.seek(0, now); clock.play(now); }
});
function seek(index) { const now = performance.now(); clock.pause(now); clock.seek(index, now); drawFrame(clock.index); }
el('scrub').addEventListener('input', (event) => seek(Number(event.target.value)));
el('previous').addEventListener('click', () => seek(clock.index - 1));
el('next').addEventListener('click', () => seek(clock.index + 1));
el('speed').addEventListener('change', (event) => clock.setSpeed(Number(event.target.value), performance.now()));
el('loop').addEventListener('change', (event) => { clock.tick(performance.now()); clock.loop = event.target.checked; });
document.addEventListener('keydown', (event) => {
  if (!clock || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.code === 'Space') { event.preventDefault(); el('play').click(); }
  else if (event.key === 'ArrowLeft') { event.preventDefault(); seek(clock.index - 1); }
  else if (event.key === 'ArrowRight') { event.preventDefault(); seek(clock.index + 1); }
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && clock) { clock.pause(performance.now()); drawFrame(clock.index); }
});

function animate(now) {
  if (!renderer) return;
  requestAnimationFrame(animate);
  if (clock) drawFrame(clock.tick(now));
  const video = el('video-overlay');
  if (activeCamera && !video.hidden) {
    const offset = data.video_offset_s || 0;
    video.playbackRate = clock.speed;
    if (clock.playing) {
      const target = offset + clock.time;
      if (Math.abs(video.currentTime - target) > 0.05) video.currentTime = target;
      if (video.paused) video.play().catch(() => {});
    } else {
      video.pause();
      const target = offset + data.times_s[clock.index];
      if (Math.abs(video.currentTime - target) > 0.002) video.currentTime = target;
    }
  }
  if (!activeCamera) controls.update();
  const area = cameraRenderArea();
  const fullWidth = viewport.clientWidth, fullHeight = viewport.clientHeight;
  if (activeCamera) {
    renderer.setScissorTest(true);
    renderer.setScissor(0, 0, fullWidth, fullHeight);
    const autoClear = renderer.autoClear; renderer.autoClear = false; renderer.clear(); renderer.autoClear = autoClear;
    renderer.setViewport(area.x, area.y, area.width, area.height);
    renderer.setScissor(area.x, area.y, area.width, area.height);
    renderer.render(scene, camera);
    renderer.setScissorTest(false);
  } else {
    renderer.setViewport(0, 0, fullWidth, fullHeight);
    renderer.render(scene, camera);
  }
  inspectPoint();
}

async function init() {
  try {
    const response = await fetch('./playback.json');
    if (!response.ok) throw new Error(`Could not load playback.json (${response.status}).`);
    loadPlayback(await response.json());
  } catch (error) {
    showError(error);
  }
}

if (renderer) {
  requestAnimationFrame(animate);
  init();
}

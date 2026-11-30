const fail = (message) => { throw new Error(message); };
const finite = (value) => typeof value === 'number' && Number.isFinite(value);

export function validatePlayback(data) {
  if (!data || data.schema_version !== 1) fail('Unsupported playback format.');
  if (typeof data.title !== 'string') fail('Missing title.');
  if (!finite(data.sampling_rate_hz) || data.sampling_rate_hz <= 0) fail('Invalid sampling rate.');
  const times = data.times_s;
  if (!Array.isArray(times) || !times.length || times[0] !== 0) fail('Timeline must start at zero.');
  if (times.some((t, i) => !finite(t) || (i && t <= times[i - 1]))) fail('Sample times must be strictly increasing.');
  if (!Array.isArray(data.source_frames) || data.source_frames.length !== times.length) fail('Invalid source frame numbers.');
  if (!Array.isArray(data.layers) || !data.layers.length) fail('No point layers found.');
  const ids = new Set();
  for (const layer of data.layers) {
    if (typeof layer.id !== 'string' || !layer.id || ids.has(layer.id)) fail('Layer IDs must be unique.');
    ids.add(layer.id);
    if (typeof layer.name !== 'string' || typeof layer.visible !== 'boolean' || !/^#[0-9a-f]{6}$/i.test(layer.color)) fail('Invalid layer metadata.');
    if (!Array.isArray(layer.labels) || !layer.labels.length) fail('Layer labels must be nonempty.');
    if (!Array.isArray(layer.positions) || layer.positions.length !== times.length) fail('Layers must share the timeline.');
  }
  if (data.rigs !== undefined) {
    if (!Array.isArray(data.rigs) || !data.rigs.length) fail('Invalid camera rigs.');
    for (const rig of data.rigs) validateRig(rig);
  }
  return data;
}

function validateRig(rig) {
  if (!rig || typeof rig.id !== 'string' || typeof rig.name !== 'string' || !Array.isArray(rig.cameras) || !rig.cameras.length) {
    fail('Invalid camera rig.');
  }
  for (const cam of rig.cameras) {
    if (typeof cam.id !== 'string') fail('Invalid camera ID.');
    if (!Array.isArray(cam.image_size_px) || cam.image_size_px.length !== 2) fail('Invalid image dimensions.');
    if (!Array.isArray(cam.intrinsics_px) || cam.intrinsics_px.length !== 3) fail('Invalid intrinsics.');
    if (!Array.isArray(cam.camera_to_world_rotation) || cam.camera_to_world_rotation.length !== 3) fail('Invalid rotation.');
    if (!Array.isArray(cam.center_m) || cam.center_m.length !== 3) fail('Invalid camera center.');
  }
}

export function frameAtTime(times, time) {
  let lo = 0, hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= time) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo - 1);
}

const lerp = (a, b, t) => a.map((value, i) => value + (b[i] - value) * t);

function neighbours(values, index, gap) {
  let before = index - 1, after = index + 1;
  while (before >= 0 && values[before] === null && index - before <= gap) before--;
  while (after < values.length && values[after] === null && after - index <= gap) after++;
  if (before < 0 || after >= values.length || values[before] === null || values[after] === null || after - before - 1 > gap) return null;
  return [before, after, (index - before) / (after - before)];
}

export function framePoints(layer, index) {
  const gap = layer.interpolate_frames || 0;
  return layer.positions[index].map((point, i) => {
    if (point !== null || !gap) return point;
    const column = layer.positions.map(frame => frame[i]);
    const found = neighbours(column, index, gap);
    return found ? lerp(column[found[0]], column[found[1]], found[2]) : null;
  });
}

export function overlayFrame(overlays, cameraId, index) {
  const frames = overlays?.cameras?.[cameraId];
  if (!frames) return null;
  if (frames[index] !== null) return frames[index];
  const gap = neighbours(frames, index, overlays.interpolate_frames || 0);
  if (!gap) return null;
  const [before, after, t] = gap;
  const later = new Map(frames[after].map(track => [track.id, track]));
  return frames[before].filter(track => later.has(track.id)).map(track => {
    const next = later.get(track.id);
    return {
      id: track.id,
      label: track.label,
      color: track.color,
      box: lerp(track.box, next.box, t),
      points: track.points.map((point, i) => point && next.points[i] ? lerp(point, next.points[i], t) : null),
    };
  });
}

export function edgeSegments(labels, edges, points) {
  return edges
    .map(([a, b]) => [points[labels.indexOf(a)], points[labels.indexOf(b)]])
    .filter(([a, b]) => a !== null && b !== null);
}

export class PlaybackClock {
  constructor(times, rate) {
    this.times = times;
    this.duration = times.at(-1) + 1 / rate;
    this.time = 0;
    this.speed = 1;
    this.loop = true;
    this.playing = false;
    this.lastNow = null;
  }
  get index() { return frameAtTime(this.times, this.time); }
  tick(now) {
    if (this.playing && this.lastNow !== null) {
      this.time += Math.max(0, now - this.lastNow) / 1000 * this.speed;
      if (this.time >= this.duration) {
        if (this.loop) this.time %= this.duration;
        else { this.time = this.times.at(-1); this.playing = false; }
      }
    }
    this.lastNow = now;
    return this.index;
  }
  play(now) { this.lastNow = now; this.playing = true; }
  pause(now) { this.tick(now); this.playing = false; }
  seek(index, now) { this.time = this.times[Math.max(0, Math.min(this.times.length - 1, index))]; this.lastNow = now; }
  setSpeed(speed, now) { this.tick(now); this.speed = speed; }
}

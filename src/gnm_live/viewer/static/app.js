import { post, packets } from './transport.js';
import { drawBounds, verticalFov } from './projection.js';
import { panel, settings, same, gmrMode } from './parameters.js';
import { MeshView, decodeAppearance } from './mesh.js';
import { clearKeys, updateKeys } from './keyframes.js';

const $ = (id) => document.getElementById(id);
const text = (id, value) => {
  if ($(id).textContent !== value) $(id).textContent = value;
};
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let view = null,
  overlay = null,
  overlayOn = false,
  active = null,
  source = 'phone';
let current = null,
  bitmap = null,
  drawPoints = false,
  lastStats = 0;
let drawBoxes = false,
  showFitted = false,
  highlightRegion = null;

function recordNote(message, error = false) {
  $('recNote').hidden = !message;
  $('recNote').classList.toggle('error', error);
  text('recNote', message);
}
function recordingUI(session, info) {
  const on = !!session?.recording;
  $('record').setAttribute('aria-pressed', String(on));
  $('record').disabled = !active || !!session?.busy;
  text('recordText', on ? 'Stop recording' : 'Record');
  if (on && info)
    recordNote('Recording locally · ' + info.path + ' · Input, overlay and frame data');
}
async function record(session, enabled) {
  if (!session || session.busy) return;
  session.busy = true;
  recordingUI(session);
  try {
    const r = await post(
      '/record',
      { token: session.token, enabled },
      { signal: AbortSignal.timeout(8000) },
    );
    const data = await r.json();
    if (!r.ok) throw Error(data.error);
    if (active !== session) return;
    session.recording = enabled;
    const info = data.result;
    if (enabled) session.path = info.path;
    else if (info)
      recordNote(
        info.error ||
          'Saved ' + info.frames + ' frames · Skipped ' + info.dropped + ' frames · ' + info.path,
        !!info.error,
      );
    recordingUI(session, info);
  } catch (e) {
    if (active === session) recordNote(e.message || 'Recording request failed', true);
  } finally {
    session.busy = false;
    if (active === session) recordingUI(session);
  }
}
function recordProgress(f) {
  const info = f.recording;
  if (!active?.recording || !info || info.path !== active.path) return;
  if (info.error) {
    if (!active.busy) record(active, false);
    return;
  }
  text('recordText', 'Stop recording · ' + info.frames + ' frames');
}

function status(state, msg) {
  if ($('status').dataset.state !== state) $('status').dataset.state = state;
  text('statusText', msg);
}

function hint(message = '', error = false) {
  $('hint').hidden = !message;
  $('hint').classList.toggle('error', error);
  text('hint', message);
}

function toggle(group, target) {
  for (const item of $(group).querySelectorAll('button')) {
    item.setAttribute('aria-pressed', item === target);
  }
}

function sourceHint() {
  if (source === 'phone')
    hint(
      'Connect both devices to the same network. Enter the phone IP and port for /video or paste the full MJPEG URL.',
    );
  else if (source === 'video')
    hint('Play the selected local file at its original rate, up to 60 FPS.');
  else hint('Choose a USB camera ID. Close other camera apps before starting.');
}

function controls() {
  const running = !!active;
  document.body.classList.toggle('running', running);
  for (const el of document.querySelectorAll('#sources button, .inputs input, .inputs select')) {
    el.disabled = running;
  }
  $('restart').disabled = !running;
  if (!running) {
    recordingUI(null);
    text('applied', 'Ready');
  }
  $('shutdown').disabled = running;
  $('start').disabled = !view;
  text('action', running ? 'Stop tracking' : 'Start tracking');
  $('filename').hidden = source !== 'video';
  $('address').hidden = source !== 'phone';
  $('device').hidden = source !== 'usb';
}

function paintRGB() {
  const bounds = drawBoxes && !!current?.meta.trackingBox && !!current.meta.cropBox;
  $('boxLegend').hidden = !bounds;
  if (!bitmap) return;
  const canvas = $('raw'),
    width = bitmap.width,
    height = bitmap.height;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d', { alpha: false });
  ctx.setTransform(view.mirrored ? -1 : 1, 0, 0, 1, view.mirrored ? width : 0, 0);
  ctx.drawImage(bitmap, 0, 0);
  if (!current.geometry) return;
  if (overlayOn) {
    ctx.save();
    ctx.globalAlpha = 1 - $('blend').value / 100;
    ctx.drawImage(overlay.canvas, 0, 0);
    ctx.restore();
  }
  const unit = Math.max(1, Math.min(width, height) / 680);
  if (bounds) drawBounds(ctx, current.meta, unit);
  if (!drawPoints && !highlightRegion) return;
  const count = view.landmarks * 2;
  const start = view.vertices * 3 + (showFitted && current.meta.filtered ? count : 0);
  const pts = current.geometry.subarray(start, start + count);
  const valid = (i) => pts[i] !== 0 || pts[i + 1] !== 0;
  if (drawPoints) {
    ctx.beginPath();
    const edges = view.links;
    for (let k = 0; k < edges.length; k += 2) {
      const i = 2 * edges[k],
        j = 2 * edges[k + 1];
      if (!valid(i) || !valid(j)) continue;
      ctx.moveTo(pts[i], pts[i + 1]);
      ctx.lineTo(pts[j], pts[j + 1]);
    }
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.lineWidth = unit * 2.2;
    ctx.strokeStyle = 'rgba(23,12,2,.55)';
    ctx.stroke();
    ctx.lineWidth = unit * 1.15;
    ctx.strokeStyle = '#ff8618';
    ctx.stroke();
    // 108 GLR observations have no published edge, retain those as points too.
    ctx.beginPath();
    for (let i = 0; i < pts.length; i += 2)
      if (valid(i)) {
        ctx.moveTo(pts[i] + unit, pts[i + 1]);
        ctx.arc(pts[i], pts[i + 1], unit, 0, Math.PI * 2);
      }
    ctx.fillStyle = '#ffe18d';
    ctx.fill();
  }
  if (highlightRegion) {
    ctx.beginPath();
    for (const index of highlightRegion.indices) {
      const i = 2 * index;
      if (!valid(i)) continue;
      ctx.moveTo(pts[i] + 2.7 * unit, pts[i + 1]);
      ctx.arc(pts[i], pts[i + 1], 2.7 * unit, 0, Math.PI * 2);
    }
    ctx.lineWidth = 1.4 * unit;
    ctx.strokeStyle = '#092c35';
    ctx.stroke();
    ctx.fillStyle = '#65ffdf';
    ctx.fill();
  }
}

// The fitted pinhole has a centered principal point. Use the full, oriented
// input frame, independent of both the network crop and the 3D viewer zoom.
function showHeadPosition(metres) {
  const valid = metres?.length === 3 && metres.every(Number.isFinite);
  $('headPosition').hidden = !valid;
  if (!valid) return;
  for (const [index, id] of ['headX', 'headY', 'headZ'].entries()) {
    const cm = Math.round(metres[index] * 1000) / 10;
    text(id, cm.toFixed(1));
  }
}

function display(packet, image) {
  if (bitmap) bitmap.close();
  bitmap = image;
  current = packet;
  const f = packet.meta;
  recordProgress(f);
  if (same(f.settings, f.mode)) {
    const score = f.confidence == null ? '' : ' · GLR confidence ' + f.confidence.toFixed(3);
    text('applied', 'Applied' + score);
  }
  const pos = packet.geometry?.subarray(0, view.vertices * 3);
  view.set(f, pos);
  if (overlayOn) overlay.set(f, pos, view.gl ? view.normals : null);
  paintRGB();
  $('empty').hidden = true;
  $('meshHint').hidden = !!pos;
  if (!pos) text('meshHint', 'Move your face into view');
  $('help').hidden = !pos;
  const input =
    source === 'usb' ? 'USB ' + $('device').value : source === 'video' ? 'Video' : 'Phone MJPEG';
  text(
    'sourceLabel',
    f.captureFps > 0 ? input + ' · Capture ' + f.captureFps.toFixed(1) + ' FPS' : input,
  );
  showHeadPosition(pos ? f.headPositionM : null);
  text('dims', f.width + ' × ' + f.height);
  text('fovy', pos ? verticalFov(f.height, f.intrinsics?.[1]) : '—');
  $('number').hidden = false;
  text('number', '#' + String(f.number).padStart(4, '0'));
  status(pos ? 'active' : 'busy', pos ? 'Tracking' : 'Searching for a face');
  const now = performance.now();
  if (pos && f.fitIndex > 1 && now - lastStats < 150) return;
  lastStats = now;
  text('fps', f.fps > 0 ? f.fps.toFixed(1) : '—');
  text('time', f.ms.toFixed(1));
  text('age', f.latency.toFixed(1));
  text('err', pos ? f.error.toFixed(2) : '—');
  text('identity', pos ? String(f.version) : '—');
  text('pool', pos ? 'Pool ' + f.keyframes.length + '/' + f.capacity : '');
  text('drops', String(f.skipped));
}

function clear() {
  if (bitmap) bitmap.close();
  bitmap = current = null;
  clearKeys();
  $('boxLegend').hidden = true;
  $('raw').width = 1;
  overlay?.set(null, null);
  view.set(null, null);
  showHeadPosition(null);
  for (const id of ['time', 'fps', 'age', 'err', 'fovy', 'identity', 'drops']) text(id, '—');
  text('pool', '');
  text('sourceLabel', 'Waiting for input');
  text('dims', '');
  $('number').hidden = $('help').hidden = true;
  $('meshHint').hidden = false;
  text('meshHint', 'Waiting for a face');
  $('empty').hidden = false;
  text('empty', 'Waiting for video');
}

async function live() {
  if (!view || active) return;
  if (source === 'phone' && !$('address').value.trim()) {
    $('address').focus();
    hint('Enter IP:port or a full MJPEG URL.', true);
    return;
  }
  const session = { token: crypto.randomUUID(), controller: new AbortController() };
  active = session;
  lastStats = 0;
  controls();
  clear();
  hint();
  text('empty', 'Connecting…');
  status('busy', 'Connecting');
  text('applied', 'Applying…');
  try {
    const response = await post(
      '/live',
      {
        token: session.token,
        source,
        mode: gmrMode(),
        settings,
        usb: +$('device').value,
        address: source === 'phone' ? $('address').value.trim() : '',
        rotation: +$('rotation').value,
      },
      { signal: session.controller.signal },
    );
    if (!response.ok) throw Error((await response.json()).error || 'Unable to start tracking');
    if (active === session) recordingUI(session);
    // Drop stale display work on slow browsers without slowing the GN thread.
    let pending = null,
      decoding = false,
      renderError = null;
    async function renderLatest() {
      decoding = true;
      try {
        while (pending && active === session) {
          const next = pending;
          pending = null;
          const image = await createImageBitmap(next.jpeg);
          if (active === session) display(next, image);
          else image.close();
        }
      } catch (e) {
        renderError = e;
      } finally {
        decoding = false;
      }
    }
    let rendering,
      ended = false;
    for await (const part of packets(response)) {
      if (session !== active) return;
      if (renderError) throw renderError;
      if (part.meta.kind === 'heartbeat') continue;
      if (part.meta.kind === 'end') {
        ended = true;
        if (part.meta.error) throw Error(part.meta.error);
        break;
      }
      updateKeys(part);
      pending = part;
      if (!decoding) rendering = renderLatest();
    }
    await rendering;
    if (active !== session) return;
    if (renderError) throw renderError;
    if (!ended) throw Error('Preview disconnected');
    status('idle', 'Stopped');
  } catch (e) {
    if (session !== active) return;
    clear();
    text('empty', 'No input');
    status('error', 'Disconnected');
    hint(e.message, true);
  } finally {
    if (active === session) {
      if (session.recording) recordNote('Recording ended · ' + session.path);
      active = null;
      session.controller.abort();
      controls();
    }
  }
}

async function stop() {
  if (!active) return;
  const session = active;
  $('start').disabled = true;
  while (session.busy && active === session) await wait(25);
  if (session.recording && active === session) await record(session, false);
  if (active !== session) return;
  active = null;
  session.controller.abort();
  status('busy', 'Stopping');
  try {
    await post('/stop', { token: session.token }, { signal: AbortSignal.timeout(1800) });
  } catch {}
  controls();
  status('idle', 'Stopped');
  if (current) text('sourceLabel', 'Stopped · Last frame');
  else text('empty', 'Waiting for input');
  sourceHint();
}

async function boot() {
  for (let i = 0; i < 16; i++) $('device').add(new Option('Camera ' + i, i));
  for (const el of $('sources').children)
    el.onclick = () => {
      source = el.dataset.source;
      toggle('sources', el);
      controls();
      sourceHint();
      if (source === 'phone') $('address').focus();
    };
  $('shutdown').onclick = async () => {
    if (active || !confirm('Stop the local server and free GPU memory? Run gnm-live to restart.'))
      return;
    try {
      const response = await post('/shutdown', { token: crypto.randomUUID() });
      if (!response.ok) throw Error((await response.json()).error);
      if (view) clear();
      status('idle', 'Server stopped');
      text('empty', 'Server stopped');
      hint('Restart gnm-live and refresh this page.');
      for (const el of document.querySelectorAll('input,button,select')) el.disabled = true;
    } catch (e) {
      hint(e.message, true);
    }
  };
  $('start').onclick = () => (active ? stop() : live());
  $('address').onkeydown = (e) => {
    if (e.key === 'Enter' && !active) live();
  };
  $('restart').onclick = async () => {
    if (!active) return;
    status('busy', 'Recalibrating');
    try {
      await post('/reset', { token: active.token });
    } catch {
      hint('Could not request calibration', true);
    }
  };
  window.addEventListener('pagehide', () => {
    if (active) {
      post('/stop', { token: active.token }, { keepalive: true }).catch(() => {});
      active.controller.abort();
    }
  });
  while (true) {
    const info = await (await fetch('/health')).json();
    if (info.error) throw Error(info.error);
    if (info.ready) break;
    await wait(450);
  }
  const [topology, material, options] = await Promise.all([
    fetch('/topology').then((r) => r.arrayBuffer()),
    fetch('/appearance').then((r) => r.arrayBuffer()),
    fetch('/controls').then((r) => r.json()),
  ]);
  const appearance = await decodeAppearance(material, topology);
  view = new MeshView($('mesh'), topology, appearance);
  if (options.video) {
    $('videoSource').hidden = false;
    text('filename', options.video);
    $('videoSource').click();
  }
  panel(options.controls, options.regions, {
    $,
    text,
    view,
    toggle,
    getSession: () => active,
    onHighlight: (group) => {
      highlightRegion = group;
      paintRGB();
    },
    onSource: (fitted) => {
      showFitted = fitted;
      if (!drawPoints) $('dots').click();
      else paintRGB();
    },
  });
  $('record').onclick = () => record(active, !active?.recording);
  $('home').onclick = () => view.reset();
  $('blend').oninput = paintRGB;
  if (!view.gl) {
    $('wire').disabled = true;
    text('modelInfo', 'WebGL2 unavailable · Showing projected vertices');
  }
  for (const [id, action] of Object.entries({
    overlay: (on) => {
      overlayOn = on;
      $('blendControl').hidden = !on;
      if (on) {
        overlay ??= new MeshView(document.createElement('canvas'), topology, appearance, true);
        overlay.set(view.frame, view.positions, view.gl ? view.normals : null);
      }
      paintRGB();
    },
    boxes: (on) => {
      drawBoxes = on;
      paintRGB();
    },
    dots: (on) => {
      drawPoints = on;
      paintRGB();
    },
    mirrorView: (on) => {
      view.mirrored = on;
      $('keyList').classList.toggle('mirror', on);
      paintRGB();
      view.draw();
    },
    wire: (on) => {
      view.wire = on;
      view.draw();
    },
  })) {
    $(id).onclick = () => {
      const on = $(id).getAttribute('aria-pressed') !== 'true';
      $(id).setAttribute('aria-pressed', String(on));
      action(on);
    };
  }
  clear();
  sourceHint();
  status('idle', 'Ready');
  controls();
}
boot().catch((e) => {
  status('error', 'Startup failed');
  hint(e.message, true);
});

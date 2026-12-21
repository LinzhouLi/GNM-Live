// Keep JPEGs only for this calibration's admitted poses. Retaining a whole
// preview packet here would also keep its full 3D vertex buffer alive.
const $ = (id) => document.getElementById(id);
const list = $('keyList'),
  dialog = $('keyPreview');
const keys = new Map();
let segment = null,
  selected = null,
  previewUrl = null;

function releasePreview() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $('keyImage').removeAttribute('src');
  selected?.button.removeAttribute('aria-current');
  selected = null;
}

export function clearKeys() {
  if (dialog.open) dialog.close();
  releasePreview();
  list.replaceChildren();
  keys.clear();
  segment = null;
  $('gallery').hidden = true;
}

function caption() {
  const entry = selected;
  const index = Array.from(keys.values()).indexOf(entry);
  $('keyHeading').textContent = 'Keyframe · ' + (index + 1) + ' / ' + keys.size;
  $('keyCaption').textContent =
    'Capture #' +
    entry.number +
    ' · Fit #' +
    entry.fitIndex +
    ' · ' +
    entry.error.toFixed(2) +
    ' px';
  $('prevKey').disabled = index <= 0;
  $('nextKey').disabled = index >= keys.size - 1;
}

function openKey(entry) {
  if (!entry) return;
  releasePreview();
  selected = entry;
  entry.button.setAttribute('aria-current', 'true');
  previewUrl = URL.createObjectURL(entry.jpeg);
  $('keyImage').src = previewUrl;
  caption();
  if (!dialog.open) dialog.showModal();
}

function move(offset) {
  const items = Array.from(keys.values());
  openKey(items[items.indexOf(selected) + offset]);
}
$('prevKey').onclick = () => move(-1);
$('nextKey').onclick = () => move(1);
$('closeKey').onclick = () => dialog.close();
dialog.onclose = () => {
  if (!dialog.open) releasePreview();
};
dialog.onkeydown = (e) => {
  if (e.key === 'ArrowLeft') move(-1);
  if (e.key === 'ArrowRight') move(1);
};
dialog.onclick = (e) => {
  if (e.target === dialog) dialog.close();
};
$('expandKeys').onclick = () => {
  list.hidden = !list.hidden;
  $('expandKeys').setAttribute('aria-expanded', String(!list.hidden));
};

async function thumbnail(entry, canvas, box) {
  const image = await createImageBitmap(entry.jpeg);
  try {
    if (!canvas.isConnected) return;
    const [x0, y0, x1, y1] = box;
    const side = Math.max(x1 - x0, y1 - y0, 1) * 1.22;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(
      image,
      (x0 + x1 - side) / 2,
      (y0 + y1 - side) / 2,
      side,
      side,
      0,
      0,
      canvas.width,
      canvas.height,
    );
  } finally {
    image.close();
  }
}

// Called on receipt, before the viewer coalesces frames for rendering.
export function updateKeys({ meta: f, jpeg }) {
  if (f.state !== 'tracking') {
    if (segment !== null) clearKeys();
    return;
  }
  if (segment !== f.segment) {
    clearKeys();
    segment = f.segment;
    $('gallery').hidden = false;
    $('keyCount').textContent = '0 / ' + f.capacity;
  }
  // The live pose pool only grows. Also honor removals if the policy changes.
  if (!f.keyframe && keys.size === f.keyframes.length) return;
  for (const [id, entry] of keys) {
    if (f.keyframes.includes(id)) continue;
    if (selected === entry) dialog.close();
    entry.button.remove();
    keys.delete(id);
  }
  if (f.keyframe && f.keyframes.includes(f.fitIndex) && !keys.has(f.fitIndex)) {
    const button = document.createElement('button');
    const canvas = document.createElement('canvas'),
      label = document.createElement('span');
    canvas.width = canvas.height = 224;
    label.textContent = '#' + f.number;
    button.title =
      'Capture frame #' + f.number + ' · Fit frame #' + f.fitIndex + ' · Inspect input';
    button.setAttribute('aria-label', button.title);
    button.append(canvas, label);
    const entry = { button, jpeg, number: f.number, fitIndex: f.fitIndex, error: f.error };
    button.onclick = () => openKey(entry);
    keys.set(f.fitIndex, entry);
    list.append(button);
    thumbnail(entry, canvas, f.trackingBox).catch(() => {
      label.textContent = 'View #' + f.number;
    });
    list.scrollLeft = list.scrollWidth;
  }
  $('keyCount').textContent = keys.size + ' / ' + f.capacity;
  if (dialog.open) caption();
}

import { post } from './transport.js';
// The backend owns defaults and limits. Never show an edit as applied until
// a frame comes back with the matching GPU settings.
const groups = [
  ['Tracking', [['confidence', 'Min. confidence', 0.01]]],
  [
    'Temporal constraints',
    [
      ['orientation', 'Head and neck', 0.1],
      ['eye_orientation', 'Eye rotation', 0.01],
      ['translation', 'Translation limit', 100],
      ['velocity', 'Vertex velocity', 1000],
      ['acceleration', 'Vertex acceleration', 1000],
    ],
  ],
  [
    'Expression and pose',
    [
      ['expression', 'Expression prior', 0.005],
      ['pose', 'Local head rotation', 0.01],
    ],
  ],
  [
    'Calibration and keyframes',
    [
      ['identity', 'Identity prior', 0.05],
      ['joint_expression', 'Joint expression prior', 0.05],
    ],
  ],
  [
    'Contact and collision',
    [
      ['lips', 'Lip contact', 0.0001],
      ['eye_contact', 'Eyelid contact', 1000],
      ['eye_collision', 'Eye collision', 1000],
      ['teeth', 'Teeth', 1000000],
      ['tongue', 'Tongue and cheeks', 1000],
      ['inner', 'Inner mouth', 1000],
    ],
  ],
];
export const settings = {};
const bindings = new Map();

export function gmrMode() {
  return document.getElementById('gmrEvery').checked ? 'every' : 'first';
}

export function same(values, mode) {
  return (
    mode === gmrMode() && values && Object.keys(settings).every((k) => settings[k] === values[k])
  );
}
export function panel(
  controls,
  regions,
  { $, text, view, toggle, getSession, onHighlight, onSource },
) {
  let highlightRegion;
  function changed() {
    const session = getSession();
    text('applied', session ? 'Applying…' : 'Ready');
    if (!session) return;
    // Send the latest value regularly while dragging, including the final edit.
    if (session.pendingSettings) return;
    session.pendingSettings = true;
    setTimeout(() => {
      session.pendingSettings = false;
      if (getSession() !== session) return;
      const snapshot = { ...settings },
        mode = gmrMode();
      // Serialize writes so a slow earlier response cannot revert a newer edit.
      session.writes = (session.writes || Promise.resolve()).then(async () => {
        if (session !== getSession() || !same(snapshot, mode)) return;
        try {
          const r = await post('/settings', { token: session.token, mode, ...snapshot });
          if (!r.ok) throw Error((await r.json()).error);
        } catch (e) {
          if (getSession() === session) text('applied', e.message || 'Update failed');
        }
      });
    }, 40);
  }

  const regionMap = new Map(regions.map((r) => [r.key, r]));
  const indices = regions.flatMap((r) => r.indices);
  if (
    indices.length !== view.landmarks ||
    new Set(indices).size !== view.landmarks ||
    indices.some((i) => i < 0 || i >= view.landmarks)
  )
    throw Error('Smoothing groups and GLR topology do not match');
  const highlight = (region) => {
    highlightRegion = region;
    onHighlight(region);
  };
  for (const el of $('pointSource').children)
    el.onclick = () => {
      toggle('pointSource', el);
      onSource(el === $('pointSource').lastElementChild);
    };
  $('zeroFilters').onclick = () => {
    for (const { key } of regions) bindings.get(key)(0);
    changed();
  };
  const open = (on) => {
    $('panel').hidden = !on;
    if (!on) highlight(null);
    $('tune').setAttribute('aria-expanded', String(on));
  };
  $('tune').disabled = false;
  $('tune').onclick = () => open($('panel').hidden);
  $('closePanel').onclick = () => open(false);
  $('gmrEvery').onchange = changed;
  $('lockHead').onchange = (e) => {
    view.lockHead = e.target.checked;
    view.draw();
  };
  const filterRows = regions.map((r) => [r.key, r.label, 0.01]);
  for (const [group, rows] of [...groups, [null, filterRows]]) {
    const section = group ? document.createElement('section') : $('regionRows');
    if (group) {
      const title = document.createElement('h3');
      title.textContent = group;
      section.append(title);
      $('parameters').append(section);
    }
    for (const [key, name, step] of rows) {
      const row = document.createElement('div');
      row.className = 'param';
      const label = document.createElement('label');
      label.textContent = name;
      if (key === 'confidence')
        row.title =
          'Minimum fraction of in-frame landmarks with uncertainty under 2% of the GLR crop.';
      if (key === 'identity' || key === 'joint_expression')
        row.title = 'Used at calibration and during joint keyframe updates.';
      label.htmlFor = 'value-' + key;
      const region = regionMap.get(key);
      if (region) {
        const badge = document.createElement('small');
        badge.textContent = region.indices.length;
        label.append(badge);
        row.title = name + ' · ' + region.indices.length + ' landmarks';
        row.onpointerenter = row.onfocusin = () => highlight(region);
        row.onpointerleave = row.onfocusout = () => {
          if (highlightRegion === region) highlight(null);
        };
      }
      const slider = document.createElement('input'),
        num = document.createElement('input');
      num.type = 'number';
      num.id = label.htmlFor;
      slider.type = 'range';
      for (const el of [num, slider]) {
        el.min = 0;
        el.max = controls[key][1];
        el.step = el === slider ? step : 'any';
        el.setAttribute('aria-label', name + (el === slider ? ' slider' : ' value'));
      }
      const write = (value) => {
        settings[key] = +value;
        slider.value = num.value = value;
      };
      bindings.set(key, write);
      slider.oninput = () => {
        write(slider.value);
        changed();
      };
      num.onchange = () => {
        if (!num.value || !num.validity.valid) {
          write(settings[key]);
          return;
        }
        write(num.value);
        changed();
      };
      row.append(label, slider, num);
      section.append(row);
    }
  }
  $('defaults').onclick = () => {
    for (const [key, set] of bindings) set(controls[key][0]);
    $('gmrEvery').checked = true;
    view.lockHead = $('lockHead').checked = true;
    view.draw();
    changed();
  };
  $('defaults').click();
}

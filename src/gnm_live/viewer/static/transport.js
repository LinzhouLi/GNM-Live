// Frame packets can span HTTP chunks. Keep only the unfinished tail.
const decoder = new TextDecoder();
export function post(path, data, extra = {}) {
  return fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
    ...extra,
  });
}

// HTTP chunks can split any field or contain several frames. Buffer at most
// one incomplete packet, with a hard length limit before allocating storage.
export async function* packets(response) {
  const reader = response.body.getReader();
  let buffer = new Uint8Array(1024 * 1024),
    used = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (used + value.length > 16 * 1024 * 1024) throw Error('Preview packet too large');
      if (used + value.length > buffer.length) {
        const next = new Uint8Array(Math.max(buffer.length * 2, used + value.length));
        next.set(buffer.subarray(0, used));
        buffer = next;
      }
      buffer.set(value, used);
      used += value.length;
      while (used >= 12) {
        const header = new DataView(buffer.buffer);
        const j = header.getUint32(0, true),
          g = header.getUint32(4, true),
          im = header.getUint32(8, true);
        const size = 12 + j + g + im;
        if (size > 16 * 1024 * 1024 || j % 4 || g % 4) throw Error('Invalid preview packet');
        if (used < size) break;
        const meta = JSON.parse(decoder.decode(buffer.subarray(12, 12 + j)));
        const geometry = g ? new Float32Array(buffer.slice(12 + j, 12 + j + g).buffer) : null;
        const jpeg = im
          ? new Blob([buffer.subarray(12 + j + g, size)], { type: 'image/jpeg' })
          : null;
        buffer.copyWithin(0, size, used);
        used -= size;
        yield { meta, geometry, jpeg };
      }
    }
    if (used) throw Error('Preview interrupted');
  } finally {
    reader.releaseLock();
  }
}

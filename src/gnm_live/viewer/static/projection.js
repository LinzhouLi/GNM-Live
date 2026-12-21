export function drawBounds(ctx, f, unit) {
  ctx.save();
  for (const [box, color] of [
    [f.cropBox, '#ff76bd'],
    [f.trackingBox, '#66e1ca'],
  ]) {
    const [x, y, x1, y1] = box;
    ctx.lineCap = 'butt';
    ctx.lineWidth = 3.8 * unit;
    ctx.strokeStyle = 'rgba(3,11,22,.62)';
    ctx.strokeRect(x, y, x1 - x, y1 - y);
    ctx.lineWidth = 2 * unit;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, x1 - x, y1 - y);
  }
  ctx.restore();
}

export function verticalFov(height, fy) {
  if (!Number.isFinite(fy) || fy <= 0 || !Number.isFinite(height) || height <= 0) return '—';
  const degrees = (2 * Math.atan(height / (2 * fy)) * 180) / Math.PI;
  return degrees.toFixed(2) + '°';
}

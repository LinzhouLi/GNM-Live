// Vertices use GNM camera coordinates (metres, +y down, +z away).
// Model view has its own perspective camera. Only overlay uses the fitted intrinsics.
const MODEL_FOV_Y_DEGREES = 45;
const MODEL_SPAN_METRES = 0.46; // Visible span at the pivot along the shorter viewport side.
const MIN_ORBIT_METRES = 0.22; // Keep the camera outside the head and shoulders at high zoom.
const MODEL_FOCAL_PER_HEIGHT = 0.5 / Math.tan((MODEL_FOV_Y_DEGREES * Math.PI) / 360);

const VS = `#version 300 es
layout(location=0) in vec3 point;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 componentColor;
layout(location=3) in vec2 cornerUV;
out vec2 uv;
uniform vec4 spin;  // cos/sin of yaw and pitch
uniform vec3 center;
uniform float modelDistance;
uniform vec4 K;
uniform vec2 frame;
uniform bool overlay;
uniform float mirror;
out vec3 N;
out vec3 baseColor;
out vec3 eyePosition;

vec3 rotate(vec3 p){
  vec3 a = vec3(spin.x*p.x + spin.y*p.z, p.y, -spin.y*p.x + spin.x*p.z);
  return vec3(a.x, spin.z*a.y - spin.w*a.z, spin.w*a.y + spin.z*a.z);
}
void main(){
  vec3 p = point;
  N = normal;
  if(!overlay){
    p = rotate(point-center);
    p.z += modelDistance;
    N = rotate(normal);
  }
  uv=cornerUV;
  baseColor=componentColor;
  eyePosition=p;
  vec2 projected = K.xy * p.xy + K.zw * p.z;
  vec2 ndc = projected * 2.0/frame - p.z;
  gl_Position = vec4(mirror*ndc.x, -ndc.y, 1.002*p.z-0.02, p.z);
}`;
const FS = `#version 300 es
precision highp float;
in vec3 N;
in vec3 baseColor;
in vec3 eyePosition;
in vec2 uv;
uniform sampler2D edgeflow;
uniform bool wires;
out vec4 color;
void main(){
  if(wires){color=vec4(.018,.067,.115,.47);return;}
  // GNM PyRender: fixed camera-space light, wrapped diffuse and a rough dielectric.
  // Change PyRender's OpenGL (+Y up, +Z towards camera) to GNM camera axes.
  vec3 v=normalize(-eyePosition);
  vec3 n=normalize(N);
  vec3 l=normalize(vec3(1.,-1.,-1.));
  float nl=clamp((dot(n,v)<0. ? -dot(n,l) : dot(n,l)) / 1.8 + 0.8/1.8,0.,1.);
  float nv=clamp(abs(dot(n,v)),.001,1.);
  float vh=clamp(dot(v,normalize(l+v)),0.,1.);
  float f=.04+.96*pow(1.-vh,5.);
  float visibility=4.*nl*nv/((1.+nl)*(1.+nv));
  float spec=f*visibility/(4.*nl*nv+.001);
  float texel=texture(edgeflow, vec2(uv.x,1.-uv.y)).r;
  float albedo=uv.x < 0. ? 1. : .5 + .5*texel;
  // GNMMeshRenderer returns linear RGB after undoing PyRender's gamma.
  vec3 shaded=baseColor*((1.-f)*.96*albedo+spec)*(3.34/3.14159265)*nl;
  color=vec4(clamp(shaded,0.,1.),1.);
}`;

function program(gl) {
  const p = gl.createProgram();
  for (const [type, source] of [
    [gl.VERTEX_SHADER, VS],
    [gl.FRAGMENT_SHADER, FS],
  ]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(p, shader);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  gl.useProgram(p);
  return p;
}

function edges(triangles) {
  const seen = new Set(),
    lines = [];
  for (let i = 0; i < triangles.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const a = triangles[i + k],
        b = triangles[i + ((k + 1) % 3)];
      const key = Math.min(a, b) * 65536 + Math.max(a, b);
      if (!seen.has(key)) {
        seen.add(key);
        lines.push(a, b);
      }
    }
  }
  return new Uint16Array(lines);
}

function normals(p, triangles, out) {
  out.fill(0);
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i] * 3,
      b = triangles[i + 1] * 3,
      c = triangles[i + 2] * 3;
    const ax = p[b] - p[a],
      ay = p[b + 1] - p[a + 1],
      az = p[b + 2] - p[a + 2];
    const bx = p[c] - p[a],
      by = p[c + 1] - p[a + 1],
      bz = p[c + 2] - p[a + 2];
    const x = ay * bz - az * by,
      y = az * bx - ax * bz,
      z = ax * by - ay * bx;
    out[a] += x;
    out[a + 1] += y;
    out[a + 2] += z;
    out[b] += x;
    out[b + 1] += y;
    out[b + 2] += z;
    out[c] += x;
    out[c + 1] += y;
    out[c + 2] += z;
  }
  // GNM averages by triangle area before normalizing each welded vertex.
  for (let i = 0; i < out.length; i += 3) {
    const k = 1 / (Math.sqrt(out[i] ** 2 + out[i + 1] ** 2 + out[i + 2] ** 2) || 1);
    out[i] *= k;
    out[i + 1] *= k;
    out[i + 2] *= k;
  }
}

function bounds(p) {
  let x0 = Infinity,
    y0 = Infinity,
    z0 = Infinity,
    x1 = -Infinity,
    y1 = -Infinity,
    z1 = -Infinity;
  for (let i = 0; i < p.length; i += 3) {
    x0 = Math.min(x0, p[i]);
    x1 = Math.max(x1, p[i]);
    y0 = Math.min(y0, p[i + 1]);
    y1 = Math.max(y1, p[i + 1]);
    z0 = Math.min(z0, p[i + 2]);
    z1 = Math.max(z1, p[i + 2]);
  }
  return [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2];
}

// The server sends corner attributes once. Per-frame geometry stays welded.
export async function decodeAppearance(buffer, topology) {
  const [count, size] = new Uint32Array(buffer, 0, 2);
  const links = new Uint16Array(buffer, 8, count * 2);
  const uv = new Float32Array(buffer, 8 + links.byteLength, size * 2);
  const indices = new Uint16Array(
    buffer,
    uv.byteOffset + uv.byteLength,
    (topology.byteLength - 8) / 2,
  );
  const source = new Uint16Array(buffer, indices.byteOffset + indices.byteLength, size);
  const colors = new Uint8Array(buffer, source.byteOffset + source.byteLength, size * 3);
  const png = new Uint8Array(buffer, colors.byteOffset + colors.byteLength);
  const texture = await createImageBitmap(new Blob([png], { type: 'image/png' }), {
    colorSpaceConversion: 'none',
  });
  return { links, uv, indices, source, colors, texture };
}

export class MeshView {
  constructor(canvas, topology, appearance, overlay = false) {
    this.canvas = canvas;
    const [vertices, landmarks] = new Uint32Array(topology, 0, 2);
    this.vertices = vertices;
    this.landmarks = landmarks;
    this.triangles = new Uint16Array(topology, 8);
    this.appearance = appearance;
    this.links = appearance.links;
    this.lines = edges(appearance.indices);
    this.upload = new Float32Array(appearance.source.length * 3);
    this.lockHead = true;
    this.normals = new Float32Array(vertices * 3);
    this.overlay = overlay;
    this.mirrored = false;
    this.wire = false;
    this.frame = null;
    this.gl = canvas.getContext('webgl2', {
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    if (this.gl) this.initialize();
    else this.flat = canvas.getContext('2d');
    this.reset();
    this.controls();
    if (!overlay) new ResizeObserver(() => this.draw()).observe(canvas);
  }

  initialize() {
    const gl = this.gl;
    const p = program(gl);
    this.u = {};
    for (const name of [
      'center',
      'modelDistance',
      'mirror',
      'K',
      'frame',
      'overlay',
      'spin',
      'wires',
    ]) {
      this.u[name] = gl.getUniformLocation(p, name);
    }
    this.attributes = [0, 1].map((i) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 0, 0);
      return buffer;
    });
    const colors = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colors);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bufferData(gl.ARRAY_BUFFER, this.appearance.colors, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);
    gl.bufferData(gl.ARRAY_BUFFER, this.appearance.uv, gl.STATIC_DRAW);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, this.appearance.texture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    this.indices = [this.appearance.indices, this.lines].map((arr) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      return buffer;
    });
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  set(frame, positions, sharedNormals = null) {
    this.frame = frame;
    this.positions = positions;
    if (positions) {
      // Keep the model centered on the articulated head. The fixed offset comes
      // from the neutral template bounds and never follows neck/shoulder extrema.
      const h = frame.headPositionM;
      this.center = h ? [h[0], h[1] - 0.027, h[2] - 0.01] : bounds(positions);
      if (this.gl) {
        if (!sharedNormals) normals(positions, this.triangles, this.normals);
        const gl = this.gl;
        this.attributes.forEach((buffer, i) => {
          gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
          const data = i ? sharedNormals || this.normals : positions;
          const { source } = this.appearance;
          for (let j = 0; j < source.length; j++) {
            const k = 3 * source[j];
            this.upload[3 * j] = data[k];
            this.upload[3 * j + 1] = data[k + 1];
            this.upload[3 * j + 2] = data[k + 2];
          }
          gl.bufferData(gl.ARRAY_BUFFER, this.upload, gl.DYNAMIC_DRAW);
        });
      }
    }
    this.draw();
  }

  draw() {
    const el = this.canvas,
      gl = this.gl;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = this.overlay ? this.frame?.width : Math.round(el.clientWidth * dpr);
    const h = this.overlay ? this.frame?.height : Math.round(el.clientHeight * dpr);
    if (!w || !h) return;
    if (el.width !== w || el.height !== h) {
      el.width = w;
      el.height = h;
    }
    if (!gl) {
      this.drawFallback(w, h);
      return;
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.positions) return;
    const u = this.u,
      f = this.frame;
    const ratio = Math.min(w / f.width, h / f.height);
    const vw = this.overlay ? Math.round(f.width * ratio) : w;
    const vh = this.overlay ? Math.round(f.height * ratio) : h;
    gl.viewport(Math.round((w - vw) / 2), Math.round((h - vh) / 2), vw, vh);
    gl.uniform1f(u.mirror, this.mirrored ? -1 : 1);
    gl.uniform1i(u.overlay, this.overlay);
    if (this.overlay) {
      gl.uniform4fv(u.K, f.intrinsics);
      gl.uniform2f(u.frame, f.width, f.height);
    } else {
      // Dolly towards the pivot without changing the vertical field of view.
      const focal = h * MODEL_FOCAL_PER_HEIGHT;
      const fitDistance = (MODEL_SPAN_METRES * focal) / Math.min(w, h);
      const distance = MIN_ORBIT_METRES + (fitDistance - MIN_ORBIT_METRES) / this.zoom;
      gl.uniform1f(u.modelDistance, distance);
      gl.uniform4f(u.K, focal, focal, w / 2, h * 0.486); // Leave space for the control hint.
      gl.uniform2f(u.frame, w, h);
      gl.uniform3fv(u.center, this.lockHead ? this.center : bounds(this.positions));
      gl.uniform4f(
        u.spin,
        Math.cos(this.yaw),
        Math.sin(this.yaw),
        Math.cos(this.pitch),
        Math.sin(this.pitch),
      );
    }
    gl.uniform1i(u.wires, false);
    gl.frontFace(this.mirrored ? gl.CW : gl.CCW);
    gl.enable(gl.CULL_FACE);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indices[0]);
    gl.drawElements(gl.TRIANGLES, this.triangles.length, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (this.wire) {
      gl.uniform1i(u.wires, true);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indices[1]);
      gl.drawElements(gl.LINES, this.lines.length, gl.UNSIGNED_SHORT, 0);
    }
  }

  // On machines without WebGL2 keep a calibrated projection available.
  drawFallback(w, h) {
    const ctx = this.flat,
      p = this.positions;
    ctx.clearRect(0, 0, w, h);
    if (!p) return;
    const {
      intrinsics: [fx, fy, cx, cy],
      width,
      height,
    } = this.frame;
    const s = Math.min(w / width, h / height);
    ctx.fillStyle = '#92e5ff';
    for (let i = 0; i < p.length; i += 3) {
      const x = (fx * p[i]) / p[i + 2] + cx - width / 2,
        y = (fy * p[i + 1]) / p[i + 2] + cy - height / 2;
      ctx.fillRect(w / 2 + (this.mirrored ? -x : x) * s, h / 2 + y * s, 1.4, 1.4);
    }
  }

  reset() {
    this.yaw = this.pitch = 0;
    this.zoom = 1;
    this.draw();
  }

  controls() {
    const el = this.canvas;
    const limit = (v, a, b) => Math.max(a, Math.min(b, v));
    el.onpointerdown = (e) => {
      if (!this.overlay) el.setPointerCapture(e.pointerId);
    };
    el.onpointermove = (e) => {
      if (!el.hasPointerCapture(e.pointerId) || this.overlay) return;
      this.yaw += e.movementX * (this.mirrored ? 1 : -1) * 0.009;
      this.pitch = limit(this.pitch + e.movementY * 0.009, -1.52, 1.52);
      this.draw();
    };
    el.onwheel = (e) => {
      if (this.overlay) return;
      e.preventDefault();
      this.zoom = limit(this.zoom * Math.exp(-e.deltaY * 0.001), 0.4, 5);
      this.draw();
    };
    el.ondblclick = () => this.reset();
    el.addEventListener('webglcontextlost', (e) => e.preventDefault());
    el.addEventListener('webglcontextrestored', () => {
      this.initialize();
      this.set(this.frame, this.positions);
    });
  }
}

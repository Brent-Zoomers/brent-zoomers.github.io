// WebGL2 renderer for Gaussian splats, for the progressive preview.
// Same projection as 3DGS (EWA covariance + 0.3 px low-pass, quads of at most 3 sigma), colours from the degree-0
// spherical harmonics only. Splats are blended back to front, in the order that sorter.js delivers.
// Optional split view: the left half shows ordering A, the right half ordering B.
// A picture never lacks a splat, also while the camera moves. Sorting takes a while and the camera moves on meanwhile, so the
// sorter looks ahead and takes the splats up to 35 degrees past the edges of the view. Only views inside this region are drawn;
// extremely fast movements appear a moment later. A slow graphics card gets fewer pixels for moving pictures, not fewer splats.

const BATCH = 256;    // splats per instance: graphics cards are slow with many tiny instances
const WIDTH = 4096;   // of both textures
const LOG_MIN = -20, LOG_RANGE = 30;  // the scales are stored as 16-bit logarithms
const CORNER = 4.25;  // the corner of a quad of 3 sigma lies 3 * sqrt(2) sigma from its centre
// The sorter looks further than the view: by this angle on every side, and from this share of cam.dist further back.
const BEYOND = (35 * Math.PI) / 180, STEP = 0.2;

const VS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D u_splats, u_order;
uniform mat3 u_rot; uniform vec3 u_trans;  // world -> camera (COLMAP axes: x right, y down, z forward)
uniform vec2 u_focal, u_size;              // in pixels
uniform float u_middle;                    // where the split view changes, in clip space
uniform uint u_count;
out vec4 v_color; out vec2 v_uv; flat out vec2 v_part;
vec2 scales(uint u) { return exp(unpackUnorm2x16(u) * ${LOG_RANGE}.0 + ${LOG_MIN}.0); }
void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);  // not drawn, unless the end is reached
  uint k = uint(gl_InstanceID * ${BATCH} + (gl_VertexID >> 2));
  if (k >= u_count) return;
  uint entry = texelFetch(u_order, ivec2(k % ${WIDTH}u, k / ${WIDTH}u), 0).r, i = 2u * (entry & 0x3fffffffu);
  vec2 part = vec2((entry & 0x40000000u) != 0u ? -1.0 : u_middle, (entry & 0x80000000u) != 0u ? 1.0 : u_middle);  // left or right half, or both
  ivec2 at = ivec2(i % ${WIDTH}u, i / ${WIDTH}u);
  uvec4 a = texelFetch(u_splats, at, 0);   // position, opacity and largest scale
  vec3 p = u_rot * uintBitsToFloat(a.xyz) + u_trans;
  float opacity = unpackUnorm2x16(a.w).x, r2 = min(9.0, 2.0 * log(255.0 * opacity));
  if (p.z <= 0.2 || r2 <= 0.0) return;
  vec2 lim = 0.65 * u_size / u_focal, t = clamp(p.xy / p.z, -lim, lim), f = u_focal / p.z;
  float s0 = scales(a.w).y;
  vec2 to_clip = 2.0 / u_size, c = f * p.xy * to_clip;
  vec2 reach = ${CORNER} * (f * s0 * sqrt(1.0 + lim * lim) + 0.6) * to_clip;
  if (c.x + reach.x < part.x || c.x - reach.x > part.y || abs(c.y) - reach.y > 1.0) return;

  uvec4 b = texelFetch(u_splats, at + ivec2(1, 0), 0);  // rotation, the two other scales, colour
  vec4 q = vec4(unpackSnorm2x16(b.x), unpackSnorm2x16(b.y));
  vec3 s = vec3(s0, scales(b.z));
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 M = u_rot * mat3(s.x * vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
                        s.y * vec3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
                        s.z * vec3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)));
  mat3 T = transpose(M);
  vec3 jx = f.x * (T[0] - t.x * T[2]), jy = f.y * (T[1] - t.y * T[2]);
  float A = dot(jx, jx) + 0.3, B = dot(jx, jy), C = dot(jy, jy) + 0.3;
  float mid = 0.5 * (A + C), rad = length(vec2(0.5 * (A - C), B));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 e1 = abs(B) > 1e-12 ? normalize(vec2(B, l1 - A)) : (A >= C ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  // the quad ends where the splat falls below 1/255, or at 3 sigma
  v_uv = sqrt(r2) * vec2(gl_VertexID & 1, (gl_VertexID >> 1) & 1) * 2.0 - sqrt(r2);
  vec2 d = v_uv.x * sqrt(l1) * e1 + v_uv.y * sqrt(l2) * vec2(-e1.y, e1.x);
  gl_Position = vec4((c + d * to_clip) * vec2(1.0, -1.0), 0.0, 1.0);
  v_part = (0.5 * part + 0.5) * u_size.x;
  v_color = vec4(vec3(uvec3(b.w, b.w >> 10, b.w >> 20) & 1023u) / 1023.0, opacity);
}`;

const FS = `#version 300 es
precision mediump float;
in vec4 v_color; in vec2 v_uv; flat in highp vec2 v_part;
out vec4 frag;
void main() {
  float alpha = min(0.99, v_color.a * exp(-0.5 * dot(v_uv, v_uv)));
  if (alpha < 1.0 / 255.0 || gl_FragCoord.x < v_part.x || gl_FragCoord.x > v_part.y) discard;
  frag = vec4(v_color.rgb * alpha, alpha);
}`;

// Row-major 3x3 matrices
const times = (M, v) => [0, 3, 6].map((i) => M[i] * v[0] + M[i + 1] * v[1] + M[i + 2] * v[2]);
const flip = (M) => [0, 1, 2].flatMap((i) => [M[i], M[i + 3], M[i + 6]]);
const product = (A, B) => { const columns = flip(B); return flip([0, 3, 6].flatMap((i) => times(A, columns.slice(i, i + 3)))); };

// Is the whole view of a camera inside a region of the sorter? The region is convex: the place of the camera and the
// directions to the four corners are enough, with 2 pixels more for the low-pass.
function covers(region, { R, t, fx, fy, W, H }) {
  const M = product(region.R, flip(R)), at = times(M, t), w = (W / 2 + 2) / fx, h = (H / 2 + 2) / fy;
  const inside = ([a, b, z]) => z > 0 && Math.abs(a) <= region.x * z && Math.abs(b) <= region.y * z;
  return inside(region.t.map((v, i) => v - at[i])) && [[w, h], [w, -h], [-w, h], [-w, -h]].every(([a, b]) => inside(times(M, [a, b, 1])));
}

export class SplatViewer {
  // onDraw is called after every picture on the screen
  constructor(canvas, onDraw) {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.gl = gl; this.canvas = canvas; this.onDraw = onDraw;
    const prog = this.prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(prog, s);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(prog) + gl.getAttachedShaders(prog).map((s) => gl.getShaderInfoLog(s)).join(""));
    this.u = {};
    for (const n of ["splats", "order", "rot", "trans", "focal", "size", "middle", "count"]) this.u[n] = gl.getUniformLocation(prog, "u_" + n);
    const quads = new Uint16Array(6 * BATCH);
    for (let k = 0; k < BATCH; k++) quads.set([0, 1, 2, 2, 1, 3].map((v) => 4 * k + v), 6 * k);
    gl.bindVertexArray(gl.createVertexArray());
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, quads, gl.STATIC_DRAW);
    this.worker = new Worker(new URL("./sorter.js?v=6", import.meta.url));
    this.worker.onmessage = (e) => this.sorted(e.data);
    this.background = [0, 0, 0];
    this.view = null;     // {cam, orders, count}: what to show
    this.path = [];       // the cameras since the one of the list
    this.list = null;     // the sorted splats: their number n, the camera cam at the start of the sort, and the region R, t, x, y
    this.sorting = null;  // the same for the sort that runs
    this.shown = null;    // the camera of the last picture
    this.moving = false;
    this.moved = 0;       // when the view changed for the last time
    this.sharp = 1;       // the share of the pixels in each direction that a moving picture gets
    this.drawn = 1;       // and that of the last picture
    this.times = [];      // how many ms the last moving pictures took
    this.queue = [];      // the pictures that the graphics card works on
    this.last = 0;        // when it finished one
    this.pictures = 0;    // drawn so far
    this.small = null;    // where pictures with fewer pixels are drawn: {tex, frame, W, H}
  }

  texture(format, w, h) {
    const gl = this.gl, tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
    return tex;
  }

  setSplats(ply) {
    const gl = this.gl, n = ply.count, rows = Math.ceil((2 * n) / WIDTH), { pos, rot, scale, opa, color } = ply;
    if (rows > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error("too many splats for this graphics card");
    const words = new Uint32Array(4 * WIDTH * rows), floats = new Float32Array(words.buffer), reach = new Float32Array(n);
    const u16 = (v) => Math.round(65535 * Math.min(1, Math.max(0, v))), s16 = (v) => Math.round(32767 * v) & 0xffff;
    const log = (s) => u16((Math.log(s) - LOG_MIN) / LOG_RANGE), h = Math.SQRT1_2;
    for (let i = 0; i < n; i++) {
      const o = 8 * i;
      let a = scale[3 * i], b = scale[3 * i + 1], c = scale[3 * i + 2];
      let w = rot[4 * i], x = rot[4 * i + 1], y = rot[4 * i + 2], z = rot[4 * i + 3];
      // turn the splat by 90 degrees around one of its own axes, so that its first scale is the largest
      if (b > a && b >= c) { [a, b] = [b, a]; [w, x, y, z] = [h * (w - z), h * (x + y), h * (y - x), h * (z + w)]; }
      else if (c > a) { [a, c] = [c, a]; [w, x, y, z] = [h * (w - y), h * (x - z), h * (y + w), h * (z + x)]; }
      reach[i] = CORNER * a;
      floats[o] = pos[3 * i]; floats[o + 1] = pos[3 * i + 1]; floats[o + 2] = pos[3 * i + 2];
      words[o + 3] = u16(opa[i]) | (log(a) << 16);
      words[o + 4] = s16(w) | (s16(x) << 16);
      words[o + 5] = s16(y) | (s16(z) << 16);
      words[o + 6] = log(b) | (log(c) << 16);
      words[o + 7] = Math.round(1023 * color[3 * i]) | (Math.round(1023 * color[3 * i + 1]) << 10) | (Math.round(1023 * color[3 * i + 2]) << 20);
    }
    if (this.tex) { gl.deleteTexture(this.tex); gl.deleteTexture(this.order); }
    this.tex = this.texture(gl.RGBA32UI, WIDTH, rows);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, WIDTH, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, words);
    this.order = this.texture(gl.R32UI, WIDTH, Math.ceil(n / WIDTH));
    this.ply = ply; this.view = this.list = this.shown = this.before = null; this.path = [];
    this.news = { splats: { pos, reach } }; this.orders = [];  // for the sorter
    this.sharp = 1; this.times = [];
  }

  // cam: {R: [9] row-major world -> camera, t: [3], fx, fy, W, H, dist: how far away the centre of the movements is};
  // orders: one, or two for the split view
  show(cam, orders, count) {
    cam = { ...cam, R: [...cam.R], t: [...cam.t] };
    this.view = { cam, orders, count };
    this.path.push(cam);
    this.moving = true;
    this.moved = performance.now();
    this.sort();
    this.redraw();
  }

  // One sort at a time; what changed in the meantime is sorted right after it.
  sort() {
    this.again = !!this.sorting;
    if (this.sorting || !this.view) return;
    const { cam, orders, count } = this.view, { R, t } = cam, x = cam.W / (2 * cam.fx), y = cam.H / (2 * cam.fy), buffer = this.spare;
    if (orders.length !== this.orders.length || orders.some((o, k) => o !== this.orders[k])) this.news.orders = this.orders = orders;
    const wide = (v) => Math.tan(Math.min(1.4, Math.atan(v) + BEYOND));
    const around = (R, t) => ({ R, t: [t[0], t[1], t[2] + STEP * (cam.dist || 0)], x: wide(x), y: wide(y) });
    let region = around(R, t);
    if (this.moving && this.before) {  // where the camera is after this sort, if it moves on as since the last one
      const M = product(R, flip(this.before.R)), from = times(M, this.before.t), to = times(M, t);
      const ahead = around(product(M, R), t.map((v, i) => v + to[i] - from[i]));
      if (covers(ahead, cam)) region = ahead;
    }
    this.before = this.moving ? cam : null;  // the first sort after a rest does not look ahead: it may be a jump
    // 3 sigma of a splat, seen at an angle and with the same limit as in the shader, as a share of its quad
    const grow = Math.SQRT1_2 * Math.hypot(1, 1.3 * x, 1.3 * y);
    this.worker.postMessage({ ...this.news, ...region, grow, count, buffer }, buffer ? [buffer.buffer] : []);
    this.sorting = { ...region, cam, ply: this.ply, start: performance.now() };
    this.news = {}; this.spare = null;
  }

  sorted({ indices, n }) {
    const gl = this.gl, list = this.sorting;
    this.sorting = null; this.spare = indices;
    if (list.ply === this.ply) {  // and not the model before this one
      this.list = { ...list, n, time: performance.now() - list.start };
      this.path.splice(0, this.path.indexOf(list.cam));
      gl.bindTexture(gl.TEXTURE_2D, this.order);
      if (n) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, WIDTH, Math.ceil(n / WIDTH), gl.RED_INTEGER, gl.UNSIGNED_INT, indices);
    }
    if (this.again) this.sort();
    if (this.waiting) { if (!this.sorting) { this.waiting(); this.waiting = null; } }
    else if (this.view) this.redraw();
  }

  // The last camera whose view the list covers: usually the current one.
  reached() {
    for (let k = this.path.length - 1; k > 0; k--) if (covers(this.list, this.path[k])) return this.path[k];
    return this.list.cam;
  }

  redraw() { if (!this.frame) this.frame = requestAnimationFrame(() => this.step()); }

  // At most one picture per screen refresh, and none while the graphics card still works on two others.
  step() {
    const gl = this.gl;
    this.frame = 0;
    if (!this.view || !this.list) return;
    if (this.unfinished() > 1) { this.redraw(); return; }
    const start = performance.now();
    this.drawn = this.moving ? this.sharp : 1;
    this.shown = this.reached();
    this.draw(this.shown, this.drawn);
    this.pictures++;
    this.queue.push({ fence: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), start, sharp: this.moving && this.sharp });
    gl.flush();
    this.poll();
    this.onDraw();
  }

  // The camera stands still if nothing has changed for 0.2 s after the last picture was finished.
  poll() {
    clearTimeout(this.waiter);
    if (this.unfinished()) this.waiter = setTimeout(() => this.poll(), 1);
    else if (this.moving) this.waiter = setTimeout(() => this.rest(), 200);
  }

  // Now exactly this view, with every pixel.
  rest() {
    if (this.frame || this.sorting) return;  // another moving picture is on its way
    this.moving = false;
    this.sort();
  }

  // The number of pictures that the card still works on. After every 0.3 s of work on moving pictures, their time tells how
  // many pixels the next ones get. To take 16 ms, they may have as few as the page (a sharp screen has more pixels than
  // that). Even fewer, down to 0.6 in each direction, only if they take more than 30 ms.
  unfinished() {
    const gl = this.gl;
    while (this.queue.length && gl.getSyncParameter(this.queue[0].fence, gl.SYNC_STATUS) === gl.SIGNALED) {
      const { fence, start, sharp } = this.queue.shift(), now = performance.now();
      gl.deleteSync(fence);
      if (sharp === this.sharp) this.times.push(now - Math.max(start, this.last));
      this.last = now;
      if (this.times.reduce((a, b) => a + b, 0) < 300) continue;
      const ms = this.times.sort((a, b) => a - b)[this.times.length >> 1], page = 1 / Math.min(2, window.devicePixelRatio || 1);
      const [fast, fluid] = [16, 30].map((goal) => this.sharp * Math.sqrt(goal / ms));
      const want = Math.min(1, Math.max(fast, Math.min(page, fluid), 0.6 * page));
      if (Math.abs(want / this.sharp - 1) > 0.15) this.sharp = want;
      this.times = [];
    }
    return this.queue.length;
  }

  // Draws the sorted splats for a camera, with a share of the pixels in each direction.
  draw(cam, sharp = 1) {
    const gl = this.gl, u = this.u, { canvas } = this, { n } = this.list;
    if (canvas.width !== cam.W || canvas.height !== cam.H) { canvas.width = cam.W; canvas.height = cam.H; }
    const small = sharp < 1 ? this.target(Math.round(cam.W * sharp), Math.round(cam.H * sharp)) : null, { W, H } = small || cam;
    gl.bindFramebuffer(gl.FRAMEBUFFER, small && small.frame);
    gl.viewport(0, 0, W, H);
    gl.clearColor(...this.background, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.prog);
    gl.uniformMatrix3fv(u.rot, true, cam.R);
    gl.uniform3fv(u.trans, cam.t);
    gl.uniform2f(u.focal, (cam.fx * W) / cam.W, (cam.fy * H) / cam.H);
    gl.uniform2f(u.size, W, H);
    gl.uniform1f(u.middle, (2 * Math.floor(W / 2)) / W - 1);
    gl.uniform1ui(u.count, n);
    gl.uniform1i(u.splats, 0);
    gl.uniform1i(u.order, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.order);
    gl.drawElementsInstanced(gl.TRIANGLES, 6 * BATCH, gl.UNSIGNED_SHORT, 0, Math.ceil(n / BATCH));
    if (!small) return;
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    gl.blitFramebuffer(0, 0, W, H, 0, 0, cam.W, cam.H, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  target(W, H) {
    const gl = this.gl, old = this.small;
    if (old && old.W === W && old.H === H) return old;
    if (old) { gl.deleteTexture(old.tex); gl.deleteFramebuffer(old.frame); }
    const tex = this.texture(gl.RGBA8, W, H), frame = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return (this.small = { tex, frame, W, H });
  }

  // The sharp picture of the first `count` splats of an order, as RGBA bytes.
  async picture(cam, order, count) {
    const gl = this.gl;
    this.view = { cam, orders: [order], count };
    this.moving = false;
    this.sort();
    await new Promise((resolve) => { this.waiting = resolve; });
    this.draw(cam);
    const px = new Uint8Array(4 * cam.W * cam.H);
    gl.readPixels(0, 0, cam.W, cam.H, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return px;
  }
}

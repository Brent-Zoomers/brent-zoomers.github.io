// Web viewer: loads a Triangle Splatting checkpoint (point_cloud_state_dict.pt) and renders it with point sampling (the
// baseline), 2x2 supersampling and the pixel integral, side by side with sliders in between. A worker sorts the
// triangles by depth; the GPU blends them front to back.
(function () {
  'use strict';
  const SH = window.ATS_SHADERS;

  // Point sampling is Triangle Splatting without its sub-pixel cull. k: samples per pixel side.
  const RENDERERS = {
    point: { name: 'Point sampling', short: 'Point', integral: false, k: 1 },
    ssaa: { name: '2×2 supersampling', short: '2×2', integral: false, k: 2 },
    ours: { name: 'Ours', short: 'Ours', integral: true, k: 1 },
  };
  const DEMO = {
    model: 'demo/kitchen.pt', cameras: 'demo/kitchen_cameras.json', name: 'kitchen scene of Mip-NeRF 360',
    about: 'To load faster, the demo keeps 1.2 of the 2.3 million triangles of the trained model, each with one constant color.',
  };
  const state = { shown: ['point', 'ours'], splits: [1 / 2], scale: 4, white: false };   // shown: from left to right

  const el = (id) => document.getElementById(id);
  const canvas = el('gl'), stage = el('stage');
  let scene = null;
  let stale = true;     // the images belong to another camera, resolution or sort order
  let repaint = true;   // the images are up to date, but the canvas is not

  // Message above the controls: progress, or an error that stays until the next click.
  function note(text, isError) {
    el('note').hidden = !text;
    el('note').textContent = text;
    el('note').classList.toggle('error', !!isError);
    el('drop').hidden = !!scene || (!!text && !isError);
  }
  window.addEventListener('error', (e) => note(e.message, true));

  // ---------------------------------------------------------------------------------------------------------------
  // WebGL
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
  if (!gl || !gl.getExtension('EXT_color_buffer_float')) {
    note('This browser or GPU does not support WebGL 2 with float textures.', true);
    return;
  }
  const TARGET_FORMAT = gl.getExtension('EXT_float_blend') ? gl.RGBA32F : gl.RGBA16F;
  const MAX_SIZE = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  canvas.addEventListener('webglcontextlost', () => {
    scene = null;
    note('The GPU stopped: it ran out of memory or took too long. Reload the page and try a lower resolution or a smaller model.', true);
  });

  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
      const name = gl.getActiveUniform(p, i).name;
      u[name] = gl.getUniformLocation(p, name);
    }
    return { p, u };
  }
  const colorPass = program(SH.COLOR_VS, SH.COLOR_FS);
  const splatPass = program(SH.SPLAT_VS, SH.SPLAT_FS);
  const maskPass = program(SH.COLOR_VS, SH.MASK_FS);
  const composePass = program(SH.COMPOSE_VS, SH.COMPOSE_FS);

  // The triangles are drawn as quads, 256 in one instance: GPUs handle that much faster than an instance for each.
  const GROUP = 256, quads = gl.createVertexArray();
  gl.bindVertexArray(quads);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,
    new Uint16Array(6 * GROUP).map((_, i) => 4 * Math.floor(i / 6) + [0, 1, 2, 2, 1, 3][i % 6]), gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  function texture(internal, w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internal, w, h);
    return tex;
  }
  function framebuffer(tex, depth) {
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    if (tex) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    if (depth) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    return fb;
  }
  function bindTextures(u, textures) {
    Object.entries(textures).forEach(([name, tex], i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(u[name], i);
    });
  }

  // One render target per renderer: the image, and a depth buffer that marks its opaque pixels.
  const targets = {};
  function target(key, w, h) {
    const t = targets[key];
    if (t && t.w === w && t.h === h) return t;
    if (t) {
      gl.deleteTexture(t.tex);
      gl.deleteRenderbuffer(t.depth);
      gl.deleteFramebuffer(t.fb);
      gl.deleteFramebuffer(t.maskFb);
    }
    const tex = texture(TARGET_FORMAT, w, h), depth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
    return (targets[key] = { tex, depth, fb: framebuffer(tex, depth), maskFb: framebuffer(null, depth), w, h });
  }

  // ---------------------------------------------------------------------------------------------------------------
  // Scene on the GPU: positions, opacity and sigma in 3 texels per triangle, SH coefficients in shTexels, color for the
  // current camera and place in the depth order in 1.
  const CHUNK = 1 << 18;   // triangles read at a time; fills whole texture rows

  function dataTexture(internal, texels) {
    let w = 4096;
    while (Math.ceil(texels / w) > MAX_SIZE && w < MAX_SIZE) w *= 2;
    const h = Math.ceil(texels / w);
    if (h > MAX_SIZE) throw new Error('this model is too large for this GPU');
    return { tex: texture(internal, w, h), w, h };
  }
  function upload(t, start, texels, data) {
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, start / t.w, t.w, Math.ceil(texels / t.w), gl.RGBA, gl.FLOAT, data);
  }

  async function loadCheckpoint(file) {
    const sd = await window.readTorchFile(file), small = sd.triangles_offsets;
    for (const k of [small ? 'triangles_centers' : 'triangles_points', 'sigma', 'opacity', 'features_dc', 'features_rest']) {
      if (!sd[k]) throw new Error('this is not a Triangle Splatting checkpoint (no ' + k + ')');
    }
    // The demo is stored smaller: the center of each triangle, and two of its corners relative to it in half precision.
    const corners = !small ? (s, n) => sd.triangles_points.read(9 * s, 9 * n) : async (s, n) => {
      const [c, d] = await Promise.all([sd.triangles_centers.read(3 * s, 3 * n), small.read(6 * s, 6 * n)]);
      return new Float32Array(9 * n).map((_, j) => {
        const i = Math.floor(j / 9), k = j % 3, a = d[6 * i + k], b = d[6 * i + 3 + k];
        return c[3 * i + k] + [a, b, -a - b][Math.floor(j / 3) % 3];
      });
    };
    const P = sd.opacity.shape[0], restK = sd.features_rest.numel / (3 * P);
    const deg = Math.min(3, sd.active_sh_degree, Math.sqrt(restK + 1) - 1);
    const K = (deg + 1) * (deg + 1), shTexels = Math.ceil(3 * K / 4);
    const sc = {
      P, deg, shTexels, count: -1,   // count: triangles in front of the camera, -1 before the first sort
      pos: dataTexture(gl.RGBA32F, 3 * P), sh: dataTexture(gl.RGBA16F, shTexels * P), color: dataTexture(gl.RGBA16F, P),
      order: dataTexture(gl.R32UI, P), spheres: new Float32Array(4 * P),   // center and radius of each triangle
    };
    sc.colorFb = framebuffer(sc.color.tex);
    try {
      const pos = new Float32Array(12 * CHUNK), sh = new Float32Array(4 * shTexels * CHUNK);
      for (let s = 0; s < P; s += CHUNK) {
        note('Reading triangles: ' + Math.round(100 * s / P) + '%');
        const n = Math.min(CHUNK, P - s);
        const [v, opacity, sigma, dc, rest] = await Promise.all([
          corners(s, n), sd.opacity.read(s, n), sd.sigma.read(s, n),
          sd.features_dc.read(3 * s, 3 * n), sd.features_rest.read(3 * restK * s, 3 * restK * n)]);
        for (let i = 0; i < n; i++) {
          const o = 12 * i, q = 9 * i, u = 4 * shTexels * i;
          for (let k = 0; k < 9; k++) pos[o + k] = v[q + k];
          pos[o + 9] = 1 / (1 + Math.exp(-opacity[i]));
          pos[o + 10] = 0.01 + Math.exp(sigma[i]);
          const c = [0, 1, 2].map((k) => (v[q + k] + v[q + 3 + k] + v[q + 6 + k]) / 3);
          const radius = Math.max(...[0, 3, 6].map((k) => Math.hypot(v[q + k] - c[0], v[q + k + 1] - c[1], v[q + k + 2] - c[2])));
          sc.spheres.set([...c, radius], 4 * (s + i));
          for (let k = 0; k < 3; k++) sh[u + k] = dc[3 * i + k];
          for (let k = 0; k < 3 * (K - 1); k++) sh[u + 3 + k] = rest[3 * restK * i + k];
        }
        upload(sc.pos, 3 * s, 3 * n, pos);
        upload(sc.sh, shTexels * s, shTexels * n, sh);
      }
      if (gl.getError() === gl.OUT_OF_MEMORY) throw new Error('the GPU does not have enough free memory');
    } catch (err) {
      free(sc);
      throw err;
    }
    return sc;
  }
  function free(sc) {
    for (const t of [sc.pos, sc.sh, sc.color, sc.order]) gl.deleteTexture(t.tex);
    gl.deleteFramebuffer(sc.colorFb);
  }

  // ---------------------------------------------------------------------------------------------------------------
  // Depth sort on a worker (inline, so that the page also works from file://): view-space depth of each triangle's
  // center, triangles outside the region of the sort dropped, 2 x 16-bit radix passes.
  const workerSrc = `
let spheres, P, keys, k32, idx, tk, ti;
const cnt = new Uint32Array(65536);
onmessage = (e) => {
  if (e.data.spheres) {
    spheres = e.data.spheres;
    P = spheres.length / 4;
    keys = new Float32Array(P);
    k32 = new Uint32Array(keys.buffer);
    [idx, tk, ti] = [0, 1, 2].map(() => new Uint32Array(P));
    return;
  }
  const { view: v, x: tx, y: ty } = e.data, rx = Math.hypot(1, tx), ry = Math.hypot(1, ty);
  let n = 0;
  for (let i = 0; i < P; i++) {
    const x = spheres[4 * i], y = spheres[4 * i + 1], z = spheres[4 * i + 2], r = spheres[4 * i + 3];
    const d = v[2] * x + v[6] * y + v[10] * z + v[14];
    if (d <= 0 || Math.abs(v[0] * x + v[4] * y + v[8] * z + v[12]) > tx * d + rx * r
        || Math.abs(v[1] * x + v[5] * y + v[9] * z + v[13]) > ty * d + ry * r) continue;
    keys[n] = d;
    idx[n++] = i;
  }
  let ka = k32, ia = idx, kb = tk, ib = ti;
  for (let pass = 0; pass < 2; pass++) {
    const sh = 16 * pass;
    cnt.fill(0);
    for (let i = 0; i < n; i++) cnt[(ka[i] >>> sh) & 0xffff]++;
    let sum = 0;
    for (let b = 0; b < 65536; b++) { const c = cnt[b]; cnt[b] = sum; sum += c; }
    for (let i = 0; i < n; i++) { const d = cnt[(ka[i] >>> sh) & 0xffff]++; kb[d] = ka[i]; ib[d] = ia[i]; }
    [ka, kb] = [kb, ka]; [ia, ib] = [ib, ia];
  }
  const order = new Uint32Array(Math.ceil(n / e.data.row) * e.data.row);   // whole rows of the texture
  order.set(ia.subarray(0, n));
  postMessage({ order, count: n, id: e.data.id }, [order.buffer]);
};`;
  const worker = new Worker(URL.createObjectURL(new Blob([workerSrc], { type: 'application/javascript' })));
  // No triangle is missing in a picture, also while the camera moves. Sorting takes a while and the camera moves on
  // meanwhile, so the sort is for where the camera will be, and takes the triangles up to 35 degrees past the edges of the
  // view and from a step further back. Only views inside this region are drawn: a very fast movement appears a moment later.
  const BEYOND = 35 * Math.PI / 180, STEP = 0.2;   // STEP: a share of the distance to the target
  let asked = null;    // region and camera of the last sort that was started
  let sorted = null;   // and of the last one that is finished
  let path = [];       // the cameras since that one
  let sorting = false, sortId = 0;   // sortId changes with the model
  worker.onmessage = (e) => {
    sorting = false;
    if (!scene || e.data.id !== sortId) return;   // the order of a model that was replaced
    if (scene.count < 0) note('');
    const { tex, w } = scene.order, order = e.data.order;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, order.length / w, gl.RED_INTEGER, gl.UNSIGNED_INT, order);
    scene.count = e.data.count;
    sorted = asked;
    path.splice(0, path.indexOf(sorted.camera));
    stale = true;
  };
  const halfView = (c) => [0.5 / c.f * canvas.width / canvas.height / c.fxy, 0.5 / c.f];   // tangents of half the angles
  function regionAround(c) {
    const view = viewMatrix(c), [x, y] = halfView(c).map((t) => Math.tan(Math.min(1.4, Math.atan(t) + BEYOND)));
    view[14] += STEP * v3.len(v3.sub(c.target, c.C));
    return { view, x, y };
  }
  // Is the whole view of a camera inside a region? Regions are convex: its center and the directions to the four corners
  // are enough. 1% more, because the images have whole pixels.
  function covers({ view: m, x, y }, c) {
    const [a, b] = halfView(c).map((t) => 1.01 * t), [right, down, forward] = [0, 1, 2].map((k) => axis(c.R, k));
    const inside = (p, w) => {   // w: 1 for a place, 0 for a direction
      const [h, v, d] = [0, 1, 2].map((k) => m[k] * p[0] + m[k + 4] * p[1] + m[k + 8] * p[2] + m[k + 12] * w);
      return d > 0 && Math.abs(h) <= x * d && Math.abs(v) <= y * d;
    };
    return inside(c.C, 1) && [[a, b], [a, -b], [-a, b], [-a, -b]].every(([s, t]) =>
      inside(v3.add(forward, v3.add(v3.mul(right, s), v3.mul(down, t))), 0));
  }
  function requestSort() {
    if (sorting) return;
    const c = path[path.length - 1], last = asked && asked.camera;
    let region = regionAround(c);
    if (last && last !== c && last.view === c.view) {   // where the camera will be if it moves on as it did since the last sort
      const on = (v) => [0, 1, 2].map((k) => v3.mul(axis(c.R, k), v3.dot(axis(last.R, k), v))).reduce(v3.add);
      const R = fromAxes([0, 1, 2].map((k) => on(axis(c.R, k)))), C = v3.add(c.C, on(v3.sub(c.C, last.C)));
      const ahead = regionAround({ ...c, R, C });
      if (covers(ahead, c)) region = ahead;
    }
    if (asked && region.x === asked.x && region.y === asked.y && region.view.every((v, i) => v === asked.view[i])) return;
    sorting = true;
    asked = { ...region, camera: c };
    worker.postMessage({ ...region, id: sortId, row: scene.order.w });
  }
  // The last camera whose view the sorted triangles cover: usually the current one.
  const reached = () => [...path].reverse().find((c) => covers(sorted, c)) || sorted.camera;

  // ---------------------------------------------------------------------------------------------------------------
  // Camera: COLMAP convention (x right, y down, z forward). R (row-major) has the camera axes in its columns, C is the
  // center; f = fy / image height, fxy = fx / fy, h = image height at resolution 1.
  const cam = { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], C: [0, 0, 0], target: [0, 0, 1], up: [0, -1, 0], f: 1, fxy: 1, h: 720 };
  let views = [], viewIndex = 0, focus = null, sceneUp = cam.up;
  const v3 = {
    sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
    mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    len: (a) => Math.hypot(a[0], a[1], a[2]),
    norm: (a) => v3.mul(a, 1 / (v3.len(a) || 1)),
    cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  };
  const axis = (R, k) => [R[k], R[3 + k], R[6 + k]];
  const fromAxes = ([x, y, z]) => [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
  function rotate(v, about, a) {   // Rodrigues
    const k = v3.norm(about), c = Math.cos(a);
    return v3.add(v3.add(v3.mul(v, c), v3.mul(v3.cross(k, v), Math.sin(a))), v3.mul(k, v3.dot(k, v) * (1 - c)));
  }
  function turn(about, a) {   // turns the camera and moves it around the target
    cam.R = fromAxes([0, 1, 2].map((k) => rotate(axis(cam.R, k), about, a)));
    cam.C = v3.add(cam.target, rotate(v3.sub(cam.C, cam.target), about, a));
  }
  function orbit(yaw, pitch) {   // positive pitch lowers the camera; it stops short of the poles
    const e = Math.asin(Math.max(-1, Math.min(1, v3.dot(v3.norm(v3.sub(cam.C, cam.target)), cam.up))));
    const lim = Math.max(1.5, Math.abs(e));
    turn(cam.up, yaw);
    turn(axis(cam.R, 0), e - Math.max(-lim, Math.min(lim, e - pitch)));
  }
  function roll(a) {   // rotates the picture, to the left for a > 0, and with it the axis for turning sideways
    const z = axis(cam.R, 2);
    cam.R = fromAxes([0, 1, 2].map((k) => rotate(axis(cam.R, k), z, a)));
    cam.up = rotate(cam.up, z, a);
  }
  function move(d) {
    cam.C = v3.add(cam.C, d);
    cam.target = v3.add(cam.target, d);
  }
  function pan(dx, dy) {   // screen pixels, at the depth of the target
    const s = v3.len(v3.sub(cam.target, cam.C)) / (cam.f * stage.clientHeight);
    move(v3.add(v3.mul(axis(cam.R, 0), -dx * s), v3.mul(axis(cam.R, 1), -dy * s)));
  }
  function zoom(factor) {
    cam.C = v3.add(cam.target, v3.mul(v3.sub(cam.C, cam.target), factor));
  }
  function viewMatrix({ R, C }) {   // world to camera, column-major
    const [x, y, z] = [0, 1, 2].map((k) => axis(R, k));
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
                             -v3.dot(x, C), -v3.dot(y, C), -v3.dot(z, C), 1]);
  }

  function setCameras(list) {
    // cameras.json has the full image size; training used images reduced by a power of two to at most 1600 px wide
    // (Mip-NeRF 360: images_4 outdoors, images_2 indoors).
    let d = 1;
    while (list[0].width / d > 1600) d *= 2;
    views = list.map((c) => {
      const w = Math.round(c.width / d), h = Math.round(c.height / d);
      return { name: c.img_name, R: c.rotation.flat(), C: c.position, h,
               f: c.fy / c.height, fxy: (c.fx * w / c.width) / (c.fy * h / c.height) };
    });
    // focus: the point closest to all optical axes; up: the cameras' mean -y axis
    const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], b = [0, 0, 0];
    let up = [0, 0, 0];
    for (const v of views) {
      const z = axis(v.R, 2);
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
        const pij = (i === j ? 1 : 0) - z[i] * z[j];
        A[3 * i + j] += pij;
        b[i] += pij * v.C[j];
      }
      up = v3.sub(up, axis(v.R, 1));
    }
    focus = solve3(A, b) || v3.add(views[0].C, axis(views[0].R, 2));
    sceneUp = v3.norm(up);
    goToView(0);
  }
  function solve3(A, b) {
    const [a, bb, c, d, e, f, g, h, i] = A;
    const det = a * (e * i - f * h) - bb * (d * i - f * g) + c * (d * h - e * g);
    if (Math.abs(det) < 1e-9) return null;
    const inv = [e * i - f * h, c * h - bb * i, bb * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f,
                 d * h - e * g, bb * g - a * h, a * e - bb * d];
    return [0, 1, 2].map((r) => (inv[3 * r] * b[0] + inv[3 * r + 1] * b[1] + inv[3 * r + 2] * b[2]) / det);
  }
  function goToView(i) {
    viewIndex = (i + views.length) % views.length;
    const v = views[viewIndex], toFocus = v3.sub(focus, v.C), z = axis(v.R, 2);
    // orbit around the point on the optical axis at the depth of the focus
    const depth = Math.max(v3.dot(toFocus, z), 0.2 * v3.len(toFocus), 0.1);
    Object.assign(cam, { R: v.R, C: v.C, f: v.f, fxy: v.fxy, h: v.h, target: v3.add(v.C, v3.mul(z, depth)), up: sceneUp, view: viewIndex });
    el('view').textContent = (viewIndex + 1) + ' / ' + views.length;
    el('view').title = v.name;
  }
  function guessCamera(spheres) {   // without cameras.json: look at the median of the triangle centers along +z
    const step = Math.ceil(spheres.length / 80000), xs = [[], [], []];
    for (let i = 0; i < spheres.length; i += 4 * step) for (let k = 0; k < 3; k++) xs[k].push(spheres[i + k]);
    xs.forEach((a) => a.sort((p, q) => p - q));
    const at = (a, q) => a[Math.floor(a.length * q)], median = xs.map((a) => at(a, 0.5));
    const size = Math.max(...xs.map((a) => at(a, 0.8) - at(a, 0.2)));
    Object.assign(cam, { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], C: v3.sub(median, [0, 0, 1.5 * size]), target: median,
                         up: [0, -1, 0], f: 1, fxy: 1, h: 720 });
    views = [];
    el('view').textContent = 'no cameras.json';
  }

  // Mouse and touch: drag orbits, right or shift drag pans, wheel zooms; two fingers pinch and pan.
  const pointers = new Map();
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, [e.clientX, e.clientY]);
  });
  canvas.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const q = [e.clientX, e.clientY], dx = q[0] - p[0], dy = q[1] - p[1];
    pointers.set(e.pointerId, q);
    if (pointers.size === 2) {
      const [, o] = [...pointers].find(([id]) => id !== e.pointerId);
      zoom(Math.hypot(p[0] - o[0], p[1] - o[1]) / Math.max(1, Math.hypot(q[0] - o[0], q[1] - o[1])));
      pan(dx / 2, dy / 2);
    } else if (e.shiftKey || (e.buttons & 2)) pan(dx, dy);
    else orbit(-dx * 0.005, -dy * 0.005);
  });
  for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, (e) => pointers.delete(e.pointerId));
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoom(Math.exp(Math.max(-100, Math.min(100, e.deltaY)) * 0.0015));
  }, { passive: false });

  // Keys: W A S D and R F (up, down) fly, Q E rotate the picture, arrows orbit.
  const keys = new Set();
  window.addEventListener('keydown', (e) => {
    const k = e.key.toLowerCase();
    if (!scene || el('help').open || e.ctrlKey || e.metaKey || e.altKey || !(k.startsWith('arrow') || 'wasdrfqe'.includes(k))) return;
    keys.add(k);
    e.preventDefault();
  });
  window.addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));
  window.addEventListener('blur', () => keys.clear());
  function applyKeys(dt) {
    const s = 0.8 * dt * v3.len(v3.sub(cam.target, cam.C));
    const x = axis(cam.R, 0), z = axis(cam.R, 2), up = cam.up;
    const fly = { w: [z, s], s: [z, -s], d: [x, s], a: [x, -s], r: [up, s], f: [up, -s] }, tilt = { q: 0.8 * dt, e: -0.8 * dt };
    const around = { arrowleft: [dt, 0], arrowright: [-dt, 0], arrowup: [0, -dt / 2], arrowdown: [0, dt / 2] };
    for (const k of keys) {
      if (k in fly) move(v3.mul(...fly[k]));
      else if (k in tilt) roll(tilt[k]);
      else orbit(...around[k]);
    }
  }

  // ---------------------------------------------------------------------------------------------------------------
  // Frame
  let shown = null, colorsFor = null, drawn = {}, lastTime = 0;   // shown: the camera of the images

  function updateColors(c) {   // the SH depend on the camera center only
    if (c.C === colorsFor) return;
    colorsFor = c.C;
    gl.bindFramebuffer(gl.FRAMEBUFFER, scene.colorFb);
    gl.viewport(0, 0, scene.color.w, scene.color.h);
    gl.useProgram(colorPass.p);
    const u = colorPass.u;
    bindTextures(u, { uPos: scene.pos.tex, uSH: scene.sh.tex });
    gl.uniform1i(u.uPosW, scene.pos.w); gl.uniform1i(u.uSHW, scene.sh.w); gl.uniform1i(u.uColW, scene.color.w);
    gl.uniform1i(u.uSHTexels, scene.shTexels); gl.uniform1i(u.uDeg, scene.deg); gl.uniform1i(u.uP, scene.P);
    gl.uniform3f(u.uCam, ...c.C);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // Columns x0 to x1 of the w x h image of one renderer, front to back in batches. After each batch the opaque pixels are
  // marked in the depth buffer, so that the depth test skips them in the next ones (the CUDA renderer also stops at a
  // transmittance of 1e-4). Short batches also keep slow GPUs below the driver's time limit.
  const BATCH = 1 << 17;
  function renderImage(key, w, h, c, x0, x1) {
    const { integral, k } = RENDERERS[key], W = w * k, H = h * k, t = target(key, W, H), u = splatPass.u;
    gl.viewport(0, 0, W, H);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(x0 * k, 0, (x1 - x0) * k, H);
    gl.enable(gl.DEPTH_TEST);
    gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE);   // C += T a c, A += T a
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(splatPass.p);
    gl.uniform1i(u.uPosW, scene.pos.w); gl.uniform1i(u.uColW, scene.color.w); gl.uniform1i(u.uIntegral, integral);
    gl.uniformMatrix4fv(u.uView, false, viewMatrix(c));
    gl.uniform2f(u.uFocal, c.f * c.fxy * H, c.f * H); gl.uniform2f(u.uRes, W, H); gl.uniform1f(u.uH, H);
    gl.uniform1i(u.uOrderW, scene.order.w); gl.uniform1i(u.uCount, scene.count);
    gl.bindVertexArray(quads);
    for (let start = 0; start < scene.count; start += BATCH) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
      gl.useProgram(splatPass.p);
      bindTextures(u, { uPos: scene.pos.tex, uCol: scene.color.tex, uOrder: scene.order.tex });
      gl.enable(gl.BLEND);
      gl.depthMask(false);
      gl.uniform1i(u.uStart, start);
      gl.drawElementsInstanced(gl.TRIANGLES, 6 * GROUP, gl.UNSIGNED_SHORT, 0, Math.ceil(Math.min(BATCH, scene.count - start) / GROUP));
      gl.disable(gl.BLEND);
      gl.depthMask(true);
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.maskFb);
      gl.useProgram(maskPass.p);
      bindTextures(maskPass.u, { uTex: t.tex });
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.flush();
    }
    gl.bindVertexArray(null);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.SCISSOR_TEST);
  }

  function draw(c) {
    // The training resolution / scale, at the canvas's aspect ratio, and never more pixels than the canvas can show.
    const h = Math.max(1, Math.min(canvas.height, Math.round(c.h / state.scale)));
    const w = Math.max(1, Math.round(h * canvas.width / canvas.height));
    const on = state.shown, edges = [0, ...state.splits, 1];
    if (stale) { updateColors(c); drawn = {}; }
    on.forEach((key, i) => {
      if (edges[i] === edges[i + 1]) return;
      // While the camera moves, only the columns on screen; once a slider uncovers more, the whole image.
      const x0 = Math.max(0, Math.floor(edges[i] * w) - 1), x1 = Math.min(w, Math.ceil(edges[i + 1] * w) + 1);
      if (drawn[key] && drawn[key][0] <= x0 && x1 <= drawn[key][1]) return;
      drawn[key] = stale ? [x0, x1] : [0, w];
      renderImage(key, w, h, c, ...drawn[key]);
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.useProgram(composePass.p);
    const u = composePass.u, image = (i) => (targets[on[i]] || { tex: null }).tex, k = (i) => (RENDERERS[on[i]] || { k: 1 }).k;
    bindTextures(u, { uTex0: image(0), uTex1: image(1), uTex2: image(2) });
    gl.uniform3i(u.uK, k(0), k(1), k(2));
    gl.uniform2f(u.uRenderRes, w, h); gl.uniform2f(u.uCanvasRes, canvas.width, canvas.height);
    const [s0 = 2, s1 = 2] = state.splits;
    gl.uniform2f(u.uSplit, s0, s1);
    gl.uniform1f(u.uBg, state.white ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    el('size').textContent = '· ' + scene.P.toLocaleString('en-US') + ' triangles · ' + w + '×' + h + ' pixels';
    stale = repaint = false;
    sent = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
  }

  // The next picture starts once the GPU has finished the last one: a slow GPU then shows fewer pictures, but the
  // mouse and the rest of the page never have to wait for it.
  let sent = null;
  function drawing() {
    if (!sent) return false;
    if (gl.clientWaitSync(sent, 0, 0) === gl.TIMEOUT_EXPIRED) return true;
    gl.deleteSync(sent);
    sent = null;
    return false;
  }

  function frame(now) {
    if (keys.size) applyKeys(Math.min(0.1, (now - lastTime) / 1000));
    lastTime = now;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(stage.clientWidth * dpr)), h = Math.max(1, Math.round(stage.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; stale = true; }
    if (scene) {
      const last = path[path.length - 1];
      if (!last || last.R !== cam.R || last.C !== cam.C) path.push({ ...cam });
      requestSort();
      if (sorted && !drawing()) {
        const c = reached();
        if (c !== shown) { shown = c; stale = true; }
        if (stale || repaint) draw(c);
      }
    }
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------------------------------------------------------
  // Opening models: dropped folders or files, the folder picker, or ?model=<url>&cameras=<url>.

  // The checkpoint of the last iteration, with the cameras.json and cfg_args of its folder. files: [{path, file}].
  function pick(files) {
    const iteration = (f) => +(/iteration_(\d+)/.exec(f.path) || [0, -1])[1];
    const model = files.filter((f) => f.path.endsWith('.pt') && !f.path.endsWith('hyperparameters.pt'))
      .sort((a, b) => iteration(b) - iteration(a))[0];
    const folder = model ? model.path.split('point_cloud/')[0] : '';
    const find = (name) => files.find((f) => f.path === folder + name) || files.find((f) => f.path.split('/').pop() === name);
    return { model, cameras: find('cameras.json'), args: find('cfg_args') };
  }

  let opening = false;
  async function open(files) {   // files: a list as above, or a promise of one
    if (opening) return;
    opening = true;
    try {
      const { model, cameras, args } = pick(await files);
      if (!model && !(scene && cameras)) throw new Error('no point_cloud_state_dict.pt found');
      const list = cameras && JSON.parse(await cameras.file.text());
      if (args) setBackground(/white_background=True/.test(await args.file.text()));
      if (model) {
        if (scene) free(scene);
        scene = null;
        note('Opening ' + model.path);
        const sc = await loadCheckpoint(model.file);
        if (!list) guessCamera(sc.spheres);
        worker.postMessage({ spheres: sc.spheres }, [sc.spheres.buffer]);
        scene = sc;
        sortId++;
        path = [];
        sorted = asked = shown = colorsFor = null;
        note('Sorting triangles');
        el('model').textContent = model.path;
        el('demo-info').hidden = true;
      }
      if (list) setCameras(list);
      el('previous').disabled = el('next').disabled = !views.length;
    } catch (err) {
      console.error(err);
      note('Could not open this: ' + err.message.replace(/\.?$/, '.'), true);
    }
    opening = false;
  }

  // The files of a model among everything that was dropped. All items are asked for before the first await, because the
  // drop's data is gone after it. On a page opened from disk, Chrome can only read dropped files through handles.
  async function filesFromDrop(items) {
    const files = [], wanted = /\.pt$|^cameras\.json$|^cfg_args$/;
    const walkEntry = async (e) => {
      if (e.isDirectory) {
        const reader = e.createReader();
        for (;;) {
          const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
          if (!batch.length) break;
          for (const child of batch) await walkEntry(child);
        }
      } else if (wanted.test(e.name)) {
        files.push({ path: e.fullPath.slice(1), file: await new Promise((res, rej) => e.file(res, rej)) });
      }
    };
    const walkHandle = async (h, path) => {
      if (h.kind === 'directory') for await (const child of h.values()) await walkHandle(child, path + h.name + '/');
      else if (wanted.test(h.name)) files.push({ path: path + h.name, file: await h.getFile() });
    };
    await Promise.all([...items].filter((it) => it.kind === 'file').map((it) =>
      location.protocol === 'file:' && it.getAsFileSystemHandle
        ? it.getAsFileSystemHandle().then((h) => walkHandle(h, '')) : walkEntry(it.webkitGetAsEntry())));
    return files;
  }

  window.addEventListener('dragover', (e) => { e.preventDefault(); stage.classList.add('over'); });
  window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) stage.classList.remove('over'); });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    stage.classList.remove('over');
    open(filesFromDrop(e.dataTransfer.items));
  });
  el('pick-folder').addEventListener('change', (e) => {
    open([...e.target.files].map((file) => ({ path: file.webkitRelativePath || file.name, file })));
    e.target.value = '';
  });
  for (const b of document.querySelectorAll('[data-pick]')) b.addEventListener('click', () => el(b.dataset.pick).click());
  stage.addEventListener('pointerdown', () => { if (el('note').classList.contains('error')) note(''); });
  const hideHint = () => el('hint').classList.add('gone');
  for (const ev of ['pointerdown', 'wheel', 'keydown']) (ev === 'keydown' ? window : stage).addEventListener(ev, hideHint, { once: true, passive: true });

  el('about').addEventListener('click', () => el('help').showModal());
  el('close').addEventListener('click', () => el('help').close());
  el('help').addEventListener('click', (e) => { if (e.target === el('help')) el('help').close(); });   // a click beside it

  // ---------------------------------------------------------------------------------------------------------------
  // Controls
  const handles = [el('handle-0'), el('handle-1')], labels = [el('label-0'), el('label-1'), el('label-2')];
  function placeSliders() {
    const on = state.shown, edges = [0, ...state.splits, 1];
    handles.forEach((h, i) => {
      h.hidden = i >= state.splits.length;
      if (h.hidden) return;
      h.style.left = 100 * state.splits[i] + '%';
      h.setAttribute('aria-valuenow', Math.round(100 * state.splits[i]));
      h.setAttribute('aria-label', RENDERERS[on[i]].name + ' | ' + RENDERERS[on[i + 1]].name);
    });
    // Each name in the middle of its part, beside the buttons in the corners; the short name if there is little space.
    const width = stage.clientWidth, corner = width > 640 ? [112, 60] : [8, 8];
    labels.forEach((l, i) => {
      l.hidden = i >= on.length;
      if (l.hidden) return;
      const from = Math.max(edges[i] * width + 8, corner[0]), to = Math.min(edges[i + 1] * width - 8, width - corner[1]);
      l.classList.toggle('ours', on[i] === 'ours');
      l.textContent = RENDERERS[on[i]].name;
      if (l.offsetWidth > to - from) l.textContent = RENDERERS[on[i]].short;
      const half = l.offsetWidth / 2, middle = (edges[i] + edges[i + 1]) / 2 * width;
      l.hidden = 2 * half > to - from;
      l.style.left = Math.max(from + half, Math.min(to - half, middle)) + 'px';
    });
    repaint = true;
  }
  function setSplit(i, x) {   // a slider pushes the other one along
    const s = state.splits;
    s[i] = Math.max(0, Math.min(1, x));
    if (i === 0 && s[1] < s[0]) s[1] = s[0];
    if (i === 1 && s[0] > s[1]) s[0] = s[1];
    placeSliders();
  }
  let startX = null, dragged = 0;
  handles.forEach((h, i) => {
    h.addEventListener('pointerdown', (e) => { h.setPointerCapture(e.pointerId); startX = e.clientX; });
    h.addEventListener('pointermove', (e) => {
      if (!h.hasPointerCapture(e.pointerId) || e.clientX === startX) return;
      if (startX !== null) {   // of two sliders at the same place, the direction of the drag picks one
        dragged = state.splits[0] === state.splits[1] ? +(e.clientX > startX) : i;
        startX = null;
      }
      const r = stage.getBoundingClientRect();
      setSplit(dragged, (e.clientX - r.left) / r.width);
    });
    h.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: -0.01, ArrowRight: 0.01 }[e.key];
      if (!d) return;
      e.preventDefault();
      e.stopPropagation();
      setSplit(i, state.splits[i] + d);
    });
  });

  function pills(id, items, isOn, onPick) {
    const buttons = items.map(([key, text]) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'pill';
      b.textContent = text;
      b.addEventListener('click', () => { onPick(key); update(); });
      el(id).append(b);
      return b;
    });
    const update = () => buttons.forEach((b, i) => b.setAttribute('aria-pressed', isOn(items[i][0])));
    update();
  }
  // Ours is always on the right; the choice is what it is compared with.
  const pairs = [[['point', 'ours'], 'Point sampling'], [['ssaa', 'ours'], '2×2 supersampling'], [['point', 'ssaa', 'ours'], 'Both']];
  state.shown = pairs[0][0];
  pills('compare', pairs, (on) => on === state.shown, (on) => {
    state.shown = on;
    state.splits = on.length === 2 ? [1 / 2] : [1 / 3, 2 / 3];
    placeSliders();
  });
  pills('resolution', [[1, '1'], [2, '1/2'], [4, '1/4'], [8, '1/8']], (s) => s === state.scale, (s) => { state.scale = s; stale = true; });
  function setBackground(white) { state.white = white; repaint = true; }   // from the model's cfg_args
  el('previous').addEventListener('click', () => goToView(viewIndex - 1));
  el('next').addEventListener('click', () => goToView(viewIndex + 1));
  window.addEventListener('resize', placeSliders);
  placeSliders();

  // ?model=<url>&cameras=<url> opens a hosted model; without them the page opens the demo.
  async function download(url, progress) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + ': ' + r.status);
    if (!progress) return r.blob();
    const size = +r.headers.get('content-length'), parts = [];
    let loaded = 0;
    for (const reader = r.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) return new Blob(parts);
      parts.push(value);
      loaded += value.length;
      progress(size ? Math.min(99, Math.floor(100 * loaded / size)) + '%' : Math.round(loaded / 1e6) + ' MB');
    }
  }
  const query = new URLSearchParams(location.search), demo = !query.get('model');
  const model = query.get('model') || DEMO.model, cameras = demo ? DEMO.cameras : query.get('cameras');
  note('Loading');
  Promise.all([download(model, (done) => note('Loading ' + (demo ? DEMO.name : model) + ': ' + done)), cameras && download(cameras)])
    .then(async ([file, list]) => {
      await open([{ path: model, file }, ...(list ? [{ path: 'cameras.json', file: list }] : [])]);
      if (!demo || !scene) return;
      el('model').textContent = 'Demo: ' + DEMO.name;
      el('demo-info').hidden = false;
      el('demo-info').textContent = DEMO.about;
    }, (err) => note('Could not download the model: ' + err.message, true));
  requestAnimationFrame(frame);
})();

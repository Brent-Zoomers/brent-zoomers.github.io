// Minimal WebGL2 Gaussian splat renderer for the progressive preview.
// Same projection as 3DGS (EWA covariance + 0.3 px low-pass, 3 sigma quads), colours
// from the degree-0 spherical harmonics only. Splats are blended back to front.
// Optional split view: the left half shows ordering A, the right half ordering B.

const VS = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform highp sampler2D u_data;
uniform mat4 u_view;          // world -> camera (COLMAP axes: x right, y down, z forward)
uniform vec2 u_focal;         // pixels
uniform vec2 u_size;          // viewport in pixels
in vec2 a_corner;
in uint a_index;
out vec3 v_color; out float v_opacity; out vec2 v_uv;
ivec2 texel(uint t) { return ivec2(int(t & 4095u), int(t >> 12u)); }
void main() {
  uint b = a_index * 4u;
  vec4 t0 = texelFetch(u_data, texel(b), 0);
  vec4 t1 = texelFetch(u_data, texel(b + 1u), 0);
  vec4 t2 = texelFetch(u_data, texel(b + 2u), 0);
  vec4 t3 = texelFetch(u_data, texel(b + 3u), 0);
  vec4 cam = u_view * vec4(t0.xyz, 1.0);
  if (cam.z <= 0.2) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  mat3 S = mat3(t1.x, t1.y, t1.z,  t1.y, t1.w, t2.x,  t1.z, t2.x, t2.y);
  vec2 lim = 1.3 * 0.5 * u_size / u_focal;
  vec2 tc = clamp(cam.xy / cam.z, -lim, lim) * cam.z;
  float iz = 1.0 / cam.z;
  mat3 J = mat3(u_focal.x * iz, 0.0, 0.0,
                0.0, u_focal.y * iz, 0.0,
                -u_focal.x * tc.x * iz * iz, -u_focal.y * tc.y * iz * iz, 0.0);
  mat3 T = J * mat3(u_view);
  mat3 C = T * S * transpose(T);
  float a = C[0][0] + 0.3, bb = C[0][1], c = C[1][1] + 0.3;
  float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), bb));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 e1 = abs(bb) > 1e-12 ? normalize(vec2(bb, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 e2 = vec2(-e1.y, e1.x);
  vec2 centre = u_focal * cam.xy * iz;
  vec2 p = centre + a_corner.x * 3.0 * sqrt(l1) * e1 + a_corner.y * 3.0 * sqrt(l2) * e2;
  gl_Position = vec4(2.0 * p.x / u_size.x, -2.0 * p.y / u_size.y, 0.0, 1.0);
  v_uv = a_corner * 3.0;
  v_color = t3.rgb; v_opacity = t0.w;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 v_color; in float v_opacity; in vec2 v_uv;
out vec4 frag;
void main() {
  float alpha = min(0.99, v_opacity * exp(-0.5 * dot(v_uv, v_uv)));
  if (alpha < 1.0 / 255.0) discard;
  frag = vec4(v_color * alpha, alpha);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

export class SplatViewer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, premultipliedAlpha: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.gl = gl; this.canvas = canvas;
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.u = {};
    for (const n of ["u_data", "u_view", "u_focal", "u_size"]) this.u[n] = gl.getUniformLocation(prog, n);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const ac = gl.getAttribLocation(prog, "a_corner");
    gl.enableVertexAttribArray(ac);
    gl.vertexAttribPointer(ac, 2, gl.FLOAT, false, 0, 0);
    this.aIndex = gl.getAttribLocation(prog, "a_index");
    this.buffers = { A: gl.createBuffer(), B: gl.createBuffer() };
    this.counts = { A: 0, B: 0 };
    this.background = [0, 0, 0];
  }

  setSplats(ply) {
    const gl = this.gl, n = ply.count, texels = 4 * n;
    const rows = Math.ceil(texels / 4096);
    if (rows > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error("too many splats for this GPU's texture size");
    const data = new Float32Array(4096 * rows * 4);
    for (let i = 0; i < n; i++) {
      const o = 16 * i, c = 6 * i;
      data[o] = ply.pos[3 * i]; data[o + 1] = ply.pos[3 * i + 1]; data[o + 2] = ply.pos[3 * i + 2]; data[o + 3] = ply.opa[i];
      data[o + 4] = ply.cov[c]; data[o + 5] = ply.cov[c + 1]; data[o + 6] = ply.cov[c + 2]; data[o + 7] = ply.cov[c + 3];
      data[o + 8] = ply.cov[c + 4]; data[o + 9] = ply.cov[c + 5];
      data[o + 12] = ply.color[3 * i]; data[o + 13] = ply.color[3 * i + 1]; data[o + 14] = ply.color[3 * i + 2];
    }
    if (this.tex) gl.deleteTexture(this.tex);
    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4096, rows, 0, gl.RGBA, gl.FLOAT, data);
  }

  setIndices(slot, indices) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[slot]);
    gl.bufferData(gl.ARRAY_BUFFER, indices, gl.DYNAMIC_DRAW);
    this.counts[slot] = indices.length;
  }

  // cam: {R: [9] row-major world->camera, t: [3], fx, fy} for a viewport of the canvas size
  draw(cam, split) {
    const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
    gl.viewport(0, 0, W, H);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(...this.background, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const R = cam.R, t = cam.t;
    gl.uniformMatrix4fv(this.u.u_view, false, new Float32Array([
      R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0, t[0], t[1], t[2], 1]));
    gl.uniform2f(this.u.u_focal, cam.fx, cam.fy);
    gl.uniform2f(this.u.u_size, W, H);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(this.u.u_data, 0);
    gl.bindVertexArray(this.vao);
    const pass = (slot) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffers[slot]);
      gl.enableVertexAttribArray(this.aIndex);
      gl.vertexAttribIPointer(this.aIndex, 1, gl.UNSIGNED_INT, 0, 0);
      gl.vertexAttribDivisor(this.aIndex, 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.counts[slot]);
    };
    if (!split) { pass("A"); return; }
    gl.enable(gl.SCISSOR_TEST);
    const half = Math.floor(W / 2);
    gl.scissor(0, 0, half, H); pass("A");
    gl.scissor(half, 0, W - half, H); pass("B");
    gl.disable(gl.SCISSOR_TEST);
  }
}

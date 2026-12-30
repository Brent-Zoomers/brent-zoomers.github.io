// Views for the contribution pass: sampled ones when no poses are given, plus the
// camera overlay (frustums) used to inspect them and to leave views out by clicking.
import { cameraCenter } from "./cameras.js?v=6";

// Centre and radius of the main content. The smallest quarter of the opaque splats marks
// the detailed part of the scene: in unbounded captures the background is made of a few
// large splats far away, which would inflate a plain percentile of all splats.
export function sceneExtent(ply) {
  const n = ply.count, step = Math.max(1, Math.floor(n / 300000));
  const idx = [], size = [];
  for (let i = 0; i < n; i += step) {
    if (ply.opa[i] < 0.2) continue;
    idx.push(i);
    size.push(Math.max(ply.scale[3 * i], ply.scale[3 * i + 1], ply.scale[3 * i + 2]));
  }
  if (!idx.length) for (let i = 0; i < n; i += step) { idx.push(i); size.push(0); }
  const cut = quantile(size.slice(), 0.25);
  const sel = idx.filter((_, k) => size[k] <= cut);
  const centre = [0, 1, 2].map((a) => quantile(sel.map((i) => ply.pos[3 * i + a]), 0.5));
  const d = sel.map((i) => Math.hypot(ply.pos[3 * i] - centre[0], ply.pos[3 * i + 1] - centre[1], ply.pos[3 * i + 2] - centre[2]));
  const radius = 1.3 * quantile(d, 0.5) || 1;
  return { centre, radius };
}

function quantile(a, q) {
  if (!a.length) return 0;
  a.sort((x, y) => x - y);
  return a[Math.min(a.length - 1, Math.floor(q * a.length))];
}

export const UP_AXES = { "-y": [0, -1, 0], "+y": [0, 1, 0], "+z": [0, 0, 1], "-z": [0, 0, -1], "+x": [1, 0, 0], "-x": [-1, 0, 0] };

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// Camera at C looking at T, upright for the world direction `up` (COLMAP axes: x right, y down, z forward).
export function lookAt(C, T, up) {
  const f = norm([T[0] - C[0], T[1] - C[1], T[2] - C[2]]);
  let u = up;
  if (Math.abs(dot(f, u)) > 0.999) u = Math.abs(f[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const down = norm([0, 1, 2].map((k) => -u[k] + dot(u, f) * f[k]));
  const right = cross(down, f);
  const R = [...right, ...down, ...f];
  const t = [0, 1, 2].map((k) => -(R[3 * k] * C[0] + R[3 * k + 1] * C[1] + R[3 * k + 2] * C[2]));
  return { R, t };
}

// n directions on the Fibonacci sphere (or the upper half of it), cameras at `distance`
// from the centre looking at it, with a horizontal field of view of `fov` degrees.
export function fibonacciViews(ext, { n = 100, distance = 2, fov = 60, up = "-y", hemisphere = false, W = 1024, H = 768 } = {}) {
  const u = UP_AXES[up] || UP_AXES["-y"];
  const a = norm(cross(u, Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0])), b = cross(u, a);
  const golden = Math.PI * (3 - Math.sqrt(5)), dist = distance * ext.radius;
  const fx = W / 2 / Math.tan((fov * Math.PI) / 360);
  const out = [];
  for (let i = 0; i < n; i++) {
    const h = hemisphere ? 1 - (i + 0.5) / n : 1 - (2 * (i + 0.5)) / n;  // height along up
    const r = Math.sqrt(Math.max(0, 1 - h * h)), phi = i * golden;
    const d = [0, 1, 2].map((k) => h * u[k] + r * (Math.cos(phi) * a[k] + Math.sin(phi) * b[k]));
    const C = [0, 1, 2].map((k) => ext.centre[k] + dist * d[k]);
    const { R, t } = lookAt(C, ext.centre, u);
    out.push({ name: `sampled ${String(i + 1).padStart(3, "0")}`, W, H, fx, fy: fx, R, t, sampled: true });
  }
  return out;
}

// World-space frustum of a camera: apex plus the four image corners at depth `size`.
export function frustum(c, size) {
  const C = cameraCenter(c), R = c.R, hw = c.W / 2 / c.fx, hh = c.H / 2 / c.fy;
  const corner = (x, y) => [0, 1, 2].map((k) => C[k] + size * (R[k] * x + R[3 + k] * y + R[6 + k]));
  return { C, corners: [corner(-hw, -hh), corner(hw, -hh), corner(hw, hh), corner(-hw, hh)] };
}

// Project world points with the viewer camera (pixels of the canvas); null behind the camera.
function project(cam, W, H, p, near) {
  const R = cam.R, t = cam.t;
  const z = R[6] * p[0] + R[7] * p[1] + R[8] * p[2] + t[2];
  if (z < near) return null;
  const x = R[0] * p[0] + R[1] * p[1] + R[2] * p[2] + t[0], y = R[3] * p[0] + R[4] * p[1] + R[5] * p[2] + t[1];
  return [cam.fx * (x / z) + W / 2, cam.fy * (y / z) + H / 2];
}

export const VIEW_COLORS = { used: "#ffd23f", off: "#ff4d4d", skipped: "rgba(170,170,170,0.55)", hover: "#ffffff" };

// Draw every camera on a 2D canvas over the splats. status[i] is "used", "off" or "skipped".
// Returns the projected apexes, for picking.
export function drawCameras(ctx, cam, cameras, status, size, hover) {
  const W = ctx.canvas.width, H = ctx.canvas.height, near = 1e-3 * size;
  ctx.clearRect(0, 0, W, H);
  const dpr = W / (ctx.canvas.clientWidth || W);
  const apex = new Array(cameras.length).fill(null);
  const one = (i, col, width, dot) => {
    const f = frustum(cameras[i], size);
    const a = project(cam, W, H, f.C, near);
    const q = f.corners.map((p) => project(cam, W, H, p, near));
    apex[i] = a;
    ctx.strokeStyle = col;
    ctx.lineWidth = width * dpr;
    ctx.beginPath();
    for (let k = 0; k < 4; k++) {
      const r = q[(k + 1) % 4];
      if (a && q[k]) { ctx.moveTo(a[0], a[1]); ctx.lineTo(q[k][0], q[k][1]); }
      if (q[k] && r) { ctx.moveTo(q[k][0], q[k][1]); ctx.lineTo(r[0], r[1]); }
    }
    ctx.stroke();
    if (!a) return;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(a[0], a[1], dot * dpr, 0, 2 * Math.PI);
    ctx.fill();
    if (status[i] === "off") {  // a cross through views that were switched off
      const s = 5 * dpr;
      ctx.beginPath(); ctx.moveTo(a[0] - s, a[1] - s); ctx.lineTo(a[0] + s, a[1] + s);
      ctx.moveTo(a[0] + s, a[1] - s); ctx.lineTo(a[0] - s, a[1] + s); ctx.stroke();
    }
  };
  // the views switched off by hand on top of the others, the hovered one last
  for (const kind of ["used", "skipped", "off"])
    for (let i = 0; i < cameras.length; i++)
      if (status[i] === kind && i !== hover) one(i, VIEW_COLORS[kind], kind === "skipped" ? 1 : 1.5, 3.5);
  if (hover >= 0 && hover < cameras.length) one(hover, VIEW_COLORS.hover, 2.5, 5);
  return apex;
}

// Nearest projected camera to canvas pixel (x, y) within `radius` pixels, or -1.
export function pick(apex, x, y, radius) {
  let best = -1, bd = radius * radius;
  for (let i = 0; i < apex.length; i++) {
    const a = apex[i];
    if (!a) continue;
    const d = (a[0] - x) ** 2 + (a[1] - y) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

// The cameras' average up direction.
export function averageUp(cameras) {
  const u = [0, 0, 0];
  for (const cam of cameras) for (let k = 0; k < 3; k++) u[k] -= cam.R[3 + k];
  return Math.hypot(...u) > 1e-6 ? norm(u) : [0, -1, 0];
}

// A camera outside the whole rig, looking at the scene centre from above at an angle,
// so that every view in `cameras` is on screen. `u` is the scene's up direction.
export function overviewCamera(ext, cameras, u, W = 1000, H = 625) {
  const c = ext.centre;
  let mean = [0, 0, 0], reach = ext.radius;
  for (const cam of cameras) {
    const C = cameraCenter(cam);
    for (let k = 0; k < 3; k++) mean[k] += (C[k] - c[k]) / cameras.length;
    reach = Math.max(reach, Math.hypot(C[0] - c[0], C[1] - c[1], C[2] - c[2]));
  }
  // horizontal part: towards where the cameras are on average, else any direction
  let h = [0, 1, 2].map((k) => mean[k] - dot(mean, u) * u[k]);
  if (Math.hypot(...h) < 0.05 * reach) h = cross(u, Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
  h = norm(h);
  const d = norm([0, 1, 2].map((k) => h[k] + 0.8 * u[k]));  // about 39 degrees above the horizon
  const fov = 50, fx = W / 2 / Math.tan((fov * Math.PI) / 360);
  const dist = (1.15 * reach) / Math.sin((fov * Math.PI) / 360 * (H / W));
  const C = [0, 1, 2].map((k) => c[k] + dist * d[k]);
  return { name: "overview", W, H, fx, fy: fx, ...lookAt(C, c, u) };
}

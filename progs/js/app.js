// PRoGS web tool: everything runs locally in the browser; no file is uploaded.
import { parsePly, orderedPlyBlob, orderedSplatBlob } from "./ply.js?v=6";
import { parseCamerasJson, parseColmapText, parseColmapBinary, cameraCenter } from "./cameras.js?v=6";
import { progsOrder, octreeOrder, antimatterOrder, distanceOrder } from "./ordering.js?v=6";
import { SplatViewer } from "./viewer.js?v=7";
import { GpuContribution, warmUp } from "./gpu_contrib.js?v=6";
import { sceneExtent, fibonacciViews, drawCameras, pick, overviewCamera, averageUp, UP_AXES } from "./views.js?v=7";

const $ = (id) => document.getElementById(id);
const LABELS = { progs: "PRoGS", progs_octree: "PRoGS + octree", antimatter: "antimatter15 (volume × opacity)", distance: "GaussianSplats3D (distance)", file: "file order" };
const SOFTWARE = new URLSearchParams(location.search).get("webgpu") === "fallback";  // for tests
const state = { ply: null, cameras: null, orders: {}, contrib: null, viewer: null, cam: null, playing: false, measuring: false,
  loaded: 0.1, paused: false, poses: null, sampled: null, off: { poses: new Set(), sampled: new Set() }, ext: null, apex: [], hover: -1, stageAt: null, viewStatus: [] };

function status(msg, isError = false) {
  const el = $("status");
  el.textContent = msg;
  el.classList.toggle("is-error", isError);
}
const fmtCount = (n) => n.toLocaleString("en-US");
const fmtMB = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + " MB";

// ---------------------------------------------------------------- loading
async function readFiles(files) {
  const byName = {};
  for (const f of files) byName[f.name.toLowerCase()] = f;
  const plyFile = files.find((f) => f.name.toLowerCase().endsWith(".ply"));
  let cams = null;
  try {
    if (plyFile) {
      status(`Reading ${plyFile.name} …`);
      warmUp(SOFTWARE);
      await new Promise((r) => setTimeout(r, 20));
      state.ply = parsePly(await plyFile.arrayBuffer());
      state.orders = { file: identity(state.ply.count) };
      state.contrib = null;
      state.ext = sceneExtent(state.ply);
      state.off.sampled.clear();
      $("ply-info").textContent = `${plyFile.name}: ${fmtCount(state.ply.count)} Gaussians, ${fmtMB(plyFile.size)}`;
    }
    if (byName["cameras.json"]) cams = parseCamerasJson(await byName["cameras.json"].text());
    else if (byName["cameras.txt"] && byName["images.txt"])
      cams = parseColmapText(await byName["cameras.txt"].text(), await byName["images.txt"].text());
    else if (byName["cameras.bin"] && byName["images.bin"])
      cams = parseColmapBinary(await byName["cameras.bin"].arrayBuffer(), await byName["images.bin"].arrayBuffer());
    else if (byName["cameras.txt"] || byName["images.txt"] || byName["cameras.bin"] || byName["images.bin"])
      throw new Error("COLMAP poses need both cameras and images (.txt or .bin)");
    if (cams) {
      state.poses = cams;
      state.off.poses.clear();
      $("view-source").value = "poses";
      $("cam-info").textContent = `${cams.length} cameras`;
    }
  } catch (e) {
    status(e.message, true);
    return;
  }
  if (plyFile && state.ply) setupBaselines();
  else if (state.viewer && cams) { refreshViews(); showOverview(); }
  updateReady();
}

function identity(n) { const a = new Uint32Array(n); for (let i = 0; i < n; i++) a[i] = i; return a; }

function updateReady() {
  const ok = !!state.ply;
  $("compute").disabled = !ok;
  if (!state.ply && state.poses) status("Now add the trained Gaussians (.ply).");
  else if (ok && !state.contrib)
    status(state.poses ? "Ready. Check the views in step 2, then compute the PRoGS order."
                       : "Ready. Without camera poses the tool samples views around the scene: check them in step 2, then compute the PRoGS order.");
}

// ---------------------------------------------------------------- views
function source() { return state.poses && $("view-source").value === "poses" ? "poses" : "sampled"; }

function regenSampled() {
  if (!state.ext) return;
  const n = Math.max(1, Math.min(2000, parseInt($("sample-n").value) || 100));
  state.sampled = fibonacciViews(state.ext, {
    n, distance: parseFloat($("sample-dist").value) || 2, fov: parseFloat($("sample-fov").value) || 60,
    up: $("sample-up").value, hemisphere: $("sample-half").checked,
  });
  for (const i of [...state.off.sampled]) if (i >= n) state.off.sampled.delete(i);
}

// The active camera list, and per camera whether the contribution pass uses it.
function refreshViews() {
  const src = source();
  $("view-source-wrap").hidden = !state.poses;
  $("view-source").value = src;
  $("sample-half-wrap").hidden = src !== "sampled";
  $("exclude-test").disabled = src !== "poses";
  if (src === "sampled") regenSampled();
  const list = src === "poses" ? state.poses : state.sampled, off = state.off[src];
  state.cameras = list;
  // the same steps as trainViews: switched off by the user, test views, then the view limit
  const st = list.map((_, i) => (off.has(i) ? "off" : "skipped"));
  let cand = list.map((_, i) => i).filter((i) => !off.has(i));
  if (src === "poses" && $("exclude-test").checked) {
    const byName = list.map((_, i) => i).sort((a, b) => (list[a].name < list[b].name ? -1 : list[a].name > list[b].name ? 1 : 0));
    const test = new Set(byName.filter((_, k) => k % 8 === 0));
    cand = cand.filter((i) => !test.has(i));
  }
  const maxViews = parseInt($("max-views").value) || cand.length;
  if (cand.length > maxViews) { const step = cand.length / maxViews; cand = Array.from({ length: maxViews }, (_, k) => cand[Math.floor(k * step)]); }
  for (const i of cand) st[i] = "used";
  state.viewStatus = st;
  state.used = cand;
  const nOff = off.size, nSkip = list.length - cand.length - nOff;
  $("view-info").textContent = `${cand.length} of ${list.length} cameras used` +
    (nOff ? ` · ${nOff} left out` : "") + (nSkip ? ` · ${nSkip} skipped by the settings` : "");
  $("view-info").classList.toggle("is-error", cand.length === 0);
  // frustum size: a tenth of the typical distance from the cameras to the scene centre
  const d = list.map((c) => { const C = cameraCenter(c); return Math.hypot(C[0] - state.ext.centre[0], C[1] - state.ext.centre[1], C[2] - state.ext.centre[2]); }).sort((a, b) => a - b);
  state.frustumSize = 0.1 * (d[Math.floor(d.length / 2)] || state.ext.radius);
  drawOverlay();
}

function toggleView(i) {
  const off = state.off[source()];
  if (off.has(i)) off.delete(i); else off.add(i);
  refreshViews();
  showHover(i);
}

function overlayOn() { return state.stageAt === "views"; }
function splitOn() { return state.stageAt !== "views" && !!state.orders[$("order-b").value]; }

function drawOverlay() {
  const cam = state.viewer?.shown;  // the overlay belongs to the picture below it
  const ov = $("overlay"), ctx = ov.getContext("2d"), on = cam && state.cameras && overlayOn();
  if (!on) { if (state.apex.length) ctx.clearRect(0, 0, ov.width, ov.height); state.apex = []; return; }
  if (ov.width !== cam.W || ov.height !== cam.H) { ov.width = cam.W; ov.height = cam.H; }
  state.apex = drawCameras(ctx, cam, state.cameras, state.viewStatus, state.frustumSize, state.hover);
}

const STATUS_TEXT = { used: "used (click to leave it out)", off: "left out (click to use it)", skipped: "skipped by the settings" };
function showHover(i) {
  state.hover = i;
  const tag = $("hover-tag");
  tag.hidden = i < 0;
  if (i >= 0) tag.textContent = `${state.cameras[i].name}: ${STATUS_TEXT[state.viewStatus[i]]}`;
  $("canvas").style.cursor = i >= 0 ? "pointer" : "";
  drawOverlay();
}

function pickAt(e) {
  if (!overlayOn() || !state.apex.length) return -1;
  const r = $("canvas").getBoundingClientRect(), k = $("overlay").width / r.width;
  return pick(state.apex, (e.clientX - r.left) * k, (e.clientY - r.top) * k, 12 * k);
}

// The one viewer moves into the step that uses it: step 2 shows every splat and the cameras,
// step 4 the progressive loading.
function placeStage(where) {
  state.stageAt = where;
  state.stageEl = state.stageEl || $("stage");  // emptying its slot detaches it from the document
  for (const w of ["views", "preview"]) {
    const slot = $("slot-" + w);
    slot.innerHTML = "";
    if (w === where) slot.appendChild(state.stageEl);
    else {
      const b = document.createElement("button");
      b.className = "button secondary stage-away"; b.type = "button";
      b.textContent = w === "views" ? "Show the viewer here to check the views" : "Show the viewer here";
      b.addEventListener("click", () => placeStage(w));
      slot.appendChild(b);
    }
  }
  $("legend-views").hidden = where !== "views";
  if (state.cam) fitCanvas();  // the slot may be wider or narrower
  showHover(-1);
  show();
}

function setupBaselines() {
  const p = state.ply;
  state.orders.antimatter = antimatterOrder(p.logVol, p.opa);
  state.orders.distance = distanceOrder(p.pos);
  initViewer();
}

// ---------------------------------------------------------------- contribution
function trainViews() {
  refreshViews();
  const cams = state.used.map((i) => state.cameras[i]);
  const width = parseInt($("render-width").value) || 0;
  return cams.map((c) => {
    // downscale like the 3DGS loader: integer size, each axis keeps its field of view
    const scale = width > 0 && c.W > width ? c.W / width : 1;
    const W = Math.trunc(c.W / scale), H = Math.trunc(c.H / scale);
    return { R: c.R, t: c.t, fx: (c.fx * W) / c.W, fy: (c.fy * H) / c.H, W, H };
  });
}

// Scores on the graphics card, null if that does not work here. The viewer goes first: no new work while the camera moves.
async function scoresOnGpu(views, K, progress) {
  let gpu = null;
  try {
    gpu = await GpuContribution.create(state.ply, SOFTWARE);
    if (!gpu) return null;
    const name = [gpu.info.vendor, gpu.info.architecture].filter(Boolean).join(" "), where = `the GPU${name && ` (${name})`}`;
    const pause = async () => { while (performance.now() - state.viewer?.moved < 300) await new Promise((r) => setTimeout(r, 100)); };
    return { total: await gpu.run(views, K, (done) => progress(done, where), pause), where };
  } catch (e) {
    console.warn("PRoGS on the GPU failed:", e);
    return null;
  } finally {
    gpu?.destroy();
  }
}

// Scores on the processor, on at most half of its cores so that the computer stays usable.
function scoresOnCpu(views, K, progress) {
  const { count, pos, rot, scale, opa } = state.ply;
  const cores = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) >> 1, views.length, Math.floor(2e9 / (130 * count))));
  const total = new Float64Array(count), where = `${cores} processor core${cores > 1 ? "s" : ""}`;
  let next = 0, done = 0, finished = 0;
  return new Promise((resolve, reject) => {
    for (let w = 0; w < cores; w++) {
      const worker = new Worker(new URL("./contrib_worker.js?v=6", import.meta.url));
      worker.onerror = (e) => reject(new Error("a worker failed: " + e.message));
      worker.onmessage = ({ data }) => {
        if (data.type === "result") {
          for (let i = 0; i < count; i++) total[i] += data.contrib[i];
          worker.terminate();
          if (++finished === cores) resolve({ total, where });
          return;
        }
        if (data.type === "done") progress(++done, where);
        worker.postMessage(next < views.length ? { type: "view", view: views[next++] } : { type: "finish" });
      };
      worker.postMessage({ type: "init", pos, rot, scale, opa, K });
    }
  });
}

async function computeContribution() {
  const p = state.ply, views = trainViews(), K = parseInt($("topk").value);
  if (!(K >= 0 && K <= 32)) { status("K must be between 0 and 32", true); return; }
  if (!views.length) { status("Every view is left out: switch some back on in step 2.", true); return; }
  $("compute").disabled = true;
  $("progress").hidden = false;
  $("progress").value = 0;
  status("Starting …");
  await new Promise((r) => setTimeout(r, 20));
  let t0 = performance.now(), last = 0, hint = "", result = null;
  const progress = (done, where) => {
    const now = performance.now(), secs = (now - t0) / 1000;
    if (now - last < 100 && done < views.length) return;
    last = now;
    $("progress").value = done / views.length;
    status(`Rendered ${done} of ${views.length} views at ${views[0].W}×${views[0].H} on ${where} · ${secs.toFixed(0)} s · about ${((secs / done) * (views.length - done)).toFixed(0)} s left${hint}`);
  };
  const useGpu = $("use-gpu").checked;
  if (useGpu) result = await scoresOnGpu(views, K, progress);
  if (!result) {
    if (useGpu) hint = navigator.gpu ? ". The GPU could not do this, so the processor does it, which is much slower." : ". This browser has no WebGPU, so the processor does the work. A recent Chrome or Edge is much faster.";
    t0 = performance.now();
    try { result = await scoresOnCpu(views, K, progress); }
    catch (e) { status(e.message, true); $("compute").disabled = false; return; }
  }
  const total = state.contrib = result.total;
  status("Sorting …");
  await new Promise((r) => setTimeout(r, 20));
  state.orders.progs = progsOrder(total);
  state.orders.progs_octree = octreeOrder(p.pos, total, parseInt($("octree-depth").value) || 3, 100);
  let zero = 0;
  for (let i = 0; i < total.length; i++) if (total[i] === 0) zero++;
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  status(`Done in ${secs} s: ${views.length} views at ${views[0].W}×${views[0].H} on ${result.where}. ${fmtCount(zero)} Gaussians (${((100 * zero) / p.count).toFixed(1)}%) never reach the top ${K} of any pixel and come last.`);
  $("compute").disabled = false;
  $("progress").hidden = true;
  fillOrderSelects();
  $("order-a").value = "progs";
  $("order-b").value = "antimatter";
  $("download-order").value = "progs";
  $("preview").hidden = false;
  $("download").disabled = false;
  $("download-contrib").disabled = false;
  $("measure").disabled = false;
  placeStage("preview");
  setCameraFromList(state.used[0]);  // compare from one of the views the order was made for
}

// ---------------------------------------------------------------- preview
function initViewer() {
  if (!state.viewer) {
    try { state.viewer = new SplatViewer($("canvas"), drawOverlay); }
    catch (e) { status("Preview unavailable: " + e.message, true); return; }
    attachControls();
    if (new URLSearchParams(location.search).has("stats")) showStats(state.viewer);
  }
  state.viewer.setSplats(state.ply);
  fillOrderSelects();
  $("order-a").value = "file";  // until there is a PRoGS order
  $("order-b").value = "antimatter";
  $("preview").hidden = false;
  $("views-step").hidden = false;
  $("compute-step").hidden = false;
  $("scene-radius").textContent = state.ext.radius.toPrecision(3);
  state.cameras = null;
  refreshViews();
  placeStage("views");
  showOverview();
}

// index.html?stats shows how fast the viewer runs and on which graphics card
function showStats(viewer) {
  const { gl } = viewer, info = gl.getExtension("WEBGL_debug_renderer_info"), tag = document.createElement("p");
  const card = gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  tag.style.cssText = "margin: 0; padding: 6px 240px 6px 10px; color: #fff; font-size: 0.8rem";  // the buttons are on the right
  $("stage").append(tag);
  let last = 0;
  setInterval(() => {
    const { pictures, list, drawn, small, canvas } = viewer, size = drawn < 1 && small ? small : { W: canvas.width, H: canvas.height };
    tag.textContent = `${pictures > last ? pictures - last + " pictures/s" : "standing still"} · ${fmtCount(list ? list.n : 0)} splats · ` +
      `${size.W}×${size.H} pixels · sorting ${Math.round(list ? list.time : 0)} ms · ${card}`;
    last = pictures;
  }, 1000);
}

function fillOrderSelects() {
  for (const id of ["order-a", "order-b", "download-order"]) {
    const sel = $(id), keep = sel.value;
    sel.innerHTML = "";
    const keys = ["progs", "progs_octree", "antimatter", "distance", "file"].filter((k) => state.orders[k]);
    if (id === "order-b") keys.push("none");
    for (const key of keys) {
      const o = document.createElement("option");
      o.value = key; o.textContent = key === "none" ? "nothing (full width)" : LABELS[key];
      sel.appendChild(o);
    }
    if (keep && state.orders[keep]) sel.value = keep;
  }
  $("download").disabled = !state.ply;
}

// Fits the viewer into its slot. The pose stays, the focal length follows the size.
function fitCanvas() {
  const { given, cam } = state, maxW = (state.stageEl || $("stage")).clientWidth || $("canvas-wrap").parentElement.clientWidth;
  if (!maxW) return;  // not on the page at the moment
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.min(maxW, 1000), cssH = Math.round((cssW * given.H) / given.W);
  for (const id of ["canvas", "overlay", "canvas-wrap"]) Object.assign($(id).style, { width: cssW + "px", height: cssH + "px" });
  const W = Math.round(cssW * dpr), H = Math.round(cssH * dpr);
  Object.assign(cam, { fx: (given.fx * W) / given.W, fy: (given.fy * H) / given.H, W, H });
}

// The direction that is up in the scene: the chosen axis for sampled views, otherwise the cameras' average.
const sceneUp = () => (source() === "sampled" ? UP_AXES[$("sample-up").value] : averageUp(state.cameras));

function showOverview() {
  setCamera(overviewCamera(state.ext, state.cameras, sceneUp()));
  const C = cameraCenter(state.cam), c = state.ext.centre;  // orbit around the scene centre
  state.target = [...c];
  state.orbitDist = Math.hypot(C[0] - c[0], C[1] - c[1], C[2] - c[2]);
}

function setCameraFromList(k) {
  const list = state.cameras && state.cameras.length ? state.cameras : null;
  setCamera(list ? list[k] : defaultCamera());
}

function setCamera(c) {
  state.given = c;
  state.cam = { R: [...c.R], t: [...c.t], fx: c.fx, fy: c.fy, W: c.W, H: c.H };
  fitCanvas();
  state.target = orbitTarget(state.cam);
  state.up = sceneUp();
  show();
}

// Without poses: look at the centroid from outside the bounding box.
function defaultCamera() {
  const p = state.ply.pos, n = state.ply.count, c = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) c[k] += p[3 * i + k] / n;
  let r = 0;
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 10000))) r = Math.max(r, Math.hypot(p[3 * i] - c[0], p[3 * i + 1] - c[1], p[3 * i + 2] - c[2]));
  const C = [c[0], c[1], c[2] - 1.5 * r];
  return { W: 1000, H: 625, fx: 900, fy: 900, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [-C[0], -C[1], -C[2]] };
}

function orbitTarget(cam) {
  const p = state.ply.pos, n = state.ply.count, R = cam.R, t = cam.t, depths = [];
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 20000))) {
    const z = R[6] * p[3 * i] + R[7] * p[3 * i + 1] + R[8] * p[3 * i + 2] + t[2];
    if (z > 0.2) depths.push(z);
  }
  depths.sort((a, b) => a - b);
  const d = depths.length ? depths[Math.floor(depths.length / 2)] : 1;
  const C = cameraCenter(cam);
  state.orbitDist = d;
  return [C[0] + R[6] * d, C[1] + R[7] * d, C[2] + R[8] * d];
}

function rotation(axis, angle) {
  const [x, y, z] = axis, n = Math.hypot(x, y, z) || 1, a = x / n, b = y / n, c = z / n;
  const co = Math.cos(angle), s = Math.sin(angle), v = 1 - co;
  return [co + a * a * v, a * b * v - c * s, a * c * v + b * s,
          b * a * v + c * s, co + b * b * v, b * c * v - a * s,
          c * a * v - b * s, c * b * v + a * s, co + c * c * v];
}
const mul3 = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];

function setPose(R, C) {
  state.cam.R = R;
  state.cam.t = [0, 1, 2].map((k) => -(R[3 * k] * C[0] + R[3 * k + 1] * C[1] + R[3 * k + 2] * C[2]));
}

// Turns the camera around an axis through a point.
function turn(axis, angle, point) {
  const { R } = state.cam, M = rotation(axis, angle), from = cameraCenter(state.cam).map((v, k) => v - point[k]);
  setPose([0, 3, 6].flatMap((i) => mul3(M, R.slice(i, i + 3))), mul3(M, from).map((v, k) => v + point[k]));
}

// Around the target: sideways around the up direction, so that the ground stays level; up and down as far as the poles.
function orbit(dx, dy) {
  const { target, up } = state, from = cameraCenter(state.cam).map((v, k) => v - target[k]);
  const height = Math.asin(Math.max(-1, Math.min(1, (from[0] * up[0] + from[1] * up[1] + from[2] * up[2]) / (Math.hypot(...from) || 1))));
  const limit = Math.max(1.5, Math.abs(height)), next = Math.max(-limit, Math.min(limit, height + dy * 0.005));
  turn(up, -dx * 0.005, target);
  turn(state.cam.R.slice(0, 3), height - next, target);
}

// Rotates the picture, to the left for positive angles. The up direction rotates with it: this straightens a tilted scene.
function roll(angle) {
  const forward = state.cam.R.slice(6);
  turn(forward, angle, cameraCenter(state.cam));
  state.up = mul3(rotation(forward, angle), state.up);
}

function pan(dx, dy) {
  const cam = state.cam, C = cameraCenter(cam), s = state.orbitDist / cam.fx, R = cam.R;
  const d = [0, 1, 2].map((k) => -(R[k] * dx + R[3 + k] * dy) * s);
  state.target = state.target.map((v, k) => v + d[k]);
  setPose(R, C.map((v, k) => v + d[k]));
}

function dolly(f) {
  const C = cameraCenter(state.cam), T = state.target;
  state.orbitDist *= f;
  setPose(state.cam.R, T.map((v, k) => v + (C[k] - v) * f));
}

function attachControls() {
  const canvas = $("canvas");
  let drag = null;
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, pan: e.button !== 0 || e.shiftKey, moved: false }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerup", (e) => {
    const click = drag && !drag.moved && e.button === 0;
    drag = null;
    if (click) { const i = pickAt(e); if (i >= 0) toggleView(i); }
  });
  canvas.addEventListener("dblclick", (e) => {
    const i = pickAt(e);  // the two clicks toggled the view twice: it is unchanged
    if (i >= 0) setCameraFromList(i);
  });
  canvas.addEventListener("pointerleave", () => { if (state.hover >= 0) showHover(-1); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) { const i = pickAt(e); if (i !== state.hover) showHover(i); return; }
    if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > 4) drag.moved = true;
    if (!drag.moved) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) pan(dx * 2, dy * 2); else orbit(dx, dy);
    show();
  });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); dolly(Math.exp(e.deltaY * 0.001)); show(); }, { passive: false });
  // Q and E rotate the picture to the left and to the right, as long as they are held down and the viewer is on the screen.
  const held = new Set();
  let last = 0;
  const step = (now) => {
    if (held.size === 1) { roll((held.has("q") ? 0.8 : -0.8) * Math.min(0.1, Math.max(0, now - last) / 1000)); show(); }
    last = now;
    if (held.size) requestAnimationFrame(step);
  };
  window.addEventListener("keydown", (e) => {
    const key = String(e.key).toLowerCase(), box = canvas.getBoundingClientRect();
    if ((key !== "q" && key !== "e") || e.ctrlKey || e.altKey || e.metaKey || document.activeElement?.type === "number") return;
    if (!state.cam || !box.height || box.bottom < 0 || box.top > window.innerHeight) return;
    e.preventDefault();
    if (!held.size) { last = performance.now(); requestAnimationFrame(step); }
    held.add(key);
  });
  window.addEventListener("keyup", (e) => held.delete(String(e.key).toLowerCase()));
  window.addEventListener("blur", () => held.clear());
  // the preview controls bring the viewer to step 4
  const toPreview = () => { if (state.stageAt !== "preview") placeStage("preview"); else show(); };
  for (const id of ["order-a", "order-b"]) $(id).addEventListener("change", toPreview);
  $("amount").addEventListener("input", () => { state.loaded = $("amount").value / 1000; updateAmountLabel(); toPreview(); });
  $("connection").addEventListener("change", () => { $("own-speed-wrap").hidden = $("connection").value !== "own"; updateAmountLabel(); });
  for (const id of ["own-speed", "download-format"]) $(id).addEventListener("change", updateAmountLabel);
  $("background").addEventListener("click", () => {
    const white = state.viewer.background[0] === 0;
    state.viewer.background = white ? [1, 1, 1] : [0, 0, 0];
    $("background").textContent = white ? "Black background" : "White background";
    show();
  });
  $("play").addEventListener("click", play);
  $("view-source").addEventListener("change", () => { refreshViews(); showOverview(); });
  $("overview").addEventListener("click", showOverview);
  $("sample-up").addEventListener("change", showOverview);
  for (const id of ["sample-n", "sample-dist", "sample-fov", "sample-up", "sample-half"])
    $(id).addEventListener("change", refreshViews);
  for (const id of ["max-views", "exclude-test"]) $(id).addEventListener("change", refreshViews);
  $("views-all").addEventListener("click", () => { state.off[source()].clear(); refreshViews(); });

  window.addEventListener("resize", () => {
    if (state.cam) { fitCanvas(); show(); }
  });
  updateAmountLabel();
}

// state.loaded is the share of the file that has arrived, 0..1
const shownCount = () => Math.max(1, Math.ceil(state.ply.count * state.loaded));
const splatBytes = () => ($("download-format").value === "ply" ? state.ply.stride : 32);
const megabits = () => Math.max(0.1, parseFloat($("connection").value === "own" ? $("own-speed").value : $("connection").value) || 0.1);
const seconds = (n) => (8 * n * splatBytes()) / (1e6 * megabits());
const fmtTime = (s) => (s < 10 ? s.toFixed(1) + " s" : s < 100 ? s.toFixed(0) + " s" : (s / 60).toFixed(1) + " min");

function updateAmountLabel() {
  if (!state.ply) return;
  const pc = 100 * state.loaded, n = shownCount();
  $("amount-label").textContent = `${pc < 1 ? pc.toFixed(2) : pc < 10 ? pc.toFixed(1) : pc.toFixed(0)}% · ${fmtCount(n)} splats · ` +
    `${fmtMB(n * splatBytes())} · ${fmtTime(seconds(n))} of ${fmtTime(seconds(state.ply.count))}`;
}

// Shows the scene from the current camera, with the chosen orders and the share that has arrived.
function show() {
  if (!state.viewer || !state.cam || state.measuring) return;
  const views = state.stageAt === "views", split = splitOn(), { orders, cam, ply } = state;
  const a = views ? "file" : $("order-a").value, b = $("order-b").value;
  $("label-a").textContent = views ? "all splats" : LABELS[a];
  $("label-b").textContent = split ? LABELS[b] : "";
  $("label-b").hidden = !split;
  state.viewer.show({ ...cam, dist: state.orbitDist }, split ? [orders[a], orders[b]] : [orders[a]], views ? ply.count : shownCount());
}

// Loads the scene at the speed of the chosen connection. Pause keeps the place; the slider moves it, also while playing.
function play() {
  if (state.playing) { state.playing = false; state.paused = true; $("play").textContent = "Play"; return; }
  if (!state.paused || state.loaded >= 1) state.loaded = 0;
  state.playing = true; state.paused = false; $("play").textContent = "Pause";
  if (state.stageAt !== "preview") placeStage("preview");
  let last = performance.now();
  const step = () => {
    if (!state.playing) return;
    const now = performance.now();
    state.loaded = Math.min(1, state.loaded + (now - last) / 1000 / seconds(state.ply.count));
    last = now;
    $("amount").value = Math.round(1000 * state.loaded);
    updateAmountLabel(); show();
    if (state.loaded < 1) requestAnimationFrame(step); else { state.playing = false; $("play").textContent = "Play"; }
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- quality on this view
async function measure() {
  $("measure").disabled = true;
  state.measuring = true;
  status("Measuring PSNR against the full model on this view …");
  try {
    drawChart(...await measurePsnr());
    status("Measured on the current view (PSNR in dB against all splats; higher is better).");
  } finally {
    $("measure").disabled = false;
    state.measuring = false;
    show();
  }
}

async function measurePsnr() {
  const keys = ["progs", "progs_octree", "antimatter", "distance"].filter((k) => state.orders[k]);
  const pcts = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90];
  const n = state.ply.count, cam = { ...state.cam }, picture = (key, count) => state.viewer.picture(cam, state.orders[key], count);
  const ref = await picture("file", n);
  const series = {};
  for (const key of keys) {
    series[key] = [];
    for (const p of pcts) {
      const img = await picture(key, Math.max(1, Math.ceil((n * p) / 100)));
      let se = 0;
      for (let i = 0; i < img.length; i += 4)
        for (let c = 0; c < 3; c++) { const d = (img[i + c] - ref[i + c]) / 255; se += d * d; }
      const mse = se / ((img.length / 4) * 3);
      series[key].push(mse === 0 ? 100 : Math.min(100, -10 * Math.log10(mse)));
    }
  }
  return [pcts, series];
}

function drawChart(pcts, series) {
  const W = 640, H = 300, L = 52, B = 40, T = 14, Rm = 16;
  const colors = { progs: "#1a5fb4", progs_octree: "#26a269", antimatter: "#c64600", distance: "#813d9c" };
  let lo = Infinity, hi = -Infinity;
  for (const v of Object.values(series)) for (const y of v) { lo = Math.min(lo, y); hi = Math.max(hi, y); }
  lo = Math.floor(lo / 5) * 5; hi = Math.ceil(hi / 5) * 5;
  const xs = (p) => L + (p / 100) * (W - L - Rm); // linear 0..100%
  const ys = (y) => T + (1 - (y - lo) / (hi - lo || 1)) * (H - T - B);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="PSNR against the share of splats loaded">`;
  for (let y = lo; y <= hi; y += 5) svg += `<line x1="${L}" x2="${W - Rm}" y1="${ys(y)}" y2="${ys(y)}" class="grid"/><text x="${L - 8}" y="${ys(y) + 4}" text-anchor="end">${y}</text>`;
  for (let p = 0; p <= 100; p += 10) svg += `<text x="${xs(p)}" y="${H - B + 18}" text-anchor="middle">${p}%</text>`;
  svg += `<text x="${(L + W - Rm) / 2}" y="${H - 4}" text-anchor="middle">splats loaded</text>`;
  svg += `<text x="14" y="${(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(T + H - B) / 2})">PSNR (dB)</text>`;
  for (const [key, v] of Object.entries(series)) {
    const pts = v.map((y, i) => `${xs(pcts[i])},${ys(y)}`).join(" ");
    svg += `<polyline points="${pts}" fill="none" stroke="${colors[key]}" stroke-width="2.5"/>`;
    v.forEach((y, i) => { svg += `<circle cx="${xs(pcts[i])}" cy="${ys(y)}" r="3" fill="${colors[key]}"><title>${LABELS[key]}: ${y.toFixed(2)} dB at ${pcts[i]}%</title></circle>`; });
  }
  svg += "</svg>";
  const legend = Object.keys(series).map((k) => `<span><i style="background:${colors[k]}"></i>${LABELS[k]}</span>`).join("");
  $("chart").innerHTML = svg + `<div class="legend">${legend}</div>`;
  $("chart").hidden = false;
}

// ---------------------------------------------------------------- downloads
function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

function download() {
  const key = $("download-order").value, order = state.orders[key];
  const n = $("download-partial").checked ? shownCount() : state.ply.count;
  const fmt = $("download-format").value;
  const suffix = n < state.ply.count ? `_first${n}` : "";
  if (fmt === "ply") save(orderedPlyBlob(state.ply, order, n), `${key}${suffix}.ply`);
  else save(orderedSplatBlob(state.ply, order, n), `${key}${suffix}.splat`);
}

// ---------------------------------------------------------------- wiring
$("files").addEventListener("change", (e) => readFiles([...e.target.files]));
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("is-over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("is-over"); readFiles([...e.dataTransfer.files]); });
$("compute").addEventListener("click", computeContribution);
$("measure").addEventListener("click", measure);
$("download").addEventListener("click", download);
$("download-contrib").addEventListener("click", () => {
  const f = new Float32Array(state.contrib.length);
  f.set(state.contrib);
  save(new Blob([f]), "progs_contribution_float32.bin");
});

// test hook for automated checks (tests/run_tool_test.py)
window.__progs = { state, trainViews, readFiles, computeContribution, measure, setCameraFromList, setCamera, showOverview, show, refreshViews, toggleView, placeStage };

// PRoGS web tool: everything runs locally in the browser; no file is uploaded.
import { parsePly, orderedPlyBlob, orderedSplatBlob } from "./ply.js";
import { parseCamerasJson, parseColmapText, parseColmapBinary, cameraCenter } from "./cameras.js";
import { progsOrder, octreeOrder, antimatterOrder, distanceOrder } from "./ordering.js";
import { SplatViewer } from "./viewer.js";
import { GpuContribution } from "./gpu_contrib.js";
import { sceneExtent, fibonacciViews, drawCameras, pick, overviewCamera, UP_AXES } from "./views.js";

const $ = (id) => document.getElementById(id);
const LABELS = { progs: "PRoGS", progs_octree: "PRoGS + octree", antimatter: "antimatter15 (volume × opacity)", distance: "GaussianSplats3D (distance)", file: "file order" };
const state = { ply: null, cameras: null, orders: {}, contrib: null, viewer: null, cam: null, seq: 0, pending: {}, playing: false, slotOf: {}, measuring: false,
  poses: null, sampled: null, off: { poses: new Set(), sampled: new Set() }, ext: null, apex: [], hover: -1, stageAt: null, viewStatus: [] };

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
  const ov = $("overlay"), cv = $("canvas");
  if (ov.width !== cv.width || ov.height !== cv.height) { ov.width = cv.width; ov.height = cv.height; }
  const ctx = ov.getContext("2d");
  if (!state.cam || !state.cameras || !overlayOn()) { ctx.clearRect(0, 0, ov.width, ov.height); state.apex = []; return; }
  state.apex = drawCameras(ctx, state.cam, state.cameras, state.viewStatus, state.frustumSize, state.hover);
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
  const cv = $("canvas"), r = cv.getBoundingClientRect(), k = cv.width / r.width;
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
  if (state.cam) {  // the slot may be wider or narrower: keep the pose, rescale the focal length
    const w0 = $("canvas").width;
    fitCanvas(state.camW || 1000, state.camH || 625);
    const s = $("canvas").width / (w0 || 1);
    state.cam.fx *= s; state.cam.fy *= s;
  }
  showHover(-1);
  requestSort();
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

async function computeContribution() {
  const p = state.ply, views = trainViews(), K = parseInt($("topk").value);
  if (!(K >= 0 && K <= 32)) { status("K must be between 0 and 32", true); return; }
  if (!views.length) { status("Every view is left out: switch some back on in step 2.", true); return; }
  $("compute").disabled = true;
  $("progress").hidden = false;
  // GPU blending (WebGPU) when available; the CPU workers then only project, sort and bin
  let gpu = null;
  if ($("use-gpu").checked) {
    try { gpu = await GpuContribution.create(p.count, new URLSearchParams(location.search).get("webgpu") === "fallback"); }
    catch (e) { gpu = null; }
  }
  state.gpuInfo = gpu ? gpu.info : null;
  const perWorker = 110 * p.count;
  const cores = Math.max(1, (navigator.hardwareConcurrency || 4) - 1);
  const nWorkers = Math.max(1, Math.min(cores, 8, views.length, Math.floor(2.5e9 / perWorker)));
  const where = gpu ? `the GPU (${[gpu.info.vendor, gpu.info.architecture].filter(Boolean).join(" ") || "WebGPU"}) and ${nWorkers} CPU worker${nWorkers > 1 ? "s" : ""}`
                    : `${nWorkers} CPU worker${nWorkers > 1 ? "s" : ""} (no WebGPU)`;
  status(`Rendering ${views.length} views at ${views[0].W}×${views[0].H} on ${where} …`);
  const t0 = performance.now();
  const total = new Float64Array(p.count);
  let next = 0, done = 0, sinceSync = 0;
  const progress = () => {
    done++;
    const el = (performance.now() - t0) / 1000, eta = (el / done) * (views.length - done);
    $("progress").value = done / views.length;
    status(`Rendered ${done} / ${views.length} views on ${where} · ${el.toFixed(0)} s elapsed · about ${eta.toFixed(0)} s left`);
  };
  await new Promise((resolve, reject) => {
    let finished = 0;
    for (let w = 0; w < nWorkers; w++) {
      const worker = new Worker(new URL("./contrib_worker.js", import.meta.url));
      worker.onerror = (e) => reject(new Error("worker failed: " + e.message));
      const feed = () => {
        if (next < views.length) worker.postMessage({ type: "view", id: next, view: views[next++], prep: !!gpu });
        else worker.postMessage({ type: "finish" });
      };
      worker.onmessage = async (e) => {
        const m = e.data;
        if (m.type === "ready") feed();
        else if (m.type === "prepped") {
          (window.__prof = window.__prof || []).push({ prep_ms: m.ms, entries: m.bins.total, nVis: m.bins.nVis });
          if (gpu.fits(m.bins)) {
            gpu.blend(m.bins, K);
            if (++sinceSync >= 4) { sinceSync = 0; await gpu.idle(); }  // keep the GPU queue short
            progress(); feed();
          } else worker.postMessage({ type: "view", id: m.id, view: views[m.id], prep: false });  // too big: CPU
        } else if (m.type === "done") {
          (window.__prof = window.__prof || []).push(m.prof);
          progress(); feed();
        } else if (m.type === "result") {
          for (let i = 0; i < total.length; i++) total[i] += m.contrib[i];
          worker.terminate();
          if (++finished === nWorkers) resolve();
        }
      };
      worker.postMessage({ type: "init", pos: p.pos, cov: p.cov, opa: p.opa, K });
    }
  }).catch((e) => status(e.message, true));
  if (gpu) {
    if (done === views.length) {
      const g = await gpu.result();
      for (let i = 0; i < total.length; i++) total[i] += g[i];
    }
    gpu.destroy();
  }
  if (done < views.length) { $("compute").disabled = false; return; }
  state.contrib = total;
  status("Sorting …");
  await new Promise((r) => setTimeout(r, 20));
  state.orders.progs = progsOrder(total);
  state.orders.progs_octree = octreeOrder(p.pos, total, parseInt($("octree-depth").value) || 3, 100);
  let zero = 0;
  for (let i = 0; i < total.length; i++) if (total[i] === 0) zero++;
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  status(`Done in ${secs} s${state.gpuInfo ? " (GPU)" : " (CPU)"}. ${fmtCount(zero)} Gaussians (${((100 * zero) / p.count).toFixed(1)}%) never reach the top ${K} of any pixel and come last.`);
  $("compute").disabled = false;
  $("progress").hidden = true;
  for (const key of ["progs", "progs_octree"]) state.sorter.postMessage({ type: "order", key, order: state.orders[key] });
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
    try { state.viewer = new SplatViewer($("canvas")); }
    catch (e) { status("Preview unavailable: " + e.message, true); return; }
    state.sorter = new Worker(new URL("./sort_worker.js", import.meta.url));
    state.sorter.onmessage = onSorted;
    attachControls();
  }
  state.viewer.setSplats(state.ply);
  state.sorter.postMessage({ type: "pos", pos: state.ply.pos });
  for (const key of Object.keys(state.orders)) state.sorter.postMessage({ type: "order", key, order: state.orders[key] });
  fillOrderSelects();
  $("preview").hidden = true;  // shown once there is a PRoGS order to compare
  $("views-step").hidden = false;
  $("compute-step").hidden = false;
  $("scene-radius").textContent = state.ext.radius.toPrecision(3);
  state.cameras = null;
  refreshViews();
  placeStage("views");
  showOverview();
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

function fitCanvas(W, H) {
  state.camW = W; state.camH = H;
  const canvas = $("canvas"), maxW = (state.stageEl || $("stage")).clientWidth || canvas.parentElement.clientWidth;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = Math.min(maxW, 1000), cssH = Math.round((cssW * H) / W);
  canvas.style.width = cssW + "px"; canvas.style.height = cssH + "px";
  canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
  $("canvas-wrap").style.width = cssW + "px"; $("canvas-wrap").style.height = cssH + "px";
  $("overlay").style.width = cssW + "px"; $("overlay").style.height = cssH + "px";
}

function showOverview() {
  const src = source();
  setCamera(overviewCamera(state.ext, state.cameras, src === "sampled" ? UP_AXES[$("sample-up").value] : null));
  const C = cameraCenter(state.cam), c = state.ext.centre;  // orbit around the scene centre
  state.target = [...c];
  state.orbitDist = Math.hypot(C[0] - c[0], C[1] - c[1], C[2] - c[2]);
}

function setCameraFromList(k) {
  const list = state.cameras && state.cameras.length ? state.cameras : null;
  setCamera(list ? list[k] : defaultCamera());
}

function setCamera(c) {
  fitCanvas(c.W, c.H);
  const s = $("canvas").width / c.W;
  state.cam = { R: [...c.R], t: [...c.t], fx: c.fx * s, fy: c.fy * ($("canvas").height / c.H) };
  state.target = orbitTarget(state.cam);
  state.up = [-state.cam.R[3], -state.cam.R[4], -state.cam.R[5]];
  requestSort();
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

function orbit(dx, dy) {
  const cam = state.cam, C = cameraCenter(cam), T = state.target;
  const Q = rotation(state.up, -dx * 0.005);
  const P = rotation([cam.R[0], cam.R[1], cam.R[2]], dy * 0.005);
  const M = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => P[3 * i] * Q[j] + P[3 * i + 1] * Q[3 + j] + P[3 * i + 2] * Q[6 + j]));
  const rel = mul3(M, [C[0] - T[0], C[1] - T[1], C[2] - T[2]]);
  // R' = R M^T: rotate every camera axis by M
  const R = cam.R, Rn = [];
  for (let r = 0; r < 3; r++) { const v = mul3(M, [R[3 * r], R[3 * r + 1], R[3 * r + 2]]); Rn.push(...v); }
  setPose(Rn, [T[0] + rel[0], T[1] + rel[1], T[2] + rel[2]]);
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
    redraw(); requestSort();
  });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); dolly(Math.exp(e.deltaY * 0.001)); redraw(); requestSort(); }, { passive: false });
  // the preview controls bring the viewer to step 4
  const toPreview = () => { if (state.stageAt !== "preview") placeStage("preview"); else requestSort(); };
  for (const id of ["order-a", "order-b"]) $(id).addEventListener("change", toPreview);
  $("amount").addEventListener("input", () => { updateAmountLabel(); toPreview(); });
  $("background").addEventListener("click", () => {
    const white = state.viewer.background[0] === 0;
    state.viewer.background = white ? [1, 1, 1] : [0, 0, 0];
    $("background").textContent = white ? "Black background" : "White background";
    redraw();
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
    if (!state.cam) return;
    const w0 = $("canvas").width;
    fitCanvas(state.camW, state.camH);
    const s = $("canvas").width / (w0 || 1);
    state.cam.fx *= s; state.cam.fy *= s;
    redraw(); requestSort();
  });
  updateAmountLabel();
}

// slider 0..1000 -> 0% .. 100% (linear), at least 0.1% so something is drawn
const percent = () => Math.max(0.1, $("amount").value / 10);
const shownCount = () => Math.max(1, Math.ceil((state.ply.count * percent()) / 100));

function updateAmountLabel() {
  if (!state.ply) return;
  const pc = percent(), n = shownCount(), bytes = n * state.ply.stride;
  $("amount-label").textContent = `${pc < 1 ? pc.toFixed(2) : pc < 10 ? pc.toFixed(1) : pc.toFixed(0)}% · ${fmtCount(n)} splats · ${fmtMB(bytes)}`;
}

function requestSort() {
  if (!state.viewer || !state.cam || state.measuring) return;
  const R = state.cam.R, row = [R[6], R[7], R[8], state.cam.t[2]];
  const views = state.stageAt === "views", count = views ? state.ply.count : shownCount();
  const split = splitOn(), slots = split ? ["A", "B"] : ["A"];
  $("label-b").hidden = !split;
  $("label-a").textContent = views ? "all splats" : LABELS[$("order-a").value] || "";
  $("label-b").textContent = LABELS[$("order-b").value] || "";
  for (const slot of slots) {
    const key = views ? "file" : $(slot === "A" ? "order-a" : "order-b").value;
    if (!state.orders[key]) continue;
    if (state.pending[slot]) { state.pending[slot].again = { key, count, row }; continue; }
    const seq = ++state.seq;
    state.pending[slot] = { seq };
    state.sorter.postMessage({ type: "sort", key, count, row, seq, slot });
    state.slotOf[seq] = slot;
  }
}

function onSorted(e) {
  const m = e.data, slot = state.slotOf[m.seq];
  delete state.slotOf[m.seq];
  if (slot === "__measure") { state.measureResolve(m.indices); return; }
  if (state.measuring) { state.pending[slot] = null; return; }
  state.viewer.setIndices(slot, m.indices);
  const again = state.pending[slot] && state.pending[slot].again;
  state.pending[slot] = null;
  redraw();
  if (again) requestSort();
}

function redraw() {
  if (state.viewer && state.cam) state.viewer.draw(state.cam, splitOn());
  drawOverlay();
}

function play() {
  if (state.playing) { state.playing = false; $("play").textContent = "Play"; return; }
  state.playing = true; $("play").textContent = "Stop";
  if (state.stageAt !== "preview") placeStage("preview");
  const t0 = performance.now(), dur = 8000;
  const step = () => {
    if (!state.playing) return;
    const f = Math.min(1, (performance.now() - t0) / dur);
    $("amount").value = Math.round(f * 1000);
    updateAmountLabel(); requestSort();
    if (f < 1) requestAnimationFrame(step); else { state.playing = false; $("play").textContent = "Play"; }
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- quality on this view
function sortOnce(key, count) {
  return new Promise((resolve) => {
    const R = state.cam.R, seq = ++state.seq;
    state.slotOf[seq] = "__measure";
    state.measureResolve = resolve;
    state.sorter.postMessage({ type: "sort", key, count, row: [R[6], R[7], R[8], state.cam.t[2]], seq });
  });
}

function readPixels() {
  const gl = state.viewer.gl, W = gl.canvas.width, H = gl.canvas.height, px = new Uint8Array(W * H * 4);
  gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
  return px;
}

async function measure() {
  $("measure").disabled = true;
  state.measuring = true;
  const keys = ["progs", "progs_octree", "antimatter", "distance"].filter((k) => state.orders[k]);
  const pcts = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90];
  const n = state.ply.count, viewer = state.viewer, split = false;
  status("Measuring PSNR against the full model on this view …");
  viewer.setIndices("A", await sortOnce("file", n));
  viewer.draw(state.cam, split);
  const ref = readPixels();
  const series = {};
  for (const key of keys) {
    series[key] = [];
    for (const p of pcts) {
      viewer.setIndices("A", await sortOnce(key, Math.max(1, Math.ceil((n * p) / 100))));
      viewer.draw(state.cam, split);
      const img = readPixels();
      let se = 0;
      for (let i = 0; i < img.length; i += 4)
        for (let c = 0; c < 3; c++) { const d = (img[i + c] - ref[i + c]) / 255; se += d * d; }
      const mse = se / ((img.length / 4) * 3);
      series[key].push(mse === 0 ? 100 : Math.min(100, -10 * Math.log10(mse)));
    }
  }
  drawChart(pcts, series);
  status("Measured on the current view (PSNR in dB against all splats; higher is better).");
  $("measure").disabled = false;
  state.measuring = false;
  requestSort();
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
window.__progs = { state, readFiles, computeContribution, measure, setCameraFromList, setCamera, showOverview, redraw, requestSort, refreshViews, toggleView, placeStage };

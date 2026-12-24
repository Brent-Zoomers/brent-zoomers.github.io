// PRoGS contribution pass on the CPU (one Web Worker per core).
//
// A port of the 3D Gaussian Splatting forward rasterizer: the same projection and EWA
// screen-space covariance (+0.3 px low-pass), the same 16x16 tile binning, the same
// depth order and the same per-pixel blending rules (alpha <= 0.99, skip alpha < 1/255,
// stop when transmittance drops below 1e-4). Instead of a colour, each pixel keeps its
// K largest contributions T_i * alpha_i and adds them to the Gaussians' scores
// (K = 0: every contribution counts).
//
// Messages in:
//   {type: "init", pos: Float32Array(3N), cov: Float32Array(6N), opa: Float32Array(N), K}
//   {type: "view", id, view: {R: [9] world->camera rotation (row-major), t: [3], fx, fy, W, H}, prep}
//     prep = true: stop after tile binning and return the binned view for the GPU blend
//     (gpu_contrib.js) instead of blending on the CPU
//   {type: "finish"}
// Messages out:
//   {type: "ready"} | {type: "done", id, ms, prof} | {type: "prepped", id, ms, bins}
//   | {type: "result", contrib: Float64Array(N)}

"use strict";

const BLOCK = 16;
let N = 0, pos, cov, opa, K = 20;
let contrib;
// per-Gaussian scratch, reused across views
let px, py, depth, conA, conB, conC, rect, vis;
let packed = new Float32Array(0), tileStart = new Uint32Array(0), tileFill = new Uint32Array(0);
const radixCount = new Uint32Array(65536);
let sortA, sortB, keyBits;

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === "init") {
    pos = m.pos; cov = m.cov; opa = m.opa; K = m.K; N = opa.length;
    contrib = new Float64Array(N);
    px = new Float32Array(N); py = new Float32Array(N); depth = new Float32Array(N);
    conA = new Float32Array(N); conB = new Float32Array(N); conC = new Float32Array(N);
    rect = new Uint16Array(4 * N); vis = new Uint32Array(N);
    sortA = new Uint32Array(N); sortB = new Uint32Array(N);
    keyBits = new Uint32Array(depth.buffer);
    self.postMessage({ type: "ready" });
  } else if (m.type === "view") {
    const t0 = performance.now();
    const out = renderView(m.view, m.prep);
    if (m.prep) {
      const b = out.bins;
      self.postMessage({ type: "prepped", id: m.id, ms: performance.now() - t0, bins: b },
                       [b.g2d.buffer, b.vid.buffer, b.entries.buffer, b.tileStart.buffer]);
    } else self.postMessage({ type: "done", id: m.id, ms: performance.now() - t0, prof: out });
  } else if (m.type === "finish") {
    self.postMessage({ type: "result", contrib }, [contrib.buffer]);
    contrib = null;
  }
};

function renderView(v, prep = false) {
  const R = v.R, t = v.t, fx = v.fx, fy = v.fy, W = v.W, H = v.H;
  const tanx = W / (2 * fx), tany = H / (2 * fy);
  const limx = 1.3 * tanx, limy = 1.3 * tany;
  const gx = Math.ceil(W / BLOCK), gy = Math.ceil(H / BLOCK), nTiles = gx * gy;
  const cx = W / 2 - 0.5, cy = H / 2 - 0.5;

  const T0 = performance.now();
  // ---- 1. preprocess: project, 2D covariance, conic, tile rectangle
  let nVis = 0;
  for (let i = 0; i < N; i++) {
    const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    const vz = R[6] * x + R[7] * y + R[8] * z + t[2];
    if (vz <= 0.2) continue;
    const vx = R[0] * x + R[1] * y + R[2] * z + t[0];
    const vy = R[3] * x + R[4] * y + R[5] * z + t[1];

    const txc = Math.min(limx, Math.max(-limx, vx / vz)) * vz;
    const tyc = Math.min(limy, Math.max(-limy, vy / vz)) * vz;
    const iz = 1 / vz, iz2 = iz * iz;
    const j00 = fx * iz, j02 = -fx * txc * iz2, j11 = fy * iz, j12 = -fy * tyc * iz2;
    // T = J W (2x3)
    const a0 = j00 * R[0] + j02 * R[6], a1 = j00 * R[1] + j02 * R[7], a2 = j00 * R[2] + j02 * R[8];
    const b0 = j11 * R[3] + j12 * R[6], b1 = j11 * R[4] + j12 * R[7], b2 = j11 * R[5] + j12 * R[8];
    const c = 6 * i;
    const s00 = cov[c], s01 = cov[c + 1], s02 = cov[c + 2], s11 = cov[c + 3], s12 = cov[c + 4], s22 = cov[c + 5];
    // Sigma * a, Sigma * b
    const sa0 = s00 * a0 + s01 * a1 + s02 * a2, sa1 = s01 * a0 + s11 * a1 + s12 * a2, sa2 = s02 * a0 + s12 * a1 + s22 * a2;
    const sb0 = s00 * b0 + s01 * b1 + s02 * b2, sb1 = s01 * b0 + s11 * b1 + s12 * b2, sb2 = s02 * b0 + s12 * b1 + s22 * b2;
    const ca = a0 * sa0 + a1 * sa1 + a2 * sa2 + 0.3;
    const cb = a0 * sb0 + a1 * sb1 + a2 * sb2;
    const cc = b0 * sb0 + b1 * sb1 + b2 * sb2 + 0.3;
    const det = ca * cc - cb * cb;
    if (det === 0) continue;
    const mid = 0.5 * (ca + cc);
    const l1 = mid + Math.sqrt(Math.max(0.1, mid * mid - det));
    const r = Math.ceil(3 * Math.sqrt(l1));
    const pxi = fx * vx * iz + cx, pyi = fy * vy * iz + cy;
    const x0 = Math.min(gx, Math.max(0, Math.trunc((pxi - r) / BLOCK)));
    const y0 = Math.min(gy, Math.max(0, Math.trunc((pyi - r) / BLOCK)));
    const x1 = Math.min(gx, Math.max(0, Math.trunc((pxi + r + BLOCK - 1) / BLOCK)));
    const y1 = Math.min(gy, Math.max(0, Math.trunc((pyi + r + BLOCK - 1) / BLOCK)));
    if ((x1 - x0) * (y1 - y0) === 0) continue;
    const inv = 1 / det;
    conA[i] = cc * inv; conB[i] = -cb * inv; conC[i] = ca * inv;
    px[i] = pxi; py[i] = pyi; depth[i] = vz;
    rect[4 * i] = x0; rect[4 * i + 1] = y0; rect[4 * i + 2] = x1; rect[4 * i + 3] = y1;
    vis[nVis++] = i;
  }

  const T1 = performance.now();
  // ---- 2. stable depth sort of the visible Gaussians (LSD radix on the float bits;
  //         depths are > 0, so their bit patterns sort like the values)
  let src = sortA, dst = sortB;
  src.set(vis.subarray(0, nVis));
  for (let shift = 0; shift < 32; shift += 16) {
    radixCount.fill(0);
    for (let k = 0; k < nVis; k++) radixCount[(keyBits[src[k]] >>> shift) & 0xffff]++;
    let sum = 0;
    for (let b = 0; b < 65536; b++) { const c = radixCount[b]; radixCount[b] = sum; sum += c; }
    for (let k = 0; k < nVis; k++) { const g = src[k]; dst[radixCount[(keyBits[g] >>> shift) & 0xffff]++] = g; }
    const tmp = src; src = dst; dst = tmp;
  }

  const T2 = performance.now();
  // ---- 3. bin into tiles in depth order; pack (x, y, conic, opacity, id) per entry
  if (tileStart.length < nTiles + 1) { tileStart = new Uint32Array(nTiles + 1); tileFill = new Uint32Array(nTiles + 1); }
  tileStart.fill(0, 0, nTiles + 1);
  for (let k = 0; k < nVis; k++) {
    const i = src[k], q = 4 * i;
    for (let ty = rect[q + 1]; ty < rect[q + 3]; ty++)
      for (let tx = rect[q]; tx < rect[q + 2]; tx++) tileStart[ty * gx + tx + 1]++;
  }
  for (let b = 0; b < nTiles; b++) tileStart[b + 1] += tileStart[b];
  const total = tileStart[nTiles];
  if (prep) {
    // compact per-view arrays: visible Gaussians in depth order (local index k), their 2D
    // parameters, their global ids, and the tile lists as local indices
    const g2d = new Float32Array(6 * nVis), vid = new Uint32Array(nVis), entries = new Uint32Array(total);
    const fill = tileStart.slice(0, nTiles);
    for (let k = 0; k < nVis; k++) {
      const i = src[k], q = 4 * i, o = 6 * k;
      g2d[o] = px[i]; g2d[o + 1] = py[i]; g2d[o + 2] = conA[i]; g2d[o + 3] = conB[i]; g2d[o + 4] = conC[i]; g2d[o + 5] = opa[i];
      vid[k] = i;
      for (let ty = rect[q + 1]; ty < rect[q + 3]; ty++)
        for (let tx = rect[q]; tx < rect[q + 2]; tx++) entries[fill[ty * gx + tx]++] = k;
    }
    return { bins: { g2d, vid, entries, tileStart: tileStart.slice(0, nTiles + 1), W, H, gx, gy, nVis, total } };
  }
  if (packed.length < 7 * total) packed = new Float32Array(Math.ceil(7 * total * 1.25));
  tileFill.set(tileStart.subarray(0, nTiles));
  const idBits = new Uint32Array(packed.buffer);
  for (let k = 0; k < nVis; k++) {
    const i = src[k], q = 4 * i;
    for (let ty = rect[q + 1]; ty < rect[q + 3]; ty++)
      for (let tx = rect[q]; tx < rect[q + 2]; tx++) {
        const o = 7 * tileFill[ty * gx + tx]++;
        packed[o] = px[i]; packed[o + 1] = py[i];
        packed[o + 2] = conA[i]; packed[o + 3] = conB[i]; packed[o + 4] = conC[i];
        packed[o + 5] = opa[i]; idBits[o + 6] = i;
      }
  }

  const T3 = performance.now();
  // ---- 4. per pixel: blend front to back, keep the K largest T * alpha
  const topW = new Float64Array(Math.max(1, K)), topI = new Int32Array(Math.max(1, K));
  for (let ty = 0; ty < gy; ty++) {
    for (let tx = 0; tx < gx; tx++) {
      const s = tileStart[ty * gx + tx], e = tileStart[ty * gx + tx + 1];
      if (s === e) continue;
      const yEnd = Math.min(H, (ty + 1) * BLOCK), xEnd = Math.min(W, (tx + 1) * BLOCK);
      for (let pyx = ty * BLOCK; pyx < yEnd; pyx++) {
        for (let pxx = tx * BLOCK; pxx < xEnd; pxx++) {
          let T = 1, n = 0, minK = 0;
          for (let k = s; k < e; k++) {
            const o = 7 * k;
            const dx = packed[o] - pxx, dy = packed[o + 1] - pyx;
            const power = -0.5 * (packed[o + 2] * dx * dx + packed[o + 4] * dy * dy) - packed[o + 3] * dx * dy;
            if (power > 0) continue;
            const alpha = Math.min(0.99, packed[o + 5] * Math.exp(power));
            if (alpha < 1 / 255) continue;
            const testT = T * (1 - alpha);
            if (testT < 0.0001) break;
            const w = alpha * T;
            const id = idBits[o + 6];
            if (K === 0) contrib[id] += w;
            else if (n < K) {
              topW[n] = w; topI[n] = id;
              if (w < topW[minK]) minK = n;
              n++;
            } else if (w > topW[minK]) {
              topW[minK] = w; topI[minK] = id;
              for (let q = 0; q < K; q++) if (topW[q] < topW[minK]) minK = q;
            }
            T = testT;
          }
          for (let q = 0; q < n; q++) contrib[topI[q]] += topW[q];
        }
      }
    }
  }
  return { pre: T1 - T0, sort: T2 - T1, bin: T3 - T2, blend: performance.now() - T3, nVis, entries: total };
}

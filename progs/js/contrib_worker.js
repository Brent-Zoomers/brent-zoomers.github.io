// PRoGS contribution scores on the processor, for browsers without WebGPU: the same steps as in gpu_contrib.js, one
// Web Worker per core, every view in one worker.
//
// In:  {type: "init", pos: Float32Array(3N), rot: Float32Array(4N), scale: Float32Array(3N), opa: Float32Array(N), K}
//      {type: "view", view: {R: [9] world to camera, row by row, t: [3], fx, fy, W, H}}
//      {type: "finish"}
// Out: {type: "ready"}, {type: "done"} after every view, {type: "result", contrib: Float64Array(N)}
"use strict";

const TILE = 16;
let N = 0, pos, cov, opa, K = 20, contrib;
// per splat, used again for every view
let px, py, depth, conA, conB, conC, rect, vis, sortA, sortB, keyBits;
let packed = new Float32Array(0), tileStart = new Uint32Array(0), tileFill = new Uint32Array(0), near = new Uint32Array(0);
const radixCount = new Uint32Array(65536);

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === "init") {
    pos = m.pos; opa = m.opa; K = m.K; N = opa.length;
    cov = covariances(m.rot, m.scale);
    contrib = new Float64Array(N);
    px = new Float32Array(N); py = new Float32Array(N); depth = new Float32Array(N);
    conA = new Float32Array(N); conB = new Float32Array(N); conC = new Float32Array(N);
    rect = new Uint16Array(4 * N); vis = new Uint32Array(N);
    sortA = new Uint32Array(N); sortB = new Uint32Array(N);
    keyBits = new Uint32Array(depth.buffer);
    self.postMessage({ type: "ready" });
  } else if (m.type === "view") {
    renderView(m.view);
    self.postMessage({ type: "done" });
  } else if (m.type === "finish") {
    self.postMessage({ type: "result", contrib }, [contrib.buffer]);
  }
};

// Sigma = M M^T with M = rotation * scales; six values per splat
function covariances(rot, scale) {
  const out = new Float32Array(6 * N);
  for (let i = 0; i < N; i++) {
    const r = rot[4 * i], x = rot[4 * i + 1], y = rot[4 * i + 2], z = rot[4 * i + 3];
    const sx = scale[3 * i], sy = scale[3 * i + 1], sz = scale[3 * i + 2];
    const m00 = (1 - 2 * (y * y + z * z)) * sx, m01 = 2 * (x * y - r * z) * sy, m02 = 2 * (x * z + r * y) * sz;
    const m10 = 2 * (x * y + r * z) * sx, m11 = (1 - 2 * (x * x + z * z)) * sy, m12 = 2 * (y * z - r * x) * sz;
    const m20 = 2 * (x * z - r * y) * sx, m21 = 2 * (y * z + r * x) * sy, m22 = (1 - 2 * (x * x + y * y)) * sz;
    out[6 * i] = m00 * m00 + m01 * m01 + m02 * m02;
    out[6 * i + 1] = m00 * m10 + m01 * m11 + m02 * m12;
    out[6 * i + 2] = m00 * m20 + m01 * m21 + m02 * m22;
    out[6 * i + 3] = m10 * m10 + m11 * m11 + m12 * m12;
    out[6 * i + 4] = m10 * m20 + m11 * m21 + m12 * m22;
    out[6 * i + 5] = m20 * m20 + m21 * m21 + m22 * m22;
  }
  return out;
}

function renderView(v) {
  const R = v.R, t = v.t, fx = v.fx, fy = v.fy, W = v.W, H = v.H;
  const limx = (0.65 * W) / fx, limy = (0.65 * H) / fy;  // 1.3 times the field of view
  const gx = Math.ceil(W / TILE), gy = Math.ceil(H / TILE), nTiles = gx * gy;
  const cx = W / 2 - 0.5, cy = H / 2 - 0.5;

  // ---- 1. project: ellipse on the screen, and the tiles in which alpha can reach 1/255
  let nVis = 0;
  for (let i = 0; i < N; i++) {
    const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
    const vz = R[6] * x + R[7] * y + R[8] * z + t[2];
    if (vz <= 0.2 || opa[i] < 1 / 255) continue;
    const vx = R[0] * x + R[1] * y + R[2] * z + t[0];
    const vy = R[3] * x + R[4] * y + R[5] * z + t[1];

    const iz = 1 / vz, tx = Math.min(limx, Math.max(-limx, vx * iz)), ty = Math.min(limy, Math.max(-limy, vy * iz));
    // the two rows of Jacobian * rotation
    const a0 = fx * iz * (R[0] - tx * R[6]), a1 = fx * iz * (R[1] - tx * R[7]), a2 = fx * iz * (R[2] - tx * R[8]);
    const b0 = fy * iz * (R[3] - ty * R[6]), b1 = fy * iz * (R[4] - ty * R[7]), b2 = fy * iz * (R[5] - ty * R[8]);
    const c = 6 * i;
    const s00 = cov[c], s01 = cov[c + 1], s02 = cov[c + 2], s11 = cov[c + 3], s12 = cov[c + 4], s22 = cov[c + 5];
    const sa0 = s00 * a0 + s01 * a1 + s02 * a2, sa1 = s01 * a0 + s11 * a1 + s12 * a2, sa2 = s02 * a0 + s12 * a1 + s22 * a2;
    const sb0 = s00 * b0 + s01 * b1 + s02 * b2, sb1 = s01 * b0 + s11 * b1 + s12 * b2, sb2 = s02 * b0 + s12 * b1 + s22 * b2;
    const ca = a0 * sa0 + a1 * sa1 + a2 * sa2 + 0.3;
    const cb = a0 * sb0 + a1 * sb1 + a2 * sb2;
    const cc = b0 * sb0 + b1 * sb1 + b2 * sb2 + 0.3;
    const det = ca * cc - cb * cb;
    if (det <= 0) continue;
    const mid = 0.5 * (ca + cc);
    const r = Math.ceil(3 * Math.sqrt(mid + Math.sqrt(Math.max(0.1, mid * mid - det))));  // the box of 3DGS
    const reach = 2 * Math.max(0, Math.log(255 * opa[i])), ex = Math.sqrt(reach * ca) + 0.01, ey = Math.sqrt(reach * cc) + 0.01;
    const pxi = fx * vx * iz + cx, pyi = fy * vy * iz + cy;
    const left = Math.max(0, Math.ceil(pxi - ex)), right = Math.min(W - 1, Math.floor(pxi + ex));
    const top = Math.max(0, Math.ceil(pyi - ey)), bottom = Math.min(H - 1, Math.floor(pyi + ey));
    if (left > right || top > bottom) continue;
    const x0 = Math.max(Math.trunc((pxi - r) / TILE), Math.floor(left / TILE));
    const y0 = Math.max(Math.trunc((pyi - r) / TILE), Math.floor(top / TILE));
    const x1 = Math.min(Math.trunc((pxi + r + TILE - 1) / TILE), Math.floor(right / TILE) + 1);
    const y1 = Math.min(Math.trunc((pyi + r + TILE - 1) / TILE), Math.floor(bottom / TILE) + 1);
    if (x0 >= x1 || y0 >= y1) continue;
    const inv = 1 / det;
    conA[i] = cc * inv; conB[i] = -cb * inv; conC[i] = ca * inv;
    px[i] = pxi; py[i] = pyi; depth[i] = vz;
    rect[4 * i] = x0; rect[4 * i + 1] = y0; rect[4 * i + 2] = x1; rect[4 * i + 3] = y1;
    vis[nVis++] = i;
  }

  // ---- 2. sort by depth (radix sort of the float bits, which sort like the values)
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

  // ---- 3. list the splats of every tile, front to back: x, y, a, b, c, opacity, id, reach. A block of 4x4 pixels is out
  // of reach if its centre is farther than the edge of the splat plus half the block
  if (tileStart.length < nTiles + 1) { tileStart = new Uint32Array(nTiles + 1); tileFill = new Uint32Array(nTiles + 1); }
  tileStart.fill(0, 0, nTiles + 1);
  for (let k = 0; k < nVis; k++) {
    const q = 4 * src[k];
    for (let ty = rect[q + 1]; ty < rect[q + 3]; ty++)
      for (let tx = rect[q]; tx < rect[q + 2]; tx++) tileStart[ty * gx + tx + 1]++;
  }
  for (let b = 0; b < nTiles; b++) tileStart[b + 1] += tileStart[b];
  const total = tileStart[nTiles];
  if (packed.length < 8 * total) packed = new Float32Array(Math.ceil(8 * total * 1.25));
  tileFill.set(tileStart.subarray(0, nTiles));
  const idBits = new Uint32Array(packed.buffer);
  for (let k = 0; k < nVis; k++) {
    const i = src[k], q = 4 * i;
    const far = Math.sqrt(2 * Math.max(0, Math.log(255 * opa[i]))) + 1.5 * Math.sqrt(conA[i] + conC[i] + 2 * Math.abs(conB[i])) + 0.01;
    for (let ty = rect[q + 1]; ty < rect[q + 3]; ty++)
      for (let tx = rect[q]; tx < rect[q + 2]; tx++) {
        const o = 8 * tileFill[ty * gx + tx]++;
        packed[o] = px[i]; packed[o + 1] = py[i];
        packed[o + 2] = conA[i]; packed[o + 3] = conB[i]; packed[o + 4] = conC[i];
        packed[o + 5] = opa[i]; idBits[o + 6] = i; packed[o + 7] = far * far;
      }
  }

  // ---- 4. blend front to back, keep the K largest T * alpha of every pixel. Blocks of 4x4 pixels first pick the splats
  // that can reach them
  const topW = new Float64Array(Math.max(1, K)), topI = new Int32Array(Math.max(1, K));
  for (let t = 0; t < nTiles; t++) {
    const s = 8 * tileStart[t], e = 8 * tileStart[t + 1];
    if (near.length < (e - s) / 8) near = new Uint32Array((e - s) / 4);
    for (let block = 0; block < 16 && s < e; block++) {
      const x0 = TILE * (t % gx) + 4 * (block % 4), y0 = TILE * Math.floor(t / gx) + 4 * (block >> 2);
      let count = 0;
      for (let o = s; o < e; o += 8) {
        const dx = packed[o] - x0 - 1.5, dy = packed[o + 1] - y0 - 1.5;
        if (packed[o + 2] * dx * dx + packed[o + 4] * dy * dy + 2 * packed[o + 3] * dx * dy <= packed[o + 7]) near[count++] = o;
      }
      for (let y = y0; y < Math.min(H, y0 + 4); y++) {
        for (let x = x0; x < Math.min(W, x0 + 4); x++) {
          let T = 1, n = 0, least = 0;
          for (let k = 0; k < count; k++) {
            const o = near[k], dx = packed[o] - x, dy = packed[o + 1] - y;
            const power = -0.5 * (packed[o + 2] * dx * dx + packed[o + 4] * dy * dy) - packed[o + 3] * dx * dy;
            if (power > 0) continue;
            const alpha = Math.min(0.99, packed[o + 5] * Math.exp(power));
            if (alpha < 1 / 255) continue;
            const after = T * (1 - alpha);
            if (after < 0.0001) break;
            const w = alpha * T, id = idBits[o + 6];
            T = after;
            if (K === 0) contrib[id] += w;
            else if (n < K) {
              topW[n] = w; topI[n] = id;
              if (w < topW[least]) least = n;
              n++;
            } else if (w > topW[least]) {
              topW[least] = w; topI[least] = id;
              for (let q = 0; q < K; q++) if (topW[q] < topW[least]) least = q;
            }
            if (K > 0 && n === K && T <= topW[least]) break;  // nothing behind can still enter the list
          }
          for (let q = 0; q < n; q++) contrib[topI[q]] += topW[q];
        }
      }
    }
  }
}

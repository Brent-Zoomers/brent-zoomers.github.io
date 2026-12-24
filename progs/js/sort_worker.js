// Back-to-front depth sort of the first `count` splats of an ordering, for the preview.
// Messages in:  {type: "pos", pos} | {type: "order", key, order} |
//               {type: "sort", key, count, row: [r20, r21, r22, t2], seq}
// Messages out: {type: "sorted", key, seq, indices: Uint32Array(count)}
"use strict";
let pos = null;
const orders = {};
const BINS = 65536;
const counts = new Uint32Array(BINS);
let depth = new Float32Array(0), bin = new Uint32Array(0);

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === "pos") pos = m.pos;
  else if (m.type === "order") orders[m.key] = m.order;
  else if (m.type === "sort") {
    const order = orders[m.key], n = m.count, r = m.row;
    if (depth.length < n) { depth = new Float32Array(n); bin = new Uint32Array(n); }
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < n; k++) {
      const i = order[k];
      const z = r[0] * pos[3 * i] + r[1] * pos[3 * i + 1] + r[2] * pos[3 * i + 2] + r[3];
      depth[k] = z;
      if (z > 0.2) { if (z < lo) lo = z; if (z > hi) hi = z; }
    }
    // splats behind the camera are dropped; the rest go far to near
    const scale = hi > lo ? (BINS - 1) / (hi - lo) : 0;
    counts.fill(0);
    let visible = 0;
    for (let k = 0; k < n; k++) {
      if (!(depth[k] > 0.2)) { bin[k] = BINS; continue; }
      const b = BINS - 1 - Math.floor((depth[k] - lo) * scale);
      bin[k] = b; counts[b]++; visible++;
    }
    let sum = 0;
    for (let b = 0; b < BINS; b++) { const c = counts[b]; counts[b] = sum; sum += c; }
    const out = new Uint32Array(visible);
    for (let k = 0; k < n; k++) if (bin[k] < BINS) out[counts[bin[k]]++] = order[k];
    self.postMessage({ type: "sorted", key: m.key, seq: m.seq, indices: out }, [out.buffer]);
  }
};

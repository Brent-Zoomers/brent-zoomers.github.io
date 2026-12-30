// PRoGS orderings (same definitions as progs/ordering.py in the code release).
// Every function returns a Uint32Array permutation, first = sent first.

// The indices in the order of their values; equal values keep their order. A radix sort of the 32-bit float patterns,
// many times faster than sort() with a comparison function.
function sortIndices(values, descending) {
  const n = values.length, keys = new Uint32Array(Float32Array.from(values).buffer), count = new Uint32Array(65536);
  for (let i = 0; i < n; i++) {  // flip the bits so that they sort like the values
    const k = keys[i] & 0x80000000 ? ~keys[i] : keys[i] ^ 0x80000000;
    keys[i] = descending ? ~k : k;
  }
  let from = new Uint32Array(n), to = new Uint32Array(n);
  for (let i = 0; i < n; i++) from[i] = i;
  for (const shift of [0, 16]) {
    count.fill(0);
    for (let i = 0; i < n; i++) count[(keys[i] >>> shift) & 0xffff]++;
    for (let b = 0, sum = 0; b < 65536; b++) { const c = count[b]; count[b] = sum; sum += c; }
    for (let k = 0; k < n; k++) { const i = from[k]; to[count[(keys[i] >>> shift) & 0xffff]++] = i; }
    [from, to] = [to, from];
  }
  return from;
}

// Sec. 3.1: descending contribution.
export function progsOrder(contrib) {
  return sortIndices(contrib, true);
}

// Sec. 3.2: octree of `depth` over the bounding cube of the centres. At step s = 1..steps
// every leaf releases its top ceil(s / steps * n_leaf) Gaussians; within a step the
// released Gaussians are ordered by contribution.
export function octreeOrder(pos, contrib, depth = 3, steps = 100) {
  const n = contrib.length, res = 1 << depth;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
    const v = pos[3 * i + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v;
  }
  const size = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 1.01;
  const origin = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2 - size / 2);
  const leaf = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let id = 0;
    for (let k = 0; k < 3; k++) {
      const c = Math.min(res - 1, Math.max(0, Math.floor(((pos[3 * i + k] - origin[k]) / size) * res)));
      id = id * res + c;
    }
    leaf[i] = id;
  }
  const byContrib = progsOrder(contrib);
  const leafCount = new Uint32Array(res * res * res);
  for (let i = 0; i < n; i++) leafCount[leaf[i]]++;
  const seen = new Uint32Array(res * res * res);
  const step = new Uint32Array(n);
  for (const i of byContrib) {
    const l = leaf[i];
    step[i] = Math.floor((seen[l]++ * steps) / leafCount[l]);
  }
  // stable counting sort of the contribution order by step
  const bucket = new Uint32Array(steps + 1);
  for (let i = 0; i < n; i++) bucket[step[i] + 1]++;
  for (let s = 0; s < steps; s++) bucket[s + 1] += bucket[s];
  const out = new Uint32Array(n);
  for (const i of byContrib) out[bucket[step[i]]++] = i;
  return out;
}

// Baseline (antimatter15/splat): descending exp(s_x + s_y + s_z) * sigmoid(opacity).
export function antimatterOrder(logVol, opa) {
  const score = new Float32Array(logVol.length);
  for (let i = 0; i < score.length; i++) score[i] = Math.exp(logVol[i]) * opa[i];
  return sortIndices(score, true);
}

// Baseline (GaussianSplats3D): ascending distance to the origin.
export function distanceOrder(pos) {
  const n = pos.length / 3, d = new Float32Array(n);
  for (let i = 0; i < n; i++) d[i] = Math.hypot(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
  return sortIndices(d, false);
}

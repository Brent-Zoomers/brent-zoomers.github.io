// Sorts splats from far to near for the preview, and leaves out the ones far outside the view.
// In:  {splats: {pos, reach}}: a new model, with the position and the size of every splat
//      {orders}: one loading order, or two for the split view
//      {count, R, t, x, y, grow, buffer}: sort the first `count` splats of the orders that reach into the region
//      |a| <= x * z, |b| <= y * z of the camera R, t, by at most `grow` times their size; buffer is an old result to write into
// Out: {indices, n}: the first n entries are the splats to draw. Bit 30 says that a splat belongs in the left half, bit 31
//      in the right half; without a split view both are set
"use strict";
const LEFT = 1 << 30, RIGHT = 1 << 31;
let pos, reach, lists, ids, depth, bits, ids2, keys2;  // depth and bits are the same memory
const low = new Uint32Array(2049), high = new Uint32Array(2049);

self.onmessage = ({ data: m }) => {
  if (m.splats) {
    ({ pos, reach } = m.splats);
    const n = reach.length;
    ids = new Uint32Array(n); depth = new Float32Array(n); bits = new Int32Array(depth.buffer);
    ids2 = new Uint32Array(n); keys2 = new Uint16Array(n);
  }
  if (m.orders) lists = arrange(m.orders);
  let n = select(0, m, lists[0], LEFT, RIGHT, 0);
  if (lists.length > 1 && m.count < reach.length) n = select(n, m, lists[1], RIGHT, LEFT, 1);  // the ones that only the right half has
  const size = Math.max(1, Math.ceil(n / 4096)) * 4096;  // whole rows of the texture they go to
  const indices = m.buffer && m.buffer.length >= size ? m.buffer : new Uint32Array(size);
  sort(n, indices);
  self.postMessage({ indices, n }, [indices.buffer]);
};

// The splats one after the other in each loading order, which is much faster to read, and their place in the other order.
function arrange(orders) {
  const places = orders.map((order) => { const p = new Uint32Array(order.length); order.forEach((i, k) => { p[i] = k; }); return p; });
  return orders.map((order, o) => {
    const n = order.length, data = new Float32Array(4 * n), other = new Uint32Array(n), place = places[1 - o];
    for (let k = 0; k < n; k++) {
      const i = order[k];
      data[4 * k] = pos[3 * i]; data[4 * k + 1] = pos[3 * i + 1]; data[4 * k + 2] = pos[3 * i + 2]; data[4 * k + 3] = reach[i];
      if (place) other[k] = place[i];  // else 0: every splat is in both halves
    }
    return { order, data, other };
  });
}

// Appends the splats that reach into the region to the first n. `mine` and `others` are the bits of the two halves; with
// `skip`, splats that the other order has loaded too are left out.
function select(n, { count, R, t, x, y, grow }, { order, data, other }, mine, others, skip) {
  const [r0, r1, r2, r3, r4, r5, r6, r7, r8] = R, [t0, t1, t2] = t;
  const gx = grow * Math.hypot(1, x), gy = grow * Math.hypot(1, y);  // a sphere reaches further across a slanted edge
  for (let k = 0, j = 0; k < count; k++, j += 4) {
    const px = data[j], py = data[j + 1], pz = data[j + 2], r = data[j + 3], both = (other[k] < count) & 1;
    const a = r0 * px + r1 * py + r2 * pz + t0, b = r3 * px + r4 * py + r5 * pz + t1, z = r6 * px + r7 * py + r8 * pz + t2;
    ids[n] = order[k] | mine | (others & -both);
    depth[n] = Math.max(z, 0.2);  // nothing nearer is drawn, and a smaller range makes the keys below more exact
    // & instead of && because this loop is much faster without branches
    n += (Math.abs(a) - gx * r <= x * z) & (Math.abs(b) - gy * r <= y * z) & (1 - (skip & both));
  }
  return n;
}

// Radix sort in two passes on the bits of the depth, which grow with the value for positive floats.
function sort(n, out) {
  let lo = 0x7fffffff, hi = 0;
  for (let k = 0; k < n; k++) { const b = bits[k]; if (b < lo) lo = b; if (b > hi) hi = b; }
  const shift = Math.max(0, 10 - Math.clz32(Math.max(hi - lo, 1)));  // to keys of 22 bits
  low.fill(0); high.fill(0);
  for (let k = 0; k < n; k++) { const key = (hi - bits[k]) >> shift; low[(key & 2047) + 1]++; high[(key >> 11) + 1]++; }
  for (let b = 0; b < 2048; b++) { low[b + 1] += low[b]; high[b + 1] += high[b]; }
  for (let k = 0; k < n; k++) {
    const key = (hi - bits[k]) >> shift, at = low[key & 2047]++;
    keys2[at] = key >> 11; ids2[at] = ids[k];
  }
  for (let k = 0; k < n; k++) out[high[keys2[k]]++] = ids2[k];
}

// PRoGS contribution scores on the graphics card (WebGPU compute): one render per view.
//
// The steps of the 3DGS rasterizer: project the splats, list them per 16x16 tile, blend front to back (alpha <= 0.99,
// alpha >= 1/255, stop at a transmittance of 1e-4). Instead of a colour, every pixel keeps its K largest T * alpha and adds
// them to the scores of those splats. The scores are those of 3DGS, with much less work: a tile only lists the splats that
// can reach alpha = 1/255 inside it and sorts only as many of them as it needs, a pixel only looks at the splats near its
// block of 4x4 pixels, and it stops as soon as nothing behind can enter its list.
//
// The card gets the work in short steps with never more than a few of them waiting, so that it always has something to do
// and the computer stays usable.

const VIEW = /* wgsl */ `
struct View {
  r0: vec4f, r1: vec4f, r2: vec4f,  // world to camera, one row each
  cam: vec4f,                       // fx, fy, width, height
  grid: vec4u,                      // tiles in x and y, first and last (exclusive) tile row to do
  job: vec4u,                       // splats, K, room for tile entries, number of this render
};
@group(0) @binding(0) var<uniform> V: View;
const NONE = 0xffffffffu;
`;

// ---- 1. project every splat: 2D ellipse, depth, and the tiles it can be seen in; count the splats of every tile
const PROJECT = VIEW + /* wgsl */ `
@group(0) @binding(1) var<storage, read> pos: array<f32>;
@group(0) @binding(2) var<storage, read> opa: array<f32>;
@group(0) @binding(3) var<storage, read> rot: array<vec4f>;  // w, x, y, z
@group(0) @binding(4) var<storage, read> size: array<f32>;
@group(0) @binding(5) var<storage, read_write> seen: array<vec2u>;     // depth (NONE if it cannot be seen), box in tiles
@group(0) @binding(6) var<storage, read_write> ellipse: array<vec4u>;  // x, y, a, b | c, opacity, first and last pixel of its box
@group(0) @binding(7) var<storage, read_write> count: array<atomic<u32>>;

fn pack(p: vec2f) -> u32 { return u32(p.x) | (u32(p.y) << 16u); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= V.job.x) { return; }
  seen[i].x = NONE;
  let o = opa[i];
  if (o < 1.0 / 255.0) { return; }
  let p = vec4f(pos[3u * i], pos[3u * i + 1u], pos[3u * i + 2u], 1.0);
  let c = vec3f(dot(V.r0, p), dot(V.r1, p), dot(V.r2, p));
  if (c.z <= 0.2) { return; }
  let iz = 1.0 / c.z;
  let lim = 0.65 * V.cam.zw / V.cam.xy;  // 1.3 times the field of view
  let t = clamp(c.xy * iz, -lim, lim);

  // screen covariance: products of the two rows of Jacobian * rotation * scales, plus 0.3 px
  let q = rot[i];
  let m = mat3x3f(
    size[3u * i] * vec3f(1.0 - 2.0 * (q.z * q.z + q.w * q.w), 2.0 * (q.y * q.z + q.x * q.w), 2.0 * (q.y * q.w - q.x * q.z)),
    size[3u * i + 1u] * vec3f(2.0 * (q.y * q.z - q.x * q.w), 1.0 - 2.0 * (q.y * q.y + q.w * q.w), 2.0 * (q.z * q.w + q.x * q.y)),
    size[3u * i + 2u] * vec3f(2.0 * (q.y * q.w + q.x * q.z), 2.0 * (q.z * q.w - q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)));
  let u = (V.cam.x * iz * (V.r0.xyz - t.x * V.r2.xyz)) * m;
  let v = (V.cam.y * iz * (V.r1.xyz - t.y * V.r2.xyz)) * m;
  let uv = cross(u, v);
  let sxx = dot(u, u) + 0.3;
  let sxy = dot(u, v);
  let syy = dot(v, v) + 0.3;
  let inv = 1.0 / (dot(uv, uv) + 0.3 * (dot(u, u) + dot(v, v)) + 0.09);  // 1 / determinant, without cancellation

  // the box in which alpha reaches 1/255, inside the tiles of the 3 sigma box of 3DGS
  let dif = 0.5 * (sxx - syy);
  let r = ceil(3.0 * sqrt(0.5 * (sxx + syy) + sqrt(max(0.1, dif * dif + sxy * sxy))));
  let e = V.cam.xy * c.xy * iz + 0.5 * V.cam.zw - 0.5;
  let reach = sqrt(2.0 * max(0.0, log(255.0 * o)) * vec2f(sxx, syy)) + 0.01;
  let band = vec2f(16.0 * f32(V.grid.z), 16.0 * f32(V.grid.w) - 1.0);
  let first = max(max(ceil(e - reach), 16.0 * trunc((e - r) / 16.0)), vec2f(0.0, band.x));
  let last = min(min(floor(e + reach), 16.0 * trunc((e + r + 15.0) / 16.0) - 1.0), min(V.cam.zw - 1.0, vec2f(1e6, band.y)));
  if (any(first > last)) { return; }

  ellipse[2u * i] = bitcast<vec4u>(vec4f(e, syy * inv, -sxy * inv));
  ellipse[2u * i + 1u] = vec4u(bitcast<u32>(sxx * inv), bitcast<u32>(o), pack(first), pack(last));
  let box = vec4u(vec4f(first, last)) / 16u;
  seen[i] = vec2u(bitcast<u32>(c.z), box.x | (box.y << 8u) | (box.z << 16u) | (box.w << 24u));  // positive floats sort like their bits
  for (var y = box.y; y <= box.w; y++) {
    for (var x = box.x; x <= box.z; x++) { atomicAdd(&count[y * V.grid.x + x], 1u); }
  }
}`;

// ---- 2. where the list of every tile starts: running sums of the counts (one workgroup). A render with more entries than
// there is room for gets empty lists here, and is done in parts later
const SUM = VIEW + /* wgsl */ `
@group(0) @binding(1) var<storage, read> count: array<u32>;
@group(0) @binding(2) var<storage, read_write> start: array<u32>;
@group(0) @binding(3) var<storage, read_write> need: array<u32>;  // entries of every render
var<workgroup> part: array<u32, 256>;
var<workgroup> total: u32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let tiles = V.grid.x * V.grid.y;
  let size = tiles / 256u + 1u;
  let end = min(tiles, (li + 1u) * size);
  for (var t = li * size; t < end; t++) { part[li] += count[t]; }
  workgroupBarrier();
  var run = 0u;
  for (var j = 0u; j < li; j++) { run += part[j]; }
  if (li == 255u) { total = run + part[li]; }
  let entries = workgroupUniformLoad(&total);
  if (li == 0u) {
    need[V.job.w] = entries;
    start[tiles] = select(entries, 0u, entries > V.job.z);
  }
  for (var t = li * size; t < end; t++) {
    start[t] = select(run, 0u, entries > V.job.z);
    run += count[t];
  }
}`;

// ---- 3. the lists: depth and number of every splat, in no order
const LIST = VIEW + /* wgsl */ `
@group(0) @binding(1) var<storage, read> seen: array<vec2u>;
@group(0) @binding(2) var<storage, read> start: array<u32>;
@group(0) @binding(3) var<storage, read_write> count: array<atomic<u32>>;  // entries still to come
@group(0) @binding(4) var<storage, read_write> entry: array<vec2u>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= V.job.x || start[V.grid.x * V.grid.y] == 0u) { return; }
  let s = seen[g.x];
  if (s.x == NONE) { return; }
  let box = (vec4u(s.y) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u);
  for (var y = box.y; y <= box.w; y++) {
    for (var x = box.x; x <= box.z; x++) {
      let t = y * V.grid.x + x;
      entry[start[t] + atomicSub(&count[t], 1u) - 1u] = vec2u(s.x, g.x);
    }
  }
}`;

// ---- 4. blend: one workgroup per tile, one thread per pixel. It puts the list in a rough order, by 1024 ranges of depth, and
// then takes the nearest splats, at most 256 at a time, sorts them and blends them, until all of its pixels are done
const BLEND = VIEW + /* wgsl */ `
@group(0) @binding(1) var<storage, read> ellipse: array<vec4u>;
@group(0) @binding(2) var<storage, read> entry: array<vec2u>;
@group(0) @binding(3) var<storage, read> start: array<u32>;
@group(0) @binding(4) var<storage, read_write> order: array<u32>;          // places in the list, by range of depth
@group(0) @binding(5) var<storage, read_write> score: array<atomic<u32>>;  // 64-bit fixed point: low and high word
@group(0) @binding(6) var<uniform> row: vec4u;                             // first tile row of this step

const STOP = 0u;
const ORDER = 1u;
const BLEND = 2u;
struct Step {
  act: u32,             // one of these three
  low: u32, high: u32,  // the depths that are in order, as bits
  shift: u32,           // 2^shift of them per range
  last: u32,            // the first range behind this batch
  begin: u32,           // the places of the batch in the order
  size: u32,
  tie: u32,             // NONE, or a depth that more than 256 splats share: these go by their numbers instead
};
var<workgroup> plan: Step;
var<workgroup> pool: array<atomic<u32>, 1024>;  // the end of every range in the order; at last the scores of this tile
var<workgroup> nearest: atomic<u32>;            // smallest (as NONE - x) and largest depth of the tile
var<workgroup> farthest: atomic<u32>;
var<workgroup> depth: array<u32, 256>;          // the batch: depth, number and place in the list of every splat
var<workgroup> number: array<u32, 256>;
var<workgroup> place: array<u32, 256>;
var<workgroup> data: array<vec4u, 256>;         // while sorting: depth, number, place; then x, y, a, b of the ellipse
var<workgroup> co: array<vec2f, 256>;           // c, opacity
var<workgroup> near: array<atomic<u32>, 128>;   // for every block of 4x4 pixels one bit per splat it has to look at
var<workgroup> left: atomic<u32>;               // whether some pixel is not done yet
var<workgroup> rows: array<u32, 16>;

fn unpack(p: u32) -> vec2u { return vec2u(p & 0xffffu, p >> 16u); }
fn before(a: vec4u, b: vec4u) -> bool { return a.x < b.x || (a.x == b.x && a.y < b.y); }
fn least(v: vec4f) -> f32 { return min(min(v.x, v.y), min(v.z, v.w)); }
fn at(v: vec4f, x: f32) -> u32 { return select(select(select(3u, 2u, v.z == x), 1u, v.y == x), 0u, v.x == x); }
fn upTo(range: u32) -> u32 { if (range == 0u) { return 0u; } return atomicLoad(&pool[range - 1u]); }

// whole numbers, so that the sum is the same in whatever order the pixels finish
fn whole(w: f32) -> u32 { return u32(w * 268435456.0 + 0.5); }
fn add(i: u32, x: u32, y: u32) {
  let carry = y + select(0u, 1u, atomicAdd(&score[2u * i], x) > 0xffffffffu - x);
  if (carry != 0u) { atomicAdd(&score[2u * i + 1u], carry); }
}

// the range of an entry of the list, NONE if it is in none
fn rangeOf(e: vec2u, s: Step) -> u32 {
  let d = select(e.y, e.x, s.tie == NONE);
  if ((s.tie != NONE && e.x != s.tie) || d < s.low || d > s.high) { return NONE; }
  return (d - s.low) >> s.shift;
}

// one thread decides what comes next: a batch of as many ranges as fit, or other ranges
fn next() {
  var s = plan;
  s.begin = upTo(s.last);
  for (var d = 1024u; d > 0u; d >>= 1u) {
    if (s.last + d <= 1024u && upTo(s.last + d) - s.begin <= 256u) { s.last += d; }
  }
  s.size = upTo(s.last) - s.begin;
  if (atomicLoad(&left) == 0u) { s.act = STOP; }
  else if (s.size > 0u) {
    s.act = BLEND;
    atomicStore(&left, 0u);
  } else {
    s.act = ORDER;
    if (s.last < 1024u) {  // a range with more than 256 splats: finer ranges inside it
      s.low += s.last << s.shift;
      if (s.shift > 0u) { s.high = min(s.high, s.low + (1u << s.shift) - 1u); }
      else { s.tie = s.low; s.low = 0u; s.high = V.job.x - 1u; }
    } else {               // all ranges are done: go on behind them
      let end = select(V.job.x - 1u, atomicLoad(&farthest), s.tie == NONE);
      if (s.high < end) { s.low = s.high + 1u; s.high = end; }
      else if (s.tie != NONE && s.tie < atomicLoad(&farthest)) { s.low = s.tie + 1u; s.high = atomicLoad(&farthest); s.tie = NONE; }
      else { s.act = STOP; }
    }
    s.shift = 22u - min(22u, countLeadingZeros(s.high - s.low));
    s.last = 0u;
  }
  plan = s;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) li: u32) {
  let tile = vec2u(w.x, w.y + row.x);
  let corner = 16u * tile;
  if (li == 0u) { plan.begin = start[tile.y * V.grid.x + tile.x]; plan.size = start[tile.y * V.grid.x + tile.x + 1u] - plan.begin; }
  let span = workgroupUniformLoad(&plan);
  let list = span.begin;
  let n = span.size;

  // a short list is one batch; for a long one, find the depths that it covers
  let short = n <= 256u;
  if (!short) {
    var a = 0u;
    var b = 0u;
    for (var j = li; j < n; j += 256u) {
      let d = entry[list + j].x;
      a = max(a, NONE - d);
      b = max(b, d);
    }
    atomicMax(&nearest, a);
    atomicMax(&farthest, b);
    workgroupBarrier();
  }
  if (li == 0u) {
    atomicStore(&left, 1u);
    if (short) {
      plan = Step(ORDER, 0u, NONE, 0u, 0u, 0u, 0u, NONE);
      atomicStore(&farthest, NONE);
      atomicStore(&pool[1023], n);
    } else {
      plan = Step(ORDER, 0u, NONE - atomicLoad(&nearest) - 1u, 0u, 1024u, 0u, 0u, NONE);
    }
  }

  // the 16 pixels of a block follow each other, so that threads that run together do the same work
  let p = vec2f(corner + 4u * vec2u((li >> 4u) & 3u, li >> 6u) + vec2u(li & 3u, (li >> 2u) & 3u));
  let K = V.job.y;
  var done = p.x >= V.cam.z || p.y >= V.cam.w;
  var T = 1.0;
  var top: array<vec4f, 8>;  // the K largest values so far, in groups of four
  var who: array<u32, 32>;   // the places of their splats in the list
  var low0: vec4f;           // the smallest value of every group
  var low1: vec4f;
  var bar = 0.0;             // the smallest of all once there are K of them, and where it is
  var slot = 0u;
  var kept = 0u;
  for (var q = 0u; q < 8u; q++) { top[q] = vec4f(2.0); }

  loop {
    if (li < 128u) { atomicStore(&near[li], 0u); }
    if (li == 0u) { next(); }
    let s = workgroupUniformLoad(&plan);
    if (s.act == STOP) { break; }

    if (s.act == ORDER) {
      for (var j = li; j < 1024u; j += 256u) { atomicStore(&pool[j], 0u); }
      workgroupBarrier();
      for (var j = li; j < n; j += 256u) {
        let r = rangeOf(entry[list + j], s);
        if (r != NONE) { atomicAdd(&pool[r], 1u); }
      }
      workgroupBarrier();
      // running sums over the ranges
      var mine = 0u;
      for (var j = 4u * li; j < 4u * li + 4u; j++) { mine += atomicLoad(&pool[j]); }
      place[li] = mine;
      workgroupBarrier();
      var run = 0u;
      for (var j = li & 0xf0u; j < li; j++) { run += place[j]; }
      if ((li & 15u) == 15u) { rows[li >> 4u] = run + mine; }
      workgroupBarrier();
      for (var j = 0u; j < (li >> 4u); j++) { run += rows[j]; }
      for (var j = 4u * li; j < 4u * li + 4u; j++) {
        let x = atomicLoad(&pool[j]);
        atomicStore(&pool[j], run);
        run += x;
      }
      workgroupBarrier();
      for (var j = li; j < n; j += 256u) {
        let r = rangeOf(entry[list + j], s);
        if (r != NONE) { order[list + atomicAdd(&pool[r], 1u)] = j; }
      }
      storageBarrier();
      workgroupBarrier();
      continue;
    }

    // sort the batch by depth and number: first every 16 splats, then every splat finds its place among the other groups of 16
    var mine = vec4u(NONE, li, 0u, 0u);
    if (li < s.size) {
      var j = li;
      if (!short) { j = order[list + s.begin + li]; }
      mine = vec4u(entry[list + j], j, 0u);
    }
    depth[li] = mine.x;
    number[li] = mine.y;
    workgroupBarrier();
    var r = li & 0xf0u;
    for (var j = li & 0xf0u; j <= (li | 15u); j++) { r += select(0u, 1u, before(vec4u(depth[j], number[j], 0u, 0u), mine)); }
    data[r] = mine;
    workgroupBarrier();
    let splat = data[li];
    r = li & 15u;
    for (var g = 0u; g < s.size; g += 16u) {
      if (g == (li & 0xf0u)) { continue; }
      var q = g;
      for (var d = 8u; d > 0u; d >>= 1u) { if (before(data[q + d - 1u], splat)) { q += d; } }
      if (before(data[q], splat)) { q++; }
      r += q - g;
    }
    if (splat.x != NONE) {
      number[r] = splat.y;
      place[r] = splat.z;
    }
    workgroupBarrier();

    // look up the ellipses, and mark for every block of 4x4 pixels the splats that it has to look at: a block is out of reach
    // if its centre is farther than the edge of the splat plus half the block
    if (li < s.size) {
      let i = number[li];
      let e = bitcast<vec4f>(ellipse[2u * i]);
      let f = ellipse[2u * i + 1u];
      let c = bitcast<f32>(f.x);
      let o = bitcast<f32>(f.y);
      data[li] = ellipse[2u * i];
      co[li] = vec2f(c, o);
      let first = (max(unpack(f.z), corner) - corner) / 4u;
      let last = min((unpack(f.w) - corner) / 4u, vec2u(3u));
      let far = sqrt(2.0 * max(0.0, log(255.0 * o))) + 1.5 * sqrt(e.z + c + 2.0 * abs(e.w)) + 0.01;
      for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
          let d = vec2f(corner + 4u * vec2u(x, y)) + 1.5 - e.xy;
          if (e.z * d.x * d.x + c * d.y * d.y + 2.0 * e.w * d.x * d.y <= far * far) {
            atomicOr(&near[32u * y + 8u * x + (li >> 5u)], 1u << (li & 31u));
          }
        }
      }
    }
    workgroupBarrier();

    for (var q = 0u; q < 8u && !done; q++) {
      var bits = atomicLoad(&near[8u * (li >> 4u) + q]);
      while (bits != 0u) {
        let j = 32u * q + firstTrailingBit(bits);
        bits &= bits - 1u;
        let e = bitcast<vec4f>(data[j]);
        let c = co[j];
        let d = e.xy - p;
        let power = -0.5 * (e.z * d.x * d.x + c.x * d.y * d.y) - e.w * d.x * d.y;
        if (power > 0.0) { continue; }
        let alpha = min(0.99, c.y * exp(power));
        if (alpha < 1.0 / 255.0) { continue; }
        let after = T * (1.0 - alpha);
        if (after < 0.0001) { done = true; break; }
        let x = alpha * T;
        T = after;
        if (K == 0u) { add(number[j], whole(x), 0u); continue; }
        if (kept < K || x > bar) {
          if (kept < K) { slot = kept; kept++; }
          let g = slot >> 2u;
          top[g][slot & 3u] = x;
          who[slot] = place[j];
          if (kept < K) { continue; }
          if (bar == 0.0) {  // the list is full for the first time
            low0 = vec4f(least(top[0]), least(top[1]), least(top[2]), least(top[3]));
            low1 = vec4f(least(top[4]), least(top[5]), least(top[6]), least(top[7]));
          } else {
            let m = vec4f(least(top[g]));
            low0 = select(low0, m, vec4u(g) == vec4u(0u, 1u, 2u, 3u));
            low1 = select(low1, m, vec4u(g) == vec4u(4u, 5u, 6u, 7u));
          }
          let a = least(low0);
          bar = min(a, least(low1));
          let h = select(4u + at(low1, bar), at(low0, bar), a == bar);
          slot = 4u * h + at(top[h], bar);
        }
        if (T <= bar) { done = true; break; }  // nothing behind can still enter the list
      }
    }
    if (!done) { atomicStore(&left, 1u); }
    workgroupBarrier();
  }

  // The pixels of a tile keep mostly the same splats: add them up here first, so that the scores get one addition per splat
  // and tile instead of one per pixel
  for (var b = 0u; b < n && K > 0u; b += 512u) {
    for (var j = li; j < 1024u; j += 256u) { atomicStore(&pool[j], 0u); }
    workgroupBarrier();
    for (var q = 0u; q < kept; q++) {
      let j = who[q] - b;
      if (j < 512u) {
        let x = whole(top[q >> 2u][q & 3u]);
        if (atomicAdd(&pool[j], x) > 0xffffffffu - x) { atomicAdd(&pool[512u + j], 1u); }
      }
    }
    workgroupBarrier();
    for (var j = li; j < 512u; j += 256u) {
      let x = atomicLoad(&pool[j]);
      let y = atomicLoad(&pool[512u + j]);
      if ((x | y) != 0u) { add(entry[list + b + j].y, x, y); }
    }
    workgroupBarrier();
  }
}`;

// the steps of a render with the buffers they use
const STEPS = [
  [PROJECT, "pos", "opa", "rot", "size", "seen", "ellipse", "count"],
  [SUM, "count", "start", "need"],
  [LIST, "seen", "start", "count", "entry"],
  [BLEND, "ellipse", "entry", "start", "order", "score", "row"],
];
const MOST_SPLATS = 65535 * 256, MOST_TILES = 65536, MOST_RENDERS = 65536;
const STEP = 8;  // milliseconds of work per step

let card = null;  // the graphics card with its compiled shaders, kept for the next computation

// Starts the card and compiles the shaders, which takes a moment: called as soon as a model is chosen. Gives null when the
// browser has no WebGPU. A card imitated in software is slower than contrib_worker.js, so it only serves for tests.
export function warmUp(software = false) {
  return card ||= start(software).catch(() => null);
}

async function start(software) {
  const adapter = await navigator.gpu?.requestAdapter(software ? { forceFallbackAdapter: true } : { powerPreference: "high-performance" });
  if (!adapter || (!software && (adapter.info?.isFallbackAdapter || adapter.isFallbackAdapter))) return null;
  const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
  const made = { device, info: adapter.info || {}, most: Math.min(maxStorageBufferBindingSize, maxBufferSize), error: null };
  const fail = (error) => { made.error ||= error; card = null; };  // the next computation starts anew
  device.lost.then((e) => fail(new Error("the graphics card stopped: " + e.message)));
  device.addEventListener("uncapturederror", (e) => fail(e.error));
  const TYPE = { uniform: "uniform", "storage, read": "read-only-storage", "storage, read_write": "storage" };
  made.programs = await Promise.all(STEPS.map(async ([code]) => {
    const entries = [...code.matchAll(/@binding\((\d+)\) var<([^>]+)>/g)].map(([, k, type]) => ({ binding: +k, visibility: GPUShaderStage.COMPUTE, buffer: { type: TYPE[type] } }));
    const layout = device.createBindGroupLayout({ entries }), compute = { module: device.createShaderModule({ code }), entryPoint: "main" };
    return { layout, pipeline: await device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute }) };
  }));
  return made;
}

export class GpuContribution {
  // null when the browser has no WebGPU, or when the model is too big for the card
  static async create(ply, software = false, room = 0) {
    const made = await warmUp(software), n = ply.count;
    if (!made || 32 * n > made.most || n > MOST_SPLATS) return null;
    made.device.pushErrorScope("out-of-memory");
    const gpu = new GpuContribution(made, ply, room || Math.min(Math.floor(made.most / 8), Math.max(4e6, 2 * n)));
    if (await made.device.popErrorScope()) { gpu.destroy(); return null; }
    return gpu;
  }

  constructor(made, ply, room) {
    const d = made.device, n = ply.count, S = GPUBufferUsage.STORAGE, IN = S | GPUBufferUsage.COPY_DST, OUT = S | GPUBufferUsage.COPY_SRC;
    const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const make = (words, usage = S) => d.createBuffer({ size: 4 * Math.max(4, words), usage });
    const upload = (data) => { const b = make(data.length, IN); d.queue.writeBuffer(b, 0, data); return b; };
    Object.assign(this, { card: made, device: d, info: made.info, n, room });
    this.buffers = {
      view: make(24, UNIFORM), row: make(4, UNIFORM), pos: upload(ply.pos), opa: upload(ply.opa), rot: upload(ply.rot), size: upload(ply.scale),
      seen: make(2 * n), ellipse: make(8 * n), count: make(MOST_TILES, IN), start: make(MOST_TILES + 1), entry: make(2 * room), order: make(room),
      need: make(MOST_RENDERS, OUT), score: make(2 * n, OUT),
    };
    this.steps = STEPS.map(([, ...names], k) => {
      const entries = ["view", ...names].map((name, binding) => ({ binding, resource: { buffer: this.buffers[name] } }));
      return { pipeline: made.programs[k].pipeline, group: d.createBindGroup({ layout: made.programs[k].layout, entries }) };
    });
  }

  // runs steps, each with its numbers of workgroups
  submit(clear, ...work) {
    const enc = this.device.createCommandEncoder();
    if (clear) enc.clearBuffer(clear);
    const pass = enc.beginComputePass();
    for (const [k, x, y = 1] of work) {
      pass.setPipeline(this.steps[k].pipeline);
      pass.setBindGroup(0, this.steps[k].group);
      pass.dispatchWorkgroups(x, y);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  // everything of one render up to the lists of the tiles
  prepare(r, K, number) {
    const { R, t, fx, fy, W, H } = r.view, u = new ArrayBuffer(96), f = new Float32Array(u), i = new Uint32Array(u);
    for (let k = 0; k < 3; k++) f.set([R[3 * k], R[3 * k + 1], R[3 * k + 2], t[k]], 4 * k);
    f.set([fx, fy, W, H], 12);
    i.set([Math.ceil(W / 16), Math.ceil(H / 16), r.y0, r.y1, this.n, K, this.room, number], 16);
    this.device.queue.writeBuffer(this.buffers.view, 0, u);
    const groups = Math.ceil(this.n / 256);
    this.submit(this.buffers.count, [0, groups], [1, 1], [2, groups]);
  }

  // blend some rows of tiles
  blendRows(r, y0, y1) {
    this.device.queue.writeBuffer(this.buffers.row, 0, new Uint32Array([y0, 0, 0, 0]));
    this.submit(null, [3, Math.ceil(r.view.W / 16), y1 - y0]);
  }

  async read(buffer) {
    const d = this.device, to = d.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, to, 0, buffer.size);
    d.queue.submit([enc.finish()]);
    await to.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(to.getMappedRange().slice(0));
    to.destroy();
    if (this.card.error) throw this.card.error;
    return out;
  }

  // The scores of all splats over these views. progress(done) is called after every view; pause() may make the card wait.
  async run(views, K, progress = () => {}, pause = async () => {}) {
    const rows = (v) => Math.ceil(v.H / 16);
    if (views.some((v) => Math.max(v.W, v.H) > 4096)) throw new Error("the pictures are too big");
    let todo = views.map((view) => ({ view, y0: 0, y1: rows(view) }));
    let ms = 100, last = performance.now(), done = 0;  // ms: time per render, measured while the card always has work
    const waiting = [];                                 // steps the card has not finished yet, and whether they end a render
    const finish = async () => {
      const [step, end] = waiting.shift();
      await step;
      if (this.card.error) throw this.card.error;
      if (!end) return;
      const now = performance.now();
      ms = (ms + now - last) / 2;
      last = now;
      if (done < views.length) progress(++done);
    };
    while (todo.length) {
      if (todo.length > MOST_RENDERS) throw new Error("too many views");
      for (const [k, r] of todo.entries()) {
        await pause();
        // a slow card gets a render in parts: everything up to the tile lists, then some rows of tiles at a time
        const parts = Math.min(Math.ceil(ms / STEP), r.y1 - r.y0 + 1), cut = (p) => r.y0 + Math.round((p * (r.y1 - r.y0)) / Math.max(1, parts - 1));
        for (let p = 0; p < parts; p++) {
          if (p === 0) this.prepare(r, K, k);
          if (parts === 1) this.blendRows(r, r.y0, r.y1);
          else if (p > 0) this.blendRows(r, cut(p - 1), cut(p));
          waiting.push([this.device.queue.onSubmittedWorkDone(), p === parts - 1]);
          while (waiting.length >= Math.max(2, (2 * STEP * parts) / ms)) await finish();
        }
      }
      while (waiting.length) await finish();
      // views with more tile entries than there is room for: again, in parts
      const need = await this.read(this.buffers.need), again = [];
      for (const [k, r] of todo.entries()) {
        if (need[k] <= this.room) continue;
        const parts = Math.min(r.y1 - r.y0, Math.ceil((1.3 * need[k]) / this.room));
        if (parts < 2) throw new Error("the model is too dense for the graphics card");
        for (let p = 0; p < parts; p++) again.push({ view: r.view, y0: r.y0 + Math.floor((p * (r.y1 - r.y0)) / parts), y1: r.y0 + Math.floor(((p + 1) * (r.y1 - r.y0)) / parts) });
      }
      todo = again;
    }
    const s = await this.read(this.buffers.score), out = new Float64Array(this.n);
    for (let i = 0; i < this.n; i++) out[i] = (s[2 * i + 1] * 4294967296 + s[2 * i]) / 268435456;
    return out;
  }

  destroy() { for (const b of Object.values(this.buffers)) b.destroy(); }
}

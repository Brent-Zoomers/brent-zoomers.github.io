// PRoGS contribution pass, blending stage on the GPU (WebGPU compute).
//
// The CPU workers (contrib_worker.js, prep mode) project, depth-sort and bin each view into
// 16x16 tiles exactly like the 3DGS rasterizer; this kernel then does what renderCUDA does:
// one workgroup per tile, splats fetched in batches of 256 into shared memory, front-to-back
// blending with alpha <= 0.99, alpha >= 1/255 and the 1e-4 transmittance stop. Each pixel keeps
// its K largest T * alpha and adds them to the splats' scores (float atomics via compare-exchange).

const WGSL = /* wgsl */ `
struct Params { W: u32, H: u32, gx: u32, K: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> g2d: array<f32>;        // 6 per visible splat: x, y, conic a, b, c, opacity
@group(0) @binding(2) var<storage, read> vid: array<u32>;        // global splat id per visible splat
@group(0) @binding(3) var<storage, read> entries: array<u32>;    // per tile, visible splats front to back
@group(0) @binding(4) var<storage, read> tileStart: array<u32>;  // nTiles + 1
@group(0) @binding(5) var<storage, read_write> acc: array<atomic<u32>>;  // f32 bits, per global splat

const MAXK: u32 = 32u;
var<workgroup> sh_xy: array<vec2f, 256>;
var<workgroup> sh_con: array<vec4f, 256>;   // conic a, b, c, opacity
var<workgroup> sh_id: array<u32, 256>;
var<workgroup> wg_range: vec2u;
var<workgroup> wg_done: atomic<u32>;
var<workgroup> wg_all: u32;

fn addF(i: u32, v: f32) {
  var old = atomicLoad(&acc[i]);
  loop {
    let r = atomicCompareExchangeWeak(&acc[i], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (r.exchanged) { break; }
    old = r.old_value;
  }
}

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u,
        @builtin(local_invocation_index) li: u32) {
  let tile = wid.y * P.gx + wid.x;
  if (li == 0u) { wg_range = vec2u(tileStart[tile], tileStart[tile + 1u]); }
  let range = workgroupUniformLoad(&wg_range);
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let inside = px < P.W && py < P.H;
  var done = !inside;
  let pf = vec2f(f32(px), f32(py));
  var T = 1.0;
  var topW: array<f32, 32>;
  var topI: array<u32, 32>;
  var n = 0u;
  var minK = 0u;
  let K = P.K;
  let count = range.y - range.x;
  let rounds = (count + 255u) / 256u;
  for (var r = 0u; r < rounds; r++) {
    if (li == 0u) { atomicStore(&wg_done, 0u); }
    workgroupBarrier();
    if (done) { atomicAdd(&wg_done, 1u); }
    workgroupBarrier();
    if (li == 0u) { wg_all = atomicLoad(&wg_done); }
    if (workgroupUniformLoad(&wg_all) == 256u) { break; }

    let e = r * 256u + li;
    if (e < count) {
      let k = entries[range.x + e];
      let o = 6u * k;
      sh_xy[li] = vec2f(g2d[o], g2d[o + 1u]);
      sh_con[li] = vec4f(g2d[o + 2u], g2d[o + 3u], g2d[o + 4u], g2d[o + 5u]);
      sh_id[li] = vid[k];
    }
    workgroupBarrier();
    let m = min(256u, count - r * 256u);
    for (var j = 0u; j < m && !done; j++) {
      let d = sh_xy[j] - pf;
      let c = sh_con[j];
      let power = -0.5 * (c.x * d.x * d.x + c.z * d.y * d.y) - c.y * d.x * d.y;
      if (power > 0.0) { continue; }
      let alpha = min(0.99, c.w * exp(power));
      if (alpha < 1.0 / 255.0) { continue; }
      let testT = T * (1.0 - alpha);
      if (testT < 0.0001) { done = true; break; }
      let w = alpha * T;
      let id = sh_id[j];
      if (K == 0u) {
        addF(id, w);
      } else if (n < K) {
        topW[n] = w; topI[n] = id;
        if (w < topW[minK]) { minK = n; }
        n++;
      } else if (w > topW[minK]) {
        topW[minK] = w; topI[minK] = id;
        for (var q = 0u; q < K; q++) { if (topW[q] < topW[minK]) { minK = q; } }
      }
      T = testT;
    }
    workgroupBarrier();
  }
  for (var q = 0u; q < n; q++) { addF(topI[q], topW[q]); }
}
`;

export class GpuContribution {
  // Returns null when WebGPU is unavailable. forceFallback requests the software adapter (tests).
  static async create(nSplats, forceFallback = false) {
    if (!navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter(forceFallback ? { forceFallbackAdapter: true } : { powerPreference: "high-performance" });
    if (!adapter) return null;
    const lim = adapter.limits;
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize, maxBufferSize: lim.maxBufferSize },
    });
    const info = adapter.info || {};
    return new GpuContribution(device, nSplats, info);
  }

  constructor(device, n, info) {
    this.device = device; this.n = n; this.info = info;
    this.maxBinding = device.limits.maxStorageBufferBindingSize;
    const module = device.createShaderModule({ code: WGSL });
    this.pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
    this.acc = device.createBuffer({ size: Math.max(16, 4 * n), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bufs = {};
    this.lost = false;
    device.lost.then(() => { this.lost = true; });
  }

  // can this view be blended on the GPU (buffer size limits)?
  fits(b) { return 4 * Math.max(b.entries.length, 6 * b.nVis) <= this.maxBinding; }

  _buffer(name, bytes) {
    const size = Math.max(16, Math.ceil(bytes / 16) * 16);
    let b = this.bufs[name];
    if (!b || b.size < size) {
      if (b) b.destroy();
      b = this.bufs[name] = this.device.createBuffer({ size: Math.ceil(size * 1.25 / 16) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    }
    return b;
  }

  // queue one binned view (from the prep worker); K = contributions kept per pixel (0 = all)
  blend(b, K) {
    const d = this.device, q = d.queue;
    const g = this._buffer("g2d", b.g2d.byteLength), v = this._buffer("vid", b.vid.byteLength);
    const e = this._buffer("entries", b.entries.byteLength), t = this._buffer("tiles", b.tileStart.byteLength);
    q.writeBuffer(g, 0, b.g2d); q.writeBuffer(v, 0, b.vid);
    q.writeBuffer(e, 0, b.entries); q.writeBuffer(t, 0, b.tileStart);
    q.writeBuffer(this.params, 0, new Uint32Array([b.W, b.H, b.gx, K]));
    const bind = d.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [this.params, g, v, e, t, this.acc].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(b.gx, b.gy);
    pass.end();
    q.submit([enc.finish()]);
  }

  idle() { return this.device.queue.onSubmittedWorkDone(); }

  async result() {
    const d = this.device;
    const read = d.createBuffer({ size: this.acc.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.acc, 0, read, 0, this.acc.size);
    d.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const f = new Float32Array(read.getMappedRange().slice(0, 4 * this.n));
    read.unmap(); read.destroy();
    return Float64Array.from(f);
  }

  destroy() {
    for (const b of Object.values(this.bufs)) b.destroy();
    this.acc.destroy(); this.params.destroy();
    this.device.destroy();
  }
}

// Camera poses: 3DGS cameras.json, or COLMAP cameras + images (.txt or .bin).
// Every camera becomes {name, W, H, fx, fy, R: [9] world->camera (row-major), t: [3]},
// in COLMAP's convention (x right, y down, z forward), the frame 3DGS trains in.

function quatToR(w, x, y, z) {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

// 3DGS writes rotation = camera->world rotation (rows) and position = camera centre.
export function parseCamerasJson(text) {
  const list = JSON.parse(text);
  if (!Array.isArray(list) || !list.length || !list[0].rotation) throw new Error("not a 3DGS cameras.json");
  return list.map((c) => {
    const r = c.rotation, p = c.position;
    const R = [r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2]];
    const t = [0, 1, 2].map((k) => -(R[3 * k] * p[0] + R[3 * k + 1] * p[1] + R[3 * k + 2] * p[2]));
    return { name: c.img_name, W: c.width, H: c.height, fx: c.fx, fy: c.fy, R, t };
  });
}

function focal(model, params) {
  const single = ["SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "FOV"];
  return single.includes(model) ? [params[0], params[0]] : [params[0], params[1]];
}

export function parseColmapText(camerasTxt, imagesTxt) {
  const cams = {};
  for (const line of camerasTxt.split("\n")) {
    if (!line.trim() || line.startsWith("#")) continue;
    const w = line.trim().split(/\s+/);
    const [fx, fy] = focal(w[1], w.slice(4).map(Number));
    cams[w[0]] = { W: +w[2], H: +w[3], fx, fy };
  }
  const out = [];
  const lines = imagesTxt.split("\n").filter((l) => !l.startsWith("#"));
  for (let i = 0; i < lines.length; i++) {
    const w = lines[i].trim().split(/\s+/);
    if (w.length < 10) continue;
    const cam = cams[w[8]];
    if (!cam) throw new Error("images.txt refers to unknown camera " + w[8]);
    out.push({ name: w.slice(9).join(" "), ...cam, R: quatToR(+w[1], +w[2], +w[3], +w[4]), t: [+w[5], +w[6], +w[7]] });
    i++; // skip the 2D points line
  }
  return out;
}

const MODEL_PARAMS = { 0: ["SIMPLE_PINHOLE", 3], 1: ["PINHOLE", 4], 2: ["SIMPLE_RADIAL", 4], 3: ["RADIAL", 5],
  4: ["OPENCV", 8], 5: ["OPENCV_FISHEYE", 8], 6: ["FULL_OPENCV", 12], 7: ["FOV", 5],
  8: ["SIMPLE_RADIAL_FISHEYE", 4], 9: ["RADIAL_FISHEYE", 5], 10: ["THIN_PRISM_FISHEYE", 12] };

export function parseColmapBinary(camerasBin, imagesBin) {
  const cams = {};
  let d = new DataView(camerasBin), o = 8;
  const nc = Number(d.getBigUint64(0, true));
  for (let k = 0; k < nc; k++) {
    const id = d.getInt32(o, true), model = d.getInt32(o + 4, true);
    const W = Number(d.getBigUint64(o + 8, true)), H = Number(d.getBigUint64(o + 16, true));
    o += 24;
    const [name, np] = MODEL_PARAMS[model] || [null, 0];
    if (!name) throw new Error("unknown COLMAP camera model " + model);
    const params = [];
    for (let p = 0; p < np; p++, o += 8) params.push(d.getFloat64(o, true));
    const [fx, fy] = focal(name, params);
    cams[id] = { W, H, fx, fy };
  }
  d = new DataView(imagesBin); o = 8;
  const ni = Number(d.getBigUint64(0, true)), out = [];
  const bytes = new Uint8Array(imagesBin);
  for (let k = 0; k < ni; k++) {
    const q = [1, 2, 3, 4].map((j) => d.getFloat64(o + 4 + 8 * (j - 1), true));
    const t = [0, 1, 2].map((j) => d.getFloat64(o + 36 + 8 * j, true));
    const camId = d.getInt32(o + 60, true);
    o += 64;
    let e = o; while (bytes[e] !== 0) e++;
    const name = new TextDecoder().decode(bytes.subarray(o, e));
    o = e + 1;
    const np = Number(d.getBigUint64(o, true));
    o += 8 + 24 * np;
    out.push({ name, ...cams[camId], R: quatToR(q[0], q[1], q[2], q[3]), t });
  }
  return out;
}

// 3DGS --eval holds out every 8th image (sorted by name) as a test view.
export function splitTrainTest(cameras) {
  const sorted = [...cameras].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return { train: sorted.filter((_, i) => i % 8 !== 0), test: sorted.filter((_, i) => i % 8 === 0) };
}

// Camera centre in world space: C = -R^T t.
export function cameraCenter(c) {
  const R = c.R, t = c.t;
  return [0, 1, 2].map((k) => -(R[k] * t[0] + R[3 + k] * t[1] + R[6 + k] * t[2]));
}

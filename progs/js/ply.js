// Read a 3D Gaussian Splatting .ply (binary little endian), and write it back in a
// new order, as .ply or as an antimatter15-style .splat.

const TYPES = {
  char: ["getInt8", 1], int8: ["getInt8", 1], uchar: ["getUint8", 1], uint8: ["getUint8", 1],
  short: ["getInt16", 2], int16: ["getInt16", 2], ushort: ["getUint16", 2], uint16: ["getUint16", 2],
  int: ["getInt32", 4], int32: ["getInt32", 4], uint: ["getUint32", 4], uint32: ["getUint32", 4],
  float: ["getFloat32", 4], float32: ["getFloat32", 4], double: ["getFloat64", 8], float64: ["getFloat64", 8],
};

export function parsePly(buffer) {
  const bytes = new Uint8Array(buffer);
  const marker = new TextEncoder().encode("end_header\n");
  let end = -1;
  outer: for (let i = 0; i < Math.min(bytes.length, 1 << 20); i++) {
    for (let j = 0; j < marker.length; j++) if (bytes[i + j] !== marker[j]) continue outer;
    end = i + marker.length; break;
  }
  if (end < 0) throw new Error("not a PLY file (no end_header)");
  const header = new TextDecoder().decode(bytes.subarray(0, end));
  if (!/format binary_little_endian/.test(header)) throw new Error("only binary little-endian PLY files are supported");

  let count = 0, inVertex = false, stride = 0, seenVertex = false, before = 0;
  const props = {};
  for (const line of header.split("\n")) {
    const w = line.trim().split(/\s+/);
    if (w[0] === "element") {
      if (seenVertex && !inVertex) continue;
      inVertex = w[1] === "vertex";
      if (inVertex) { count = parseInt(w[2]); seenVertex = true; }
      else if (!seenVertex) throw new Error("elements before 'vertex' are not supported");
    } else if (w[0] === "property" && inVertex) {
      if (w[1] === "list") throw new Error("list properties are not supported");
      const t = TYPES[w[1]];
      if (!t) throw new Error("unknown PLY type " + w[1]);
      props[w[2]] = { offset: stride, getter: t[0] };
      stride += t[1];
    }
  }
  for (const name of ["x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    if (!(name in props)) throw new Error(`missing property '${name}': is this a 3D Gaussian Splatting .ply?`);
  if (end + count * stride > bytes.length) throw new Error("file is truncated");

  const view = new DataView(buffer, end);
  const get = (name) => {
    const p = props[name], out = new Float32Array(count), g = view[p.getter].bind(view);
    for (let i = 0, o = p.offset; i < count; i++, o += stride) out[i] = g(o, true);
    return out;
  };
  const x = get("x"), y = get("y"), z = get("z");
  const pos = new Float32Array(3 * count);
  for (let i = 0; i < count; i++) { pos[3 * i] = x[i]; pos[3 * i + 1] = y[i]; pos[3 * i + 2] = z[i]; }
  const s0 = get("scale_0"), s1 = get("scale_1"), s2 = get("scale_2");
  const q0 = get("rot_0"), q1 = get("rot_1"), q2 = get("rot_2"), q3 = get("rot_3");
  const opRaw = get("opacity");
  const hasColor = "f_dc_0" in props;
  const dc = hasColor ? [get("f_dc_0"), get("f_dc_1"), get("f_dc_2")] : null;

  // activations as in 3DGS: scale = exp, opacity = sigmoid, rotation = normalised quaternion (w, x, y, z)
  const cov = new Float32Array(6 * count), opa = new Float32Array(count), logVol = new Float32Array(count);
  const color = new Float32Array(3 * count), rot = new Float32Array(4 * count), scale = new Float32Array(3 * count);
  for (let i = 0; i < count; i++) {
    opa[i] = 1 / (1 + Math.exp(-opRaw[i]));
    logVol[i] = s0[i] + s1[i] + s2[i];
    const sx = Math.exp(s0[i]), sy = Math.exp(s1[i]), sz = Math.exp(s2[i]);
    scale[3 * i] = sx; scale[3 * i + 1] = sy; scale[3 * i + 2] = sz;
    let r = q0[i], qx = q1[i], qy = q2[i], qz = q3[i];
    const n = Math.hypot(r, qx, qy, qz) || 1; r /= n; qx /= n; qy /= n; qz /= n;
    rot[4 * i] = r; rot[4 * i + 1] = qx; rot[4 * i + 2] = qy; rot[4 * i + 3] = qz;
    // R from the quaternion (3DGS build_rotation), M = R S, Sigma = M M^T
    const m00 = (1 - 2 * (qy * qy + qz * qz)) * sx, m01 = 2 * (qx * qy - r * qz) * sy, m02 = 2 * (qx * qz + r * qy) * sz;
    const m10 = 2 * (qx * qy + r * qz) * sx, m11 = (1 - 2 * (qx * qx + qz * qz)) * sy, m12 = 2 * (qy * qz - r * qx) * sz;
    const m20 = 2 * (qx * qz - r * qy) * sx, m21 = 2 * (qy * qz + r * qx) * sy, m22 = (1 - 2 * (qx * qx + qy * qy)) * sz;
    const c = 6 * i;
    cov[c] = m00 * m00 + m01 * m01 + m02 * m02;
    cov[c + 1] = m00 * m10 + m01 * m11 + m02 * m12;
    cov[c + 2] = m00 * m20 + m01 * m21 + m02 * m22;
    cov[c + 3] = m10 * m10 + m11 * m11 + m12 * m12;
    cov[c + 4] = m10 * m20 + m11 * m21 + m12 * m22;
    cov[c + 5] = m20 * m20 + m21 * m21 + m22 * m22;
    for (let ch = 0; ch < 3; ch++)
      color[3 * i + ch] = hasColor ? Math.min(1, Math.max(0, 0.5 + 0.28209479177387814 * dc[ch][i])) : 0.7;
  }
  return { count, stride, headerBytes: end, header, buffer, pos, cov, opa, opRaw, logVol, color, rot, scale };
}

// The model's rows in `order` (first `n` of them) as a .ply Blob with the original header.
export function orderedPlyBlob(ply, order, n) {
  const header = ply.header.replace(/element vertex \d+/, `element vertex ${n}`);
  const src = new Uint8Array(ply.buffer, ply.headerBytes);
  const out = new Uint8Array(n * ply.stride);
  for (let k = 0; k < n; k++) {
    const o = order[k] * ply.stride;
    out.set(src.subarray(o, o + ply.stride), k * ply.stride);
  }
  return new Blob([header, out], { type: "application/octet-stream" });
}

// antimatter15/splat format: per splat 32 bytes = position f32x3, scale f32x3,
// colour + opacity u8x4, rotation u8x4 (w, x, y, z mapped from [-1, 1]).
export function orderedSplatBlob(ply, order, n) {
  const out = new ArrayBuffer(32 * n);
  const f = new Float32Array(out), u = new Uint8Array(out);
  for (let k = 0; k < n; k++) {
    const i = order[k];
    f.set(ply.pos.subarray(3 * i, 3 * i + 3), 8 * k);
    f.set(ply.scale.subarray(3 * i, 3 * i + 3), 8 * k + 3);
    const b = 32 * k + 24;
    u[b] = Math.round(ply.color[3 * i] * 255); u[b + 1] = Math.round(ply.color[3 * i + 1] * 255);
    u[b + 2] = Math.round(ply.color[3 * i + 2] * 255); u[b + 3] = Math.round(ply.opa[i] * 255);
    for (let c = 0; c < 4; c++) u[b + 4 + c] = Math.max(0, Math.min(255, Math.round(ply.rot[4 * i + c] * 128 + 128)));
  }
  return new Blob([out], { type: "application/octet-stream" });
}

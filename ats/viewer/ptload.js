// Reads a PyTorch checkpoint (torch.save zip format) in the browser: the zip's central directory, the pickled
// structure in data.pkl (a minimal pickle machine for what torch.save writes), and the raw tensor bytes, sliced
// from the File on demand so that a 1 GB checkpoint is never read in one piece.
// readTorchFile(file) resolves to the unpickled object, with each tensor as
// {dtype, shape, numel, read(start, count) -> Promise<Float32Array>} (start and count in elements).
(function (global) {
  'use strict';

  async function bytes(file, start, end) {
    return new Uint8Array(await file.slice(start, end).arrayBuffer());
  }

  // Zip central directory -> {name: {offset (local header), size}}; zip64 aware, stored (uncompressed) entries only.
  async function readZipIndex(file) {
    const tailLen = Math.min(file.size, 65557 + 20);
    const tail = await bytes(file, file.size - tailLen, file.size);
    const dv = new DataView(tail.buffer);
    let eocd = -1;
    for (let i = tail.length - 22; i >= 0; i--) {
      if (dv.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
    }
    if (eocd < 0) throw new Error('Not a zip file (is this a torch.save checkpoint?)');
    let count = dv.getUint16(eocd + 10, true);
    let cdSize = dv.getUint32(eocd + 12, true);
    let cdOffset = dv.getUint32(eocd + 16, true);
    if (cdOffset === 0xffffffff || count === 0xffff) {
      // zip64 end of central directory locator, just before the EOCD
      const loc = eocd - 20;
      if (loc < 0 || dv.getUint32(loc, true) !== 0x07064b50) throw new Error('Broken zip64 directory');
      const z64 = Number(dv.getBigUint64(loc + 8, true));
      const rec = new DataView((await bytes(file, z64, z64 + 56)).buffer);
      count = Number(rec.getBigUint64(32, true));
      cdSize = Number(rec.getBigUint64(40, true));
      cdOffset = Number(rec.getBigUint64(48, true));
    }
    const cd = await bytes(file, cdOffset, cdOffset + cdSize);
    const cv = new DataView(cd.buffer);
    const out = {};
    const dec = new TextDecoder();
    let p = 0;
    for (let k = 0; k < count; k++) {
      if (cv.getUint32(p, true) !== 0x02014b50) throw new Error('Broken zip central directory');
      const method = cv.getUint16(p + 10, true);
      let size = cv.getUint32(p + 24, true);
      const nameLen = cv.getUint16(p + 28, true), extraLen = cv.getUint16(p + 30, true), commentLen = cv.getUint16(p + 32, true);
      let offset = cv.getUint32(p + 42, true);
      const name = dec.decode(cd.subarray(p + 46, p + 46 + nameLen));
      // zip64 extra field: the 64-bit values that are 0xffffffff above, in the order (uncompressed, compressed, offset)
      let e = p + 46 + nameLen;
      const eEnd = e + extraLen;
      while (e + 4 <= eEnd) {
        const id = cv.getUint16(e, true), len = cv.getUint16(e + 2, true);
        if (id === 1) {
          let q = e + 4;
          if (size === 0xffffffff) { size = Number(cv.getBigUint64(q, true)); q += 8; }
          if (cv.getUint32(p + 20, true) === 0xffffffff) q += 8;
          if (offset === 0xffffffff) { offset = Number(cv.getBigUint64(q, true)); q += 8; }
        }
        e += 4 + len;
      }
      out[name] = { method, size, header: offset };
      p += 46 + nameLen + extraLen + commentLen;
    }
    return out;
  }

  async function dataStart(file, entry) {
    if (entry.start !== undefined) return entry.start;
    const h = new DataView((await bytes(file, entry.header, entry.header + 30)).buffer);
    if (h.getUint32(0, true) !== 0x04034b50) throw new Error('Broken zip local header');
    entry.start = entry.header + 30 + h.getUint16(26, true) + h.getUint16(28, true);
    return entry.start;
  }

  // Minimal unpickler for torch.save's data.pkl (protocol 2): enough opcodes for state dicts of tensors and numbers.
  function unpickle(buf, persistentLoad) {
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const dec = new TextDecoder();
    const stack = [], memo = {}, marks = [];
    let p = 0;
    const popMark = () => { const m = marks.pop(); return stack.splice(m); };
    const callables = {
      'collections OrderedDict': () => ({}),
      'torch._utils _rebuild_tensor_v2': (storage, offset, size, stride) => ({ __tensor: true, storage, offset, shape: size, stride }),
      'torch._utils _rebuild_tensor': (storage, offset, size, stride) => ({ __tensor: true, storage, offset, shape: size, stride }),
      'torch._utils _rebuild_parameter': (t) => t,
      'torch._utils _rebuild_parameter_with_state': (t) => t,
      'builtins set': (items) => items || [],
    };
    const storageTypes = { FloatStorage: 'float32', HalfStorage: 'float16', BFloat16Storage: 'bfloat16',
                           DoubleStorage: 'float64', IntStorage: 'int32', LongStorage: 'int64', BoolStorage: 'bool',
                           ByteStorage: 'uint8' };
    for (;;) {
      const op = buf[p++];
      switch (op) {
        case 0x80: p++; break;                                               // PROTO
        case 0x95: p += 8; break;                                            // FRAME
        case 0x7d: stack.push({}); break;                                    // EMPTY_DICT
        case 0x5d: stack.push([]); break;                                    // EMPTY_LIST
        case 0x29: stack.push([]); break;                                    // EMPTY_TUPLE
        case 0x28: marks.push(stack.length); break;                          // MARK
        case 0x71: memo[buf[p++]] = stack[stack.length - 1]; break;          // BINPUT
        case 0x72: memo[dv.getUint32(p, true)] = stack[stack.length - 1]; p += 4; break;   // LONG_BINPUT
        case 0x94: memo[Object.keys(memo).length] = stack[stack.length - 1]; break;         // MEMOIZE
        case 0x68: stack.push(memo[buf[p++]]); break;                        // BINGET
        case 0x6a: stack.push(memo[dv.getUint32(p, true)]); p += 4; break;   // LONG_BINGET
        case 0x58: { const n = dv.getUint32(p, true); stack.push(dec.decode(buf.subarray(p + 4, p + 4 + n))); p += 4 + n; break; }   // BINUNICODE
        case 0x8c: { const n = buf[p]; stack.push(dec.decode(buf.subarray(p + 1, p + 1 + n))); p += 1 + n; break; }                 // SHORT_BINUNICODE
        case 0x4b: stack.push(buf[p++]); break;                              // BININT1
        case 0x4d: stack.push(dv.getUint16(p, true)); p += 2; break;         // BININT2
        case 0x4a: stack.push(dv.getInt32(p, true)); p += 4; break;          // BININT
        case 0x8a: {                                                         // LONG1
          const n = buf[p++]; let v = 0;
          for (let i = n - 1; i >= 0; i--) v = v * 256 + buf[p + i];
          if (n && buf[p + n - 1] & 0x80) v -= Math.pow(256, n);
          stack.push(v); p += n; break;
        }
        case 0x47: stack.push(dv.getFloat64(p, false)); p += 8; break;       // BINFLOAT
        case 0x4e: stack.push(null); break;                                  // NONE
        case 0x88: stack.push(true); break;                                  // NEWTRUE
        case 0x89: stack.push(false); break;                                 // NEWFALSE
        case 0x74: stack.push(popMark()); break;                             // TUPLE
        case 0x85: stack.push([stack.pop()]); break;                         // TUPLE1
        case 0x86: { const b = stack.pop(), a = stack.pop(); stack.push([a, b]); break; }               // TUPLE2
        case 0x87: { const c = stack.pop(), b = stack.pop(), a = stack.pop(); stack.push([a, b, c]); break; }   // TUPLE3
        case 0x61: { const v = stack.pop(); stack[stack.length - 1].push(v); break; }                  // APPEND
        case 0x65: { const items = popMark(); stack[stack.length - 1].push(...items); break; }          // APPENDS
        case 0x73: { const v = stack.pop(), k = stack.pop(); stack[stack.length - 1][k] = v; break; }   // SETITEM
        case 0x75: {                                                                                    // SETITEMS
          const items = popMark(), d = stack[stack.length - 1];
          for (let i = 0; i < items.length; i += 2) d[items[i]] = items[i + 1];
          break;
        }
        case 0x63: {                                                         // GLOBAL "module\nname\n"
          let e1 = buf.indexOf(10, p); const mod = dec.decode(buf.subarray(p, e1));
          let e2 = buf.indexOf(10, e1 + 1); const name = dec.decode(buf.subarray(e1 + 1, e2));
          p = e2 + 1;
          const key = mod + ' ' + name;
          if (mod === 'torch' && storageTypes[name]) stack.push({ __storageType: storageTypes[name] });
          else stack.push(callables[key] || { __unknown: key });
          break;
        }
        case 0x51: stack.push(persistentLoad(stack.pop(), storageTypes)); break;   // BINPERSID
        case 0x52: {                                                         // REDUCE
          const args = stack.pop(), fn = stack.pop();
          if (typeof fn !== 'function') throw new Error('Unsupported object in checkpoint: ' + (fn && fn.__unknown));
          stack.push(fn(...args));
          break;
        }
        case 0x62: { stack.pop(); break; }                                   // BUILD (state ignored)
        case 0x2e: return stack.pop();                                       // STOP
        default: throw new Error('Unsupported pickle opcode 0x' + op.toString(16));
      }
    }
  }

  function halfToFloat(h) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) return s * f * Math.pow(2, -24);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * (1 + f / 1024) * Math.pow(2, e - 15);
  }

  async function readTorchFile(file) {
    const index = await readZipIndex(file);
    const pklName = Object.keys(index).find((n) => n.endsWith('/data.pkl') || n === 'data.pkl');
    if (!pklName) throw new Error('No data.pkl in the checkpoint');
    const prefix = pklName.slice(0, pklName.length - 'data.pkl'.length);
    const pklEntry = index[pklName];
    const s0 = await dataStart(file, pklEntry);
    const pkl = await bytes(file, s0, s0 + pklEntry.size);
    const storages = {};
    const obj = unpickle(pkl, (pid) => {
      // ('storage', storage type, key, location, numel)
      const key = pid[2];
      if (!storages[key]) storages[key] = { key, dtype: pid[1].__storageType, entry: index[prefix + 'data/' + key] };
      return storages[key];
    });
    const SIZE = { float32: 4, float16: 2, bfloat16: 2, float64: 8, int32: 4, int64: 8, uint8: 1, bool: 1 };
    const wrap = (t) => {
      const st = t.storage;
      if (!st.entry) throw new Error('Missing tensor data ' + st.key);
      if (st.entry.method !== 0) throw new Error('Compressed checkpoints are not supported');
      // contiguous (row-major) tensors only; an empty tensor (such as features_rest of degree 0) has no layout to check
      let expect = 1;
      for (let i = t.shape.length - 1; i >= 0 && !t.shape.includes(0); i--) {
        if (t.shape[i] > 1 && t.stride[i] !== expect) throw new Error('Non-contiguous tensor in checkpoint');
        expect *= t.shape[i];
      }
      const numel = t.shape.reduce((a, b) => a * b, 1);
      const esz = SIZE[st.dtype];
      return {
        dtype: st.dtype, shape: t.shape, numel,
        // elements [start, start + count) as Float32Array
        read: async (start, count) => {
          const base = await dataStart(file, st.entry);
          const b0 = base + (t.offset + start) * esz;
          const raw = (await file.slice(b0, b0 + count * esz).arrayBuffer());
          if (st.dtype === 'float32') return new Float32Array(raw);
          const out = new Float32Array(count);
          if (st.dtype === 'float16') { const h = new Uint16Array(raw); for (let i = 0; i < count; i++) out[i] = halfToFloat(h[i]); }
          else if (st.dtype === 'bfloat16') { const h = new Uint16Array(raw), u = new Uint32Array(out.buffer); for (let i = 0; i < count; i++) u[i] = h[i] << 16; }
          else if (st.dtype === 'float64') { const d = new Float64Array(raw); for (let i = 0; i < count; i++) out[i] = d[i]; }
          else throw new Error('Unsupported tensor type ' + st.dtype);
          return out;
        },
      };
    };
    const walk = (v) => {
      if (v && v.__tensor) return wrap(v);
      if (Array.isArray(v)) return v.map(walk);
      if (v && typeof v === 'object' && !v.__storageType) { const o = {}; for (const k in v) o[k] = walk(v[k]); return o; }
      return v;
    };
    return walk(obj);
  }

  global.readTorchFile = readTorchFile;
})(window);

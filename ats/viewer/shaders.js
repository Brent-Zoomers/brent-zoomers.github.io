// GLSL for the web viewer. The per-triangle and per-pixel code follows the CUDA rasterizer (forward.cu, pixel_integral.h):
// image coordinates with pixel centers at integers and y down, outward side normals, w = 1 / phi(incenter).
(function (global) {
  'use strict';

  const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
`;

  // Per triangle: SH -> RGB for the current camera, one texel per triangle.
  const COLOR_VS = HEADER + `
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;

  const COLOR_FS = HEADER + `
uniform sampler2D uPos;
uniform sampler2D uSH;
uniform int uPosW, uSHW, uSHTexels, uDeg, uP, uColW;
uniform vec3 uCam;
out vec4 frag;

vec4 tex(sampler2D t, int w, int i) { return texelFetch(t, ivec2(i % w, i / w), 0); }

vec4 T[12];
vec3 coef(int c) {
  int f = 3 * c;
  return vec3(T[f / 4][f % 4], T[(f + 1) / 4][(f + 1) % 4], T[(f + 2) / 4][(f + 2) % 4]);
}

void main() {
  int idx = int(gl_FragCoord.y) * uColW + int(gl_FragCoord.x);
  if (idx >= uP) { frag = vec4(0.0); return; }
  vec4 a = tex(uPos, uPosW, 3 * idx), b = tex(uPos, uPosW, 3 * idx + 1), c = tex(uPos, uPosW, 3 * idx + 2);
  vec3 center = (a.xyz + vec3(a.w, b.xy) + vec3(b.zw, c.x)) / 3.0;
  for (int k = 0; k < 12; k++) if (k < uSHTexels) T[k] = tex(uSH, uSHW, uSHTexels * idx + k);
  // As in Triangle Splatting's CUDA code, which passes (glm::vec3)(x, y, z), a comma expression, as the position:
  // the SH are trained for the direction from the camera to (z, z, z), so the viewer uses the same.
  vec3 dir = normalize(vec3(center.z) - uCam);
  const float C0 = 0.28209479177387814, C1 = 0.4886025119029199;
  vec3 r = C0 * coef(0);
  if (uDeg > 0) {
    float x = dir.x, y = dir.y, z = dir.z;
    r += -C1 * y * coef(1) + C1 * z * coef(2) - C1 * x * coef(3);
    if (uDeg > 1) {
      float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
      r += 1.0925484305920792 * xy * coef(4) - 1.0925484305920792 * yz * coef(5)
         + 0.31539156525252005 * (2.0 * zz - xx - yy) * coef(6) - 1.0925484305920792 * xz * coef(7)
         + 0.5462742152960396 * (xx - yy) * coef(8);
      if (uDeg > 2) {
        r += -0.5900435899266435 * y * (3.0 * xx - yy) * coef(9) + 2.890611442640554 * xy * z * coef(10)
           - 0.4570457994644658 * y * (4.0 * zz - xx - yy) * coef(11)
           + 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * coef(12)
           - 0.4570457994644658 * x * (4.0 * zz - xx - yy) * coef(13) + 1.445305721320277 * z * (xx - yy) * coef(14)
           - 0.5900435899266435 * x * (xx - 3.0 * yy) * coef(15);
      }
    }
  }
  frag = vec4(max(r + 0.5, 0.0), 1.0);
}`;

  // One quad per triangle (sorted front to back), 256 in each instance. It covers a little more; the fragment shader decides.
  // uIntegral: the pixel integral, otherwise point sampling. Image coordinates are relative to vRef, the pixel nearest
  // to the triangle's center, to keep float precision.
  const SPLAT_VS = HEADER + `
uniform sampler2D uPos;
uniform sampler2D uCol;
uniform highp usampler2D uOrder;
uniform int uPosW, uColW, uOrderW, uStart, uCount;
uniform bool uIntegral;
uniform mat4 uView;
uniform vec2 uFocal, uRes;
flat out vec4 vN01, vN2S, vRect;
flat out vec3 vOff, vPar, vColor, vInvX, vInvY, vK;
flat out vec2 vRef;

vec4 tex(sampler2D t, int w, int i) { return texelFetch(t, ivec2(i % w, i / w), 0); }
vec2 proj(vec3 q) { return vec2(uFocal.x * q.x / q.z + 0.5 * uRes.x - 0.5, uFocal.y * q.y / q.z + 0.5 * uRes.y - 0.5); }
void cull() { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); }
vec3 inverse3(vec3 v) { return 1.0 / mix(v, vec3(1e-20), equal(v, vec3(0.0))); }

void main() {
  int place = uStart + 256 * gl_InstanceID + (gl_VertexID >> 2);
  if (place >= uCount) { cull(); return; }
  int idx = int(texelFetch(uOrder, ivec2(place % uOrderW, place / uOrderW), 0).r);
  vec4 a = tex(uPos, uPosW, 3 * idx), b = tex(uPos, uPosW, 3 * idx + 1), c = tex(uPos, uPosW, 3 * idx + 2);
  vec3 P0 = a.xyz, P1 = vec3(a.w, b.xy), P2 = vec3(b.zw, c.x);
  float opacity = c.y, sigma = c.z;
  if (opacity < 1.0 / 255.0) { cull(); return; }
  vec3 cv = (uView * vec4((P0 + P1 + P2) / 3.0, 1.0)).xyz;
  vec3 q0 = (uView * vec4(P0, 1.0)).xyz, q1 = (uView * vec4(P1, 1.0)).xyz, q2 = (uView * vec4(P2, 1.0)).xyz;
  if (cv.z <= 0.2 || min(q0.z, min(q1.z, q2.z)) <= 0.01) { cull(); return; }
  // nearly edge-on triangles
  vec3 nrm = mat3(uView) * cross(P1 - P0, P2 - P0);
  nrm /= max(length(nrm), 1e-4);
  if (abs(dot(nrm, cv / max(length(cv), 1e-4))) < 0.001) { cull(); return; }

  vec2 sc = proj(cv);
  vRef = floor(sc + 0.5);
  sc -= vRef;
  vec2 A = proj(q0) - vRef, B = proj(q1) - vRef, C = proj(q2) - vRef;
  float dmax = max(distance(A, sc), max(distance(B, sc), distance(C, sc)));
  float cr = (B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x);   // twice the area, signed
  if (!(abs(cr) > 0.0)) { cull(); return; }
  float la = distance(B, C), lb = distance(A, C), lc = distance(A, B), dist = -abs(cr) / (la + lb + lc);
  // too large, or too faint in every pixel
  if (dmax > 1600.0 || uIntegral && !(opacity * abs(cr) / ((sigma + 1.0) * (sigma + 2.0)) >= 1.0 / 255.0)) { cull(); return; }

  // sides AB, BC, CA: outward normals n and offsets, phi(x) = n.x + off; incenter S, where phi = dist for all sides
  float o = sign(cr);
  vec2 n0 = o * vec2(B.y - A.y, A.x - B.x) / lc, n1 = o * vec2(C.y - B.y, B.x - C.x) / la, n2 = o * vec2(A.y - C.y, C.x - A.x) / lb;
  vec2 S = (la * A + lb * B + lc * C) / (la + lb + lc);
  vN01 = vec4(n0, n1);
  vN2S = vec4(n2, S);
  vOff = -vec3(dot(n0, A), dot(n1, B), dot(n2, C));
  vPar = vec3(1.0 / dist, sigma, opacity);
  vColor = tex(uCol, uColW, idx).rgb;
  // bisectors from the incenter to A, B, C
  vInvX = inverse3(vec3(A.x, B.x, C.x) - S.x);
  vInvY = inverse3(vec3(A.y, B.y, C.y) - S.y);
  vK = vec3(lb + lc - la, lc + la - lb, la + lb - lc);

  // The pixels whose center (point sampling) or square (pixel integral) can lie in the triangle, plus a rounding margin
  float pad = uIntegral ? 0.51 : 0.01;
  vec2 lo = min(A, min(B, C)) - pad, hi = max(A, max(B, C)) + pad;
  vRect = vec4(lo, hi);
  // Drawn is this rectangle or the triangle itself, whichever is smaller. The triangle is grown by the distance from a
  // pixel's center to its corner, and by 0.1 pixels because GPUs round the corners to a grid.
  float grow = 1.0 - (uIntegral ? 0.81 : 0.1) / dist;
  int corner = gl_VertexID & 3;
  vec2 pix = vRef + (0.5 * grow * grow * abs(cr) < (hi.x - lo.x) * (hi.y - lo.y)
    ? S + grow * ((corner == 0 ? A : corner == 1 ? B : C) - S)
    : vec2((corner & 1) == 1 ? hi.x : lo.x, (corner & 2) == 2 ? hi.y : lo.y));
  gl_Position = vec4((pix.x + 0.5) / uRes.x * 2.0 - 1.0, 1.0 - (pix.y + 0.5) / uRes.y * 2.0, 0.0, 1.0);
}`;

  // Integral of max(u, 0)^sigma over a pixel, u = w * max(phi_0, phi_1, phi_2), as edge integrals of u^(sigma + 1).
  // d holds phi at the pixel center. Same value as pixel_integral.h, arranged for a GPU without branches.
  const PIXEL_INTEGRAL = `
// int_0^1 max(u(l), 0)^b dl for u linear from uA to uB
vec4 edgeMean(float b, vec4 uA, vec4 uB) {
  vec4 d = uB - uA, m = 0.5 * (uA + uB), one = vec4(1.0);
  bvec4 even = lessThan(abs(d), 0.05 * min(uA, uB));    // u is nearly constant: series around the middle
  vec4 x = d / mix(one, m, even);
  x *= x;
  vec4 pA = pow(mix(max(uA, 0.0), m, even), mix(vec4(b + 1.0), vec4(b), even)), pB = pow(max(uB, 0.0), vec4(b + 1.0));
  vec4 series = pA * (1.0 + b * (b - 1.0) / 24.0 * x * (1.0 + (b - 2.0) * (b - 3.0) / 80.0 * x));
  return mix((pB - pA) / ((b + 1.0) * mix(d, one, equal(d, vec4(0.0)))), series, even);
}

// The parts of the pixel's sides x = 1/2, x = -1/2, y = 1/2 and y = -1/2 where phi (n, d) is above phi_j and phi_k.
float pixelSides(vec2 n, vec2 nj, vec2 nk, float d, float dj, float dk, float w, float sigma) {
  const vec4 LO = vec4(-0.5), HI = vec4(0.5), ZERO = vec4(0.0), TINY = vec4(1e-20);
  vec2 e = nj - n;
  vec4 b = mix(e.yyxx, TINY, equal(e.yyxx, ZERO));
  vec4 t = clamp((d - dj - 0.5 * vec4(e.x, -e.x, e.y, -e.y)) / b, LO, HI);
  bvec4 up = greaterThan(b, ZERO);
  vec4 t0 = mix(t, LO, up), t1 = mix(HI, t, up);
  e = nk - n;
  b = mix(e.yyxx, -TINY, equal(e.yyxx, ZERO));
  t = clamp((d - dk - 0.5 * vec4(e.x, -e.x, e.y, -e.y)) / b, LO, HI);
  up = greaterThan(b, ZERO);
  t0 = max(t0, mix(t, LO, up));
  t1 = min(t1, mix(HI, t, up));
  vec4 g = vec4(n.x, -n.x, n.y, -n.y), c = 0.5 * g + d;
  // u <= 1 where phi is the largest; the limit only keeps the unused parts finite
  vec4 uA = min(w * (c + n.yyxx * t0), 1.0), uB = min(w * (c + n.yyxx * t1), 1.0);
  return dot(g * max(t1 - t0, 0.0), edgeMean(sigma + 1.0, uA, uB));
}

// The bisectors inside the pixel. On each, u falls from 1 at the incenter S (relative to the pixel) to 0 at the corner.
float bisectors(vec2 S, vec3 invX, vec3 invY, vec3 K, float sigma) {
  vec3 cx = -S.x * invX, cy = -S.y * invY, hx = 0.5 * abs(invX), hy = 0.5 * abs(invY), e = vec3(sigma + 2.0);
  vec3 l0 = clamp(max(cx - hx, cy - hy), 0.0, 1.0), l1 = clamp(min(cx + hx, cy + hy), l0, vec3(1.0));
  return dot(K, pow(1.0 - l0, e) - pow(1.0 - l1, e)) / (sigma + 2.0);
}

float pixelIntegral(vec2 n0, vec2 n1, vec2 n2, vec3 d, float w, float sigma, vec2 S, vec3 invX, vec3 invY, vec3 K) {
  // start with the side that is nearest at the pixel center; often it is the nearest one in the whole pixel
  if (d.y > d.x && d.y >= d.z) { vec2 n = n0; n0 = n1; n1 = n2; n2 = n; d = d.yzx; }
  else if (d.z > d.x) { vec2 n = n0; n0 = n2; n2 = n1; n1 = n; d = d.zxy; }
  float total = pixelSides(n0, n1, n2, d.x, d.y, d.z, w, sigma);
  vec2 e1 = abs(n1 - n0), e2 = abs(n2 - n0);
  if (d.y - d.x + 0.5 * (e1.x + e1.y) > 0.0 || d.z - d.x + 0.5 * (e2.x + e2.y) > 0.0)
    total += pixelSides(n1, n2, n0, d.y, d.z, d.x, w, sigma) + pixelSides(n2, n0, n1, d.z, d.x, d.y, w, sigma)
           - bisectors(S, invX, invY, K, sigma);
  return total / ((sigma + 1.0) * w);
}
`;

  const SPLAT_FS = HEADER + `
flat in vec4 vN01, vN2S, vRect;
flat in vec3 vOff, vPar, vColor, vInvX, vInvY, vK;
flat in vec2 vRef;
uniform bool uIntegral;
uniform float uH;
out vec4 frag;
` + PIXEL_INTEGRAL + `
void main() {
  vec2 q = vec2(gl_FragCoord.x - 0.5, uH - gl_FragCoord.y - 0.5) - vRef;
  if (any(lessThan(q, vRect.xy)) || any(greaterThan(q, vRect.zw))) discard;
  vec2 n0 = vN01.xy, n1 = vN01.zw, n2 = vN2S.xy;
  vec3 d = vec3(dot(n0, q), dot(n1, q), dot(n2, q)) + vOff;
  float w = vPar.x, sigma = vPar.y, opacity = vPar.z;
  float C;
  if (uIntegral) {
    if (any(greaterThan(d, 0.5 * vec3(abs(n0.x) + abs(n0.y), abs(n1.x) + abs(n1.y), abs(n2.x) + abs(n2.y))))) discard;
    C = pixelIntegral(n0, n1, n2, d, w, sigma, vN2S.zw - q, vInvX, vInvY, vK);
  } else {
    float m = max(d.x, max(d.y, d.z));
    if (m > 0.0) discard;
    C = pow(m * w, sigma);
  }
  float alpha = min(0.99, opacity * C);
  if (!(alpha >= 1.0 / 255.0)) discard;
  frag = vec4(vColor * alpha, alpha);
}`;

  // Depth buffer: marks the pixels that are opaque by now.
  const MASK_FS = HEADER + `
uniform sampler2D uTex;
void main() { if (texelFetch(uTex, ivec2(gl_FragCoord.xy), 0).a < 0.9999) discard; }`;

  // Canvas: up to three images side by side, divided at uSplit (fractions of the width, > 1 if unused). uK samples per
  // pixel side are averaged; pixels are magnified without smoothing; the background shows where T > 0.
  const COMPOSE_VS = COLOR_VS;
  const COMPOSE_FS = HEADER + `
uniform sampler2D uTex0, uTex1, uTex2;
uniform ivec3 uK;
uniform vec2 uRenderRes, uCanvasRes, uSplit;
uniform float uBg;
out vec4 frag;

vec3 image(sampler2D t, int k, ivec2 px) {
  vec4 acc = vec4(0.0);
  for (int y = 0; y < k; y++) for (int x = 0; x < k; x++) acc += texelFetch(t, px * k + ivec2(x, y), 0);
  acc /= float(k * k);
  return acc.rgb + (1.0 - acc.a) * uBg;
}

void main() {
  vec2 uv = gl_FragCoord.xy / uCanvasRes;
  ivec2 px = ivec2(uv * uRenderRes);
  vec3 c = uv.x < uSplit.x ? image(uTex0, uK.x, px) : uv.x < uSplit.y ? image(uTex1, uK.y, px) : image(uTex2, uK.z, px);
  frag = vec4(clamp(c, 0.0, 1.0), 1.0);
}`;

  global.ATS_SHADERS = { COLOR_VS, COLOR_FS, SPLAT_VS, SPLAT_FS, MASK_FS, COMPOSE_VS, COMPOSE_FS };
})(window);

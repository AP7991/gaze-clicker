// Gaze model: physics first, then a small learned correction.
//
// 1. From the face tracker we know where your head is (x, y, distance) and which way it faces.
// 2. From your irises we know which way your eyes point inside your head (two angles).
// 3. Together that's a 3D line of sight. We find where it crosses the camera/screen plane.
// 4. A simple flat mapping (affine) turns that crossing point into screen pixels.
// Only the eye gains/offsets (6 numbers) and the mapping are learned, so moving your head
// closer/further/sideways is handled by geometry instead of guesswork.
// If the camera itself moves, only the mapping changes: a 5-second "quick re-centre" refits it
// (each re-centre starts a new "epoch" with its own mapping; the eye gains are shared).

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

export function hitPoint(r, th) {
  const m = r.m;
  const f = [m[8], m[9], m[10]], ax = [m[0], m[1], m[2]], ay = [m[4], m[5], m[6]], t = [m[12], m[13], m[14]];
  const h = (r.hL + r.hR) / 2, v = (r.vL + r.vR) / 2;
  const a = Math.tan(clamp(th[0] * (r.ex - th[2]) + th[4] * h, -1.2, 1.2));
  const b = Math.tan(clamp(th[1] * (r.ey - th[3]) + th[5] * v, -1.2, 1.2));
  const d = [f[0] + a * ax[0] + b * ay[0], f[1] + a * ax[1] + b * ay[1], f[2] + a * ax[2] + b * ay[2]];
  let s = -t[2] / d[2];
  if (!(s > 0) || !isFinite(s)) s = Math.abs(t[2]) / Math.max(Math.abs(d[2]), 0.1);
  return [t[0] + s * d[0], t[1] + s * d[1]];
}

function solve(A, b) {
  const n = b.length;
  A = A.map(r => r.slice()); b = b.slice();
  for (let i = 0; i < n; i++) {
    let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k;
    [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
    const d = A[i][i] || 1e-9;
    for (let k = i + 1; k < n; k++) { const q = A[k][i] / d; for (let j = i; j < n; j++) A[k][j] -= q * A[i][j]; b[k] -= q * b[i]; }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j]; x[i] = s / (A[i][i] || 1e-9); }
  return x;
}

// weighted least-squares fit of x,y from rows of features (with ridge on all but the first column)
function lsq(rows, lam = 1e-6) {
  const D = rows[0].z.length;
  const A = Array.from({ length: D }, () => new Array(D).fill(0)), bx = new Array(D).fill(0), by = new Array(D).fill(0);
  for (const r of rows) {
    const z = r.z, w = r.w;
    for (let i = 0; i < D; i++) { bx[i] += w * z[i] * r.x; by[i] += w * z[i] * r.y; for (let j = 0; j < D; j++) A[i][j] += w * z[i] * z[j]; }
  }
  for (let i = 1; i < D; i++) A[i][i] += lam;
  return { cx: solve(A, bx), cy: solve(A, by) };
}
const dot = (c, z) => { let s = 0; for (let i = 0; i < z.length; i++) s += c[i] * z[i]; return s; };

// affine per epoch from hit points
function fitAffines(S, th) {
  const byEp = new Map();
  for (const s of S) { if (!byEp.has(s.ep)) byEp.set(s.ep, []); byEp.get(s.ep).push(s); }
  const aff = {};
  for (const [ep, list] of byEp) {
    if (list.length < 25) continue;
    const rows = list.map(s => { const p = hitPoint(s.r, th); return { z: [1, p[0], p[1]], x: s.x, y: s.y, w: s.w }; });
    aff[ep] = lsq(rows, 1e-6);
  }
  return aff;
}
function objective(S, th, cap) {
  const aff = fitAffines(S, th);
  let tot = 0, n = 0;
  for (const s of S) {
    const A = aff[s.ep]; if (!A) continue;
    const p = hitPoint(s.r, th), z = [1, p[0], p[1]];
    const e2 = (dot(A.cx, z) - s.x) ** 2 + (dot(A.cy, z) - s.y) ** 2;
    tot += s.w * Math.min(e2, cap * cap); n += s.w;
  }
  return n ? tot / n : 1e12;
}

function nelderMead(f, x0, step, iters = 260) {
  const n = x0.length;
  let P = [x0.slice()];
  for (let i = 0; i < n; i++) { const p = x0.slice(); p[i] += step[i]; P.push(p); }
  let F = P.map(f);
  for (let it = 0; it < iters; it++) {
    const idx = F.map((v, i) => i).sort((a, b) => F[a] - F[b]);
    P = idx.map(i => P[i]); F = idx.map(i => F[i]);
    const c = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) c[j] += P[i][j] / n;
    const lerp = (a, t) => c.map((ci, j) => ci + t * (a[j] - ci));
    const xr = lerp(P[n], -1), fr = f(xr);
    if (fr < F[0]) { const xe = lerp(P[n], -2), fe = f(xe); if (fe < fr) { P[n] = xe; F[n] = fe; } else { P[n] = xr; F[n] = fr; } }
    else if (fr < F[n - 1]) { P[n] = xr; F[n] = fr; }
    else {
      const xc = lerp(P[n], 0.5), fc = f(xc);
      if (fc < F[n]) { P[n] = xc; F[n] = fc; }
      else for (let i = 1; i <= n; i++) { P[i] = P[i].map((v, j) => P[0][j] + 0.5 * (v - P[0][j])); F[i] = f(P[i]); }
    }
  }
  const b = F.indexOf(Math.min(...F));
  return { x: P[b], f: F[b] };
}

// small learned correction that depends only on the eyes (never the head), so it can't break when you move
function resFeat(r, th) {
  const ex = r.ex - th[2], ey = r.ey - th[3], h = (r.hL + r.hR) / 2, v = (r.vL + r.vR) / 2;
  return [1, ex, ey, ex * ex, ey * ey, ex * ey, h, v, r.open, ey * r.open, h * v];
}

// subsample for the optimiser (speed); full set for the final fits
function thin(S, max) {
  if (S.length <= max) return S;
  const k = S.length / max, out = [];
  for (let i = 0; i < max; i++) out.push(S[Math.floor(i * k)]);
  return out;
}

export function fitModel(samples, prev = null) {
  const S = samples.filter(s => s.r && s.r.m);
  if (S.length < 40) return null;
  const sub = thin(S, 900);
  const exs = S.map(s => s.r.ex).sort((a, b) => a - b), eys = S.map(s => s.r.ey).sort((a, b) => a - b);
  const ox = exs[exs.length >> 1], oy = eys[eys.length >> 1];
  const step = [1.2, 1.8, 0.03, 0.03, 0.3, 0.3];
  const starts = prev ? [prev.th] : [];
  for (const sx of [2.5, -2.5]) for (const sy of [4, -4]) starts.push([sx, sy, ox, oy, 0, 0]);
  let best = null;
  for (const x0 of starts) {
    const r = nelderMead(th => objective(sub, th, 200), x0, step, prev && x0 === prev.th ? 160 : 220);
    if (!best || r.f < best.f) best = r;
  }
  // refine on all samples
  best = nelderMead(th => objective(S, th, 150), best.x, step.map(v => v * 0.2), 120);
  const th = best.x;

  let use = S;
  let aff = fitAffines(use, th), res = null;
  for (let pass = 0; pass < 2; pass++) {
    const geo = s => { const A = aff[s.ep]; if (!A) return null; const p = hitPoint(s.r, th), z = [1, p[0], p[1]]; return [dot(A.cx, z), dot(A.cy, z)]; };
    const rows = [];
    for (const s of use) { const g = geo(s); if (g) rows.push({ z: resFeat(s.r, th), x: s.x - g[0], y: s.y - g[1], w: s.w }); }
    if (rows.length < 40) return null;
    // standardise residual features (except bias) for a fair ridge penalty
    const D = rows[0].z.length, mu = new Array(D).fill(0), sd = new Array(D).fill(1);
    for (let i = 1; i < D; i++) {
      let m = 0, v = 0; for (const r of rows) m += r.z[i]; m /= rows.length;
      for (const r of rows) v += (r.z[i] - m) ** 2; sd[i] = Math.sqrt(v / rows.length) || 1; mu[i] = m;
    }
    for (const r of rows) r.z = r.z.map((v, i) => i ? (v - mu[i]) / sd[i] : 1);
    const L = lsq(rows, 25);
    res = { mu, sd, cx: L.cx, cy: L.cy };
    if (pass === 0) {
      // drop outliers (blinks, glances away) and refit
      const M = { th, aff, res };
      const errs = use.map(s => { const p = predictWith(M, s.r, s.ep); return p ? Math.hypot(p[0] - s.x, p[1] - s.y) : 1e9; });
      const med = [...errs].sort((a, b) => a - b)[errs.length >> 1];
      const kept = use.filter((_, i) => errs[i] < 2.5 * med + 25);
      if (kept.length > 40) { use = kept; aff = fitAffines(use, th); }
    }
  }
  const eps = Object.keys(aff).map(Number);
  return { th, aff, res, ep: Math.max(...eps) };
}

export function predictWith(M, r, ep = M.ep) {
  const A = M.aff[ep] ?? M.aff[M.ep]; if (!A) return null;
  const p = hitPoint(r, M.th), z = [1, p[0], p[1]];
  let x = dot(A.cx, z), y = dot(A.cy, z);
  if (M.res) {
    const q = resFeat(r, M.th).map((v, i) => i ? (v - M.res.mu[i]) / M.res.sd[i] : 1);
    x += dot(M.res.cx, q); y += dot(M.res.cy, q);
  }
  return [x, y];
}

// head pose summary, used to notice when you (or the camera) moved a lot
export function poseOf(r) {
  const m = r.m;
  return { x: m[12], y: m[13], z: m[14], yaw: Math.atan2(m[8], m[10]), pitch: Math.atan2(m[9], m[10]) };
}

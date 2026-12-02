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

// Same idea, but the direction comes from the pre-trained gaze AI (already includes head pose),
// fine-tuned to you with gains/offsets plus a little help from the iris position.
export function aiHitPoint(r, th) {
  const t = [r.m[12], r.m[13], r.m[14]];
  const Y = th[0] * r.ai[0] + th[2] + th[4] * r.ex, P = th[1] * r.ai[1] + th[3] + th[5] * r.ey;
  const s = Math.abs(t[2]);
  return [t[0] + s * Math.tan(clamp(Y, -1.2, 1.2)), t[1] + s * Math.tan(clamp(P, -1.2, 1.2))];
}
const HIT = { iris: hitPoint, ai: aiHitPoint };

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
function fitAffines(S, th, hit = hitPoint) {
  const byEp = new Map();
  for (const s of S) { if (!byEp.has(s.ep)) byEp.set(s.ep, []); byEp.get(s.ep).push(s); }
  const aff = {};
  for (const [ep, list] of byEp) {
    if (list.length < 25) continue;
    const rows = list.map(s => { const p = hit(s.r, th); return { z: [1, p[0], p[1]], x: s.x, y: s.y, w: s.w }; });
    aff[ep] = lsq(rows, 1e-6);
  }
  return aff;
}
function objective(S, th, cap, hit = hitPoint) {
  const aff = fitAffines(S, th, hit);
  let tot = 0, n = 0;
  for (const s of S) {
    const A = aff[s.ep]; if (!A) continue;
    const p = hit(s.r, th), z = [1, p[0], p[1]];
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

export function fitModel(samples, prev = null, src = "iris") {
  const hit = HIT[src];
  const S = samples.filter(s => s.r && s.r.m && (src !== "ai" || s.r.ai));
  if (S.length < 40) return null;
  const sub = thin(S, 900);
  const exs = S.map(s => s.r.ex).sort((a, b) => a - b), eys = S.map(s => s.r.ey).sort((a, b) => a - b);
  const ox = exs[exs.length >> 1], oy = eys[eys.length >> 1];
  const step = [1.2, 1.8, 0.03, 0.03, 0.3, 0.3];
  const starts = prev && prev.src === src && prev.th ? [prev.th] : [];
  if (src === "ai") { for (const sx of [1, -1]) for (const sy of [1, -1]) starts.push([sx, sy, 0, 0, 0, 0]); }
  else for (const sx of [2.5, -2.5]) for (const sy of [4, -4]) starts.push([sx, sy, ox, oy, 0, 0]);
  if (src === "ai") step.splice(0, 6, 0.5, 0.5, 0.15, 0.15, 1, 1);
  let best = null;
  for (const x0 of starts) {
    const r = nelderMead(th => objective(sub, th, 200, hit), x0, step, prev && x0 === prev.th ? 160 : 220);
    if (!best || r.f < best.f) best = r;
  }
  // refine on all samples
  best = nelderMead(th => objective(S, th, 150, hit), best.x, step.map(v => v * 0.2), 120);
  const th = best.x;

  let use = S;
  let aff = fitAffines(use, th, hit), res = null;
  for (let pass = 0; pass < 2; pass++) {
    const geo = s => { const A = aff[s.ep]; if (!A) return null; const p = hit(s.r, th), z = [1, p[0], p[1]]; return [dot(A.cx, z), dot(A.cy, z)]; };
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
      const M = { th, aff, res, src };
      const errs = use.map(s => { const p = predictWith(M, s.r, s.ep); return p ? Math.hypot(p[0] - s.x, p[1] - s.y) : 1e9; });
      const med = [...errs].sort((a, b) => a - b)[errs.length >> 1];
      const kept = use.filter((_, i) => errs[i] < 2.5 * med + 25);
      if (kept.length > 40) { use = kept; aff = fitAffines(use, th, hit); }
    }
  }
  const eps = Object.keys(aff).map(Number);
  return { th, aff, res, src, ep: Math.max(...eps) };
}

export function predictWith(M, r, ep = M.ep) {
  const A = M.aff[ep] ?? M.aff[M.ep]; if (!A) return null;
  if (M.src === "ai" && !r.ai) return null;
  const p = HIT[M.src || "iris"](r, M.th), z = [1, p[0], p[1]];
  let x = dot(A.cx, z), y = dot(A.cy, z);
  if (M.res) {
    const q = resFeat(r, M.th).map((v, i) => i ? (v - M.res.mu[i]) / M.res.sd[i] : 1);
    x += dot(M.res.cx, q); y += dot(M.res.cy, q);
  }
  return [x, y];
}


// ---------- fallback: the learned model from the browser version (proven on your face) ----------
// Both models are fitted; whichever predicts held-out calibration dots better is used.
function legacyFeatures(r, off, useAI = false) {
  const m = r.m, f = [m[8], m[9], m[10]], ax = [m[0], m[1], m[2]], ay = [m[4], m[5], m[6]], t = [m[12], m[13], m[14]];
  const ex = r.ex - off.ex, ey = r.ey - off.ey;
  const h = (r.hL + r.hR) / 2, v = (r.vL + r.vR) / 2;
  const out = [r.rx, r.ry, r.lx, r.ly, r.hL, r.vL, r.hR, r.vR, r.open, ex * ex, ey * ey, ex * ey, h * v, ey * r.open,
               f[0], f[1], t[0], t[1], t[2]];
  for (const sx of [1, -1]) for (const sy of [1, -1]) {
    const a = 2.5 * sx * ex + 0.35 * sx * h, b = 4 * sy * ey - 0.35 * sy * v;
    const d = [f[0] + a * ax[0] + b * ay[0], f[1] + a * ax[1] + b * ay[1], f[2] + a * ax[2] + b * ay[2]];
    const s = Math.abs(t[2]) / Math.max(Math.abs(d[2]), 0.2);
    out.push(s * d[0], s * d[1]);
  }
  if (useAI) { const [y, p] = r.ai; out.push(y, p, y * y, p * p, y * p, y * t[2], p * t[2]); }
  return out;
}
function legacyFitOnce(rows) {
  const d = rows[0].f.length, N = rows.length;
  const mu = new Array(d).fill(0), sd = new Array(d).fill(0);
  for (const s of rows) s.f.forEach((v, i) => mu[i] += v / N);
  for (const s of rows) s.f.forEach((v, i) => sd[i] += (v - mu[i]) ** 2 / N);
  for (let i = 0; i < d; i++) sd[i] = Math.sqrt(sd[i]) || 1;
  const L = lsq(rows.map(s => ({ z: [1, ...s.f.map((v, i) => (v - mu[i]) / sd[i])], x: s.x, y: s.y, w: s.w })), 1.5);
  return { mu, sd, cx: L.cx, cy: L.cy };
}
function legacyPredict(Lg, r) {
  if (Lg.useAI && !r.ai) return null;
  const f = legacyFeatures(r, Lg.off, Lg.useAI);
  const z = [1, ...f.map((v, i) => (v - Lg.mu[i]) / Lg.sd[i])];
  return [dot(Lg.cx, z), dot(Lg.cy, z)];
}
function fitLegacy(S, useAI = false) {
  if (useAI) S = S.filter(s => s.r.ai);
  if (S.length < 40) return null;
  const exs = S.map(s => s.r.ex).sort((a, b) => a - b), eys = S.map(s => s.r.ey).sort((a, b) => a - b);
  const off = { ex: exs[exs.length >> 1], ey: eys[eys.length >> 1] };
  let rows = S.map(s => ({ f: legacyFeatures(s.r, off, useAI), x: s.x, y: s.y, w: s.w }));
  let M = legacyFitOnce(rows);
  const err = rows.map(s => { const z = [1, ...s.f.map((v, i) => (v - M.mu[i]) / M.sd[i])]; return Math.hypot(dot(M.cx, z) - s.x, dot(M.cy, z) - s.y); });
  const med = [...err].sort((a, b) => a - b)[err.length >> 1];
  const kept = rows.filter((_, i) => err[i] < 2.5 * med + 25);
  if (kept.length > 40) M = legacyFitOnce(kept);
  return { ...M, off, useAI };
}

const finite = p => p && isFinite(p[0]) && isFinite(p[1]);
function heldOutError(predict, test) {
  const e = test.map(s => { const p = predict(s); return finite(p) ? Math.hypot(p[0] - s.x, p[1] - s.y) : 1e9; }).sort((a, b) => a - b);
  return e.length ? e[e.length >> 1] : 1e9;
}

// Candidate models. "physics" ones handle head movement by geometry; "learned" ones are flexible.
// The AI ones use the pre-trained gaze network's output (when it was running for most samples).
const CANDIDATES = {
  "eye physics":      { fit: (S, prev) => fitModel(S, prev, "iris"), pred: (M, r, ep) => predictWith(M, r, ep), physics: true },
  "eye learned":      { fit: S => fitLegacy(S, false), pred: (M, r) => legacyPredict(M, r) },
  "AI physics":       { fit: (S, prev) => fitModel(S, prev, "ai"), pred: (M, r, ep) => predictWith(M, r, ep), physics: true, ai: true },
  "AI + eye learned": { fit: S => fitLegacy(S, true), pred: (M, r) => legacyPredict(M, r), ai: true }
};

// Fit every candidate on most calibration dots, test on dots they didn't see, keep the best.
// select=false: just refit the previously chosen kind (fast, used while learning from clicks).
export function fitBest(samples, prev = null, select = true) {
  const S = samples.filter(s => s.r && s.r.m);
  if (S.length < 40) return null;
  const aiShare = S.filter(s => s.r.ai).length / S.length;
  const names = Object.keys(CANDIDATES).filter(n => !CANDIDATES[n].ai || aiShare > 0.8);
  let choice = prev && !select && prev.kind && names.includes(prev.kind) ? prev.kind : null, scores = prev?.scores || null;
  if (!choice) {
    const key = s => Math.round(s.x / 30) + "," + Math.round(s.y / 30);
    const groups = [...new Set(S.map(key))];
    if (groups.length >= 10) {
      const test = new Set(groups.filter((_, i) => i % 5 === 2));
      const tr = S.filter(s => !test.has(key(s))), te = S.filter(s => test.has(key(s)));
      scores = {};
      for (const n of names) {
        const C = CANDIDATES[n], M = C.fit(tr, null);
        scores[n] = M ? Math.round(heldOutError(s => C.pred(M, s.r, s.ep), te)) : 1e9;
      }
      const best = Math.min(...Object.values(scores));
      // prefer a head-movement-proof (physics) model unless it's clearly worse
      const phys = names.filter(n => CANDIDATES[n].physics).sort((a, b) => scores[a] - scores[b])[0];
      choice = phys && scores[phys] <= best * 1.1 ? phys : names.find(n => scores[n] === best);
    } else choice = "eye physics";
  }
  const C = CANDIDATES[choice];
  let inner = C.fit(S, prev?.kind === choice ? prev.inner : null);
  if (!inner) { choice = "eye learned"; inner = CANDIDATES[choice].fit(S); }
  if (!inner) return null;
  // backup without the AI, for frames where the AI result isn't ready yet
  let backup = null;
  if (C.ai) {
    const bn = scores && scores["eye physics"] <= (scores["eye learned"] ?? 1e9) * 1.1 ? "eye physics" : "eye learned";
    const bm = CANDIDATES[bn].fit(S, prev?.backup?.kind === bn ? prev.backup.inner : null);
    if (bm) backup = { kind: bn, inner: bm };
  }
  const eps = Object.keys(inner.aff || {}).map(Number);
  return { kind: choice, inner, backup, scores, ep: eps.length ? Math.max(...eps) : 0 };
}

export function predictAny(M, r, ep) {
  if (!M || !M.inner) return null;
  let p = CANDIDATES[M.kind].pred(M.inner, r, ep);
  if (!finite(p) && M.backup) p = CANDIDATES[M.backup.kind].pred(M.backup.inner, r, ep);
  return finite(p) ? p : null;
}

// head pose summary, used to notice when you (or the camera) moved a lot
export function poseOf(r) {
  const m = r.m;
  return { x: m[12], y: m[13], z: m[14], yaw: Math.atan2(m[8], m[10]), pitch: Math.atan2(m[9], m[10]) };
}

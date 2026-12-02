// Air mouse: your hand in front of the webcam works like a touchpad in the air.
//   open hand, move        → move the cursor (follows the centre of your palm — steady even while fingers move)
//   pinch thumb + index    → left click; keep pinching and move to drag
//   pinch thumb + middle   → right click
//   two fingers up, move   → scroll
//   fist                   → cursor stops (move your hand back without moving the cursor, like lifting a mouse)
// Precision: jitter filter (One Euro) + mouse-style acceleration (slow = pixel-fine, fast = across the screen).
// Pure logic: step() takes hand landmarks and returns actions; no DOM, so it can be tested anywhere.

class OneEuro {
  constructor(minCut, beta, dCut = 1) { Object.assign(this, { minCut, beta, dCut, x: null, dx: 0, t: 0 }); }
  a(c, dt) { const r = 2 * Math.PI * c * dt; return r / (r + 1); }
  reset() { this.x = null; this.dx = 0; }
  f(v, t) {
    if (this.x === null) { this.x = v; this.t = t; return v; }
    const dt = Math.max((t - this.t) / 1000, 1e-3); this.t = t;
    const d = (v - this.x) / dt; this.dx += this.a(this.dCut, dt) * (d - this.dx);
    this.x += this.a(this.minCut + this.beta * Math.abs(this.dx), dt) * (v - this.x); return this.x;
  }
}
const dist = (P, a, b) => Math.hypot(P[a].x - P[b].x, P[a].y - P[b].y);
const smooth = (x, a, b) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export function fingersUp(P) {
  return [[8, 6], [12, 10], [16, 14], [20, 18]].map(([tip, pip]) => dist(P, tip, 0) > dist(P, pip, 0) * 1.12 && dist(P, tip, 0) > dist(P, tip - 3, 0) * 1.25);
}
const palm = P => { const ids = [0, 5, 9, 13, 17]; let x = 0, y = 0; for (const i of ids) { x += P[i].x; y += P[i].y; } return { x: x / 5, y: y / 5 }; };

export class AirMouse {
  constructor() {
    this.fx = new OneEuro(1.2, 3); this.fy = new OneEuro(1.2, 3);
    this.prev = null; this.prevT = 0; this.left = false; this.right = false; this.calmUntil = 0;
    this.scrollAcc = 0; this.state = "no hand"; this.lastPalm = null; this.lostAt = 0;
  }
  // hands: array of 21-point landmark arrays (normalised camera coords); aspect = camera height / width
  // opt: { speed (0.4–2.5), steady (1–5), screenW (px), clicks (bool) }
  step(hands, now, opt) {
    const out = [];
    const W = opt.screenW || 1920, aspect = opt.aspect || 0.5625;
    if (!hands || !hands.length) {
      if (!this.lostAt) this.lostAt = now;
      if (now - this.lostAt > 150) {                      // hand gone: let go of any held button, forget position
        if (this.left) { out.push({ type: "up" }); this.left = false; }
        this.prev = null; this.fx.reset(); this.fy.reset(); this.state = "no hand";
      }
      return out;
    }
    this.lostAt = 0;
    // follow the same hand if two are visible
    let P = hands[0];
    if (hands.length > 1 && this.lastPalm) {
      let best = Infinity;
      for (const H of hands) { const c = palm(H), d = Math.hypot(c.x - this.lastPalm.x, c.y - this.lastPalm.y); if (d < best) { best = d; P = H; } }
    }
    const c = palm(P); this.lastPalm = c;
    const size = dist(P, 0, 9) || 0.1;                     // hand size → pinch thresholds work at any distance
    const pinchL = dist(P, 4, 8) / size, pinchR = dist(P, 4, 12) / size;
    const up = fingersUp(P), nUp = up.filter(Boolean).length;

    // steadier filter when "steady" is high: lower cut-off for slow movement
    const steady = Math.min(5, Math.max(1, opt.steady || 3));
    this.fx.minCut = this.fy.minCut = 2.4 / steady; this.fx.beta = this.fy.beta = 3;
    const sx = this.fx.f(c.x, now), sy = this.fy.f(c.y * aspect, now);   // same physical units both ways

    // ---- gestures (with hysteresis so they don't flicker)
    const clicks = opt.clicks !== false;
    const wasLeft = this.left;
    // thumb touching the index tip (and clearly closer to it than to the middle tip)
    if (!this.left && pinchL < 0.3 && pinchL < pinchR * 0.85) { this.left = true; }
    else if (this.left && pinchL > 0.42) { this.left = false; }
    if (this.left !== wasLeft) {
      this.calmUntil = now + 110;                          // ignore the little jolt as fingers meet/part
      if (clicks || !this.left) out.push({ type: this.left ? "down" : "up" });
    }
    const wasRight = this.right;
    if (!this.right && !this.left && pinchR < 0.3 && pinchR < pinchL * 0.85) this.right = true;
    else if (this.right && pinchR > 0.42) this.right = false;
    if (this.right && !wasRight) { this.calmUntil = now + 110; if (clicks) out.push({ type: "right" }); }

    const pinching = this.left || this.right || Math.min(pinchL, pinchR) < 0.3;
    const fist = !pinching && nUp === 0;
    const scroll = !pinching && up[0] && up[1] && !up[2] && !up[3];

    // ---- movement
    let mode = fist ? "paused (fist)" : scroll ? "scrolling" : this.left ? "dragging" : "moving";
    if (this.prev && now > this.calmUntil) {
      const dt = Math.max(1e-3, (now - this.prevT) / 1000);
      const dx = sx - this.prev.x, dy = sy - this.prev.y;
      const v = Math.hypot(dx, dy) / dt;                   // hand speed in camera-widths per second
      if (scroll) {
        this.scrollAcc += -dy * W * 2.5 * (opt.speed || 1);
        const steps = Math.trunc(this.scrollAcc / 60);
        if (steps) { out.push({ type: "wheel", steps }); this.scrollAcc -= steps * 60; }
      } else if (!fist && v > 0.004) {
        // acceleration curve: slow hand ≈ 0.45 screen per camera width (pixel-precise), fast ≈ 3.2
        const gain = (opt.speed || 1) * (0.45 + 2.75 * smooth(v, 0.06, 0.9));
        out.push({ type: "move", dx: -dx * W * gain, dy: dy * W * gain });   // mirrored: your right = screen right
      }
    }
    if (!scroll) this.scrollAcc = 0;
    this.prev = { x: sx, y: sy }; this.prevT = now; this.state = mode;
    return out;
  }
}

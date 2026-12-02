// Runs the pre-trained gaze AI (MobileOne-S0 trained on the Gaze360 dataset, MIT licence,
// github.com/yakhyo/gaze-estimation) on a crop of your face. Returns gaze yaw/pitch in radians.
// Uses the graphics card (WebGPU) when available, otherwise the CPU.
import * as ort from "./vendor/ort/ort.webgpu.min.mjs";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", self.location.href).href;
ort.env.wasm.numThreads = 1;

const SIZE = 448, N = SIZE * SIZE;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let session = null, backend = "";
const canvas = new OffscreenCanvas(SIZE, SIZE);
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const input = new Float32Array(3 * N);

// expected angle and its spread (how sure the network is), both in radians
function decode(logits) {
  let m = -Infinity; for (const v of logits) if (v > m) m = v;
  let s = 0, e = 0, e2 = 0;
  for (let i = 0; i < logits.length; i++) { const p = Math.exp(logits[i] - m); s += p; e += p * i; e2 += p * i * i; }
  const mean = e / s, sd = Math.sqrt(Math.max(0, e2 / s - mean * mean));
  return [(mean * 4 - 180) * Math.PI / 180, sd * 4 * Math.PI / 180];
}

async function init() {
  const url = new URL("./ai/mobileone_s0_gaze.onnx", self.location.href).href;
  for (const ep of ["webgpu", "wasm"]) {
    try { session = await ort.InferenceSession.create(url, { executionProviders: [ep], graphOptimizationLevel: "all" }); backend = ep; break; }
    catch (e) { session = null; }
  }
  self.postMessage({ type: "ready", ok: !!session, backend });
}

self.onmessage = async e => {
  const { id, bitmap } = e.data;
  if (!session) { bitmap?.close?.(); self.postMessage({ type: "result", id, ok: false }); return; }
  try {
    const t0 = performance.now();
    ctx.drawImage(bitmap, 0, 0, SIZE, SIZE); bitmap.close();
    const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
    for (let i = 0, j = 0; i < N; i++, j += 4) {
      input[i] = (px[j] / 255 - MEAN[0]) / STD[0];
      input[N + i] = (px[j + 1] / 255 - MEAN[1]) / STD[1];
      input[2 * N + i] = (px[j + 2] / 255 - MEAN[2]) / STD[2];
    }
    const out = await session.run({ input: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
    const [yaw, sy] = decode(out.yaw.data), [pitch, sp] = decode(out.pitch.data);
    self.postMessage({ type: "result", id, ok: true, yaw, pitch, sy, sp, ms: performance.now() - t0 });
  } catch (err) {
    self.postMessage({ type: "result", id, ok: false, error: String(err) });
  }
};
init();

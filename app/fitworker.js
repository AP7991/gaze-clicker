// Fits the gaze model off the main thread so the red dot never freezes while it learns.
import { fitModel } from "./gazemodel.js";
self.onmessage = e => {
  const { id, samples, prev } = e.data;
  let M = null;
  try { M = fitModel(samples, prev); } catch (err) { M = null; }
  self.postMessage({ id, M });
};

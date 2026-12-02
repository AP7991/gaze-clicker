// Fits the gaze model off the main thread so the red dot never freezes while it learns.
import { fitBest } from "./gazemodel.js";
self.onmessage = e => {
  const { id, samples, prev, select } = e.data;
  let M = null;
  try { M = fitBest(samples, prev, select !== false); } catch (err) { M = null; }
  self.postMessage({ id, M });
};

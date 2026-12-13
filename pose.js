// Body tracking for the web version (Google MediaPipe Pose, runs in the
// browser; the video never leaves the device). The app calls fitPose.init()
// once, then fitPose.detect(video, timeMs) for each new camera frame.
const VERSION = "1.4.0";
const BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

let landmarker = null;
let loading = null;

async function create() {
  const { PoseLandmarker, FilesetResolver } = await import(`${BASE}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${BASE}/wasm`);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  try {
    return await PoseLandmarker.createFromOptions(files, options("GPU"));
  } catch (e) {
    console.warn("GPU tracking unavailable, using CPU", e);
    return await PoseLandmarker.createFromOptions(files, options("CPU"));
  }
}

let lastTs = 0;

// Tiny canvas for measuring how bright the camera picture is.
const probe = document.createElement("canvas");
probe.width = 32;
probe.height = 24;
const probeCtx = probe.getContext("2d", { willReadFrequently: true });

window.fitPose = {
  init() {
    if (!loading) loading = create().then((l) => (landmarker = l));
    return loading;
  },
  // Average brightness of the picture, 0–255 (luma).
  brightness(video) {
    try {
      probeCtx.drawImage(video, 0, 0, 32, 24);
      const d = probeCtx.getImageData(0, 0, 32, 24).data;
      let sum = 0;
      for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      return sum / (d.length / 4);
    } catch (e) {
      return -1;
    }
  },
  // 33 points × (x, y, z, visibility); x, y as a share of the picture.
  detect(video, timeMs) {
    if (!landmarker) return null;
    const ts = Math.max(timeMs, lastTs + 1); // must always increase
    lastTs = ts;
    const result = landmarker.detectForVideo(video, ts);
    const pts = result.landmarks && result.landmarks[0];
    if (!pts) return null;
    const out = new Float32Array(pts.length * 4);
    for (let i = 0; i < pts.length; i++) {
      out[i * 4] = pts[i].x;
      out[i * 4 + 1] = pts[i].y;
      out[i * 4 + 2] = pts[i].z;
      out[i * 4 + 3] = pts[i].visibility ?? 1;
    }
    return out;
  },
};

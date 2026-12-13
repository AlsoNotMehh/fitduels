// Profile photo safety check for the web version (NSFWJS, MobileNetV2 Mid).
// Runs in the browser: the photo never leaves the device for this check.
// The scripts load only the first time a photo is picked, pinned to exact
// versions and checked against their published hashes.
(() => {
const SCRIPTS = [
  {
    src: "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js",
    integrity: "sha256-MA364nPSC0BG9GoG1zVojwNnWoB1Yem8tfZk6y89KDE=",
  },
  {
    src: "https://cdn.jsdelivr.net/npm/nsfwjs@4.4.0/dist/models/mobilenet_v2_mid/model.min.js",
    integrity: "sha256-p6nnAUkeJEmyIdq3xCSVf4U+cAYCtVddozz9dFYW+WQ=",
  },
  {
    src: "https://cdn.jsdelivr.net/npm/nsfwjs@4.4.0/dist/models/mobilenet_v2_mid/group1-shard1of2.min.js",
    integrity: "sha256-8ueaIJ5E1mgiDsXxUzqY8r6VTjlTaFvwdNIBuC/vwpo=",
  },
  {
    src: "https://cdn.jsdelivr.net/npm/nsfwjs@4.4.0/dist/models/mobilenet_v2_mid/group1-shard2of2.min.js",
    integrity: "sha256-8pHfmSoBMXQTclBqYHL7nxZFv/fJc8mD/WJ29fliXV4=",
  },
  {
    src: "https://cdn.jsdelivr.net/npm/nsfwjs@4.4.0/dist/browser/nsfwjs.min.js",
    integrity: "sha256-XD9Y3+K10nna0UNzPRQ5v+0W3FcKvmCvPELWrfjLmnw=",
  },
];

let model = null;
let loading = null;

function addScript({ src, integrity }) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.integrity = integrity;
    s.crossOrigin = "anonymous";
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Could not load ${src}`));
    document.head.appendChild(s);
  });
}

async function load() {
  if (model) return model;
  if (!loading) {
    loading = (async () => {
      for (const s of SCRIPTS) await addScript(s);
      model = await window.nsfwjs.load("MobileNetV2Mid");
      return model;
    })().catch((e) => {
      loading = null;
      throw e;
    });
  }
  return loading;
}

window.fitSafety = {
  // Starts loading the model early (e.g. when the profile editor opens).
  warm() {
    load().catch((e) => console.warn("Photo check not ready", e));
  },
  // Resolves to {porn, hentai, sexy, drawing, neutral} probabilities (0–1)
  // for a JPEG/PNG given as a data URL.
  async check(dataUrl) {
    const m = await load();
    const img = new Image();
    img.src = dataUrl;
    await img.decode();
    const out = { porn: 0, hentai: 0, sexy: 0, drawing: 0, neutral: 0 };
    for (const p of await m.classify(img, 5)) {
      out[p.className.toLowerCase()] = p.probability;
    }
    return JSON.stringify(out);
  },
};
})();

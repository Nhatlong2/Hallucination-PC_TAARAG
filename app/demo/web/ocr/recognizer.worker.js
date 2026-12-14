"use strict";

// One offline Vietnamese LSTM, reused across selections and isolated from the UI.
importScripts("./tesseract-core-simd-lstm.js");

async function loadEngine() {
  const [core, response] = await Promise.all([
    TesseractCore({ locateFile: name => new URL(name, self.location.href).href }),
    fetch("./vie.traineddata"),
  ]);
  if (!response.ok) throw new Error("Không tải được bộ nhận dạng tiếng Việt.");
  core.FS.writeFile("vie.traineddata", new Uint8Array(await response.arrayBuffer()));
  const api = new core.TessBaseAPI();
  if (api.Init(null, "vie", 1) !== 0) throw new Error("Lỗi khởi tạo OCR tiếng Việt.");
  core.FS.unlink("vie.traineddata");
  return { core, api };
}

function prepare(data, width, height) {
  const gray = new Uint8Array(width * height);
  let sum = 0;
  for (let i = 0; i < gray.length; ++i) {
    const p = i * 4;
    gray[i] = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
    sum += gray[i];
  }
  if (sum / gray.length < 128) {
    for (let i = 0; i < gray.length; ++i) gray[i] = 255 - gray[i];
  }
  // Estimate common line height, so a tight crop of large print isn't enlarged.
  const lines = [];
  let run = 0;
  for (let y = 0; y < height; ++y) {
    let ink = 0;
    for (let x = 0; x < width; ++x) if (gray[y * width + x] < 150) ++ink;
    if (ink >= Math.max(3, width * 0.005)) ++run;
    else {
      if (run >= 5) lines.push(run);
      run = 0;
    }
  }
  lines.sort((a, b) => a - b);
  const typical = lines[Math.floor(lines.length / 2)] || 20;
  const zoom = typical <= 15 && gray.length <= 1500000 ? 2 : 1;
  const edge = 12;
  const w = width * zoom + 2 * edge;
  const h = height * zoom + 2 * edge;
  const pixels = new Uint8Array(w * h).fill(255);
  if (zoom === 1) {
    for (let y = 0; y < height; ++y) {
      pixels.set(gray.subarray(y * width, (y + 1) * width), (y + edge) * w + edge);
    }
  } else {
    for (let y = 0; y < height; ++y) {
      const row = y * width;
      const next = Math.min(y + 1, height - 1) * width;
      for (let x = 0; x < width; ++x) {
        const right = Math.min(x + 1, width - 1);
        const i = (y * 2 + edge) * w + 2 * x + edge;
        const a = gray[row + x], b = gray[row + right], c = gray[next + x], d = gray[next + right];
        pixels[i] = a;
        pixels[i + 1] = (a + b) / 2;
        pixels[i + w] = (a + c) / 2;
        pixels[i + w + 1] = (a + b + c + d) / 4;
      }
    }
  }
  return { pixels, width: w, height: h };
}

let engine;
self.onmessage = async ({ data }) => {
  try {
    if (!engine) engine = loadEngine();
    const { core, api } = await engine;
    const { pixels, width, height } = prepare(data.rgba, data.width, data.height);
    const address = core._malloc(pixels.length);
    if (!address) throw new Error("Thiếu bộ nhớ cho ảnh này. Hãy chọn vùng nhỏ hơn.");
    try {
      core.HEAPU8.set(pixels, address);
      api.SetPageSegMode(6);
      api.SetImage(address, width, height, 1, width);
      api.SetSourceResolution(150);
      const text = api.GetUTF8Text().normalize("NFC").trim().replace(/[ \t]*\r?\n(?:[ \t]*\r?\n)*/g, "\n");
      self.postMessage({ text });
    } finally {
      api.Clear();
      core._free(address);
    }
  } catch (error) {
    self.postMessage({ error: String(error.message || error) });
  }
};

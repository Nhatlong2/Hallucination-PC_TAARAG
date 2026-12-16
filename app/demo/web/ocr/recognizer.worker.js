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

function luminance(data, offset) {
  return (77 * data[offset] + 150 * data[offset + 1] + 29 * data[offset + 2]) >> 8;
}

function prepare(data, width, height) {
  const gray = new Uint8Array(width * height);
  let sum = 0;
  for (let i = 0; i < gray.length; ++i) {
    const p = i * 4;
    gray[i] = luminance(data, p);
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

function findYellowBadges(data, width, height) {
  // Sample connected yellow regions. Scaling the sampling step also bounds
  // the space needed for the mask and its flood-fill queue on large frames.
  const step = Math.max(1, Math.ceil(Math.sqrt(width * height / 1000000)));
  const cols = Math.ceil(width / step), rows = Math.ceil(height / step);
  const mask = new Uint8Array(cols * rows);
  for (let y = 0; y < rows; ++y) {
    for (let x = 0; x < cols; ++x) {
      const p = (y * step * width + x * step) * 4;
      const r = data[p], g = data[p + 1], b = data[p + 2];
      if (r >= 155 && g >= 115 && r - g >= -10 && r - g <= 85 && g - b >= 40) {
        mask[y * cols + x] = 1;
      }
    }
  }
  const queue = new Int32Array(mask.length);
  const badges = [];
  function visit(index, tail) {
    if (!mask[index]) return tail;
    mask[index] = 0;
    queue[tail] = index;
    return tail + 1;
  }
  for (let i = 0; i < mask.length; ++i) {
    if (!mask[i]) continue;
    let minX = cols, minY = rows, maxX = 0, maxY = 0;
    let tail = visit(i, 0);
    for (let head = 0; head < tail; ++head) {
      const index = queue[head];
      const x = index % cols, y = Math.floor(index / cols);
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      if (x > 0) tail = visit(index - 1, tail);
      if (x + 1 < cols) tail = visit(index + 1, tail);
      if (y > 0) tail = visit(index - cols, tail);
      if (y + 1 < rows) tail = visit(index + cols, tail);
    }
    const w = maxX - minX + 1, h = maxY - minY + 1;
    if (Math.min(w, h) * step < 12 || w * step > width * 0.13 || h * step > height * 0.22 ||
        w / h < 0.75 || w / h > 1.35 || tail < 0.58 * w * h) continue;
    const x = minX * step, y = minY * step;
    badges.push({ x, y, width: w * step, height: h * step });
    if (badges.length > 16) return [];
  }
  return badges;
}

function findChoiceGrid(badges) {
  // Require a unique complete grid of similarly sized badge shapes. Read
  // each label from its image later; geometry only assigns text crop bounds.
  const grids = [];
  for (const topLeft of badges) {
    const size = (topLeft.width + topLeft.height) / 2;
    const similar = badges.filter(b => b !== topLeft &&
      Math.abs(b.width - topLeft.width) <= size * 0.25 &&
      Math.abs(b.height - topLeft.height) <= size * 0.25);
    const right = similar.filter(b => b.x - topLeft.x >= 4 * size &&
      Math.abs(b.y - topLeft.y) <= 0.45 * size);
    const below = similar.filter(b => b.y - topLeft.y >= 2 * size &&
      Math.abs(b.x - topLeft.x) <= 0.45 * size);
    for (const topRight of right) {
      for (const bottomLeft of below) {
        for (const bottomRight of similar) {
          if (Math.abs(bottomRight.x - topRight.x) <= 0.45 * size &&
              Math.abs(bottomRight.y - bottomLeft.y) <= 0.45 * size) {
            grids.push([topLeft, topRight, bottomLeft, bottomRight]);
          }
        }
      }
    }
  }
  return grids.length === 1 ? grids[0] : null;
}

function crop(frame, left, top, right, bottom) {
  const x = Math.max(0, Math.floor(left)), y = Math.max(0, Math.floor(top));
  const width = Math.min(frame.width, Math.ceil(right)) - x;
  const height = Math.min(frame.height, Math.ceil(bottom)) - y;
  if (width <= 0 || height <= 0) return null;
  const rgba = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; ++row) {
    const start = ((y + row) * frame.width + x) * 4;
    rgba.set(frame.rgba.subarray(start, start + width * 4), row * width * 4);
  }
  return { rgba, width, height };
}

function prepareBadge(image, size, cutoff) {
  const { rgba, width, height } = image;
  const padding = 12;
  const w = size + 2 * padding, h = size + 2 * padding;
  const pixels = new Uint8Array(w * h).fill(255);
  for (let y = 0; y < size; ++y) {
    const sy = (y + 0.5) * (height - 1) / size;
    const iy = Math.floor(sy), fy = sy - iy;
    for (let x = 0; x < size; ++x) {
      const sx = (x + 0.5) * (width - 1) / size;
      const ix = Math.floor(sx), fx = sx - ix;
      const p = (iy * width + ix) * 4;
      const next = p + width * 4;
      const top = luminance(rgba, p) * (1 - fx) + luminance(rgba, p + 4) * fx;
      const bottom = luminance(rgba, next) * (1 - fx) + luminance(rgba, next + 4) * fx;
      pixels[(y + padding) * w + x + padding] = top * (1 - fy) + bottom * fy >= cutoff ? 255 : 0;
    }
  }
  return { pixels, width: w, height: h };
}

function recognize({ core, api }, { pixels, width, height }, mode) {
  const address = core._malloc(pixels.length);
  if (!address) throw new Error("Thiếu bộ nhớ cho ảnh này. Hãy chọn vùng nhỏ hơn.");
  try {
    core.HEAPU8.set(pixels, address);
    api.SetPageSegMode(mode);
    api.SetImage(address, width, height, 1, width);
    api.SetSourceResolution(150);
    return api.GetUTF8Text().normalize("NFC").trim().replace(/[ \t]*\r?\n(?:[ \t]*\r?\n)*/g, "\n");
  } finally {
    api.Clear();
    core._free(address);
  }
}

function readText(engine, image, mode = 6) {
  return image ? recognize(engine, prepare(image.rgba, image.width, image.height), mode) : "";
}

function readLabel(engine, glyph) {
  if (!glyph || glyph.width < 2 || glyph.height < 2) return "";
  const labels = new Set();
  // Read the single glyph at several sizes and thresholds. Only letters
  // actually recognized by the engine can become answer labels.
  for (const [size, cutoff] of [[76, 125], [62, 115], [88, 135], [54, 142]]) {
    const text = recognize(engine, prepareBadge(glyph, size, cutoff), 10).toUpperCase();
    if (/^[A-D]$/.test(text)) labels.add(text);
  }
  return labels.size === 1 ? labels.values().next().value : "";
}

function trimDarkPanel(image) {
  if (!image) return null;
  const { rgba, width, height } = image;
  let left = width, top = height, right = -1, bottom = -1, lightPixels = 0;
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      if (luminance(rgba, (y * width + x) * 4) >= 170) {
        left = Math.min(left, x);
        right = Math.max(right, x);
        top = Math.min(top, y);
        bottom = Math.max(bottom, y);
        ++lightPixels;
      }
    }
  }
  // Dark panels have sparse light text and low-contrast card edges. Keep a
  // margin for antialiasing and leave light or low-contrast regions untouched.
  if (lightPixels < 20 || lightPixels > width * height * 0.25) return image;
  // A bright stroke at the crop boundary may be part of a clipped option.
  if (right >= width - 2) return null;
  const margin = 4;
  return crop(image, left - margin, top - margin, right + 1 + margin, bottom + 1 + margin);
}

function readGrid(engine, frame, badges) {
  const [topLeft, topRight, bottomLeft, bottomRight] = badges;
  const centerY = badge => badge.y + badge.height / 2;
  const upper = (centerY(topLeft) + centerY(topRight)) / 2;
  const lower = (centerY(bottomLeft) + centerY(bottomRight)) / 2;
  const rowGap = lower - upper;
  const colGap = ((topRight.x - topLeft.x) + (bottomRight.x - bottomLeft.x)) / 2;
  const top = upper - rowGap / 2;
  const middle = (upper + lower) / 2;
  const end = lower + rowGap / 2;
  const labels = new Map();
  for (const [index, badge] of badges.entries()) {
    const { x, y, width: w, height: h } = badge;
    const glyph = crop(frame, x + w * 0.17, y + h * 0.13, x + w * 0.83, y + h * 0.89);
    const label = readLabel(engine, glyph);
    if (!/^[A-D]$/.test(label) || labels.has(label)) return null;
    const rowStart = index < 2 ? top : middle;
    const rowEnd = index < 2 ? middle : end;
    const right = index % 2 === 0 ? badges[index + 1].x - w * 0.9 : x + colGap - w * 0.9;
    const body = crop(frame, x + w * 1.15, rowStart + h * 0.15, right, rowEnd - h * 0.15);
    const content = readText(engine, trimDarkPanel(body)).replace(/\s*\n\s*/g, " ");
    if (!content) return null;
    labels.set(label, content);
  }
  const question = readText(engine, crop(frame, 0, 0, frame.width, top), 11);
  if (!question) return null;
  return [question, ...Array.from("ABCD", label => label + ". " + labels.get(label))].join("\n");
}

let engine;
self.onmessage = async ({ data }) => {
  try {
    if (!engine) engine = loadEngine();
    const active = await engine;
    const grid = findChoiceGrid(findYellowBadges(data.rgba, data.width, data.height));
    const text = grid && readGrid(active, data, grid);
    if (text) self.postMessage({ text });
    else self.postMessage({ text: readText(active, data), requiresReview: Boolean(grid) });
  } catch (error) {
    self.postMessage({ error: String(error.message || error) });
  }
};

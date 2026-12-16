"use strict";

const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

// The BTC image stays outside the repo. Pillow only decodes and transforms the test image.
const imagePath = process.env.PC_TAARAG_OCR_BTC_IMAGE;
const missingImage = !imagePath && "Set PC_TAARAG_OCR_BTC_IMAGE to replay the BTC image";
const assets = path.resolve(__dirname, "../app/demo/web/ocr");

const loadPixels = [
  "import io, json, struct, sys",
  "from PIL import Image, ImageOps",
  "image = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert('RGBA')",
  "scale, variant = json.loads(sys.argv[2])",
  "size = tuple(round(length * scale) for length in image.size)",
  "image = image.resize(size, Image.Resampling.LANCZOS)",
  "if variant == 'context':",
  "    image = ImageOps.expand(image, border=(45, 30, 95, 65), fill=(24, 27, 32, 255))",
  "if variant == 'compressed':",
  "    buffer = io.BytesIO()",
  "    image.convert('RGB').save(buffer, 'JPEG', quality=50)",
  "    image = Image.open(buffer).convert('RGBA')",
  "if variant == 'clipped':",
  "    image = image.crop((0, 0, image.width, round(image.height * 0.66)))",
  "if variant == 'clipped_right':",
  "    image = image.crop((0, 0, round(1948 * scale), image.height))",
  "if variant in ('duplicate_label', 'swapped_labels'):",
  "    badge_a = image.crop(tuple(round(p * scale) for p in (61, 333, 121, 392)))",
  "    if variant == 'swapped_labels':",
  "        badge_b = image.crop(tuple(round(p * scale) for p in (1117, 333, 1177, 392)))",
  "        image.paste(badge_b, (round(61 * scale), round(333 * scale)))",
  "    image.paste(badge_a, (round(1117 * scale), round(333 * scale)))",
  "sys.stdout.buffer.write(struct.pack('<II', *image.size))",
  "sys.stdout.buffer.write(image.tobytes())",
].join("\n");

function readFrame(scale, variant) {
  const python = process.platform === "win32" ? ["py", "-3.11"] : ["python3"];
  const [executable, ...version] = python;
  const frame = execFileSync(executable, [
    ...version, "-B", "-c", loadPixels, imagePath, JSON.stringify([scale, variant]),
  ], { maxBuffer: 40_000_000 });
  const width = frame.readUInt32LE(0);
  const height = frame.readUInt32LE(4);
  assert.equal(frame.length, 8 + width * height * 4);
  return { width, height, rgba: frame.subarray(8) };
}

function formNode() {
  return {
    children: [],
    dataset: {},
    value: "",
    classList: { add() {}, remove() {}, toggle() {} },
    get firstChild() { return this.children[0]; },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) { this.children.splice(this.children.indexOf(child), 1); },
    addEventListener() {},
    setAttribute() {},
    getAttribute() { return null; },
  };
}

const nodes = new Map();
function element(id) {
  if (!nodes.has(id)) nodes.set(id, formNode());
  return nodes.get(id);
}

let read;
function loadWorker() {
  global.self = globalThis;
  global.importScripts = (...scripts) => {
    for (const script of scripts) {
      const imported = require(path.join(assets, script));
      if (script === "./tesseract-core-simd-lstm.js") {
        global.TesseractCore = () => imported({
          wasmBinary: fs.readFileSync(path.join(assets, "tesseract-core-simd-lstm.wasm")),
        });
      }
    }
  };
  global.fetch = async url => {
    assert.equal(url, "./vie.traineddata");
    const bytes = fs.readFileSync(path.join(assets, url));
    return { ok: true, arrayBuffer: async () => bytes };
  };
  global.window = {};
  global.document = { addEventListener() {}, getElementById: element, createElement: formNode };
  require("../app/demo/web/app.js");
  require("../app/demo/web/ocr/recognizer.worker.js");
  read = async frame => {
    let result;
    global.postMessage = message => { result = message; };
    await global.onmessage({ data: frame });
    assert.ok(result, "Worker must reply");
    assert.equal(result.error, undefined);
    assert.equal(typeof result.text, "string");
    return result;
  };
}

function plain(text) {
  return text.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").replace(/\s+/g, " ");
}

function optionTerms(text) {
  // Compare the network levels themselves. The engine can misread arrows and vowels.
  return plain(text).replace(/[.!?]$/u, "").split(/\s*(?:→|[~>\-]+)\s*/u)
    .map(term => term.replace(/^m[og]ng xi nghiep$/u, "mang xi nghiep"));
}

test("BTC grid yields four distinct choices in the form at several pixel sizes", {
  skip: missingImage,
}, async t => {
  loadWorker();
  const { parsePastedMcq, applyOcrText } = window.__PC_TAARAG_DEMO__;
  for (const [scale, variant] of [
    [0.5, "original"], [0.67, "original"], [0.8, "original"], [1, "original"],
    [1.25, "original"], [0.72, "context"], [0.75, "compressed"],
  ]) {
    await t.test(variant + " at " + Math.round(scale * 100) + "%", async subtest => {
      const frame = readFrame(scale, variant);
      const { text, requiresReview } = await read(frame);
      const parsed = parsePastedMcq(text, true);
      assert.match(plain(parsed?.question ?? ""), /mo hinh/, text);
      assert.equal(parsed.questionType, "single_choice", text);
      assert.deepEqual(parsed.options?.map(option => option.label), ["A", "B", "C", "D"], text);
      const expectedTerms = [
        ["bus truong", "bus he thong", "mang xi nghiep", "mang cong ty"],
        ["mang cong ty", "mang xi nghiep", "bus he thong", "bus truong"],
        ["bus he thong", "bus truong", "mang cong ty", "mang xi nghiep"],
        ["mang xi nghiep", "bus truong", "mang cong ty", "bus he thong"],
      ];
      assert.deepEqual(parsed.options.map(option => optionTerms(option.text)), expectedTerms, text);
      assert.notEqual(requiresReview, true, text);
      assert.equal(applyOcrText(text, false), "");
      assert.equal(element("choice-question").value, parsed.question);
      assert.deepEqual(
        element("choice-options-list").children.map(row => ({
          label: row.dataset.label,
          text: row.children[1].value,
        })),
        parsed.options,
      );
      subtest.diagnostic("Replayed " + frame.width + "×" + frame.height + " pixels");
    });
  }
});

test("Clipping the bottom row does not silently overwrite the four choices", {
  skip: missingImage,
}, async () => {
  if (!read) loadWorker();
  const { applyOcrText } = window.__PC_TAARAG_DEMO__;
  const before = element("choice-question").value;
  const previousChoices = [...element("choice-options-list").children];
  const { text } = await read(readFrame(0.8, "clipped"));
  assert.ok(applyOcrText(text, false));
  assert.equal(element("choice-question").value, before);
  assert.deepEqual(element("choice-options-list").children, previousChoices);
});

test("A grid with duplicate glyphs requires review instead of inventing the missing label", {
  skip: missingImage,
}, async () => {
  if (!read) loadWorker();
  const { text, requiresReview } = await read(readFrame(1, "duplicate_label"));
  assert.equal(requiresReview, true, text);
});

test("A crop that cuts through the right-hand option text requires review", {
  skip: missingImage,
}, async () => {
  if (!read) loadWorker();
  const { text, requiresReview } = await read(readFrame(1, "clipped_right"));
  assert.equal(requiresReview, true, text);
});

test("Moving the A and B glyphs changes which text belongs to A and B", {
  skip: missingImage,
}, async () => {
  if (!read) loadWorker();
  const { parsePastedMcq } = window.__PC_TAARAG_DEMO__;
  const { text, requiresReview } = await read(readFrame(1, "swapped_labels"));
  assert.notEqual(requiresReview, true, text);
  assert.deepEqual(
    parsePastedMcq(text, true)?.options?.map(option => [option.label, optionTerms(option.text)[0]]),
    [["A", "mang cong ty"], ["B", "bus truong"], ["C", "bus he thong"], ["D", "mang xi nghiep"]],
    text,
  );
});

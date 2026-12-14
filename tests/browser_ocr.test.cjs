"use strict";

// Test the shipped parser with no browser, camera access, external packages or server.
const assert = require("node:assert/strict");
const test = require("node:test");
global.window = {};
global.document = { addEventListener() {} };
require("../app/demo/web/app.js");
const { parsePastedMcq, applyOcrText } = window.__PC_TAARAG_DEMO__;

test("OCR keeps formula letters in the stem, decimal commas and wrapped choices", () => {
  const parsed = parsePastedMcq("Câu 7. Tính R × C.\nA.4,17 ms\nB)2 ms\nC: 7\nms\nD.8 ms", true);
  assert.equal(parsed.question, "Tính R × C.");
  assert.equal(parsed.questionType, "single_choice");
  assert.deepEqual(parsed.options.map(o => o.text), ["4,17 ms", "2 ms", "7 ms", "8 ms"]);
});

test("OCR separates multiple choice, true/false and plain answers", () => {
  const multi = parsePastedMcq("Chọn tất cả giá trị đúng.\nA 10 kB\nB 20 kB\nC 30 kB\nD 40 kB", true);
  assert.equal(multi.questionType, "multi_choice");
  assert.equal(parsePastedMcq("Đúng hay sai?\nA. Đúng\nB. Sai", true).questionType, "true_false");
  assert.equal(parsePastedMcq("Giá trị? A. 1 B. 2 C. 3 D. 4", true).questionType, "single_choice");
  assert.equal(parsePastedMcq("Giá trị? A. 1 B. 2").questionType, null);
});

test("uncertain units and incomplete answers request review before writing to any field", () => {
  for (const text of [
    "Giá trị?\nA. 50 kQ\nB. 23 kQ\nC. 15 kQ\nD. 30 kQ",
    "Giá trị?\nA. 5 Hs\nB. 6 ms\nC. 7 ms\nD. 8 ms",
    "Đáp án?\nA. Một\nB. Hai\nD. Bốn",
    "Đáp án?\nA. Một\nB. Hai\nC. Ba",
    "Đáp án?\nA. Một\nB. Hai\nC. Ba\nD. Hai",
  ]) {
    assert.ok(applyOcrText(text, false));
  }
});

test("reversed and clipped drag uses original video pixels", async () => {
  const { recognition } = await import("../app/demo/web/ocr/recognition.js");
  const view = { left: 10, top: 20, width: 640, height: 360 };
  const image = { width: 1280, height: 720 };
  const a = { clientX: 125, clientY: 160 }, b = { clientX: 659, clientY: 8 };
  const area = { x: 230, y: 0, width: 1050, height: 280 };
  assert.deepEqual(recognition.rectangle(a, b, view, image), area);
  assert.deepEqual(recognition.rectangle(b, a, view, image), area);
});

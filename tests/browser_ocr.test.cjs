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

test("OCR handles 2x2 grids, wrapped formula/text lines and space-delimited euro C", () => {
  const grid = parsePastedMcq("Tốc độ RS-485 tối đa?\nA. 1 Mbps   B. 10 Mbps\nC. 100 Mbps   D. 1 Gbps", true);
  assert.equal(grid.questionType, "single_choice");
  assert.deepEqual(grid.options.map(o => o.text), ["1 Mbps", "10 Mbps", "100 Mbps", "1 Gbps"]);

  const wrappedFormula = parsePastedMcq(
    "Tính hằng số thời gian khi\nC = 2 µF nối tiếp với R = 10 kΩ:\nA. 20 ms\nB. 10 ms\nC. 5 ms\nD. 2 ms",
    true
  );
  assert.equal(wrappedFormula.question, "Tính hằng số thời gian khi\nC = 2 µF nối tiếp với R = 10 kΩ:");
  assert.deepEqual(wrappedFormula.options.map(o => o.text), ["20 ms", "10 ms", "5 ms", "2 ms"]);

  const wrappedText = parsePastedMcq(
    "Chọn phát biểu đúng:\nA. Giao thức truyền theo tốc độ\nc bằng tốc độ ánh sáng\nB. Không đồng bộ\nC. Chỉ dùng cáp đồng\nD. Không kiểm lỗi",
    true
  );
  assert.equal(wrappedText.options[0].text, "Giao thức truyền theo tốc độ c bằng tốc độ ánh sáng");

  const wrappedStemA = parsePastedMcq(
    "Cho hai nút mạng:\nA và B nối song song với tải.\nA. 10 m\nB. 20 m\nC. 30 m\nD. 40 m",
    true
  );
  assert.equal(wrappedStemA.options.length, 4);

  const euroSpaced = parsePastedMcq("Tốc độ truyền:\nA. 10 kB\nB. 20 kB\n€ 30 kB\nD. 40 kB", true);
  assert.deepEqual(euroSpaced.options.map(o => o.label + ":" + o.text), [
    "A:10 kB", "B:20 kB", "C:30 kB", "D:40 kB"
  ]);
});

test("OCR recognizes lowercase space-delimited choice labels", () => {
  const parsed = parsePastedMcq("Chọn giá trị đúng.\na 1\nb 2\nc 3\nd 4", true);
  assert.deepEqual(parsed.options, [
    { label: "A", text: "1" },
    { label: "B", text: "2" },
    { label: "C", text: "3" },
    { label: "D", text: "4" },
  ]);
});

test("OCR retains all choices when only the first lines have punctuation", () => {
  const parsed = parsePastedMcq("Tính khi\nC  = 2 µF:\nA. 1\nB. 2\nc 3\nD 4", true);
  assert.equal(parsed.question, "Tính khi\nC  = 2 µF:");
  assert.deepEqual(parsed.options, [
    { label: "A", text: "1" },
    { label: "B", text: "2" },
    { label: "C", text: "3" },
    { label: "D", text: "4" },
  ]);
});

test("OCR separates multiple choice, true/false and plain answers", () => {
  const multi = parsePastedMcq("Chọn tất cả giá trị đúng.\nA 10 kB\nB 20 kB\nC 30 kB\nD 40 kB", true);
  assert.equal(multi.questionType, "multi_choice");
  assert.equal(
    parsePastedMcq("Các phát biểu nào sau đây đúng về Modbus?\nA. 1\nB. 2\nC. 3\nD. 4", true).questionType,
    "multi_choice"
  );
  assert.equal(
    parsePastedMcq("Phát biểu nào sau đây đúng về Modbus?\nA. 1\nB. 2\nC. 3\nD. 4", true).questionType,
    "single_choice"
  );
  assert.equal(parsePastedMcq("Đúng hay sai?\nA. Đúng\nB. Sai", true).questionType, "true_false");
  assert.equal(parsePastedMcq("Giao thức CAN dùng CSMA/CR:\nA. Đúng.\nB. Sai.", true).questionType, "true_false");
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

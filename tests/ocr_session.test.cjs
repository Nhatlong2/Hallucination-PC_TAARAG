"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { setImmediate: settle } = require("node:timers/promises");

// One simulated browser share. Only a frame delivered after the click may be drawn.
test("OCR keeps the same source through close, refresh, delayed video and retry", async () => {
  const controls = new Map();
  function get(id) {
    if (!controls.has(id)) {
      controls.set(id, Object.assign(new EventTarget(), {
        classList: { add() {}, toggle() {}, remove() {} }, dataset: {}, open: false,
        showModal() { this.open = true; },
        close() { this.open = false; this.dispatchEvent(new Event("close")); },
        focus() {},
        getContext() {
          return { fillRect() {}, drawImage() {}, getImageData: () => ({ data: new Uint8ClampedArray(4) }) };
        },
      }));
    }
    return controls.get(id);
  }
  const click = id => get(id).dispatchEvent(new Event("click"));
  const track = Object.assign(new EventTarget(), {
    readyState: "live", muted: false, stop() { this.readyState = "ended"; },
  });
  const source = Object.assign(new EventTarget(), {
    getVideoTracks: () => [track], getTracks: () => [track],
  });
  let requests = 0, nextFrame;
  const player = {
    paused: true, readyState: 2, videoWidth: 640, videoHeight: 480,
    async play() { this.paused = false; },
    pause() { this.paused = true; },
    requestVideoFrameCallback(fn) { nextFrame = fn; return 1; },
    cancelVideoFrameCallback() { nextFrame = null; },
  };
  const appended = [];
  global.document = Object.assign(new EventTarget(), {
    body: { appendChild(node) { appended.push(node); return node; } },
    getElementById: get,
    createElement: name => name === "video" ? player : get("snapshot"),
  });
  const gridText = "Chọn một đáp án.\nA. Một\nB. Hai\nC. Ba\nD. Bốn";
  const fills = [];
  global.Worker = class {
    postMessage() {
      queueMicrotask(() => this.onmessage({ data: { text: gridText, requiresReview: true } }));
    }
    terminate() {}
  };
  global.window = Object.assign(new EventTarget(), {
    __PC_TAARAG_DEMO__: {
      getStateSummary: () => ({ inFlight: false }),
      applyOcrText(text, reviewed) {
        fills.push({ text, reviewed });
        return "";
      },
    },
  });
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
    mediaDevices: { async getDisplayMedia() { requests++; return source; } },
  } });
  await import("../app/demo/web/ocr/ocr.js");
  assert.equal(appended.includes(player), true);
  assert.equal(player.className, "ocr-player");
  const picker = get("ocr-crop");
  const deliver = async (time = performance.now()) => {
    nextFrame(performance.now(), { presentationTime: time });
    await settle();
  };

  click("btn-enable-ocr");
  await settle();
  await deliver();
  assert.equal(picker.open, true);
  // A valid-looking fallback with uncertain glyphs still needs user review.
  click("ocr-full");
  await settle();
  assert.deepEqual(fills, []);
  assert.equal(get("ocr-correction").hidden, false);
  assert.equal(get("ocr-revised").value, gridText);
  click("ocr-accept");
  assert.deepEqual(fills, [{ text: gridText, reviewed: true }]);
  assert.equal(picker.open, false);
  click("btn-clear-form");
  click("btn-enable-ocr");
  await deliver(0);
  assert.equal(picker.open, false);
  await deliver();
  assert.equal(picker.open, true);
  player.videoWidth = 1024;
  click("ocr-refresh");
  await deliver();
  assert.equal(get("ocr-frame").width, 1024);
  click("ocr-close");

  // Static/frozen shared tab: no new rVFC arrives, fallback uses live decoded frame.
  player.videoWidth = 1280;
  click("btn-enable-ocr");
  await new Promise(resolve => setTimeout(resolve, 550));
  assert.equal(picker.open, true);
  assert.equal(get("ocr-frame").width, 1280);
  click("ocr-close");

  track.muted = true;
  click("btn-enable-ocr");
  assert.equal(nextFrame, null);
  track.muted = false;
  track.dispatchEvent(new Event("unmute"));
  player.readyState = 1;
  await deliver();
  assert.equal(picker.open, false);
  assert.equal(track.readyState, "live");
  player.readyState = 2;
  click("btn-enable-ocr");
  await deliver();
  assert.equal(picker.open, true);
  assert.equal(requests, 1);
  track.dispatchEvent(new Event("ended"));
  assert.equal(player.srcObject, null);
  assert.equal(picker.open, false);
  assert.equal(get("btn-enable-ocr").textContent, "Bật OCR");
});

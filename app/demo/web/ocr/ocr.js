import { recognition } from "./recognition.js";

const get = id => document.getElementById(id);
const demo = window.__PC_TAARAG_DEMO__;
const picker = get("ocr-crop");
const frame = get("ocr-frame");
const pen = frame.getContext("2d");
const snapshot = document.createElement("canvas");
const player = document.createElement("video");
player.muted = true;
player.playsInline = true;
player.className = "ocr-player";
player.tabIndex = -1;
player.setAttribute?.("aria-hidden", "true");
document.body?.appendChild?.(player);
const STATIC_FRAME_FALLBACK_MS = 450;
const scanButton = get("btn-enable-ocr");
const refreshButton = get("ocr-refresh");
const initialTitle = scanButton.title;
let selectionStart;
let stream = null;
let capture = null;
let operation = 0;
let reading = false;
let acquiring = false;
let elapsed;

function message(text, kind = "") {
  const out = picker.open ? get("ocr-info") : get("ocr-status");
  out.textContent = text;
  out.dataset.kind = kind;
}

function busy() {
  if (!demo.getStateSummary().inFlight) return false;
  message("Hãy đợi suy luận xong trước khi nhập đề khác.", "error");
  return true;
}

function showSource(active) {
  scanButton.textContent = active ? "Quét đề tiếp" : "Bật OCR";
  scanButton.title = active ? "Lấy ảnh mới từ thẻ đang chia sẻ" : initialTitle;
  scanButton.classList.toggle("sharing", active);
  get("ocr-stop").hidden = get("ocr-stop-crop").hidden = !active;
  get("ocr-linked").hidden = !active;
}

function stopSharing() {
  ++operation;
  capture?.abort();
  const previous = stream;
  stream = null;
  player.pause();
  player.srcObject = null;
  previous?.getTracks().forEach(track => track.stop());
  showSource(false);
  if (picker.open) picker.close();
  message("Đã ngừng chia sẻ. Bấm Bật OCR để chọn lại thẻ.");
}

function render(rect) {
  pen.drawImage(snapshot, 0, 0);
  if (!rect) return;
  pen.fillStyle = "rgba(7, 24, 46, .5)";
  pen.fillRect(0, 0, frame.width, frame.height);
  const { x, y, width, height } = rect;
  if (width && height) {
    pen.drawImage(snapshot, x, y, width, height, x, y, width, height);
    pen.strokeStyle = "#00d8e8";
    pen.lineWidth = 2 * frame.width / frame.getBoundingClientRect().width;
    pen.strokeRect(x, y, width, height);
  }
}

function present(source, width, height, fromTab = false) {
  if (busy()) return;
  if (!width || !height || width * height > 25000000) throw new Error("Kích thước ảnh không phù hợp.");
  snapshot.width = frame.width = width;
  snapshot.height = frame.height = height;
  const ctx = snapshot.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);
  refreshButton.hidden = !fromTab;
  get("ocr-correction").hidden = true;
  get("ocr-revised").value = "";
  picker.classList.remove("reviewing");
  selectionStart = null;
  render();
  if (!picker.open) picker.showModal();
  message(fromTab ? "Thả chuột để điền đề. Đóng ảnh vẫn giữ thẻ đã chọn." : "Thả chuột để tự điền đề.");
}

// Keep one player attached. Reattaching a live track can replay its previous frame.
async function captureFrame(source, signal) {
  const track = source.getVideoTracks()[0];
  const requestedAt = performance.now();
  let timer, staticTimer, callback;
  try {
    await new Promise((resolve, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      timer = setTimeout(() => reject(new Error("Chưa có khung hình mới.")), 5000);
      function armStaticFallback() {
        if (staticTimer !== undefined) return;
        staticTimer = setTimeout(() => {
          staticTimer = undefined;
          if (!track.muted && track.readyState === "live" && !player.paused &&
              player.srcObject === source && player.readyState >= 2 &&
              player.videoWidth > 0 && player.videoHeight > 0) {
            resolve();
          }
        }, STATIC_FRAME_FALLBACK_MS);
      }
      function onFrame(now, metadata) {
        // The compositor may still have a frame queued from before the click.
        if (track.muted || (metadata.captureTime ?? metadata.presentationTime) < requestedAt) {
          armStaticFallback();
          callback = player.requestVideoFrameCallback(onFrame);
          return;
        }
        resolve();
      }
      function start() {
        if (player.srcObject !== source) player.srcObject = source;
        if (player.requestVideoFrameCallback) {
          callback = player.requestVideoFrameCallback(onFrame);
        } else {
          player.addEventListener("timeupdate", resolve, { once: true, signal });
        }
        if (player.paused) player.play().catch(reject);
        armStaticFallback();
      }
      if (track.muted) track.addEventListener("unmute", start, { once: true, signal });
      else start();
    });
    if (signal.aborted || stream !== source) return;
    if (track.readyState !== "live" || track.muted || player.readyState < 2) {
      throw new Error("Nguồn chưa sẵn sàng.");
    }
    present(player, player.videoWidth, player.videoHeight, true);
  } finally {
    clearTimeout(timer);
    clearTimeout(staticTimer);
    if (callback !== undefined) player.cancelVideoFrameCallback(callback);
  }
}

async function scanStream() {
  if (acquiring || reading || busy()) return;
  if (!stream && !navigator.mediaDevices?.getDisplayMedia) {
    message("Hãy mở localhost bằng Chrome hoặc Edge, hoặc chọn Mở ảnh.", "error");
    return;
  }
  const current = ++operation;
  acquiring = true;
  scanButton.disabled = refreshButton.disabled = get("ocr-full").disabled = true;
  try {
    if (!stream) {
      message("Chọn thẻ Google Meet có đề bài trong hộp thoại của trình duyệt.");
      const options = {
        video: { displaySurface: "browser", frameRate: { ideal: 5, max: 10 } },
        audio: false, selfBrowserSurface: "exclude", surfaceSwitching: "exclude"
      };
      if (window.CaptureController?.prototype.setFocusBehavior) {
        options.controller = new CaptureController();
        options.controller.setFocusBehavior("no-focus-change");
      }
      const obtained = await navigator.mediaDevices.getDisplayMedia(options);
      if (current !== operation) {
        obtained.getTracks().forEach(track => track.stop());
        return;
      }
      stream = obtained;
      const track = obtained.getVideoTracks()[0];
      if (track?.readyState !== "live") return stopSharing();
      const onEnd = () => {
        if (stream === obtained) stopSharing();
      };
      track.addEventListener("ended", onEnd, { once: true });
      obtained.addEventListener("inactive", onEnd, { once: true });
      showSource(true);
    }
    capture = new AbortController();
    message("Đang lấy khung hình mới từ thẻ đã chọn…");
    await captureFrame(stream, capture.signal);
    if (current === operation && picker.open) {
      get("ocr-status").textContent = "Bấm Quét đề tiếp khi thẻ chuyển sang câu mới.";
      get("ocr-status").dataset.kind = "";
    }
  } catch (err) {
    if (current !== operation) return;
    if (stream) {
      if (stream.getVideoTracks()[0]?.readyState !== "live") return stopSharing();
      // Temporary mute or a delayed frame must not revoke the user's selection.
      message(picker.open ? "Vẫn là ảnh trước. Bấm Lấy ảnh mới để thử lại." :
        "Chưa nhận được hình mới. Thẻ vẫn được giữ, hãy bấm Quét đề tiếp.", "error");
    } else if (err.name === "NotAllowedError" || err.name === "AbortError") {
      message("Chưa chia sẻ. Bạn có thể chọn lại thẻ Meet hoặc mở ảnh.");
    } else {
      message("Không lấy được hình. Hãy thử chọn thẻ Meet hoặc mở ảnh.", "error");
    }
  } finally {
    capture?.abort();
    capture = null;
    acquiring = false;
    scanButton.disabled = refreshButton.disabled = get("ocr-full").disabled = false;
  }
}

async function loadImage(blob) {
  if (acquiring || reading || busy()) return;
  const current = ++operation;
  let image;
  try {
    if (blob.size > 25000000) throw new Error("Ảnh quá lớn.");
    image = await createImageBitmap(blob);
    if (current === operation) present(image, image.width, image.height);
  } catch {
    if (current === operation) message("Hãy chọn ảnh PNG, JPEG hoặc WebP nhỏ hơn 25 MB.", "error");
  } finally {
    image?.close();
  }
}

function fill(text, reviewed = false, requiresReview = false) {
  const warning = requiresReview
    ? "Chưa đọc chắc cả bốn ô. Soát lại nhãn và nội dung hoặc khoanh lại vùng đề."
    : demo.applyOcrText(text, reviewed);
  if (warning) {
    get("ocr-revised").value = text;
    get("ocr-correction").hidden = false;
    picker.classList.add("reviewing");
    message(warning, "error");
    get("ocr-revised").focus();
    return;
  }
  picker.close();
  message("Đã điền đề trong " + elapsed + " ms. Kiểm tra số, đơn vị và loại câu trước khi chạy.", "ok");
  get("choice-question").focus({ preventScroll: true });
}

function setReading(value) {
  reading = value;
  picker.classList.toggle("reading", value);
  refreshButton.disabled = get("ocr-full").disabled = value;
}

async function scan(area) {
  if (acquiring || reading || busy()) return;
  const current = ++operation;
  setReading(true);
  get("ocr-correction").hidden = true;
  picker.classList.remove("reviewing");
  message("Đang đọc chữ trên máy…");
  try {
    const result = await recognition.read(snapshot, area);
    if (current !== operation || !picker.open) return;
    elapsed = Math.round(result.ms);
    if (!result.text) {
      message("Chưa thấy chữ. Kéo lại khung quanh đề và các phương án.", "error");
      return;
    }
    fill(result.text, false, result.requiresReview);
  } catch (error) {
    if (current === operation && error.name !== "AbortError") message(error.message, "error");
  } finally {
    if (current === operation) setReading(false);
  }
}

frame.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0 || reading || acquiring) return;
  event.preventDefault();
  selectionStart = event;
  frame.setPointerCapture(event.pointerId);
  render();
});
frame.addEventListener("pointermove", event => {
  if (selectionStart?.pointerId !== event.pointerId) return;
  render(recognition.rectangle(selectionStart, event, frame.getBoundingClientRect(), snapshot));
});
frame.addEventListener("pointerup", event => {
  if (selectionStart?.pointerId !== event.pointerId) return;
  const rect = recognition.rectangle(selectionStart, event, frame.getBoundingClientRect(), snapshot);
  selectionStart = null;
  render(rect);
  scan(rect);
});
frame.addEventListener("lostpointercapture", () => {
  if (selectionStart) {
    selectionStart = null;
    render();
  }
});
picker.addEventListener("close", () => {
  ++operation;
  capture?.abort();
  if (reading) recognition.cancel();
  setReading(false);
  selectionStart = null;
  frame.width = snapshot.width = 0;
  frame.height = snapshot.height = 0;
  get("ocr-revised").value = "";
});
scanButton.addEventListener("click", scanStream);
refreshButton.addEventListener("click", scanStream);
get("ocr-stop").addEventListener("click", stopSharing);
get("ocr-stop-crop").addEventListener("click", stopSharing);
get("ocr-full").addEventListener("click", () => {
  render();
  scan({ x: 0, y: 0, width: snapshot.width, height: snapshot.height });
});
get("ocr-accept").addEventListener("click", () => fill(get("ocr-revised").value.trim(), true));
get("ocr-close").addEventListener("click", () => picker.close());
get("ocr-open-image").addEventListener("click", () => {
  if (!busy()) get("ocr-file").click();
});
get("ocr-file").addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) loadImage(file);
});
document.addEventListener("paste", event => {
  if (picker.open) return;
  const file = Array.from(event.clipboardData?.files || []).find(f => f.type.startsWith("image/"));
  if (file) {
    event.preventDefault();
    event.stopPropagation();
    loadImage(file);
  }
}, true);
get("btn-clear-form").addEventListener("click", () => {
  message(stream ? "Đang chia sẻ. Bấm Quét đề tiếp." : "Chọn thẻ Meet hoặc mở ảnh có đề bài.");
});
window.addEventListener("pagehide", () => {
  stopSharing();
  recognition.cancel();
});

"use strict";

export const recognition = (() => {
  let worker;
  let running = null;

  function cancel() {
    if (worker) worker.terminate();
    worker = null;
    if (running) running(new DOMException("Đã hủy", "AbortError"));
  }

  function read(source, area) {
    if (running) throw new Error("Đang đọc một vùng khác.");
    const start = performance.now();
    const { x, y, width, height } = area;
    if (width < 16 || height < 12) throw new Error("Kéo khung lớn hơn để lấy đủ chữ.");
    if (width * height > 9000000) throw new Error("Chọn vùng nhỏ hơn, chỉ chứa đề và đáp án.");
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { alpha: false });
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(source, x, y, width, height, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    canvas.width = canvas.height = 0;
    if (!worker) worker = new Worker(new URL("./recognizer.worker.js", import.meta.url));
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => finish(new Error("Quét quá lâu. Hãy thu nhỏ vùng chọn.")), 20000);
      function finish(error, text, requiresReview = false) {
        clearTimeout(timeout);
        running = null;
        if (error) {
          if (worker) worker.terminate();
          worker = null;
          reject(error);
        } else {
          resolve({ text, requiresReview, ms: performance.now() - start });
        }
      }
      running = finish;
      worker.onerror = () => finish(new Error("Không mở được OCR. Hãy tải lại trang bằng Chrome hoặc Edge."));
      worker.onmessage = event => {
        const { text, error, requiresReview } = event.data;
        finish(error ? new Error(error) : null, text, requiresReview);
      };
      worker.postMessage({ rgba, width, height }, [rgba.buffer]);
    });
  }

  function rectangle(a, b, display, source) {
    const px = x => Math.max(0, Math.min(source.width, Math.round((x - display.left) * source.width / display.width)));
    const py = y => Math.max(0, Math.min(source.height, Math.round((y - display.top) * source.height / display.height)));
    const ax = px(a.clientX), ay = py(a.clientY);
    const bx = px(b.clientX), by = py(b.clientY);
    return { x: Math.min(ax, bx), y: Math.min(ay, by), width: Math.abs(ax - bx), height: Math.abs(ay - by) };
  }

  return { read, cancel, rectangle };
})();

/* PC-TAARAG v2.0 L40S Hybrid Combat Client — Pure Vanilla JS (Zero CDN, Zero eval, Safe DOM textContent) */
(function () {
  "use strict";

  const LABELS = ["A", "B", "C", "D"];
  const FIXED_TEAM_NAME = "Hallucination";
  const DEFAULT_PIPELINE_PROFILE = "adaptive_fast_path_additive";
  const DEFAULT_TIME_BUDGET_S = 90;
  const MASCOT_STORAGE_KEY = "pc_taarag_mascot_visible";
  const MASCOT_STATES = ["idle", "thinking", "formula", "confident", "cautious"];
  const MASCOT_CONFIDENT_THRESHOLD = 0.85;
  const MASCOT_CALC_TOOLS = new Set([
    "bitwise_calculator",
    "error_control_calculator",
    "bus_phy_calculator",
    "safe_calculator",
    "unit_converter",
    "propagation_calculation",
    "serial_calculation",
    "calculate_subnet",
    "check_same_subnet",
    "convert_number_base",
    "modbus_decoder",
  ]);
  const MASCOT_CALC_TOOL_IDS = new Set([
    "TL-005",
    "TL-006",
    "TL-007",
    "TL-008",
    "TL-010",
    "TL-011",
    "TL-012",
    "TL-022",
    "TL-023",
  ]);

  const state = {
    teamName: FIXED_TEAM_NAME,
    choiceQType: "single_choice",
    customQidCounter: 0,
    options: [],
    status: null,
    audit: null,
    inFlight: false,
    abortController: null,
    latestRequestSeq: 0,
    currentResult: null,
    previousResult: null,
    timerHandle: null,
    timerStartedAt: 0,
    figureZoomPct: 100,
    mascotVisible: true,
    mascotState: "idle",
    mascotBubble: "Sẵn sàng! Ctrl+Enter để giải",
  };

  function $(id) {
    return document.getElementById(id);
  }

  function clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function getActivePipelineProfile() {
    if (state.status && typeof state.status.active_profile_id === "string" && state.status.active_profile_id.trim()) {
      return state.status.active_profile_id.trim();
    }
    return DEFAULT_PIPELINE_PROFILE;
  }

  function cleanExcerptMarkdown(rawText) {
    return String(rawText || "").replace(/\*\*/g, "");
  }

  function autoGrowOptionTextarea(textarea) {
    if (!textarea) return;
    const text = String(textarea.value || "");
    const lines = text.split("\n");
    let visualLines = 0;
    for (let i = 0; i < lines.length; i++) {
      visualLines += Math.max(1, Math.ceil(lines[i].length / 64));
    }
    textarea.rows = Math.max(2, Math.min(8, visualLines));
  }

  function setToolsCardEmpty(isEmpty) {
    const card = $("tools-card");
    if (card) card.classList.toggle("tools-empty", Boolean(isEmpty));
  }

  function normalizeAnswerLabels(raw) {
    const tokens = [];
    if (Array.isArray(raw)) {
      for (const item of raw) {
        if (typeof item === "string") {
          const clean = item.trim().toUpperCase();
          if (LABELS.includes(clean)) tokens.push(clean);
        }
      }
    } else if (typeof raw === "string") {
      const cleaned = raw.trim().replace(/^[\[\(\s]+|[\]\)\s]+$/g, "");
      if (cleaned) {
        const parts = cleaned.split(/[\s,;|/&+]+/);
        for (const p of parts) {
          const up = p.trim().toUpperCase();
          if (LABELS.includes(up)) tokens.push(up);
        }
      }
    }
    return Array.from(new Set(tokens)).sort();
  }

  function setPill(node, text, variant) {
    if (!node) return;
    node.textContent = text;
    node.className = "pill " + (variant || "pill-neutral");
  }

  function showBanner(id, message) {
    const node = $(id);
    if (!node) return;
    if (!message) {
      node.textContent = "";
      node.classList.add("hidden");
    } else {
      node.textContent = message;
      node.classList.remove("hidden");
    }
  }

  function nextInternalQid() {
    state.customQidCounter += 1;
    return "REQ-CH-" + String(Date.now()) + "-" + String(state.customQidCounter);
  }

  function applyFixedTeamName() {
    state.teamName = FIXED_TEAM_NAME;
    const nameNode = $("team-name");
    if (nameNode) nameNode.textContent = FIXED_TEAM_NAME;
    $("result-heading").textContent = "Kết quả " + FIXED_TEAM_NAME;
  }

  // ---------------- 0B Chibi HaUI Mascot Assistant (Strict CSP, Pure DOM API) ----------------
  function ensureMascotDom() {
    let dock = $("mascot-dock");
    if (!dock) {
      dock = document.createElement("aside");
      dock.id = "mascot-dock";
      dock.className = "mascot-dock mascot-idle";
      dock.setAttribute("aria-live", "polite");
      dock.setAttribute("aria-label", "Trợ lý HaUI Mascot");

      const bubble = document.createElement("div");
      bubble.id = "mascot-bubble";
      bubble.className = "mascot-bubble";

      const dot = document.createElement("span");
      dot.className = "mascot-dot";
      dot.setAttribute("aria-hidden", "true");

      const bubbleText = document.createElement("span");
      bubbleText.id = "mascot-bubble-text";
      bubbleText.className = "mascot-bubble-text";
      bubbleText.textContent = state.mascotBubble;

      bubble.appendChild(dot);
      bubble.appendChild(bubbleText);

      const sprite = document.createElement("img");
      sprite.id = "mascot-sprite";
      sprite.className = "mascot-sprite";
      sprite.setAttribute("src", "/assets/mascot/idle.webp");
      sprite.setAttribute("alt", "HaUI Mascot — idle");
      sprite.setAttribute("width", "120");
      sprite.setAttribute("height", "147");
      sprite.setAttribute("decoding", "async");
      sprite.setAttribute("draggable", "false");

      dock.appendChild(bubble);
      dock.appendChild(sprite);
      document.body.appendChild(dock);
    }
    return dock;
  }

  function readMascotVisibilityPref() {
    try {
      const saved = window.localStorage.getItem(MASCOT_STORAGE_KEY);
      if (saved === "false" || saved === "0") return false;
      return true;
    } catch (_err) {
      return true;
    }
  }

  function persistMascotVisibilityPref(visible) {
    try {
      window.localStorage.setItem(MASCOT_STORAGE_KEY, visible ? "true" : "false");
    } catch (_err) {
      // Ignore storage quota or private-mode restrictions cleanly
    }
  }

  function applyMascotVisibility() {
    const dock = ensureMascotDom();
    dock.classList.toggle("hidden", !state.mascotVisible);
    const btn = $("btn-toggle-mascot");
    if (btn) {
      btn.classList.toggle("is-on", state.mascotVisible);
      btn.setAttribute("aria-pressed", String(state.mascotVisible));
    }
    const lbl = $("mascot-toggle-label");
    if (lbl) {
      lbl.textContent = state.mascotVisible ? "Mascot: Bật" : "Mascot: Ẩn";
    }
  }

  function toggleMascotVisibility() {
    state.mascotVisible = !state.mascotVisible;
    persistMascotVisibilityPref(state.mascotVisible);
    applyMascotVisibility();
  }

  function setMascotState(nextState, bubbleMessage) {
    const safeState = MASCOT_STATES.indexOf(nextState) !== -1 ? nextState : "idle";
    const defaultMsg =
      safeState === "thinking"
        ? "Đang truy xuất & suy luận…"
        : safeState === "formula"
        ? "Đã chạy công thức 0B!"
        : safeState === "confident"
        ? "Đã chốt đáp án!"
        : safeState === "cautious"
        ? "Cẩn thận, soát lại bằng chứng!"
        : "Sẵn sàng! Ctrl+Enter để giải";
    const msg = bubbleMessage ? String(bubbleMessage) : defaultMsg;
    state.mascotState = safeState;
    state.mascotBubble = msg;

    const dock = ensureMascotDom();
    for (let i = 0; i < MASCOT_STATES.length; i++) {
      dock.classList.remove("mascot-" + MASCOT_STATES[i]);
    }
    dock.classList.add("mascot-" + safeState);

    const sprite = $("mascot-sprite");
    if (sprite) {
      const targetSrc = "/assets/mascot/" + safeState + ".webp";
      if (sprite.getAttribute("src") !== targetSrc) {
        sprite.setAttribute("src", targetSrc);
      }
      sprite.setAttribute("alt", "HaUI Mascot — " + safeState);
    }

    const bubbleNode = $("mascot-bubble");
    if (bubbleNode) {
      bubbleNode.setAttribute("title", msg);
    }
    const textNode = $("mascot-bubble-text");
    if (textNode) {
      textNode.textContent = msg;
    }
  }

  function hasFormulaToolTriggered(trace) {
    if (!trace || typeof trace !== "object") return false;
    if (trace.has_calculation_tool_ok === true) return true;
    const tools = Array.isArray(trace.tools) ? trace.tools : [];
    for (let i = 0; i < tools.length; i++) {
      const t = tools[i];
      if (!t || typeof t !== "object") continue;
      if (t.status === "error" || t.status === "timeout" || t.status === "blocked") continue;
      const tName = String(t.tool_name || "").trim();
      const tId = String(t.tool_id || "").trim().toUpperCase();
      if (
        MASCOT_CALC_TOOLS.has(tName) ||
        MASCOT_CALC_TOOL_IDS.has(tName.toUpperCase()) ||
        MASCOT_CALC_TOOL_IDS.has(tId)
      ) {
        return true;
      }
    }
    const usedTools = Array.isArray(trace.used_tools) ? trace.used_tools : [];
    for (let j = 0; j < usedTools.length; j++) {
      const raw = String(usedTools[j] || "").trim();
      if (MASCOT_CALC_TOOLS.has(raw) || MASCOT_CALC_TOOL_IDS.has(raw.toUpperCase())) {
        return true;
      }
    }
    return false;
  }

  function extractTraceConfidence(trace) {
    if (!trace || typeof trace !== "object") return null;
    if (typeof trace.confidence === "number" && Number.isFinite(trace.confidence)) {
      return Math.max(0, Math.min(1, trace.confidence));
    }
    if (trace.fusion_scores && typeof trace.fusion_scores === "object") {
      const vals = Object.values(trace.fusion_scores).filter(function (v) {
        return typeof v === "number" && Number.isFinite(v);
      });
      if (vals.length > 0) {
        return Math.max(0, Math.min(1, Math.max.apply(null, vals)));
      }
    }
    if (
      trace.fast_path &&
      typeof trace.fast_path.max_rerank_score === "number" &&
      Number.isFinite(trace.fast_path.max_rerank_score)
    ) {
      return Math.max(0, Math.min(1, trace.fast_path.max_rerank_score));
    }
    if (Array.isArray(trace.citations) && trace.citations.length > 0) {
      let best = -1;
      for (let i = 0; i < trace.citations.length; i++) {
        const sc = trace.citations[i] && trace.citations[i].rerank_score;
        if (typeof sc === "number" && Number.isFinite(sc) && sc > best) {
          best = sc;
        }
      }
      if (best >= 0) return Math.max(0, Math.min(1, best));
    }
    return null;
  }

  function updateMascotForCompletion(trace, labels) {
    const ansLabel = Array.isArray(labels) && labels.length > 0 ? labels.join(", ") : "";
    if (trace && trace.fallback_used) {
      setMascotState("cautious", "Dùng Fallback, soát lại nhé!");
      return;
    }
    if (hasFormulaToolTriggered(trace)) {
      setMascotState(
        "formula",
        ansLabel ? "Công cụ 0B chốt " + ansLabel + "!" : "Đã chạy công thức 0B!"
      );
      return;
    }
    const conf = extractTraceConfidence(trace);
    if (conf !== null && conf >= MASCOT_CONFIDENT_THRESHOLD) {
      const pct = Math.round(conf * 100);
      setMascotState(
        "confident",
        ansLabel ? "Chốt " + ansLabel + " (" + String(pct) + "%)!" : "Độ tin cậy " + String(pct) + "%!"
      );
      return;
    }
    if (conf !== null) {
      setMascotState(
        "cautious",
        "Độ tin cậy " + String(Math.round(conf * 100)) + "%, soát lại!"
      );
      return;
    }
    setMascotState("cautious", "Cẩn thận, kiểm tra lại bằng chứng!");
  }

  function initMascot() {
    state.mascotVisible = readMascotVisibilityPref();
    ensureMascotDom();
    applyMascotVisibility();
    setMascotState("idle", "Sẵn sàng! Ctrl+Enter để giải");
  }

  // ---------------- Match 90s Stopwatch ----------------
  function startStopwatch() {
    stopStopwatch();
    state.timerStartedAt = performance.now();
    const timerNode = $("telemetry-timer");
    if (timerNode) {
      timerNode.textContent = "0.0s / 90s";
      timerNode.className = "pill pill-running";
    }
    state.timerHandle = setInterval(function () {
      const sec = (performance.now() - state.timerStartedAt) / 1000;
      if (timerNode) {
        timerNode.textContent = sec.toFixed(1) + "s / 90s";
        if (sec >= 75) {
          timerNode.className = "pill pill-danger";
        } else if (sec >= 45) {
          timerNode.className = "pill pill-warn";
        }
      }
    }, 100);
  }

  function stopStopwatch(finalSec) {
    if (state.timerHandle !== null) {
      clearInterval(state.timerHandle);
      state.timerHandle = null;
    }
    const timerNode = $("telemetry-timer");
    if (timerNode && typeof finalSec === "number") {
      timerNode.textContent = finalSec.toFixed(2) + "s / 90s";
      timerNode.className = finalSec <= 10 ? "pill pill-ok" : "pill pill-outline";
    }
  }

  // ---------------- Monotonic Quick-Paste MCQ Parser (Ctrl+V) ----------------
  function parsePastedMcq(rawText, fromOcr = false) {
    // OCR can omit the space after a line-leading choice, e.g. "A.4,17 ms".
    const normalized = String(rawText || "")
      .replace(/\r\n?/g, "\n")
      .replace(/^([ \t]*[A-D€][.):])(?=\S)/gm, "$1 ")
      .trim();
    if (!normalized) return null;

    // Strip optional leading "Câu 1:" / "Bài 2." prefix cleanly
    let stripped = normalized.replace(/^(?:câu|bài|question)\s*\d+\s*[:.)\-]\s*/i, "");

    // When scanning slides, prefer one marker per line over e.g. "C." in a formula,
    // without blocking 2x2 grids ("A... B...\nC... D...") or wrapped formula/text lines.
    let lineMarkerRe = null;
    if (fromOcr) {
      const validSequences = ["AB", "ABC", "ABCD", "AB€D"];
      const punctuatedRe = /^[ \t]*([A-D€])[.):][ \t]*/gm;
      const punctuatedSeq = Array.from(stripped.matchAll(punctuatedRe), row => row[1]).join("");
      if (validSequences.includes(punctuatedSeq)) {
        if (punctuatedSeq === "AB€D") stripped = stripped.replace(/^([ \t]*)€(?=[.):])/m, "$1C");
        lineMarkerRe = /^[ \t]*([A-D])[.):][ \t]*/gm;
      } else {
        const spacedRe = /^[ \t]*([A-D€])(?:[.):][ \t]*|[ \t]+(?!=))/gm;
        const spacedSeq = Array.from(stripped.matchAll(spacedRe), row => row[1]).join("");
        if (validSequences.includes(spacedSeq)) {
          if (spacedSeq === "AB€D") stripped = stripped.replace(/^([ \t]*)€(?=[.): \t])/m, "$1C");
          lineMarkerRe = /^[ \t]*([A-D])(?:[.):][ \t]*|[ \t]+(?!=))/gm;
        }
      }
    }

    // Match candidate option markers at start-of-line or preceded by whitespace
    const markerRe =
      lineMarkerRe || /(?:^|[\n\r]|\s{2,}|\s)([A-Da-d])\s*([.):])\s+/g;
    const allHits = [];
    let m;
    while ((m = markerRe.exec(stripped)) !== null) {
      const letter = m[1].toUpperCase();
      const idxInStr = m.index + m[0].indexOf(m[1]);
      allHits.push({
        letter: letter,
        markerStart: idxInStr,
        bodyStart: markerRe.lastIndex,
      });
    }

    // Strict monotonic alphabetical progression check: must start with A -> B (-> C -> D)
    const monotonic = [];
    let expectedIdx = 0;
    for (let i = 0; i < allHits.length; i++) {
      const hit = allHits[i];
      if (hit.letter === LABELS[expectedIdx]) {
        monotonic.push(hit);
        expectedIdx += 1;
        if (expectedIdx >= LABELS.length) break;
      }
    }

    if (monotonic.length < 2) {
      // Check if it is a standalone True/False statement
      const lower = stripped.toLowerCase();
      if ((!fromOcr || !allHits.length) && /(?:^|[^\p{L}])(?:đúng\s+hay\s+sai|đúng\s*\/\s*sai|true\s+or\s+false)\b/u.test(lower)) {
        return {
          question: stripped,
          questionType: "true_false",
          options: [
            { label: "A", text: "Đúng" },
            { label: "B", text: "Sai" },
          ],
        };
      }
      return { question: stripped, questionType: null, options: null };
    }

    const stem = stripped.slice(0, monotonic[0].markerStart).trim();
    if (fromOcr && (!stem || monotonic.length !== allHits.length)) return null;
    const parsedOptions = [];
    for (let j = 0; j < monotonic.length; j++) {
      const start = monotonic[j].bodyStart;
      const end = j + 1 < monotonic.length ? monotonic[j + 1].markerStart : stripped.length;
      const body = stripped
        .slice(start, end)
        .replace(/\s*\n+\s*/g, " ")
        .trim();
      parsedOptions.push({ label: monotonic[j].letter, text: body });
    }

    let detectedType = null;
    if (
      parsedOptions.length === 2 &&
      /^(?:đúng|true)[.!?]?$/i.test(parsedOptions[0].text) &&
      /^(?:sai|false)[.!?]?$/i.test(parsedOptions[1].text)
    ) {
      detectedType = "true_false";
    } else if (
      /(?:chọn\s+(?:tất\s+cả|nhiều|các)\s+(?:đáp\s+án|phương\s+án|phát\s+biểu)|(?:những|các)\s+(?:phát\s+biểu|nhận\s+định|ý|đáp\s+án|phương\s+án)\s+nào|nhiều\s+đáp\s+án)/i.test(
        stem
      )
    ) {
      detectedType = "multi_choice";
    }

    if (fromOcr && !detectedType) {
      detectedType = /chọn\s+(?:tất cả|nhiều)\s+/i.test(stem) ? "multi_choice" : "single_choice";
    }
    return {
      question: stem || stripped,
      questionType: detectedType,
      options: parsedOptions,
    };
  }

  function applyQuickPaste(rawText) {
    const parsed = parsePastedMcq(rawText);
    if (!parsed) return;
    fillQuestion(parsed);
  }

  function fillQuestion(parsed) {
    $("choice-question").value = parsed.question;
    updateNegationWarning();
    if (parsed.questionType) {
      setChoiceQType(parsed.questionType, false);
    }
    if (Array.isArray(parsed.options) && parsed.options.length >= 2) {
      state.options = parsed.options.slice(0, 4);
      renderOptionsEditor();
    }
    showBanner("form-error-box", "");
  }

  function applyOcrText(text, reviewed) {
    if (state.inFlight) return "Hãy đợi suy luận xong trước khi nhập đề khác.";
    const parsed = parsePastedMcq(text, true);
    const options = parsed?.options || [];
    if (options.length < 2 || options.some(opt => !opt.text) ||
        new Set(options.map(opt => opt.text.toLowerCase())).size !== options.length ||
        (!reviewed && options.length < 4 && parsed.questionType !== "true_false")) {
      return "Kiểm tra nhãn và nội dung từng phương án hoặc khoanh lại vùng đề.";
    }
    if (!reviewed && /\d\s*(?:[kmM]?[QO]|[hH]s)(?!\p{L})/u.test(text)) {
      return "Kiểm tra lại ký hiệu đơn vị trên ảnh, nhất là Ω và µs.";
    }
    archiveCurrentResult();
    resetResultPanelOnFailure("Đã điền đề mới. Kiểm tra rồi nhấn Chạy PC-TAARAG.");
    setPill($("run-status-pill"), "Chưa chạy", "pill-neutral");
    showBanner("result-error-box", "");
    $("quick-paste-input").value = [
      parsed.question, ...options.map(opt => opt.label + ". " + opt.text)
    ].join("\n");
    fillQuestion(parsed);
    setMascotState("idle", "Đề mới đã sẵn sàng.");
    return "";
  }

  // ---------------- In-Tab Figure Zoom Modal ----------------
  function applyFigureZoom() {
    const img = $("figure-modal-img");
    if (!img) return;
    img.dataset.zoom = String(state.figureZoomPct);
    const resetBtn = $("fig-zoom-reset");
    if (resetBtn) resetBtn.textContent = String(state.figureZoomPct) + "%";
  }

  function openFigureModal(fig) {
    if (!fig || !fig.figure_url) return;
    state.figureZoomPct = 100;
    $("figure-modal-title").textContent = fig.figure_id || "Hình vẽ SGK";
    const pageInfo = fig.book_page
      ? "Trang sách " + String(fig.book_page) + " (" + (fig.page_range || "") + ")"
      : fig.page_range || "";
    $("figure-modal-sub").textContent = pageInfo ? " · " + pageInfo : "";
    const img = $("figure-modal-img");
    img.src = fig.figure_url;
    img.alt = fig.figure_id || "Hình vẽ SGK";
    applyFigureZoom();
    $("figure-modal").classList.remove("hidden");
  }

  function closeFigureModal() {
    $("figure-modal").classList.add("hidden");
  }

  // ---------------- In-Tab Judge Audit Modal ----------------
  async function openAuditModal() {
    const modal = $("audit-modal");
    const body = $("audit-modal-body");
    clearNode(body);
    body.appendChild(el("p", "empty-note", "Đang tải dữ liệu kiểm toán…"));
    modal.classList.remove("hidden");
    try {
      const res = await fetch("/api/demo/audit", { cache: "no-store" });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      state.audit = data;
      renderAuditModalBody(data);
    } catch (err) {
      clearNode(body);
      body.appendChild(
        el("p", "empty-note", "Không tải được /api/demo/audit: " + (err && err.message ? err.message : String(err)))
      );
    }
  }

  function renderAuditModalBody(data) {
    const body = $("audit-modal-body");
    clearNode(body);

    const summary = el("div", "audit-summary");
    summary.appendChild(
      el(
        "div",
        "",
        "Trạng thái: " +
          String(data.status || "PASS") +
          " · Tổng tham số thực: " +
          Number(data.total_params_billions || 0).toFixed(3) +
          "B / " +
          Number(data.hard_limit_billions || 7.0).toFixed(1) +
          "B (" +
          Number(data.total_params_exact || 0).toLocaleString("en-US") +
          " params)"
      )
    );
    summary.appendChild(
      el(
        "div",
        "trace-item-sub",
        "Air-Gap Offline: " +
          (data.offline_locked ? "ĐÃ KHÓA (100% Offline)" : "Chưa khóa") +
          " · Chỉ mục: " +
          String(data.index_version || "—") +
          " · Ảnh SGK: " +
          String(data.figures_count || 0) +
          "/125 PNG"
      )
    );
    body.appendChild(summary);

    const list = el("div", "list-container");
    const models = Array.isArray(data.models) ? data.models : [];
    models.forEach(function (m) {
      const row = el("div", "trace-item");
      const head = el("div", "trace-item-head");
      head.appendChild(el("span", "", (m.component || "component") + " — " + (m.model_name || "")));
      head.appendChild(
        el(
          "span",
          "pill pill-ok",
          Number(m.params_billions || 0).toFixed(3) + "B · " + String(m.license || "Apache-2.0")
        )
      );
      row.appendChild(head);
      row.appendChild(
        el(
          "div",
          "trace-item-sub",
          "Định dạng: " +
            String(m.quantization_runtime || "none") +
            " · Chính xác: " +
            Number(m.params_exact || 0).toLocaleString("en-US") +
            " · " +
            String(m.verification_status || "")
        )
      );
      list.appendChild(row);
    });
    body.appendChild(list);
  }

  function closeAuditModal() {
    $("audit-modal").classList.add("hidden");
  }

  // ---------------- Status & Health ----------------
  async function checkBackendStatus() {
    try {
      const healthRes = await fetch("/health", { cache: "no-store" });
      if (!healthRes.ok) throw new Error("HTTP /health trả mã " + healthRes.status);
      const statusRes = await fetch("/api/demo/status", { cache: "no-store" });
      if (!statusRes.ok) throw new Error("HTTP /api/demo/status trả mã " + statusRes.status);
      const data = await statusRes.json();
      state.status = data;

      const offlinePill = $("telemetry-offline-pill");
      if (offlinePill) {
        setPill(
          offlinePill,
          data.offline_locked ? "OFFLINE AIR-GAP · " + (data.hw_profile || "L40S") : "CẢNH BÁO OFFLINE",
          data.offline_locked ? "pill-ok" : "pill-danger"
        );
      }

      const rawParams = data.parameter_budget && data.parameter_budget.verified_raw_parameters;
      if (typeof rawParams === "number" && rawParams > 0) {
        $("btn-open-audit").textContent = "Params: " + (rawParams / 1e9).toFixed(3) + "B / 7.0B";
      }

      if (data.mode === "fixture_mock") {
        showBanner(
          "mode-warning-banner",
          "CHẾ ĐỘ FIXTURE SMOKE TEST (NON-COMPETITION): Chỉ dùng kiểm thử giao diện & công cụ cục bộ, không phải suy luận LLM thật."
        );
      } else if (data.real_inference_ready) {
        showBanner("mode-warning-banner", "");
      } else {
        const reasons =
          Array.isArray(data.missing_requirements) && data.missing_requirements.length
            ? data.missing_requirements.join(" | ")
            : "Thiếu trọng số/chỉ mục hoặc Local LLM backend chưa phản hồi.";
        showBanner("mode-warning-banner", "Chưa đủ điều kiện suy luận thật: " + reasons);
      }
    } catch (err) {
      state.status = null;
      showBanner(
        "mode-warning-banner",
        "Không thể kiểm tra /health hoặc /api/demo/status: " +
          (err && err.message ? err.message : String(err))
      );
    }
  }

  // ---------------- Request Lifecycle & Previous Prediction Archive ----------------
  function archiveCurrentResult() {
    if (!state.currentResult) return;
    state.previousResult = state.currentResult;
    state.currentResult = null;
    renderPreviousResult();
  }

  function resetResultPanelForRun(budgetS) {
    clearPredictedHighlights();
    const hero = $("answer-hero");
    hero.className = "answer-hero answer-empty";
    $("answer-hero-value").textContent = "…";
    const heroDetails = $("answer-hero-details");
    clearNode(heroDetails);
    heroDetails.appendChild(
      el("div", "", "Đang chạy suy luận PC-TAARAG v2.0 (ngân sách tối đa " + String(budgetS) + "s)…")
    );
    $("meta-fallback").textContent = "Đang chạy…";
    $("meta-rationale").textContent = "Đang suy luận…";
    $("meta-run-route").textContent = "Đang suy luận…";
    $("figures-card").classList.add("hidden");
    clearNode($("figures-container"));
    const toolsBox = $("tools-container");
    clearNode(toolsBox);
    toolsBox.appendChild(el("p", "empty-note", "Đang chờ kết quả thực thi công cụ…"));
    setToolsCardEmpty(true);
    const citsBox = $("citations-container");
    clearNode(citsBox);
    citsBox.appendChild(el("p", "empty-note", "Đang truy xuất bằng chứng tham chiếu…"));
  }

  function resetResultPanelOnFailure(message) {
    const hero = $("answer-hero");
    hero.className = "answer-hero answer-empty";
    $("answer-hero-value").textContent = "—";
    const heroDetails = $("answer-hero-details");
    clearNode(heroDetails);
    heroDetails.appendChild(el("div", "", message));
    $("meta-fallback").textContent = "Chưa ghi nhận";
    $("meta-rationale").textContent = "Chưa ghi nhận";
    $("meta-run-route").textContent = "Chưa ghi nhận";
    $("meta-latency").textContent = "—";
    $("figures-card").classList.add("hidden");
    clearNode($("figures-container"));
    const toolsBox = $("tools-container");
    clearNode(toolsBox);
    toolsBox.appendChild(el("p", "empty-note", "Chưa ghi nhận công cụ nghiệp vụ nào được gọi cho lượt này."));
    setToolsCardEmpty(true);
    const citsBox = $("citations-container");
    clearNode(citsBox);
    citsBox.appendChild(el("p", "empty-note", "Chưa ghi nhận trích dẫn bằng chứng cho lượt này."));
  }

  function renderPreviousResult() {
    const box = $("previous-result-box");
    const content = $("previous-result-content");
    if (!state.previousResult) {
      box.classList.add("hidden");
      return;
    }
    const prev = state.previousResult;
    clearNode(content);
    const qTypeLabel =
      prev.question_type === "true_false"
        ? "Đúng/Sai"
        : prev.question_type === "multi_choice"
        ? "Nhiều đáp án"
        : "Một đáp án";
    const cfgPart = prev.profileLabel ? " · " + prev.profileLabel : "";
    content.appendChild(
      el(
        "div",
        "",
        "Lượt trước (" + qTypeLabel + cfgPart + ") → Dự đoán: " + prev.displayAnswer + " · Thời gian thực: " + prev.latencyText
      )
    );
    content.appendChild(el("div", "trace-item-sub", "Căn cứ tham chiếu: " + (prev.rationale || "Chưa ghi nhận")));
    box.classList.remove("hidden");
  }

  function resetInferenceControls() {
    state.inFlight = false;
    state.abortController = null;
    $("btn-run-ai").disabled = false;
    $("btn-run-ai").textContent = "Chạy PC-TAARAG";
    $("btn-stop-inference").disabled = true;
  }

  function cancelInFlight() {
    if (!state.inFlight) return;
    state.latestRequestSeq += 1;
    if (state.abortController) state.abortController.abort();
    stopStopwatch();
    resetInferenceControls();
    setPill($("run-status-pill"), "Đã dừng", "pill-warn");
    resetResultPanelOnFailure("Đã dừng lượt suy luận. Bạn có thể chạy lại hoặc nhập câu hỏi mới.");
    setMascotState("cautious", "Đã dừng suy luận!");
  }

  function clearPredictedHighlights() {
    document.querySelectorAll(".option-predicted").forEach(function (node) {
      node.classList.remove("option-predicted");
    });
  }

  // ---------------- Dynamic Options Renderer ----------------
  function renderOptionsEditor() {
    const container = $("choice-options-list");
    const opts = state.options;
    clearNode(container);

    opts.forEach(function (opt, idx) {
      const row = el("div", "option-row");
      row.dataset.label = opt.label;
      row.appendChild(el("span", "opt-label-badge", opt.label));

      const textarea = document.createElement("textarea");
      textarea.className = "input option-textarea";
      textarea.rows = 2;
      textarea.value = opt.text;
      textarea.placeholder = "Nội dung phương án " + opt.label + "…";
      textarea.setAttribute("aria-label", "Nội dung phương án " + opt.label);
      textarea.setAttribute("spellcheck", "false");
      autoGrowOptionTextarea(textarea);
      textarea.addEventListener("input", function () {
        opts[idx].text = textarea.value;
        autoGrowOptionTextarea(textarea);
      });
      row.appendChild(textarea);
      container.appendChild(row);
    });
  }

  function setChoiceQType(qType, autoFillTf) {
    state.choiceQType = qType;
    $("choice-mode-sc").classList.toggle("active", qType === "single_choice");
    $("choice-mode-mc").classList.toggle("active", qType === "multi_choice");
    $("choice-mode-tf").classList.toggle("active", qType === "true_false");
    $("choice-mode-sc").setAttribute("aria-pressed", String(qType === "single_choice"));
    $("choice-mode-mc").setAttribute("aria-pressed", String(qType === "multi_choice"));
    $("choice-mode-tf").setAttribute("aria-pressed", String(qType === "true_false"));

    if (qType === "true_false" && autoFillTf !== false) {
      state.options = [
        { label: "A", text: "Đúng" },
        { label: "B", text: "Sai" },
      ];
    } else if (qType !== "true_false" && state.options.length === 2 && state.options[0].text === "Đúng" && state.options[1].text === "Sai") {
      state.options = LABELS.map(function (label) {
        return { label: label, text: "" };
      });
    }
    renderOptionsEditor();
  }

  function addOption() {
    const opts = state.options;
    if (opts.length >= 4) return;
    opts.push({ label: LABELS[opts.length], text: "" });
    renderOptionsEditor();
  }

  function removeOption() {
    const opts = state.options;
    if (opts.length <= 2) return;
    opts.pop();
    renderOptionsEditor();
  }

  function updateNegationWarning() {
    const stem = $("choice-question").value.normalize("NFC").replace(/\s+/gu, " ").toLowerCase();
    const reversed = /(?:^|[^\p{L}\p{N}_])(?:không (?:đúng|phải|chính xác|hợp lệ|thuộc)|ngoại trừ|loại trừ|trừ(?= *[:?])|(?<!vi )sai(?! (?:số|lệch|pha|bit|hỏng)(?!\p{L})))(?![\p{L}\p{N}_])/u;
    $("negation-warning").hidden = !reversed.test(stem);
  }

  function clearQuestionForm() {
    if (state.inFlight) {
      archiveCurrentResult();
      cancelInFlight();
      setPill($("run-status-pill"), "Chưa chạy", "pill-neutral");
    }
    showBanner("form-error-box", "");
    clearPredictedHighlights();
    const qp = $("quick-paste-input");
    if (qp) qp.value = "";
    $("choice-question").value = "";
    updateNegationWarning();
    if (state.choiceQType === "true_false") {
      state.options = [
        { label: "A", text: "Đúng" },
        { label: "B", text: "Sai" },
      ];
    } else {
      state.options = LABELS.map(function (label) {
        return { label: label, text: "" };
      });
    }
    renderOptionsEditor();
    setMascotState("idle", "Sẵn sàng! Ctrl+Enter để giải");
  }

  // ---------------- Build Clean BTC /predict Payload ----------------
  function buildPredictPayload() {
    const qid = nextInternalQid();
    const qText = $("choice-question").value.trim();
    const qType = state.choiceQType;
    const options = {};
    for (const opt of state.options) {
      const cleanText = opt.text.trim();
      if (!cleanText) {
        return {
          error: "Phương án " + opt.label + " đang để trống. Vui lòng nhập đủ nội dung hoặc bớt phương án.",
        };
      }
      options[opt.label] = cleanText;
    }

    if (qText.length < 3) return { error: "Nội dung câu hỏi phải có tối thiểu 3 ký tự." };
    const optionKeys = Object.keys(options);
    if (optionKeys.length < 2 || optionKeys.length > 4) {
      return { error: "Số phương án phải từ 2 đến 4 (A–D)." };
    }
    const normalizedValues = optionKeys.map(function (k) {
      return options[k].trim().toLowerCase();
    });
    if (new Set(normalizedValues).size !== normalizedValues.length) {
      return { error: "Phát hiện nội dung phương án bị trùng lặp. Vui lòng nhập các phương án phân biệt." };
    }
    return {
      payload: {
        question_id: qid,
        question_text: qText,
        question_type: qType,
        options: options,
        time_budget_seconds: DEFAULT_TIME_BUDGET_S,
      },
    };
  }

  // ---------------- Render Figures, Tools & Citations ----------------
  function highlightPredictedOptions(labels) {
    clearPredictedHighlights();
    const set = new Set(labels);
    $("choice-options-list").querySelectorAll(".option-row").forEach(function (row) {
      row.classList.toggle("option-predicted", set.has(row.dataset.label));
    });
  }

  function renderFiguresGallery(trace) {
    const card = $("figures-card");
    const box = $("figures-container");
    clearNode(box);
    const figs = trace && Array.isArray(trace.figures) ? trace.figures : [];
    if (figs.length === 0) {
      card.classList.add("hidden");
      return;
    }
    figs.forEach(function (fig) {
      const tile = document.createElement("button");
      tile.type = "button";
      tile.className = "figure-thumb-card";
      tile.title = "Bấm để phóng to " + (fig.figure_id || "hình vẽ");
      tile.addEventListener("click", function () {
        openFigureModal(fig);
      });

      const img = document.createElement("img");
      img.className = "figure-thumb-img";
      img.src = fig.figure_url;
      img.alt = fig.figure_id || "Hình vẽ SGK";
      img.loading = "lazy";
      tile.appendChild(img);

      const cap = el(
        "div",
        "figure-thumb-cap",
        (fig.figure_id || "Hình") + (fig.book_page ? " · Tr." + String(fig.book_page) : "")
      );
      tile.appendChild(cap);
      box.appendChild(tile);
    });
    card.classList.remove("hidden");
  }

  function renderToolsList(trace) {
    const box = $("tools-container");
    clearNode(box);
    if (!trace) {
      box.appendChild(el("p", "empty-note", "Chưa ghi nhận trace của lượt chạy này."));
      setToolsCardEmpty(true);
      return;
    }
    const tools = Array.isArray(trace.tools) ? trace.tools : [];
    if (tools.length === 0) {
      box.appendChild(el("p", "empty-note", "Chưa ghi nhận công cụ nghiệp vụ nào được gọi trong lượt này."));
      setToolsCardEmpty(true);
      return;
    }
    setToolsCardEmpty(false);
    tools.forEach(function (t) {
      const card = el("div", "trace-item");
      const head = el("div", "trace-item-head");
      head.appendChild(el("span", "", (t.tool_id ? "[" + t.tool_id + "] " : "") + (t.tool_name || "tool")));
      head.appendChild(
        el(
          "span",
          "pill " + (t.status === "ok" ? "pill-ok" : "pill-danger"),
          (t.status || "unknown") +
            (t.latency_ms !== null && t.latency_ms !== undefined ? " · " + t.latency_ms + " ms" : "")
        )
      );
      card.appendChild(head);
      if (t.expression) card.appendChild(el("div", "trace-item-body", "Đầu vào / Biểu thức: " + t.expression));
      if (t.result !== null && t.result !== undefined && t.result !== "") {
        card.appendChild(el("div", "trace-item-body", "Kết quả xác định 0B: " + t.result + (t.unit ? " " + t.unit : "")));
      }
      if (t.summary) card.appendChild(el("div", "trace-item-sub", t.summary));
      if (t.status === "ok" && ["TL-011", "TL-022", "TL-023"].includes(t.tool_id)) {
        const steps = Array.isArray(t.steps) ? t.steps.slice(0, 6).filter(function (step) {
          return typeof step === "string" && step.trim();
        }) : [];
        const page = typeof t.source_page === "string" ? t.source_page.trim() : "";
        const source = page ? "SGK tr. " + page : "";
        if (steps.length) {
          const details = el("details", "tool-steps");
          const caption = "Các bước tính" + (source ? " · " + source : "");
          details.appendChild(el("summary", "", caption));
          const list = el("ol", "");
          steps.forEach(function (step) { list.appendChild(el("li", "", step)); });
          details.appendChild(list);
          card.appendChild(details);
        } else if (source) {
          card.appendChild(el("div", "trace-item-sub", source));
        }
      }
      box.appendChild(card);
    });
  }

  function renderCitationsList(trace) {
    const box = $("citations-container");
    clearNode(box);
    if (!trace) {
      box.appendChild(el("p", "empty-note", "Chưa ghi nhận trace của lượt chạy này."));
      return;
    }
    const cits = Array.isArray(trace.citations) ? trace.citations : [];
    if (cits.length === 0) {
      box.appendChild(el("p", "empty-note", "Chưa ghi nhận trích dẫn bằng chứng cụ thể."));
      return;
    }
    cits.forEach(function (c) {
      const card = el("div", "trace-item");
      const head = el("div", "trace-item-head");
      const pageLabel = c.book_page
        ? "Tr. " + String(c.book_page) + " (PDF " + String(c.page_range || "").replace(/^p\./, "") + ")"
        : "PDF " + String(c.page_range || "—");
      head.appendChild(el("span", "", (c.source_title || "Hoàng Minh Sơn 2006") + " · " + pageLabel));

      const badges = el("div", "trace-item-badges");
      if (c.figure_url) {
        const figBtn = el("button", "btn btn-ghost btn-xs", "Xem " + (c.figure_id || "Hình"));
        figBtn.type = "button";
        figBtn.addEventListener("click", function () {
          openFigureModal({
            figure_id: c.figure_id,
            figure_url: c.figure_url,
            book_page: c.book_page,
            page_range: c.page_range,
          });
        });
        badges.appendChild(figBtn);
      }
      if (c.cited) badges.appendChild(el("span", "pill pill-ok", "Đã trích dẫn"));
      const scoreTxt =
        c.rerank_score !== null && c.rerank_score !== undefined
          ? "rerank=" + Number(c.rerank_score).toFixed(3)
          : "rerank=—";
      badges.appendChild(el("span", "pill pill-outline", scoreTxt));
      head.appendChild(badges);
      card.appendChild(head);

      const subParts = [];
      if (c.section_path) subParts.push("Mục: " + c.section_path);
      if (c.evidence_id) subParts.push("ID: " + c.evidence_id);
      if (Array.isArray(c.linked_options) && c.linked_options.length) {
        subParts.push("Liên kết: " + c.linked_options.join(", "));
      }
      card.appendChild(el("div", "trace-item-sub", subParts.join(" · ") || "Chưa ghi nhận"));

      const excerptText = cleanExcerptMarkdown(c.excerpt || c.snippet || c.content);
      if (excerptText) card.appendChild(el("p", "evidence-excerpt", excerptText));
      box.appendChild(card);
    });
  }

  function formatRunProfileLabel(prof) {
    if (!prof) return "";
    const base = prof.short_label || prof.label || "";
    if (!base) return "";
    const rankPrefix = prof.priority_rank ? "#" + String(prof.priority_rank) + " " : "";
    const expId = prof.experiment_id ? String(prof.experiment_id) : "";
    const hasExp = expId && base.toUpperCase().indexOf(expId.toUpperCase()) !== -1;
    return rankPrefix + base + (expId && !hasExp ? " (" + expId + ")" : "");
  }

  function formatRunRouteSummary(trace) {
    if (!trace) return "Chưa ghi nhận";
    const parts = [];
    const fp = trace.fast_path;
    const prof = trace.pipeline_profile;

    if (fp && fp.route) {
      if (fp.route === "fast_path_e04") {
        const sc =
          fp.max_rerank_score !== null && fp.max_rerank_score !== undefined
            ? " (rerank=" + Number(fp.max_rerank_score).toFixed(2) + ")"
            : "";
        parts.push("Nhánh nhanh E04" + sc);
      } else {
        const rList = Array.isArray(fp.reasons) && fp.reasons.length ? fp.reasons[0] : "agentic";
        parts.push("Nhánh Agentic E06 (" + rList + ")");
      }
    } else if (prof) {
      parts.push(prof.experiment_id === "E04" ? "One-Shot E04 (0 tool)" : prof.experiment_id + " Agentic ReAct");
    }

    const mc = trace.mc_decomposition;
    if (mc && mc.mode && mc.mode !== "off") {
      if (mc.evaluated && mc.changed) {
        const finalStr = Array.isArray(mc.final_labels) ? mc.final_labels.join(",") : "";
        parts.push("MC " + mc.mode + " → " + finalStr);
      } else if (mc.evaluated) {
        parts.push("MC " + mc.mode + " (giữ baseline)");
      }
    }
    return parts.length ? parts.join(" · ") : "Chưa ghi nhận";
  }

  function renderPredictionResult(payload, predictBody, trace, clientElapsedMs) {
    const labels = normalizeAnswerLabels(predictBody.answer);
    const hero = $("answer-hero");
    const heroVal = $("answer-hero-value");
    const heroDetails = $("answer-hero-details");
    clearNode(heroDetails);

    const isFallback = Boolean(trace && trace.fallback_used);
    hero.className = "answer-hero " + (isFallback ? "answer-fallback" : "answer-ready");

    let displayAnswer = labels.join(", ") || String(predictBody.answer);
    if (payload.question_type === "true_false") {
      const lbl = labels[0] || "";
      const verdict = lbl === "A" ? "ĐÚNG" : lbl === "B" ? "SAI" : "Không xác định";
      displayAnswer = verdict + " (Nhãn " + lbl + ")";
      heroVal.textContent = displayAnswer;
      heroDetails.appendChild(el("div", "", "Quy ước Đúng/Sai: A = Đúng, B = Sai."));
    } else {
      heroVal.textContent = labels.length ? labels.join(", ") : String(predictBody.answer);
      const list = el("ul", "answer-choice-list");
      labels.forEach(function (lbl) {
        list.appendChild(el("li", "", lbl + ". " + (payload.options[lbl] || "(không có nội dung)")));
      });
      heroDetails.appendChild(list);
    }

    highlightPredictedOptions(labels);

    const runProfileLabel = formatRunProfileLabel(trace && trace.pipeline_profile);
    if (trace) {
      $("meta-fallback").textContent = trace.fallback_used ? "Có (Fallback tất định)" : "Không";
      $("meta-rationale").textContent = trace.rationale || "Chưa ghi nhận";
      $("meta-run-route").textContent = formatRunRouteSummary(trace);
    } else {
      $("meta-fallback").textContent = "Chưa ghi nhận";
      $("meta-rationale").textContent = "Chưa ghi nhận (thiếu trace của lượt này).";
      $("meta-run-route").textContent = "Chưa ghi nhận";
    }

    const latencyS =
      (trace && typeof trace.elapsed_ms === "number" ? trace.elapsed_ms : clientElapsedMs) / 1000;
    const latencyText = latencyS.toFixed(2) + "s";
    $("meta-latency").textContent = latencyText;
    stopStopwatch(latencyS);

    renderFiguresGallery(trace);
    renderToolsList(trace);
    renderCitationsList(trace);
    updateMascotForCompletion(trace, labels);

    state.currentResult = {
      question_id: payload.question_id,
      question_type: payload.question_type,
      labels: labels,
      displayAnswer: displayAnswer,
      latencyText: latencyText,
      profileLabel: runProfileLabel,
      rationale: (trace && trace.rationale) || "Chưa ghi nhận",
    };
  }

  // ---------------- Run Single Inference Call via POST /predict ----------------
  async function runInference() {
    if (state.inFlight) {
      showBanner("result-error-box", "Đang có một lượt suy luận chạy — vui lòng chờ hoàn tất.");
      return;
    }

    showBanner("form-error-box", "");
    showBanner("result-error-box", "");

    const built = buildPredictPayload();
    if (built.error) {
      showBanner("form-error-box", built.error);
      return;
    }
    const payload = built.payload;
    payload.time_budget_seconds = Math.min(
      payload.time_budget_seconds,
      (state.status && state.status.max_time_budget_s) || 60
    );

    archiveCurrentResult();
    resetResultPanelForRun(payload.time_budget_seconds);
    startStopwatch();

    state.inFlight = true;
    state.latestRequestSeq += 1;
    const reqSeq = state.latestRequestSeq;
    const sentQid = payload.question_id;
    const controller = new AbortController();
    state.abortController = controller;

    $("btn-run-ai").disabled = true;
    $("btn-run-ai").textContent = "Đang suy luận…";
    $("btn-stop-inference").disabled = false;
    $("meta-latency").textContent = "Đang suy luận…";
    setPill($("run-status-pill"), "Đang chạy PC-TAARAG…", "pill-running");
    setMascotState("thinking", "Đang truy xuất & suy luận…");

    const t0 = performance.now();
    try {
      const resp = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-PC-TAARAG-Profile-Id": getActivePipelineProfile(),
          "X-PC-TAARAG-Cancel-On-Disconnect": "1",
        },
        body: JSON.stringify(payload),
        signal: controller.signal,
        cache: "no-store",
      });

      const traceId = resp.headers.get("X-PC-TAARAG-Trace-Id") || "";
      const runId = resp.headers.get("X-PC-TAARAG-Run-Id") || "";
      const rawText = await resp.text();
      let body = null;
      try {
        body = JSON.parse(rawText);
      } catch (_parseErr) {
        body = null;
      }

      if (reqSeq !== state.latestRequestSeq) return;

      if (!resp.ok) {
        stopStopwatch();
        showBanner("result-error-box", (body && body.error) || "Backend trả lỗi HTTP " + resp.status + ".");
        setPill($("run-status-pill"), "Lỗi HTTP " + resp.status, "pill-danger");
        resetResultPanelOnFailure("Lượt chạy không thành công. Kiểm tra thông báo lỗi ở trên.");
        setMascotState("cautious", "Lỗi HTTP " + resp.status + ", kiểm tra lại!");
        return;
      }

      if (!body || typeof body !== "object" || body.question_id !== sentQid) {
        stopStopwatch();
        showBanner("result-error-box", "Phản hồi /predict không hợp lệ hoặc lệch phiên.");
        setPill($("run-status-pill"), "Lỗi phản hồi", "pill-danger");
        resetResultPanelOnFailure("Không đọc được phản hồi hợp lệ từ backend.");
        setMascotState("cautious", "Lỗi phản hồi, kiểm tra lại!");
        return;
      }

      const parsedLabels = normalizeAnswerLabels(body.answer);
      if (parsedLabels.length === 0) {
        stopStopwatch();
        showBanner("result-error-box", "Phản hồi /predict thiếu hoặc sai định dạng nhãn đáp án.");
        setPill($("run-status-pill"), "Thiếu nhãn", "pill-danger");
        resetResultPanelOnFailure("Phản hồi không chứa nhãn đáp án hợp lệ.");
        setMascotState("cautious", "Thiếu nhãn đáp án, soát lại!");
        return;
      }

      const clientElapsedMs = performance.now() - t0;

      let trace = null;
      try {
        const qs = new URLSearchParams({ question_id: sentQid });
        if (traceId) qs.set("trace_id", traceId);
        if (runId) qs.set("run_id", runId);
        const traceRes = await fetch("/api/demo/trace?" + qs.toString(), {
          signal: controller.signal,
          cache: "no-store",
        });
        if (traceRes.ok) {
          const traceBody = await traceRes.json();
          if (traceBody && traceBody.found && traceBody.trace) trace = traceBody.trace;
        }
      } catch (_traceErr) {
        trace = null;
      }

      if (reqSeq !== state.latestRequestSeq) return;

      setPill(
        $("run-status-pill"),
        trace && trace.fallback_used ? "Hoàn tất (Fallback)" : "Hoàn tất",
        trace && trace.fallback_used ? "pill-warn" : "pill-ok"
      );
      renderPredictionResult(payload, body, trace, clientElapsedMs);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (reqSeq !== state.latestRequestSeq) return;
      stopStopwatch();
      showBanner(
        "result-error-box",
        "Lỗi kết nối tới /predict: " + (err && err.message ? err.message : String(err))
      );
      setPill($("run-status-pill"), "Lỗi kết nối", "pill-danger");
      resetResultPanelOnFailure("Mất kết nối tới backend khi đang suy luận.");
      setMascotState("cautious", "Lỗi kết nối backend!");
    } finally {
      if (reqSeq === state.latestRequestSeq) resetInferenceControls();
    }
  }

  // ---------------- Event Wiring ----------------
  function bindEvents() {
    $("choice-mode-sc").addEventListener("click", function () {
      setChoiceQType("single_choice");
    });
    $("choice-mode-mc").addEventListener("click", function () {
      setChoiceQType("multi_choice");
    });
    $("choice-mode-tf").addEventListener("click", function () {
      setChoiceQType("true_false");
    });
    $("choice-add-opt").addEventListener("click", addOption);
    $("choice-rem-opt").addEventListener("click", removeOption);
    $("btn-run-ai").addEventListener("click", runInference);
    $("btn-clear-form").addEventListener("click", clearQuestionForm);
    $("btn-stop-inference").addEventListener("click", cancelInFlight);
    $("choice-question").addEventListener("input", updateNegationWarning);

    // Quick-Paste box: auto-split on paste or edit
    const qp = $("quick-paste-input");
    if (qp) {
      qp.addEventListener("paste", function () {
        setTimeout(function () {
          applyQuickPaste(qp.value);
        }, 10);
      });
      qp.addEventListener("change", function () {
        if (qp.value.trim()) applyQuickPaste(qp.value);
      });
    }

    // Figure Zoom Modal controls
    $("fig-zoom-in").addEventListener("click", function () {
      state.figureZoomPct = Math.min(300, state.figureZoomPct + 25);
      applyFigureZoom();
    });
    $("fig-zoom-out").addEventListener("click", function () {
      state.figureZoomPct = Math.max(75, state.figureZoomPct - 25);
      applyFigureZoom();
    });
    $("fig-zoom-reset").addEventListener("click", function () {
      state.figureZoomPct = 100;
      applyFigureZoom();
    });
    $("fig-modal-close").addEventListener("click", closeFigureModal);
    $("figure-modal").addEventListener("click", function (ev) {
      if (ev.target === $("figure-modal")) closeFigureModal();
    });

    // Judge Audit Modal controls
    $("btn-open-audit").addEventListener("click", openAuditModal);
    $("audit-modal-close").addEventListener("click", closeAuditModal);
    $("audit-modal").addEventListener("click", function (ev) {
      if (ev.target === $("audit-modal")) closeAuditModal();
    });

    // Mascot Visibility Toggle (persisted in localStorage)
    const mascotToggleBtn = $("btn-toggle-mascot");
    if (mascotToggleBtn) {
      mascotToggleBtn.addEventListener("click", toggleMascotVisibility);
    }

    // Global Combat Hotkeys
    document.addEventListener("keydown", function (ev) {
      if ($("ocr-crop").open) return;
      if (ev.key === "Escape") {
        if (!$("figure-modal").classList.contains("hidden")) {
          ev.preventDefault();
          closeFigureModal();
          return;
        }
        if (!$("audit-modal").classList.contains("hidden")) {
          ev.preventDefault();
          closeAuditModal();
          return;
        }
        return;
      }
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        ev.preventDefault();
        runInference();
        return;
      }
      if (ev.altKey && ev.key === "1") {
        ev.preventDefault();
        setChoiceQType("single_choice");
      } else if (ev.altKey && ev.key === "2") {
        ev.preventDefault();
        setChoiceQType("multi_choice");
      } else if (ev.altKey && ev.key === "3") {
        ev.preventDefault();
        setChoiceQType("true_false");
      }
    });
  }

  window.__PC_TAARAG_DEMO__ = {
    parsePastedMcq: parsePastedMcq,
    applyOcrText: applyOcrText,
    setMascotState: setMascotState,
    toggleMascotVisibility: toggleMascotVisibility,
    getStateSummary: function () {
      return {
        activeTab: "choice",
        teamName: state.teamName,
        activeProfileId: getActivePipelineProfile(),
        inFlight: state.inFlight,
        status: state.status,
        currentResult: state.currentResult,
        mascotVisible: state.mascotVisible,
        mascotState: state.mascotState,
        mascotBubble: state.mascotBubble,
      };
    },
  };

  document.addEventListener("DOMContentLoaded", function () {
    applyFixedTeamName();
    initMascot();
    clearQuestionForm();
    bindEvents();
    checkBackendStatus();
  });
})();

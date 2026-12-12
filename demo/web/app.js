/* PC-TAARAG Localhost Demo Client — Pure Vanilla JS (Zero CDN, Zero eval, Safe DOM textContent) */
(function () {
  "use strict";

  const LABELS = ["A", "B", "C", "D"];
  const FIXED_TEAM_NAME = "Hallucination";
  const DEFAULT_PIPELINE_PROFILE = "adaptive_fast_path_off";
  const DEFAULT_TIME_BUDGET_S = 120;

  const state = {
    teamName: FIXED_TEAM_NAME,
    choiceQType: "single_choice",
    customQidCounter: 0,
    options: [],
    status: null,
    inFlight: false,
    abortController: null,
    latestRequestSeq: 0,
    currentResult: null,
    previousResult: null,
  };

  function $(id) {
    return document.getElementById(id);
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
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
    if (nameNode) {
      nameNode.textContent = FIXED_TEAM_NAME;
    }
    $("result-heading").textContent = "Kết quả " + FIXED_TEAM_NAME;
  }

  // ---------------- Status & Health ----------------
  async function checkBackendStatus() {
    try {
      const healthRes = await fetch("/health", { cache: "no-store" });
      if (!healthRes.ok) {
        throw new Error("HTTP /health trả mã " + healthRes.status);
      }
      const statusRes = await fetch("/api/demo/status", { cache: "no-store" });
      if (!statusRes.ok) {
        throw new Error("HTTP /api/demo/status trả mã " + statusRes.status);
      }
      const data = await statusRes.json();
      state.status = data;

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
      el(
        "div",
        "",
        "Đang chạy suy luận PC-TAARAG (ngân sách tối đa " + String(budgetS) + "s)…"
      )
    );
    $("meta-fallback").textContent = "Đang chạy…";
    $("meta-rationale").textContent = "Đang suy luận…";
    $("meta-run-route").textContent = "Đang suy luận…";
    const toolsBox = $("tools-container");
    clearNode(toolsBox);
    toolsBox.appendChild(el("p", "empty-note", "Đang chờ kết quả thực thi công cụ…"));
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
    const toolsBox = $("tools-container");
    clearNode(toolsBox);
    toolsBox.appendChild(
      el("p", "empty-note", "Chưa ghi nhận công cụ nghiệp vụ nào được gọi cho lượt này.")
    );
    const citsBox = $("citations-container");
    clearNode(citsBox);
    citsBox.appendChild(
      el("p", "empty-note", "Chưa ghi nhận trích dẫn bằng chứng cho lượt này.")
    );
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
    const line1 = el(
      "div",
      "",
      "Lượt trước (" +
        qTypeLabel +
        cfgPart +
        ") → Dự đoán: " +
        prev.displayAnswer +
        " · Thời gian thực: " +
        prev.latencyText
    );
    const line2 = el(
      "div",
      "trace-item-sub",
      "Căn cứ tham chiếu: " + (prev.rationale || "Chưa ghi nhận")
    );
    content.appendChild(line1);
    content.appendChild(line2);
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
    resetInferenceControls();
    setPill($("run-status-pill"), "Đã dừng", "pill-warn");
    resetResultPanelOnFailure("Đã dừng lượt suy luận. Bạn có thể chạy lại hoặc nhập câu hỏi mới.");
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

      const badge = el("span", "opt-label-badge", opt.label);

      const input = document.createElement("input");
      input.type = "text";
      input.className = "input";
      input.value = opt.text;
      input.placeholder = "Nội dung phương án " + opt.label + "…";
      input.setAttribute("aria-label", "Nội dung phương án " + opt.label);
      input.addEventListener("input", function () {
        opts[idx].text = input.value;
      });

      row.appendChild(badge);
      row.appendChild(input);
      container.appendChild(row);
    });
  }

  function setChoiceQType(qType) {
    state.choiceQType = qType;
    $("choice-mode-sc").classList.toggle("active", qType === "single_choice");
    $("choice-mode-mc").classList.toggle("active", qType === "multi_choice");
    $("choice-mode-sc").setAttribute("aria-pressed", String(qType === "single_choice"));
    $("choice-mode-mc").setAttribute("aria-pressed", String(qType === "multi_choice"));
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

  function clearQuestionForm() {
    if (state.inFlight) {
      archiveCurrentResult();
      cancelInFlight();
      setPill($("run-status-pill"), "Chưa chạy", "pill-neutral");
    }
    showBanner("form-error-box", "");
    clearPredictedHighlights();
    $("choice-question").value = "";
    state.options = LABELS.map(function (label) {
      return { label: label, text: "" };
    });
    renderOptionsEditor();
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
          error:
            "Phương án " +
            opt.label +
            " đang để trống. Vui lòng nhập đủ nội dung hoặc bớt phương án.",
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
      return {
        error: "Phát hiện nội dung phương án bị trùng lặp. Vui lòng nhập các phương án phân biệt.",
      };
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

  // ---------------- Render Predicted Answer, Tool Trace & Reference Evidence ----------------
  function highlightPredictedOptions(labels) {
    clearPredictedHighlights();
    const set = new Set(labels);
    const container = $("choice-options-list");
    container.querySelectorAll(".option-row").forEach(function (row) {
      row.classList.toggle("option-predicted", set.has(row.dataset.label));
    });
  }

  function renderToolsList(trace) {
    const box = $("tools-container");
    clearNode(box);
    if (!trace) {
      box.appendChild(el("p", "empty-note", "Chưa ghi nhận trace của lượt chạy này."));
      return;
    }
    const tools = Array.isArray(trace.tools) ? trace.tools : [];
    if (tools.length === 0) {
      box.appendChild(
        el("p", "empty-note", "Chưa ghi nhận công cụ nghiệp vụ nào được gọi trong lượt này.")
      );
      return;
    }
    tools.forEach(function (t) {
      const card = el("div", "trace-item");
      const head = el("div", "trace-item-head");
      head.appendChild(
        el("span", "", (t.tool_id ? "[" + t.tool_id + "] " : "") + (t.tool_name || "tool"))
      );
      const stPill = el(
        "span",
        "pill " + (t.status === "ok" ? "pill-ok" : "pill-danger"),
        (t.status || "unknown") +
          (t.latency_ms !== null && t.latency_ms !== undefined ? " · " + t.latency_ms + " ms" : "")
      );
      head.appendChild(stPill);
      card.appendChild(head);

      if (t.expression) {
        card.appendChild(el("div", "trace-item-body", "Đầu vào / Biểu thức: " + t.expression));
      }
      if (t.result !== null && t.result !== undefined && t.result !== "") {
        card.appendChild(
          el(
            "div",
            "trace-item-body",
            "Kết quả công cụ thật: " + t.result + (t.unit ? " " + t.unit : "")
          )
        );
      }
      if (t.summary) {
        card.appendChild(el("div", "trace-item-sub", t.summary));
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
      head.appendChild(
        el(
          "span",
          "",
          (c.source_title || "Chưa ghi nhận") + " · Trang: " + (c.page_range || "Chưa ghi nhận")
        )
      );

      const badges = el("div", "trace-item-badges");
      if (c.cited) {
        badges.appendChild(el("span", "pill pill-ok", "Đã trích dẫn"));
      }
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
        subParts.push("Liên kết phương án: " + c.linked_options.join(", "));
      }
      card.appendChild(el("div", "trace-item-sub", subParts.join(" · ") || "Chưa ghi nhận"));

      const excerptText = c.excerpt || c.snippet || c.content;
      if (excerptText) {
        card.appendChild(el("p", "evidence-excerpt", excerptText));
      }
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
      if (prof.experiment_id === "E04") {
        parts.push("One-Shot E04 (0 tool)");
      } else {
        parts.push(prof.experiment_id + " Agentic ReAct");
      }
    }

    const mc = trace.mc_decomposition;
    if (mc && mc.mode && mc.mode !== "off") {
      if (mc.evaluated && mc.changed) {
        const finalStr = Array.isArray(mc.final_labels) ? mc.final_labels.join(",") : "";
        parts.push("MC " + mc.mode + " → " + finalStr);
      } else if (mc.timed_out) {
        parts.push("MC " + mc.mode + " (timeout, giữ baseline)");
      } else if (mc.backend_error) {
        parts.push("MC " + mc.mode + " (lỗi, giữ baseline)");
      } else if (mc.evaluated) {
        parts.push("MC " + mc.mode + " (giữ baseline)");
      } else if (mc.skip_reason) {
        parts.push("MC " + mc.mode + " (bỏ qua: " + mc.skip_reason + ")");
      } else if (mc.decision_reason) {
        parts.push("MC " + mc.mode + " (" + mc.decision_reason + ")");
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
      heroDetails.appendChild(
        el("div", "", "Quy ước hiển thị qua BTCIOAdapter: A = Đúng, B = Sai.")
      );
    } else {
      heroVal.textContent = labels.length ? labels.join(", ") : String(predictBody.answer);
      const list = el("ul", "answer-choice-list");
      labels.forEach(function (lbl) {
        const text = payload.options[lbl] || "(không có nội dung)";
        list.appendChild(el("li", "", lbl + ". " + text));
      });
      heroDetails.appendChild(list);
      if (payload.question_type === "multi_choice") {
        const rawFmt = Array.isArray(predictBody.answer)
          ? "list " + JSON.stringify(predictBody.answer)
          : 'chuỗi "' + String(predictBody.answer) + '"';
        heroDetails.appendChild(
          el("div", "trace-item-sub", "Định dạng trả về từ adapter: " + rawFmt)
        );
      }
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

    renderToolsList(trace);
    renderCitationsList(trace);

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
    // The shared GPU endpoint has a tighter deadline than the local demo.
    payload.time_budget_seconds = Math.min(
      payload.time_budget_seconds, state.status?.max_time_budget_s ?? 60
    );

    archiveCurrentResult();
    resetResultPanelForRun(payload.time_budget_seconds);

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

    const t0 = performance.now();
    try {
      const resp = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-PC-TAARAG-Profile-Id": DEFAULT_PIPELINE_PROFILE,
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

      if (reqSeq !== state.latestRequestSeq) {
        return;
      }

      if (!resp.ok) {
        const msg = (body && body.error) || "Backend trả lỗi HTTP " + resp.status + ".";
        showBanner("result-error-box", msg);
        setPill($("run-status-pill"), "Lỗi HTTP " + resp.status, "pill-danger");
        resetResultPanelOnFailure("Lượt chạy không thành công. Kiểm tra thông báo lỗi ở trên.");
        return;
      }

      if (!body || typeof body !== "object") {
        showBanner("result-error-box", "Phản hồi /predict không phải JSON hợp lệ.");
        setPill($("run-status-pill"), "Lỗi phản hồi", "pill-danger");
        resetResultPanelOnFailure("Không đọc được phản hồi JSON từ backend.");
        return;
      }
      if (body.question_id !== sentQid) {
        showBanner("result-error-box", "Phản hồi từ backend không khớp với lượt suy luận hiện tại.");
        setPill($("run-status-pill"), "Lệch phiên", "pill-danger");
        resetResultPanelOnFailure("Phản hồi không khớp phiên hiện tại — vui lòng chạy lại.");
        return;
      }
      const parsedLabels = normalizeAnswerLabels(body.answer);
      if (parsedLabels.length === 0) {
        showBanner("result-error-box", "Phản hồi /predict thiếu hoặc sai định dạng nhãn đáp án.");
        setPill($("run-status-pill"), "Thiếu nhãn", "pill-danger");
        resetResultPanelOnFailure("Phản hồi không chứa nhãn đáp án hợp lệ.");
        return;
      }

      const clientElapsedMs = performance.now() - t0;

      // Read-only trace fetch (NEVER re-runs inference pipeline)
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
          if (traceBody && traceBody.found && traceBody.trace) {
            trace = traceBody.trace;
          }
        }
      } catch (_traceErr) {
        trace = null;
      }

      if (reqSeq !== state.latestRequestSeq) {
        return;
      }

      setPill(
        $("run-status-pill"),
        trace && trace.fallback_used ? "Hoàn tất (Fallback)" : "Hoàn tất",
        trace && trace.fallback_used ? "pill-warn" : "pill-ok"
      );
      renderPredictionResult(payload, body, trace, clientElapsedMs);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (reqSeq !== state.latestRequestSeq) {
        return;
      }
      showBanner(
        "result-error-box",
        "Lỗi kết nối tới /predict: " + (err && err.message ? err.message : String(err))
      );
      setPill($("run-status-pill"), "Lỗi kết nối", "pill-danger");
      resetResultPanelOnFailure("Mất kết nối tới backend khi đang suy luận.");
    } finally {
      if (reqSeq === state.latestRequestSeq) {
        resetInferenceControls();
      }
    }
  }

  // ---------------- Event Wiring ----------------
  function bindEvents() {
    // Mode segmented buttons
    $("choice-mode-sc").addEventListener("click", function () {
      setChoiceQType("single_choice");
    });
    $("choice-mode-mc").addEventListener("click", function () {
      setChoiceQType("multi_choice");
    });
    // Add/Remove options
    $("choice-add-opt").addEventListener("click", function () {
      addOption();
    });
    $("choice-rem-opt").addEventListener("click", function () {
      removeOption();
    });
    // Main action buttons
    $("btn-run-ai").addEventListener("click", runInference);
    $("btn-clear-form").addEventListener("click", clearQuestionForm);
    $("btn-stop-inference").addEventListener("click", cancelInFlight);

    // Keyboard shortcut Ctrl+Enter
    document.addEventListener("keydown", function (ev) {
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        ev.preventDefault();
        runInference();
      }
    });
  }

  // Expose minimal read-only state hook for automated browser checks (no secrets/eval)
  window.__PC_TAARAG_DEMO__ = {
    getStateSummary: function () {
      return {
        activeTab: "choice",
        teamName: state.teamName,
        activeProfileId: DEFAULT_PIPELINE_PROFILE,
        inFlight: state.inFlight,
        status: state.status,
        currentResult: state.currentResult,
      };
    },
  };

  document.addEventListener("DOMContentLoaded", function () {
    applyFixedTeamName();
    clearQuestionForm();
    bindEvents();
    checkBackendStatus();
  });
})();

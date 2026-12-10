(() => {
  "use strict";

  const PIPELINE_STAGES = [
    { key: "intake", label: "Intake" },
    { key: "framing", label: "Framing" },
    { key: "ideation", label: "Ideation" },
    { key: "feasibility", label: "Feasibility" },
    { key: "cloud_design", label: "Design" },
    { key: "cost_review", label: "Cost" },
    { key: "review_board", label: "Review Board" },
    { key: "external_review", label: "Sign-Off" },
    { key: "planning", label: "Planning" },
    { key: "composer", label: "Composer" },
  ];

  const appState = {
    assistantId: "csa",
    threadId: null,
    runId: null,
    abortController: null,
    streaming: false,
    threads: [],
    threadValues: {},
    interrupt: null,
    stageStatuses: {},
    traceLog: [],
    artifacts: [],
    packagePath: null,
  };

  const el = {
    healthStrip: document.getElementById("health-strip"),
    modelMeta: document.getElementById("model-meta"),
    workspace: document.getElementById("workspace"),
    leftSidebar: document.getElementById("left-sidebar"),
    toggleLeftBtn: document.getElementById("toggle-left-btn"),
    toggleInspectorBtn: document.getElementById("toggle-inspector-btn"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    refreshThreadsBtn: document.getElementById("refresh-threads-btn"),
    threadSearchInput: document.getElementById("thread-search-input"),
    threadList: document.getElementById("thread-list"),
    pipelineStages: document.getElementById("pipeline-stages"),
    pipelineDetail: document.getElementById("pipeline-detail"),
    chatScroll: document.getElementById("chat-scroll"),
    welcomeState: document.getElementById("welcome-state"),
    messages: document.getElementById("messages"),
    streamBanner: document.getElementById("stream-banner"),
    streamTitle: document.getElementById("stream-title"),
    streamSub: document.getElementById("stream-sub"),
    stopRunBtn: document.getElementById("stop-run-btn"),
    interruptPanel: document.getElementById("interrupt-panel"),
    composerForm: document.getElementById("composer-form"),
    promptInput: document.getElementById("prompt-input"),
    sendBtn: document.getElementById("send-btn"),
    cloudSelect: document.getElementById("cloud-select"),
    externalReviewToggle: document.getElementById("external-review-toggle"),
    activeThreadTag: document.getElementById("active-thread-tag"),
    metricCloud: document.getElementById("metric-cloud"),
    metricStatus: document.getElementById("metric-status"),
    metricCost: document.getElementById("metric-cost"),
    metricDecisions: document.getElementById("metric-decisions"),
    tabDecisions: document.getElementById("tab-decisions"),
    tabCosts: document.getElementById("tab-costs"),
    tabPackage: document.getElementById("tab-package"),
    tabActivity: document.getElementById("tab-activity"),
    openProfileBtn: document.getElementById("open-profile-btn"),
    profileModal: document.getElementById("profile-modal"),
    closeProfileBtn: document.getElementById("close-profile-btn"),
    cancelProfileBtn: document.getElementById("cancel-profile-btn"),
    profileForm: document.getElementById("profile-form"),
    profileSaveStatus: document.getElementById("profile-save-status"),
    previewModal: document.getElementById("preview-modal"),
    previewTitle: document.getElementById("preview-title"),
    previewDownloadLink: document.getElementById("preview-download-link"),
    closePreviewBtn: document.getElementById("close-preview-btn"),
    previewBody: document.getElementById("preview-body"),
  };

  function escapeHtml(raw) {
    return String(raw ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeHref(url) {
    const trimmed = String(url ?? "").trim();
    if (/^https?:\/\//i.test(trimmed) || trimmed.startsWith("/")) {
      return escapeHtml(trimmed);
    }
    return "#";
  }

  function artifactFileUrl(relName) {
    if (!appState.packagePath) return "#";
    return `/api/artifacts/file?package_path=${encodeURIComponent(appState.packagePath)}&name=${encodeURIComponent(relName)}`;
  }

  function renderInlineMarkdown(text) {
    let html = escapeHtml(text);
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    html = html.replace(
      /!\[([^\]]*)\]\(([^)\s]+)\)(?:\{[^}]*\})?/g,
      (_, alt, src) => {
        const resolved = /^https?:\/\//i.test(src) || src.startsWith("/") ? safeHref(src) : artifactFileUrl(src);
        return resolved === "#"
          ? `<em>[Diagram: ${alt}]</em>`
          : `<div style="margin:12px 0;"><img src="${resolved}" alt="${alt}" style="max-width:100%;border-radius:8px;border:1px solid var(--border);background:#fff;padding:6px;" /></div>`;
      }
    );
    html = html.replace(
      /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, label, href) => `<a href="${safeHref(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`
    );
    return html;
  }

  // Cells split on unescaped pipes only; the package escapes pipes inside cell values as \|.
  function splitTableRow(row) {
    return row
      .trim()
      .replace(/^\|/, "")
      .replace(/(?<!\\)\|$/, "")
      .split(/(?<!\\)\|/)
      .map((cell) => cell.trim().replace(/\\\|/g, "|"));
  }

  function renderMarkdown(source) {
    const raw = String(source ?? "");
    if (!raw.trim()) return "";

    const codeBlocks = [];
    const tokenized = raw.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(code)}</code></pre>`);
      return `\n@@CODEBLOCK_${idx}@@\n`;
    });

    const lines = tokenized.split("\n");
    const out = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      const blockMatch = /^@@CODEBLOCK_(\d+)@@$/.exec(trimmed);
      if (blockMatch) {
        out.push(codeBlocks[Number(blockMatch[1])]);
        i += 1;
        continue;
      }

      if (!trimmed) {
        i += 1;
        continue;
      }

      const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (heading) {
        const level = heading[1].length;
        out.push(`<h${level}>${renderInlineMarkdown(heading[2])}</h${level}>`);
        i += 1;
        continue;
      }

      if (trimmed.includes("|") && i + 1 < lines.length && /^\|?[\s:-]+\|/.test(lines[i + 1].trim())) {
        const splitRow = (r) => splitTableRow(r).map((c) => renderInlineMarkdown(c));
        const headers = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|")) {
          rows.push(splitRow(lines[i]));
          i += 1;
        }
        out.push(
          `<table><thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>` +
            `<tbody>${rows.map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`
        );
        continue;
      }

      if (/^[-*]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^[-*]\s+/, ""))}</li>`);
          i += 1;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\d+\.\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
          i += 1;
        }
        out.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^#{1,4}\s/.test(lines[i].trim()) &&
        !/^[-*]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !/^@@CODEBLOCK_\d+@@$/.test(lines[i].trim())
      ) {
        para.push(renderInlineMarkdown(lines[i].trim()));
        i += 1;
      }
      out.push(`<p>${para.join("<br />")}</p>`);
    }

    return out.join("\n");
  }

  function messageText(msg) {
    if (!msg) return "";
    if (typeof msg.content === "string") return msg.content;
    if (Array.isArray(msg.content)) {
      return msg.content
        .map((part) => (typeof part === "string" ? part : part?.text || ""))
        .filter(Boolean)
        .join("\n");
    }
    return String(msg.content ?? "");
  }

  function formatUsd(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    return `$${num.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  }

  function expectedMonthlyCost(cost) {
    if (!cost) return null;
    const totals = cost.discounted_monthly_usd || cost.list_price_monthly_usd;
    if (!totals || typeof totals !== "object") return null;
    if (typeof totals.expected === "number") return totals.expected;
    const first = Object.values(totals).find((v) => typeof v === "number");
    return typeof first === "number" ? first : null;
  }

  function extractInterrupt(statePayload) {
    if (!statePayload || typeof statePayload !== "object") return null;
    const valuesInt = statePayload.__interrupt__;
    if (Array.isArray(valuesInt) && valuesInt.length > 0) {
      return valuesInt[0].value ?? valuesInt[0];
    }
    const tasks = statePayload.tasks;
    if (Array.isArray(tasks)) {
      for (const t of tasks) {
        if (Array.isArray(t.interrupts) && t.interrupts.length > 0) {
          return t.interrupts[0].value ?? t.interrupts[0];
        }
      }
    }
    return null;
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      ...options,
      headers: { "content-type": "application/json", ...(options.headers || {}) },
    });
    if (!resp.ok) {
      let detail = await resp.text();
      try {
        const parsed = JSON.parse(detail);
        detail = parsed.error || parsed.detail || detail;
      } catch (_) {}
      throw new Error(`${resp.status}: ${detail}`);
    }
    if (resp.status === 204) return null;
    return resp.json();
  }

  async function refreshHealth() {
    try {
      const h = await apiJson("/api/health");
      const map = {
        langgraph: h.langgraph?.ok,
        postgres: h.postgres?.ok,
        ollama: h.ollama?.ok,
        graphviz: h.graphviz?.ok,
      };
      for (const pill of el.healthStrip.querySelectorAll(".health-pill")) {
        const key = pill.dataset.service;
        pill.classList.toggle("ok", Boolean(map[key]));
        pill.classList.toggle("warn", !map[key]);
      }
      el.modelMeta.textContent = `org:${h.org_id} · ${h.models?.reasoning || "unset"}`;
    } catch (err) {
      el.modelMeta.textContent = "Server offline";
    }
  }

  async function resolveAssistant() {
    try {
      const list = await apiJson("/api/lg/assistants/search", {
        method: "POST",
        body: JSON.stringify({ graph_id: "csa", limit: 1 }),
      });
      if (Array.isArray(list) && list.length > 0) {
        appState.assistantId = list[0].assistant_id || "csa";
      }
    } catch (_) {
      appState.assistantId = "csa";
    }
  }

  async function loadThreads() {
    try {
      const list = await apiJson("/api/lg/threads/search", {
        method: "POST",
        body: JSON.stringify({ limit: 50, sort_by: "updated_at", sort_order: "desc" }),
      });
      appState.threads = Array.isArray(list) ? list : [];
      renderThreadList();
    } catch (err) {
      el.threadList.innerHTML = `<div class="empty-muted">Unable to load threads: ${escapeHtml(err.message)}</div>`;
    }
  }

  function threadPreviewTitle(t) {
    const v = t.values || {};
    if (v.requirement) return String(v.requirement).slice(0, 72);
    const msgs = Array.isArray(v.messages) ? v.messages : [];
    const firstHuman = msgs.find((m) => m.type === "human" || m.role === "user");
    if (firstHuman) return messageText(firstHuman).slice(0, 72);
    return `Thread ${String(t.thread_id || "").slice(0, 8)}`;
  }

  function renderThreadList() {
    const q = el.threadSearchInput.value.trim().toLowerCase();
    const filtered = appState.threads.filter((t) => {
      if (!q) return true;
      return threadPreviewTitle(t).toLowerCase().includes(q) || String(t.thread_id).includes(q);
    });
    if (filtered.length === 0) {
      el.threadList.innerHTML = `<div class="empty-muted">${q ? "No matching threads." : "No saved runs yet."}</div>`;
      return;
    }
    el.threadList.innerHTML = filtered
      .map((t) => {
        const v = t.values || {};
        const cloud = v.cloud || "gcp";
        const status = t.status === "interrupted" ? "paused" : v.status || t.status || "idle";
        const ver = v.version?.version ? `v${v.version.version}` : "";
        const active = t.thread_id === appState.threadId ? "active" : "";
        return `
          <div class="thread-item ${active}" data-thread-id="${escapeHtml(t.thread_id)}">
            <div class="thread-title">${escapeHtml(threadPreviewTitle(t))}</div>
            <div class="thread-meta">
              <span class="badge badge-${escapeHtml(cloud)}">${escapeHtml(cloud)}</span>
              <span class="badge badge-${escapeHtml(status)}">${escapeHtml(status)}</span>
              ${ver ? `<span>${escapeHtml(ver)}</span>` : ""}
            </div>
            <button class="thread-delete" title="Delete thread" data-delete-thread="${escapeHtml(t.thread_id)}">&times;</button>
          </div>
        `;
      })
      .join("");
  }

  function renderPipeline() {
    el.pipelineStages.innerHTML = PIPELINE_STAGES.map((s) => {
      const st = appState.stageStatuses[s.key] || "";
      return `<span class="stage-pill ${escapeHtml(st)}">${escapeHtml(s.label)}</span>`;
    }).join("");
  }

  function renderMessages() {
    const msgs = Array.isArray(appState.threadValues.messages) ? appState.threadValues.messages : [];
    const hasConversation = msgs.length > 0 || appState.streaming || Boolean(appState.interrupt);
    el.welcomeState.classList.toggle("hidden", hasConversation);
    el.messages.classList.toggle("hidden", msgs.length === 0);

    if (msgs.length === 0) {
      el.messages.innerHTML = "";
      return;
    }

    el.messages.innerHTML = msgs
      .map((m) => {
        const kind = m.type === "human" || m.role === "user" ? "human" : "ai";
        const who = kind === "human" ? "You" : "CSA Architect";
        const text = messageText(m);
        const body = kind === "human" ? `<p>${escapeHtml(text).replace(/\n/g, "<br />")}</p>` : renderMarkdown(text);
        return `
          <article class="msg msg-${kind}">
            <div class="msg-header"><span>${who}</span></div>
            <div class="msg-body">${body}</div>
          </article>
        `;
      })
      .join("");
    scrollChatToBottom();
  }

  function scrollChatToBottom() {
    requestAnimationFrame(() => {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    });
  }

  function setStreaming(active, label = "Running architect agents...", sub = "Working...") {
    appState.streaming = active;
    el.streamBanner.classList.toggle("hidden", !active);
    el.streamTitle.textContent = label;
    el.streamSub.textContent = sub;
    el.sendBtn.disabled = active;
  }

  function renderInterrupt() {
    const intr = appState.interrupt;
    if (!intr) {
      el.interruptPanel.classList.add("hidden");
      el.interruptPanel.innerHTML = "";
      return;
    }

    el.interruptPanel.classList.remove("hidden");
    const kind = intr.type || "human_input";
    const errHtml = intr.error ? `<div class="interrupt-error">${escapeHtml(intr.error)}</div>` : "";
    let bodyHtml = "";

    if (kind === "missing_facts") {
      const qs = Array.isArray(intr.questions) ? intr.questions : [];
      bodyHtml = `
        <div class="interrupt-box">
          <strong>Missing critical details needed before design:</strong>
          <ul>${qs.map((q) => `<li>${escapeHtml(q)}</li>`).join("")}</ul>
        </div>
        <label>Your clarifications:
          <textarea id="hitl-answer" rows="3" placeholder="Answer each missing detail above..."></textarea>
        </label>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-primary" id="hitl-submit-facts">Submit Clarifications</button>
        </div>
      `;
    } else if (kind === "decomposition_proposal") {
      const projects = Array.isArray(intr.projects) ? intr.projects : [];
      const ifaces = Array.isArray(intr.interfaces) ? intr.interfaces : [];
      bodyHtml = `
        <div class="interrupt-box">
          <div><strong>Rationale:</strong> ${escapeHtml(intr.rationale || "Multi-project decomposition suggested.")}</div>
          <div style="margin-top:8px;"><strong>Proposed Projects (${projects.length}):</strong></div>
          <ul>${projects.map((p) => `<li><code>${escapeHtml(p.project_id || p.title || "")}</code> — ${escapeHtml(p.title || p.scope || JSON.stringify(p))}</li>`).join("")}</ul>
          ${ifaces.length ? `<div><strong>Interfaces:</strong> ${escapeHtml(JSON.stringify(ifaces))}</div>` : ""}
        </div>
        <details style="margin-bottom:8px;">
          <summary class="text-btn">Edit projects JSON manually</summary>
          <textarea id="hitl-decomp-json" rows="4">${escapeHtml(JSON.stringify(projects, null, 2))}</textarea>
        </details>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-success" id="hitl-decomp-approve">Approve Split</button>
          <button type="button" class="btn btn-ghost" id="hitl-decomp-edit">Apply Edited Projects</button>
          <button type="button" class="btn btn-warn" id="hitl-decomp-reject">Keep Single Project</button>
        </div>
      `;
    } else if (kind === "compliance_conflict") {
      const viols = Array.isArray(intr.violations) ? intr.violations : [];
      bodyHtml = `
        <div class="interrupt-box">
          <strong>Compliance Conflict (${escapeHtml(intr.origin || "gate")}):</strong>
          <ul>${viols.map((v) => `<li>${escapeHtml(typeof v === "string" ? v : v.rule ? `${v.rule}: ${v.reason || v.text || ""}` : JSON.stringify(v))}</li>`).join("")}</ul>
        </div>
        <label>Option A — Revise Requirement:
          <textarea id="hitl-comp-req" rows="2" placeholder="Updated requirement text removing the violation..."></textarea>
        </label>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-primary btn-sm" id="hitl-comp-change">Revise Requirement</button>
        </div>
        <div class="interrupt-box" style="margin-top:10px;">
          <strong>Option B — Grant Exception Approval:</strong>
          <input type="text" id="hitl-comp-rules" placeholder="Rule ID(s), comma-separated" value="${escapeHtml(viols.map((v) => v.rule || "").filter(Boolean).join(", "))}" />
          <input type="text" id="hitl-comp-approver" placeholder="Approver name/role (e.g. CISO)" />
          <input type="text" id="hitl-comp-reason" placeholder="Business justification" />
          <div class="interrupt-actions">
            <button type="button" class="btn btn-success btn-sm" id="hitl-comp-approve">Approve Exception</button>
            <button type="button" class="btn btn-danger btn-sm" id="hitl-comp-stop">Stop Run</button>
          </div>
        </div>
      `;
    } else if (kind === "budget_infeasible") {
      bodyHtml = `
        <div class="interrupt-box">
          <div><strong>Budget Gap:</strong> Expected monthly <strong>${formatUsd(intr.expected_monthly_usd)}</strong> exceeds budget <strong>${formatUsd(intr.budget_monthly_usd)}</strong> by <strong>${formatUsd(intr.gap_usd)}</strong>.</div>
          ${intr.cheapest_option ? `<div style="margin-top:4px;">Cheapest viable option noted: ${escapeHtml(JSON.stringify(intr.cheapest_option))}</div>` : ""}
        </div>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-warn btn-sm" id="hitl-budget-accept">Accept Overrun (${formatUsd(intr.gap_usd)})</button>
        </div>
        <div style="display:grid;grid-template-columns:1fr auto;gap:8px;margin-top:8px;align-items:end;">
          <input type="number" id="hitl-budget-new" min="1" step="any" placeholder="New monthly budget USD" />
          <button type="button" class="btn btn-primary btn-sm" id="hitl-budget-set">Raise Budget</button>
        </div>
        <div style="display:grid;grid-template-columns:1fr auto;gap:8px;margin-top:8px;align-items:end;">
          <input type="text" id="hitl-budget-scope" placeholder="Describe scope reduction..." />
          <button type="button" class="btn btn-ghost btn-sm" id="hitl-budget-reduce">Reduce Scope</button>
        </div>
      `;
    } else if (kind === "requirement_placement") {
      const conflicts = Array.isArray(intr.conflicts) ? intr.conflicts : [];
      const related = Array.isArray(intr.related) ? intr.related : [];
      bodyHtml = `
        <div class="interrupt-box">
          <div><strong>Requirement:</strong> ${escapeHtml(intr.requirement || "")}</div>
          <div><strong>Proposed Placement:</strong> <code>${escapeHtml(intr.placement || "")}</code> ${intr.target_project_id ? `→ <code>${escapeHtml(intr.target_project_id)}</code>` : ""}</div>
          ${intr.rationale ? `<div style="margin-top:4px;">${escapeHtml(intr.rationale)}</div>` : ""}
          ${related.length ? `<div style="margin-top:6px;"><strong>Related (${related.length}):</strong> ${related.map((r) => escapeHtml(r.requirement_id || r.text || "")).join(", ")}</div>` : ""}
          ${conflicts.length ? `<div style="margin-top:6px;color:var(--amber);"><strong>Conflicts:</strong><ul>${conflicts.map((c) => `<li><code>${escapeHtml(c.requirement_id)}</code>: ${escapeHtml(c.reason || "")}</li>`).join("")}</ul></div>` : ""}
        </div>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-success btn-sm" id="hitl-place-accept">Accept Placement</button>
          ${intr.placement && intr.placement !== "new_project" ? `<button type="button" class="btn btn-primary btn-sm" id="hitl-place-new">Design as New Project</button>` : ""}
          <button type="button" class="btn btn-danger btn-sm" id="hitl-place-reject">Reject</button>
        </div>
      `;
    } else if (kind === "review_gate") {
      bodyHtml = `
        <div class="interrupt-box">
          Paused at configured review gate after stage <code>${escapeHtml(intr.stage || "")}</code>. Inspect decisions in the right panel, then continue.
        </div>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-primary" id="hitl-gate-continue">Continue Pipeline</button>
        </div>
      `;
    } else if (kind === "external_stakeholder_review") {
      const open = Array.isArray(intr.open) ? intr.open : [];
      const rebuttals = Array.isArray(intr.rebuttals) ? intr.rebuttals : [];
      const rebById = Object.fromEntries(rebuttals.map((r) => [r.objection_id, r]));
      bodyHtml = `
        <div class="interrupt-box">
          <div><strong>${escapeHtml(intr.title || "Stakeholder Review")}</strong></div>
          <pre style="white-space:pre-wrap;margin:8px 0 0;font-size:12px;">${escapeHtml(intr.summary || "")}</pre>
        </div>
        ${open.length ? `
          <div class="interrupt-box">
            <strong>Open Stakeholder Objections (${open.length}):</strong>
            ${open.map((o) => {
              const reb = rebById[o.id];
              return `
                <label style="display:flex;gap:8px;align-items:flex-start;margin-top:6px;">
                  <input type="checkbox" class="hitl-ext-check" value="${escapeHtml(o.id)}" checked style="width:auto;margin-top:3px;" />
                  <div>
                    <code>${escapeHtml(o.id)}</code> ${o.record_id ? `(${escapeHtml(o.record_id)})` : ""}: ${escapeHtml(o.text)}
                    ${reb ? `<div style="color:var(--accent);font-size:11.5px;margin-top:2px;">Arbiter rebuttal: ${escapeHtml(reb.text || reb.rationale || JSON.stringify(reb))}</div>` : ""}
                  </div>
                </label>
              `;
            }).join("")}
            <div class="interrupt-actions">
              <button type="button" class="btn btn-success btn-sm" id="hitl-ext-accept-reb">Accept Selected Rebuttals</button>
              <button type="button" class="btn btn-warn btn-sm" id="hitl-ext-reject-reb">Reject Selected Rebuttals</button>
              <button type="button" class="btn btn-ghost btn-sm" id="hitl-ext-dismiss">Dismiss Selected</button>
            </div>
          </div>
        ` : ""}
        <div class="interrupt-box">
          <strong>Raise New Objection (optional):</strong>
          <div style="display:grid;grid-template-columns:160px 1fr;gap:8px;">
            <input type="text" id="hitl-ext-target" placeholder="Record ID or target" />
            <input type="text" id="hitl-ext-text" placeholder="Objection details..." />
          </div>
          <div class="interrupt-actions">
            <button type="button" class="btn btn-warn btn-sm" id="hitl-ext-object">Submit Objection</button>
            <button type="button" class="btn btn-success" id="hitl-ext-approve">Approve &amp; Sign Off Design</button>
          </div>
        </div>
      `;
    }

    el.interruptPanel.innerHTML = `
      <div class="interrupt-header">
        <div class="interrupt-title">Human Decision Required · <span>${escapeHtml(kind)}</span></div>
      </div>
      ${errHtml}
      ${bodyHtml}
      <details class="interrupt-raw">
        <summary class="text-btn">Raw interrupt JSON / custom resume</summary>
        <pre style="font-size:11px;overflow:auto;max-height:140px;">${escapeHtml(JSON.stringify(intr, null, 2))}</pre>
        <textarea id="hitl-raw-json" rows="2" placeholder='{"decision": "..."}'></textarea>
        <div class="interrupt-actions">
          <button type="button" class="btn btn-ghost btn-sm" id="hitl-raw-send">Send Raw JSON</button>
        </div>
      </details>
    `;

    wireInterruptHandlers();
    scrollChatToBottom();
  }

  function wireInterruptHandlers() {
    const on = (id, fn) => {
      const node = document.getElementById(id);
      if (node) node.addEventListener("click", fn);
    };
    const val = (id) => (document.getElementById(id)?.value ?? "").trim();

    on("hitl-submit-facts", () => resumeInterrupt({ answer: val("hitl-answer") }));
    on("hitl-decomp-approve", () => resumeInterrupt({ decision: "approve" }));
    on("hitl-decomp-reject", () => resumeInterrupt({ decision: "reject" }));
    on("hitl-decomp-edit", () => {
      try {
        const projects = JSON.parse(val("hitl-decomp-json"));
        resumeInterrupt({ decision: "edit", projects });
      } catch (e) {
        alert(`Invalid JSON: ${e.message}`);
      }
    });
    on("hitl-comp-change", () => resumeInterrupt({ decision: "change_requirement", requirement: val("hitl-comp-req") }));
    on("hitl-comp-approve", () =>
      resumeInterrupt({
        decision: "approved_exception",
        rules: val("hitl-comp-rules").split(",").map((s) => s.trim()).filter(Boolean),
        approver: val("hitl-comp-approver"),
        reason: val("hitl-comp-reason"),
      })
    );
    on("hitl-comp-stop", () => resumeInterrupt({ decision: "stop" }));
    on("hitl-budget-accept", () => resumeInterrupt({ action: "accept_overrun", owner: "requester" }));
    on("hitl-budget-set", () => resumeInterrupt({ action: "new_budget", monthly_usd: Number(val("hitl-budget-new")) }));
    on("hitl-budget-reduce", () => resumeInterrupt({ action: "reduce_scope", text: val("hitl-budget-scope") }));
    on("hitl-place-accept", () => resumeInterrupt({ decision: "accept" }));
    on("hitl-place-new", () => resumeInterrupt({ decision: "edit", placement: "new_project" }));
    on("hitl-place-reject", () => resumeInterrupt({ decision: "reject" }));
    on("hitl-gate-continue", () => resumeInterrupt({ decision: "continue" }));

    const checkedIds = () =>
      Array.from(document.querySelectorAll(".hitl-ext-check:checked")).map((c) => c.value);
    on("hitl-ext-accept-reb", () => resumeInterrupt({ decision: "accept_rebuttal", ids: checkedIds() }));
    on("hitl-ext-reject-reb", () => resumeInterrupt({ decision: "reject_rebuttal", ids: checkedIds() }));
    on("hitl-ext-dismiss", () => resumeInterrupt({ decision: "dismiss", ids: checkedIds() }));
    on("hitl-ext-approve", () => resumeInterrupt({ decision: "approve" }));
    on("hitl-ext-object", () =>
      resumeInterrupt({
        decision: "object",
        items: [{ target: val("hitl-ext-target") || "design", record_id: val("hitl-ext-target") || null, text: val("hitl-ext-text") }],
      })
    );
    on("hitl-raw-send", () => {
      try {
        resumeInterrupt(JSON.parse(val("hitl-raw-json")));
      } catch (e) {
        alert(`Invalid JSON: ${e.message}`);
      }
    });
  }

  function allRecords(values) {
    const recs = [];
    if (values.approach_record) recs.push(values.approach_record);
    if (Array.isArray(values.feasibility_records)) recs.push(...values.feasibility_records);
    if (Array.isArray(values.design?.records)) recs.push(...values.design.records);
    return recs;
  }

  function renderInspector() {
    const v = appState.threadValues || {};
    const cloud = v.design?.cloud || v.cloud || "—";
    const status = appState.interrupt ? "paused" : v.status || "—";
    const cost = expectedMonthlyCost(v.cost);
    const records = allRecords(v);

    el.metricCloud.textContent = String(cloud).toUpperCase();
    el.metricStatus.textContent = String(status);
    el.metricCost.textContent = cost === null ? "—" : formatUsd(cost);
    el.metricDecisions.textContent = String(records.length);

    if (records.length === 0) {
      if (v.brief) {
        const b = v.brief;
        const missing = Array.isArray(b.missing_critical) ? b.missing_critical : [];
        el.tabDecisions.innerHTML = `
          <div class="adr-card">
            <div class="adr-head">
              <span class="adr-id">FRAMED BRIEF</span>
              <span class="badge badge-${escapeHtml(cloud)}">${escapeHtml(cloud)}</span>
            </div>
            <div class="adr-chosen">${escapeHtml(b.goal || v.requirement || "")}</div>
            ${missing.length ? `<div class="adr-rationale"><strong>Open clarifications (${missing.length}):</strong><ul>${missing.map((q) => `<li>${escapeHtml(q)}</li>`).join("")}</ul></div>` : ""}
          </div>
        `;
      } else {
        el.tabDecisions.innerHTML = `<div class="empty-muted">No architecture decisions yet.</div>`;
      }
    } else {
      el.tabDecisions.innerHTML = records
        .map((r) => {
          const ev = Array.isArray(r.evidence) ? r.evidence : [];
          const layer = r.layer || r.stage || "decision";
          const st = r.review_status || "pending";
          return `
            <div class="adr-card">
              <div class="adr-head">
                <span class="adr-id">${escapeHtml(r.id)} · ${escapeHtml(layer)}</span>
                <span class="badge badge-${escapeHtml(st)}">${escapeHtml(st)}</span>
              </div>
              <div class="adr-chosen">${escapeHtml(r.chosen || "(not needed)")}</div>
              ${r.rationale ? `<div class="adr-rationale">${escapeHtml(r.rationale)}</div>` : ""}
              ${ev.length ? `
                <div class="adr-links">
                  ${ev.slice(0, 4).map((e) => {
                    const url = e.source_url || "";
                    return url && url !== "UNVERIFIED"
                      ? `<a href="${safeHref(url)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(e.claim || "")}">${escapeHtml(e.kind || "ref")} · ${escapeHtml(e.tier || "source")}</a>`
                      : `<span class="badge badge-warn">UNVERIFIED ${escapeHtml(e.kind || "")}</span>`;
                  }).join("")}
                </div>
              ` : ""}
              <div style="margin-top:6px;">
                <button class="text-btn challenge-btn" data-challenge-id="${escapeHtml(r.id)}" data-challenge-chosen="${escapeHtml(r.chosen || "")}">Challenge in chat →</button>
              </div>
            </div>
          `;
        })
        .join("");
    }

    renderCostsAndRisks(v);
    renderTrace(v);
  }

  function renderCostsAndRisks(v) {
    const blocks = [];
    if (v.cost) {
      const tiers = v.cost.discounted_monthly_usd || v.cost.list_price_monthly_usd || {};
      const rows = Object.entries(tiers)
        .map(([k, val]) => `<div>${escapeHtml(k)}: <strong>${formatUsd(val)}</strong>/mo</div>`)
        .join("");
      blocks.push(`<div class="risk-card"><strong>Cost Estimate</strong><div style="margin-top:6px;">${rows || "See composer output."}</div></div>`);
    }
    const risks = Array.isArray(v.accepted_risks) ? v.accepted_risks : [];
    if (risks.length) {
      blocks.push(
        risks
          .map(
            (r) => `
          <div class="risk-card">
            <div class="adr-head">
              <strong>${escapeHtml(r.source || "risk")}</strong>
              ${r.blocking ? `<span class="badge badge-blocking">Blocking</span>` : `<span class="badge">Accepted</span>`}
            </div>
            <div>${escapeHtml(r.text)}</div>
          </div>`
          )
          .join("")
      );
    }
    const objections = Array.isArray(v.objections) ? v.objections : [];
    if (objections.length) {
      blocks.push(
        `<div class="risk-card"><strong>Review Board Objections (${objections.length})</strong><ul>${objections
          .slice(0, 8)
          .map((o) => `<li><code>${escapeHtml(o.raised_by || o.id)}</code>: ${escapeHtml(o.text)}</li>`)
          .join("")}</ul></div>`
      );
    }
    el.tabCosts.innerHTML = blocks.length ? blocks.join("") : `<div class="empty-muted">No cost estimate or risk register yet.</div>`;
  }

  function hydrateStageHistory(v) {
    if (!v || typeof v !== "object") return {};
    const statuses = {};
    if (v.requirement) statuses.intake = "done";
    if (v.brief || (Array.isArray(v.requirements) && v.requirements.length)) statuses.framing = "done";
    if (v.approach_record || (Array.isArray(v.approaches) && v.approaches.length)) statuses.ideation = "done";
    if (v.complexity || (Array.isArray(v.feasibility_records) && v.feasibility_records.length)) {
      statuses.feasibility = "done";
    }
    if (v.design) statuses.cloud_design = "done";
    if (v.cost || (Array.isArray(v.pillar_review) && v.pillar_review.length)) statuses.cost_review = "done";
    if (v.board_settled || (Array.isArray(v.objections) && v.objections.length)) statuses.review_board = "done";
    if (Array.isArray(v.signoffs) && v.signoffs.length) statuses.external_review = "done";
    if (v.plan) statuses.planning = "done";
    if (v.version || v.package_path) statuses.composer = "done";
    if (v.error) {
      const m = String(v.error).match(/^([a-z_]+):/);
      if (m) statuses[m[1]] = "error";
    }
    return statuses;
  }

  function renderTrace(v) {
    const notes = Array.isArray(v.stage_notes) ? v.stage_notes : [];
    const live = appState.traceLog.length
      ? appState.traceLog
      : Object.entries(appState.stageStatuses).map(([stage, status]) => ({
          stage,
          status,
          detail: status === "error" && v.error ? String(v.error) : "recorded in thread state",
        }));
    const items = [
      ...live.map((t) => `<div class="trace-row"><code>${escapeHtml(t.stage)}</code> [${escapeHtml(t.status)}] ${escapeHtml(t.detail || "")}</div>`),
      ...notes.map((n) => `<div class="trace-row">${escapeHtml(n)}</div>`),
    ];
    el.tabActivity.innerHTML = items.length ? items.join("") : `<div class="empty-muted">Live stage execution events appear here.</div>`;
  }

  async function loadArtifacts(packagePath) {
    // A newer call (another session, or a new package) supersedes this one's response.
    const request = (appState.artifactsRequest = (appState.artifactsRequest || 0) + 1);
    appState.packagePath = packagePath || null;
    if (!packagePath) {
      appState.artifacts = [];
      el.tabPackage.innerHTML = `<div class="empty-muted">Generated deliverables (<code>design.md</code>, diagrams, <code>.docx</code>) appear once Composer completes.</div>`;
      return;
    }
    try {
      const data = await apiJson(`/api/artifacts/list?package_path=${encodeURIComponent(packagePath)}`);
      if (request !== appState.artifactsRequest) return;
      appState.packagePath = data.package_path || packagePath;
      appState.artifacts = data.files || [];
      if (appState.artifacts.length === 0) {
        el.tabPackage.innerHTML = `<div class="empty-muted">Package folder is empty.</div>`;
        return;
      }
      el.tabPackage.innerHTML = appState.artifacts
        .map((f) => {
          const url = `/api/artifacts/file?package_path=${encodeURIComponent(data.package_path)}&name=${encodeURIComponent(f.name)}`;
          const dlUrl = `${url}&download=1`;
          const kb = (f.size_bytes / 1024).toFixed(1);
          const thumb =
            f.kind === "diagram"
              ? `<div class="diagram-thumb" data-preview-url="${escapeHtml(url)}" data-preview-name="${escapeHtml(f.name)}" data-preview-kind="image"><img src="${escapeHtml(url)}" alt="${escapeHtml(f.name)}" loading="lazy" /></div>`
              : "";
          const canPreview = f.kind !== "export";
          return `
            <div class="artifact-row" style="flex-direction:column;align-items:stretch;">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                <div class="artifact-info">
                  <div class="artifact-name">${escapeHtml(f.name)}</div>
                  <div class="artifact-meta">${kb} KB · ${escapeHtml(f.kind)}</div>
                </div>
                <div class="artifact-actions">
                  ${canPreview ? `<button class="btn btn-ghost btn-sm preview-btn" data-preview-url="${escapeHtml(url)}" data-preview-name="${escapeHtml(f.name)}" data-preview-kind="${escapeHtml(f.kind)}">View</button>` : ""}
                  <a class="btn btn-ghost btn-sm" href="${escapeHtml(dlUrl)}" download>Download</a>
                </div>
              </div>
              ${thumb}
            </div>
          `;
        })
        .join("");
    } catch (err) {
      if (request !== appState.artifactsRequest) return;
      el.tabPackage.innerHTML = `<div class="empty-muted">${escapeHtml(err.message)}</div>`;
    }
  }

  async function openThread(threadId, { preserveTrace = false } = {}) {
    const previousMessages = preserveTrace ? (appState.threadValues.messages || []) : [];
    appState.threadId = threadId;
    if (!preserveTrace) {
      appState.stageStatuses = {};
      appState.traceLog = [];
      appState.lastError = null;
    }
    el.activeThreadTag.textContent = `thread:${threadId.slice(0, 8)}`;
    renderThreadList();
    renderPipeline();
    el.leftSidebar.classList.remove("open");

    try {
      const state = await apiJson(`/api/lg/threads/${encodeURIComponent(threadId)}/state`);
      const nextValues = state.values || {};
      if (preserveTrace && (!Array.isArray(nextValues.messages) || nextValues.messages.length === 0) && previousMessages.length > 0) {
        nextValues.messages = previousMessages;
      }
      appState.threadValues = nextValues;
      appState.interrupt = extractInterrupt(state);
      if (Object.keys(appState.stageStatuses).length === 0) {
        appState.stageStatuses = hydrateStageHistory(nextValues);
      }
      renderPipeline();
      el.pipelineDetail.textContent = appState.lastError
        ? `Error: ${appState.lastError}`
        : appState.interrupt
          ? `Paused waiting for input: ${appState.interrupt.type || "decision"}`
          : appState.threadValues.status
            ? `Design v${appState.threadValues.version?.version || "?"} (${appState.threadValues.status})`
            : "Loaded session state.";
      renderMessages();
      renderInterrupt();
      renderInspector();
      await loadArtifacts(appState.threadValues.package_path);
    } catch (err) {
      const msg = `Failed to load thread state: ${err.message}`;
      appState.lastError = appState.lastError || msg;
      appState.traceLog.push({ stage: "server", status: "error", detail: msg });
      if (previousMessages.length > 0 || appState.lastError) {
        const msgs = [...previousMessages];
        if (!msgs.some((m) => messageText(m).includes(appState.lastError))) {
          msgs.push({ type: "ai", content: `**Server error:**\n\`\`\`\n${appState.lastError}\n\`\`\`` });
        }
        appState.threadValues = { ...appState.threadValues, messages: msgs };
        renderMessages();
      }
      el.pipelineDetail.textContent = appState.lastError;
      renderTrace(appState.threadValues);
    }
  }

  function startNewSession() {
    if (appState.abortController) appState.abortController.abort();
    appState.threadId = null;
    appState.runId = null;
    appState.threadValues = {};
    appState.interrupt = null;
    appState.stageStatuses = {};
    appState.traceLog = [];
    appState.lastError = null;
    setStreaming(false);
    el.activeThreadTag.textContent = "New session";
    el.pipelineDetail.textContent = "Ready — describe a system requirement to begin.";
    renderThreadList();
    renderPipeline();
    renderMessages();
    renderInterrupt();
    renderInspector();
    loadArtifacts(null);
    el.promptInput.focus();
  }

  async function streamRun(threadId, payload) {
    appState.abortController = new AbortController();
    appState.lastError = null;
    setStreaming(true, "Running CTSR pipeline...", "Streaming LangGraph workflow events");
    el.interruptPanel.classList.add("hidden");

    try {
      const resp = await fetch(`/api/lg/threads/${encodeURIComponent(threadId)}/runs/stream`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
        signal: appState.abortController.signal,
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";
        for (const chunk of events) {
          handleSseChunk(chunk);
        }
      }
      if (buffer.trim()) handleSseChunk(buffer);
    } catch (err) {
      if (err.name !== "AbortError") {
        appState.lastError = err.message;
        appState.traceLog.push({ stage: "stream", status: "error", detail: err.message });
        el.pipelineDetail.textContent = `Run error: ${err.message}`;
        const msgs = Array.isArray(appState.threadValues.messages) ? [...appState.threadValues.messages] : [];
        msgs.push({ type: "ai", content: `**Run failed:** ${err.message}` });
        appState.threadValues = { ...appState.threadValues, messages: msgs };
        renderMessages();
        renderTrace(appState.threadValues);
      }
    } finally {
      appState.abortController = null;
      appState.runId = null;
      setStreaming(false);
      await openThread(threadId, { preserveTrace: true });
      await loadThreads();
    }
  }

  function handleSseChunk(chunk) {
    let eventName = "message";
    const dataLines = [];
    for (const line of chunk.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    let parsed;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch (_) {
      return;
    }

    if (eventName === "metadata" && parsed.run_id) {
      appState.runId = parsed.run_id;
    } else if (eventName === "custom" && parsed && parsed.type === "activity") {
      const role = parsed.role || "agent";
      const detail = `${role}: ${parsed.detail || "working..."}`;
      appState.traceLog.push({ stage: role, status: parsed.status || "activity", detail: parsed.detail || "" });
      if (appState.traceLog.length > 120) appState.traceLog = appState.traceLog.slice(-120);
      el.pipelineDetail.textContent = detail;
      el.streamSub.textContent = detail;
      renderTrace(appState.threadValues);
    } else if (eventName === "custom" && parsed && parsed.stage) {
      for (const k of Object.keys(appState.stageStatuses)) {
        if (appState.stageStatuses[k] === "active") appState.stageStatuses[k] = "done";
      }
      appState.stageStatuses[parsed.stage] =
        parsed.status === "error" ? "error" : parsed.status === "done" ? "done" : "active";
      appState.traceLog.push(parsed);
      const detail = parsed.detail ? `${parsed.stage}: ${parsed.detail}` : `Stage: ${parsed.stage}`;
      el.pipelineDetail.textContent = detail;
      el.streamSub.textContent = detail;
      renderPipeline();
      renderTrace(appState.threadValues);
    } else if (eventName === "updates" && parsed && typeof parsed === "object") {
      for (const [node, update] of Object.entries(parsed)) {
        if (node === "__interrupt__") {
          const intrList = Array.isArray(update) ? update : [];
          if (intrList.length > 0) {
            appState.interrupt = intrList[0].value ?? intrList[0];
            appState.traceLog.push({
              stage: "interrupt",
              status: "paused",
              detail: appState.interrupt.type || "human decision needed",
            });
          }
          continue;
        }
        const stageKey = node.startsWith("review_gate_") ? node.replace("review_gate_", "") : node;
        appState.stageStatuses[stageKey] = "done";
        const notes = Array.isArray(update?.stage_notes) ? update.stage_notes.join("; ") : "";
        const recCount = Array.isArray(update?.design?.records) ? ` (${update.design.records.length} decisions)` : "";
        const detail = notes || `completed${recCount}`;
        appState.traceLog.push({ stage: node, status: "done", detail });
        el.streamSub.textContent = `${node}: ${detail}`;
        el.pipelineDetail.textContent = `${node}: ${detail}`;
      }
      renderPipeline();
      renderTrace(appState.threadValues);
    } else if (eventName === "values" && parsed && typeof parsed === "object") {
      appState.threadValues = parsed;
      const intr = extractInterrupt(parsed);
      if (intr) appState.interrupt = intr;
      renderMessages();
      renderInspector();
    } else if (eventName === "error") {
      const msg = parsed?.message || parsed?.error || JSON.stringify(parsed);
      appState.lastError = msg;
      appState.traceLog.push({ stage: "error", status: "error", detail: msg });
      el.pipelineDetail.textContent = `Stream error: ${msg}`;
      const msgs = Array.isArray(appState.threadValues.messages) ? [...appState.threadValues.messages] : [];
      msgs.push({ type: "ai", content: `**Workflow error:**\n\`\`\`\n${msg}\n\`\`\`` });
      appState.threadValues = { ...appState.threadValues, messages: msgs };
      renderMessages();
      renderTrace(appState.threadValues);
    }
  }

  async function submitMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || appState.streaming) return;
    el.promptInput.value = "";

    let isNewThread = false;
    if (!appState.threadId) {
      const created = await apiJson("/api/lg/threads", { method: "POST", body: "{}" });
      appState.threadId = created.thread_id;
      appState.stageStatuses = {};
      appState.traceLog = [];
      isNewThread = true;
      el.activeThreadTag.textContent = `thread:${appState.threadId.slice(0, 8)}`;
    }

    const prevMsgs = Array.isArray(appState.threadValues.messages) ? appState.threadValues.messages : [];
    appState.threadValues = {
      ...appState.threadValues,
      messages: [...prevMsgs, { type: "human", content: trimmed }],
    };
    renderMessages();

    const input = { messages: [{ role: "user", content: trimmed }] };
    if (isNewThread) {
      input.external_review = Boolean(el.externalReviewToggle.checked);
      if (el.cloudSelect.value) input.cloud = el.cloudSelect.value;
    }

    await streamRun(appState.threadId, {
      assistant_id: appState.assistantId,
      input,
      stream_mode: ["values", "updates", "custom"],
    });
  }

  async function resumeInterrupt(resumeValue) {
    if (!appState.threadId || appState.streaming) return;
    await streamRun(appState.threadId, {
      assistant_id: appState.assistantId,
      command: { resume: resumeValue },
      stream_mode: ["values", "updates", "custom"],
    });
  }

  async function openProfileModal() {
    el.profileSaveStatus.textContent = "";
    el.profileModal.classList.remove("hidden");
    try {
      const data = await apiJson("/api/profile");
      const p = data.profile || {};
      const join = (arr) => (Array.isArray(arr) ? arr.join(", ") : "");
      document.getElementById("prof-regions").value = join(p.approved_regions);
      document.getElementById("prof-compliance").value = join(p.compliance);
      document.getElementById("prof-preferred").value = join(p.preferred_services);
      document.getElementById("prof-banned").value = join(p.banned_services);
      document.getElementById("prof-licenses").value = join(p.banned_licenses);
      document.getElementById("prof-budget-monthly").value = p.budget_monthly_usd ?? "";
      document.getElementById("prof-budget-onetime").value = p.budget_one_time_usd ?? "";
      document.getElementById("prof-idp").value = p.identity_provider ?? "";
      document.getElementById("prof-stakeholder").value = p.external_stakeholder_title ?? "Client stakeholder";
      document.getElementById("prof-tagging").value = join(p.tagging_rules);
    } catch (err) {
      el.profileSaveStatus.textContent = `Load failed: ${err.message}`;
    }
  }

  async function saveProfile(event) {
    event.preventDefault();
    const splitList = (id) =>
      document.getElementById(id).value.split(",").map((s) => s.trim()).filter(Boolean);
    const numOrNull = (id) => {
      const v = document.getElementById(id).value.trim();
      return v ? Number(v) : null;
    };
    const payload = {
      approved_regions: splitList("prof-regions"),
      compliance: splitList("prof-compliance"),
      preferred_services: splitList("prof-preferred"),
      banned_services: splitList("prof-banned"),
      banned_licenses: splitList("prof-licenses"),
      budget_monthly_usd: numOrNull("prof-budget-monthly"),
      budget_one_time_usd: numOrNull("prof-budget-onetime"),
      identity_provider: document.getElementById("prof-idp").value.trim() || null,
      external_stakeholder_title: document.getElementById("prof-stakeholder").value.trim() || "Client stakeholder",
      tagging_rules: splitList("prof-tagging"),
    };
    try {
      await apiJson("/api/profile", { method: "PUT", body: JSON.stringify(payload) });
      el.profileSaveStatus.textContent = "Guardrails saved for upcoming runs.";
      setTimeout(() => el.profileModal.classList.add("hidden"), 600);
    } catch (err) {
      el.profileSaveStatus.textContent = `Error: ${err.message}`;
    }
  }

  async function openArtifactPreview(url, name, kind) {
    el.previewTitle.textContent = name;
    el.previewDownloadLink.href = `${url}&download=1`;
    el.previewModal.classList.remove("hidden");

    if (kind === "image" || kind === "diagram") {
      el.previewBody.innerHTML = `<div style="text-align:center;"><img src="${escapeHtml(url)}" alt="${escapeHtml(name)}" /></div>`;
      return;
    }
    if (name.endsWith(".html")) {
      el.previewBody.innerHTML = `<iframe src="${escapeHtml(url)}" sandbox="allow-same-origin"></iframe>`;
      return;
    }
    el.previewBody.innerHTML = `<div class="empty-muted">Loading artifact...</div>`;
    const resp = await fetch(url);
    const text = await resp.text();
    if (name.endsWith(".md")) {
      el.previewBody.innerHTML = `<div class="msg-body">${renderMarkdown(text)}</div>`;
    } else if (name.endsWith(".mmd") || name.endsWith(".drawio")) {
      const siblingStem = name.endsWith(".mmd") ? name.slice(0, -4) : "diagrams/overview";
      const match = appState.artifacts.find(
        (a) => a.name === `${siblingStem}.svg` || a.name === `${siblingStem}.png`
      );
      const renderedPreview = match
        ? `<div style="text-align:center;margin-bottom:14px;"><img src="${escapeHtml(artifactFileUrl(match.name))}" alt="${escapeHtml(match.name)}" style="max-width:100%;border-radius:8px;border:1px solid var(--border);background:#fff;padding:6px;" /></div>`
        : "";
      const note = name.endsWith(".drawio")
        ? `<p style="font-size:12px;color:var(--text-muted);margin-bottom:8px;">Multi-page draw.io XML — download and open in diagrams.net / VS Code Draw.io extension.</p>`
        : `<p style="font-size:12px;color:var(--text-muted);margin-bottom:8px;">Mermaid source (<code>${escapeHtml(name)}</code>).</p>`;
      el.previewBody.innerHTML = `${renderedPreview}${note}<pre style="white-space:pre-wrap;font-size:12px;">${escapeHtml(text)}</pre>`;
    } else {
      el.previewBody.innerHTML = `<pre style="white-space:pre-wrap;font-size:12px;">${escapeHtml(text)}</pre>`;
    }
  }

  function wireEvents() {
    el.toggleLeftBtn.addEventListener("click", () => el.leftSidebar.classList.toggle("open"));
    el.toggleInspectorBtn.addEventListener("click", () => el.workspace.classList.toggle("inspector-hidden"));
    el.themeToggleBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      document.documentElement.dataset.theme = next;
      localStorage.setItem("csa-theme", next);
    });
    const savedTheme = localStorage.getItem("csa-theme");
    if (savedTheme) document.documentElement.dataset.theme = savedTheme;

    el.newChatBtn.addEventListener("click", startNewSession);
    el.refreshThreadsBtn.addEventListener("click", loadThreads);
    el.threadSearchInput.addEventListener("input", renderThreadList);

    el.threadList.addEventListener("click", async (e) => {
      const del = e.target.closest("[data-delete-thread]");
      if (del) {
        e.stopPropagation();
        const tid = del.dataset.deleteThread;
        await apiJson(`/api/lg/threads/${encodeURIComponent(tid)}`, { method: "DELETE" });
        if (appState.threadId === tid) startNewSession();
        await loadThreads();
        return;
      }
      const item = e.target.closest("[data-thread-id]");
      if (item) await openThread(item.dataset.threadId);
    });

    document.getElementById("starter-grid").addEventListener("click", (e) => {
      const card = e.target.closest("[data-prompt]");
      if (!card) return;
      el.promptInput.value = card.dataset.prompt;
      el.promptInput.focus();
    });

    el.composerForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitMessage(el.promptInput.value);
    });

    el.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitMessage(el.promptInput.value);
      }
    });

    el.stopRunBtn.addEventListener("click", async () => {
      if (appState.threadId && appState.runId) {
        fetch(`/api/lg/threads/${encodeURIComponent(appState.threadId)}/runs/${encodeURIComponent(appState.runId)}/cancel`, {
          method: "POST",
        }).catch(() => {});
      }
      if (appState.abortController) appState.abortController.abort();
    });

    document.querySelector(".inspector-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".tab-btn");
      if (!btn) return;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
    });

    el.tabDecisions.addEventListener("click", (e) => {
      const btn = e.target.closest(".challenge-btn");
      if (!btn) return;
      el.promptInput.value = `Challenge decision ${btn.dataset.challengeId} (${btn.dataset.challengeChosen}): `;
      el.promptInput.focus();
    });

    el.tabPackage.addEventListener("click", (e) => {
      const trigger = e.target.closest("[data-preview-url]");
      if (!trigger) return;
      openArtifactPreview(trigger.dataset.previewUrl, trigger.dataset.previewName, trigger.dataset.previewKind);
    });

    el.openProfileBtn.addEventListener("click", openProfileModal);
    el.closeProfileBtn.addEventListener("click", () => el.profileModal.classList.add("hidden"));
    el.cancelProfileBtn.addEventListener("click", () => el.profileModal.classList.add("hidden"));
    el.profileForm.addEventListener("submit", saveProfile);
    el.closePreviewBtn.addEventListener("click", () => el.previewModal.classList.add("hidden"));
  }

  async function init() {
    renderPipeline();
    wireEvents();
    await Promise.all([refreshHealth(), resolveAssistant(), loadThreads()]);
    setInterval(refreshHealth, 20000);
  }

  init();
})();

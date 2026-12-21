// Category Intelligence Assistant - the chat page and its "Show your work" panel.
// Plain JavaScript, no build step (week5-plan D1). Talks to /chat, /ready through
// CloudFront. /chat is a POST behind an OAC, so the body's SHA-256 travels in
// x-amz-content-sha256 (week5-plan §0.2). The stream is read from fetch, since
// EventSource cannot POST.
"use strict";

const THREAD_KEY = "ci-thread-id";
const $ = (id) => document.getElementById(id);
const messages = $("messages");
const form = $("ask");
const input = $("question");
const sendButton = $("send");
const status = $("status");
const traceBody = $("trace-body");
let busy = false;

// ---- thread id, kept per tab ----------------------------------------------

function newId() {
  return (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));
}
let memoryThread = null;
function threadId() {
  try {
    let id = sessionStorage.getItem(THREAD_KEY);
    if (!id) { id = newId(); sessionStorage.setItem(THREAD_KEY, id); }
    return id;
  } catch (_) {
    memoryThread = memoryThread || newId();
    return memoryThread;
  }
}
function resetThread() {
  memoryThread = null;
  try { sessionStorage.removeItem(THREAD_KEY); } catch (_) { /* storage blocked */ }
}

// ---- rendering --------------------------------------------------------------

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function inline(text) {
  // Text is escaped first; only bold and the [n] markers become markup.
  return escapeHtml(text)
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(\d{1,2})\]/g, '<a href="#" class="cite" data-n="$1" title="10-K passage $1">[$1]</a>');
}

// Tables: figures are set right in a monospace face. In a column of changes
// (its header says "Change", "Δ", "Diff" or "YoY"; not "vs", which may head a
// level) each figure gets a mark for its direction: an open circle going down,
// a filled circle going up, a dash at zero. A figure without a sign counts as
// up there, but only when the cell is a bare figure: a cell with words ("down
// 4.1%", "4.1% lower") gets no mark, since a missing mark is fine and a wrong
// one is not. Columns of levels get no mark, even when a value is negative.
// The sign stays in the text, which is what a screen reader reads. A table of
// four columns or more turns into one card per row on a phone, each value
// under its column's name.
// A minus may come as "-", "−" or a dash ("– 4.1 %"), before or after "$".
const NUMBER = /^[−–—+-]?\s?[$€£]?[−–—+-]?\s?\d[\d,]*(\.\d+)?\s?(%|pp|pts?|x|[KMB]|bn)?$/i;
const CHANGE_HEAD = /\b(changes?|diff(erence)?|yoy)\b|Δ/i;
const SIGN = /^([+−–—-])?\s?[$€£]?([+−–—-])?\s?\d/;
const ICONS = {
  up: '<path d="M8 12V4M4.5 7.5 8 4l3.5 3.5"/>',
  down: '<path d="M8 4v8M4.5 8.5 8 12l3.5-3.5"/>',
  flat: '<path d="M4.5 8h7"/>',
};
function changeMark(text) {
  const t = text.trim();
  if (!NUMBER.test(t)) return "";
  const sign = (([, a, b]) => a || b || "")(SIGN.exec(t));
  const way = !/[1-9]/.test(t) ? "flat" : sign === "" || sign === "+" ? "up" : "down";
  return `<span class="chg ${way}" aria-hidden="true"><svg viewBox="0 0 16 16">${ICONS[way]}</svg></span>`;
}
function tableHtml(lines, start) {
  const split = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const head = split(lines[start]);
  const rows = [];
  for (let i = start + 2; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i += 1) rows.push(split(lines[i]));
  const plain = (c) => c.replace(/\*\*/g, "").trim();
  const numeric = head.map((_, k) => rows.length > 0 && rows.every((r) => !r[k] || NUMBER.test(plain(r[k]))));
  const changes = head.map((h, k) => k > 0 && CHANGE_HEAD.test(plain(h)));
  const attr = (h) => escapeHtml(plain(h)).replace(/"/g, "&quot;");
  let html = `<table class="${head.length >= 4 ? "wide" : ""}"><thead><tr>`;
  html += head.map((h, k) => `<th${numeric[k] ? ' class="num"' : ""}>${inline(h)}</th>`).join("");
  html += "</tr></thead><tbody>";
  for (const r of rows) {
    html += "<tr>";
    html += head
      .map((h, k) => {
        const c = r[k] || "";
        const num = numeric[k] || NUMBER.test(plain(c));
        const mark = changes[k] ? changeMark(plain(c)) : "";
        return `<td data-h="${attr(h)}"${num ? ' class="num"' : ""}><span class="v">${mark}${inline(c)}</span></td>`;
      })
      .join("");
    html += "</tr>";
  }
  return html + "</tbody></table>";
}

// Metric rows: a block of two or more lines that ALL read "<short name> –
// <text with a figure>" ("Units – Q4 2025: 804 Q4 2024: 904 change: -100").
// Each line keeps its words and order; only the type changes: the name bold,
// period and "change:" labels muted, figures in the monospace face. If any
// line of the block does not fit, the whole block stays plain lines, so one
// answer never mixes the two looks inside a block. Lines with Markdown or [n]
// markers stay plain too, so nothing that inline() would mark up is lost.
const ROW = /^([A-Za-z][A-Za-z&/'().]*(?: [A-Za-z&/'().]+){0,3}) ([–—-]) (.*\d.*)$/;
const ROW_LABEL = /((?:Q[1-4] |H[12] |FY)?\d{4}:|\b[A-Za-z]+:)/;
const ROW_FIGURE = /(^|[\s(])([+−–—-]?\$?\d[\d,]*(?:\.\d+)?(?:\s?%)?)/g;
function metricRows(lines) {
  if (lines.length < 2) return "";
  const parts = lines.map((l) => (/\*\*|\[|`/.test(l) ? null : ROW.exec(l.trim())));
  if (parts.some((m) => !m)) return "";
  return parts
    .map(([, name, dash, rest]) => {
      const styled = rest
        .split(ROW_LABEL)
        .map((piece, k) =>
          k % 2 ? `<span class="lab">${escapeHtml(piece)}</span>` : escapeHtml(piece).replace(ROW_FIGURE, '$1<span class="fig">$2</span>'),
        )
        .join("");
      return `<strong>${escapeHtml(name)}</strong> ${dash} ${styled}`; // the model's own dash
    })
    .join("<br>");
}

function renderMarkdown(text) {
  // Paragraphs, "-" lists and pipe tables: the shapes the answers use.
  const out = [];
  const lines = text.replace(/\r/g, "").split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      out.push(tableHtml(lines, i));
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) i += 1;
      continue;
    }
    if (/^\s*[-*•]\s+/.test(line)) {
      let html = "<ul>";
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        html += "<li>" + inline(lines[i].replace(/^\s*[-*•]\s+/, "")) + "</li>";
        i += 1;
      }
      out.push(html + "</ul>");
      continue;
    }
    if (line.trim()) {
      // A line break the model wrote stays a line break: an answer that puts
      // each metric on its own line ("Units – Q4 2025: 804 …") reads as rows,
      // not one run-on paragraph. The words are kept exactly as written.
      const para = [line];
      i += 1;
      while (i < lines.length && lines[i].trim() && !/^\s*([-*•]\s+|\|)/.test(lines[i])) {
        para.push(lines[i]);
        i += 1;
      }
      const rows = metricRows(para);
      out.push(rows ? `<p class="rows">${rows}</p>` : "<p>" + para.map((l) => inline(l.trim())).join("<br>") + "</p>");
      continue;
    }
    i += 1;
  }
  return out.join("");
}

function addMessage(kind, html) {
  const li = document.createElement("li");
  li.className = `msg ${kind}`;
  li.innerHTML = html;
  messages.appendChild(li);
  li.scrollIntoView({ block: "nearest", behavior: "smooth" });
  return li;
}

function periodText(p) {
  return Array.isArray(p) && p.length === 2 ? `${p[0]} to ${p[1]}` : "";
}

function sourcesHtml(turn) {
  const rows = [];
  const sales = (turn.citations || []).filter((c) => c.tool === "query_sales" && !c.error);
  if (sales.length) {
    const what = sales.map((c) => {
      const cmp = c.comparison_period ? ` vs ${periodText(c.comparison_period)}` : "";
      return `${escapeHtml(c.category)}, ${escapeHtml(periodText(c.period))}${escapeHtml(cmp)}`;
    });
    rows.push(
      `<div class="source"><span class="badge sim">Simulated</span><span>Every figure without a [n] marker is from simulated sales data: ${what.join("; ")}.</span></div>`
    );
  }
  for (const p of turn.passages || []) {
    const cite = (turn.citations || []).find((c) => c.tool === "search_documents" && c.n === p.n) || {};
    const name = cite.source_name || "Wayfair Form 10-K";
    rows.push(
      `<div class="source" id="passage-${turn.id}-${p.n}"><span class="badge real">Real</span><span>[${p.n}] ${escapeHtml(name)} — ${escapeHtml(p.section)}` +
        (p.source_url ? ` · <a href="${escapeHtml(p.source_url)}" target="_blank" rel="noopener">SEC</a>` : "") +
        `</span><details class="passage"><summary>Passage</summary><blockquote>${escapeHtml(p.text)}</blockquote></details></div>`
    );
  }
  return rows.length ? `<div class="sources">${rows.join("")}</div>` : "";
}

function headerLine(line) {
  const [word, ...rest] = line.split(": ");
  return `<div>${escapeHtml(word)}: <strong>${escapeHtml(rest.join(": "))}</strong></div>`;
}

function answerCoreHtml(turn) {
  // The category and period lines are written by code above the answer
  // (CM, 27/11): shown apart, so a reader checks both before using a number.
  const a = turn.answer;
  let text = a.text || "";
  const lines = [];
  for (const line of [a.category_label, a.period_label]) {
    if (line && text.startsWith(line)) {
      text = text.slice(line.length).replace(/^\n/, "");
      lines.push(headerLine(line));
    }
  }
  text = text.replace(/^\n+/, "");
  const header = lines.length ? `<div class="category">${lines.join("")}</div>` : "";
  return header + `<div class="body">${renderMarkdown(text)}</div>`;
}

function answerHtml(turn) {
  return answerCoreHtml(turn) + sourcesHtml(turn) + reportHtml();
}

// ---- "Report": a visitor's report, mailed to the project owner (CM, 08/12) --
// The button opens a dialog with what the visitor saw. They choose a kind of
// problem (required), may add a note (required for "Other"), and Send posts it
// to /report, a function of its own that mails it. The address is not on the
// page. REPORT_ENABLED false hides the button: the fallback if /report is not
// ready on the day the link opens.

const REPORT_ENABLED = true;
const OTHER_NOTE_MIN = 10;
// At most three reports per conversation, counted on the page (CM, 09/12); the
// endpoint keeps its own cap of 30 a day.
const REPORTS_PER_CONVERSATION = 3;
// Shown in a warning box once the limit is reached (CM, 15/12): what happened,
// then what to do. The count is per conversation, so a new one may report again.
const REPORT_LIMIT_TITLE = `You've sent ${REPORTS_PER_CONVERSATION} reports in this conversation, the most allowed.`;
const REPORT_LIMIT_HINT = "To report another answer, start a new conversation.";
const REPORT_COUNT_KEY = "ci-report-count";
const memoryReportCounts = {};
const reportDialog = $("report-dialog");
const reportForm = $("report-form");
const reportNote = $("report-note");
const reportNoteLabel = $("report-note-label");
const reportSend = $("report-send");
const reportCancel = $("report-cancel");
const reportStatus = $("report-status");
let reportTurn = null;
let reportSending = false;

function reportHtml() {
  if (!REPORT_ENABLED) return "";
  return '<div class="report"><button type="button" class="ghost report-button">Report</button><span class="report-state" role="status"></span></div>';
}

function bothTimes(iso) {
  // "2026-12-08 04:24:51 UTC (11:24:51 in Vietnam)"
  const at = new Date(iso);
  if (Number.isNaN(at.getTime())) return iso;
  const utc = at.toISOString().replace("T", " ").slice(0, 19);
  const vn = new Date(at.getTime() + 7 * 3600 * 1000).toISOString().slice(11, 19);
  return `${utc} UTC (${vn} in Vietnam)`;
}

function reportsSent(thread) {
  try {
    const counts = JSON.parse(sessionStorage.getItem(REPORT_COUNT_KEY) || "{}");
    return Number(counts[thread] || 0);
  } catch (_) {
    return memoryReportCounts[thread] || 0;
  }
}

function countReport(thread) {
  memoryReportCounts[thread] = (memoryReportCounts[thread] || 0) + 1;
  try {
    const counts = JSON.parse(sessionStorage.getItem(REPORT_COUNT_KEY) || "{}");
    counts[thread] = Number(counts[thread] || 0) + 1;
    sessionStorage.setItem(REPORT_COUNT_KEY, JSON.stringify(counts));
  } catch (_) { /* storage blocked: the count in memory holds for this page */ }
}

function showReportLimit() {
  const title = document.createElement("strong");
  title.textContent = REPORT_LIMIT_TITLE;
  const hint = document.createElement("span");
  hint.textContent = REPORT_LIMIT_HINT;
  reportStatus.classList.remove("sent");
  reportStatus.classList.add("limit");
  reportStatus.replaceChildren(title, " ", hint);
}

function reportLimitReached(turn) {
  return reportsSent(turn.thread) >= REPORTS_PER_CONVERSATION;
}

function reportKind() {
  const chosen = reportForm.querySelector('input[name="kind"]:checked');
  return chosen ? chosen.value : "";
}

function updateReportForm() {
  const kind = reportKind();
  const other = kind === "other";
  reportNoteLabel.textContent = other ? "Please describe (required)" : "Anything else? (optional)";
  reportNote.required = other;
  const noteOk = !other || reportNote.value.trim().length >= OTHER_NOTE_MIN;
  reportSend.disabled = reportSending || !kind || !noteOk;
}

function openReport(turn) {
  reportTurn = turn;
  reportSending = false;
  reportForm.reset();
  $("report-question").textContent = turn.question;
  // Shown as in the conversation (category line, bold, tables), so the visitor
  // recognises it; the [n] markers become plain text, since the passages are
  // not in the dialog. The mail carries the answer's text exactly as sent.
  const answerBox = $("report-answer");
  answerBox.innerHTML = turn.answer ? answerCoreHtml(turn) : "";
  for (const a of answerBox.querySelectorAll("a.cite")) {
    const span = document.createElement("span");
    span.className = "cite";
    span.textContent = a.textContent;
    a.replaceWith(span);
  }
  $("report-thread").textContent = turn.thread;
  $("report-request").textContent = turn.requestId || "-";
  $("report-time").textContent = bothTimes(turn.at);
  reportStatus.textContent = "";
  reportStatus.classList.remove("sent", "limit");
  reportCancel.textContent = "Cancel";
  reportSend.hidden = false;
  for (const el of reportForm.elements) el.disabled = false;
  updateReportForm();
  if (reportLimitReached(turn)) {
    for (const el of reportForm.elements) if (el !== reportCancel && el !== reportMore) el.disabled = true;
    showReportLimit();
  }
  if (typeof reportDialog.showModal === "function") reportDialog.showModal();
  else reportDialog.setAttribute("open", "");
  // Open at the top, on the title, so the question and answer come first.
  $("report-title").focus({ preventScroll: true });
  reportDialog.scrollTop = 0;
  foldAnswer(true);
}

// A long answer starts folded; the button unfolds it and folds it back.
const reportMore = $("report-more");
function foldAnswer(fold) {
  const box = $("report-answer");
  box.classList.remove("folded");
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
  const long = box.scrollHeight > 18 * rem; // folding a slightly long answer would hide little
  reportMore.hidden = !long;
  box.classList.toggle("folded", long && fold);
  reportMore.setAttribute("aria-expanded", String(!(long && fold)));
  reportMore.textContent = long && fold ? "Show the full answer" : "Show less";
}
reportMore.addEventListener("click", () => foldAnswer(reportMore.getAttribute("aria-expanded") === "true"));

function closeReport() {
  if (typeof reportDialog.close === "function") reportDialog.close();
  else reportDialog.removeAttribute("open");
}

async function sendReport() {
  const turn = reportTurn;
  if (!turn || reportSend.disabled) return;
  if (reportLimitReached(turn)) {
    showReportLimit();
    reportSend.disabled = true;
    return;
  }
  reportSending = true;
  updateReportForm();
  reportStatus.textContent = "Sending…";
  const payload = {
    kind: reportKind(),
    note: reportNote.value.trim(),
    question: turn.question,
    answer: (turn.answer && turn.answer.text) || "",
    thread: turn.thread,
    request: turn.requestId || "",
    time: turn.at,
  };
  let sent = false;
  try {
    const body = new TextEncoder().encode(JSON.stringify(payload));
    const response = await fetch("/report", {
      method: "POST",
      headers: { "content-type": "application/json", "x-amz-content-sha256": await sha256Hex(body) },
      body,
    });
    if (response.ok) {
      sent = true;
      countReport(turn.thread);
      const reference = (turn.requestId || "").slice(0, 8);
      reportStatus.textContent = reference ? `✓ Sent. Thank you. Reference: ${reference}` : "✓ Sent. Thank you.";
      reportStatus.classList.add("sent");
    } else if (response.status === 429) {
      reportStatus.textContent = "Reports are closed for today.";
    } else {
      reportStatus.textContent = "Could not send. Please try again later.";
    }
  } catch (_) {
    reportStatus.textContent = "Could not send. Please try again later.";
  }
  reportSending = false;
  if (sent) {
    for (const el of reportForm.elements) if (el !== reportCancel && el !== reportMore) el.disabled = true;
    // Sent: only Close is left, so the same report cannot go twice.
    reportSend.hidden = true;
    reportCancel.textContent = "Close";
    const state = turn.reportState;
    if (state) state.textContent = "✓ Reported";
    if (turn.reportButton) turn.reportButton.classList.add("reported");
  } else {
    updateReportForm();
  }
}

reportForm.addEventListener("change", updateReportForm);
reportNote.addEventListener("input", updateReportForm);
reportForm.addEventListener("submit", (e) => { e.preventDefault(); sendReport(); });
reportCancel.addEventListener("click", closeReport);

// ---- the trace panel --------------------------------------------------------

function renderTrace(turn) {
  const parts = [];
  parts.push(`<h3>Timeline</h3><ol class="timeline">` +
    turn.events.map((e) => `<li><span class="ms">${e.ms} ms</span><span>${escapeHtml(e.label)}</span></li>`).join("") +
    `</ol>`);
  if (turn.refusedBeforeModel) {
    parts.push(`<p class="muted">Refused by the intent step: no model was called and nothing was looked up.</p>`);
  }
  if (turn.plan) {
    parts.push(`<h3>Plan (${escapeHtml(turn.plan.kind || "")})</h3><pre>${escapeHtml(JSON.stringify({
      queries: turn.plan.queries, carried: turn.plan.carried, searches: turn.plan.searches,
    }, null, 2))}</pre>`);
  }
  const sales = (turn.citations || []).filter((c) => c.tool === "query_sales");
  if (sales.length) {
    parts.push(`<h3>Queries run</h3><pre>${escapeHtml(sales.map((c) =>
      `${c.category} (level ${c.level ?? "?"}) · ${c.analysis} · ${periodText(c.period)}` +
      (c.comparison_period ? ` vs ${periodText(c.comparison_period)}` : "") +
      (c.error ? ` · ${c.error}` : `\n  SQL: ${(c.templates || []).join(", ")} · Athena ${(c.query_ids || []).join(", ")}`)
    ).join("\n"))}</pre>`);
  }
  if (turn.passages && turn.passages.length) {
    parts.push(`<h3>10-K passages</h3><pre>${escapeHtml(turn.passages.map((p) => `[${p.n}] ${p.section}`).join("\n"))}</pre>`);
  }
  if (turn.answer) {
    const a = turn.answer;
    const rows = [
      ["Figures traced", a.traceability_rate == null ? "n/a" : `${Math.round(a.traceability_rate * 100)}%`],
      ["Untraced figures removed", String(a.ungrounded_count ?? 0) + (a.ungrounded_claims && a.ungrounded_claims.length ? ` (${a.ungrounded_claims.join(", ")})` : "")],
      ["Changes in the wrong direction", (a.direction_errors || []).length ? a.direction_errors.join("; ") : "none"],
      ["Category names fixed", (a.category_name_fixes || []).map((f) => `${f.name} → ${f.to}`).join("; ") || "none"],
    ];
    if ((a.category_name_unresolved || []).length) rows.push(["Names left for review", a.category_name_unresolved.join(", ")]);
    parts.push(`<h3>Checks</h3><dl>${rows.map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd>`).join("")}</dl>`);
  }
  if (turn.usage) {
    const u = turn.usage;
    parts.push(`<h3>Cost</h3><dl><dt>Model calls</dt><dd>${u.model_calls}</dd><dt>Tokens in / out</dt><dd>${u.input_tokens} / ${u.output_tokens}</dd><dt>Cost</dt><dd>$${Number(u.cost_usd || 0).toFixed(5)}</dd></dl>`);
  }
  traceBody.innerHTML = parts.join("");
}

// ---- talking to /chat ---------------------------------------------------------

async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

function parseEvent(chunk) {
  let name = "message";
  const data = [];
  for (const line of chunk.split("\n")) {
    if (line.startsWith("event:")) name = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  try { return { name, data: data.length ? JSON.parse(data.join("\n")) : {} }; } catch (_) { return { name, data: {} }; }
}

const NODE_LABELS = {
  start_turn: "start of turn",
  classify_intent: "intent checked",
  plan_tools: "plan made",
  execute_tools: "data fetched",
  generate: "answer drafted",
  validate: "figures checked",
  finalize: "turn recorded",
};

let turnCounter = 0;

async function ask(question) {
  if (busy) return;
  busy = true;
  sendButton.disabled = true;
  $("intro").hidden = true;
  addMessage("user", escapeHtml(question));
  const bubble = addMessage("assistant", '<span class="progress">Working…</span>');
  const turn = {
    id: ++turnCounter, events: [], citations: [], passages: [], question,
    at: new Date().toISOString(), thread: threadId(),
  };
  const sent = performance.now();
  const mark = (label) => turn.events.push({ label, ms: Math.round(performance.now() - sent) });
  const progress = (text) => { const p = bubble.querySelector(".progress"); if (p) p.textContent = text; status.textContent = text; };

  try {
    const body = new TextEncoder().encode(JSON.stringify({ question, thread_id: turn.thread }));
    const response = await fetch("/chat", {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "text/event-stream",
        "x-amz-content-sha256": await sha256Hex(body),
      },
      body,
    });
    if (response.status === 403) {
      bubble.className = "msg notice";
      bubble.textContent = "Too many requests from your network in the last few minutes. Please wait about five minutes and try again.";
      return;
    }
    if (!response.ok || !response.body) {
      bubble.className = "msg notice";
      bubble.textContent = `The service answered ${response.status}. Please try again in a moment.`;
      return;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let nodes = [];
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const { name, data } = parseEvent(buffer.slice(0, cut));
        buffer = buffer.slice(cut + 2);
        if (name === "node") {
          nodes.push(data.node);
          mark(NODE_LABELS[data.node] || data.node);
          progress((NODE_LABELS[data.node] || data.node) + "…");
        } else if (name === "start") {
          turn.requestId = data.request_id;
          mark("connected");
        } else if (name === "plan") {
          turn.plan = data;
        } else if (name === "citations") {
          turn.citations = data.citations || [];
        } else if (name === "documents") {
          turn.passages = data.passages || [];
        } else if (name === "answer") {
          turn.answer = data;
          mark("answer");
          bubble.innerHTML = answerHtml(turn);
          const reportButton = bubble.querySelector(".report-button");
          if (reportButton) {
            turn.reportState = bubble.querySelector(".report-state");
            turn.reportButton = reportButton;
            reportButton.addEventListener("click", () => openReport(turn));
          }
        } else if (name === "usage") {
          turn.usage = data;
        } else if (name === "limit") {
          bubble.className = "msg notice";
          // The server's message word for word (CM approved both texts); it
          // already says how to go on.
          bubble.textContent = data.message || "A limit was reached.";
          mark(`limit: ${data.reason || ""}`);
        } else if (name === "error") {
          bubble.className = "msg notice";
          bubble.textContent = "Something went wrong on our side. Please try again.";
          mark("error");
        } else if (name === "done") {
          mark("done");
        }
      }
    }
    turn.refusedBeforeModel = nodes.join(",") === "start_turn,classify_intent,finalize";
    if (bubble.querySelector(".progress")) {
      bubble.className = "msg notice";
      bubble.textContent = "No answer came back. Please try again.";
    }
  } catch (err) {
    bubble.className = "msg notice";
    bubble.textContent = "Could not reach the service. Check your connection and try again.";
    mark("network error");
  } finally {
    renderTrace(turn);
    status.textContent = "";
    busy = false;
    sendButton.disabled = false;
    input.focus();
  }
}

// ---- wiring -----------------------------------------------------------------

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  input.value = "";
  fitInput();
  ask(q);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
for (const b of document.querySelectorAll(".sample")) {
  b.addEventListener("click", () => ask(b.textContent.trim()));
}
$("new-chat").addEventListener("click", () => {
  resetThread();
  messages.innerHTML = "";
  traceBody.innerHTML = '<p class="muted">Ask a question to see its trace.</p>';
  $("intro").hidden = false;
});
// The question box starts at one line and grows with the text, up to four
// lines; past that it scrolls. Phones get a shorter placeholder, cut with "…"
// when even that does not fit.
const PHONE = window.matchMedia("(max-width: 560px)");
const PLACEHOLDER_LONG = "Ask about a category, a period, or Wayfair's 10-K…";
const PLACEHOLDER_SHORT = "Ask about a category or Wayfair's 10-K…";
function fitInput() {
  input.style.height = "auto";
  const style = getComputedStyle(input);
  const line = parseFloat(style.lineHeight) || 24;
  const frame = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom) + parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth);
  input.style.height = Math.min(input.scrollHeight + parseFloat(style.borderTopWidth) + parseFloat(style.borderBottomWidth), 4 * line + frame) + "px";
}
function setPlaceholder() { input.placeholder = PHONE.matches ? PLACEHOLDER_SHORT : PLACEHOLDER_LONG; }
input.addEventListener("input", fitInput);
PHONE.addEventListener("change", () => { setPlaceholder(); fitInput(); });
setPlaceholder();
fitInput();

// "Show your work" says which state it is in: "Show your work" outlined when
// the panel is closed, "Hide your work" filled when it is open. On a desktop
// the panel sits beside the conversation. On a narrow screen it covers the
// screen; ✕ or the phone's Back closes it (one history entry while it is
// open), and the page returns to the start of the latest question. Phones open
// it from "Work" in the bottom row.
const NARROW = window.matchMedia("(max-width: 860px)");
const STILL = window.matchMedia("(prefers-reduced-motion: reduce)");
const scrollTo = (el, block) => el.scrollIntoView({ block, behavior: STILL.matches ? "auto" : "smooth" });
const traceToggle = $("trace-toggle");
const workButton = $("work-button");
const tracePanel = $("trace");
let traceInHistory = false;

function showTrace(open) {
  tracePanel.hidden = !open;
  for (const b of [traceToggle, workButton]) b.setAttribute("aria-pressed", String(open));
  traceToggle.querySelector(".toggle-label").textContent = open ? "Hide your work" : "Show your work";
  document.querySelector(".layout").classList.toggle("with-trace", open);
  document.body.classList.toggle("overlay-open", open && NARROW.matches);
}

function backToQuestion() {
  const asked = messages.querySelectorAll(".msg.user");
  const last = asked[asked.length - 1];
  scrollTo(last || $("ask"), "start");
}

function openTrace() {
  showTrace(true);
  if (NARROW.matches) {
    history.pushState({ trace: true }, "");
    traceInHistory = true;
    tracePanel.scrollTop = 0;
    $("trace-close").focus();
  }
}

function closeTrace() {
  if (traceInHistory) {
    history.back(); // popstate below closes the panel
    return;
  }
  showTrace(false);
}

window.addEventListener("popstate", () => {
  if (!traceInHistory) return;
  traceInHistory = false;
  showTrace(false);
  backToQuestion();
});

for (const b of [traceToggle, workButton]) {
  b.addEventListener("click", () => (tracePanel.hidden ? openTrace() : closeTrace()));
}
$("trace-close").addEventListener("click", closeTrace);
// A panel left open beside the conversation would cover the whole screen when
// the window turns narrow (a phone rotated back to portrait), with nothing in
// the history for Back to close: it closes instead.
NARROW.addEventListener("change", () => {
  if (NARROW.matches && !tracePanel.hidden && !traceInHistory) showTrace(false);
  document.body.classList.toggle("overlay-open", !tracePanel.hidden && NARROW.matches);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !tracePanel.hidden && NARROW.matches && !reportDialog.open) closeTrace();
});
messages.addEventListener("click", (e) => {
  const a = e.target.closest("a.cite");
  if (!a) return;
  e.preventDefault();
  const li = a.closest(".msg");
  const target = li && li.querySelector(`[id$="-${a.dataset.n}"] details`);
  if (target) { target.open = true; target.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
});

// Warm the function while the visitor reads (week5-plan D5). Failures are silent.
fetch("/ready", { cache: "no-store" }).catch(() => {});

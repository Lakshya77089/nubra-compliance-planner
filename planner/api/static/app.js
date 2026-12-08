"use strict";

const $ = (id) => document.getElementById(id);
const STAGES = ["analyze", "retrieve", "draft", "verify"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// "11_NSE_2026-04-30_Trading-Software-Circular.pdf" -> "NSE Trading Software Circular, 30 Apr 2026"
function docLabel(file) {
  const m = /^\d+_([A-Z]+)_(\d{4})-(\d{2})(?:-(\d{2}))?_(.+)\.(pdf|docx)$/i.exec(file || "");
  if (!m) return file;
  const [, issuer, y, mo, d, rest] = m;
  const title = rest.replace(/_/g, " ").replace(/-/g, " ").replace(/\bas of\b/i, "as of");
  const date = (d ? `${+d} ` : "") + `${MONTHS[+mo - 1]} ${y}`;
  return `${issuer} ${title}, ${date}`;
}

function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else n.setAttribute(k, v);
  }
  for (const c of children) if (c != null) n.append(c);
  return n;
}

function note(c) {
  const where = c.page != null ? `page ${c.page}` : (c.section || "");
  const href = `/v1/documents/${encodeURIComponent(c.document)}` + (c.page != null ? `#page=${c.page}` : "");
  return el("div", { class: "note" },
    el("q", {}, c.quote), el("br"),
    el("a", { href, target: "_blank", rel: "noopener" }, `${docLabel(c.document)}, ${where}`));
}

function item(main, sub, citations) {
  const li = $("item-tpl").content.firstElementChild.cloneNode(true);
  li.tabIndex = 0;
  li.querySelector(".item-main").textContent = main;
  const s = li.querySelector(".item-sub");
  if (sub) s.textContent = sub; else s.remove();
  const notes = li.querySelector(".notes");
  (citations || []).forEach((c) => notes.append(note(c)));
  return li;
}

function fill(listId, blockId, nodes, emptyText) {
  const list = $(listId);
  list.replaceChildren(...nodes);
  if (!nodes.length) list.replaceChildren(el("p", { class: "empty" }, emptyText));
  $(blockId).hidden = false;
}

function render(r, scenario) {
  $("result-scenario").textContent = scenario;
  fill("plan", "plan-block", r.plan.map((s) => item(s.step, s.why, s.citations)),
    "No step could be backed by a quote from the documents. See the open points below.");
  fill("not-allowed", "na-block", r.not_allowed.map((n) => item(n.what, n.alternative, n.citations)),
    "Nothing in this scenario is forbidden by the documents.");
  fill("open-questions", "oq-block", r.open_questions.map((q) =>
    el("li", {}, el("p", { class: "q" }, q.question), el("p", { class: "why" }, q.why_unclear))),
    "The documents settle every point raised.");
  const relied = r.relied_on || [];
  $("relied").replaceChildren(...relied.map((t) => el("li", {}, t)));
  $("relied-block").hidden = relied.length === 0;

  const u = r.usage, v = r.verification || {};
  const stat = (label, value, cls) => el("dl", cls ? { class: cls } : {}, el("dt", {}, label), el("dd", {}, value));
  $("usage").replaceChildren(
    stat("Cost of this answer", `$${u.cost_usd.toFixed(4)}`),
    stat("Tokens in / out", `${u.input_tokens.toLocaleString()} / ${u.output_tokens.toLocaleString()}`),
    stat("Time", u.cached ? "instant, reused an earlier answer" : `${(u.latency_ms / 1000).toFixed(1)} s`),
    stat("Quotes checked", `${v.citations_checked ?? 0}, ${v.citations_dropped ?? 0} removed`),
    stat("Models used", u.models.map((m) => `${m.step}: ${m.model}`).join(", "), "models"),
  );
  $("result").hidden = false;
}

function setStage(name, detail) {
  const idx = STAGES.indexOf(name);
  document.querySelectorAll(".stages li").forEach((li, i) => {
    li.classList.toggle("done", i <= idx);
    li.classList.toggle("active", i === idx + 1);
  });
  if (detail) document.querySelector(`[data-stage="${name}"] .stage-detail`).textContent = detail;
}

function showError(err) {
  const messages = {
    budget_exceeded: "This answer would cost more than the limit allows. Raise the spending limit or try again later.",
    rate_limited: "The models are busy right now. Wait a minute and try again.",
    timeout: "The models took too long to answer. Try again.",
    upstream_error: "None of the configured models could answer. Try again in a minute.",
    overloaded: "The server is handling too many requests. Try again shortly.",
    invalid_request: "The scenario needs at least 10 characters and at most 4000.",
  };
  const box = $("error");
  box.replaceChildren(el("strong", {}, messages[err.type] || "The plan could not be drafted."), err.message || "");
  box.hidden = false;
}

async function refreshSpend() {
  try {
    const r = await fetch("/v1/usage");
    if (!r.ok) return;
    const u = await r.json();
    $("spend").textContent = u.budget_usd != null
      ? `$${u.spent_usd.toFixed(3)} of $${u.budget_usd.toFixed(2)} budget used`
      : `$${u.spent_usd.toFixed(3)} spent`;
  } catch (_) { /* spend display is optional */ }
}

async function submit(e) {
  e.preventDefault();
  const scenario = $("scenario").value.trim();
  if (scenario.length < 10) { showError({ type: "invalid_request" }); return; }
  const body = { scenario };
  const cap = parseFloat($("cap").value);
  if (cap > 0) body.max_cost_usd = cap;

  $("submit").disabled = true;
  $("submit").textContent = "Drafting…";
  $("error").hidden = true;
  $("result").hidden = true;
  document.querySelectorAll(".stage-detail").forEach((d) => (d.textContent = ""));
  $("progress").hidden = false;
  setStage(null);
  document.querySelector(".stages li").classList.add("active");
  const t0 = performance.now();
  const timer = setInterval(() => {
    $("elapsed").textContent = `${((performance.now() - t0) / 1000).toFixed(0)} s so far. Free models usually need about a minute.`;
  }, 500);

  try {
    const resp = await fetch("/v1/plan/stream", {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
    });
    if (!resp.ok) { showError((await resp.json()).error || {}); return; }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, i); buf = buf.slice(i + 2);
        const ev = /^event: (.+)$/m.exec(raw)?.[1];
        const data = JSON.parse(/^data: (.+)$/m.exec(raw)?.[1] || "null");
        if (data && data.cached) setStage(ev, "reused an earlier answer");
        else if (ev === "analyze") setStage("analyze", `${data.sub_questions.length} questions to settle`);
        else if (ev === "retrieve") setStage("retrieve", `${data.chunks.length} passages selected`);
        else if (ev === "draft") setStage("draft", `${data.plan_items} steps proposed`);
        else if (ev === "verify") setStage("verify", `${data.citations_checked} quotes checked, ${data.citations_dropped} removed`);
        else if (ev === "result") { render(data, scenario); $("result").scrollIntoView({ behavior: "smooth", block: "start" }); }
        else if (ev === "error") showError(data.error || {});
      }
    }
  } catch (err) {
    showError({ type: "network", message: "Could not reach the server. Check that it is running." });
  } finally {
    clearInterval(timer);
    $("progress").hidden = true;
    $("submit").disabled = false;
    $("submit").textContent = "Draft a compliant plan";
    refreshSpend();
  }
}

document.querySelectorAll(".example").forEach((b) =>
  b.addEventListener("click", () => { $("scenario").value = b.dataset.text; $("scenario").focus(); }));
$("form").addEventListener("submit", submit);
refreshSpend();

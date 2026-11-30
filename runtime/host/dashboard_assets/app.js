const viewerRates = new ViewerRates();
"use strict";
let data = null, receivedAt = 0, failing = false;

let hoverId = null, selectedId = null;
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const has = (v) => v !== null && v !== undefined;
const int = (n) => has(n) ? Math.round(n).toLocaleString() : "–";
const one = int;
const acceptancePct = f => has(f) ? (f * 100).toFixed(1) + "%" : "\u2013";
const acceptedStep = f => has(f) ? f.toFixed(1) : "\u2013";
const small = (n, places = 2) => !has(n) ? "–" : n < 10 ? n.toFixed(places) : int(n);
const rate = (n) => has(n) ? Math.round(n).toLocaleString() : "–";   // token rates: whole tokens per second
const pct = (f) => has(f) ? Math.round(f * 100) + "%" : "–";
const gb = (b) => !has(b) ? "–" : b >= 1e12 ? small(b / 1e12, 1) + " TB" : Math.round(b / 1e9) + " GB";
const clip = (s, n) => s && s.length > n ? s.slice(0, n - 1).replace(/[-_.]+$/, "") + "…" : (s || "");
// Serving groups are told apart by color; the service assigns each group its index (arc.color).
const PALETTE = ["var(--g1)", "var(--g2)", "var(--g3)", "var(--g4)"];
const JOB_COLOR = "var(--muted)";
const gcolor = (i) => PALETTE[(i || 0) % PALETTE.length];
const isFlare = m => !!(m && ((m.external && m.kind === "flare") || (m.unmanaged && (m.flare || m.launch?.engine === "flare"))));
const memberColor = m => isFlare(m) ? "var(--flare)" : m.unmanaged || m.gpu_job ? JOB_COLOR : gcolor(m.arc?.color);
const FLAME_PATH = "M12 2c.5 4.2-5 6.6-5 11.4a5 5 0 0 0 10 0c0-2.5-1.3-4.1-2.3-5.2-.2 1.7-1.1 2.8-2 2.8-1.2 0-1.8-1.2-1.3-2.6C12.8 6.6 12.3 4.2 12 2z";
const FLAME = `<svg class="flame" viewBox="0 0 24 24" aria-hidden="true"><path d="${FLAME_PATH}"/></svg>`;
// Folded cards, by member id; kept in this browser only.
let folded = new Set();
try { folded = new Set(JSON.parse(localStorage.getItem("sparkring-folded") || "[]")); } catch (_) { /* Storage is optional. */ }
function foldButton(id, name) {
  const open = !folded.has(id);
  return `<button class="fold" type="button" data-fold="${esc(id)}" aria-expanded="${open}" title="${open ? "Collapse" : "Expand"}" aria-label="${open ? "Collapse" : "Expand"} ${esc(name)}">${open ? "\u25BE" : "\u25B8"}</button>`;
}
function toggleFold(id) {
  if (folded.has(id)) folded.delete(id); else folded.add(id);
  try { localStorage.setItem("sparkring-folded", JSON.stringify([...folded])); } catch (_) { /* Storage is optional. */ }
  scheduleRender();
}
const span = (positions) => !positions || !positions.length ? "" :
  positions.length === 1 ? String(positions[0]) :
  positions.some((p, i) => i && p > positions[i - 1] + 1) ? positions.join(", ") : positions[0] + "–" + positions[positions.length - 1];
const sparkCount = n => `${n} Spark${n === 1 ? "" : "s"}`;
const positionText = p => `position${p.length === 1 ? "" : "s"} ${span(p)}`;
const parallelism = f => ["tp", "dcp", "pp", "dp"].filter(k => has(f[k])).map(k => k.toUpperCase() + f[k]).join(" / ");
const gpuSummary = s => (s.containers || []).map(c => `container ${c.name}${c.image || c.image_id ? ", image " + (c.image || c.image_id) : ""}`).join("; ");
function dur(s) {
  if (!has(s) || s < 0) return "";
  s = Math.round(s);
  if (s < 60) return s + " s";
  const m = Math.floor(s / 60);
  if (m < 60) return m + " min";
  const h = Math.floor(m / 60);
  if (h < 48) return h + " h " + (m % 60) + " min";
  return Math.floor(h / 24) + " d " + (h % 24) + " h";
}
function clock(t) {
  const d = new Date(t * 1000), today = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return d.toDateString() === today.toDateString() ? time
    : d.toLocaleDateString([], { month: "short", day: "numeric" }) + " " + time;
}
const serverNow = () => data ? data.generated_at + (Date.now() / 1000 - receivedAt) : Date.now() / 1000;

// -- theme -------------------------------------------------------------------------------
// A stored choice overrides the system theme; without one the page follows the system.
try {
  const stored = localStorage.getItem("sparkring-theme");
  if (stored === "light" || stored === "dark") document.documentElement.dataset.theme = stored;
} catch (_) { /* Storage is optional. */ }
document.getElementById("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const current = root.dataset.theme || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  root.dataset.theme = current === "light" ? "dark" : "light";
  try { localStorage.setItem("sparkring-theme", root.dataset.theme); } catch (_) { /* Storage is optional. */ }
});

function render() {
  if (document.hidden) return;
  if (!data) {
    setHidden($("banner"), !failing);
    if (failing) text($("banner"), "Can't reach the dashboard service.");
    return;
  }
  setHidden($("manage"), !data.manage);
  setHidden($("banner"), !failing);
  if (failing) text($("banner"), data ? `Can't reach the dashboard service. Showing what it reported at ${clock(data.generated_at)}.` : "Can't reach the dashboard service.");
  const now = serverNow();
  const groups = data.groups || [];
  const ringMembers = groups.filter((g) => g.kind === "ring").flatMap((g) => g.members || []);
  const fixedMembers = groups.filter((g) => g.kind !== "ring").flatMap((g) => g.members || []);
  const stacks = ringMembers.concat(fixedMembers);
  const parts = [];
  const rings = ringsOf(data);
  if (rings.length) {
    const n = ringMembers.filter((s) => s.state === "serving").length;
    const {busy} = ringCounts(rings, ringMembers);
    const size = rings.reduce((a, r) => a + (r.size || 0), 0);
    parts.push(`${n} serving group${n === 1 ? "" : "s"}${rings.length > 1 ? ` on ${rings.length} rings` : ""}`,
               `${busy} of ${sparkCount(size)} busy`);
  }
  if (fixedMembers.length) parts.push(`${fixedMembers.filter((s) => s.state === "serving").length} of ${fixedMembers.length} profiles serving`);
  if (!rings.length) {
    const {running, tps} = servingTotals(stacks);
    parts.push(`${int(running)} request${running === 1 ? "" : "s"} running`, `${rate(tps)} tok/s out`);
    if (perRequest(tps, running) !== null) parts.push(`${rate(perRequest(tps, running))} tok/s per request`);
  }
  text($("summary"), parts.join(" · "));
  renderRings(rings, ringMembers, now);
  refreshSpark();
  // Preserve arrival order even if discovery changes its ordering.
  const incoming = new Map(stacks.map(s => [s.id, s]));
  for (const card of [...$("stacks").children]) {
    if (!incoming.has(card.dataset.member)) { views.delete(card.dataset.member); card.remove(); }
  }
  const order = [...$("stacks").children].map(c => c.dataset.member);
  for (const s of stacks) if (!order.includes(s.id)) order.push(s.id);
  patch($("stacks"), order.map(id => card(incoming.get(id), now)).join(""));
  renderExternal(data.external || [], now);
  updateGraphControls();
  for (const s of stacks) updateGraphs(s);
  applyHighlight();
  const ev = (data.events || []).map((e) => `<li class="k-${esc(e.kind)}"><time>${esc(clock(e.at))}</time>
    <span class="ev"><span class="dot"></span><span><b>${esc(e.stack)}</b> ${esc(e.text)}</span></span></li>`).join("")
    || '<li><span class="empty">No changes since the service started.</span></li>';
  patch($("events"), ev);
  const c = data.collector || {};
  text($("footer"), c.quiet ? "Paused" : c.viewed ? "2 s samples \u00b7 6 s rates" : "No active viewer");
}

// Text writes keep existing nodes, so unchanged selections and focus survive.
function text(el, value) {
  const next = String(value);
  if (el.textContent === next) return;
  if (el.childNodes.length === 1 && el.firstChild.nodeType === Node.TEXT_NODE) el.firstChild.nodeValue = next;
  else el.textContent = next;
}
function attr(el, name, value) {
  if (el.getAttribute(name) !== String(value)) el.setAttribute(name, value);
}
function setHidden(el, value) {
  if (el.hidden !== value) el.hidden = value;
}
function nodeKey(n) {
  if (n.nodeType !== Node.ELEMENT_NODE) return n.nodeName;
  return n.tagName + ":" + (n.dataset.key || n.dataset.graph || n.dataset.controls || n.dataset.ring ||
    (n.classList.contains("node") ? n.querySelector(".num")?.textContent : n.dataset.member) || n.id || n.classList[0] || "");
}
function reconcile(parent, source) {
  const available = [...parent.childNodes], used = new Set();
  let cursor = parent.firstChild;
  for (const next of [...source.childNodes]) {
    const key = nodeKey(next);
    let node = available.find(n => !used.has(n) && nodeKey(n) === key);
    if (!node) node = next.cloneNode(true);
    used.add(node);
    if (node !== cursor) parent.insertBefore(node, cursor);
    cursor = node.nextSibling;
    if (node.nodeType === Node.TEXT_NODE) {
      if (node.nodeValue !== next.nodeValue) node.nodeValue = next.nodeValue;
    } else if (node.nodeType === Node.ELEMENT_NODE) {
      for (const a of [...node.attributes]) {
        if (a.name === "open" && node.tagName === "DETAILS") continue;
        if (!next.hasAttribute(a.name)) node.removeAttribute(a.name);
      }
      for (const a of next.attributes) {
        if (a.name === "class" && node.hasAttribute("data-member")) {
          const classes = a.value.split(" ").concat(node.classList.contains("hot") ? ["hot"] : [], node.classList.contains("sel") ? ["sel"] : []);
          attr(node, a.name, classes.join(" "));
        } else attr(node, a.name, a.value);
      }
      if (!next.hasAttribute("data-island")) reconcile(node, next);
    }
  }
  for (const node of available) if (!used.has(node)) node.remove();
}
function patch(el, html) {
  if (el.lastMarkup === html) return;
  el.lastMarkup = html;
  // Only detached templates are parsed. Live subtrees are never replaced.
  const template = document.createElement("template");
  template.innerHTML = html;
  reconcile(el, template.content);
}
let frame = null, dirty = false;
function scheduleRender(full = true) {
  dirty ||= full;
  if (document.hidden || frame !== null) return;
  frame = requestAnimationFrame(() => {
    frame = null;
    if (document.hidden) return;
    if (dirty) { dirty = false; render(); }
    tick();
  });
}
function tick() {
  if (document.hidden) return;
  attr($("live"), "class", "live " + (failing ? "bad" : data ? "ok" : ""));
  if (data) text($("fresh"), failing ? "Not updating" : "Live · updated " + dur(Date.now() / 1000 - receivedAt) + " ago");
  const now = serverNow();
  for (const el of document.querySelectorAll("[data-age]")) text(el, Number(el.dataset.age) ? (el.dataset.prefix || "") + dur(now - Number(el.dataset.age)) : "");
  for (const el of document.querySelectorAll("[data-controls]")) {
    const v = graphView;
    text(el.querySelector(".pause-age"), v.paused === null ? "Live" : "Paused · " + dur(now - v.paused) + " ago");
  }
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) {
    for (const box of document.querySelectorAll("[data-graph]")) {
      if (viewFor(box.dataset.graphMember).paused === null) box.plotSignature = null;
    }
    scheduleRender();
  }
});

let historyLoaded = false, historyCursor = null;
async function refresh() {
  try {
    if (!historyLoaded) {
      historyLoaded = true;
      try {
        const response = await fetch("/api/history", { cache: "no-store" });
        if (response.ok) {
          const history = await response.json();
          viewerRates.seed(history); historyCursor = history.history_cursor ?? null;
        }
      } catch (_) { /* Live collection remains available if history cannot be loaded. */ }
    }
    const r = await fetch("/api/status" + (historyCursor === null ? "" : `?since=${historyCursor}`), { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const doc = await r.json();
    data = viewerRates.apply(doc);
    historyCursor = doc.history_cursor ?? null;
    receivedAt = Date.now() / 1000;
    failing = false;
    scheduleRender();
  } catch (e) {
    failing = true;
    scheduleRender();
  }
  setTimeout(refresh, ((data && data.poll_seconds) || 5) * 1000);
}

// Asks the collector to read this model's runtime status once more (accepted at most every
// few minutes per model): each read makes the model's workers report through the engine.
async function rereadSettings(btn) {
  btn.disabled = true;
  try {
    const r = await fetch(`/api/refresh?model=${encodeURIComponent(btn.dataset.model)}`, { cache: "no-store" });
    btn.textContent = r.status === 202 ? "Requested" : "Recently read";
  } catch (e) { btn.textContent = "Not reachable"; }
  setTimeout(() => { btn.textContent = "Re-read settings"; btn.disabled = false; }, 4000);
}

async function copy(text, btn) {
  let ok = false;
  try {
    if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); ok = true; }
  } catch (e) { ok = false; }
  if (!ok) {
    const ta = document.createElement("textarea");
    ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    ta.remove();
  }
  btn.textContent = ok ? "Copied" : "Select and copy";
  setTimeout(() => { btn.textContent = "Copy"; }, 1500);
}

let manageTicket = null;
let manageVersion = 0;
function clearManageReview() {
  manageVersion += 1;
  manageTicket = null;
  $("manage-confirm").disabled = true;
}
async function management(path, body) {
  const token = $("manage-token").value;
  const headers = { Authorization: `Bearer ${token}` };
  const session = await fetch("/api/manage", { headers, cache: "no-store" });
  const auth = await session.json();
  if (!session.ok) throw new Error(auth.error || "Authentication failed");
  const response = await fetch(path, { method: "POST", cache: "no-store",
    headers: { ...headers, "Content-Type": "application/json", "X-CSRF-Token": auth.csrf },
    body: JSON.stringify(body) });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Action refused");
  return result;
}
$("manage").addEventListener("input", clearManageReview);
$("manage-preview").addEventListener("click", async () => {
  clearManageReview();
  const version = manageVersion;
  const button = $("manage-preview");
  button.disabled = true;
  $("manage-message").textContent = "Reading the plan and activity…";
  try {
    const action = $("manage-action").value;
    const request = { action, on: $("manage-on").value.trim() };
    if (action === "install") {
      request.profile = $("manage-profile").value.trim();
      request.options = {};
      for (const [id, key] of [["checkpoint", "checkpoint"], ["length", "context-length"], ["memory", "kv-cache-gib"], ["limit", "download-limit"]]) {
        const value = $("manage-" + id).value.trim();
        if (value) request.options[key] = value;
      }
    }
    const result = await management("/api/manage/preview", request);
    const plan = result.plan || {};
    const warning = plan.activity ? "\nActivity: " + plan.activity.grade + "\n" + plan.activity.message : "";
    $("manage-output").textContent = (result.stderr || "") + warning + (plan.steps ? "\nPlan: " + plan.steps.join(" → ") : "") + (result.follow ? "\n" + result.stdout + "\nFollow in a terminal: " + result.follow : "");
    if (version !== manageVersion) {
      $("manage-message").textContent = "The selection changed while the plan was loading. Review it again.";
      return;
    }
    manageTicket = result.confirmation || null;
    $("manage-confirm").disabled = !manageTicket;
    $("manage-message").textContent = manageTicket ? "Review the plan and activity below. Confirmation applies this exact action." : (result.follow ? "Log snapshot shown. Follow using the terminal command." : "This action cannot proceed; review the result.");
  } catch (error) { $("manage-message").textContent = error.message; }
  finally { button.disabled = false; }
});
$("manage-confirm").addEventListener("click", async () => {
  const confirmation = manageTicket;
  clearManageReview();
  if (!confirmation) return;
  $("manage-preview").disabled = true;
  $("manage-message").textContent = "Action running. Its slice log is available in another terminal.";
  try {
    const result = await management("/api/manage/confirm", { confirmation });
    $("manage-output").textContent = (result.stderr || "") + "\n" + (result.stdout || "");
    $("manage-message").textContent = result.code === 0 ? "Action completed." : "Action stopped; see the result.";
  } catch (error) { $("manage-message").textContent = error.message + ". Check slice logs before retrying."; }
  finally { $("manage-preview").disabled = false; }
});

// Hovering a group anywhere (ring, legend, card) highlights it everywhere; clicking selects it.
for (const id of ["ringviz", "legend", "stacks"]) {
  const root = $(id);
  root.addEventListener("mouseover", (e) => {
    const el = e.target.closest("[data-member]");
    const next = el && el.dataset.member ? el.dataset.member : null;
    if (next !== hoverId) { hoverId = next; applyHighlight(); }
  });
  root.addEventListener("mouseleave", () => { if (hoverId) { hoverId = null; applyHighlight(); } });
}
for (const id of ["ringviz", "legend"]) {
  $(id).addEventListener("click", (e) => {
    if (e.target.closest(".node")) return;
    const el = e.target.closest("[data-member]");
    if (el && el.dataset.member) selectGroup(el.dataset.member);
  });
}
$("stacks").addEventListener("click", (e) => {
  const action = e.target.closest("button[data-action]");
  if (action) {
    clearManageReview();
    $("manage-on").value = action.dataset.on;
    $("manage-action").value = action.dataset.action;
    $("manage-profile").value = action.dataset.profile;
    $("manage-message").textContent = "Choose options if needed, then review the plan and activity.";
    $("manage").scrollIntoView({ block: "start", behavior: "smooth" });
  }
  const fold = e.target.closest("button.fold");
  if (fold) toggleFold(fold.dataset.fold);
  const btn = e.target.closest("button.copy");
  if (btn && btn.dataset.copy) copy(btn.dataset.copy, btn);
  const reread = e.target.closest("button.reread");
  if (reread) rereadSettings(reread);
});
initRingEvents();
initChartEvents();
setInterval(() => scheduleRender(false), 1000);
refresh();

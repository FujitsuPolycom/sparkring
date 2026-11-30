// -- ring view -----------------------------------------------------------------------------
// The service reports every ring in `rings` (one ring of eight, one or two rings of four, ...);
// a group's `ring` names the ring its arc lies on, and arc positions use that ring's numbering.
const ringsOf = (d) => d.rings || (d.ring ? [d.ring] : []);
const onRing = (ring, members) => members.filter((m) => (m.ring ?? ring.id) === ring.id);
// The ring a group or run is on, as a small tag, when more than one ring is drawn.
const ringTag = (ring, rings) => rings.length > 1 && ring ? `<span class="rtag">${esc(ring.short || ring.id)}</span>` : "";

// Groups drawn on one ring: its discovered serving endpoints, then its container runs without
// an API (a serving run still starting, or a SIRCL collective job).
function ringGroups(ring, members) {
  const groups = [];
  for (const m of onRing(ring, members)) {
    if (!m.arc) continue;
    groups.push({ id: m.id, kind: "member", m, ring, positions: m.arc.positions, first: m.arc.first, size: m.arc.size,
                  color: memberColor(m), outline: !!(m.unmanaged || m.gpu_job), state: m.state, inferred: m.arc.inferred });
  }
  for (const r of ring.runs || []) {
    const job = r.kind === "job";
    groups.push({ id: "run:" + ring.id + ":" + r.run, kind: job ? "job" : "starting", r, ring, positions: r.positions,
                  first: r.first, size: r.positions.length, color: job ? JOB_COLOR : gcolor(r.color), outline: job, state: r.state });
  }
  return groups;
}

function ringCaption(ring) {
  const f = ring.fabric || {};
  const tip = ring.source === "fabric"
    ? `Fabric document ${f.cluster || ""} (${f.shape || "?"}), read from ${(f.read_from || []).join(", ")}${f.id ? "\n" + f.id : ""}`
    : "The configured Sparks in their listed cable order";
  const kind = ring.source === "fabric" ? (ring.closed === false ? ` · ${esc(f.shape || "open")}` : "") : " · configured order";
  return `<figcaption title="${esc(tip)}"><b>${esc(ring.name)}</b> · ${sparkCount(ring.size)}${kind}</figcaption>`;
}

// Mark cable segments used by a shortest route with an intermediate Spark.
// These are topology-derived routes, not a measurement of traffic.
function relaySegments(ring, groups) {
  const segments = new Set(), N = ring.size;
  for (const g of groups.filter(g => !g.outline && g.state === "serving")) {
    for (const a of g.positions) for (const b of g.positions.filter(b => b > a)) {
      const direct = b - a, wrap = N - direct;
      if (direct > 1 && (ring.closed === false || direct <= wrap))
        for (let p = a; p < b; p++) segments.add(p);
      if (ring.closed !== false && wrap > 1 && wrap <= direct)
        for (let p = b; p !== a; p = (p + 1) % N) segments.add(p);
    }
  }
  return segments;
}
function ringOwners(groups) {
  const owner = {};
  // Running groups own the visible nodes when stopped records share their positions.
  for (const g of [...groups].sort((a, b) => (Number(b.state === "serving") * 2 + Number(groupActive(b)))
      - (Number(a.state === "serving") * 2 + Number(groupActive(a)))))
    for (const p of g.positions) if (!(p in owner)) owner[p] = g;
  return owner;
}
const groupActive = g => !!g && ["serving", "busy", "not_ready", "installing", "starting", "loading", "compiling", "tuning", "graphs"].includes(g.state);
const groupStyle = g => [g?.outline ? "outline" : "", g && !groupActive(g) ? "dim" : ""].filter(Boolean).join(" ");

// Host availability includes the local controller; allocation records alone do not mean busy.
function ringCounts(rings, members) {
  let up = 0, busy = 0, down = 0, size = 0;
  for (const ring of rings) {
    const owner = ringOwners(ringGroups(ring, members));
    for (let p = 0; p < ring.size; p++) {
      const active = groupActive(owner[p]), observed = ring.positions[p]?.up;
      size++;
      if (active) busy++;
      if (active || observed === true) up++;
      else if (observed === false) down++;
    }
  }
  return {size, up, busy, idle: up - busy, down, unknown: size - up - down};
}

function startupLabel(s) {
  const p = s?.startup;
  return p ? (p.label || s.state_label || "Starting") + (has(p.done) && has(p.total) ? (p.unit === "%" ? ` ${Math.round(p.done)}%` : ` ${Math.round(p.done)}/${Math.round(p.total)}`) : "") : s?.state_label || "";
}
function ringStartupLabel(s) {
  if (!s?.startup) return "";
  const labels = {loading: "Weights", graphs: "CUDA graphs", installing: "Installing", tuning: "Tuning"};
  return startupLabel({...s, startup: {...s.startup, label: labels[s.startup.phase] || s.startup.label}});
}
function startupDetails(s) {
  if (!s.startup) return "";
  const p = s.startup;
  const differing = (p.ranks || []).filter(r => r.phase !== p.phase || r.done !== p.done || r.total !== p.total || r.error);
  return `<div class="startup-detail mono">${differing.map(r => `<span>Spark ${esc(r.position)} · ${esc(startupLabel({startup:r}))}</span>`).join("")}
    ${p.unobserved?.length ? `<span>${p.unobserved.length === 1 ? "Spark" : "Sparks"} ${esc(span(p.unobserved))} · Unobserved</span>` : ""}
    ${p.error ? `<span class="startup-error">${esc(p.error)}</span>` : ""}</div>`;
}

const ringLabelMeasure = document.createElement("canvas").getContext("2d");
function ringLabels(groups, N, cx, cy) {
  // An inactive group whose Sparks all belong to an active one (a stopped install record under a running
  // deployment or a listed endpoint) keeps its legend row and card but gets no label on the figure.
  const owner = ringOwners(groups);
  groups = groups.filter(g => groupActive(g) || g.positions.some(p => owner[p] === g));
  const placed = [], compact = groups.length > 4;
  for (const g of groups) {
    const full = g.size === N, step = 2 * Math.PI / N;
    const angle = -Math.PI / 2 + (g.first + (g.size - 1) / 2) * step;
    const radius = groups.length > 2 ? 78 : 66;
    let x = full ? cx : cx + radius * Math.cos(angle);
    const baseY = N === 2 ? 233 : full ? cy : cy + radius * Math.sin(angle);
    const name = g.m ? (g.m.gpu_job ? "GPU in use" : g.m.model_short || g.m.model || g.m.name) : g.r.label;
    const size = groups.length > 1 ? 10 : 12, label = clip(name, groups.length > 2 ? 16 : groups.length > 1 ? 22 : 28);
    ringLabelMeasure.font = `650 ${size}px system-ui, sans-serif`;
    const width = Math.max(ringLabelMeasure.measureText(label).width, g.size === 1 ? 64 : 86);
    // Keep the whole label inside the polygon's inner edge so it never sits on a cable or relay marker.
    if (!full && N > 2) {
      const inner = 140 * Math.cos(Math.PI / N) - 18, room = Math.max(0, inner - width / 2);
      x = Math.min(cx + room, Math.max(cx - room, x));
    }
    let y = baseY;
    // Try small vertical nudges, retaining the group's sector and inner radius.
    for (let n = 0; n <= 20; n++) {
      const candidate = baseY + (n % 2 ? -1 : 1) * Math.ceil(n / 2) * 6;
      const direction = Math.atan2(candidate - cy, x - cx) + Math.PI / 2;
      const offset = (direction - (g.first - .5) * step + 4 * Math.PI) % (2 * Math.PI);
      if (!full && N > 2 && (offset > g.size * step || Math.hypot(x - cx, candidate - cy) > 110)) continue;
      if (N > 2 && Array.from({length: N}, (_, p) => -Math.PI / 2 + p * step).some(a =>
          Math.abs(x - cx - 140 * Math.cos(a)) < width / 2 + 22 && Math.abs(candidate - cy - 140 * Math.sin(a)) < (compact ? 34 : 37))) continue;
      if (placed.some(p => Math.abs(x - p.x) < (width + p.width) / 2 + 1 && Math.abs(candidate - p.y) < (compact ? 42 : 50))) continue;
      y = candidate;
      break;
    }
    placed.push({g, x, y, width, label, size});
  }
  return placed;
}
// Sum the card snapshots once per serving group, never once per Spark/rank.
function servingTotals(members) {
  const serving = [...new Map(members.map(m => [m.id, m])).values()].filter(m => m.state === "serving");
  const sum = key => serving.reduce((total, m) => total + (m.live?.[key] || 0), 0);
  return {serving, tps: sum("output_tps"), tps5: sum("output_tps_5m"), running: sum("running"), waiting: sum("waiting")};
}
// Mean output rate per running request across the serving groups; null when nothing runs.
function perRequest(tps, running) {
  return running >= 1 ? tps / running : null;
}
function ringTotalsLayout(ring, members, labels) {
  const t = servingTotals(onRing(ring, members));
  const each = perRequest(t.tps, t.running);
  const output = `${rate(t.tps)} tok/s`, requests = `${int(t.running)} running · ${int(t.waiting)} queued${each === null ? "" : ` · ${rate(each)} each`}`;
  const mono = getComputedStyle(document.documentElement).getPropertyValue("--mono");
  ringLabelMeasure.font = `600 12px ${mono}`;
  const outputWidth = ringLabelMeasure.measureText(output).width;
  ringLabelMeasure.font = `10px ${mono}`;
  const width = Math.max(outputWidth, ringLabelMeasure.measureText(requests).width) + 16, height = 44;
  // The inscribed circle keeps the block clear of every cable and node. Label
  // boxes use the same centres as ringLabels, including its collision nudges.
  const room = 140 * Math.cos(Math.PI / ring.size) - 18;
  const center = ring.size > 2 && Math.hypot(width / 2, height / 2) < room && !labels.some(p => {
    const g = p.g, compact = labels.length > 4;
    ringLabelMeasure.font = `9px ${mono}`;
    const subtitle = `${g.m?.layout?.tp ? 'TP' + g.m.layout.tp : 'Unmanaged'} · Sparks ${span(g.positions)}`;
    const detailWidth = Math.max(ringLabelMeasure.measureText(subtitle).width,
      ringLabelMeasure.measureText(ringStartupLabel(g.m)).width);
    ringLabelMeasure.font = `650 ${compact ? 14 : 18}px ${mono}`;
    const rateWidth = ringLabelMeasure.measureText(`${g.state === 'serving' ? rate(g.m?.live?.output_tps) : '–'} tok/s`).width;
    const labelWidth = Math.max(p.width, detailWidth, rateWidth);
    return Math.abs(p.x - 200) < (width + labelWidth) / 2 + 6 && Math.abs(p.y - 190) < height / 2 + 30;
  });
  return {output, requests, width, height, center};
}
function ringSvg(ring, members, now, labels, totals) {
  const N = ring.size, cx = 200, cy = 190, R = 140;
  const ang = p => -Math.PI / 2 + p * 2 * Math.PI / N;
  const pt = p => N === 2 ? [100 + p * 200, 130] : [cx + R * Math.cos(ang(p)), cy + R * Math.sin(ang(p))];
  const groups = ringGroups(ring, members), owner = ringOwners(groups), relays = relaySegments(ring, groups);
  let s = `<svg viewBox="0 0 400 380" role="group" aria-label="${esc(ring.name)}: ${sparkCount(N)} in cable order">`;
  for (let p = 0; p < N; p++) {
    if (N < 2 || (N !== 2 && p === N - 1 && ring.closed === false)) continue;
    const q = (p + 1) % N, g = owner[p], same = g && owner[q] === g;
    const [x1, y1] = pt(p), [x2, y2] = pt(q), offset = N === 2 ? (p ? 5 : -5) : 0;
    const d = `M${x1},${y1 + offset} L${x2},${y2 + offset}`;
    if (same) s += `<path class="cable-band ${groupStyle(g)}" data-key="cable-band-${p}" data-member="${esc(g.id)}" style="--gc:${g.color}" d="${d}"/>`;
    s += `<path class="cable${same ? " in " + groupStyle(g) : ""}" data-key="cable-${p}" data-segment="${p}"${same ? ` data-member="${esc(g.id)}" style="--gc:${g.color}"` : ""} d="${d}"/>`;
    if (same && g.state === "serving") {
      // One dot each way: a pair's two cables carry one direction each; a ring cable carries both.
      const dots = N === 2 ? [p ? "traffic rev" : "traffic"] : ["traffic", "traffic rev"];
      for (const [i, cls] of dots.entries()) s += `<circle class="${cls}" data-key="traffic-${p}-${i}" r="2" style="offset-path:path('${d}')"><title>Serving cable · activity indicator</title></circle>`;
    }
    if (relays.has(p)) {
      const x = (x1 + x2) / 2, y = (y1 + y2) / 2;
      s += `<path class="relay" data-segment="${p}" d="M${x},${y - 4} l4,4 -4,4 -4,-4 Z"><title>Relayed route through a Spark · from cable topology</title></path>`;
    }
  }
  for (const position of labels) {
    const {g, x, size} = position, compact = groups.length > 4, y = position.y - (compact ? 11 : 13);
    const tp = g.m?.gpu_job ? "" : isFlare(g.m) ? "Flare" : g.outline ? (g.m?.layout?.tp ? "TP" + g.m.layout.tp : "Unmanaged") : "TP" + (g.m?.layout?.tp || g.size);
    ringLabelMeasure.font = `650 ${size}px system-ui, sans-serif`;
    const flame = isFlare(g.m) ? `<path class="flame-mark" d="${FLAME_PATH}" transform="translate(${x - ringLabelMeasure.measureText(position.label).width / 2 - size - 2} ${y - size + 1}) scale(${size / 24})"/>` : "";
    const phase = ringStartupLabel(g.m);
    const phaseSize = 9;
    const label = `<g class="lbl">${flame}<text class="l1" x="${x}" y="${y}" style="font-size:${size}px">${esc(position.label)}</text>`
      + `<text class="l2" x="${x}" y="${y + 14}">${tp ? esc(tp) + " · " : ""}${g.size === 1 ? "Spark" : "Sparks"} ${esc(span(g.positions))}</text>`
      + (phase ? `<text class="lstartup${g.state === "failed" ? " failed" : ""}" x="${x}" y="${y + (compact ? 28 : 32)}" style="font-size:${phaseSize}px">${esc(phase)}</text>`
        : `<text class="lrate" x="${x}" y="${y + (compact ? 28 : 32)}" style="font-size:${compact ? 14 : 18}px">${g.state === "serving" ? rate(g.m?.live?.output_tps) : "–"}<tspan class="unit"> tok/s</tspan></text>`) + `</g>`;
    s += `<g class="band k-${g.kind} ${groupStyle(g)}" data-member="${esc(g.id)}" style="--gc:${g.color}"><title>${esc(groupTitle(g))}</title>${label}</g>`;
  }
  if (totals.center) s += `<g class="ring-totals" role="group" aria-label="Ring totals">
    <rect x="${cx - totals.width / 2}" y="${cy - totals.height / 2}" width="${totals.width}" height="${totals.height}" rx="6"/>
    <text class="ring-total-rate" x="${cx}" y="${cy - 4}">${esc(totals.output)}</text>
    <text class="ring-total-requests" x="${cx}" y="${cy + 12}">${esc(totals.requests)}</text></g>`;
  for (let p = 0; p < N; p++) {
    const sp = ring.positions[p] || {}, g = owner[p], [x, y] = pt(p);
    const dx = N === 2 ? (p ? 1 : -1) : Math.cos(ang(p)), dy = N === 2 ? 0 : Math.sin(ang(p));
    const side = Math.abs(dy) < .25;
    const hx = x + dx * (side ? 26 : 34), hy = y + dy * 26;
    const cls = ["node", g ? (groupActive(g) ? "busy" : "inactive") + " k-" + g.kind : "idle", g?.state === "serving" ? "serving" : "", groupStyle(g), sp.up === false ? "down" : "", has(sp.up) ? "" : "unknown"].filter(Boolean).join(" ");
    s += `<g class="${cls}" tabindex="0" role="button" aria-label="${esc(`Spark ${p}${sp.name ? ' · ' + sp.name : ''} details`)}" data-position="${p}" data-member="${g ? esc(g.id) : ""}"${g ? ` style="--gc:${g.color}"` : ""}>`
      + `<rect x="${x - 19}" y="${y - 12}" width="38" height="24" rx="4"/>`
      + `<circle class="node-dot" cx="${x - 9}" cy="${y}" r="2.5"/>`
      + `<text class="num" x="${x + 5}" y="${y + 4}">${p}</text>`
      + `<text class="host" x="${hx}" y="${hy + 4}" style="text-anchor:${side ? (dx < 0 ? "end" : "start") : "middle"}">${esc(clip(sp.short || sp.name, side ? 5 : 10))}</text>`
      + (sp.up === false ? `<text class="downtag" x="${hx}" y="${hy + (dy < -.5 ? -9 : 16)}">DOWN</text>` : "") + `</g>`;
  }
  return s + "</svg>";
}
function allocationHtml(ring, members, totals) {
  const groups = ringGroups(ring, members), owner = ringOwners(groups);
  const slots = Array.from({length: ring.size}, (_, p) => {
    const g = owner[p];
    return `<span class="slot ${g ? groupStyle(g) : "dim"}" data-position="${p}" data-member="${g ? esc(g.id) : ""}"${g ? ` style="--gc:${g.color}"` : ""} title="${esc(g ? groupTitle(g) : "Idle")}">${p}</span>`;
  }).join("");
  const serving = groups.filter(g => g.state === "serving" && !g.outline), sizes = [...new Set(serving.map(g => g.size))];
  const count = sizes.length === 1 ? `${serving.length} × TP${sizes[0]}` : serving.map(g => `TP${g.size}`).join(" + ");
  return `<div class="allocation"><span class="allocation-label">SPARK ALLOCATION</span>${slots}</div>`
    + (totals.center ? "" : `<div class="ring-totals" role="group" aria-label="Ring totals"><b>${esc(totals.output)}</b> · ${esc(totals.requests)}</div>`)
    + `<div class="configuration"><b>${esc(count || "No managed group serving")}</b> · ${ring.size === 2 ? "A pair" : "A ring of " + ring.size}</div>`;
}

function groupTitle(g) {
  const where = `${g.ring ? g.ring.name + " " : ""}${positionText(g.positions)}`;
  if (g.kind === "member") {
    const m = g.m, a = m.arc || {};
    return `${m.name} — ${where} · ${m.gpu_job ? "GPU in use · " + gpuSummary(m) : m.model || "no model"}\n`
      + `${a.inferred ? "inferred from " : "from "}${a.source_label || "?"}${a.detail ? " (" + a.detail + ")" : ""}`;
  }
  return `${g.r.label} — ${where} · ${g.kind === "job" ? "collective job without an API" : "containers up, API not answering yet"}`
    + "\n" + (g.r.containers || []).join(", ");
}

// Totals across every ring; with more than one ring each serving size names its ring.
function stripHtml(rings, members) {
  const {serving, tps, tps5, running, waiting} = servingTotals(members);
  const {size, up, busy, idle, down, unknown} = ringCounts(rings, members);
  let kv = null, kvName = "";
  for (const m of serving) if (m.live && has(m.live.kv) && (kv === null || m.live.kv > kv)) { kv = m.live.kv; kvName = m.name; }
  const short = Object.fromEntries(rings.map((r) => [r.id, r.short || r.id]));
  const sizes = serving.map((m) => (m.unmanaged || m.external ? m.layout.label : "TP" + ((m.arc && m.arc.size) || "?")) + (rings.length > 1 && short[m.ring] ? " " + short[m.ring] : "")).join(" · ");
  const tile = (k, v, unit, sub) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}${unit ? `<small>${unit}</small>` : ""}</div><div class="s">${sub}</div></div>`;
  return tile("Serving", serving.length, serving.length === 1 ? "group" : "groups", esc(sizes || "nothing serving"))
    + tile("Output", rate(tps), "tok/s", "5 min avg " + rate(tps5))
    + tile("Requests", int(running), "running", int(waiting) + " waiting" + (perRequest(tps, running) === null ? "" : " · " + rate(perRequest(tps, running)) + " tok/s each"))
    + tile("Sparks up", up, "/ " + size, `${busy} busy · ${idle} idle${down ? ` · <span style="color:var(--bad)">${down} down</span>` : ""}${unknown ? ` · ${unknown} unobserved` : ""}`)
    + tile("KV cache", pct(kv), "", kv === null ? "no serving group" : "highest · " + esc(kvName));
}

function legendHtml(rings, members) {
  const groups = rings.flatMap((ring) => ringGroups(ring, members));
  if (!groups.length) return `<li class="empty">No model deployment is recorded for this fabric. sudo sparkring install records one; sudo sparkring dashboard export updates this page's site file.</li>`;
  return groups.map((g) => {
    const name = (p) => ((g.ring.positions[p] || {}).short) || p;
    const ends = g.positions.length > 1 ? ` · ${name(g.positions[0])} → ${name(g.positions[g.positions.length - 1])}` : ` · ${name(g.positions[0])}`;
    const where = ringTag(g.ring, rings);
    let t1, t2, model, src, right;
    if (g.kind === "member") {
      const m = g.m, a = m.arc || {}, tr = m.transport && m.transport.label;
      t1 = `<span class="mono">${isFlare(m) ? FLAME : ""}${esc(m.name)}</span>`;
      t2 = `${where}${positionText(g.positions)}${esc(ends)}`;
      model = `<span title="${esc(m.model || (m.gpu_job ? gpuSummary(m) : m.name))}">${esc(m.gpu_job ? "GPU in use" : m.model_short || m.model || "—")}</span>`;
      src = m.gpu_job ? esc(gpuSummary(m)) : m.external ? `<span title="${esc("from " + (a.source_label || "?"))}">${esc(m.layout.label)} · ${esc(m.host)}:${esc(m.port)}</span>`
        : `<span title="${esc((a.inferred ? "inferred from " : "from ") + (a.source_label || "?"))}">${m.unmanaged ? esc(m.layout.label) : 'TP' + a.size}${tr ? " · " + esc(tr) : ""}</span>${a.inferred ? ' · <span style="color:var(--warn)">positions guessed</span>' : ""}`;
      right = `<span class="pill p-${esc(m.state || "")}">${esc(m.startup ? startupLabel(m) : m.state_label || "")}</span>`
        + (m.state === "serving" ? `<span class="rate">${rate((m.live || {}).output_tps)} tok/s</span>` : "");
    } else {
      t1 = `<span class="mono">${esc(g.r.label)}</span>`;
      t2 = `${where}${positionText(g.positions)}${esc(ends)}`;
      model = g.kind === "job" ? "SIRCL collective job" : "serving run";
      src = g.kind === "job" ? "no API · from container names" : "containers up · API not answering yet";
      right = `<span class="pill ${g.kind === "job" ? "" : "p-not_ready"}">${g.kind === "job" ? "GPU in use" : "Starting"}</span>`;
    }
    return `<li class="k-${g.kind} ${groupStyle(g)}" data-member="${esc(g.id)}" style="--gc:${g.color}"><span class="sw"></span>`
      + `<div class="col"><div class="t1">${t1}</div><div class="t2">${t2}</div></div>`
      + `<div class="col mid"><div class="t1">${model}</div><div class="t2">${src}</div></div>`
      + `<div class="right">${right}</div></li>`;
  }).join("");
}

// Only problems are shown here: a fabric document or site file that cannot be used, a paused
// collector and this Spark's host-agent findings.
function ringNote(rings, topology) {
  const bits = [];
  if (topology && topology.detail) bits.push(`<span class="warnword">Records</span>: ${esc(topology.detail)}`);
  const c = data.collector || {};
  if (c.quiet) bits.push('<span class="warnword">Paused</span>: sparkring dashboard quiet is on; no request is sent');
  const n = data.node || {};
  if (n.state && !["network-configured", "existing-network-verified"].includes(n.state))
    bits.push(`<span class="warnword">${esc(n.hostname || "This Spark")}</span>: ${esc(n.state)}${n.error ? " · " + esc(n.error) : ""}${n.next_action ? " · next: " + esc(n.next_action) : ""}`);
  for (const w of n.warnings || []) bits.push(esc(w));
  return bits.join(" · ");
}

function renderRings(rings, members, now) {
  const panel = $("ringpanel");
  if (!rings.length) { setHidden(panel, true); return; }
  setHidden(panel, false);
  panel.classList.toggle("multi", rings.length > 1);
  const viz = $("ringviz");
  const columns = String(Math.min(rings.length, 2));
  if (viz.style.getPropertyValue("--rings") !== columns) viz.style.setProperty("--rings", columns);
  const svg = rings.map(r => {
    const labels = ringLabels(ringGroups(r, members), r.size, 200, 190), totals = ringTotalsLayout(r, members, labels);
    return `<figure class="ringfig" data-ring="${esc(r.id)}">${ringCaption(r)}${ringSvg(r, members, now, labels, totals)}${allocationHtml(r, members, totals)}</figure>`;
  }).join("");
  patch(viz, svg);
  patch($("strip"), stripHtml(rings, members));
  patch($("legend"), legendHtml(rings, members));
  patch($("ringnote"), ringNote(rings, data.topology));
  const disc = rings[0].discovery || {}, total = rings.reduce((a, r) => a + (r.size || 0), 0);
  const name = rings.length === 1 ? rings[0].name : "SparkRing";
  text($("ring-name"), name);
  document.title = name;
  text($("ringtitle"), rings.length === 1 ? `${name} · ${rings[0].closed === false ? "line" : "ring"} of ${rings[0].size}` : "Groups on the rings");
  patch($("ringmeta"), (rings.length > 1 ? `${rings.length} rings · ${sparkCount(total)}` : `${esc(rings[0].name)} · ${sparkCount(rings[0].size)}`)
    + (disc.at ? ` · checked <span data-age="${disc.at}">${dur(now - disc.at)}</span> ago` : ""));
}

// One card reads the same status snapshot as the ring; interaction never fetches.
let sparkAnchor = null, sparkPinned = false, sparkLeave = null;
function sparkDetails(ring, position, member) {
  const sp = ring.positions.find(p => p.position === position) || {};
  const startup = member?.spark_startup || member?.startup;
  const rank = startup?.ranks?.find(r => r.position === position);
  const worker = member?.nodes?.find(n => n.node === sp.name);
  const container = member?.containers?.find(c => c.position === position);
  const name = member?.sparks?.find(p => p.position === position)?.container || container?.name;
  const cached = sp.containers?.find(c => c.name === name);
  const rows = [];
  const known = v => has(v) && v !== "" && String(v).toLowerCase() !== "unknown";
  const add = (label, value) => { if (known(value)) rows.push(`<dt>${esc(label)}</dt><dd>${esc(value)}</dd>`); };
  add("Address", sp.address);
  add("Position", position);
  add("Group", member?.name);
  add("Model", member?.model);
  add("Rank", rank?.rank ?? worker?.rank ?? container?.node_rank);
  const tp = member?.layout?.tp ?? member?.settings?.tensor_parallel_size;
  const dcp = member?.layout?.dcp ?? member?.settings?.decode_context_parallel_size;
  add("Parallel", [known(tp) ? `TP${Math.round(tp)}` : "", known(dcp) ? `DCP${Math.round(dcp)}` : ""].filter(Boolean).join(" / "));
  add("State", rank?.phase === "failed" ? startupLabel({startup: rank}) : member?.state === "serving" ? "Serving"
    : rank ? startupLabel({startup: rank}) : null);
  add("Container", (rank ? [rank.container_state, rank.health] : [cached?.state, cached?.health]).filter(known).join(" · "));
  if (rank?.phase === "failed") add("Error", rank.error?.trim().split(/\r?\n/).pop());
  const gpu = sp.gpu || {};
  if (Number.isFinite(gpu.memory_used_bytes) && Number.isFinite(gpu.memory_total_bytes))
    add("GPU memory", `${Math.round(gpu.memory_used_bytes / 1e9)} / ${Math.round(gpu.memory_total_bytes / 1e9)} GB`);
  if (Number.isFinite(gpu.temperature_c)) add("GPU temp", `${Math.round(gpu.temperature_c)} °C`);
  for (const id of ["0", "1"]) {
    const port = sp.ports?.[id];
    if (!port) continue;
    const peer = port.peer, bits = [];
    if (has(port.cable)) bits.push(`Cable ${port.cable}${has(peer?.position) ? ` → Spark ${peer.position} port ${peer.port}` : ""}`);
    else if (port.cable === null) bits.push("Uncabled");
    for (const nic of Object.values(port.functions || {})) {
      const link = sp.links?.find(l => l.netdev === nic.netdev);
      const state = [typeof link?.carrier === "boolean" ? `carrier ${link.carrier ? "up" : "down"}` : "",
        known(link?.operstate) ? link.operstate : ""].filter(Boolean).join(" · ");
      if (state) bits.push(`${nic.netdev}: ${state}`);
    }
    add(`Port ${id}`, bits.join("\n"));
  }
  // Cache age is independent of the viewer's faster API and startup samples.
  const updated = [rank?.at || (rank && startup?.at), member?.live?.read_at].filter(Number.isFinite);
  const at = updated.length ? Math.max(...updated) : data?.generated_at;
  if (Number.isFinite(at)) add("Updated", new Date(at * 1000).toLocaleString());
  if (Number.isFinite(sp.observed_at)) add("Node cache", new Date(sp.observed_at * 1000).toLocaleString());
  return `<h3 id="spark-details-title">${esc(known(sp.name) ? sp.name : `Spark ${position}`)}</h3><dl>${rows.join("")}</dl>`;
}
function closeSpark() {
  clearTimeout(sparkLeave);
  sparkAnchor?.removeAttribute("aria-describedby");
  sparkAnchor = null; sparkPinned = false;
  setHidden($("spark-details"), true);
}
function positionSpark() {
  if (!sparkAnchor?.isConnected) { closeSpark(); return; }
  const card = $("spark-details"), box = sparkAnchor.getBoundingClientRect();
  const viewport = window.visualViewport;
  const left = viewport?.offsetLeft || 0, top = viewport?.offsetTop || 0;
  const width = viewport?.width || innerWidth, height = viewport?.height || innerHeight;
  const above = Math.max(0, Math.min(height - 16, box.top - top - 16));
  const below = Math.max(0, Math.min(height - 16, top + height - box.bottom - 16));
  card.style.maxWidth = `${width - 16}px`;
  // Keep the trigger exposed so a second tap can close the card, even in landscape.
  card.style.maxHeight = `${Math.max(above, below, 80)}px`;
  const size = card.getBoundingClientRect();
  card.style.left = `${Math.max(left + 8, Math.min(box.right + 10, left + width - size.width - 8))}px`;
  const y = box.bottom + 8 + size.height <= top + height - 8 ? box.bottom + 8 : box.top - size.height - 8;
  card.style.top = `${Math.max(top + 8, Math.min(y, top + height - size.height - 8))}px`;
}
function refreshSpark() {
  if (!sparkAnchor) return;
  if (!sparkAnchor.isConnected) { closeSpark(); return; }
  const ring = ringsOf(data).find(r => String(r.id) === sparkAnchor.closest("[data-ring]").dataset.ring);
  if (!ring) { closeSpark(); return; }
  const members = (data.groups || []).flatMap(g => g.members || []);
  const member = members.find(m => m.id === sparkAnchor.dataset.member);
  const card = $("spark-details");
  card.style.setProperty("--gc", member ? memberColor(member) : "var(--line)");
  patch(card, sparkDetails(ring, Number(sparkAnchor.dataset.position), member));
  attr(sparkAnchor, "aria-describedby", "spark-details");
  setHidden(card, false); positionSpark();
}
function openSpark(node, pin = false) {
  clearTimeout(sparkLeave);
  if (sparkAnchor !== node) { sparkAnchor?.removeAttribute("aria-describedby"); sparkPinned = false; }
  sparkAnchor = node; sparkPinned ||= pin; refreshSpark();
}
function leaveSpark() {
  clearTimeout(sparkLeave);
  sparkLeave = setTimeout(() => {
    if (!sparkPinned && document.activeElement !== sparkAnchor && !$("spark-details").matches(":hover")) closeSpark();
  }, 150);
}

function initRingEvents() {
  $("ringviz").addEventListener("pointerover", e => {
    const node = e.target.closest(".node");
    if (node && e.pointerType !== "touch" && !node.contains(e.relatedTarget)) openSpark(node);
  });
  $("ringviz").addEventListener("pointerout", e => {
    const node = e.target.closest(".node");
    if (node && !node.contains(e.relatedTarget)) leaveSpark();
  });
  $("ringviz").addEventListener("focusin", e => { const node = e.target.closest(".node"); if (node) openSpark(node); });
  $("ringviz").addEventListener("focusout", leaveSpark);
  $("spark-details").addEventListener("pointerenter", () => clearTimeout(sparkLeave));
  $("spark-details").addEventListener("pointerleave", leaveSpark);
  $("ringviz").addEventListener("click", e => {
    const node = e.target.closest(".node");
    if (node) { if (sparkAnchor === node && sparkPinned) closeSpark(); else openSpark(node, true); }
  });
  $("ringviz").addEventListener("keydown", e => {
    const node = e.target.closest(".node");
    if (node && ["Enter", " "].includes(e.key)) { e.preventDefault(); node.dispatchEvent(new MouseEvent("click", {bubbles: true})); }
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape") closeSpark(); });
  document.addEventListener("pointerdown", e => {
    if (!e.target.closest("#spark-details, #ringviz .node")) closeSpark();
  });
  window.addEventListener("resize", () => { if (sparkAnchor) positionSpark(); });
  window.addEventListener("scroll", () => { if (sparkAnchor) positionSpark(); }, true);
  window.visualViewport?.addEventListener("resize", () => { if (sparkAnchor) positionSpark(); });
}

function applyHighlight() {
  for (const el of document.querySelectorAll("[data-member]")) {
    const id = el.dataset.member;
    el.classList.toggle("hot", !!id && id === hoverId);
    el.classList.toggle("sel", !!id && id === selectedId);
  }
}

function selectGroup(id) {
  selectedId = id && id !== selectedId ? id : null;
  applyHighlight();
  if (!selectedId) return;
  const card = [...document.querySelectorAll("article.card")].find((c) => c.dataset.member === selectedId);
  if (!card) return;
  const top = card.getBoundingClientRect().top;
  if (top < 0 || top > innerHeight * 0.55) {
    card.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  }
}

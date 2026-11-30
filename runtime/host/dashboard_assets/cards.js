// -- cards ---------------------------------------------------------------------------------
const tokfmt = (n) => !has(n) ? null : n >= 1e6 ? int(n / 1e6) + "M"
  : n >= 1e3 ? Math.round(n / 1e3) + "k" : String(Math.round(n));

function tiles(s) {
  const l = s.live || {}, max = s.capacity?.max_num_seqs || s.settings?.max_num_seqs;
  return `<div class="tiles">
    <div class="tile"><div class="k">Output tok/s</div><div class="v">${rate(l.output_tps)}</div></div>
    <div class="tile"><div class="k">Prefill tok/s</div><div class="v">${rate(l.prefill_tps)}</div></div>
    <div class="tile"><div class="k">Requests <span class="muted">running / max</span></div><div class="v">${int(l.running)} / ${int(max)}</div></div>
    <div class="tile"><div class="k">KV in use <span class="muted">% of tokens</span></div><div class="v">${pct(l.kv)}</div></div>
  </div>`;
}
function metricDetails(s) {
  const l = s.live || {};
  return `<p>Output ${rate(l.output_tps)} tok/s · Prefill ${rate(l.prefill_tps)} tok/s · ${one(l.steps_ps)} steps/s · ${acceptancePct(l.acceptance)} draft acceptance · Requests ${int(l.running)} running · KV ${pct(l.kv)} of tokens in use</p><p>Output 5 min avg ${rate(l.output_tps_5m)} tok/s · Prefill interval ${l.source === "plugin" ? "exact" : "approximate"} · ${int(l.waiting)} requests waiting · Draft ${one(l.accept_length_5m)} tok/step (last 5 min) ? Sample time ${has(l.read_at) ? esc(clock(l.read_at)) : "unknown"}</p>`;
}
function sampleSource(s, now) {
  const l = s.live || {};
  return `<span class="source muted">${l.source === "plugin" ? "plugin" : "/metrics"} · sample ${has(l.read_at)
    ? `<span data-age="${l.read_at}">${dur(now - l.read_at)}</span> ago` : "unknown"}</span>`;
}

function sparks(s) {
  const nodes = {};
  for (const n of s.nodes || []) if (n.node) nodes[n.node] = n;
  return `<div class="sparks">${(s.sparks || []).map((p) => {
    const n = nodes[p.name], cls = p.up === true ? "up" : p.up === false ? "down" : "";
    let detail = p.up === false ? "unreachable" : "";
    if (n && p.up !== false) {
      detail = [has(n.memory_available) ? gb(n.memory_available) + " RAM free" : "",
                has(n.disk_available) ? gb(n.disk_available) + " disk free" : ""].filter(Boolean).join(" · ");
    }
    const pos = has(p.position) ? `<span class="pos">${esc(p.position)}</span>` : "";
    return `<span class="chip ${cls}" title="${esc(p.address)}"><span class="dot"></span>${pos}${esc(p.name)}${detail ? `<span class="detail">${esc(detail)}</span>` : ""}</span>`;
  }).join("")}</div>`;
}

function settings(s) {
  const t = s.settings, cap = s.capacity || {};
  if (!t && !Object.keys(cap).length) return "";
  const kvBits = [];
  if (cap.kv_bytes || (t && t.kv_cache_memory_bytes)) kvBits.push(gb(cap.kv_bytes || t.kv_cache_memory_bytes));
  if (cap.kv_tokens) kvBits.push("≈ " + tokfmt(cap.kv_tokens) + " tok");
  if (cap.concurrency !== null && cap.concurrency !== undefined)
    kvBits.push(small(cap.concurrency) + "× full-ctx reqs");
  const media = cap.mm ? Object.entries(cap.mm).map(([k, v]) => v + " " + k + (v === 1 ? "" : "s")).join(" · ") : null;
  // Images with runtime-status 0.3.6 and later report the transport carrying the TP collectives
  // (tr.collective, with SIRCL's version); for older images the label is inferred from the TP
  // group's backend facts. tr.label is the transport's display name, such as "RoCEnante (b12x)".
  // The image's b12x bundle (tr.bundle) names what the image carries, whichever transport runs,
  // so the page shows only the transport; the status JSON keeps the bundle.
  const tr = s.transport || {};
  const transport = !tr.label ? null : tr.collective
    ? tr.label + (tr.sircl_version ? " " + tr.sircl_version : "")
    : tr.label + (tr.nccl === false ? " · NCCL off" : "");
  const rows = [
    ["Context", has(cap.max_model_len || s.max_model_len) ? int(cap.max_model_len || s.max_model_len) + " tokens" : null],
    ["Max concurrent", has(cap.max_num_seqs || (t && t.max_num_seqs)) ? (cap.max_num_seqs || t.max_num_seqs) + " seqs" : null],
    ["Batch tokens", t && has(t.max_num_batched_tokens) ? int(t.max_num_batched_tokens) : null],
    ["KV budget", kvBits.length ? kvBits.join(" · ") : null],
    ["KV cache type", t ? t.cache_dtype : null],
    ["Media / request", media],
    ["GPU mem target", has(cap.gpu_memory_utilization) ? Math.round(cap.gpu_memory_utilization * 100) + "%" : null],
    ["Draft", t && t.speculative_method ? t.speculative_method + (t.num_speculative_tokens ? " × " + t.num_speculative_tokens : "") : null],
    ["Reasoning parser", t ? t.reasoning_parser : null],
    ["Tool parser", t ? t.tool_call_parser : null],
    ["Chat defaults", t && t.default_chat_template_kwargs ? (typeof t.default_chat_template_kwargs === "string"
      ? t.default_chat_template_kwargs : JSON.stringify(t.default_chat_template_kwargs)) : null],
    ["Quantization", t ? t.quantization : null],
    ["Tensor parallel", t ? t.tensor_parallel_size : null],
    ["Collective transport", transport],
    ["Image", s.image],
  ].filter((r) => has(r[1]) && r[1] !== "");
  return `<dl>${rows.map((r) => `<div><dt>${esc(r[0])}</dt><dd>${esc(r[1])}</dd></div>`).join("")}</dl>`;
}

// The recovery timer on Node A checks the active model about once a minute and records its
// finding; the dashboard shows that record and sends no check of its own.
function recoveryLine(s, now) {
  const r = s.recovery;
  if (!r || !r.summary) return "";
  const age = has(r.checked_at) ? ` · checked <span data-age="${r.checked_at}">${dur(now - r.checked_at)}</span> ago` : "";
  const cls = r.state && r.state !== "serving" ? ' style="color:var(--warn)"' : "";
  return `<p class="down-note"${cls}>Recovery check: ${esc(r.summary)}${age}${r.next_action ? " · next: " + esc(r.next_action) : ""}</p>`;
}

function totals(s, now) {
  const t = s.totals || {}, f = t.finished || {}, l = s.live || {};
  const done = (f.stop || 0) + (f.length || 0);
  const parts = [`<b>${int(done)}</b> requests done`,
    `<b>${int(f.error || 0)}</b> failed`, `<b>${int(f.abort || 0)}</b> cancelled`,
    `<b>${int(t.preemptions || 0)}</b> preempted`,
    `first token <b>${small(l.ttft_5m, 1)} s</b> avg (${esc(l.source || "/metrics")})`,
    `prefix cache <b>${pct(l.prefix_hit_5m)}</b> hits (/metrics)`,
    `<b>${int(s.workers?.received)} of ${int(s.workers?.expected)}</b> ranks reporting`];
  return `<div class="totals">${parts.map(p => `<span>${p}</span>`).join("")}</div>`;
}

// -- logs on demand ---------------------------------------------------------------------
// The dashboard reads no log: it holds no SSH key and no Docker access. The panel shows the
// commands that print the head container's log, for the operator to run on that Spark.
function logsPanel(s) {
  const l = s.logs || {};
  if (!l.enabled || !(l.commands || []).length) return "";
  return `<details class="logs"><summary>Logs <span class="muted">run on ${esc(l.host || "the head Spark")}</span></summary>
    <div class="logcmds">${l.commands.map((c) => `<div class="endpoint"><code>${esc(c)}</code><button class="copy" type="button" data-copy="${esc(c)}">Copy</button></div>`).join("")}</div>
  </details>`;
}

function unmanagedFacts(s) {
  const f = s.launch || {}, flare = isFlare(s);
  // A fact the page could not read is left out, never named, as the Spark details are:
  // a GPU compute job shows the container's identity alone, and a Flare process lists
  // only the rank, rendezvous, served name and API its launch declared.
  const known = v => has(v) && v !== "" && String(v).toLowerCase() !== "unknown";
  const tell = (...parts) => parts.filter(Boolean).join(" · ");
  const rendezvous = c => !known(c.master_addr) ? (known(c.master_port) ? "master port " + esc(c.master_port) : "")
    : "master " + esc(c.master_addr) + (known(c.master_port) ? ":" + esc(c.master_port) : "");
  const api = c => c.headless ? "headless" : !known(c.api_port) ? ""
    : known(c.api_bind) ? "API " + esc(c.api_bind) + ":" + esc(c.api_port) : "API port " + esc(c.api_port);
  const rank = c => known(c.node_rank) ? "node rank " + esc(c.node_rank) : "";
  const lines = c => {
    const identity = tell(`position ${c.position}: ${esc(c.name)}`,
                          flare ? "flare process" : known(c.image) ? esc(c.image) : "",
                          known(c.image_id) ? esc(c.image_id) : "");
    if (flare) {
      return [identity, tell("engine flare", known(c.served_model) ? "served name " + esc(c.served_model) : "", rank(c)),
              tell(rendezvous(c), api(c))];
    }
    return s.gpu_job ? [identity] : [identity,
      tell(known(c.engine) ? esc(c.engine) : "", known(c.served_model) ? "served name " + esc(c.served_model) : "",
           rank(c), known(c.nnodes) ? `${esc(c.nnodes)} node${c.nnodes === 1 ? "" : "s"}` : ""),
      tell(esc(parallelism(c)), rendezvous(c), api(c))];
  };
  const summary = s.gpu_job ? "" : flare
    ? tell(esc(s.layout.label), "flare process", known(f.served_model) ? esc(f.served_model) : "")
    : tell(esc(s.layout.label), known(f.engine) ? esc(f.engine) : "",
           known(f.image_id) ? "image " + esc(f.image_id) : "");
  return `<p class="down-note">${esc(s.ownership_label)}</p>
    ${s.group_note ? `<p class="down-note">${esc(s.group_note)}</p>` : ""}
    ${s.api_local ? `<p class="down-note">The API is bound to loopback on the head Spark, so this page cannot read live counters. Start it with <code>--host 0.0.0.0</code> to show them.</p>` : ""}
    ${summary ? `<p>${summary}</p>` : ""}
    <details class="launch-facts"><summary>${flare ? "Process" : "Container"} launch facts and install records</summary>
    ${(s.containers || []).map(c => `<p>${lines(c).filter(Boolean).join("<br>")}</p>`).join("")}
    ${(s.stopped_records || []).map(r => `<p>Stopped install record: ${esc(r.id)} · ${esc(r.model)} · ${esc(positionText(r.positions))}</p>`).join("")}
    </details>`;
}

function card(s, now) {
  if (s.external) return externalCard(s, now);
  const st = s.state || "checking", serving = st === "serving";
  const since = s.state_since ? "for " + dur(now - s.state_since) : "";
  const layout = s.layout || {}, arc = s.arc;
  const gc = arc ? memberColor(s) : null;
  let sub = sparkCount(layout.count ?? (s.sparks || []).length);
  if (serving && layout.label) sub = `${esc(layout.label)} · ${sub}`;
  else if (st === "idle") sub = `${esc(layout.label || sub)} · not deployed`;
  if (s.head && s.head.port) sub += ` · API on ${esc(s.head.name)}:${esc(s.head.port)}`;
  if (s.profile) sub += ` · ${esc(s.profile)}`;
  let model;
  if (s.gpu_job) model = esc("GPU in use · " + gpuSummary(s));
  else if (!s.model) model = '<span class="muted">No model seen yet</span>';
  else if (serving || s.unmanaged) model = esc(s.model);
  else model = `<span class="muted">${s.startup ? "Model:" : "Last served:"}</span> ${esc(s.model)}`;
  const note = (arc ? {
    not_ready: "The API port is open but the model isn't answering yet. It is probably still starting.",
    stopped: "Nothing listens on this deployment's API port: its model is stopped or still loading.",
    offline: "The head Spark does not answer on its API address.",
    idle: "Another deployment on an overlapping set of Sparks serves on this port.",
  } : {
    idle: "Another profile of this ring is using it right now.",
    not_ready: "The API port is open but the model isn't answering yet. It is probably still starting.",
    stopped: "The head node is up, but this profile isn't serving.",
    offline: "This profile's head node doesn't answer on the network.",
  })[st];
  const tags = [];
  if (arc) {
    const rings = ringsOf(data), ring = rings.find((r) => r.id === s.ring);
    if (rings.length > 1 && ring) tags.push(`<span class="tag" title="${esc(ring.name)}">${esc(ring.short || ring.id)} ring</span>`);
    if (s.transport && s.transport.label) tags.push(`<span class="tag">${esc(s.transport.label)}</span>`);
    tags.push(`<span class="tag arc" title="${esc((arc.inferred ? "inferred from " : "from ") + arc.source_label)}">${esc(positionText(arc.positions))}</span>`);
    if (arc.inferred) tags.push(`<span class="tag warn" title="${esc("placed forward from the head using the " + arc.source_label + (arc.detail ? "; " + arc.detail : ""))}">inferred</span>`);
  }
  const sizes = s.unmanaged ? layout.label : parallelism({tp: s.settings?.tensor_parallel_size || layout.tp, dcp: s.settings?.decode_context_parallel_size || layout.dcp}) || layout.label;
  const endpoint = serving && s.endpoint ? `<span class="endpoint"><code>${esc(s.endpoint)}</code><button class="copy" type="button" data-copy="${esc(s.endpoint)}">Copy</button></span>` : "";
  const start = !serving && !s.startup && !s.unmanaged && s.start_command
    ? `<span class="endpoint start-command"><code>${esc(s.start_command)}</code><button class="copy" type="button" data-copy="${esc(s.start_command)}" aria-label="Copy start command for ${esc(s.name)}">Copy</button></span>` : "";
  const r = s.recovery, recovery = !r ? "" : r.enabled === false ? "recovery off" : r.state === "serving" ? "recovery ok" : "recovery " + (r.state || "unknown");
  const recoveryChip = recovery ? `<span class="tag recovery-chip" title="${esc(r.summary || recovery)}">${esc(recovery)}${has(r.checked_at) ? " · " + esc(dur(now - r.checked_at).split(" ").slice(0, 2).join(" ")) + " ago" : ""}</span>` : "";
  const thinking = s.thinking ? `<div class="thinking muted">Thinking: ${esc(s.thinking)}</div>` : "";
  const modelText = s.name === s.model && !s.gpu_job ? (serving ? "" : `<span class="model muted">Last served: same model</span>`) : `<span class="model">${model}</span>`;
  const open = !folded.has(s.id);
  return `<article class="card st-${esc(st)}${serving ? "" : " inactive"}${gc ? " ringed" : ""}${s.unmanaged || s.gpu_job ? " outline" : ""}${isFlare(s) ? " flare" : ""}${open ? "" : " collapsed"}" data-member="${esc(s.id)}"${gc ? ` style="--gc:${gc}"` : ""}>
    <div class="head">
      ${foldButton(s.id, s.name)}<span class="name"><span class="${arc ? "run" : ""}">${esc(s.name)}</span></span>
      ${serving ? modelText + (sizes ? `<span class="tag">${esc(sizes)}</span>` : "") : ""}
      ${tags.join("")}
      <span class="state"><span class="pill p-${esc(st)}">${esc(s.startup ? startupLabel(s) : s.state_label)}</span><span class="since" data-age="${s.state_since || 0}" data-prefix="for ">${esc(since)}</span></span>
      ${s.metrics_problem ? `<span class="tag warn" title="${esc(s.metrics_problem)}">Metrics unavailable</span>` : ""}
      ${!serving ? modelText : ""}${endpoint}${start}${recoveryChip}
    </div>${open ? `
    ${startupDetails(s)}
    ${s.metrics_problem ? `<p class="down-note" role="status">${esc(s.metrics_problem)}</p>` : ""}
    ${serving ? thinking + tiles(s) + `<div class="secondary muted">${one(s.live?.steps_ps)} steps/s · ${acceptancePct(s.live?.acceptance)} draft acceptance${has(s.live?.accepted_per_step) ? ` · ${acceptedStep(s.live.accepted_per_step)} accepted tok/step` : ""} · ${sampleSource(s, now)}</div>` + charts(s) + sparks(s) : ""}
    <details class="card-details"><summary>Details</summary><div class="detail-body">
      <div class="sub">${sub}</div>
      ${!serving ? thinking + sparks(s) : ""}
      ${s.thinking && s.thinking_provenance ? `<details class="thinking-details"><summary>Thinking details</summary><p>${esc(s.thinking_provenance)}</p></details>` : ""}
      ${s.details_url || serving ? `<div class="endpoint">${s.details_url ? `<a href="${esc(s.details_url)}" target="_blank" rel="noopener" title="The model's own status page. While it is open it asks every worker for a report every 5 s, through the engine.">Model status</a>` : ""}${serving ? `<button class="copy reread" type="button" data-model="${esc(s.id)}">Re-read settings</button>` : ""}</div>` : ""}
      ${note ? `<p class="down-note">${esc(note)}</p>` : ""}
      ${s.unmanaged ? unmanagedFacts(s) : ""}
      ${recoveryLine(s, now)}${settings(s)}${metricDetails(s)}${totals(s, now)}${logsPanel(s)}
      ${data.manage && arc && !s.unmanaged ? `<div class="actions">${[["install", "Install / swap"], ["down", "Down"], ["restart", "Restart"], ["recovery-on", "Recovery on"], ["recovery-off", "Recovery off"], ["logs", "Follow logs"]].map(([action, title]) => `<button class="copy" type="button" data-action="${action}" data-on="${esc(arc.positions.join(','))}" data-profile="${esc(s.profile || '')}">${title}</button>`).join('')}</div>` : ""}
    </div></details>` : ""}
  </article>`;
}

function externalCard(e, now) {
  const st = e.state || "checking", serving = st === "serving", s = e.stats || {};
  const kind = e.kind === "flare" ? "Flare" : "OpenAI API", flare = e.kind === "flare";
  const gc = e.arc ? memberColor(e) : null;
  const spark = e.head && e.head.name ? `${esc(e.head.name)} · ` : "";
  const where = e.arc ? `<span class="tag arc">${esc(positionText(e.arc.positions))}</span>` : "";
  const open = !folded.has(e.id);
  const model = e.model ? esc(e.model) : '<span class="muted">No model seen yet</span>';
  const note = ({
    stopped: "Nothing listens on this endpoint's port.",
    offline: "The host does not answer on the network.",
    not_ready: "The port is open but the server isn't answering its metrics yet.",
  })[st];
  const endpoint = serving ? `<span class="endpoint"><code>${esc(e.endpoint)}</code><button class="copy" type="button" data-copy="${esc(e.endpoint)}" aria-label="Copy endpoint">Copy</button></span>` : "";
  const tiles = serving ? `<div class="tiles">
    <div class="tile"><div class="k">Output tok/s</div><div class="v">${rate(s.output_tps)}</div></div>
    <div class="tile"><div class="k">Tokens <span class="muted">last minute</span></div><div class="v">${int(s.tokens_last_minute)}</div></div>
    <div class="tile"><div class="k">Requests <span class="muted">running / max</span></div><div class="v">${int(s.active_requests)} / ${int(s.request_capacity)}</div></div>
    <div class="tile"><div class="k">KV in use <span class="muted">% of tokens</span></div><div class="v">${pct(s.kv_in_use)}</div></div>
  </div>` : "";
  const line = serving ? `<div class="secondary muted">${has(s.uptime_seconds) ? "up " + dur(s.uptime_seconds) + " · " : ""}${int(s.requests_completed)} requests completed${has(s.requests_failed) && s.requests_failed ? " · " + int(s.requests_failed) + " failed" : ""}${has(s.draft_acceptance) ? " · " + pct(s.draft_acceptance) + " draft acceptance" : ""}</div>` : "";
  const details = serving ? `<p>${int(s.generated_tokens)} tokens generated · ${int(s.prefill_tokens)} prefilled · ${int(s.pending_requests)} pending${has(s.kv_tokens_total) ? ` · KV ${int(s.kv_tokens_total)} tokens${has(s.kv_tokens_cached) ? `, ${int(s.kv_tokens_cached)} cached` : ""}` : ""}${has(s.row_cache_hit_rate) ? ` · embedding row cache ${pct(s.row_cache_hit_rate)} hits` : ""}${has(s.prefix_hit_rate) ? ` · prefix cache ${pct(s.prefix_hit_rate)} hits` : ""}</p>` : "";
  return `<article class="card st-${esc(st)}${serving ? "" : " inactive"}${gc ? " ringed" : ""}${flare ? " flare" : ""}${open ? "" : " collapsed"}" data-member="${esc(e.id)}"${gc ? ` style="--gc:${gc}"` : ""}>
    <div class="head">
      ${foldButton(e.id, e.label)}<span class="name">${flare ? FLAME : ""}${esc(e.label)}</span>
      ${serving ? `<span class="model">${model}</span>` : ""}
      <span class="tag${flare ? " flare" : ""}">${flare ? FLAME : ""}${esc(kind)}</span>${where}
      <span class="state"><span class="pill p-${esc(st)}">${esc(e.state_label || "Checking")}</span><span class="since" data-age="${e.state_since || 0}">${e.state_since ? "for " + dur(now - e.state_since) : ""}</span></span>
      ${e.metrics_problem ? `<span class="tag warn" title="${esc(e.metrics_problem)}">Metrics unavailable</span>` : ""}
      ${!serving ? `<span class="model">${model}</span>` : ""}${endpoint}
    </div>${open ? `
    <div class="sub">${spark}${esc(kind)} at <span class="mono">${esc(e.host)}:${esc(e.port)}</span>${has(e.max_model_len) ? ` · ${int(e.max_model_len)}-token context` : ""}</div>
    ${e.metrics_problem ? `<p class="down-note" role="status">${esc(e.metrics_problem)}</p>` : ""}
    ${tiles}${line}
    <details class="card-details"><summary>Details</summary><div class="detail-body">
      <div class="sub">${esc(kind)} at ${esc(e.host)}:${esc(e.port)}${e.root ? ` · ${esc(e.root)}` : ""}${e.metrics_url ? ` · metrics ${esc(e.metrics_url)}` : ""}</div>
      ${note ? `<p class="down-note">${esc(note)}</p>` : ""}
      ${details}
      ${(e.stopped_records || []).map(r => `<p>Stopped install record: ${esc(r.id)} · ${esc(r.model)} · ${esc(positionText(r.positions))}</p>`).join("")}
      <p class="muted">Not installed by SparkRing: no automatic recovery, no install record. The page reads its /metrics and /v1/models only.</p>
    </div></details>` : ""}
  </article>`;
}

function renderExternal(list, now) {
  const section = $("external-section");
  setHidden(section, !list.length);
  if (!list.length) return;
  const n = list.filter((e) => e.state === "serving").length;
  text($("external-meta"), `${n} of ${list.length} serving · served outside the installer; read-only`);
  patch($("external"), list.map((e) => externalCard(e, now)).join(""));
}

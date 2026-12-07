"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const secs = (n) => (typeof n === "number" ? (n < 10 ? n.toFixed(2) : n.toFixed(1)) + " s" : "—");
const tps = (n) => (typeof n === "number" ? n.toFixed(1) : "—");
const int = (n) => (typeof n === "number" ? n.toLocaleString() : "—");
const clock = (t) => new Date(t * 1000).toLocaleTimeString();
const DONE = ["completed", "error", "disconnected", "aborted"];
const active = (r) => !DONE.includes(r.state);

let data = null, samples = [], lastSample = 0, selected = null, detail = null, pane = "input", listStamp = "";

async function api(method, url) {
  const r = await fetch(url, { method, cache: "no-store" });
  const text = await r.text();
  let v; try { v = JSON.parse(text); } catch { v = text; }
  if (!r.ok) throw new Error((v && v.error) || text || r.statusText);
  return v;
}
function text(sel, v) { const el = $(sel); const s = String(v); if (el.textContent !== s) el.textContent = s; }

// ---------------- charts (single series each, so no legend: the title names it) ----------------
const NS = "http://www.w3.org/2000/svg";
const niceMax = (v) => { if (!(v > 0)) return 1; const p = 10 ** Math.floor(Math.log10(v)); const m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; };

function chart(id, points, opts) {
  const host = $(`#${id} .plot`);
  const W = host.clientWidth || 300, H = 140, L = 38, R = 8, T = 8, B = 20;
  const pts = points.filter((p) => typeof p.y === "number");
  if (!pts.length) { host.innerHTML = `<div class="plot-empty">${esc(opts.empty || "No data yet")}</div>`; host._pts = null; return; }
  const x0 = opts.x0 ?? Math.min(...pts.map((p) => p.x)), x1 = opts.x1 ?? Math.max(...pts.map((p) => p.x));
  const yMax = opts.yMax ?? niceMax(Math.max(...pts.map((p) => p.y)) * 1.1);
  const sx = (x) => L + (x1 > x0 ? ((x - x0) / (x1 - x0)) * (W - L - R) : (W - L - R) / 2);
  const sy = (y) => T + (1 - Math.min(y, yMax) / yMax) * (H - T - B);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(opts.label)}">`;
  for (const f of [0, 0.5, 1]) {
    const y = sy(yMax * f);
    s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y}" y2="${y}"/><text class="axis" x="${L - 6}" y="${y + 3.5}" text-anchor="end">${+(yMax * f).toFixed(yMax < 10 ? 1 : 0)}</text>`;
  }
  s += `<text class="axis" x="${L}" y="${H - 5}">${esc(opts.xLabel(x0))}</text><text class="axis" x="${W - R}" y="${H - 5}" text-anchor="end">${esc(opts.xLabel(x1))}</text>`;
  if (opts.area) s += `<path class="area" d="M${sx(pts[0].x)},${sy(0)} ${pts.map((p) => `L${sx(p.x)},${sy(p.y)}`).join(" ")} L${sx(pts.at(-1).x)},${sy(0)}Z"/>`;
  if (pts.length > 1) s += `<polyline class="line" points="${pts.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")}"/>`;
  if (opts.dots) s += pts.map((p) => `<circle class="pt${p.bad ? " bad" : ""}" cx="${sx(p.x)}" cy="${sy(p.y)}" r="4"/>`).join("");
  s += `<line class="cross" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/><circle class="hover" r="5" visibility="hidden"/></svg>`;
  host.innerHTML = s;
  host._pts = pts.map((p) => ({ ...p, px: sx(p.x), py: sy(p.y) }));
  host._tip = opts.tip;
}

function hookHover(host) {
  host.addEventListener("mousemove", (ev) => {
    const pts = host._pts; if (!pts) return;
    const svg = host.querySelector("svg"), box = svg.getBoundingClientRect();
    const mx = ((ev.clientX - box.left) / box.width) * svg.viewBox.baseVal.width;
    let best = pts[0]; for (const p of pts) if (Math.abs(p.px - mx) < Math.abs(best.px - mx)) best = p;
    const cross = svg.querySelector(".cross"), dot = svg.querySelector(".hover");
    cross.setAttribute("x1", best.px); cross.setAttribute("x2", best.px); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", best.px); dot.setAttribute("cy", best.py); dot.setAttribute("visibility", "visible");
    const tip = $("#tip"); tip.innerHTML = host._tip(best); tip.hidden = false;
    const tx = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = tx + "px"; tip.style.top = ev.clientY + 14 + "px";
    host._hover = best;
  });
  host.addEventListener("mouseleave", () => {
    $("#tip").hidden = true; host._hover = null;
    host.querySelectorAll(".cross,.hover").forEach((e) => e.setAttribute("visibility", "hidden"));
  });
  host.addEventListener("click", () => { const p = host._hover; if (p && p.rid) select(p.rid); });
}
document.querySelectorAll(".plot").forEach(hookHover);

function drawCharts() {
  const now = data.time, from = now - 15 * 60;
  const timeAxis = { x0: from, x1: now, xLabel: (t) => (now - t < 5 ? "now" : `−${Math.round((now - t) / 60)} min`) };
  const series = (key, unit, fmt, extra = {}) => ({
    ...timeAxis, area: true, label: key, empty: "No GPU readings",
    tip: (p) => `<b>${fmt(p.y)} ${unit}</b><br><span class="muted">${clock(p.x)}</span>`, ...extra,
  });
  const reqs = data.requests.filter((r) => typeof r.decode_tps === "number" && !active(r)).slice().reverse();
  chart("chDecode", reqs.map((r) => ({ x: r.started_at, y: r.decode_tps, rid: r.id, r })), {
    dots: true, label: "Decode speed per request", empty: "No finished requests yet",
    xLabel: (t) => clock(t),
    tip: (p) => `<b>${tps(p.y)} tok/s</b> · ${esc(p.r.profile || p.r.model)}<br><span class="muted">${clock(p.x)} · ${int(p.r.output_tokens)} tokens · ${p.r.timings_source === "engine" ? "engine timing" : "measured"}</span><br><span class="muted">click to inspect</span>`,
  });
  chart("chTps", samples.map((s) => ({ x: s.t, y: s.tps, a: s.active })), series("throughput", "tok/s", tps, {
    empty: "Waiting for samples", tip: (p) => `<b>${tps(p.y)} tok/s</b> streamed<br><span class="muted">${clock(p.x)} · ${p.a} active</span>`,
  }));
  chart("chUtil", samples.map((s) => ({ x: s.t, y: s.util })), series("GPU utilisation", "%", (v) => v.toFixed(0), { yMax: 100 }));
  const vt = samples.find((s) => s.vram_total_gib)?.vram_total_gib;
  chart("chVram", samples.map((s) => ({ x: s.t, y: s.vram_gib })), series("VRAM", "GiB", (v) => v.toFixed(1), { yMax: vt || undefined }));
  chart("chPower", samples.map((s) => ({ x: s.t, y: s.power_w })), series("Power", "W", (v) => v.toFixed(0)));
  chart("chTemp", samples.map((s) => ({ x: s.t, y: s.temp_c })), series("Temperature", "°C", (v) => v.toFixed(0), { yMax: 100 }));
}

// ---------------- cards / stats ----------------
function renderCards() {
  const reqs = data.requests, run = data.running;
  const live = reqs.filter(active);
  const gpuRun = run.find((p) => p.gpu) || run[0];
  const busy = live.length > 0, loading = live.some((r) => r.state === "loading") || run.some((p) => p.status === "starting");
  text("#modelName", loading ? "Loading…" : gpuRun ? gpuRun.slug : "No model running");
  $("#modelState").className = `value ${busy || loading ? "busy" : gpuRun ? "loaded" : ""}`;
  text("#modelSub", run.length ? run.map((p) => `${p.slug} · ${p.status} · :${p.port}${p.active_requests ? ` · ${p.active_requests} in flight` : ""}`).join("  |  ")
    : "Naming a model in an API call starts it");

  const gen = live.find((r) => r.state === "generating" && typeof r.decode_tps === "number");
  const last = reqs.find((r) => !active(r) && typeof r.decode_tps === "number");
  if (gen) { text("#speedLabel", "Decode speed · live"); text("#speed", tps(gen.decode_tps)); text("#speedSub", `${gen.profile} · ${int(gen.output_tokens)} tokens so far`); }
  else { text("#speedLabel", "Decode speed · last"); text("#speed", tps(last?.decode_tps)); text("#speedSub", last ? `${last.profile} · ${int(last.output_tokens)} tokens · ${last.timings_source === "engine" ? "engine timing" : "measured"}` : "No requests yet"); }

  const lp = reqs.find((r) => typeof r.prefill_tps === "number");
  text("#prefill", tps(lp?.prefill_tps));
  text("#prefillSub", lp ? `${lp.profile} · ${int(lp.prompt_tokens)} prompt tokens` : "Reported by the engine");
  const lt = reqs.find((r) => typeof r.first_token_s === "number");
  text("#ttft", secs(lt?.first_token_s));
  text("#ttftSub", lt ? `${lt.profile}${lt.load_s ? ` · incl. ${secs(lt.load_s)} model load` : ""}` : "Streamed requests only");
  const errs = reqs.filter((r) => r.state === "error").length;
  text("#count", int(data.served));
  text("#countSub", `${live.length} active · ${errs} error${errs === 1 ? "" : "s"} · ${reqs.length} retained`);

  $("#stats tbody").innerHTML = data.stats.map((s) => `<tr><td>${esc(s.profile)}</td><td class="num">${s.requests}</td>
    <td class="num">${s.errors || "—"}</td><td class="num">${tps(s.decode_avg)}</td><td class="num">${tps(s.decode_max)}</td>
    <td class="num">${tps(s.prefill_avg)}</td><td class="num">${secs(s.ttft_avg)}</td><td class="num">${int(s.prompt_tokens)}</td>
    <td class="num">${int(s.output_tokens)}</td></tr>`).join("") || '<tr><td colspan="9" class="muted">No requests yet.</td></tr>';

  const g = samples.at(-1);
  const chips = [];
  if (g && g.util != null) chips.push(`<span class="chip">GPU ${g.util.toFixed(0)}% · ${g.vram_gib?.toFixed(1)}/${g.vram_total_gib?.toFixed(0)} GiB${g.power_w != null ? ` · ${g.power_w.toFixed(0)} W` : ""}${g.temp_c != null ? ` · ${g.temp_c.toFixed(0)} °C` : ""}</span>`);
  $("#chips").innerHTML = chips.join("");
}

// ---------------- request list / detail ----------------
function renderList() {
  const q = $("#search").value.toLowerCase(), f = $("#filter").value;
  const vis = data.requests.filter((r) => `${r.id} ${r.path} ${r.model} ${r.profile}`.toLowerCase().includes(q) &&
    (f === "all" || (f === "active" ? active(r) : r.state === f)));
  const stamp = JSON.stringify([vis, selected]);
  if (stamp === listStamp) return;
  listStamp = stamp;
  $("#requests").innerHTML = vis.map((r) => `<button class="request${r.id === selected ? " selected" : ""}" data-rid="${r.id}" aria-pressed="${r.id === selected}">
      <div class="row-main"><span>${clock(r.started_at)}</span><span class="spacer"></span><span class="badge ${r.state}">${r.state}</span></div>
      <div class="endpoint">${esc(r.profile || r.model)} · ${esc(r.path)}</div>
      <div class="small">${r.id} · ${secs(r.wallclock_s)}${typeof r.decode_tps === "number" ? ` · ${tps(r.decode_tps)} tok/s` : ""}${r.output_tokens ? ` · ${int(r.output_tokens)} tok` : ""} · ${r.stream ? "stream" : "JSON"}${r.http_status ? ` · HTTP ${r.http_status}` : ""}</div>
    </button>`).join("") || `<div class="empty">${data.requests.length ? "No matching requests." : "No requests yet. Calls to the /v1 API appear here automatically."}</div>`;
}
$("#requests").onclick = (ev) => { const b = ev.target.closest("[data-rid]"); if (b) select(b.dataset.rid); };
$("#search").oninput = renderList; $("#filter").onchange = renderList;

async function select(rid) { selected = rid; detail = null; renderList(); await showDetail(); }

async function showDetail() {
  if (!selected) return;
  const rid = selected;
  let d;
  try { d = await api("GET", `/api/monitor/requests/${rid}`); } catch { selected = null; $("#sel").hidden = true; $("#noSel").hidden = false; return; }
  if (selected !== rid) return;
  detail = d; $("#sel").hidden = false; $("#noSel").hidden = true;
  text("#dTitle", `${d.id} · ${d.profile || d.model} · ${d.path}`);
  text("#dState", d.state); $("#dState").className = `badge ${d.state}`;
  text("#dTime", `${new Date(d.started_at * 1000).toLocaleString()} · ${d.stream ? "streamed" : "JSON response"}${d.http_status ? ` · HTTP ${d.http_status}` : ""}${d.route ? ` · ${d.route}` : ""}`);
  text("#dWall", secs(d.wallclock_s)); text("#dLoad", secs(d.load_s)); text("#dFirst", secs(d.first_token_s));
  text("#dFinish", d.finish_reason || "—"); text("#dPrompt", int(d.prompt_tokens)); text("#dOut", int(d.output_tokens));
  text("#dPrefill", typeof d.prefill_tps === "number" ? `${tps(d.prefill_tps)} tok/s` : "—");
  text("#dDecode", typeof d.decode_tps === "number" ? `${tps(d.decode_tps)} tok/s${d.timings_source === "engine" ? "" : " *"}` : "—");
  $("#dError").hidden = !d.error; text("#dError", d.error || "");
  const ab = $("#abortBtn");
  ab.hidden = !active(d); ab.disabled = !!d.aborting; text("#abortBtn", d.aborting ? "Aborting…" : "Abort request…");
  showPane();
}

// Reject a request still in flight: the manager stops waiting or generating for it, and the caller gets a
// request_aborted error (HTTP 499, not retried) with the reason given here.
async function abortRequest(rid) {
  const reason = prompt(`Abort ${rid}? Its caller gets a "request aborted" error.\n\nReason to send with it (optional):`, "");
  if (reason === null) return;
  const r = await fetch(`/api/monitor/requests/${rid}/abort`, { method: "POST", cache: "no-store",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ reason }) });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).error || m; } catch {} alert(`Could not abort: ${m}`); }
  await refresh();
}
$("#abortBtn").onclick = () => { if (selected) abortRequest(selected); };

function showPane() {
  if (!detail) return;
  let v;
  if (pane === "timings") v = JSON.stringify({ usage: detail.usage, timings: detail.timings }, null, 2);
  else v = detail[pane] || (pane === "response" && detail.stream ? "" : "No content.");
  if (pane === "response" && v && !detail.stream) { try { v = JSON.stringify(JSON.parse(v), null, 2); } catch {} }
  const body = $("#content"), atEnd = body.scrollTop + body.clientHeight >= body.scrollHeight - 30;
  if (body.textContent !== v) { body.textContent = v || "No content."; if (atEnd && active(detail)) body.scrollTop = body.scrollHeight; }
  const notes = { input: "Request body as sent (inline images shortened).", output: "Model answer, assembled from the stream.",
    reasoning: "Reasoning / thinking content, when the model sends it separately.", response: detail.stream ? "Raw server-sent events." : "Raw API response body.",
    timings: "Usage and engine timings as reported. * after a speed = measured by the manager (the engine sent no timings)." };
  text("#paneNote", notes[pane] + (detail[`${pane}_truncated`] ? " Truncated in the monitor; the API response itself was not shortened." : ""));
}
document.querySelectorAll("[data-pane]").forEach((b) => b.onclick = () => {
  pane = b.dataset.pane;
  document.querySelectorAll("[data-pane]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
  showPane();
});
$("#copyBtn").onclick = async () => {
  try { await navigator.clipboard.writeText($("#content").textContent); text("#copyBtn", "Copied"); setTimeout(() => text("#copyBtn", "Copy"), 1500); }
  catch { alert("Clipboard unavailable here (needs https or localhost); select the text to copy it."); }
};
$("#clearBtn").onclick = async () => { await api("POST", "/api/monitor/clear"); refresh(); };

// ---------------- loop ----------------
async function refresh() {
  try {
    data = await api("GET", `/api/monitor?since=${lastSample}`);
    samples = samples.concat(data.samples).filter((s) => s.t > data.time - 15 * 60);
    if (samples.length) lastSample = samples.at(-1).t;
    $("#notice").hidden = true;
    renderCards(); drawCharts(); renderList();
    if (selected && (!detail || active(detail) || !data.requests.some((r) => r.id === selected))) await showDetail();
    text("#updated", `Live · updated ${new Date().toLocaleTimeString()}`);
  } catch (e) {
    $("#notice").hidden = false; text("#notice", e.message); text("#updated", "Disconnected · retrying");
  }
}
let resizeT; window.addEventListener("resize", () => { clearTimeout(resizeT); resizeT = setTimeout(() => data && drawCharts(), 150); });
(async function poll() { await refresh(); setTimeout(poll, 2000); })();

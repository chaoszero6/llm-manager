"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const gb = (b) => (b / 1e9).toFixed(1) + " GB";
const base = (p) => (p || "").split("/").pop();
const ago = (t) => { const s = Math.round(Date.now() / 1000 - t); return s < 90 ? s + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h"; };

async function api(method, url, body) {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  const text = await r.text();
  let data; try { data = JSON.parse(text); } catch { data = text; }
  if (!r.ok) throw new Error((data && data.error) || text || r.statusText);
  return data;
}

const state = { models: [], engines: [], profiles: [], status: null, editing: null };

// ---------------- header ----------------
function renderStatus(s) {
  state.status = s;
  const chips = [];
  if (s.gpu) {
    const pct = Math.round((100 * s.gpu.used_mib) / s.gpu.total_mib);
    chips.push(`<span class="chip">${esc(s.gpu.name.replace("NVIDIA GeForce ", ""))} <span class="bar"><i style="width:${pct}%"></i></span>${(s.gpu.used_mib / 1024).toFixed(1)}/${(s.gpu.total_mib / 1024).toFixed(0)} GiB · ${s.gpu.util}%</span>`);
  }
  chips.push(`<span class="chip">RAM ${(s.memory.available_mib / 1024).toFixed(0)} GiB free</span>`);
  for (const d of s.disks) chips.push(`<span class="chip">${d.path === "/" ? "SSD" : "HDD"} ${d.free_gb} GB free</span>`);
  if (s.render) chips.push(`<span class="chip bad">${esc(s.render)}</span>`);
  $("#chips").innerHTML = chips.join("");
  // checked state: "running" only once ComfyUI's API answers, "stopped" only once its processes are gone
  const cs = Object.values(s.comfyui_status || {})[0] || { status: "stopped" };
  const on = cs.status === "running" || cs.status === "starting";
  const btn = $("#comfyBtn");
  btn.textContent = { running: "ComfyUI: running · Stop", starting: "ComfyUI: starting… · Stop", stopping: "ComfyUI: stopping…",
                      failed: "ComfyUI: failed · Start" }[cs.status] || "ComfyUI: stopped · Start";
  if (s.comfyui_next && !on) btn.textContent = "ComfyUI: next, waiting for the LLM…";
  btn.disabled = cs.status === "stopping" || (!!s.comfyui_next && !on);
  btn.title = [cs.detail, cs.error].filter(Boolean).join(" — ");
  btn.className = "btn" + (cs.status === "starting" || cs.status === "stopping" ? " pending" : cs.status === "failed" ? " danger" : "");
  btn.dataset.on = on ? "1" : "";
  renderComfyVram(s.comfyui_vram, cs.status === "running");
  $("#events").innerHTML = s.events.slice().reverse().map((e) => `<div>${new Date(e.t * 1000).toLocaleTimeString()} — ${esc(e.msg)}</div>`).join("") || '<div>Nothing yet.</div>';
}

$("#comfyBtn").onclick = async () => {
  const on = $("#comfyBtn").dataset.on;
  try {
    if (on) { await api("POST", "/api/comfyui/stop"); }
    else {
      try { await api("POST", "/api/comfyui/start"); }
      catch (e) {
        if (!/GPU model running/.test(e.message)) throw e;
        if (!confirm(e.message + "\nStart ComfyUI anyway?")) return;
        await api("POST", "/api/comfyui/start?force=true");
      }
    }
  } catch (e) { alert(e.message); }
  refresh();
};

// ComfyUI keeps its models in VRAM between jobs; this shows what it holds and frees it on request or when idle
function renderComfyVram(v, running) {
  const box = $("#comfyVram");
  box.hidden = !running || !v;
  if (box.hidden) return;
  const gb = (v.vram_mib / 1024).toFixed(1);
  const idle = v.idle_s == null ? "" : v.idle_s < 60 ? `idle ${v.idle_s} s` : `idle ${Math.round(v.idle_s / 60)} min`;
  const b = $("#comfyFree");
  if (!b.classList.contains("pending")) {
    b.textContent = v.busy ? `VRAM ${gb} GB · busy` : `Free VRAM · ${gb} GB`;
    b.disabled = !!v.busy || !v.answers || v.vram_mib <= 1024;
  }
  b.title = [v.busy || idle, "Unloads ComfyUI's models; the next job loads them again."].filter(Boolean).join(" — ");
  const sel = $("#comfyAuto");
  if (document.activeElement !== sel) {
    const m = String(v.auto_free_min || 0);
    if (![...sel.options].some((o) => o.value === m)) sel.add(new Option(`Auto-free: ${m} min idle`, m));
    sel.value = m;
  }
}

$("#comfyFree").onclick = async () => {
  const b = $("#comfyFree");
  b.classList.add("pending"); b.disabled = true; b.textContent = "Freeing VRAM…";
  try {
    const r = await api("POST", "/api/comfyui/free");
    b.textContent = `Freed · ${(r.after_mib / 1024).toFixed(1)} GB left`;
  } catch (e) { alert(e.message); }
  b.classList.remove("pending");
  refresh();
};

$("#comfyAuto").onchange = async (e) => {
  try { await api("POST", "/api/comfyui/auto-free", { minutes: Number(e.target.value) }); }
  catch (err) { alert(err.message); }
  refresh();
};

$("#apiBtn").onclick = async () => {
  const k = await api("GET", "/api/key");
  $("#apiUrl").value = k.base_url;
  $("#apiKey").value = k.api_key;
  const model = (state.profiles[0] && state.profiles[0].slug) || "MODEL";
  $("#apiExample").textContent = `curl ${k.base_url}/chat/completions \\\n  -H "Authorization: Bearer ${k.api_key}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`;
  $("#apiDlg").showModal();
};
$("#closeApi").onclick = () => $("#apiDlg").close();

// ---------------- live panel ----------------
const fmt = (v, d = 0, unit = "") => (v === null || v === undefined ? "—" : Number(v).toFixed(d) + unit);

function spark(el, vals, max) {
  const v = vals.map((x) => (x === null || x === undefined ? 0 : x));
  if (v.length < 2) { el.innerHTML = ""; return; }
  const m = max || Math.max(1, ...v);
  const pts = v.map((x, i) => `${((i / (v.length - 1)) * 300).toFixed(1)},${(39 - (x / m) * 37).toFixed(1)}`).join(" ");
  el.innerHTML = `<polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="1.5" vector-effect="non-scaling-stroke"/>`;
}

function renderLive(m) {
  const last = m.samples[m.samples.length - 1] || {};
  const live = state.profiles.filter((p) => ["starting", "running", "stopping"].includes(p.status));
  const cs = Object.values((state.status && state.status.comfyui_status) || {})[0];
  const loaded = live.map((p) => `${esc(p.slug)} <span class="badge ${esc(p.status)}">${esc(p.status)}</span>`)
    .concat(cs && cs.status !== "stopped" ? [`ComfyUI <span class="badge ${esc(cs.status)}">${esc(cs.status)}</span>`] : []);
  const facts = [
    ["GPU", `${fmt(last.util, 0, "%")} · ${fmt(last.power_w, 0, " W")} · ${fmt(last.temp_c, 0, "°C")}`],
    ["VRAM", last.vram_gib != null ? `${fmt(last.vram_gib, 1)} / ${fmt(last.vram_total_gib, 0)} GiB` : "—"],
    ["Tokens/s now", fmt(last.tps, 1)],
    ["Requests", `${m.active} active · ${m.served} served`],
  ];
  $("#liveFacts").innerHTML = facts.map(([k, v]) => `<div class="fact"><span>${k}</span><b>${v}</b></div>`).join("")
    + `<div class="fact wide"><span>Loaded</span><b>${loaded.join(" ") || "nothing"}</b></div>`;
  // the title bar alone (minimized) still says what matters
  $("#liveSub").textContent = `GPU ${fmt(last.util, 0, "%")} · ${fmt(last.vram_gib, 1, " GiB")}` +
    (m.active ? ` · ${m.active} running · ${fmt(last.tps, 0)} tok/s` : " · idle");
  spark($("#sparkGpu"), m.samples.map((x) => x.util), 100);
  spark($("#sparkTps"), m.samples.map((x) => x.tps));
  $("#liveReqs").innerHTML = m.recent.slice(0, 5).map((r) => `<tr title="${esc(r.error || "")}">
      <td class="muted">${ago(r.started_at)}</td><td class="clip">${esc(r.profile || r.model)}</td>
      <td><span class="badge ${esc(r.state)}">${esc(r.state)}</span></td>
      <td class="num">${fmt(r.decode_tps, 1)} t/s</td><td class="num">${fmt(r.wallclock_s, 1, " s")}</td>
      <td>${REQ_DONE.includes(r.state) ? "" : `<button class="btn small danger" data-abort="${esc(r.id)}" title="Abort: stop it now and send the caller a request_aborted error"${r.aborting ? " disabled" : ""}>${r.aborting ? "…" : "✕"}</button>`}</td></tr>`).join("")
    || '<tr><td class="muted">No requests yet.</td></tr>';
}
const REQ_DONE = ["completed", "error", "disconnected", "aborted"];
$("#liveReqs").addEventListener("click", async (ev) => {
  const b = ev.target.closest("[data-abort]"); if (!b) return;
  ev.stopPropagation();
  const rid = b.dataset.abort;
  const reason = prompt(`Abort ${rid}? Its caller gets a "request aborted" error.\n\nReason to send with it (optional):`, "");
  if (reason === null) return;
  b.disabled = true;
  const r = await fetch(`/api/monitor/requests/${rid}/abort`, { method: "POST", cache: "no-store",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify({ reason }) });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).error || m; } catch {} alert(`Could not abort: ${m}`); }
});

// a floating window: drag it by its title bar, minimize it to the title bar; both are remembered
(function floatingLive() {
  const win = $("#live"), head = $("#liveHead"), minBtn = $("#liveMin");
  const place = (x, y) => {
    x = Math.max(4, Math.min(window.innerWidth - win.offsetWidth - 4, x));
    y = Math.max(4, Math.min(window.innerHeight - win.offsetHeight - 4, y));
    Object.assign(win.style, { left: x + "px", top: y + "px", right: "auto", bottom: "auto" });
  };
  const setMin = (on) => { win.classList.toggle("min", on); minBtn.textContent = on ? "+" : "–"; minBtn.title = on ? "Expand" : "Minimize"; };
  setMin(localStorage.getItem("liveMin") === "1");
  const pos = JSON.parse(localStorage.getItem("livePos") || "null");
  if (pos) requestAnimationFrame(() => place(pos.x, pos.y));
  minBtn.onclick = () => {
    setMin(!win.classList.contains("min"));
    localStorage.setItem("liveMin", win.classList.contains("min") ? "1" : "0");
    if (win.style.left) { const r = win.getBoundingClientRect(); place(r.left, r.top); }
  };
  let drag = null;
  head.addEventListener("pointerdown", (e) => {
    if (e.target.closest("a, button")) return;
    const r = win.getBoundingClientRect();
    drag = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener("pointermove", (e) => { if (drag) place(e.clientX - drag.dx, e.clientY - drag.dy); });
  head.addEventListener("pointerup", () => {
    if (!drag) return;
    drag = null;
    const r = win.getBoundingClientRect();
    localStorage.setItem("livePos", JSON.stringify({ x: r.left, y: r.top }));
  });
  window.addEventListener("resize", () => { if (win.style.left) { const r = win.getBoundingClientRect(); place(r.left, r.top); } });
})();

// ---------------- Hugging Face ----------------
const count = (n) => (n == null ? "—" : n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n));
const since = (iso) => { if (!iso) return ""; const d = (Date.now() - Date.parse(iso)) / 86400e3; return d < 1 ? "today" : d < 60 ? Math.round(d) + " d ago" : Math.round(d / 30) + " mo ago"; };
const dur = (s) => (s < 90 ? s + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1) + " h");
const ACTIVE_DL = ["queued", "downloading", "verifying"];
const hubState = { repo: null, folders: [], storage: [] };

$("#hubForm").onsubmit = async (ev) => {
  ev.preventDefault();
  const repo = $("#hubRepo").value.trim();
  if (repo) { $("#hubRepo").value = ""; return openRepo(repo); }
  $("#hubResults").innerHTML = '<div class="row muted">Searching…</div>';
  try {
    const q = new URLSearchParams({ q: $("#hubQ").value.trim(), kind: $("#hubKind").value, sort: $("#hubSort").value });
    const list = await api("GET", "/api/hub/search?" + q);
    $("#hubResults").innerHTML = list.map((m) => `<div class="row"><div class="row-main">
        <div class="row-title">${esc(m.id)}<div class="row-sub">${esc(m.pipeline || "")} ${m.tags.slice(0, 6).map((t) => `<span class="badge">${esc(t)}</span>`).join(" ")}</div></div>
        ${m.gated ? '<span class="badge downloading">gated</span>' : ""}
        <span class="muted">↓ ${count(m.downloads)} · ♥ ${count(m.likes)} · ${since(m.updated)}</span>
        <span class="spacer"></span><button class="btn small" data-repo="${esc(m.id)}">Files</button></div></div>`).join("")
      || '<div class="row muted">Nothing found.</div>';
  } catch (e) { $("#hubResults").innerHTML = `<div class="row error">${esc(e.message)}</div>`; }
};
$("#hubResults").onclick = (ev) => { const b = ev.target.closest("button[data-repo]"); if (b) openRepo(b.dataset.repo); };

async function openRepo(id) {
  $("#repoTitle").textContent = id;
  $("#repoLink").href = "https://huggingface.co/" + id;
  $("#repoFiles").innerHTML = '<tr><td colspan="4" class="muted">Loading the file list…</td></tr>';
  $("#repoError").textContent = $("#repoInfo").textContent = "";
  $("#repoDownload").disabled = true;
  $("#repoDlg").showModal();
  try {
    const [r, d] = await Promise.all([api("GET", "/api/hub/repo?id=" + encodeURIComponent(id)), api("GET", "/api/downloads")]);
    Object.assign(hubState, { repo: r, folders: d.folders, storage: d.storage });
    $("#repoInfo").textContent = [r.pipeline, r.gated ? `gated · ${r.has_token ? "token set" : "no token"}` : "", ...r.tags.slice(0, 8)].filter(Boolean).join(" · ");
    if (r.denied) $("#repoError").textContent = r.denied;
    $("#repoStorage").innerHTML = d.storage.map((s) => `<option value="${s.key}">${s.key.toUpperCase()} · ${esc(s.path)} · ${s.free_gb} GB free</option>`).join("");
    $("#repoLlmName").value = r.name;
    renderRepoFiles();
  } catch (e) { $("#repoFiles").innerHTML = ""; $("#repoError").textContent = e.message; }
}

const llmFolder = () => "llm/" + ($("#repoLlmName").value.trim() || hubState.repo.name);
function folderOptions(sel) {
  return [llmFolder(), ...hubState.folders.filter((f) => f !== "llm")]
    .map((f) => `<option ${f === sel ? "selected" : ""}>${esc(f)}</option>`).join("");
}

function renderRepoFiles() {
  const r = hubState.repo; if (!r) return;
  const picked = new Set([...document.querySelectorAll("#repoFiles tr[data-i]")].filter((tr) => tr.querySelector("[data-pick]").checked).map((tr) => tr.dataset.i));
  const all = $("#repoAll").checked;
  $("#repoFiles").innerHTML = r.items.map((g, i) => {
    if (!g.folder && !all) return "";
    const folder = !g.folder || g.folder.startsWith("llm/") ? llmFolder() : g.folder;
    return `<tr data-i="${i}"><td><input type="checkbox" data-pick ${picked.has(String(i)) ? "checked" : ""}></td>
      <td><code>${esc(g.label)}</code>${g.parts > 1 ? ` <span class="badge">${g.parts} parts</span>` : ""}${g.role ? ` <span class="badge">${g.role}</span>` : ""}</td>
      <td class="num">${gb(g.size)}</td><td><select data-folder>${folderOptions(folder)}</select></td></tr>`;
  }).join("") || '<tr><td colspan="4" class="muted">No weight files here. Tick “show non-weight files” to see the rest.</td></tr>';
  updateRepoTotal();
}

function updateRepoTotal() {
  let n = 0, size = 0;
  document.querySelectorAll("#repoFiles tr[data-i]").forEach((tr) => {
    if (tr.querySelector("[data-pick]").checked) { const g = hubState.repo.items[+tr.dataset.i]; n += g.parts; size += g.size; }
  });
  $("#repoTotal").textContent = n ? `${n} file${n > 1 ? "s" : ""} · ${gb(size)}` : "";
  $("#repoDownload").disabled = !n;
}

$("#repoFiles").addEventListener("change", (ev) => {
  const box = ev.target.closest("[data-pick]");
  if (box && box.checked) {
    // an LLM GGUF picked: also pick the repo's vision file (mmproj) if it has one and none is picked yet
    const g = hubState.repo.items[+box.closest("tr").dataset.i];
    const rows = [...document.querySelectorAll("#repoFiles tr[data-i]")];
    const mm = rows.filter((tr) => hubState.repo.items[+tr.dataset.i].role === "mmproj");
    if (!g.role && g.folder && g.folder.startsWith("llm/") && mm.length && !mm.some((tr) => tr.querySelector("[data-pick]").checked)) {
      const best = mm.find((tr) => /bf16|f16/i.test(hubState.repo.items[+tr.dataset.i].label)) || mm[0];
      best.querySelector("[data-pick]").checked = true;
    }
  }
  updateRepoTotal();
});
$("#repoAll").onchange = renderRepoFiles;
$("#repoLlmName").addEventListener("input", () => {
  document.querySelectorAll("#repoFiles [data-folder]").forEach((sel) => {
    const was = sel.value.startsWith("llm/");
    sel.options[0].value = sel.options[0].textContent = llmFolder();
    if (was) sel.value = llmFolder();
  });
});
$("#closeRepo").onclick = () => $("#repoDlg").close();

$("#repoDownload").onclick = async () => {
  const files = [];
  document.querySelectorAll("#repoFiles tr[data-i]").forEach((tr) => {
    if (!tr.querySelector("[data-pick]").checked) return;
    const g = hubState.repo.items[+tr.dataset.i], folder = tr.querySelector("[data-folder]").value;
    for (const path of g.paths) files.push({ path, folder });
  });
  $("#repoDownload").disabled = true;
  try {
    await api("POST", "/api/downloads", { repo: hubState.repo.id, storage: $("#repoStorage").value, files });
    $("#repoDlg").close();
    loadDownloads();
  } catch (e) { $("#repoError").textContent = e.message; $("#repoDownload").disabled = false; }
};

let dlTimer = null;
async function loadDownloads() {
  clearTimeout(dlTimer);
  let d;
  try { d = await api("GET", "/api/downloads"); } catch { dlTimer = setTimeout(loadDownloads, 15000); return; }
  $("#dlStorage").textContent = d.storage.map((s) => `${s.key.toUpperCase()} ${s.free_gb} GB free`).join(" · ");
  $("#hubToken").textContent = d.has_token ? "Token set: gated repos work once you accept their terms." : "No token: gated repos will fail.";
  $("#downloads").innerHTML = d.items.slice().reverse().map((it) => {
    const pct = it.size ? Math.min(100, (100 * it.done) / it.size) : 0;
    const eta = it.speed > 0 ? Math.round((it.size - it.done) / it.speed) : null;
    const acts = it.status === "verifying" ? ""
      : ACTIVE_DL.includes(it.status) ? '<button class="btn small" data-dl="pause">Pause</button>'
      : it.status === "done" ? '<button class="btn small ghost" data-dl="remove" title="Take it off this list; the file stays">Clear</button>'
      : '<button class="btn small" data-dl="resume">Resume</button><button class="btn small ghost danger" data-dl="remove" title="Delete the partly downloaded file">Remove</button>';
    return `<div class="row" data-id="${esc(it.id)}" data-status="${esc(it.status)}"><div class="row-main">
        <div class="row-title">${esc(it.name)}<div class="row-sub">${esc(it.repo)} → ${esc(it.folder)} · ${it.storage.toUpperCase()}</div></div>
        <span class="badge ${esc(it.status)}">${esc(it.status)}</span>
        <span class="muted">${it.status === "done" ? gb(it.size) : `${gb(it.done)} / ${gb(it.size)} · ${pct.toFixed(0)}%`}${it.status === "downloading" && it.speed ? ` · ${(it.speed / 1e6).toFixed(0)} MB/s${eta != null ? " · " + dur(eta) + " left" : ""}` : ""}</span>
        <span class="spacer"></span>${acts}</div>
        ${it.status !== "done" ? `<div class="progress"><i style="width:${pct.toFixed(1)}%"></i></div>` : ""}
        ${it.error ? `<div class="error">${esc(it.error)}</div>` : ""}</div>`;
  }).join("") || '<div class="row muted">No downloads yet.</div>';
  dlTimer = setTimeout(loadDownloads, d.items.some((i) => ACTIVE_DL.includes(i.status)) ? 2000 : 15000);
}
$("#downloads").onclick = async (ev) => {
  const b = ev.target.closest("button[data-dl]"); if (!b) return;
  const row = b.closest("[data-id]");
  if (b.dataset.dl === "remove" && row.dataset.status !== "done" && !confirm("Delete the partly downloaded file?")) return;
  b.disabled = true;
  try { await api("POST", `/api/downloads/${row.dataset.id}/${b.dataset.dl}`); } catch (e) { alert(e.message); }
  loadDownloads();
};

// ---------------- profiles ----------------
function engineLabel(key) { const e = state.engines.find((x) => x.key === key); return e ? e.label : key; }

function renderProfiles() {
  const el = $("#profiles");
  if (!state.profiles.length) { el.innerHTML = '<div class="row muted">No profiles yet. Pick a weights file in the Library below and choose “New profile”.</div>'; return; }
  el.innerHTML = state.profiles.map((p) => {
    const rt = p.runtime;
    const st = p.missing.length ? "missing" : p.status;
    const busy = p.status === "starting" || p.status === "running" || p.status === "stopping";
    const phase = rt && rt.phase && (p.status === "starting" || p.status === "stopping") ? ` · ${esc(rt.phase)}` : "";
    const visionOn = !!(p.mmproj || (p.options && p.options.vision && p.options.vision !== "off"));
    const extras = [visionOn ? "vision" : "", p.draft ? "MTP/draft" : "", p.coexist ? (p.shares_card ? "shares card" : "shares card: off (strict turns)") : ""].filter(Boolean).map((x) => `<span class="badge">${x}</span>`).join(" ");
    const info = rt && busy ? ` · up ${ago(rt.started_at)}${rt.restarts ? ` · ${rt.restarts} restarts` : ""}${rt.active_requests ? ` · ${rt.active_requests} active` : ""}` : "";
    return `<div class="row" data-slug="${esc(p.slug)}">
      <div class="row-main">
        <div class="row-title">${esc(p.name)}<div class="row-sub">${esc([p.slug, ...p.aliases].join(", "))}</div></div>
        <span class="badge ${esc(st)}">${esc(st)}</span>
        <span class="badge">${esc(engineLabel(p.engine))}</span>
        <span class="badge">${p.gpu ? "GPU" : "CPU"}</span> ${extras}
        <span class="muted">:${p.port}${info}${phase}</span>
        <span class="spacer"></span>
        ${p.status === "stopping" ? `<button class="btn small" disabled>Stopping…</button>`
          : busy ? `<button class="btn small" data-act="stop">Stop</button><button class="btn small ghost" data-act="restart">Restart</button>`
               : `<button class="btn small primary" data-act="start" ${p.missing.length ? "disabled" : ""}>Start</button>`}
        <button class="btn small ghost" data-act="logs">Logs</button>
        <button class="btn small ghost" data-act="edit">Edit</button>
        <button class="btn small ghost danger" data-act="delete">Delete</button>
      </div>
      <div class="row-sub">${esc(base(p.weights))}${p.mmproj ? " · " + esc(base(p.mmproj)) : ""}${p.draft ? " · " + esc(base(p.draft)) : ""}</div>
      ${p.error ? `<div class="error">${esc(p.error)}</div>` : ""}
      ${p.missing.length ? `<div class="error">File missing: ${esc(p.missing.join(", "))}</div>` : ""}
      <details><summary class="muted">Command line</summary><pre class="cmd">${esc(p.argv.join(" "))}</pre></details>
    </div>`;
  }).join("");
}

$("#profiles").onclick = async (ev) => {
  const b = ev.target.closest("button[data-act]"); if (!b) return;
  const slug = b.closest("[data-slug]").dataset.slug;
  const act = b.dataset.act;
  const p = state.profiles.find((x) => x.slug === slug);
  try {
    if (act === "logs") return openLogs(`/api/profiles/${slug}/logs`, p.name);
    if (act === "edit") return openEditor(p);
    if (act === "delete") { if (!confirm(`Delete profile ${slug}? Model files are not touched.`)) return; await api("DELETE", `/api/profiles/${slug}`); }
    else { b.disabled = true; await api("POST", `/api/profiles/${slug}/${act}`); }
  } catch (e) { alert(e.message); }
  refresh();
};

// ---------------- library ----------------
function renderLibrary() {
  $("#library").innerHTML = state.models.map((m) => {
    const files = [
      ...m.weights.map((f) => fileRow(f, m, true)),
      ...m.mmproj.map((f) => fileRow(f, m, false, "mmproj")),
      ...m.mtp.map((f) => fileRow(f, m, false, "MTP")),
    ].join("");
    return `<div class="row"><div class="row-main"><div class="row-title">${esc(m.id)}</div>
      <span class="badge">${esc(m.tier)}</span>${m.symlink ? '<span class="badge">link</span>' : ""}
      <span class="muted">${esc(m.realpath)}</span></div><div class="files">${files}</div></div>`;
  }).join("") || '<div class="row muted">No model folders found.</div>';
}

function fileRow(f, m, isWeights, tag) {
  return `<div class="file"><code>${esc(f.name)}${f.parts > 1 ? ` (+${f.parts - 1} parts)` : ""}</code>
    ${tag ? `<span class="badge">${tag}</span>` : ""}${f.downloading ? '<span class="badge downloading">downloading</span>' : ""}
    <span class="muted">${gb(f.size)}</span>
    ${isWeights ? `<button class="btn small ghost" data-new="${esc(f.path)}" data-model="${esc(m.id)}" ${f.downloading ? "disabled" : ""}>New profile</button>` : ""}</div>`;
}

$("#library").onclick = (ev) => {
  const b = ev.target.closest("button[data-new]"); if (!b) return;
  openEditor(null, b.dataset.new, b.dataset.model);
};
$("#rescanBtn").onclick = async () => { state.models = await api("GET", "/api/models?rescan=true"); renderLibrary(); };

// ---------------- services ----------------
let servicesTimer = null;
async function loadServices() {
  const list = await api("GET", "/api/system-services");
  $("#servicesSec").hidden = !list.length;
  // status is checked: "running" only once the server answers a test request, "stopped" once its processes are gone
  $("#services").innerHTML = list.map((s) => {
    const st = s.status || s.state;
    const btn = st === "stopping" ? '<button class="btn small" disabled>Stopping…</button>'
      : st === "running" || st === "starting" ? '<button class="btn small" data-v="stop">Stop</button>'
      : '<button class="btn small" data-v="start">Start</button>';
    return `<div class="row" data-unit="${esc(s.unit)}"><div class="row-main">
      <div class="row-title">${esc(s.unit)}</div><span class="badge ${esc(st)}">${esc(st)}</span>
      <span class="badge">${s.gpu ? "GPU" : "CPU"}</span>
      ${s.detail && st !== "running" ? `<span class="muted">${esc(s.detail)}</span>` : ""}<span class="spacer"></span>
      ${btn}<button class="btn small ghost" data-v="logs">Logs</button></div>
      ${s.error ? `<div class="error">${esc(s.error)}</div>` : ""}</div>`;
  }).join("");
  // follow a start or stop closely until it is checked done
  clearTimeout(servicesTimer);
  if (list.some((s) => s.status === "starting" || s.status === "stopping")) servicesTimer = setTimeout(loadServices, 3000);
}
$("#services").onclick = async (ev) => {
  const b = ev.target.closest("button[data-v]"); if (!b) return;
  const unit = b.closest("[data-unit]").dataset.unit;
  if (b.dataset.v === "logs") return openLogs(`/api/system-services/${unit}/logs`, unit);
  if (b.dataset.v === "start" && !confirm(`Start ${unit}? A GPU model run by the manager is stopped first.`)) return;
  b.disabled = true;
  try { const r = await api("POST", `/api/system-services/${unit}/${b.dataset.v}`); if (r.rc) alert(r.output); } catch (e) { alert(e.message); }
  loadServices(); refresh();
};

// ---------------- logs ----------------
let logTimer = null;
function openLogs(url, title) {
  $("#logTitle").textContent = "Logs · " + title;
  const load = async () => {
    const body = $("#logBody");
    const atEnd = body.scrollTop + body.clientHeight >= body.scrollHeight - 30;
    body.textContent = await (await fetch(url)).text();
    if (atEnd) body.scrollTop = body.scrollHeight;
  };
  load().then(() => { $("#logBody").scrollTop = 1e9; });
  clearInterval(logTimer);
  logTimer = setInterval(() => { if ($("#logFollow").checked) load(); }, 2000);
  $("#logDlg").showModal();
}
$("#closeLog").onclick = () => { clearInterval(logTimer); $("#logDlg").close(); };
$("#logDlg").addEventListener("close", () => clearInterval(logTimer));

// ---------------- editor ----------------
const form = $("#editForm");
const fmtOf = (path) => { const l = (path || "").toLowerCase(); return l.endsWith(".basalt") ? "basalt" : l.endsWith(".safetensors") ? "safetensors" : "gguf"; };
const slugify = (s) => s.toLowerCase().replace(/\.(gguf|basalt|safetensors)$/, "").replace(/-0000\d-of-0000\d$/, "").replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60);

function fillSelect(sel, items, value, noneLabel) {
  sel.innerHTML = (noneLabel ? `<option value="">${noneLabel}</option>` : "") +
    items.map((g) => `<optgroup label="${esc(g.label)}">${g.files.map((f) => `<option value="${esc(f.path)}" ${f.path === value ? "selected" : ""}>${esc(f.name)} · ${gb(f.size)}${f.downloading ? " (downloading)" : ""}</option>`).join("")}</optgroup>`).join("");
  if (value && sel.value !== value) sel.insertAdjacentHTML("afterbegin", `<option value="${esc(value)}" selected>${esc(base(value))} (missing)</option>`);
}

function groups(kind, firstModel, extraFilter) {
  const own = state.models.filter((m) => m.id === firstModel), rest = state.models.filter((m) => m.id !== firstModel);
  return [...own, ...rest].map((m) => ({ label: m.id + (m.id === firstModel ? " (this model)" : ""), files: m[kind].filter(extraFilter || (() => true)) })).filter((g) => g.files.length);
}

function engineFields(engine, options) {
  const e = state.engines.find((x) => x.key === engine);
  $("#engineFields").innerHTML = (e ? e.fields : []).map((f) => {
    const v = options && options[f.key] !== undefined ? options[f.key] : f.default;
    if (f.type === "select") return `<label>${esc(f.label)}<select data-opt="${f.key}">${f.choices.map((c) => `<option ${String(c) === String(v) ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
    if (f.type === "bool") return `<label class="check"><input type="checkbox" data-opt="${f.key}" ${v ? "checked" : ""}> ${esc(f.label)}</label>`;
    return `<label>${esc(f.label)}<input data-opt="${f.key}" ${f.type === "int" ? 'type="number"' : ""} value="${esc(v ?? "")}"></label>`;
  }).join("");
}

function syncEngineChoices(keepEngine, options) {
  const fmt = fmtOf(form.weights.value);
  const ok = state.engines.filter((e) => e.formats.includes(fmt));
  form.engine.innerHTML = ok.map((e) => `<option value="${e.key}" ${e.key === keepEngine ? "selected" : ""}>${esc(e.label)}${e.installed ? "" : " (not installed)"}</option>`).join("");
  document.querySelectorAll(".gguf-only").forEach((el) => (el.style.display = fmt === "gguf" ? "" : "none"));
  engineFields(form.engine.value, options);
}

function openEditor(p, weightsPath, modelId) {
  state.editing = p ? p.slug : null;
  $("#editTitle").textContent = p ? `Edit ${p.name}` : "New profile";
  $("#editError").textContent = "";
  form.reset();
  const model = p ? p.model : modelId;
  const weights = p ? p.weights : weightsPath;
  fillSelect(form.weights, groups("weights", model), weights);
  fillSelect(form.mmproj, groups("mmproj", model), p ? p.mmproj : (state.models.find((m) => m.id === model)?.mmproj[0]?.path || ""), "none");
  const draftGroups = groups("mtp", model).concat(groups("weights", model, (f) => f.format === "gguf" && f.size < 8e9).map((g) => ({ ...g, label: g.label + " · draft model" })));
  fillSelect(form.draft, draftGroups, p ? p.draft : "", "none");
  form.name.value = p ? p.name : base(weights).replace(/\.(gguf|basalt|safetensors)$/i, "");
  form.slug.value = p ? p.slug : slugify(base(weights));
  form.slug.disabled = !!p;
  form.aliases.value = p ? p.aliases.join(", ") : "";
  form.gpu.value = !p || p.gpu ? "1" : "0";
  form.coexist.checked = !!(p && p.coexist);
  form.idle_minutes.value = p ? p.idle_minutes : 30;
  form.port.value = p ? p.port : "";
  form.extra_args.value = p ? p.extra_args : "";
  form.env.value = p ? Object.entries(p.env || {}).map(([k, v]) => `${k}=${v}`).join("\n") : "";
  syncEngineChoices(p ? p.engine : fmtOf(weights) === "basalt" ? "basalt" : "llamacpp", p ? p.options : null);
  $("#editDlg").showModal();
  updatePreview();
}

function collect() {
  const options = {};
  document.querySelectorAll("#engineFields [data-opt]").forEach((el) => {
    options[el.dataset.opt] = el.type === "checkbox" ? el.checked : el.type === "number" ? (el.value === "" ? "" : Number(el.value)) : el.value;
  });
  const model = state.models.find((m) => [...m.weights].some((f) => f.path === form.weights.value));
  return {
    slug: form.slug.value.trim(), name: form.name.value.trim(), engine: form.engine.value, model: model ? model.id : "",
    weights: form.weights.value, mmproj: fmtOf(form.weights.value) === "gguf" ? form.mmproj.value || null : null,
    draft: fmtOf(form.weights.value) === "gguf" ? form.draft.value || null : null,
    gpu: form.gpu.value === "1", aliases: form.aliases.value.split(",").map((s) => s.trim()).filter(Boolean),
    coexist: form.coexist.checked,
    idle_minutes: form.idle_minutes.value === "" ? null : Number(form.idle_minutes.value),
    port: form.port.value ? Number(form.port.value) : null, options, extra_args: form.extra_args.value, env: form.env.value,
  };
}

let previewTimer = null;
function updatePreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    try { $("#preview").textContent = (await api("POST", "/api/profiles/preview", collect())).argv.join(" "); $("#editError").textContent = ""; }
    catch (e) { $("#preview").textContent = "—"; $("#editError").textContent = e.message; }
  }, 250);
}
form.addEventListener("input", updatePreview);
form.weights.addEventListener("change", () => { syncEngineChoices(form.engine.value, null); updatePreview(); });
form.engine.addEventListener("change", () => { engineFields(form.engine.value, null); updatePreview(); });
$("#cancelEdit").onclick = () => $("#editDlg").close();
form.onsubmit = async (ev) => {
  ev.preventDefault();
  try {
    const body = collect();
    if (state.editing) await api("PUT", `/api/profiles/${state.editing}`, body);
    else await api("POST", "/api/profiles", body);
    $("#editDlg").close();
    refresh();
  } catch (e) { $("#editError").textContent = e.message; }
};

// ---------------- loop ----------------
// ---------------- cloud fallback ----------------
const cloud = { cfg: null, editing: null };
const HINTS = {
  anthropic: "Claude API: /v1/messages is passed on as it is; /v1/chat/completions goes through Anthropic's OpenAI-compatibility endpoint. Sampling settings (temperature, top_p, top_k) are left out: current Claude models refuse them.",
  "claude-code": "Runs the claude program on this machine with your own Claude plan; no key. It counts towards the same limits as your own Claude Code sessions. Anthropic allows this for your own use, not for answering other people's requests. It can't take requests with an agent's tools or a response format.",
  openai: "Base URL is the part before /chat/completions, e.g. https://api.openai.com/v1. Serves /v1/chat/completions only: /v1/messages requests go to a Claude provider.",
};
async function loadCloud() { cloud.cfg = await api("GET", "/api/cloud"); renderCloud(); }
function renderCloud() {
  const c = cloud.cfg; if (!c) return;
  $("#cloudBusy").value = c.on_gpu_busy; $("#cloudErr").checked = c.on_error;
  cloudBusyUi();
  $("#claudeModels").innerHTML = c.claude_models.map((m) => `<option value="${esc(m)}">`).join("");
  $("#cloudList").innerHTML = c.providers.map((p, i) => `<div class="row" data-i="${i}">
      <div class="row-main">
        <div class="row-title" title="${esc(p.base_url)}">${esc(p.name)}<div class="row-sub">${esc("cloud:" + p.slug)}${Object.keys(p.headers || {}).length ? " · + " + esc(Object.keys(p.headers).join(", ")) : ""}</div></div>
        <span class="badge cloud">${{ anthropic: "Claude API", "claude-code": "Claude subscription" }[p.kind] || "OpenAI-compatible"}</span>
        <span class="badge">${esc(p.model)}</span>
        ${p.kind === "claude-code" ? (c.claude.installed ? "" : '<span class="badge failed">claude not installed</span>')
          : `<span class="badge ${p.has_key ? "" : "failed"}">${p.has_key ? "key set" : "no key"}</span>`}
        ${p.fallback ? '<span class="badge">stands in for local models</span>' : ""}
        <span class="badge ${p.enabled ? "running" : "cancelled"}">${p.enabled ? "enabled" : "off"}</span>
        <span class="muted" data-out></span>
        <span class="spacer"></span>
        <button class="btn small" data-cact="test" ${p.has_key || p.kind === "claude-code" ? "" : "disabled"}>Test</button>
        ${i ? '<button class="btn small ghost" data-cact="up" title="Try this one earlier">↑</button>' : ""}
        <button class="btn small ghost" data-cact="edit">Edit</button>
        <button class="btn small ghost danger" data-cact="remove">Remove</button>
      </div></div>`).join("")
    || '<div class="row muted">No cloud provider. “Add provider” sets one up: a Claude API key, or any OpenAI-compatible API.</div>';
}
const strip = (p) => ({ slug: p.slug, name: p.name, kind: p.kind, base_url: p.base_url, model: p.model, enabled: p.enabled,
                         headers: p.headers || {}, min_tokens: p.min_tokens || 0, fallback: !!p.fallback });
function cloudBusyUi() {
  const c = cloud.cfg, mode = $("#cloudBusy").value, sel = $("#cloudFirst");
  const can = c.providers.filter((p) => p.fallback && p.enabled && (p.has_key || p.kind === "claude-code"));
  sel.innerHTML = '<option value="">The first in the list</option>' + can.map((p) => `<option value="${esc(p.slug)}">${esc(p.name)}</option>`).join("");
  sel.value = can.some((p) => p.slug === c.busy_provider) ? c.busy_provider : "";
  $("#cloudFirstBox").hidden = mode === "off" || !can.length;
  $("#cloudNone").hidden = mode === "off" || !!can.length;
  $("#cloudLocalHint").hidden = mode !== "local";
}
const headerText = (h) => Object.entries(h || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
async function saveCloud(providers, extra = {}) {
  cloud.cfg = await api("PUT", "/api/cloud", { on_gpu_busy: $("#cloudBusy").value, on_error: $("#cloudErr").checked,
                                               busy_provider: $("#cloudFirst").value || cloud.cfg.busy_provider, providers, ...extra });
  renderCloud();
  loadSmart().catch(() => {});
}
$("#cloudFirst").onchange = () => saveCloud(cloud.cfg.providers.map(strip), { busy_provider: $("#cloudFirst").value }).catch((e) => alert(e.message));
$("#cloudBusy").addEventListener("change", () => saveCloud(cloud.cfg.providers.map(strip)).catch((e) => alert(e.message)));
$("#cloudErr").onchange = () => saveCloud(cloud.cfg.providers.map(strip)).catch((e) => alert(e.message));
$("#cloudList").addEventListener("click", async (ev) => {
  const b = ev.target.closest("[data-cact]"); if (!b) return;
  const row = b.closest("[data-i]"), i = +row.dataset.i, ps = cloud.cfg.providers.map(strip), p = ps[i];
  try {
    if (b.dataset.cact === "edit") return openCloud(cloud.cfg.providers[i]);
    if (b.dataset.cact === "up") { [ps[i - 1], ps[i]] = [ps[i], ps[i - 1]]; return await saveCloud(ps); }
    if (b.dataset.cact === "remove") { if (confirm(`Remove ${p.name} and its stored key?`)) { ps.splice(i, 1); await saveCloud(ps); } return; }
    if (b.dataset.cact === "test") {
      const out = $("[data-out]", row); out.textContent = "testing…"; b.disabled = true;
      const r = await api("POST", "/api/cloud/test", { slug: p.slug });
      out.textContent = r.ok ? `OK · ${r.ms} ms · “${r.text}”` : `failed${r.status ? " (HTTP " + r.status + ")" : ""}: ${r.error}`;
      out.className = r.ok ? "muted" : "error"; b.disabled = false;
    }
  } catch (e) { alert(e.message); }
});
const cf = $("#cloudForm");
function cloudKind() {
  const k = cf.kind.value, d = cloud.cfg.defaults;
  cf.base_url.placeholder = d.base_url[k]; cf.model.placeholder = d.model[k] || "the provider's model name";
  $("#cloudHint").textContent = HINTS[k];
  for (const el of cf.querySelectorAll("[data-key]")) el.hidden = k === "claude-code";
}
function openCloud(p) {
  cloud.editing = p ? p.slug : null;
  $("#cloudTitle").textContent = p ? `Edit ${p.name}` : "Add a cloud provider";
  cf.slug.value = p ? p.slug : ""; cf.slug.readOnly = !!p; cf.name.value = p ? p.name : ""; cf.kind.value = p ? p.kind : "anthropic";
  cf.model.value = p ? p.model : ""; cf.base_url.value = p ? p.base_url : ""; cf.enabled.checked = p ? p.enabled : true;
  cf.fallback.checked = p ? !!p.fallback : false;
  cf.headers.value = p ? headerText(p.headers) : "";
  cf.min_tokens.value = p && p.min_tokens ? p.min_tokens : "";
  cf.api_key.value = ""; cf.api_key.placeholder = p && p.has_key ? "stored: leave empty to keep it" : "paste the key";
  $("#cloudError").textContent = ""; cloudKind(); $("#cloudDlg").showModal();
}
cf.kind.onchange = cloudKind;
$("#cloudAdd").onclick = () => openCloud(null);
$("#cloudCancel").onclick = () => $("#cloudDlg").close();
cf.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const k = cf.kind.value, d = cloud.cfg.defaults;
  const np = { slug: cf.slug.value.trim(), name: cf.name.value.trim() || cf.slug.value.trim(), kind: k,
               base_url: cf.base_url.value.trim() || d.base_url[k], model: cf.model.value.trim() || d.model[k],
               enabled: cf.enabled.checked, fallback: cf.fallback.checked, headers: cf.headers.value, min_tokens: +cf.min_tokens.value || 0 };
  if (cf.api_key.value.trim()) np.api_key = cf.api_key.value.trim();
  const ps = cloud.cfg.providers.map(strip);
  const i = ps.findIndex((x) => x.slug === cloud.editing);
  if (i >= 0) ps[i] = np; else ps.push(np);
  try { await saveCloud(ps); cf.api_key.value = ""; $("#cloudDlg").close(); }
  catch (e) { $("#cloudError").textContent = e.message; }
});

// ---------------- GPU turns ----------------
// Settings save as soon as they change; the line under them says so, or what was wrong
function saved(sel, e) {
  const el = $(sel); el.textContent = e ? e.message : "Saved."; el.classList.toggle("error", !!e);
  clearTimeout(el._t); if (!e) el._t = setTimeout(() => { el.textContent = ""; }, 2500);
}
async function loadTurns() {
  const t = await api("GET", "/api/gpu-turns");
  $("#turnStrict").checked = t.gpu_strict_turns;
  $("#turnLlm").value = +(t.comfyui_wait_s / 60).toFixed(1); $("#turnComfy").value = +(t.comfyui_llm_wait_s / 60).toFixed(1);
}
for (const id of ["turnStrict", "turnLlm", "turnComfy"]) {
  $("#" + id).onchange = async () => {
    try {
      await api("PUT", "/api/gpu-turns", { gpu_strict_turns: $("#turnStrict").checked, comfyui_wait_s: Math.round($("#turnLlm").value * 60),
                                           comfyui_llm_wait_s: Math.round($("#turnComfy").value * 60) });
      saved("#turnMsg");
    } catch (e) { saved("#turnMsg", e); loadTurns().catch(() => {}); }
  };
}

// ---------------- smart-llm ----------------
const smart = { cfg: null };
async function loadSmart() { smart.cfg = await api("GET", "/api/router"); renderSmart(); }
function smartUse() {
  const c = smart.cfg, l = c.claude.limits, pct = (w) => (l[w] && l[w].used != null ? Math.round(l[w].used * 100) + "%" : "?");
  const till = (w) => (l[w] && l[w].resets_at * 1000 > Date.now() ? ", resets " + new Date(l[w].resets_at * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" }) : "");
  $("#smartUse").innerHTML = (c.claude_closed ? `<span class="error">Claude is not used now: ${esc(c.claude_closed)}. The local backups answer.</span> ` : "")
    + `Claude: ${c.claude.claude_5h} request(s) from here in 5 hours` + (Object.keys(l).length ? ` · plan used when last asked: 5-hour ${pct("five_hour")}${esc(till("five_hour"))}; week ${pct("seven_day")}${esc(till("seven_day"))}` : "");
  for (const tr of document.querySelectorAll("#smartRows tr")) $("[data-used]", tr).textContent = c.used[tr.dataset.tier];
}
function renderSmart() {
  const c = smart.cfg;
  $("#smartOn").checked = c.enabled; $("#smartClaude").checked = c.allow_claude; $("#smartSort").value = c.classifier;
  $("#smartCap").value = c.claude_cap_5h; $("#smart5h").value = c.claude_max_5h_pct; $("#smartWeek").value = c.claude_max_week_pct;
  const opt = (v, label, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(label)}</option>`;
  $("#smartRows").innerHTML = Object.entries(c.tiers).map(([t, r]) => {
    const provs = [["local", "Local model"], ...c.providers.map((p) => [p.slug, p.name + (p.ready ? "" : " (off)")])];
    if (!provs.some(([s]) => s === r.provider)) provs.push([r.provider, r.provider + " (not set up)"]);
    const kind = (c.providers.find((p) => p.slug === r.provider) || {}).kind;
    const list = r.provider === "local" ? c.local_models : kind === "openai" ? null : c.claude_models;
    const model = list ? `<select data-k="model">${(list.includes(r.model) ? list : [r.model, ...list]).map((m) => opt(m, m, r.model)).join("")}</select>`
      : `<input data-k="model" value="${esc(r.model)}">`;
    const backups = c.local_models.includes(r.backup) ? c.local_models : [r.backup, ...c.local_models];
    return `<tr data-tier="${t}"><td><input type="checkbox" data-k="enabled" ${r.enabled ? "checked" : ""} aria-label="${t} on"></td>
      <td><b>${t}</b><div class="small">${esc(c.what[t])}</div></td>
      <td><select data-k="provider">${provs.map(([s, n]) => opt(s, n, r.provider)).join("")}</select></td><td>${model}</td>
      <td><select data-k="effort" ${r.provider === "local" ? "disabled" : ""}>${opt("", "default", r.effort)}${c.efforts.map((x) => opt(x, x, r.effort)).join("")}</select></td>
      <td><input data-k="cap_5h" type="number" min="0" value="${r.cap_5h}" ${r.provider === "local" ? "disabled" : ""}></td><td class="num" data-used></td>
      <td><select data-k="backup" ${r.provider === "local" ? "disabled" : ""} aria-label="${t} local backup">${backups.map((m) => opt(m, c.local_models.includes(m) ? m : m + " (deleted)", r.backup)).join("")}</select></td>
      <td><textarea data-k="keywords" rows="2">${esc(r.keywords.join(", "))}</textarea></td></tr>`;
  }).join("");
  smartUse();
}
async function saveSmart(body) {
  try { smart.cfg = await api("PUT", "/api/router", body); saved("#smartMsg"); } catch (e) { saved("#smartMsg", e); }
  renderSmart();
}
for (const [id, k] of [["smartOn", "enabled"], ["smartClaude", "allow_claude"], ["smartSort", "classifier"], ["smartCap", "claude_cap_5h"],
                       ["smart5h", "claude_max_5h_pct"], ["smartWeek", "claude_max_week_pct"]]) {
  const el = $("#" + id); el.onchange = () => saveSmart({ [k]: el.type === "checkbox" ? el.checked : el.value });
}
$("#smartRows").addEventListener("change", (ev) => {
  const el = ev.target, k = el.dataset.k, tier = el.closest("tr").dataset.tier, c = smart.cfg, r = { [k]: el.type === "checkbox" ? el.checked : el.value };
  if (k === "provider") {                       // another provider has other models: start with one it has
    const p = c.providers.find((x) => x.slug === el.value), cur = c.tiers[tier].model;
    r.model = el.value === "local" ? c.local_models[0] : p && p.kind !== "openai" && c.claude_models.includes(cur) ? cur : p ? p.model : cur;
  }
  saveSmart({ tiers: { [tier]: r } });
});
$("#smartReset").onclick = async () => {
  if (!confirm("Put the Smart LLM routes, limits and keywords back to the defaults?")) return;
  try { smart.cfg = await api("POST", "/api/router/reset"); renderSmart(); saved("#smartMsg"); } catch (e) { saved("#smartMsg", e); }
};
$("#smartTry").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const text = $("#smartText").value.trim(), out = $("#smartOut"); if (!text) return;
  out.textContent = "…";
  try {
    const r = await api("POST", "/api/router/test", { text });
    out.innerHTML = `<b>${esc(r.tier)}</b> (${esc(r.why)}): ${r.order.map(esc).join(" → ")}${r.skipped.length ? " · skipped: " + esc(r.skipped.join("; ")) : ""}${smart.cfg.enabled ? "" : " · Smart routing is off, so the local model would answer."}`;
  } catch (e) { out.textContent = e.message; }
});

async function refresh() {
  try {
    const [status, prof] = await Promise.all([api("GET", "/api/status"), api("GET", "/api/profiles")]);
    state.profiles = prof;
    renderStatus(status);
    renderProfiles();
  } catch (e) { $("#chips").innerHTML = `<span class="chip bad">${esc(e.message)}</span>`; }
  try { renderLive(await api("GET", "/api/monitor/mini")); } catch { /* the live window keeps its last view */ }
}

(async function init() {
  [state.engines, state.models] = await Promise.all([api("GET", "/api/engines"), api("GET", "/api/models")]);
  $("#roots").textContent = "/opt/comfyui/models/llm";
  renderLibrary();
  loadCloud().catch(() => {});
  loadTurns().catch(() => {});
  loadSmart().catch(() => {});
  await refresh();
  loadServices();
  loadDownloads();
  setInterval(refresh, 3000);
  setInterval(loadServices, 15000);
  setInterval(async () => {                      // only the usage: a row being edited keeps its text
    if (!smart.cfg) return;
    const c = await api("GET", "/api/router").catch(() => null); if (!c) return;
    Object.assign(smart.cfg, { used: c.used, claude: c.claude, claude_closed: c.claude_closed }); smartUse();
  }, 15000);
  setInterval(async () => { state.models = await api("GET", "/api/models"); renderLibrary(); }, 30000);
})();

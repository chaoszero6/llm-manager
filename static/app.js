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
  const comfy = Object.values(s.comfyui)[0];
  const on = comfy === "active" || comfy === "activating";
  const btn = $("#comfyBtn");
  btn.textContent = on ? "ComfyUI: running · Stop" : "ComfyUI: stopped · Start";
  btn.dataset.on = on ? "1" : "";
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

$("#apiBtn").onclick = async () => {
  const k = await api("GET", "/api/key");
  $("#apiUrl").value = k.base_url;
  $("#apiKey").value = k.api_key;
  const model = (state.profiles[0] && state.profiles[0].slug) || "MODEL";
  $("#apiExample").textContent = `curl ${k.base_url}/chat/completions \\\n  -H "Authorization: Bearer ${k.api_key}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}]}'`;
  $("#apiDlg").showModal();
};
$("#closeApi").onclick = () => $("#apiDlg").close();

// ---------------- profiles ----------------
function engineLabel(key) { const e = state.engines.find((x) => x.key === key); return e ? e.label : key; }

function renderProfiles() {
  const el = $("#profiles");
  if (!state.profiles.length) { el.innerHTML = '<div class="row muted">No profiles yet. Pick a weights file in the Library below and choose “New profile”.</div>'; return; }
  el.innerHTML = state.profiles.map((p) => {
    const rt = p.runtime;
    const st = p.missing.length ? "missing" : p.status;
    const busy = p.status === "starting" || p.status === "running";
    const extras = [p.mmproj ? "vision" : "", p.draft ? "MTP/draft" : ""].filter(Boolean).map((x) => `<span class="badge">${x}</span>`).join(" ");
    const info = rt && busy ? ` · up ${ago(rt.started_at)}${rt.restarts ? ` · ${rt.restarts} restarts` : ""}${rt.active_requests ? ` · ${rt.active_requests} active` : ""}` : "";
    return `<div class="row" data-slug="${esc(p.slug)}">
      <div class="row-main">
        <div class="row-title">${esc(p.name)}<div class="row-sub">${esc([p.slug, ...p.aliases].join(", "))}</div></div>
        <span class="badge ${esc(st)}">${esc(st)}</span>
        <span class="badge">${esc(engineLabel(p.engine))}</span>
        <span class="badge">${p.gpu ? "GPU" : "CPU"}</span> ${extras}
        <span class="muted">:${p.port}${info}</span>
        <span class="spacer"></span>
        ${busy ? `<button class="btn small" data-act="stop">Stop</button><button class="btn small ghost" data-act="restart">Restart</button>`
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
async function loadServices() {
  const list = await api("GET", "/api/system-services");
  $("#services").innerHTML = list.map((s) => `<div class="row" data-unit="${esc(s.unit)}"><div class="row-main">
      <div class="row-title">${esc(s.unit)}</div><span class="badge ${esc(s.state)}">${esc(s.state)}</span>
      <span class="badge">${s.gpu ? "GPU" : "CPU"}</span><span class="spacer"></span>
      ${s.state === "active" ? '<button class="btn small" data-v="stop">Stop</button>' : '<button class="btn small" data-v="start">Start</button>'}
      <button class="btn small ghost" data-v="logs">Logs</button></div></div>`).join("") || '<div class="row muted">None installed.</div>';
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
const fmtOf = (path) => (path || "").toLowerCase().endsWith(".basalt") ? "basalt" : "gguf";
const slugify = (s) => s.toLowerCase().replace(/\.gguf$|\.basalt$/, "").replace(/-0000\d-of-0000\d$/, "").replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60);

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
  form.name.value = p ? p.name : base(weights).replace(/\.(gguf|basalt)$/i, "");
  form.slug.value = p ? p.slug : slugify(base(weights));
  form.slug.disabled = !!p;
  form.aliases.value = p ? p.aliases.join(", ") : "";
  form.gpu.value = !p || p.gpu ? "1" : "0";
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
async function refresh() {
  try {
    const [status, prof] = await Promise.all([api("GET", "/api/status"), api("GET", "/api/profiles")]);
    state.profiles = prof;
    renderStatus(status);
    renderProfiles();
  } catch (e) { $("#chips").innerHTML = `<span class="chip bad">${esc(e.message)}</span>`; }
}

(async function init() {
  [state.engines, state.models] = await Promise.all([api("GET", "/api/engines"), api("GET", "/api/models")]);
  $("#roots").textContent = "/opt/comfyui/models/llm";
  renderLibrary();
  await refresh();
  loadServices();
  setInterval(refresh, 3000);
  setInterval(loadServices, 15000);
  setInterval(async () => { state.models = await api("GET", "/api/models"); renderLibrary(); }, 30000);
})();

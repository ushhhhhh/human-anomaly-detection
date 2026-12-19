"use strict";
/* Human Anomaly Detection dashboard - plain JS, no build step. */

const $ = (s, el = document) => el.querySelector(s);
const view = $("#view");
const COLORS = { potentially_suspicious: "#f26b5b", unclassified_anomaly: "#e9ad4b",
  specific_activity: "#5bbfd0", insufficient_evidence: "#7c8897", normal: "#46bd8c" };
const LABELS = { potentially_suspicious: "Potentially suspicious", unclassified_anomaly: "Potential anomaly",
  specific_activity: "Supported activity", insufficient_evidence: "Insufficient evidence", normal: "Normal activity" };
// Image results only: same "normal" status, clearer wording (matches decision.IMAGE_NORMAL_LABEL). Videos keep "Normal activity".
const IMAGE_NORMAL_LABEL = "No supported objects of concern detected";
const decisionBadge = a => badge(a.decision, a.kind === "image" && a.decision === "normal" ? IMAGE_NORMAL_LABEL : undefined);
let pollTimer = null;
// Counts page visits. Async code keeps the value it started with and stops when it no longer matches:
// the user has moved on, so a late response must not draw on (or navigate away from) the current page.
let visit = 0;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function fmtT(s) {
  if (s == null) return "–";
  const m = Math.floor(s / 60), sec = s - m * 60;
  return `${String(m).padStart(2, "0")}:${sec.toFixed(1).padStart(4, "0")}`;
}
function fmtDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleDateString(undefined, { day: "2-digit", month: "short" }) + " " +
    d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}
const badge = (cls, text) => `<span class="b ${esc(cls)}">${esc(text ?? LABELS[cls] ?? cls)}</span>`;
function toast(msg, err = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "show" + (err ? " err" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = ""), 3800);
}
async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}
function setNav(name) {
  document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.nav === name));
}
async function refreshBadges() {
  try {
    const s = await api("/api/stats");
    $("#nav-alerts").textContent = s.alerts_open ? s.alerts_open : "";
    $("#queue-state").textContent = s.queue ? `${s.queue} video(s) queued` : "";
  } catch (_) { /* server restarting */ }
}

/* ======================================================= router */
const routes = { overview, image: imagePage, video: videoPage, alerts: alertsPage, reports: reportsPage, models: modelsPage };
function route() {
  visit++;
  clearInterval(pollTimer);
  const [, name = "overview", id] = location.hash.split("/");
  setNav(name);
  (routes[name] || overview)(id);
  view.focus({ preventScroll: true });
  refreshBadges();
}
window.addEventListener("hashchange", route);

/* ======================================================= overview */
async function overview() {
  const v = visit;
  view.innerHTML = `<div class="head"><div><h1>Overview</h1><p>Uploads analysed on this machine</p></div>
    <div><a class="btn" href="#/image">Analyse image</a> <a class="btn primary" href="#/video">Analyse video</a></div></div>
    <div id="ov"><div class="card pad note"><span class="spin"></span>&nbsp; Loading analyses…</div></div>`;
  let s, list, alerts;
  try {
    [s, list, alerts] = await Promise.all([api("/api/stats"), api("/api/analyses?limit=1000"), api("/api/alerts")]);
  } catch (e) {
    if (v !== visit) return;
    $("#ov").innerHTML = errorCard("The overview could not be loaded", e.message, "#/overview");
    return;
  }
  if (v !== visit) return;
  renderOverview(s, list, alerts);
  if (list.some(a => a.status === "running" || a.status === "queued")) {
    pollTimer = setInterval(async () => {
      const [st, l, al] = await Promise.all([api("/api/stats").catch(() => null), api("/api/analyses?limit=1000").catch(() => null), api("/api/alerts").catch(() => null)]);
      if (v !== visit || !l || !st) return;
      renderOverview(st, l, al, false);
      if (!l.some(a => a.status === "running" || a.status === "queued")) { clearInterval(pollTimer); overview(); }
    }, 2000);
  }
}
// Every number below is computed from /api/stats, /api/analyses and /api/alerts. Nothing is sample data.
function renderOverview(s, list, alerts, animate = true) {
  const fx = animate ? " fade" : "";  // refresh ticks re-render without replaying the fade-in
  const done = list.filter(a => a.status === "done");
  const count = k => done.filter(a => a.decision === k).length;
  const normal = count("normal"), review = count("potentially_suspicious") + count("unclassified_anomaly");
  const pct = (n, d) => d ? Math.round((n / d) * 100) : 0;
  const videos = list.filter(a => a.kind === "video").length, images = list.length - videos;
  const kpis = [
    ["Total analyses", list.length, `${videos} video${videos === 1 ? "" : "s"} · ${images} image${images === 1 ? "" : "s"}`],
    ["Normal results", normal, done.length ? `${pct(normal, done.length)}% of ${done.length} completed` : "no completed analyses yet"],
    ["Results to review", review, "potentially suspicious or potential anomaly"],
    ["People detected", s.people, "images: count · videos: max in one frame"],
  ];
  const running = list.filter(a => a.status === "running" || a.status === "queued").length;
  $("#ov").innerHTML = `<div class="grid cols-4" id="kpis">${kpis.map(([l, v, sub]) =>
    `<div class="card kpi${fx}"><div class="l">${l}</div><div class="v num">${v}</div><div class="s">${sub}</div></div>`).join("")}</div>
    <div class="grid cols-2" style="margin-top:16px">
      <div class="card${fx}"><div class="card-h">Result mix <span class="note">${done.length} completed</span></div><div class="pad">${resultMix(done)}</div></div>
      <div class="card${fx}"><div class="card-h">Alert status <span class="note">${(alerts || []).length} alert${(alerts || []).length === 1 ? "" : "s"}</span></div><div class="pad">${alertMix(alerts || [])}</div></div>
    </div>
    ${humanReviewCard(alerts, fx)}
    <div class="card${fx}" style="margin-top:16px"><div class="card-h">Analyses per day <span class="note">last 14 days${running ? ` · ${running} running or queued` : ""}</span></div><div class="pad">${dayBars(list)}</div></div>
    <div class="card${fx}" style="margin-top:16px"><div class="card-h" style="display:flex;justify-content:space-between;align-items:center;gap:8px"><span>Recent activity</span><a class="btn sm" href="#/reports">All analyses</a></div><div id="recent">${historyTable(list.slice(0, 12), alerts)}</div></div>`;
}
function segBar(items) {
  const total = items.reduce((n, x) => n + x.value, 0);
  if (!total) return `<div class="empty" style="padding:12px 0">Nothing to show yet.</div>`;
  return `<div class="seg-bar" role="img" aria-label="${esc(items.map(x => `${x.label} ${x.value}`).join(", "))}">${items.filter(x => x.value).map(x =>
    `<i style="width:${(x.value / total) * 100}%;background:${x.color}" title="${esc(x.label)}: ${x.value}"></i>`).join("")}</div>
    <ul class="legend">${items.map(x => `<li><span><i style="background:${x.color}"></i>${esc(x.label)}</span><span class="num">${x.value} <span class="note">(${pct0(x.value, total)}%)</span></span></li>`).join("")}</ul>`;
}
const pct0 = (n, d) => (d ? Math.round((n / d) * 100) : 0);
function resultMix(done) {
  const keys = ["normal", "specific_activity", "insufficient_evidence", "unclassified_anomaly", "potentially_suspicious"];
  const items = keys.map(k => ({ label: k === "normal" ? "Normal" : LABELS[k], color: COLORS[k],
    value: done.filter(a => a.decision === k).length }));
  const note = done.some(a => a.kind === "image" && a.decision === "normal")
    ? `<p class="note" style="margin:10px 0 0">Image results with no supported objects of concern are counted as Normal.</p>` : "";
  return segBar(items) + note;
}
const REVIEW_COLORS = { new: "#e9ad4b", escalated: "#f26b5b", confirmed: "#5bbfd0", dismissed: "#7c8897" };
function alertMix(alerts) {
  return segBar(["new", "escalated", "confirmed", "dismissed"].map(st => ({ label: st === "new" ? "Not reviewed" : st[0].toUpperCase() + st.slice(1),
    color: REVIEW_COLORS[st], value: alerts.filter(a => a.review_status === st).length })));
}
// Analyses per local day, last 14 days, stacked images (bottom) and videos (top).
function dayBars(list) {
  const today = new Date(); today.setHours(0, 0, 0, 0);
  const days = Array.from({ length: 14 }, (_, i) => { const d = new Date(today); d.setDate(today.getDate() - (13 - i)); return { d, img: 0, vid: 0 }; });
  for (const a of list) {
    if (!a.created) continue;
    const c = new Date(a.created); c.setHours(0, 0, 0, 0);
    const slot = days.find(x => x.d.getTime() === c.getTime());
    if (slot) a.kind === "video" ? slot.vid++ : slot.img++;
  }
  const totalN = days.reduce((n, x) => n + x.img + x.vid, 0);
  if (!totalN) return `<div class="empty" style="padding:12px 0">No analyses in the last 14 days.</div>`;
  const max = Math.max(1, ...days.map(x => x.img + x.vid));
  const W = 840, H = 150, bw = W / days.length, base = H;
  let svg = `<svg class="bars" viewBox="0 0 ${W} ${H + 22}" role="img" aria-label="Analyses per day, last 14 days">`;
  days.forEach((x, i) => {
    const hi = (x.img / max) * (H - 8), hv = (x.vid / max) * (H - 8), xx = i * bw + bw * 0.18, w = bw * 0.64;
    const title = `${x.d.toLocaleDateString(undefined, { day: "2-digit", month: "short" })}: ${x.img} image(s), ${x.vid} video(s)`;
    svg += `<g><title>${esc(title)}</title>`;
    if (hi) svg += `<rect class="bar-img" x="${xx}" y="${base - hi}" width="${w}" height="${hi}" rx="2"/>`;
    if (hv) svg += `<rect class="bar-vid" x="${xx}" y="${base - hi - hv}" width="${w}" height="${hv}" rx="2"/>`;
    svg += `</g>`;
    if (i % 2 === 1 || i === 13) svg += `<text class="ax" x="${i * bw + bw / 2}" y="${H + 16}" text-anchor="middle">${x.d.toLocaleDateString(undefined, { day: "2-digit", month: "short" })}</text>`;
  });
  svg += `</svg><ul class="legend legend-inline"><li><span><i style="background:var(--info)"></i>Images</span></li><li><span><i style="background:var(--accent)"></i>Videos</span></li></ul>`;
  return svg;
}
// Shown in place of a section when a request fails; the message comes from the server.
function errorCard(title, msg, hash) {
  return `<div class="card pad err-card" role="alert"><b>${esc(title)}</b>
    <p class="note" style="margin:6px 0 10px">${esc(msg || "Unknown error")}</p>
    <a class="btn sm" href="${hash}" onclick="setTimeout(()=>route(),0)">Retry</a></div>`;
}
// ---- delete an analysis. Uses DELETE /api/analyses/{id}; the server refuses queued or running analyses (409).
function deleteRowHtml(id, filename) {
  return `<div class="danger-row"><span class="note">Delete this analysis permanently, with its result files and alerts.</span>
    <button class="btn sm danger" data-del="${esc(id)}" data-name="${esc(filename)}">Delete analysis</button></div>`;
}
async function deleteAnalysis(id, name) {
  const ok = confirm(`Delete "${name}"?\n\nThis permanently removes the analysis record, its result files and any alerts created from it. ` +
    `Your original file on this computer is not changed.\n\nThis cannot be undone.`);
  if (!ok) return;
  try { await api(`/api/analyses/${encodeURIComponent(id)}`, { method: "DELETE" }); }
  catch (e) { toast(`Not deleted: ${e.message}`, true); return; }
  toast(`Deleted ${name}`);
  refreshBadges();
  if (/^#\/(image|video)\//.test(location.hash)) location.hash = "#/reports";
  else route();
}
document.addEventListener("click", e => {
  const b = e.target.closest("[data-del]");
  if (!b) return;
  e.preventDefault(); e.stopPropagation();
  deleteAnalysis(b.dataset.del, b.dataset.name);
});
// The human decision comes from /api/alerts (alerts carry analysis_id and human_review).
function reviewCell(a, alerts) {
  if (a.status !== "done" || !alerts) return `<span class="note">–</span>`;
  const mine = alerts.filter(x => x.analysis_id === a.id);
  if (!mine.length) return `<span class="note">No flagged events</span>`;
  return reviewHistoryCell(mine);
}
function historyTable(list, alerts) {
  if (!list.length) return `<div class="empty">No analyses yet. Upload an image or a video to start.</div>`;
  return `<table class="t stack-m"><thead><tr><th></th><th>File</th><th>Type</th><th>AI result</th><th>Human review</th><th>People</th><th>Events</th><th>Analysed</th><th></th></tr></thead><tbody>
  ${list.map(a => {
    const thumb = a.status === "done" ? (a.kind === "image" ? `/media/${a.id}/annotated.jpg` : `/media/${a.id}/frames/thumbnail.jpg`) : "";
    const res = a.status === "done" ? decisionBadge(a) :badge(a.status, a.status === "running" ? `running ${Math.round((a.progress || 0) * 100)}%` : a.status);
    return `<tr class="click" onclick="location.hash='#/${a.kind}/${a.id}'">
      <td class="stack-skip">${thumb ? `<img class="thumb" src="${thumb}" alt="" loading="lazy">` : `<div class="thumb"></div>`}</td>
      <td class="stack-title">${esc(a.filename)}</td><td data-label="Type">${a.kind}</td><td data-label="AI result">${res}</td><td data-label="Human review">${reviewCell(a, alerts)}</td>
      <td class="num" data-label="People">${a.people ?? "–"}</td><td class="num" data-label="Events">${a.events ?? "–"}</td><td class="num" data-label="Analysed">${fmtDate(a.created)}</td>
      <td class="stack-open"><a class="btn sm" href="#/${a.kind}/${a.id}" onclick="event.stopPropagation()">Open</a></td></tr>`;
  }).join("")}</tbody></table>`;
}

/* ======================================================= upload helper */
function dropZone(id, accept, text, onFile) {
  const el = $(id);
  el.innerHTML = `<input type="file" accept="${accept}">${text}`;
  const input = $("input", el);
  el.onclick = () => input.click();
  input.onchange = () => {
    const file = input.files[0];
    input.value = "";                    // clear the picker so choosing the same file again fires a change
    if (file) onFile(file);
  };
  el.ondragover = e => { e.preventDefault(); el.classList.add("over"); };
  el.ondragleave = () => el.classList.remove("over");
  el.ondrop = e => { e.preventDefault(); el.classList.remove("over"); e.dataTransfer.files[0] && onFile(e.dataTransfer.files[0]); };
}

/* ======================================================= image */
async function imagePage(id) {
  view.innerHTML = `<div class="head"><div><h1>Image analysis</h1><p>People count, objects and objects of concern in a single image</p></div></div>
    <div class="drop" id="drop"></div><div id="out" style="margin-top:18px"></div>`;
  const opened = visit;
  dropZone("#drop", "image/*", `<b>Drop an image here</b> or click to choose<br><span class="note">JPEG, PNG, BMP, WebP or TIFF</span>`, async f => {
    const v = ++visit;                   // a newer choice replaces an older one that is still running
    $("#out").innerHTML = `<div class="card pad"><span class="spin"></span>&nbsp; Detecting people and objects… (the first run loads the models)</div>`;
    const fd = new FormData(); fd.append("file", f);
    try {
      const r = await api("/api/analyze/image", { method: "POST", body: fd });
      refreshBadges();
      if (v !== visit) { toast(`${r.filename}: analysis finished. Open it from Reports.`); return; }
      history.replaceState(null, "", `#/image/${r.id}`);
      renderImage(r.id, r.result, r.filename, r.alerts);
    } catch (e) {
      if (v === visit) $("#out").innerHTML = "";
      toast(e.message, true);
    }
  });
  if (id) {
    try {
      const a = await api(`/api/analyses/${id}`);
      if (opened === visit && a.result) renderImage(id, a.result, a.filename, a.alerts);
    } catch (e) { if (opened === visit) toast(e.message, true); }
  }
}
function renderImage(id, r, filename, alerts) {
  const d = r.decision;
  const ref = r.anomaly.reference || {};
  $("#out").innerHTML = `<div class="grid cols-main fade">
    <div class="card"><img class="media" src="/media/${id}/${esc(r.annotated)}?v=${id}" alt="Annotated image">
      <div class="stat-row"><div><b class="num">${r.people_count}</b><span>people detected</span></div>
      <div><b class="num">${r.objects.reduce((n, o) => n + o.count, 0)}</b><span>other objects</span></div>
      <div><b class="num">${r.concern_objects.length}</b><span>objects of concern</span></div>
      <div><b class="num">${r.width}×${r.height}</b><span>${esc(filename)}</span></div></div></div>
    <div class="grid">
      <div class="card pad"><div class="status-big"><span class="dot" style="background:${COLORS[d.status]}"></span>${esc(d.status_label)}</div>
        <p class="note" style="margin:0">${esc(d.reason)}</p>
        <p class="note" style="margin:10px 0 0">The system only detects objects from its supported classes. Undetected or unrecognised objects may still be present.</p>${(alerts || []).map(reviewControl).join("")}</div>
      <div class="card"><h2>Objects</h2><div class="pad">${r.objects.length ? `<ul class="list">${r.objects.map(o =>
        `<li><span>${esc(o.label)}</span><span class="num note">${o.count} · max ${o.max_score.toFixed(2)}</span></li>`).join("")}</ul>` :
        `<span class="note">No objects other than people above the confidence threshold.</span>`}</div></div>
      <div class="card"><h2>Activity &amp; anomaly</h2><div class="pad"><dl class="kv">
        <dt>Activity</dt><dd>${badge("none", "not supported")}<div class="note">${esc(r.activities.reason)}</div></dd>
        <dt>Anomaly</dt><dd>${badge("none", "not applicable")}<div class="note">${esc(r.anomaly.reason)}</div>
        ${ref.ratio_to_ped2_normal ? `<div class="note">Reference: k-NN distance is ×${ref.ratio_to_ped2_normal} the UCSD Ped2 normal median (scene mismatch, not an anomaly score).</div>` : ""}</dd></dl>
        <div class="prov"><b>People &amp; objects:</b> Faster R-CNN MobileNetV3 (COCO).<br><b>Reference distance:</b> ResNet-18 → PCA → k-NN (UCSD Ped2).<br>Processed in ${r.processing_s} s on CPU.</div></div></div>
    </div></div>`;
  $("#out").insertAdjacentHTML("beforeend", deleteRowHtml(id, filename));
}

/* ======================================================= video */
async function videoPage(id) {
  view.innerHTML = `<div class="head"><div><h1>Video analysis</h1><p>People tracking, unusual segments and alerts over time</p></div></div>
    <div id="upload"><div class="drop" id="drop"></div>
    <div class="opts"><label>Detector sampling <select id="speed"><option value="fast">Fast · 1 frame/s</option>
      <option value="balanced" selected>Balanced · 2 frames/s</option><option value="detailed">Detailed · 4 frames/s</option></select></label>
      <label>Anomaly sensitivity <select id="sens"><option value="high">High (z ≥ 3.0)</option>
      <option value="default" selected>Default (z ≥ 3.5)</option><option value="low">Low (z ≥ 4.5)</option></select></label>
      <span class="note">CPU estimate: about 5–8× the video length on “Balanced”, less on “Fast”.</span></div></div>
    <div id="out" style="margin-top:18px"></div>`;
  dropZone("#drop", "video/*,.avi,.mkv", `<b>Drop a surveillance video here</b> or click to choose<br><span class="note">MP4, AVI, MOV, MKV, WebM · analysed up to 10 minutes</span>`, async f => {
    clearInterval(pollTimer);
    const v = ++visit;
    const fd = new FormData();
    fd.append("file", f); fd.append("speed", $("#speed").value); fd.append("sensitivity", $("#sens").value);
    $("#out").innerHTML = `<div class="card pad fade"><div style="display:flex;justify-content:space-between;gap:12px">
      <div><b>${esc(f.name)}</b> <span class="note" id="upmsg">Uploading…</span></div><span class="num note" id="uppct">0%</span></div>
      <div class="progress"><i id="upbar"></i></div></div>`;
    try {
      const r = await uploadVideo(fd, frac => {
        if (v !== visit) return;
        const pct = Math.round(frac * 100);
        $("#upbar").style.width = pct + "%"; $("#uppct").textContent = pct + "%";
        $("#upmsg").textContent = frac >= 1 ? "Checking the video…" : "Uploading…";
      });
      if (v !== visit) { toast(`${f.name}: uploaded and added to the queue.`); refreshBadges(); return; }
      location.hash = `#/video/${r.id}`;
    } catch (e) {
      if (v === visit) $("#out").innerHTML = "";
      toast(e.message, true);
    }
  });
  if (id) watchVideo(id);
}
// fetch() cannot report upload progress, so the video upload uses XMLHttpRequest. Rejects with the server's message.
function uploadVideo(fd, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/analyze/video");
    xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (_) { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error((body && body.detail) || xhr.statusText || "The upload failed"));
    };
    xhr.onerror = () => reject(new Error("The upload was interrupted. Check that the dashboard is still running, then try again."));
    xhr.send(fd);
  });
}
function fmtDur(sec) { return sec < 90 ? `${Math.max(1, Math.round(sec))} s` : `${Math.round(sec / 60)} min`; }
function queueText(s) {
  if (s.status === "queued") {
    if (!s.queue_position) return "Waiting to start";
    return s.queue_position === 1 ? "Next in the queue" : `${s.queue_position - 1} ahead in the queue`;
  }
  if (s.status === "running" && s.eta_s != null) return `About ${fmtDur(s.eta_s)} left (estimate)`;
  return "";
}

async function watchVideo(id) {
  const v = visit;
  let a;
  try { a = await api(`/api/analyses/${id}`); } catch (e) { if (v === visit) toast(e.message, true); return; }
  if (v !== visit) return;
  if (a.status === "done") { renderVideo(id, a); return; }
  if (a.status === "failed") {
    $("#out").innerHTML = `<div class="card pad">${badge("failed", "failed")} <b>${esc(a.filename)}</b><p class="note">${esc(a.error)}</p>${deleteRowHtml(id, a.filename)}</div>`;
    return;
  }
  if (a.status === "cancelled") {
    $("#out").innerHTML = `<div class="card pad">${badge("cancelled", "cancelled")} <b>${esc(a.filename)}</b><p class="note">This analysis was cancelled before it finished. No result was saved.</p>${deleteRowHtml(id, a.filename)}</div>`;
    return;
  }
  $("#out").innerHTML = `<div class="card pad fade"><div style="display:flex;justify-content:space-between;gap:12px">
    <div><b>${esc(a.filename)}</b> <span class="note" id="pmsg">${esc(a.message || "Queued")}</span></div>
    <span class="num note" id="ppct">0%</span></div><div class="progress"><i id="pbar"></i></div>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:10px;flex-wrap:wrap">
      <span class="note" id="pinfo"></span><button class="btn sm danger" id="pcancel">Cancel analysis</button></div>
    <div class="note" style="margin-top:8px">Detecting and tracking people, scoring every frame sample with the anomaly model. You can leave this page; the analysis continues. A cancelled analysis keeps no result.</div></div>`;
  let cancelling = false;
  $("#pcancel").onclick = async () => {
    $("#pcancel").disabled = true;
    try {
      const r = await api(`/api/analyses/${id}/cancel`, { method: "POST" });
      if (v !== visit) return;
      if (r.status === "cancelled") { clearInterval(pollTimer); watchVideo(id); refreshBadges(); return; }
      cancelling = true;
      $("#pinfo").textContent = "Cancelling… it stops at its next step.";
    } catch (e) { if (v === visit) $("#pcancel").disabled = false; toast(e.message, true); }
  };
  const tick = async () => {
    try {
      const s = await api(`/api/analyses/${id}`);
      if (v !== visit) return;
      if (["done", "failed", "cancelled"].includes(s.status)) { clearInterval(pollTimer); watchVideo(id); refreshBadges(); return; }
      const p = Math.round((s.progress || 0) * 100);
      $("#pbar").style.width = p + "%"; $("#ppct").textContent = p + "%"; $("#pmsg").textContent = s.message || "";
      if (!cancelling) $("#pinfo").textContent = queueText(s);
    } catch (_) { /* keep polling */ }
  };
  pollTimer = setInterval(tick, 1000);
  tick();
}
function renderVideo(id, a) {
  const r = a.result, d = r.decision, an = r.anomaly;
  const src = r.preview ? `/media/${id}/${encodeURIComponent(r.preview)}` : null;
  $("#out").innerHTML = `${researchDatasetNote(a.dataset_context)}<div class="grid cols-main fade">
    <div class="grid">
      <div class="card">${src ? `<video class="media" id="vid" src="${src}" controls preload="auto" ${r.thumbnail ? `poster="/media/${id}/${esc(r.thumbnail)}"` : ""}></video>` :
        `<div class="pad note">Browser preview unavailable for this codec; frames and timestamps below are still valid.</div>`}
        <div class="timeline">${timelineSvg(r)}</div>
        <div class="tl-legend"><span><i style="background:#4d8dff"></i>anomaly z (within this video)</span>
          <span><i style="background:transparent;border-top:1.5px dashed #8794a3;height:0"></i>threshold z = ${an.z_threshold ?? "–"}</span>
          ${Object.keys(LABELS).filter(k => d.events.some(e => e.category === k)).map(k => `<span><i style="background:${COLORS[k]}"></i>${esc(LABELS[k])}</span>`).join("")}
          ${(r.gesture_activity?.observations || []).length ? `<span><i style="background:#a98bff"></i>upper-body movement (experimental)</span>` : ""}
          <span><i style="background:#5d6a79"></i>people in frame</span></div>
        <div class="stat-row"><div><b class="num">${fmtT(r.duration_s)}</b><span>duration · ${r.fps} fps</span></div>
          <div><b class="num">${r.people_max}</b><span>max people in one frame</span></div>
          <div><b class="num">${r.people_counting?.unique_estimate ?? r.people_distinct}</b><span>unique people (approx.)</span></div>
          <div><b class="num">${d.alert_count ?? d.alerts.length}</b><span>alerts to check</span></div>
          <div><b class="num">${d.review_count ?? (d.events.length - (d.alert_count ?? d.alerts.length))}</b><span>potential anomalies to review · ${d.events.length} events</span></div></div></div>
      <div><div class="card-h ev-head"><span>Events — click to jump to the moment in the video</span>${d.events.length > 1 ? `<span class="ev-nav"><button class="btn sm" id="ev-prev" aria-label="Previous event">‹ Previous</button><span class="note num" id="ev-pos">–</span><button class="btn sm" id="ev-next" aria-label="Next event">Next ›</button></span>` : ""}</div>
        <div class="events" id="events">${d.events.length ? d.events.map(eventCard(id, a.alerts)).join("") :
          `<div class="card empty">No unusual segments, fast movement or objects of concern were found.</div>`}</div></div>
    </div>
    <div class="grid">
      ${r.decode_warning ? `<div class="card pad"><b>The video could not be read to the end</b><p class="note">${esc(r.decode_warning)}</p></div>` : ""}
      ${cameraWarning(r.camera_motion)}
      <div class="card pad"><div class="status-big"><span class="dot" style="background:${COLORS[d.status]}"></span>${esc(d.status_label)}</div>
        <p class="note" style="margin:0">${statusText(d)}</p>${d.notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}${tallyHtml(d)}</div>
      <div class="card"><h2>Evidence summary</h2><div class="pad"><dl class="kv">
        <dt>Anomaly model</dt><dd>${an.status === "ok" ? `${an.events.length} unusual segment(s)` : badge("insufficient_evidence")}</dd>
        <dt>Fast movement</dt><dd>${r.fast_movement.length} episode(s)</dd>
        <dt>People counting</dt><dd>max ${r.people_max} in one frame · ~${r.people_counting?.unique_estimate ?? r.people_distinct} unique (approx.)</dd>
        <dt>Sitting / standing / walking (experimental)</dt><dd>${postureShort(r.posture)}</dd>
        <dt>Activity (experimental)</dt><dd>${activityShort(r.activity)}</dd>
        <dt>Upper-body movement</dt><dd>${gestureShort(r.gesture_activity)} <span class="b experimental">Experimental</span></dd>
        <dt>Camera</dt><dd>${cameraShort(r.camera_motion)}</dd>
        <dt>Objects of concern</dt><dd>${r.objects_of_concern.length ? r.objects_of_concern.map(o => `${esc(o.label)} ×${o.n}`).join(", ") : "none"}</dd>
        <dt>Other objects</dt><dd>${r.objects.slice(0, 6).map(o => `${esc(o.label)} (${o.detections})`).join(", ") || "none"}</dd>
        <dt>Not detectable</dt><dd class="note">fighting, snatching, firearms — see Models &amp; limits</dd></dl></div></div>
      ${peopleCard(r.people_counting)}
      ${postureCard(r.posture)}
      ${activityCard(r.activity, r.combined)}
      ${gestureCard(r.gesture_activity)}
      <div id="motion-slot" data-aid="${id}"><div class="card pad note">Motion-pattern check: loading status…</div></div>
      <div class="card"><h2>Processing</h2><div class="pad"><dl class="kv">
        <dt>File</dt><dd>${esc(a.filename)}</dd>
        <dt>Detector</dt><dd>${r.sampling.detect_fps} frames/s</dd>
        <dt>Anomaly model</dt><dd>${r.sampling.anomaly_fps} frames/s, motion over ${r.sampling.motion_offset_s}s</dd>
        <dt>Scene vs Ped2</dt><dd>${an.ratio_to_ped2_normal ? `×${an.ratio_to_ped2_normal} median distance` : "–"}</dd>
        <dt>Time</dt><dd>${r.processing_s} s on CPU</dd></dl>
        <div class="prov"><a class="btn sm" href="/api/analyses/${id}/report.csv">CSV report</a> <a class="btn sm" href="/reports/${id}" target="_blank">Printable report</a></div></div></div>
    </div></div>`;
  $("#out").insertAdjacentHTML("beforeend", deleteRowHtml(id, a.filename));
  loadMotion(id);
  const vid = $("#vid");
  const svg = $("#tl");
  if (svg) {
    svg.onclick = e => {
      const b = svg.getBoundingClientRect();
      seek(((e.clientX - b.left) / b.width) * r.duration_s);
    };
  }
  document.querySelectorAll(".gobs").forEach(el => (el.onclick = () => seek(parseFloat(el.dataset.t))));
  document.querySelectorAll(".ev").forEach(el => (el.onclick = () => {
    document.querySelectorAll(".ev").forEach(x => x.classList.remove("on"));
    el.classList.add("on");
    seek(parseFloat(el.dataset.t));
  }));
  function seek(t) {
    if (!vid) return;
    vid.currentTime = Math.max(0, t);
    vid.scrollIntoView({ behavior: "smooth", block: "center" });
    vid.play().catch(() => {});
  }
  // Previous / next event: time order, same seek as clicking an event card.
  const order = d.events.map((_, i) => i).sort((x, y) => d.events[x].start_s - d.events[y].start_s);
  let evCur = -1;
  const goEvent = k => {
    if (!order.length) return;
    evCur = Math.min(order.length - 1, Math.max(0, k));
    const idx = order[evCur];
    document.querySelectorAll(".ev").forEach(x => x.classList.remove("on"));
    const el = document.querySelectorAll(".ev")[idx];
    if (el) { el.classList.add("on"); el.scrollIntoView({ behavior: "smooth", block: "nearest" }); }
    seek(Math.max(0, d.events[idx].start_s - 1));
    const pos = $("#ev-pos"); if (pos) pos.textContent = `${evCur + 1} of ${order.length}`;
  };
  const prevBtn = $("#ev-prev"), nextBtn = $("#ev-next");
  if (prevBtn) prevBtn.onclick = () => goEvent(evCur < 0 ? 0 : evCur - 1);
  if (nextBtn) nextBtn.onclick = () => goEvent(evCur + 1);
  if (vid && svg) {
    vid.ontimeupdate = () => {
      const x = (vid.currentTime / r.duration_s) * 1000;
      $("#playhead").setAttribute("x1", x); $("#playhead").setAttribute("x2", x);
    };
  }
}
// Counts of the events in this result, by type. Describes the result; it does not change the decision.
function tallyHtml(d) {
  const cats = {};
  for (const e of d.events) cats[e.category] = (cats[e.category] || 0) + 1;
  const keys = Object.keys(cats);
  if (!keys.length) return "";
  return `<div class="tally"><b class="note">Events by type</b><ul class="glist">${keys.map(k =>
      `<li>${esc(LABELS[k] ?? k)}: <span class="num">${cats[k]}</span></li>`).join("")}</ul>
    <p class="note" style="margin:6px 0 0">Rule: alerts need agreeing evidence; context-dependent cues alone are review or information only.</p></div>`;
}
// EXPERIMENTAL activity recognition (pretrained S3D, Kinetics-400). Separate from the anomaly result.
function activityShort(a) {
  if (!a) return "not checked for this analysis";
  if (a.status === "recognised") return `${esc(a.label_text)} (confidence ${a.confidence.toFixed(2)})`;
  if (a.status === "not_recognised") return "not recognised";
  if (a.status === "insufficient_confidence") return "insufficient confidence";
  if (a.status === "unavailable") return "unavailable (weights not in local cache)";
  return esc(a.status);
}
function activityCard(a, c) {
  if (!a) return "";
  const wins = a.windows || [], segs = a.segments || [];
  const headline = a.status === "recognised"
    ? `<b>${esc(a.label_text)}</b> recognised, confidence ${a.confidence.toFixed(2)}`
    : `<b>${esc({ not_recognised: "Activity not recognised", insufficient_confidence: "Insufficient confidence",
        unavailable: "Activity recognition unavailable", error: "Activity recognition failed",
        disabled: "Activity recognition disabled", insufficient_evidence: "Too short for activity windows" }[a.status] || a.status)}</b>`;
  return `<div class="card"><h2>Activity recognition <span class="b experimental">Experimental</span></h2><div class="pad">
    <p style="margin:0 0 8px">${headline}</p>
    <p class="note" style="margin:0 0 8px">${esc(a.summary || "")}</p>
    ${segs.length ? `<ul class="glist">${segs.map(g => `<li class="gobs" data-t="${Math.max(0, g.start_s - 0.5)}" title="Jump to ${fmtT(g.start_s)}">
        <span class="mono">${fmtT(g.start_s)} – ${fmtT(g.end_s)}</span> · ${esc(g.label_text)} (${g.windows} window${g.windows === 1 ? "" : "s"})</li>`).join("")}</ul>` : ""}
    ${c ? `<div class="combined ${esc(c.level)}"><b>Combined reading (not an alert):</b> ${esc(c.text)}</div>` : ""}
    ${wins.length ? `<details><summary class="note">Every window (${wins.length}; ${a.seconds_per_window ?? "–"} s CPU per window)</summary>
      <ul class="glist note">${wins.map(w => `<li><span class="mono">${fmtT(w.start_s)}–${fmtT(w.end_s)}</span>
        top: ${w.top_kinetics.map(t => `${esc(t.class)} ${t.prob.toFixed(2)}`).join(", ")}
        ${w.label ? ` → <b>${esc(w.label_text)}</b>` : " → not a supported activity"}</li>`).join("")}</ul>
      <p class="note" style="margin:6px 0 0">Model: ${esc(a.model || "")}. Not recognised by this model: ${(a.not_recognised_by_model || []).join(", ")}.</p></details>` : ""}
  </div></div>`;
}
// Moving-camera WARNING: about recording conditions, never suspicious, never an alert.
// People counting: "visible" is exact for each sampled frame; "unique" is an approximate estimate.
function peopleCard(pc) {
  if (!pc) return "";
  const warn = pc.approximate && (pc.approximate_reasons || []).length
    ? `<p class="note">Approximate: ${esc(pc.approximate_reasons.join("; "))}.</p>` : "";
  return `<div class="card"><h2>People counting</h2><div class="pad"><dl class="kv">
    <dt>Visible per frame</dt><dd>max ${pc.visible_max}, median ${pc.visible_median ?? "–"} (exact for each sampled frame)</dd>
    <dt>Unique people</dt><dd>~${pc.unique_estimate} (approximate)</dd>
    <dt>Rule</dt><dd class="note">${esc(pc.rule || "")}</dd>
    <dt>Arrived after start</dt><dd>${pc.entered_after_start ?? "–"}</dd>
    <dt>Left before end</dt><dd>${pc.left_before_end ?? "–"}</dd>
    <dt>Brief detections excluded</dt><dd>${pc.brief_tracks_excluded ?? "–"}</dd></dl>${warn}
    <p class="note">Counting accuracy has not been evaluated on labelled footage.</p></div></div>`;
}

// EXPERIMENTAL sitting / standing / walking. Labels only when a pose backend produces them.
const POSTURE_LABELS = { standing: "Standing", sitting: "Sitting", walking: "Walking",
  uncertain: "Uncertain", not_measurable: "Not measurable" };
function postureShort(p) {
  if (!p) return "–";
  if (p.status === "ok") return `${(p.people || []).length} person(s) with posture segments`;
  return esc(p.summary || p.status);
}
function postureCard(p) {
  if (!p) return "";
  const segs = (p.people || []).flatMap(x => x.segments.map(s => ({ ...s, tid: x.track_id })))
    .sort((a, b) => a.start_s - b.start_s);
  return `<div class="card"><h2>Sitting / standing / walking <span class="b experimental">Experimental</span></h2><div class="pad">
    <p class="note" style="margin:0">${esc(p.summary || "")}</p>
    ${segs.length ? `<ul class="obs">${segs.map(s => `<li class="gobs" data-t="${s.start_s}"><b>${esc(POSTURE_LABELS[s.label] || s.label)}</b> · person #${s.tid} · <span class="mono">${fmtT(s.start_s)} – ${fmtT(s.end_s)}</span></li>`).join("")}</ul>` : ""}
    <p class="note">Thresholds are provisional and not validated; no accuracy is claimed. People whose lower body is not visible are reported as not measurable, never as standing.</p></div></div>`;
}

function cameraShort(c) {
  if (!c) return "not checked for this analysis";
  if (c.status === "moving") return `moving (${Math.round(c.moving_share * 100)}% of samples)`;
  if (c.status === "fixed") return `mostly fixed (moving in ${Math.round(c.moving_share * 100)}% of samples)`;
  return c.status === "unknown" ? "could not be assessed" : esc(c.status);
}
function cameraWarning(c) {
  if (!c || !c.warning) return "";
  return `<div class="card pad cam-warn" role="note"><div class="cam-h">Moving camera — anomaly scores may be unreliable</div>
    <p class="note" style="margin:6px 0 0">${esc(c.message)}</p>
    <p class="note" style="margin:6px 0 0">Camera moving in ${Math.round(c.moving_share * 100)}% of ${c.measured} measured samples
      (median shift ${c.median_shift_rate} frame diagonals/s).</p></div>`;
}
// EXPERIMENTAL upper-body movement observation: descriptive only, never an alert.
function gestureShort(g) {
  if (!g) return "not available for this analysis";
  if (g.status !== "ok") return esc(g.status === "not_measurable" ? "not measurable" : g.status === "insufficient_evidence" ? "video too short" : g.status === "disabled" ? "disabled" : "unavailable");
  return g.people_with_movement ? `${g.people_with_movement} of ${g.people_measured} measurable people` : `none (${g.people_measured} measurable people)`;
}
function gestureCard(g) {
  if (!g) return "";
  const obs = g.observations || [], per = g.per_person || [], nm = g.not_measurable_people || [];
  return `<div class="card"><h2>Upper-body movement <span class="b experimental">Experimental</span></h2><div class="pad">
    <p style="margin:0 0 8px">${esc(g.summary || "")}</p>
    ${obs.length ? `<ul class="glist">${obs.map(o => `<li class="gobs" data-t="${Math.max(0, o.start_s - 0.5)}" title="Jump to ${fmtT(o.start_s)}">
        <span class="mono">${fmtT(o.start_s)} – ${fmtT(o.end_s)}</span> · ${o.duration_s.toFixed(1)} s · ${o.track_ids.length} ${o.track_ids.length === 1 ? "person" : "people"} (${o.track_ids.map(t => "#" + t).join(", ")})</li>`).join("")}</ul>` : ""}
    ${per.length ? `<details><summary class="note">Per person</summary><ul class="glist note">${per.map(e =>
        `<li>Person #${e.track_id}: ${fmtT(e.start_s)} – ${fmtT(e.end_s)} (${e.duration_s.toFixed(1)} s, moving in ${Math.round(e.active_share * 100)}% of samples)</li>`).join("")}</ul></details>` : ""}
    ${nm.length ? `<ul class="glist note" style="margin-top:6px">${nm.map(n => `<li>Person #${n.track_id}: ${esc(n.text)}</li>`).join("")}</ul>` : ""}
    <p class="note" style="margin:8px 0 0">${esc(g.not_interpreted || "")} Only people whose whole body is visible are measured, so that walking can be ruled out from leg movement. No pose model: the upper-body region is a box heuristic.</p>
  </div></div>`;
}
function statusText(d) {
  return {
    normal: "Nothing in this video stood out to the anomaly model, and no supported suspicious evidence was found.",
    insufficient_evidence: "There is not enough video to judge what is unusual.",
    specific_activity: "Only supported, context-dependent activity (e.g. fast movement) was measured. Not an alert.",
    unclassified_anomaly: "Some segments differ from the rest of this video, but the type of activity is not recognised. These are potential anomalies to review, not confirmed abnormal events.",
    potentially_suspicious: "Independent kinds of evidence agree in time, or an object of concern was seen repeatedly. Review the alerts.",
  }[d.status] || "";
}
const eventCard = (id, alerts) => e => `<div class="ev" data-t="${Math.max(0, e.start_s - 1)}">
  ${e.frame_image ? `<img src="/media/${id}/${esc(e.frame_image)}" alt="frame at ${fmtT(e.frame_time_s)}" loading="lazy">` : `<div></div>`}
  <div><h3>${esc(e.title)}</h3><div class="meta">${badge(e.category, LABELS[e.category] ?? e.category)} ${badge(e.level, e.level)}
    <span class="mono">${fmtT(e.start_s)} – ${fmtT(e.end_s)}</span>
    ${e.anomaly_peak_z != null ? `<span title="How far this part differs from the rest of the same video (robust z-score)">difference from this video z ${e.anomaly_peak_z}</span>` : ""}
    ${e.camera_moving ? `<span class="cam-tag">camera moving: scores less reliable</span>` : ""}
    ${e.detector_confidence != null ? `<span>detector ${(+e.detector_confidence).toFixed(2)}</span>` : ""}
    ${e.speed_peak != null ? `<span>${e.speed_peak} body-heights/s</span>` : ""}
    ${e.people_in_frame != null ? `<span>${e.people_in_frame} people</span>` : ""}</div>
    <ul>${e.evidence.map(x => `<li>${esc(x)}</li>`).join("")}</ul>
    ${(alerts || []).filter(x => x.event_id === e.id).map(reviewControl).join("")}</div></div>`;
// Research-only dataset note. The server sends dataset_context only when research.dataset_labels is on
// (configs/app.yaml, off by default). A dataset-folder match is a label, never a detection and never an alert.
function researchDatasetNote(dc) {
  if (!dc || !dc.category) return "";
  return `<div class="dataset-note research-only"><b>Research only:</b> this file's SHA-256 matches the local dataset folder “${esc(dc.category)}”. This is a dataset-membership label, not a detection result. Nothing was detected in this video, and the label does not change the analysis, events or alerts.</div>`;
}

// ---- experimental motion-pattern check (on demand; kept separate from the anomaly pipeline and alerts)
let motionTimer = null;
function motionCard(s) {
  const r = s.result, err = s.error, busy = s.running;
  let body = "";
  if (!r && !busy && !err) body += `<p class="note" style="margin:0">Not run for this video yet.</p>`;
  if (busy) body += `<p class="note" style="margin:0 0 8px"><span class="spin"></span>&nbsp; A check is running.${r ? " The result below is from an earlier run until it finishes." : ""}</p>`;
  if (err) body += `<p class="note" style="margin:0 0 8px">Last run failed at ${esc(fmtDate(err.finished))}: ${esc(err.message)}</p>`;
  if (r) {
    const cls = r.outcome.startsWith("POTENTIAL") ? "review" : r.outcome === "INSUFFICIENT EVIDENCE" ? "insufficient_evidence" : "done";
    body += `<p class="note" style="margin:0 0 8px">${s.showing === "latest" ? "Showing the latest run" : "Showing an earlier run, not the latest"} · finished ${esc(fmtDate(r.finished))}</p>`;
    body += `<div style="margin-bottom:8px">${badge(cls, r.outcome)}</div>`;
    if (r.reason) body += `<p class="note" style="margin:0 0 8px">${esc(r.reason)}</p>`;
    if (r.flagged.length) body += `<p class="note" style="margin:0 0 4px">Windows where a measured feature stood out from the rest of this clip (click to jump):</p>
      <ul class="glist">${r.flagged.map(f => `<li class="mobs" data-t="${Math.max(0, f.t_start_s - 0.5)}">
        <span class="mono">${fmtT(f.t_start_s)} – ${fmtT(f.t_end_s)}</span>${String(f.reason || "").split(" | ").map(part => `<br><span class="note">${esc(part)}</span>`).join("")}</li>`).join("")}</ul>`;
    const share = r.camera_windows_share;
    body += `<dl class="kv" style="margin-top:8px">
      <dt>Camera motion</dt><dd>${share == null ? "–" : `${Math.round(share * 100)}% of windows`} <span class="note">(a median shift above ${esc(r.camera_limit_px)} px per sample counts as camera motion)</span></dd>
      <dt>Repeat score</dt><dd>${r.repeat?.value != null ? esc(r.repeat.value) : "–"} <span class="note">${esc(r.repeat?.note || "")}; descriptive only, not used for flags</span></dd></dl>
      <p class="note" style="margin:8px 0 0">Not measured by this check: ${esc((r.not_measured || []).join(", "))}.</p>
      <details style="margin-top:8px"><summary class="note">Method and settings</summary><p class="note" style="margin:6px 0 0">
        Windows: ${r.windows_total} × ${esc(r.settings.window_s)} s, sampled at ${esc(r.settings.sample_fps)} fps. A flagged window needs a measured feature
        (${(r.measured_features || []).map(esc).join(", ")}) at robust z ≥ ${esc(r.settings.z_threshold)} against this clip; at least ${esc(r.settings.min_windows)} windows; camera-dominated clips are reported as insufficient evidence.
        Run id ${esc(r.run_id)}.</p></details>`;
  }
  return `<div class="card"><h2>${esc(s.label)}</h2><div class="pad">
    <p class="note" style="margin:0 0 10px">Measures visible motion (optical flow) in 1-second windows. It does not identify fighting, violence, aggression, arguments, shouting, facial expressions or physical contact.</p>
    <div class="prov" style="margin-bottom:10px"><button class="btn sm primary" id="motion-run" ${busy ? "disabled" : ""}>${busy ? "Running…" : r || err ? "Run again" : "Run motion-pattern check"}</button>
      <span class="note">Runs only when you click. It does not run after uploads, and it does not change alerts or the report.</span></div>
    ${body}
    <p class="note" style="margin:10px 0 0">${esc(s.disclaimer)}</p></div></div>`;
}
function renderMotion(id, s) {
  const slot = $("#motion-slot");
  if (!slot || slot.dataset.aid !== id) return;  // the user has left this video
  slot.innerHTML = motionCard(s);
  const run = $("#motion-run", slot);
  if (run) run.onclick = async () => {
    run.disabled = true;
    try { renderMotion(id, await api(`/api/analyses/${id}/motion`, { method: "POST" })); }
    catch (e) { toast(e.message, true); loadMotion(id); }
  };
  slot.querySelectorAll(".mobs").forEach(el => (el.onclick = () => {
    const vid = $("#vid");
    if (!vid) return;
    vid.currentTime = Math.max(0, parseFloat(el.dataset.t));
    vid.scrollIntoView({ behavior: "smooth", block: "center" });
    vid.play().catch(() => {});
  }));
  clearTimeout(motionTimer);
  if (s.running) motionTimer = setTimeout(() => loadMotion(id), 2000);
}
async function loadMotion(id) {
  const slot = $("#motion-slot");
  if (!slot || slot.dataset.aid !== id) return;
  try { renderMotion(id, await api(`/api/analyses/${id}/motion`)); }
  catch (e) {
    slot.innerHTML = `<div class="card pad note">Motion-pattern check: status could not be loaded (${esc(e.message)}).</div>`;
  }
}

function timelineSvg(r) {
  const W = 1000, H = 120, P = 34, dur = r.duration_s || 1, an = r.anomaly;
  const X = t => (t / dur) * W;
  const zs = (an.series || []).map(p => p[1]);
  const zthr = an.z_threshold || 3.5;
  const zmax = Math.max(zthr * 1.5, ...zs, 1), zmin = Math.min(-2, ...zs);
  const Y = z => 6 + (1 - (z - zmin) / (zmax - zmin)) * (H - P - 10);
  let s = `<svg id="tl" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Timeline">`;
  for (const e of r.decision.events) {
    s += `<rect x="${X(e.start_s)}" y="0" width="${Math.max(3, X(e.end_s) - X(e.start_s))}" height="${H - P + 2}" fill="${COLORS[e.category]}" opacity=".22"><title>${esc(e.title)} ${fmtT(e.start_s)}–${fmtT(e.end_s)}</title></rect>`;
  }
  if (zs.length) {
    s += `<line x1="0" x2="${W}" y1="${Y(zthr)}" y2="${Y(zthr)}" stroke="#8794a3" stroke-dasharray="5 5" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
    s += `<polyline fill="none" stroke="#4d8dff" stroke-width="1.6" vector-effect="non-scaling-stroke" points="${an.series.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}"/>`;
  }
  for (const o of (r.gesture_activity?.observations || [])) {
    s += `<rect x="${X(o.start_s)}" y="${H - P + 4}" width="${Math.max(3, X(o.end_s) - X(o.start_s))}" height="5" fill="#a98bff" opacity=".85"><title>Upper-body movement (experimental) ${fmtT(o.start_s)}–${fmtT(o.end_s)}</title></rect>`;
  }
  const ps = r.people_series || [], pmax = Math.max(1, ...ps.map(p => p[1]));
  for (const [t, n] of ps) {
    const h = (n / pmax) * (P - 12);
    s += `<rect x="${X(t)}" y="${H - h - 2}" width="${Math.max(1.5, W / Math.max(ps.length, 1) * 0.7)}" height="${h}" fill="#5d6a79"/>`;
  }
  s += `<line id="playhead" x1="0" x2="0" y1="0" y2="${H}" stroke="#dde4ec" stroke-width="1" vector-effect="non-scaling-stroke"/></svg>`;
  return s;
}

/* ======================================================= alerts */
let alertFilter = "new";
async function alertsPage() {
  const v = visit;
  view.innerHTML = `<div class="head"><div><h1>Alerts</h1><p>Events that need a human decision. Confidence values are shown per evidence type.</p></div>
    <div class="filters" id="afilters"><span class="note">Loading…</span></div></div>
    <div class="card fade" id="alist"><div class="pad note"><span class="spin"></span>&nbsp; Loading alerts…</div></div>`;
  let all;
  try { all = await api("/api/alerts"); }
  catch (e) {
    if (v !== visit) return;
    $("#alist").innerHTML = errorCard("Alerts could not be loaded", e.message, "#/alerts"); $("#afilters").innerHTML = "";
    return;
  }
  if (v !== visit) return;
  const countOf = f => f === "all" ? all.length : all.filter(a => a.review_status === f).length;
  $("#afilters").innerHTML = ["new", "all", "confirmed", "dismissed", "escalated"].map(f =>
    `<button class="chip ${f === alertFilter ? "on" : ""}" data-f="${f}">${f === "new" ? "not reviewed" : f} <span class="num">${countOf(f)}</span></button>`).join("");
  document.querySelectorAll(".chip").forEach(c => (c.onclick = () => { alertFilter = c.dataset.f; alertsPage(); }));
  const list = all.filter(a => alertFilter === "all" || a.review_status === alertFilter);
  $("#alist").innerHTML = list.length ? list.map(a => {
    const img = a.frame_image ? `/media/${a.analysis_id}/${esc(a.frame_image)}` : "";
    const link = `#/${a.kind}/${a.analysis_id}`;
    return `<div class="alert-row"><a href="${link}">${img ? `<img src="${img}" alt="" loading="lazy">` : `<div></div>`}</a>
      <div><h3>${esc(a.title)}</h3><div class="meta" style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
        ${badge(a.category, LABELS[a.category] ?? a.category)} ${badge(a.level, a.level)} <span class="note">${esc(a.filename)}</span>
        ${a.start_s != null ? `<a class="mono" href="${link}">${fmtT(a.start_s)} – ${fmtT(a.end_s)}</a>` : ""}</div>
        <div class="scores">${a.anomaly_peak_z != null ? `<span>Anomaly z <b>${a.anomaly_peak_z}</b></span>` : ""}
          ${a.detector_confidence != null ? `<span>Detector confidence <b>${(+a.detector_confidence).toFixed(2)}</b></span>` : ""}
          ${a.speed_peak != null ? `<span>Speed <b>${a.speed_peak}</b> body-heights/s</span>` : ""}</div>
        <ul class="note" style="margin:6px 0 0;padding-left:16px">${a.evidence.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
      <div>${reviewControl(a)}<label class="note">Alert status<br><select data-id="${a.id}">
        ${["new", "confirmed", "dismissed", "escalated"].map(s => `<option ${s === a.review_status ? "selected" : ""}>${s}</option>`).join("")}</select></label>
        <div class="note" style="margin-top:8px">${fmtDate(a.created)}</div></div></div>`;
  }).join("") : `<div class="empty">No ${alertFilter === "all" ? "" : alertFilter + " "}alerts.</div>`;
  document.querySelectorAll("select[data-id]").forEach(s => { let saved = s.value; s.onchange = async () => {
    try {
      await api(`/api/alerts/${s.dataset.id}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ status: s.value }) });
      saved = s.value;
      toast(`Alert marked as ${s.value}`); refreshBadges();
    } catch (e) { s.value = saved; toast(`Not saved: ${e.message}`, true); }  // show what is really stored
  }; });
}

/* ======================================================= reports */
// Reports: filter and sort the completed analyses already loaded from /api/analyses. Nothing is stored.
let reportState = { q: "", kind: "all", result: "all", sort: "newest" };
const RESULT_OPTIONS = ["normal", "specific_activity", "insufficient_evidence", "unclassified_anomaly", "potentially_suspicious"];
async function reportsPage() {
  const v = visit;
  view.innerHTML = `<div class="head"><div><h1>Reports</h1><p>CSV exports and printable reports (use Print → Save as PDF)</p></div>
    <a class="btn" href="/api/reports/history.csv">Download full history (CSV)</a></div>
    <div class="card fade" id="rlist"><div class="pad note"><span class="spin"></span>&nbsp; Loading analyses…</div></div>`;
  let list, alerts;
  try {
    [list, alerts] = await Promise.all([api("/api/analyses?limit=1000"), api("/api/alerts").catch(() => null)]);
    list = list.filter(a => a.status === "done");
  }
  catch (e) { if (v === visit) $("#rlist").innerHTML = errorCard("Reports could not be loaded", e.message, "#/reports"); return; }
  if (v !== visit) return;
  if (!list.length) { $("#rlist").innerHTML = `<div class="empty">No completed analyses yet.</div>`; return; }
  $("#rlist").innerHTML = `<div class="toolbar">
      <input type="search" id="rq" placeholder="Search file name" value="${esc(reportState.q)}" aria-label="Search file name">
      <select id="rk" aria-label="Type"><option value="all">All types</option><option value="image">Images</option><option value="video">Videos</option></select>
      <select id="rr" aria-label="Result"><option value="all">All results</option>${RESULT_OPTIONS.map(k =>
        `<option value="${k}">${esc(k === "normal" ? "Normal" : LABELS[k])}</option>`).join("")}</select>
      <select id="rs" aria-label="Sort"><option value="newest">Newest first</option><option value="oldest">Oldest first</option>
        <option value="name">File name A–Z</option></select>
      <span class="note num" id="rcount" style="margin-left:auto"></span></div>
    <div id="rtable"></div>`;
  $("#rk").value = reportState.kind; $("#rr").value = reportState.result; $("#rs").value = reportState.sort;
  const apply = () => {
    reportState = { q: $("#rq").value.trim().toLowerCase(), kind: $("#rk").value, result: $("#rr").value, sort: $("#rs").value };
    renderReportTable(list, alerts);
  };
  $("#rq").oninput = apply; $("#rk").onchange = apply; $("#rr").onchange = apply; $("#rs").onchange = apply;
  renderReportTable(list, alerts);
}
function renderReportTable(all, alerts) {
  const f = reportState;
  const rows = all.filter(a => (f.kind === "all" || a.kind === f.kind) && (f.result === "all" || a.decision === f.result)
    && (!f.q || String(a.filename).toLowerCase().includes(f.q)));
  const when = a => a.finished || a.created || "";
  rows.sort((a, b) => f.sort === "name" ? String(a.filename).localeCompare(String(b.filename))
    : f.sort === "oldest" ? when(a).localeCompare(when(b)) : when(b).localeCompare(when(a)));
  $("#rcount").textContent = `${rows.length} of ${all.length}`;
  $("#rtable").innerHTML = rows.length ? `<table class="t stack-m"><thead><tr><th>File</th><th>Type</th><th>AI result</th><th>Human review</th><th>Events</th><th>Analysed</th><th></th></tr></thead><tbody>
    ${rows.map(a => `<tr><td class="stack-title"><a href="#/${a.kind}/${a.id}">${esc(a.filename)}</a></td><td data-label="Type">${a.kind}</td><td data-label="AI result">${a.status === "done" ? decisionBadge(a) : badge(a.status, a.status)}</td><td data-label="Human review">${reviewCell(a, alerts)}</td>
      <td class="num" data-label="Events">${a.events ?? 0}</td><td class="num" data-label="Analysed">${fmtDate(a.finished || a.created)}</td>
      <td class="stack-open"><span class="row-actions"><a class="btn sm" href="/api/analyses/${a.id}/report.csv">CSV</a> <a class="btn sm" href="/reports/${a.id}" target="_blank">Report</a> <button class="btn sm danger" data-del="${esc(a.id)}" data-name="${esc(a.filename)}">Delete</button></span></td></tr>`).join("")}
    </tbody></table>` : `<div class="empty">No analyses match these filters.</div>`;
}

/* ======================================================= models */
async function modelsPage() {
  const v = visit;
  view.innerHTML = `<div class="head"><div><h1>Models &amp; limits</h1><p>What each result is based on, and what this system cannot detect</p></div></div><div id="m"><div class="card pad"><span class="spin"></span></div></div>`;
  let m, st;
  try { [m, st] = await Promise.all([api("/api/models"), api("/api/stats").catch(() => null)]); }
  catch (e) { if (v === visit) $("#m").innerHTML = errorCard("Model information could not be loaded", e.message, "#/models"); return; }
  if (v !== visit) return;
  // System status: read live from the server on each page load (no stored or sample values).
  const sys = `<div class="card fade"><h2>System status</h2><div class="pad"><dl class="kv">
      <dt>Web dashboard</dt><dd>responding</dd>
      <dt>Analysis queue</dt><dd>${st ? `${st.queue} video(s) waiting` : `<span class="note">could not be read</span>`}</dd>
      <dt>Anomaly model</dt><dd>${m.anomaly?.error ? `<span class="b insufficient_evidence">unavailable</span> <span class="note">${esc(m.anomaly.error)}</span>` : `loaded · ${esc(m.anomaly?.name ?? "name not reported")}`}</dd>
      <dt>Object detector</dt><dd>${esc(m.detector?.name ?? "name not reported")}</dd>
      <dt>Completed analyses stored</dt><dd>${st ? `${st.videos} video(s) · ${st.images} image(s)` : `<span class="note">could not be read</span>`}</dd>
    </dl><p class="note" style="margin:12px 0 0">Live values from this server. Nothing here is a benchmark or an accuracy figure.</p></div></div>`;
  const card = (t, o) => `<div class="card"><h2>${t}</h2><div class="pad"><dl class="kv">${Object.entries(o).map(([k, v]) =>
    `<dt>${esc(k.replace(/_/g, " "))}</dt><dd>${esc(v)}</dd>`).join("")}</dl></div></div>`;
  // Grouped by the existing status values of the capability list (decision.SUPPORTED via /api/models).
  const groups = [
    ["supported", "Active", "Built-in detectors and rules that run on every analysis."],
    ["experimental", "Experimental", "Labelled EXPERIMENTAL. Not validated on labelled test data and never a confirmed finding."],
    ["not supported", "Not implemented", "This system does not detect these. Listed so the limits are explicit."],
  ];
  const capGroups = groups.map(([st, title, desc], i) => {
    const rows = m.capabilities.filter(c => c.status === st);
    return `<div class="card fade" style="${i ? "margin-top:16px" : ""}"><h2>${title} <span class="note">(${rows.length})</span></h2><div class="pad note">${desc}</div>
      ${rows.length ? `<table class="t cap"><thead><tr><th>Capability</th><th>What it does and its limits</th></tr></thead><tbody>
      ${rows.map(c => `<tr><td>${esc(c.capability)}</td><td class="note">${esc(c.how)}</td></tr>`).join("")}</tbody></table>` : `<div class="empty">None</div>`}</div>`;
  }).join("");
  $("#m").innerHTML = sys + `<div style="margin-top:16px"></div>` + capGroups + `
    <div class="grid" style="grid-template-columns:1fr 1fr;margin-top:16px">${card("People &amp; object detector", m.detector)}${card("Anomaly model (research objectives 1–3)", m.anomaly)}
    ${card("Activity model (experimental)", m.activity)}
    ${card("Tracker", m.tracker)}${card("Decision engine", m.decision)}</div>`;
}

route();
setInterval(refreshBadges, 5000);

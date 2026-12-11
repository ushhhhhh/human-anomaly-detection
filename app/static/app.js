"use strict";
/* Human Anomaly Detection dashboard - plain JS, no build step. */

const $ = (s, el = document) => el.querySelector(s);
const view = $("#view");
const COLORS = { potentially_suspicious: "#f26b5b", unclassified_anomaly: "#e9ad4b",
  specific_activity: "#5bbfd0", insufficient_evidence: "#7c8897", normal: "#46bd8c" };
const LABELS = { potentially_suspicious: "Potentially suspicious", unclassified_anomaly: "Unclassified anomaly",
  specific_activity: "Supported activity", insufficient_evidence: "Insufficient evidence", normal: "Normal activity" };
let pollTimer = null;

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
  view.innerHTML = `<div class="head"><div><h1>Overview</h1><p>Uploads analysed on this machine</p></div>
    <div><a class="btn" href="#/image">Analyse image</a> <a class="btn primary" href="#/video">Analyse video</a></div></div>
    <div class="grid cols-4" id="kpis"></div>
    <div class="card fade" style="margin-top:16px"><div class="card-h">Recent analyses</div><div id="recent"></div></div>`;
  const [s, list] = await Promise.all([api("/api/stats"), api("/api/analyses?limit=12")]);
  $("#kpis").innerHTML = [
    ["Videos analysed", s.videos, ""], ["Images analysed", s.images, ""],
    ["People detected", s.people, "images: count · videos: max in one frame"],
    ["Alerts", s.alerts, `${s.alerts_high} suspicious · ${s.alerts_open} not reviewed`],
  ].map(([l, v, sub]) => `<div class="card kpi fade"><div class="l">${l}</div><div class="v num">${v}</div><div class="s">${sub}</div></div>`).join("");
  $("#recent").innerHTML = historyTable(list);
  if (list.some(a => a.status === "running" || a.status === "queued")) {
    pollTimer = setInterval(async () => {
      if (!location.hash.startsWith("#/overview") && location.hash !== "") return clearInterval(pollTimer);
      const l = await api("/api/analyses?limit=12").catch(() => null);
      if (!l) return;
      $("#recent").innerHTML = historyTable(l);
      if (!l.some(a => a.status === "running" || a.status === "queued")) { clearInterval(pollTimer); overview(); }
    }, 2000);
  }
}
function historyTable(list) {
  if (!list.length) return `<div class="empty">No analyses yet. Upload an image or a video to start.</div>`;
  return `<table class="t"><thead><tr><th></th><th>File</th><th>Type</th><th>Result</th><th>People</th><th>Events</th><th>Analysed</th></tr></thead><tbody>
  ${list.map(a => {
    const thumb = a.status === "done" ? (a.kind === "image" ? `/media/${a.id}/annotated.jpg` : `/media/${a.id}/frames/thumbnail.jpg`) : "";
    const res = a.status === "done" ? badge(a.decision) : badge(a.status, a.status === "running" ? `running ${Math.round((a.progress || 0) * 100)}%` : a.status);
    return `<tr class="click" onclick="location.hash='#/${a.kind}/${a.id}'">
      <td>${thumb ? `<img class="thumb" src="${thumb}" alt="" loading="lazy">` : `<div class="thumb"></div>`}</td>
      <td>${esc(a.filename)}</td><td>${a.kind}</td><td>${res}</td>
      <td class="num">${a.people ?? "–"}</td><td class="num">${a.events ?? "–"}</td><td class="num">${fmtDate(a.created)}</td></tr>`;
  }).join("")}</tbody></table>`;
}

/* ======================================================= upload helper */
function dropZone(id, accept, text, onFile) {
  const el = $(id);
  el.innerHTML = `<input type="file" accept="${accept}">${text}`;
  const input = $("input", el);
  el.onclick = () => input.click();
  input.onchange = () => input.files[0] && onFile(input.files[0]);
  el.ondragover = e => { e.preventDefault(); el.classList.add("over"); };
  el.ondragleave = () => el.classList.remove("over");
  el.ondrop = e => { e.preventDefault(); el.classList.remove("over"); e.dataTransfer.files[0] && onFile(e.dataTransfer.files[0]); };
}

/* ======================================================= image */
async function imagePage(id) {
  view.innerHTML = `<div class="head"><div><h1>Image analysis</h1><p>People count, objects and objects of concern in a single image</p></div></div>
    <div class="drop" id="drop"></div><div id="out" style="margin-top:18px"></div>`;
  dropZone("#drop", "image/*", `<b>Drop an image here</b> or click to choose<br><span class="note">JPEG, PNG, BMP, WebP or TIFF</span>`, async f => {
    $("#out").innerHTML = `<div class="card pad"><span class="spin"></span>&nbsp; Detecting people and objects… (the first run loads the models)</div>`;
    const fd = new FormData(); fd.append("file", f);
    try {
      const r = await api("/api/analyze/image", { method: "POST", body: fd });
      history.replaceState(null, "", `#/image/${r.id}`);
      renderImage(r.id, r.result, r.filename);
      refreshBadges();
    } catch (e) { $("#out").innerHTML = ""; toast(e.message, true); }
  });
  if (id) {
    try {
      const a = await api(`/api/analyses/${id}`);
      if (a.result) renderImage(id, a.result, a.filename);
    } catch (e) { toast(e.message, true); }
  }
}
function renderImage(id, r, filename) {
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
        <p class="note" style="margin:0">${esc(d.reason)}</p></div>
      <div class="card"><h2>Objects</h2><div class="pad">${r.objects.length ? `<ul class="list">${r.objects.map(o =>
        `<li><span>${esc(o.label)}</span><span class="num note">${o.count} · max ${o.max_score.toFixed(2)}</span></li>`).join("")}</ul>` :
        `<span class="note">No objects other than people above the confidence threshold.</span>`}</div></div>
      <div class="card"><h2>Activity &amp; anomaly</h2><div class="pad"><dl class="kv">
        <dt>Activity</dt><dd>${badge("none", "not supported")}<div class="note">${esc(r.activities.reason)}</div></dd>
        <dt>Anomaly</dt><dd>${badge("none", "not applicable")}<div class="note">${esc(r.anomaly.reason)}</div>
        ${ref.ratio_to_ped2_normal ? `<div class="note">Reference: k-NN distance is ×${ref.ratio_to_ped2_normal} the UCSD Ped2 normal median (scene mismatch, not an anomaly score).</div>` : ""}</dd></dl>
        <div class="prov"><b>People &amp; objects:</b> Faster R-CNN MobileNetV3 (COCO).<br><b>Reference distance:</b> ResNet-18 → PCA → k-NN (UCSD Ped2).<br>Processed in ${r.processing_s} s on CPU.</div></div></div>
    </div></div>`;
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
    const fd = new FormData();
    fd.append("file", f); fd.append("speed", $("#speed").value); fd.append("sensitivity", $("#sens").value);
    $("#out").innerHTML = `<div class="card pad"><span class="spin"></span>&nbsp; Uploading ${esc(f.name)}…</div>`;
    try {
      const r = await api("/api/analyze/video", { method: "POST", body: fd });
      location.hash = `#/video/${r.id}`;
    } catch (e) { $("#out").innerHTML = ""; toast(e.message, true); }
  });
  if (id) watchVideo(id);
}
async function watchVideo(id) {
  let a;
  try { a = await api(`/api/analyses/${id}`); } catch (e) { toast(e.message, true); return; }
  if (a.status === "done") { renderVideo(id, a); return; }
  if (a.status === "failed") {
    $("#out").innerHTML = `<div class="card pad">${badge("failed", "failed")} <b>${esc(a.filename)}</b><p class="note">${esc(a.error)}</p></div>`;
    return;
  }
  $("#out").innerHTML = `<div class="card pad fade"><div style="display:flex;justify-content:space-between">
    <div><b>${esc(a.filename)}</b> <span class="note" id="pmsg">${esc(a.message || "Queued")}</span></div>
    <span class="num note" id="ppct">0%</span></div><div class="progress"><i id="pbar"></i></div>
    <div class="note">Detecting and tracking people, scoring every frame sample with the anomaly model. You can leave this page; the analysis continues.</div></div>`;
  const tick = async () => {
    try {
      const s = await api(`/api/analyses/${id}`);
      if (s.status === "done" || s.status === "failed") { clearInterval(pollTimer); watchVideo(id); refreshBadges(); return; }
      const p = Math.round((s.progress || 0) * 100);
      $("#pbar").style.width = p + "%"; $("#ppct").textContent = p + "%"; $("#pmsg").textContent = s.message || "";
    } catch (_) { /* keep polling */ }
  };
  pollTimer = setInterval(tick, 1000);
  tick();
}
function renderVideo(id, a) {
  const r = a.result, d = r.decision, an = r.anomaly;
  const src = r.preview ? `/media/${id}/${encodeURIComponent(r.preview)}` : null;
  $("#out").innerHTML = `<div class="grid cols-main fade">
    <div class="grid">
      <div class="card">${src ? `<video class="media" id="vid" src="${src}" controls preload="auto" ${r.thumbnail ? `poster="/media/${id}/${esc(r.thumbnail)}"` : ""}></video>` :
        `<div class="pad note">Browser preview unavailable for this codec; frames and timestamps below are still valid.</div>`}
        <div class="timeline">${timelineSvg(r)}</div>
        <div class="tl-legend"><span><i style="background:#4d8dff"></i>anomaly z (within this video)</span>
          <span><i style="background:transparent;border-top:1.5px dashed #8794a3;height:0"></i>threshold z = ${an.z_threshold ?? "–"}</span>
          ${Object.keys(LABELS).filter(k => d.events.some(e => e.category === k)).map(k => `<span><i style="background:${COLORS[k]}"></i>${LABELS[k]}</span>`).join("")}
          ${(r.gesture_activity?.observations || []).length ? `<span><i style="background:#a98bff"></i>upper-body movement (experimental)</span>` : ""}
          <span><i style="background:#5d6a79"></i>people in frame</span></div>
        <div class="stat-row"><div><b class="num">${fmtT(r.duration_s)}</b><span>duration · ${r.fps} fps</span></div>
          <div><b class="num">${r.people_max}</b><span>max people in one frame</span></div>
          <div><b class="num">${r.people_distinct}</b><span>tracked people (approx.)</span></div>
          <div><b class="num">${d.alerts.length}</b><span>alerts · ${d.events.length} events</span></div></div></div>
      <div><div class="card-h" style="border:0;padding:4px 2px 10px">Events — click to jump to the moment in the video</div>
        <div class="events" id="events">${d.events.length ? d.events.map(eventCard(id)).join("") :
          `<div class="card empty">No unusual segments, fast movement or objects of concern were found.</div>`}</div></div>
    </div>
    <div class="grid">
      ${cameraWarning(r.camera_motion)}
      <div class="card pad"><div class="status-big"><span class="dot" style="background:${COLORS[d.status]}"></span>${esc(d.status_label)}</div>
        <p class="note" style="margin:0">${statusText(d)}</p>${d.notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}</div>
      <div class="card"><h2>Evidence summary</h2><div class="pad"><dl class="kv">
        <dt>Anomaly model</dt><dd>${an.status === "ok" ? `${an.events.length} unusual segment(s)` : badge("insufficient_evidence")}</dd>
        <dt>Fast movement</dt><dd>${r.fast_movement.length} episode(s)</dd>
        <dt>Upper-body movement</dt><dd>${gestureShort(r.gesture_activity)} <span class="b experimental">Experimental</span></dd>
        <dt>Camera</dt><dd>${cameraShort(r.camera_motion)}</dd>
        <dt>Objects of concern</dt><dd>${r.objects_of_concern.length ? r.objects_of_concern.map(o => `${esc(o.label)} ×${o.n}`).join(", ") : "none"}</dd>
        <dt>Other objects</dt><dd>${r.objects.slice(0, 6).map(o => `${esc(o.label)} (${o.detections})`).join(", ") || "none"}</dd>
        <dt>Not detectable</dt><dd class="note">fighting, snatching, firearms — see Models &amp; limits</dd></dl></div></div>
      ${gestureCard(r.gesture_activity)}
      <div class="card"><h2>Processing</h2><div class="pad"><dl class="kv">
        <dt>File</dt><dd>${esc(a.filename)}</dd>
        <dt>Detector</dt><dd>${r.sampling.detect_fps} frames/s</dd>
        <dt>Anomaly model</dt><dd>${r.sampling.anomaly_fps} frames/s, motion over ${r.sampling.motion_offset_s}s</dd>
        <dt>Scene vs Ped2</dt><dd>${an.ratio_to_ped2_normal ? `×${an.ratio_to_ped2_normal} median distance` : "–"}</dd>
        <dt>Time</dt><dd>${r.processing_s} s on CPU</dd></dl>
        <div class="prov"><a class="btn sm" href="/api/analyses/${id}/report.csv">CSV report</a> <a class="btn sm" href="/reports/${id}" target="_blank">Printable report</a></div></div></div>
    </div></div>`;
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
  if (vid && svg) {
    vid.ontimeupdate = () => {
      const x = (vid.currentTime / r.duration_s) * 1000;
      $("#playhead").setAttribute("x1", x); $("#playhead").setAttribute("x2", x);
    };
  }
}
// Moving-camera WARNING: about recording conditions, never suspicious, never an alert.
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
    unclassified_anomaly: "Some segments are unusual for this video, but the type of activity is not recognised. Review them.",
    potentially_suspicious: "Independent kinds of evidence agree in time, or an object of concern was seen repeatedly. Review the alerts.",
  }[d.status] || "";
}
const eventCard = id => e => `<div class="ev" data-t="${Math.max(0, e.start_s - 1)}">
  ${e.frame_image ? `<img src="/media/${id}/${esc(e.frame_image)}" alt="frame at ${fmtT(e.frame_time_s)}" loading="lazy">` : `<div></div>`}
  <div><h3>${esc(e.title)}</h3><div class="meta">${badge(e.category)} ${badge(e.level, e.level)}
    <span class="mono">${fmtT(e.start_s)} – ${fmtT(e.end_s)}</span>
    ${e.anomaly_peak_z != null ? `<span>anomaly z ${e.anomaly_peak_z}</span>` : ""}
    ${e.detector_confidence != null ? `<span>detector ${(+e.detector_confidence).toFixed(2)}</span>` : ""}
    ${e.speed_peak != null ? `<span>${e.speed_peak} body-heights/s</span>` : ""}
    ${e.people_in_frame != null ? `<span>${e.people_in_frame} people</span>` : ""}</div>
    <ul>${e.evidence.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div></div>`;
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
  view.innerHTML = `<div class="head"><div><h1>Alerts</h1><p>Events that need a human decision. Confidence values are shown per evidence type.</p></div>
    <div class="filters">${["new", "all", "confirmed", "dismissed", "escalated"].map(f => `<button class="chip ${f === alertFilter ? "on" : ""}" data-f="${f}">${f}</button>`).join("")}</div></div>
    <div class="card fade" id="alist"></div>`;
  document.querySelectorAll(".chip").forEach(c => (c.onclick = () => { alertFilter = c.dataset.f; alertsPage(); }));
  const list = (await api("/api/alerts")).filter(a => alertFilter === "all" || a.review_status === alertFilter);
  $("#alist").innerHTML = list.length ? list.map(a => {
    const img = a.frame_image ? `/media/${a.analysis_id}/${esc(a.frame_image)}` : "";
    const link = `#/${a.kind}/${a.analysis_id}`;
    return `<div class="alert-row"><a href="${link}">${img ? `<img src="${img}" alt="" loading="lazy">` : `<div></div>`}</a>
      <div><h3>${esc(a.title)}</h3><div class="meta" style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
        ${badge(a.category)} ${badge(a.level, a.level)} <span class="note">${esc(a.filename)}</span>
        ${a.start_s != null ? `<a class="mono" href="${link}">${fmtT(a.start_s)} – ${fmtT(a.end_s)}</a>` : ""}</div>
        <div class="scores">${a.anomaly_peak_z != null ? `<span>Anomaly z <b>${a.anomaly_peak_z}</b></span>` : ""}
          ${a.detector_confidence != null ? `<span>Detector confidence <b>${(+a.detector_confidence).toFixed(2)}</b></span>` : ""}
          ${a.speed_peak != null ? `<span>Speed <b>${a.speed_peak}</b> body-heights/s</span>` : ""}</div>
        <ul class="note" style="margin:6px 0 0;padding-left:16px">${a.evidence.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
      <div><label class="note">Review status</label><br><select data-id="${a.id}">
        ${["new", "confirmed", "dismissed", "escalated"].map(s => `<option ${s === a.review_status ? "selected" : ""}>${s}</option>`).join("")}</select>
        <div class="note" style="margin-top:8px">${fmtDate(a.created)}</div></div></div>`;
  }).join("") : `<div class="empty">No ${alertFilter === "all" ? "" : alertFilter + " "}alerts.</div>`;
  document.querySelectorAll("select[data-id]").forEach(s => (s.onchange = async () => {
    try {
      await api(`/api/alerts/${s.dataset.id}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ status: s.value }) });
      toast(`Alert marked as ${s.value}`); refreshBadges();
    } catch (e) { toast(e.message, true); }
  }));
}

/* ======================================================= reports */
async function reportsPage() {
  view.innerHTML = `<div class="head"><div><h1>Reports</h1><p>CSV exports and printable reports (use Print → Save as PDF)</p></div>
    <a class="btn" href="/api/reports/history.csv">Download full history (CSV)</a></div><div class="card fade" id="rlist"></div>`;
  const list = (await api("/api/analyses?limit=200")).filter(a => a.status === "done");
  $("#rlist").innerHTML = list.length ? `<table class="t"><thead><tr><th>File</th><th>Type</th><th>Result</th><th>Events</th><th>Analysed</th><th></th></tr></thead><tbody>
    ${list.map(a => `<tr><td><a href="#/${a.kind}/${a.id}">${esc(a.filename)}</a></td><td>${a.kind}</td><td>${badge(a.decision)}</td>
      <td class="num">${a.events ?? 0}</td><td class="num">${fmtDate(a.finished || a.created)}</td>
      <td style="text-align:right"><a class="btn sm" href="/api/analyses/${a.id}/report.csv">CSV</a> <a class="btn sm" href="/reports/${a.id}" target="_blank">Report</a></td></tr>`).join("")}
    </tbody></table>` : `<div class="empty">No completed analyses yet.</div>`;
}

/* ======================================================= models */
async function modelsPage() {
  view.innerHTML = `<div class="head"><div><h1>Models &amp; limits</h1><p>What each result is based on, and what this system cannot detect</p></div></div><div id="m"><div class="card pad"><span class="spin"></span></div></div>`;
  const m = await api("/api/models");
  const card = (t, o) => `<div class="card"><h2>${t}</h2><div class="pad"><dl class="kv">${Object.entries(o).map(([k, v]) =>
    `<dt>${esc(k.replace(/_/g, " "))}</dt><dd>${esc(v)}</dd>`).join("")}</dl></div></div>`;
  $("#m").innerHTML = `<div class="card fade"><h2>Capabilities</h2><table class="t cap"><thead><tr><th>Capability</th><th>Status</th><th>How / why</th></tr></thead><tbody>
    ${m.capabilities.map(c => `<tr><td>${esc(c.capability)}</td><td class="${c.status === "supported" ? "sup" : c.status === "experimental" ? "exps" : "nsup"}">${esc(c.status)}</td><td class="note">${esc(c.how)}</td></tr>`).join("")}</tbody></table></div>
    <div class="grid" style="grid-template-columns:1fr 1fr;margin-top:16px">${card("People &amp; object detector", m.detector)}${card("Anomaly model (research objectives 1–3)", m.anomaly)}
    ${card("Tracker", m.tracker)}${card("Decision engine", m.decision)}</div>`;
}

route();
setInterval(refreshBadges, 5000);

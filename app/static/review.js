"use strict";
/* Human review of flagged items: the Review button, the panel and the dashboard summary.
   Loaded before app.js and uses its helpers (esc, api, toast, badge, fmtT, fmtDate) when called.
   A human decision is saved separately and never changes the AI result shown next to it. */

const REVIEW_STATUS = { pending: "Pending Review", confirmed: "Reviewed – Confirmed",
  incorrect: "Reviewed – Incorrect Detection", uncertain: "Reviewed – Uncertain", unavailable: "Review status unavailable" };
const REVIEW_DECISIONS = [
  ["correct", "Correct detection", "The AI flag matches what I see"],
  ["incorrect", "Incorrect detection", "The AI flag is wrong"],
  ["normal", "Normal activity", "Nothing unusual is happening"],
  ["unusual", "Unusual activity", "Something unusual is happening"],
  ["uncertain", "Uncertain / needs further review", "The evidence is not clear enough"],
  ["other", "Other", "Explain in the text box"]];
const decisionText = d => (REVIEW_DECISIONS.find(x => x[0] === d) || [d, d])[1];
const REVIEW_MAX = 2000;
const reviewBadge = s => badge("hr-" + s, REVIEW_STATUS[s]);

/* ---- pieces placed on the existing pages ---- */
function reviewButton(a, label) {
  const text = a.human_review ? "Review again" : "Review";
  return `<button class="btn sm ${a.human_review ? "" : "primary"}" data-review="${a.id}" aria-label="${text}: ${esc(a.title)}">${label || text}</button>`;
}
function reviewInner(a) {
  const r = a.human_review;
  return `${reviewBadge(a.human_status)} ${a.human_status === "unavailable" ? "" : reviewButton(a)}
    ${r ? `<div class="note">Human decision: <b>${esc(decisionText(r.decision))}</b> · ${fmtDate(r.reviewed_at)}${r.observation ? `<div class="hr-quote">${esc(r.observation)}</div>` : ""}</div>` : ""}`;
}
const reviewControl = a => `<div class="hr-control" data-hr="${a.id}">${reviewInner(a)}</div>`;

// One analysis can hold several flagged items: show the decision when there is one item, counts otherwise.
function reviewHistoryCell(items) {
  const pending = items.filter(a => a.human_status === "pending");
  let text;
  if (items.length === 1) {
    const r = items[0].human_review;
    text = reviewBadge(items[0].human_status) + (r ? `<div class="note">${esc(decisionText(r.decision))}</div>` : "");
  } else {
    text = Object.keys(REVIEW_STATUS).map(s => [s, items.filter(a => a.human_status === s).length]).filter(x => x[1])
      .map(([s, n]) => `<div>${badge("hr-" + s, `${n} × ${REVIEW_STATUS[s]}`)}</div>`).join("");
  }
  return `<div class="hr-cell">${text}${pending.length ? reviewButton(pending[0]) : ""}</div>`;
}

// Same counting rule as /api/human-reviews/stats: each flagged item once, by its newest review.
function humanReviewCard(alerts, fx) {
  const head = `<div class="card${fx}" style="margin-top:16px" id="human-review"><div class="card-h">Human review `;
  if (!alerts || alerts.some(a => a.human_status === "unavailable"))
    return `${head}</div><div class="pad note">Review records could not be read.</div></div>`;
  const n = s => alerts.filter(a => a.human_status === s).length;
  const pending = alerts.filter(a => a.human_status === "pending");
  const cells = [["Pending reviews", n("pending")], ["Completed reviews", alerts.length - n("pending")],
    ["Confirmed detections", n("confirmed")], ["Incorrect detections", n("incorrect")], ["Uncertain cases", n("uncertain")]];
  return `${head}<span class="note">${alerts.length} flagged item${alerts.length === 1 ? "" : "s"}</span></div>
    <div class="hr-stats">${cells.map(([l, v]) => `<div><b class="num">${v}</b><span>${l}</span></div>`).join("")}</div>
    <div class="pad hr-next">${pending.length ? `<span class="note">Next: ${esc(pending[0].title)} · ${esc(pending[0].filename)}</span>${reviewButton(pending[0], "Review next item")}`
      : `<span class="note">${alerts.length ? "Every flagged item has been reviewed." : "Nothing has been flagged yet."}</span>`}</div></div>`;
}

/* ---- panel ---- */
let reviewDlg = null;
window.addEventListener("hashchange", () => { if (reviewDlg) reviewDlg.close(); });   // the panel belongs to its page

// Capture phase: the button also sits inside clickable cards and table rows.
document.addEventListener("click", e => {
  const b = e.target.closest && e.target.closest("[data-review]");
  if (!b) return;
  e.preventDefault(); e.stopPropagation();
  openReview(b.dataset.review);
}, true);

async function openReview(id) {
  if (reviewDlg) return;
  const dlg = reviewDlg = document.createElement("dialog");
  dlg.className = "hr-dialog";
  dlg.setAttribute("aria-labelledby", "hr-title");
  dlg.innerHTML = `<div class="hr-head"><h2 id="hr-title">Review flagged item</h2><button class="btn sm" data-close>Close</button></div>
    <div class="pad note" id="hr-load"><span class="spin"></span>&nbsp; Loading evidence…</div>`;
  const mayClose = () => !dlg._busy && (!dlg._dirty || confirm("Close without saving this review?"));
  dlg.addEventListener("cancel", e => { if (!mayClose()) e.preventDefault(); });
  dlg.addEventListener("keydown", e => {      // browsers may ignore preventDefault on "cancel", so handle Esc here
    if (e.key !== "Escape") return;
    e.preventDefault();
    if (mayClose()) dlg.close();
  });
  dlg.addEventListener("click", e => {
    if (!e.target.closest("[data-close]")) return;
    if (mayClose()) dlg.close(); else e.preventDefault();
  });
  dlg.addEventListener("close", () => { dlg.remove(); if (reviewDlg === dlg) reviewDlg = null; });
  document.body.append(dlg);
  dlg.showModal();
  try {
    const d = await api(`/api/alerts/${id}/human-review`);
    if (reviewDlg === dlg) fillReview(dlg, d);
  } catch (e) {
    if (reviewDlg === dlg) dlg.querySelector("#hr-load").innerHTML = `<b>This item could not be opened</b><br>${esc(e.message)}`;
  }
}

function fillReview(dlg, d) {
  const a = d.alert, last = d.history[0], src = `/media/${a.analysis_id}/${esc(a.frame_image)}`;
  const missing = `<div class="hr-missing"><b>Evidence image not available</b><span>The saved frame could not be found. Check the full analysis before you decide.</span></div>`;
  const when = a.start_s == null ? `Single image, analysed ${fmtDate(a.created)}`
    : `${fmtT(a.start_s)} – ${fmtT(a.end_s)}${d.frame_time_s != null ? ` (frame shown: ${fmtT(d.frame_time_s)})` : ""}`;
  dlg.querySelector("#hr-load").outerHTML = `<form class="hr-body" novalidate>
    <div class="hr-evidence">${d.evidence_available ? `<a href="${src}" target="_blank" title="Open full size"><img src="${src}" alt="Evidence: ${esc(a.title)}"></a>` : missing}
      <div class="hr-ai"><h3>What the AI reported</h3><dl class="kv">
        <dt>${a.kind === "image" ? "Image" : "Video"}</dt><dd>${esc(a.filename)}</dd>
        <dt>Time</dt><dd>${when}</dd>
        <dt>AI label</dt><dd>${badge(a.category, LABELS[a.category] ?? a.category)}<div>${esc(a.title)}</div></dd>
        <dt>Detected object</dt><dd>${d.objects.length ? d.objects.map(o => `${esc(o.label)} (${(+o.score).toFixed(2)})`).join(", ") : `<span class="note">No object of concern linked to this item</span>`}</dd>
        <dt>AI confidence</dt><dd>${a.detector_confidence != null ? `${(+a.detector_confidence).toFixed(2)} <span class="note">(object detector)</span>` : `<span class="note">Not available for this item</span>`}</dd>
        ${a.anomaly_peak_z != null ? `<dt>Anomaly score</dt><dd>z ${a.anomaly_peak_z} <span class="note">(difference from the rest of this video, not a confidence)</span></dd>` : ""}
        <dt>Why it was flagged</dt><dd><ul class="glist">${a.evidence.map(x => `<li>${esc(x)}</li>`).join("")}</ul></dd></dl>
        <a class="btn sm" data-close href="#/${a.kind}/${a.analysis_id}">Open full analysis</a></div></div>
    <div class="hr-human"><h3>Your decision</h3>
      ${last ? `<div class="hr-prev"><b>Already reviewed ${d.history.length === 1 ? "once" : `${d.history.length} times`}.</b> A new review becomes the current decision; earlier ones are kept.
        <ul class="glist">${d.history.map(r => `<li>${fmtDate(r.reviewed_at)}: <b>${esc(decisionText(r.decision))}</b>${r.observation ? ` – ${esc(r.observation)}` : ""}</li>`).join("")}</ul></div>` : ""}
      <fieldset><legend class="note">Choose one</legend>${REVIEW_DECISIONS.map(([v, l, h]) =>
        `<label class="hr-opt"><input type="radio" name="decision" value="${v}"><span><b>${l}</b><small>${h}</small></span></label>`).join("")}</fieldset>
      <label class="hr-text" for="hr-obs">What did you observe? <span class="note" id="hr-need">(optional)</span></label>
      <textarea id="hr-obs" rows="4" maxlength="${REVIEW_MAX}" placeholder="Describe what you see in the evidence"></textarea>
      <div class="hr-err" role="alert"></div>
      <div class="hr-actions"><button type="button" class="btn" data-close>Cancel</button><button type="submit" class="btn primary">Submit Review</button></div>
      <p class="note">Saved as a human decision. It does not change the AI result or train the AI.</p></div></form>`;
  const form = dlg.querySelector("form"), err = dlg.querySelector(".hr-err"), send = dlg.querySelector("[type=submit]");
  const obs = dlg.querySelector("#hr-obs"), img = dlg.querySelector(".hr-evidence img");
  if (img) img.onerror = () => (img.parentElement.outerHTML = missing);
  const submissionId = crypto.randomUUID();   // same id on a retry, so a review is never stored twice
  form.oninput = () => {
    dlg._dirty = true; err.textContent = "";
    dlg.querySelector("#hr-need").textContent = form.elements.decision.value === "other" ? "(required for “Other”)" : "(optional)";
  };
  form.onsubmit = async e => {
    e.preventDefault();
    if (dlg._busy) return;
    const decision = form.elements.decision.value, observation = obs.value.trim();
    if (!decision) { err.textContent = "Choose a decision before submitting."; form.elements.decision[0].focus(); return; }
    if (decision === "other" && !observation) { err.textContent = "Describe what you observed when the decision is “Other”."; obs.focus(); return; }
    dlg._busy = send.disabled = true; send.textContent = "Saving…"; err.textContent = "";
    try {
      const r = await api(`/api/alerts/${a.id}/human-review`, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, observation, submission_id: submissionId, previous_id: last ? last.id : null }) });
      dlg.close();
      toast(`Review saved: ${REVIEW_STATUS[r.status]}`);
      showSavedReview({ ...a, human_review: r, human_status: r.status });
    } catch (ex) {                            // keep the form and the text so nothing typed is lost
      dlg._busy = send.disabled = false; send.textContent = "Submit Review";
      err.textContent = `Not saved: ${ex.message}`;
    }
  };
  form.elements.decision[0].focus({ preventScroll: true });
}

// Result pages update in place (the video keeps its position); list pages reload their counts.
function showSavedReview(a) {
  if (/^#\/(image|video)\//.test(location.hash)) {
    document.querySelectorAll(`[data-hr="${a.id}"]`).forEach(el => (el.innerHTML = reviewInner(a)));
    refreshBadges();
  } else route();
}

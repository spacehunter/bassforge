"""HTML template for the grading page (no external assets)."""

PAGE_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<title>__TITLE__ - Bassforge grading</title>
<style>
:root{--bg:#0e0f12;--card:#181a20;--line:#2a2d36;--fg:#e9eaee;--dim:#9aa0ad;--acc:#4fb3ff;
--keep:#2fbf71;--maybe:#e5b33b;--rej:#e5534b;--warn:#3a1d12;--warnline:#e5803b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
padding:0 12px calc(24px + env(safe-area-inset-bottom))}
header{padding:16px 2px 8px}
h1{font-size:21px;margin:0 0 4px}
.sub{color:var(--dim);font-size:13px}
.warn{background:var(--warn);border:1px solid var(--warnline);border-radius:12px;padding:10px 12px;margin:10px 0;font-size:14px}
.warn b{color:#ffb27a}
.bar{position:sticky;top:0;z-index:5;background:rgba(14,15,18,.96);backdrop-filter:blur(6px);
padding:8px 0;display:flex;gap:6px;align-items:center;flex-wrap:nowrap;border-bottom:1px solid var(--line)}
.bar .prog{flex:1 1 auto;font-size:13px;color:var(--dim);min-width:0}
.bar button{flex:0 0 auto;padding:8px 10px}
.bar .prog b{color:var(--fg)}
button{font:inherit;color:var(--fg);background:#232631;border:1px solid var(--line);border-radius:10px;
padding:8px 12px;min-height:40px;cursor:pointer;-webkit-tap-highlight-color:transparent}
button.pri{background:var(--acc);border-color:var(--acc);color:#04121f;font-weight:600}
nav{display:flex;gap:6px;overflow-x:auto;padding:8px 0;scrollbar-width:none}
nav a{flex:0 0 auto;color:var(--fg);text-decoration:none;background:#1d2028;border:1px solid var(--line);
border-radius:999px;padding:6px 10px;font-size:13px;white-space:nowrap}
h2{font-size:17px;margin:22px 2px 8px;scroll-margin-top:64px}
h2 small{color:var(--dim);font-weight:400}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px;margin:10px 0}
.card.g-keep{border-color:var(--keep)}.card.g-maybe{border-color:var(--maybe)}.card.g-reject{border-color:var(--rej);opacity:.75}
.name{font:600 15px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;word-break:break-all}
.desc{color:var(--dim);font-size:13px;margin:4px 0 8px}
.badge{display:inline-block;font:700 11px/1 system-ui,sans-serif;letter-spacing:.04em;padding:4px 7px;border-radius:6px;
margin:0 0 6px;background:#2b3a55;color:#cfe0ff}
.badge.base{background:#5a3b16;color:#ffe2b8}
.meta{color:var(--dim);font-size:12px;margin-top:-4px;margin-bottom:8px}
audio{width:100%;height:40px;margin:2px 0 6px}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-top:6px}
.grade button{flex:1 1 0;min-width:0}
.grade button.on[data-g=keep]{background:var(--keep);border-color:var(--keep);color:#03140a}
.grade button.on[data-g=maybe]{background:var(--maybe);border-color:var(--maybe);color:#1d1503}
.grade button.on[data-g=reject]{background:var(--rej);border-color:var(--rej);color:#1e0605}
.score{display:flex;gap:6px;flex:1 1 auto}
.score button{flex:1 1 0;padding:8px 0;min-width:40px}
.score button.on{background:var(--acc);border-color:var(--acc);color:#04121f;font-weight:700}
.lbl{font-size:12px;color:var(--dim);width:100%}
label.loop{font-size:13px;color:var(--dim);display:flex;align-items:center;gap:6px}
textarea{width:100%;min-height:44px;background:#11131a;color:var(--fg);border:1px solid var(--line);
border-radius:10px;padding:8px;font:inherit;font-size:14px;resize:vertical;margin-top:8px}
dialog{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:14px;width:min(560px,94vw)}
dialog textarea{min-height:240px;font:12px ui-monospace,monospace}
.toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);background:#262a35;border:1px solid var(--line);
padding:8px 14px;border-radius:10px;font-size:14px;opacity:0;transition:opacity .2s;pointer-events:none}
.toast.on{opacity:1}
.pair .ab{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px}
.pair.tri .ab{grid-template-columns:1fr}
@media (min-width:700px){.pair.tri .ab{grid-template-columns:1fr 1fr 1fr}}
.pair.tri .grade button{font-size:14px}
.badge.r1{background:#2f3d2a;color:#d6f2c8}
.pair .col{min-width:0;background:#13151b;border:1px solid var(--line);border-radius:10px;padding:8px}
.pair .cname{font:600 12px/1.25 ui-monospace,SFMono-Regular,Menlo,monospace;word-break:break-all;margin:2px 0 4px}
.pair audio{height:36px}
.pair .grade{gap:4px}.pair .grade button{padding:8px 0;font-size:12.5px;letter-spacing:-.01em}
.pair .score{gap:3px}.pair .score button{min-width:0;padding:6px 0;font-size:14px}
.abhead{font-weight:700;font-size:14px;color:#cfe0ff}
.pref button{flex:1 1 0}
.pref button.on{background:var(--acc);border-color:var(--acc);color:#04121f;font-weight:700}
.card.g-pref{border-color:var(--acc)}
.mem{color:#ffb27a}
#gradesBox{margin:28px 0 12px}
#gradesText{min-height:180px;font:12px ui-monospace,monospace}
.hide{display:none!important}
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="sub" id="sub"></div>
  <div class="warn" role="alert"><b>&#9888; Loud test material. Start with the volume LOW.</b>
  Sine tones, sweeps and excursion bursts can damage speakers (cone over-excursion, amp clipping) and hearing at high level.
  <b>Infra</b> files are below 20&nbsp;Hz: you feel them rather than hear them, so it is easy to overdrive a sub without noticing.
  Phone speakers play almost nothing under ~100&nbsp;Hz: use good headphones or the real system.</div>
</header>
<div class="bar">
  <div class="prog" id="prog"></div>
  <button id="only" aria-pressed="false">Ungraded</button>
  <button class="pri" id="export">Export JSON</button>
</div>
<nav id="nav"></nav>
<main id="main"></main>
<section id="gradesBox"><h2>Your grades</h2>
<p class="desc">Tap <b>Copy grades</b> and paste the text in the chat. If copying is blocked, long-press the box, Select all, Copy.</p>
<button type="button" class="pri" id="copyGrades">Copy grades</button>
<textarea id="gradesText" readonly></textarea></section>

<div class="toast" id="toast"></div>
__BLOBS__
<script>
const DATA = __DATA__;
const KEY = "bassforge-grades:" + DATA.batch;
// Storage that never throws: sandboxed viewers (iframe without allow-same-origin) block
// localStorage, so grades then live in memory for the visit and are copied out from the box.
const store = (() => {
  try { const k = "__bf_t"; localStorage.setItem(k, "1"); localStorage.removeItem(k); return localStorage; }
  catch (e) { return null; }
})();
let grades = {};
try { grades = JSON.parse((store && store.getItem(KEY)) || "{}") || {}; } catch (e) { grades = {}; }
const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  for (const c of kids) el.append(c);
  return el;
};
const all = DATA.categories.flatMap(c => c.clips);
const byId = Object.fromEntries(all.map(c => [c.id, c]));
const isBase = (c) => /^base/i.test(c.variant || "");
const save = () => {
  try { if (store) store.setItem(KEY, JSON.stringify(grades)); } catch (e) {}
  progress(); refreshBox();
};
const toast = (t) => { const el = $("#toast"); el.textContent = t; el.classList.add("on"); setTimeout(() => el.classList.remove("on"), 1600); };
const fmt = (s) => s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}` : `${(+s).toFixed(s < 10 ? 2 : 1)} s`;
const gradedOf = (c) => { const g = grades[c.file] || {}; return !!(g.grade || g.score || g.pref); };

function progress() {
  const n = all.filter(gradedOf).length;
  const k = all.filter(c => (grades[c.file] || {}).grade === "keep").length;
  $("#prog").innerHTML = `<b>${n}</b> / ${all.length} graded &middot; ${k} keep` + (store ? "" : " &middot; <span class=mem>not saved: copy before leaving</span>");
}

$("#title").textContent = DATA.title;
const nPairs = all.filter(c => c.group && c.group[0] === c.id).length;
$("#sub").textContent = `${all.length} clips · ${DATA.categories.length} categories` + (nPairs ? ` · ${nPairs} same-prompt comparisons` : "") +
  ` · built ${DATA.created}` + (DATA.audio === "embed" ? " · MP3 previews (the kit has the 48 kHz/24-bit WAVs)" : "");

const players = [];
let decoded = new Set();
function attachSrc(audio, clip) {
  if (decoded.has(clip.id)) return;
  decoded.add(clip.id);
  if (clip.src) { audio.src = clip.src; return; }
  const b64 = document.getElementById("b-" + clip.id).textContent;
  const bin = atob(b64), arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  audio.src = URL.createObjectURL(new Blob([arr], { type: "audio/mpeg" }));
}
const io = ("IntersectionObserver" in window) ? new IntersectionObserver((ents) => {
  for (const e of ents) if (e.isIntersecting) { attachSrc(e.target, e.target._clip); io.unobserve(e.target); }
}, { rootMargin: "800px 0px" }) : null;

function player(clip) {
  const audio = h("audio", { controls: "", preload: "none" });
  audio._clip = clip;
  audio.addEventListener("play", () => players.forEach(p => { if (p !== audio) p.pause(); }));
  // a tap on play before the observer fired still works
  audio.addEventListener("pointerdown", () => attachSrc(audio, clip), { once: true });
  players.push(audio);
  if (io) io.observe(audio); else attachSrc(audio, clip);
  return audio;
}

// grade controls for one clip; repaint() keeps every button in sync with grades[]
function controls(clip, card, compact) {
  const g = grades[clip.file] || (grades[clip.file] = {});
  const set = (k, v) => { g[k] = g[k] === v ? undefined : v; g.t = Date.now(); save(); paint(); };
  const grade = h("div", { class: "row grade" }, ...["keep", "maybe", "reject"].map(v =>
    h("button", { type: "button", "data-g": v, onclick: () => set("grade", v) }, v[0].toUpperCase() + v.slice(1))));
  const score = h("div", { class: "row" }, h("span", { class: "lbl" }, "Ear score"),
    h("div", { class: "score" }, ...[1, 2, 3, 4, 5].map(v =>
      h("button", { type: "button", "data-s": v, onclick: () => set("score", v) }, String(v)))));
  const box = h("div", { class: "ctl" }, grade, score);
  const paint = () => {
    box.querySelectorAll(".grade button").forEach(b => b.classList.toggle("on", b.dataset.g === g.grade));
    box.querySelectorAll(".score button").forEach(b => b.classList.toggle("on", +b.dataset.s === g.score));
    if (card) card.repaint();
  };
  box._paint = paint;
  return box;
}
function noteBox(clip) {
  const g = grades[clip.file] || (grades[clip.file] = {});
  const note = h("textarea", { placeholder: "Note (what you hear, what to change)", rows: "2" });
  note.value = g.note || "";
  note.addEventListener("input", () => { g.note = note.value; g.t = Date.now(); save(); });
  return note;
}
const badge = (clip) => clip.variant ? h("span", { class: "badge" + (isBase(clip) ? " base" : /_R1(_|$)/.test(clip.name) ? " r1" : "") }, clip.variant) : "";
const loopBox = (audios) => h("label", { class: "loop" },
  h("input", { type: "checkbox", onchange: (e) => audios.forEach(a => { a.loop = e.target.checked; }) }), "Loop");

function singleCard(clip) {
  const card = h("div", { class: "card" });
  card._files = [clip.file];
  card.repaint = () => { const g = grades[clip.file] || {}; card.className = "card" + (g.grade ? " g-" + g.grade : ""); };
  const audio = player(clip);
  const ctl = controls(clip, card, false);
  card.append(badge(clip), h("div", { class: "name" }, clip.name), h("div", { class: "desc" }, clip.desc || ""),
    h("div", { class: "meta" }, `${fmt(clip.seconds)} · ${clip.source} · ${clip.licence}`),
    audio, loopBox([audio]), ctl, noteBox(clip));
  ctl._paint();
  return card;
}

// Same prompt + seed from several models (newest LoRA, previous LoRA, base), plus "which is best".
// Stacked on phones, side by side from 700 px.
const shortVar = (c) => isBase(c) ? "Base" : ((c.variant || "").match(/bf_run\d+/) || ["LoRA"])[0];
function pairCard(...group) {
  const lead = group[0];
  const card = h("div", { class: "card pair" + (group.length > 2 ? " tri" : "") });
  card._files = group.map(c => c.file);
  const g = grades[lead.file] || (grades[lead.file] = {});
  card.repaint = () => {
    card.className = "card pair" + (group.length > 2 ? " tri" : "") + (g.pref ? " g-pref" : "");
    card.querySelectorAll(".pref button").forEach(b => b.classList.toggle("on", b.dataset.p === g.pref));
  };
  const cols = group.map(c => {
    const a = player(c);
    const ctl = controls(c, card, true);
    const col = h("div", { class: "col" }, badge(c), h("div", { class: "cname" }, c.name), a, ctl);
    col._a = a; col._ctl = ctl;
    return col;
  });
  const opts = group.map(c => [shortVar(c).toLowerCase(), shortVar(c)]);
  opts.splice(group.length > 2 ? group.length : 1, 0, ["same", "Same"]);
  const pref = h("div", { class: "row pref" }, h("span", { class: "lbl" }, group.length > 2 ? "Which is best?" : "Which is better?"),
    ...opts.map(([v, t]) =>
      h("button", { type: "button", "data-p": v, onclick: () => { g.pref = g.pref === v ? undefined : v; g.t = Date.now(); save(); card.repaint(); } }, t)));
  card.append(h("div", { class: "abhead" }, (group.length > 2 ? "A/B/C" : "A/B") + " · same prompt and seed"),
    h("div", { class: "desc" }, lead.desc || ""),
    h("div", { class: "meta" }, `${fmt(lead.seconds)} · ${lead.licence}`),
    h("div", { class: "ab" }, ...cols), loopBox(cols.map(c => c._a)), pref, noteBox(lead));
  cols.forEach(c => c._ctl._paint());
  card.repaint();
  return card;
}

for (const [ci, cat] of DATA.categories.entries()) {
  const id = "cat" + ci;
  $("#nav").append(h("a", { href: "#" + id }, `${cat.name} (${cat.clips.length})`));
  const sec = h("section", {}, h("h2", { id }, cat.name + " ", h("small", {}, `${cat.clips.length}`)));
  for (const clip of cat.clips) {
    if (clip.group && clip.group.every(id => byId[id])) {
      if (clip.group[0] !== clip.id) continue;  // drawn inside the group's card
      sec.append(pairCard(...clip.group.map(id => byId[id])));
    } else sec.append(singleCard(clip));
  }
  $("#main").append(sec);
}

$("#only").addEventListener("click", (e) => {
  const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
  e.currentTarget.setAttribute("aria-pressed", on);
  e.currentTarget.classList.toggle("pri", on);
  document.querySelectorAll(".card").forEach(c => {
    c.classList.toggle("hide", on && c._files.every(f => gradedOf({ file: f })));
  });
});

function exportJson() {
  const rows = all.filter(gradedOf).map(c => {
    const g = grades[c.file] || {};
    const r = { file: c.file, category: c.category, variant: c.variant || c.source, grade: g.grade || null, score: g.score || null };
    if (g.pref) r.better = g.pref;
    if (g.note) r.note = g.note;
    return r;
  });
  return JSON.stringify({ batch: DATA.batch, exported: new Date().toISOString(), graded: rows.length,
                          total: all.length, grades: rows }, null, 1);
}
function refreshBox() { const t = $("#gradesText"); if (t) t.value = exportJson(); }
async function copyGrades() {
  const t = $("#gradesText"); t.value = exportJson();
  let ok = false;
  try { await navigator.clipboard.writeText(t.value); ok = true; } catch (e) {}
  if (!ok) { t.focus(); t.select(); t.setSelectionRange(0, t.value.length); try { ok = document.execCommand("copy"); } catch (e) {} }
  toast(ok ? "Grades copied: paste them in the chat" : "Text selected: long-press it and tap Copy");
}
$("#export").addEventListener("click", () => {
  refreshBox();
  try {
    const a = h("a", { href: URL.createObjectURL(new Blob([exportJson()], { type: "application/json" })),
                       download: `grades_${DATA.batch}.json` });
    document.body.append(a); a.click(); a.remove();
  } catch (e) {}
  $("#gradesBox").scrollIntoView({ behavior: "smooth", block: "start" });
  copyGrades();
});
$("#copyGrades").addEventListener("click", copyGrades);
progress(); refreshBox();
</script>
</body>
</html>
"""

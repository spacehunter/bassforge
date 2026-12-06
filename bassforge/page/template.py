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
<dialog id="dlg"><p style="margin-top:0">Grades as JSON (also downloaded / copied when the browser allows it):</p>
<textarea id="dlgText" readonly></textarea><div class="row"><button id="dlgCopy">Copy</button><button id="dlgClose" class="pri">Close</button></div></dialog>
<div class="toast" id="toast"></div>
__BLOBS__
<script>
const DATA = __DATA__;
const KEY = "bassforge-grades:" + DATA.batch;
let grades = {};
try { grades = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { grades = {}; }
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
const save = () => { localStorage.setItem(KEY, JSON.stringify(grades)); progress(); };
const toast = (t) => { const el = $("#toast"); el.textContent = t; el.classList.add("on"); setTimeout(() => el.classList.remove("on"), 1600); };
const fmt = (s) => s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}` : `${(+s).toFixed(s < 10 ? 2 : 1)} s`;

function progress() {
  const n = all.filter(c => grades[c.file] && (grades[c.file].grade || grades[c.file].score)).length;
  const k = all.filter(c => (grades[c.file] || {}).grade === "keep").length;
  $("#prog").innerHTML = `<b>${n}</b> / ${all.length} graded &middot; ${k} keep`;
}

$("#title").textContent = DATA.title;
$("#sub").textContent = `${all.length} clips · ${DATA.categories.length} categories · built ${DATA.created}` +
  (DATA.audio === "embed" ? " · MP3 previews (the kit has the 48 kHz/24-bit WAVs)" : "");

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
const io = new IntersectionObserver((ents) => {
  for (const e of ents) if (e.isIntersecting) { attachSrc(e.target, e.target._clip); io.unobserve(e.target); }
}, { rootMargin: "800px 0px" });

for (const [ci, cat] of DATA.categories.entries()) {
  const id = "cat" + ci;
  $("#nav").append(h("a", { href: "#" + id }, `${cat.name} (${cat.clips.length})`));
  const sec = h("section", {}, h("h2", { id }, cat.name + " ", h("small", {}, `${cat.clips.length}`)));
  for (const clip of cat.clips) {
    const g = grades[clip.file] || (grades[clip.file] = {});
    const card = h("div", { class: "card" });
    const paint = () => {
      card.className = "card" + (g.grade ? " g-" + g.grade : "");
      card.querySelectorAll(".grade button").forEach(b => b.classList.toggle("on", b.dataset.g === g.grade));
      card.querySelectorAll(".score button").forEach(b => b.classList.toggle("on", +b.dataset.s === g.score));
    };
    const audio = h("audio", { controls: "", preload: "none" });
    audio._clip = clip;
    audio.addEventListener("play", () => { attachSrc(audio, clip); players.forEach(p => p !== audio && p.pause()); });
    players.push(audio); io.observe(audio);
    const loop = h("input", { type: "checkbox", onchange: (e) => { audio.loop = e.target.checked; } });
    const grade = h("div", { class: "row grade" }, ...["keep", "maybe", "reject"].map(v =>
      h("button", { "data-g": v, onclick: () => { g.grade = g.grade === v ? undefined : v; g.t = Date.now(); save(); paint(); } },
        v[0].toUpperCase() + v.slice(1))));
    const score = h("div", { class: "row" }, h("span", { class: "lbl" }, "Ear score"),
      h("div", { class: "score" }, ...[1, 2, 3, 4, 5].map(v =>
        h("button", { "data-s": v, onclick: () => { g.score = g.score === v ? undefined : v; g.t = Date.now(); save(); paint(); } }, String(v)))));
    const note = h("textarea", { placeholder: "Note (what you hear, what to change)", rows: "2" });
    note.value = g.note || "";
    note.addEventListener("input", () => { g.note = note.value; g.t = Date.now(); save(); });
    card.append(
      ...(clip.variant ? [h("span", { class: "badge" + (/^base/i.test(clip.variant) ? " base" : "") }, clip.variant)] : []),
      h("div", { class: "name" }, clip.name),
      h("div", { class: "desc" }, clip.desc || ""),
      h("div", { class: "meta" }, `${fmt(clip.seconds)} · ${clip.source} · ${clip.licence}`),
      audio,
      h("label", { class: "loop" }, loop, "Loop"),
      grade, score, note);
    card._file = clip.file;
    paint();
    sec.append(card);
  }
  $("#main").append(sec);
}
progress();

$("#only").addEventListener("click", (e) => {
  const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
  e.currentTarget.setAttribute("aria-pressed", on);
  e.currentTarget.classList.toggle("pri", on);
  document.querySelectorAll(".card").forEach(c => {
    const g = grades[c._file] || {};
    c.classList.toggle("hide", on && !!(g.grade || g.score));
  });
});

function exportJson() {
  const out = {
    batch: DATA.batch, title: DATA.title, exported: new Date().toISOString(),
    graded: 0, total: all.length,
    grades: all.map(c => {
      const g = grades[c.file] || {};
      return { file: c.file, category: c.category, source: c.source, variant: c.variant || "", grade: g.grade || null,
               score: g.score || null, note: g.note || "" };
    }),
  };
  out.graded = out.grades.filter(g => g.grade || g.score).length;
  return JSON.stringify(out, null, 1);
}
$("#export").addEventListener("click", async () => {
  const txt = exportJson();
  try {
    const a = h("a", { href: URL.createObjectURL(new Blob([txt], { type: "application/json" })),
                       download: `grades_${DATA.batch}.json` });
    document.body.append(a); a.click(); a.remove();
  } catch (e) {}
  try { await navigator.clipboard.writeText(txt); toast("Copied to clipboard"); } catch (e) {}
  $("#dlgText").value = txt; $("#dlg").showModal();
});
$("#dlgCopy").addEventListener("click", async () => {
  const t = $("#dlgText"); t.select();
  try { await navigator.clipboard.writeText(t.value); } catch (e) { document.execCommand("copy"); }
  toast("Copied");
});
$("#dlgClose").addEventListener("click", () => $("#dlg").close());
</script>
</body>
</html>
"""

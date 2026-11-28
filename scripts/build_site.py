"""Assemble the static (in-browser) PepFold website in site/.

  .venv/bin/python scripts/build_site.py

- copies web/static (front end, Mol*, 3Dmol) to site/static, adds mf-core.js / mf-local.js (already in site/static)
- rewrites absolute "/static/..." URLs to relative ones (static Spaces may serve from a sub-path)
- loads mf-core.js + mf-local.js before app.js so every /api/* call is answered in the browser
- bundles the demo accounts' example jobs and the example list into site/static/data/examples.json
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "web"))
SITE = os.path.join(ROOT, "site")
WEB = os.path.join(ROOT, "web")
KEEP_LOCAL = {"mf-core.js", "mf-local.js", "download.html"}


def main():
    st = os.path.join(SITE, "static")
    os.makedirs(st, exist_ok=True)
    for name in os.listdir(os.path.join(WEB, "static")):
        src, dst = os.path.join(WEB, "static", name), os.path.join(st, name)
        if name in KEEP_LOCAL:
            continue
        if os.path.isdir(src):
            if name == "vendor":  # keep site-only vendor files (onnxruntime) next to the copied ones
                for v in os.listdir(src):
                    s, d = os.path.join(src, v), os.path.join(dst, v)
                    shutil.rmtree(d, ignore_errors=True) if os.path.isdir(d) else None
                    shutil.copytree(s, d) if os.path.isdir(s) else shutil.copy2(s, d)
            else:
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    # ---- index.html: relative URLs, local backend scripts, labels
    html = open(os.path.join(WEB, "static", "index.html")).read()
    html = html.replace('"/static/', '"static/')
    html = html.replace('<script src="static/app.js',
                        '<script src="static/mf-core.js"></script>\n<script src="static/mf-local.js"></script>\n'
                        '<script src="static/app.js')
    html = html.replace("Running locally on<br><code id=\"hostLabel\"></code>",
                        "Runs in your browser<br><code id=\"hostLabel\">no server needed</code>")
    about = '<a href="#/about" data-nav="about">'
    assert html.count(about) == 1, "side-nav About link changed"
    html = html.replace(about, '<a href="static/download.html" data-nav="setup"><svg viewBox="0 0 24 24">'
                        '<path d="M5 20h14v-2H5v2zm7-18-5.5 5.5h4V16h3V7.5h4L12 2z" transform="rotate(180 12 11)"/></svg>'
                        'Set up offline models</a>\n    ' + about)
    # everything lives in the user's browser: no public/private, sharing is done with a link instead
    for a, b in (
        ('<button class="step" data-s="3"><i>4</i>Share or keep private</button>', '<button class="step" data-s="3"><i>4</i>Share a link</button>'),
        ('      <button class="btn text" id="browsePublic">Browse public jobs without signing in →</button>\n', ''),
        ('''      <div class="vis-row">
        <span class="tb-lab">Visibility</span>
        <div class="seg" id="visSeg"><button data-v="private" class="on" title="Only you can see this job">🔒 Private</button><button data-v="public" title="Anyone can see this job in Public jobs">🌐 Public</button></div>
        <span class="muted" id="visHint">Only you can see this job and its results.</span>
      </div>
''', ''),
        ('<div class="afres-sub"><span id="jobStatus" class="status"></span><button class="vis-pill" id="visBadge" hidden></button>',
         '<div class="afres-sub"><span id="jobStatus" class="status"></span>'),
        ('''      <button class="btn primary" id="zipBtn" disabled>''',
         '''      <button class="btn outline" id="shareBtn" hidden title="Copy a link that opens this result for anyone — no download, no account">
        <svg viewBox="0 0 24 24" class="btn-ic"><path d="M18 16a3 3 0 0 0-2.4 1.2l-6.7-3.4a3 3 0 0 0 0-1.6l6.7-3.4A3 3 0 1 0 15 7l-6.7 3.4a3 3 0 1 0 0 3.2L15 17a3 3 0 1 0 3-1z"/></svg>Share</button>
      <button class="btn primary" id="zipBtn" disabled>'''),
        ('Accounts live on this machine only; passwords are salted and hashed (PBKDF2). Demo accounts come with their\n        own private job history so you can explore results straight away.',
         'Accounts and jobs live in this browser only; passwords are salted and hashed (PBKDF2). Demo accounts come with\n        example jobs so you can explore results straight away. Use <b>Share</b> on a result to send it to anyone as a link.'),
    ):
        assert html.count(a) >= 1, f"index.html changed: {a[:60]}"
        html = html.replace(a, b)
    # no accounts on the static site: the avatar menu becomes a workspace switcher, Sign in disappears
    um = '''  <div class="user-menu" id="userMenu" hidden>
    <button class="avatar" id="avatarBtn" title="Account"></button>
    <div class="user-pop" id="userPop" hidden>
      <div class="up-name" id="upName"></div><div class="up-mail" id="upMail"></div>
      <button class="btn text" id="logoutBtn">Sign out</button>
    </div>
  </div>
  <a class="btn primary sm-top" id="signinLink" href="#/signin" hidden>Sign in</a>'''
    assert html.count(um) == 1, "user menu markup changed"
    html = html.replace(um, '''  <div class="ws-menu" id="wsMenu">
    <button class="ws-btn" id="wsBtn" title="Switch workspace"><svg viewBox="0 0 24 24"><path d="M10 4H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-8z"/></svg>
      <span id="wsName">Workspace</span><svg class="caret" viewBox="0 0 24 24"><path d="M7 10l5 5 5-5z"/></svg></button>
    <div class="ws-pop" id="wsPop" hidden>
      <div class="ws-head">Workspaces <span class="muted">· stored in this browser</span></div>
      <div class="ws-list" id="wsList"></div>
      <div class="ws-foot"><button class="btn text" id="wsNew">+ New workspace</button><a class="btn text" href="#/workspaces">Manage</a></div>
    </div>
  </div>''')
    a = 'stores your jobs and account in this browser only'
    assert html.count(a) == 1, 'about IndexedDB text changed'
    html = html.replace(a, 'stores your workspaces and jobs in this browser only')
    # side navigation: a Workspaces page
    jobsnav = '<a href="#/jobs" data-nav="jobs">'
    assert html.count(jobsnav) == 1, "side-nav jobs link changed"
    html = html.replace(jobsnav, '<a href="#/workspaces" data-nav="ws"><svg viewBox="0 0 24 24"><path d="M10 4H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-8z"/></svg>Workspaces</a>\n    ' + jobsnav)
    # Workspaces page template
    html = html.replace('<template id="tpl-about">', '''<template id="tpl-workspaces">
  <section class="page">
    <h1 class="page-h">Workspaces</h1>
    <p class="ws-intro">Workspaces keep different projects apart. Each one has its own job history; everything is stored in this browser,
      so nothing needs an account. Use <b>Share</b> on a result to send it to someone else.</p>
    <div class="section-head"><h2 class="hist-h">Your workspaces</h2><button class="btn primary" id="wsCreate">+ New workspace</button></div>
    <div class="ws-grid" id="wsGrid"></div>
  </section>
</template>

<template id="tpl-about">''', 1)
    tabs = '<div class="tabs hist-tabs" id="histTabs"><button data-s="mine" class="on">My jobs <span class="muted">(private + public)</span></button><button data-s="public">Public jobs <span class="muted">(everyone)</span></button></div>'
    assert html.count(tabs) == 2, "history tabs changed"
    html = html.replace(tabs, '<h2 class="hist-h"><span class="ws-label">Jobs</span> <span class="muted">· in workspace </span><b class="ws-current"></b></h2>')
    # hide the page while checking whether this browser still needs the one-time setup (see needsSetup in app.js)
    head = '</head>'
    assert html.count(head) == 1
    html = html.replace(head, """<style>.mf-checking body { visibility: hidden; }</style>
<script>(function () { var h = location.hash || "#/";
  if (h === "#/" && !localStorage.getItem("mf_models_ready") && !sessionStorage.getItem("mf_setup_skipped") && !sessionStorage.getItem("mf_pending_job")) {
    document.documentElement.classList.add("mf-checking");
    setTimeout(function () { document.documentElement.classList.remove("mf-checking"); }, 5000); } })();</script>
</head>""")
    open(os.path.join(SITE, "index.html"), "w").write(html)

    # ---- molstar-view.html: relative URLs + local backend (asks the parent page for /api answers)
    mv = open(os.path.join(WEB, "static", "molstar-view.html")).read()
    mv = mv.replace('"/static/', '"').replace("'/static/", "'")
    mv = mv.replace('<script src="vendor/molstar.js"></script>',
                    '<script src="mf-core.js"></script>\n<script src="mf-local.js"></script>\n'
                    '<script src="vendor/molstar.js"></script>')
    open(os.path.join(st, "molstar-view.html"), "w").write(mv)

    # ---- app.js: relative Mol* frame URL and ZIP download through the in-browser backend
    app = open(os.path.join(WEB, "static", "app.js")).read()
    app = app.replace("`/static/molstar-view.html", "`static/molstar-view.html")
    app = app.replace("zb.onclick = () => (location.href = `/api/jobs/${job.id}/zip`);",
                      "zb.onclick = () => MFDownload(`/api/jobs/${job.id}/zip`, `fold_${job.name}.zip`);")
    # one model for every length on the static site: replace the two-model wording
    for a, b in (
        ('    else if (seq.length >= 30 && seq.length <= 80) { chip.textContent = "Small-protein model (30–80 aa)"; chip.className = "len-chip ok"; }\n'
         '    else { chip.textContent = seq.length < 30 ? "Shorter than 30 aa: general model, often flexible" : "Longer than 80 aa: general model, expect low confidence"; chip.className = "len-chip warn"; }',
         '    else if (seq.length >= 30 && seq.length <= 150) { chip.textContent = "30–150 aa: tested range"; chip.className = "len-chip ok"; }\n'
         '    else { chip.textContent = seq.length < 30 ? "Shorter than 30 aa: often flexible, expect low confidence" : "Longer than 150 aa: outside the tested range, expect low confidence"; chip.className = "len-chip warn"; }'),
        ('    const which = m.kind === "small" ? "small-protein model (30–80 aa)" : "general model";',
         '    const which = "PepFold 650M model";'),
        ("      (m.small ? ` · small-protein model (${m.small_range[0]}–${m.small_range[1]} aa) step ${m.small.step.toLocaleString()}` : \"\");",
         '      " · one model for every length";'),
    ):
        assert app.count(a) == 1, f"app.js wording changed: {a[:50]}"
        app = app.replace(a, b)
    # ---- no public/private on the static site; results are shared with a link (#/share/<data>) instead
    for a, b in (
        # router: open share links (no sign-in, no model download)
        ('  const m = h.match(/^#\\/job\\/([a-f0-9]{12})(\\?.*)?$/);\n  if (m) return showResult(m[1]);',
         '  if (h.startsWith("#/share/")) return openShared(h.slice(8));\n  if (h.startsWith("#/s/")) return openShared(h.slice(4), true);\n'
         '  const m = h.match(/^#\\/job\\/([a-z0-9]{12})(\\?.*)?$/);\n  if (m) return showResult(m[1]);'),
        ('  $("#browsePublic").onclick = () => { location.hash = "#/jobs"; };\n', ''),
        # visibility selector on the home page
        ('  document.querySelectorAll("#visSeg button").forEach((b) => b.onclick = () => {',
         '  if (false) document.querySelectorAll("#visSeg button").forEach((b) => b.onclick = () => {'),
        ('  const visibility = window.__vis ? window.__vis() : "private";', '  const visibility = "private";'),
        ('        <dt>Visibility</dt><dd>${visibility === "public" ? "🌐 Public — visible to everyone" : "🔒 Private — only you"}</dd>\n',
         '        <dt>Stored</dt><dd>In this browser · share it later with a link</dd>\n'),
        # job history: only my jobs, no visibility column
        ('  if (!ME) histScope = "public";', '  histScope = "mine";'),
        ('<th>PepFold pLDDT</th><th>${pub ? "Owner" : "Visibility"}</th><th></th>', '<th>PepFold pLDDT</th><th></th>'),
        ('''        <td>${pub ? esc(j.owner_name || "example") + (j.mine ? ' <span class="tag">you</span>' : "")
          : `<button class="vis-pill ${j.visibility}" data-vis="${j.id}" data-cur="${j.visibility}" title="Click to make ${j.visibility === "public" ? "private" : "public"}">${j.visibility === "public" ? "🌐 Public" : "🔒 Private"}</button>`}</td>
''', ''),
        ('<td class="empty" colspan="9">', '<td class="empty" colspan="8">'),
        # result page: replace the visibility badge by the Share button
        ('    const vb = $("#visBadge");\n    if (vb) {', '    const vb = null;\n    if (vb) {'),
    ):
        assert app.count(a) == 1, f"app.js patch point changed: {a[:60]}"
        app = app.replace(a, b)
    app = app.replace("      ${which}, step ${(m.step || 0).toLocaleString()}.",
                      "      ${which}${job.shared ? \"\" : `, step ${(m.step || 0).toLocaleString()}`}.")
    app += r'''
/* ------------------------------------------------------------- shareable links (static site) */
// The link holds the whole result (sequence + PepFold models) in the URL fragment, which is never sent to any server.
// Opening it rebuilds the result page in the visitor's browser: no account, no model download.
// Share: a short link (#/s/<id>, result stored as a public paste on dpaste.com for 365 days) with the self-contained
// long link (#/share/<data>, never expires, nothing stored anywhere) as fallback and as an option in the dialog.
async function shareJob(job) {
  const btn = $("#shareBtn"); if (btn) btn.disabled = true;
  try {
    const { data } = await api("/api/share", { method: "POST", body: JSON.stringify({ id: job.id }) });
    const base = `${location.origin}${location.pathname}`, long = `${base}#/share/${data}`;
    let short = null;
    try { const r = await api("/api/share/short", { method: "POST", body: JSON.stringify({ data }) }); short = `${base}#/s/${r.id}`; } catch (e) { short = null; }
    shareDialog(short, long);
  } catch (e) { toast(e.message); }
  if (btn) btn.disabled = false;
}
function shareDialog(short, long) {
  const back = document.createElement("div");
  back.className = "dialog-back";
  const url = short || long;
  back.innerHTML = `<div class="dialog share-dlg" role="dialog" aria-label="Share this result">
      <h3>Share this result</h3>
      <p class="muted">Anyone with the link sees the full result — 3D models, scores and analysis — without an account or any download.</p>
      <div class="share-row"><input id="shareUrl" readonly value="${esc(url)}"><button class="btn primary" id="shareCopy">Copy</button></div>
      <p class="share-note">${short ? `Short link: the result is stored as a public paste on dpaste.com for 365 days. <a href="#" id="shareLong">Use a permanent link instead</a> (longer, nothing is stored anywhere).`
        : "Permanent link: the whole result is inside the link itself, so nothing is stored anywhere (the short-link service was unavailable)."}</p>
      <div class="actions"><button class="btn text" id="shareClose">Close</button></div></div>`;
  document.body.appendChild(back);
  const inp = $("#shareUrl", back), close = () => back.remove();
  const copy = async () => { inp.select(); try { await navigator.clipboard.writeText(inp.value); } catch (e) { document.execCommand("copy"); }
    $("#shareCopy", back).textContent = "Copied ✓"; setTimeout(() => { const b = $("#shareCopy", back); if (b) b.textContent = "Copy"; }, 1600); };
  $("#shareCopy", back).onclick = copy;
  $("#shareClose", back).onclick = close;
  back.addEventListener("click", (e) => e.target === back && close());
  const sl = $("#shareLong", back);
  if (sl) sl.onclick = (e) => { e.preventDefault(); inp.value = long; $(".share-note", back).textContent = `Permanent link (${long.length.toLocaleString()} characters): the whole result is inside the link, nothing is stored anywhere.`; copy(); };
  copy();
}
async function openShared(data, isShort) {
  setNav("");
  view.innerHTML = '<section class="page"><div class="card" style="padding:24px">Opening the shared result…</div></section>';
  try {
    const { id } = isShort ? await api(`/api/share/short/${data}`) : await api("/api/share/open", { method: "POST", body: JSON.stringify({ data }) });
    window.__sharedView = true;
    return showResult(id);
  } catch (e) {
    view.innerHTML = `<section class="page"><div class="card" style="padding:24px"><b>This share link could not be opened.</b><br><span class="muted">${esc(e.message)}</span></div></section>`;
  }
}
window.addEventListener("mf-result-ready", (ev) => {
  const job = ev.detail, sb = $("#shareBtn");
  if (!sb) return;
  if (job.shared) {   // read-only shared view: explain what it is, offer to try PepFold
    sb.hidden = true;
    const b = $("#banner");
    if (b) { b.hidden = false; b.className = "banner info";
      b.innerHTML = `<b>Shared result</b> — opened from a link; nothing was downloaded and it is not saved in this browser.
        <a href="#/">Predict your own protein →</a>`; }
    const back = document.querySelector(".afres-back"); if (back) back.href = "#/";
    return;
  }
  sb.hidden = job.status !== "succeeded" || !(job.models && job.models.length);
  sb.onclick = () => shareJob(job);
});
'''
    step4 = [l for l in app.splitlines() if '"<b>Share or keep private.</b>' in l]
    assert len(step4) == 1, "sign-in step 4 text changed"
    app = app.replace(step4[0], '    "<b>Share a link.</b> Your jobs are stored in this browser. Press <b>Share</b> on a result to copy a link: anyone can open it and see the full result, without an account or any download.",')
    # ---- the site link opens the one-time setup page first (until PepFold is downloaded or skipped in this tab).
    # Share links and deep links (#/job/..., #/about, ...) open directly. Predicting without the models goes back there
    # (submit handler below). The page is hidden during the quick cache check so the server does not flash first.
    rt = '  const h = location.hash || "#/";\n  if (ME === null) await loadMe();\n'
    assert app.count(rt) == 1, "route() start changed"
    app = app.replace(rt, """  const h = location.hash || "#/";
  if (!route.entryChecked) {
    route.entryChecked = true;
    try { if (h === "#/" && await needsSetup()) { location.replace("static/download.html"); return; } }
    finally { if (!/download\\.html/.test(location.href)) document.documentElement.classList.remove("mf-checking"); }
  }
  if (ME === null) await loadMe();
""")
    app += """
/* ------------------------------------------------------------- first visit: setup page before the server */
async function needsSetup() {
  if (localStorage.getItem("mf_models_ready") || sessionStorage.getItem("mf_setup_skipped") || sessionStorage.getItem("mf_pending_job")) return false;
  if (!window.MFLocal || !MFLocal.plan) return false;
  try {
    const items = await MFLocal.plan();
    if (items.every((it) => it.cached)) { localStorage.setItem("mf_models_ready", "1"); return false; }
    return true;
  } catch (e) { return false; }  // model host unreachable: open the server instead of a setup page that cannot work
}
"""
    # ---- no sign-in on the static site: everything runs and is stored in this browser, organised in workspaces
    mnt = '  view.appendChild($(tpl).content.cloneNode(true));\n}'
    assert app.count(mnt) == 1, 'mount() changed'
    app = app.replace(mnt, '  view.appendChild($(tpl).content.cloneNode(true));\n  try { wsPaint(); } catch (e) {}\n}')
    for a, b in (
        ('  if (h.startsWith("#/signin")) return showSignin();',
         '  if (h.startsWith("#/signin")) { location.replace("#/"); return; }\n  if (h === "#/workspaces") return showWorkspaces();'),
        ('  if (!ME) { location.hash = "#/signin"; return; }\n', ''),
        ('$("#avatarBtn").onclick = (e) => { e.stopPropagation(); $("#userPop").hidden = !$("#userPop").hidden; };\n'
         'document.addEventListener("click", () => { const p = $("#userPop"); if (p) p.hidden = true; });\n'
         '$("#logoutBtn").onclick = async () => { await fetch("/api/auth/logout", { method: "POST" }); ME = null; await loadMe(); location.hash = "#/signin"; };\n',
         'wsBoot();\n'),
        ('  $("#userMenu").hidden = !ME;\n  $("#signinLink").hidden = !!ME || location.hash.startsWith("#/signin");\n'
         '  if (ME) {\n    $("#avatarBtn").textContent = (ME.name || ME.email)[0].toUpperCase();\n    $("#upName").textContent = ME.name; $("#upMail").textContent = ME.email;\n  }\n',
         '  wsPaint();\n'),
        ('  $("#signinLink").hidden = !!ME || h.startsWith("#/signin");\n', ''),
    ):
        assert app.count(a) == 1, f"app.js sign-in patch point changed: {a[:60]}"
        app = app.replace(a, b)
    app += r'''
/* ------------------------------------------------------------- workspaces (static site: no accounts) */
// A workspace is a named set of jobs kept in this browser. The topbar switcher changes the active one; every page
// (home, job history) then shows that workspace's jobs. #/workspaces lists, renames, deletes and creates them.
let WS = { active: null, items: [] };
async function wsLoad() { try { WS = await api("/api/workspaces"); } catch (e) { WS = { active: null, items: [] }; } return WS; }
function wsPaint() {
  const cur = WS.items.find((w) => w.id === WS.active) || (ME ? { name: ME.name } : null);
  if ($("#wsName")) $("#wsName").textContent = cur ? cur.name : "Workspace";
  document.querySelectorAll(".ws-current").forEach((e) => (e.textContent = cur ? cur.name : ""));
  const list = $("#wsList");
  if (list) list.innerHTML = WS.items.map((w) => `<button class="ws-item ${w.id === WS.active ? "on" : ""}" data-ws="${w.id}">
      <span class="ws-dot">${esc(w.name[0] || "W").toUpperCase()}</span><span class="ws-n">${esc(w.name)}</span>
      ${w.examples ? '<span class="ws-demo">demo</span>' : ""}<span class="ws-c">${w.jobs}</span>${w.id === WS.active ? '<span class="ws-tick">✓</span>' : ""}</button>`).join("");
  list && list.querySelectorAll("[data-ws]").forEach((b) => b.onclick = (e) => { e.stopPropagation(); wsSelect(b.dataset.ws); });
}
async function wsSelect(id) {
  ME = await api(`/api/workspaces/${id}/select`, { method: "POST" });
  await wsLoad(); wsPaint(); $("#wsPop").hidden = true;
  histPage = 1; toast(`Workspace: ${ME.name}`);
  if (/^#\/job\//.test(location.hash)) location.hash = "#/jobs"; else route();
}
function wsNameDialog(title, value, okText) {
  return new Promise((done) => {
    const back = document.createElement("div");
    back.className = "dialog-back";
    back.innerHTML = `<form class="dialog ws-dlg"><h3>${title}</h3>
      <label class="field-label" for="wsNameIn">Name</label><input id="wsNameIn" maxlength="40" value="${esc(value)}" autocomplete="off">
      <div class="actions"><button type="button" class="btn text" id="wsCancel">Cancel</button><button class="btn primary" type="submit">${okText}</button></div></form>`;
    document.body.appendChild(back);
    const inp = $("#wsNameIn", back); inp.focus(); inp.select();
    const end = (v) => { back.remove(); done(v); };
    $("#wsCancel", back).onclick = () => end(null);
    back.onclick = (e) => { if (e.target === back) end(null); };
    $("form", back).onsubmit = (e) => { e.preventDefault(); end(inp.value.trim() || null); };
  });
}
async function wsCreate() {
  const name = await wsNameDialog("New workspace", `Workspace ${WS.items.filter((w) => !w.examples).length + 1}`, "Create");
  if (!name) return;
  ME = await api("/api/workspaces", { method: "POST", body: JSON.stringify({ name }) });
  await wsLoad(); wsPaint(); toast(`Created and switched to “${ME.name}”`);
  if (location.hash === "#/workspaces") showWorkspaces(); else location.hash = "#/";
}
function wsBoot() {
  $("#wsBtn").onclick = async (e) => { e.stopPropagation(); const p = $("#wsPop"); if (p.hidden) { await wsLoad(); wsPaint(); } p.hidden = !p.hidden; };
  $("#wsPop").onclick = (e) => e.stopPropagation();
  document.addEventListener("click", () => { const p = $("#wsPop"); if (p) p.hidden = true; });
  $("#wsNew").onclick = () => { $("#wsPop").hidden = true; wsCreate(); };
  $("#wsPop").querySelector('a[href="#/workspaces"]').onclick = () => { $("#wsPop").hidden = true; };
  wsLoad().then(wsPaint);
}
async function showWorkspaces() {
  setNav("ws");
  mount("#tpl-workspaces");
  await wsLoad(); wsPaint();
  $("#wsCreate").onclick = wsCreate;
  const grid = $("#wsGrid");
  if (!grid) return;
  grid.innerHTML = WS.items.map((w) => `<div class="card ws-card ${w.id === WS.active ? "on" : ""}" data-id="${w.id}">
      <div class="ws-card-top"><span class="ws-dot big">${esc(w.name[0] || "W").toUpperCase()}</span>
        <div class="ws-card-t"><b>${esc(w.name)}</b><span class="muted">${w.jobs} job${w.jobs === 1 ? "" : "s"}${w.examples ? " · demo jobs" : ""}</span></div>
        ${w.examples ? '<span class="tag demo">Demo</span>' : ""}${w.id === WS.active ? '<span class="tag">Active</span>' : ""}</div>
      <div class="ws-card-a">
        ${w.id === WS.active ? '<a class="btn outline sm" href="#/jobs">Open jobs</a>' : `<button class="btn outline sm" data-a="open">Switch to</button>`}
        <span class="spacer"></span>
        <button class="btn text sm" data-a="rename">Rename</button>
        <button class="btn text sm danger" data-a="delete" ${WS.items.length <= 1 ? "disabled title='You need at least one workspace'" : ""}>Delete</button>
      </div></div>`).join("");
  grid.querySelectorAll(".ws-card").forEach((c) => c.querySelectorAll("[data-a]").forEach((b) => b.onclick = async () => {
    const id = c.dataset.id, w = WS.items.find((x) => x.id === id);
    if (b.dataset.a === "open") return wsSelect(id);
    if (b.dataset.a === "rename") {
      const name = await wsNameDialog("Rename workspace", w.name, "Save");
      if (name) { await api(`/api/workspaces/${id}/rename`, { method: "POST", body: JSON.stringify({ name }) }); if (id === WS.active) ME = null; await loadMe(); showWorkspaces(); }
      return;
    }
    if (b.dataset.a === "delete") {
      if (!confirm(`Delete workspace “${w.name}” and its ${w.jobs} job${w.jobs === 1 ? "" : "s"}? This cannot be undone.`)) return;
      await api(`/api/workspaces/${id}`, { method: "DELETE" });
      ME = null; await loadMe(); toast(`Deleted “${w.name}”`); showWorkspaces();
    }
  }));
}
'''
    # tell the share code when a result has been drawn
    rr = "function renderResult(job) {\n"
    assert app.count(rr) == 1
    app = app.replace(rr, rr + "  setTimeout(() => window.dispatchEvent(new CustomEvent(\"mf-result-ready\", { detail: job })), 0);\n")
    # speed: once the models are in this browser, start loading them into memory as soon as the home page opens
    # (while the user picks a sequence), so the first prediction does not wait ~8 s for model preparation
    home = "async function showHome() {\n  setNav(\"home\");\n  mount(\"#tpl-home\");\n"
    assert app.count(home) == 1, "showHome changed"
    app = app.replace(home, home + "  if (window.MFLocal && MFLocal.warm) MFLocal.warm();\n")
    # the demo list can resolve after the user already left the sign-in page: skip drawing it then
    demo = '  api("/api/auth/demos").then((demos) => {\n'
    assert app.count(demo) == 1, "demo list loader changed"
    app = app.replace(demo, demo + '    if (!$("#demoList")) return;\n')
    # first PepFold job on this browser: show the one-time download page first, then come back and submit the job
    submit = "  $(\"#dlgSubmit\", back).onclick = async () => {\n    try {\n"
    assert app.count(submit) == 1, "submit handler changed"
    app = app.replace(submit, submit + (
        "      if (runMf && window.MFLocal && MFLocal.plan) {\n"
        "        const missing = (await MFLocal.plan()).some((it) => !it.cached);\n"
        "        if (missing) {\n"
        "          sessionStorage.setItem(\"mf_pending_job\", JSON.stringify({ name: $(\"#jobNameIn\", back).value, sequence: seq,\n"
        "            use_msa: useMsa, run_minifold: true, recycles, n_models: nModels, visibility }));\n"
        "          location.href = `static/download.html?auto=1`;\n"
        "          return;\n"
        "        }\n"
        "      }\n"))
    # back from the download page: submit the job that was waiting for the models (or without PepFold if skipped)
    app += (
        "\n(async () => {\n"
        "  const p = sessionStorage.getItem(\"mf_pending_job\");\n"
        "  if (!p) return;\n"
        "  sessionStorage.removeItem(\"mf_pending_job\");\n"
        "  const body = JSON.parse(p);\n"
        "  if (sessionStorage.getItem(\"mf_skip_minifold\")) { body.run_minifold = false; sessionStorage.removeItem(\"mf_skip_minifold\"); }\n"
        "  try { const job = await api(\"/api/jobs\", { method: \"POST\", body: JSON.stringify(body) }); location.hash = `#/job/${job.id}`; }\n"
        "  catch (e) { toast(e.message); }\n"
        "})();\n")
    assert "MFDownload" in app and "`static/molstar-view.html" in app, "app.js patch points changed"
    open(os.path.join(st, "app.js"), "w").write(app)

    # ---- examples bundle
    import server  # noqa: E402  (web/server.py: DEMO_ACCOUNTS, examples)

    jobs_dir = os.path.join(WEB, "jobs")
    by_name = {}
    for fn in sorted(os.listdir(jobs_dir)):
        if fn.endswith(".json"):
            j = json.load(open(os.path.join(jobs_dir, fn)))
            if j.get("status") == "succeeded" and not j.get("demo_src") and not str(j.get("owner", "")).startswith("demo-"):
                by_name.setdefault(j["name"], j)
    keep = ("id", "name", "sequence", "length", "use_msa", "run_minifold", "recycles", "n_models", "status", "stage",
            "pdb", "plddt", "mean_plddt", "ptm", "pae", "distance_map", "models", "msa_depth", "msa_note", "model",
            "runtime_s", "reference", "reference_label", "reference_status", "primary_source", "primary_plddt",
            "comparison", "analysis", "minifold_error")
    out_jobs, demos = {}, {}
    for kind, spec in server.DEMO_ACCOUNTS.items():
        lst = []
        for src_name, title in spec["jobs"]:
            j = by_name.get(src_name)
            if not j:
                print("missing example job", src_name)
                continue
            out_jobs[src_name] = {k: j[k] for k in keep if k in j}
            lst.append({"job": src_name, "demo_src": src_name, "title": title})
        demos[kind] = {"email": spec["email"], "name": spec["name"], "role": spec.get("role", ""), "jobs": lst}
    # the demo accounts' own extra jobs (copies with their own names, e.g. public examples)
    for fn in sorted(os.listdir(jobs_dir)):
        if not fn.endswith(".json"):
            continue
        j = json.load(open(os.path.join(jobs_dir, fn)))
        kind = j.get("owner")
        if kind in demos and not j.get("demo_src") and j.get("status") == "succeeded":
            key = f"{kind}:{j['name']}"
            out_jobs[key] = {k: j[k] for k in keep if k in j}
            demos[kind]["jobs"].append({"job": key, "demo_src": key, "title": j["name"], "visibility": j.get("visibility", "private")})
    app_ = server.make_app.__wrapped__ if hasattr(server.make_app, "__wrapped__") else None  # noqa: F841
    examples = _examples(server)
    os.makedirs(os.path.join(st, "data"), exist_ok=True)
    json.dump({"demos": demos, "jobs": out_jobs, "examples": examples}, open(os.path.join(st, "data", "examples.json"), "w"),
              separators=(",", ":"))
    print(f"site built: {len(out_jobs)} example jobs, {sum(len(d['jobs']) for d in demos.values())} demo entries, "
          f"{len(examples)} examples; examples.json {os.path.getsize(os.path.join(st, 'data', 'examples.json')) / 1e6:.1f} MB")


def _examples(server):
    """The /api/examples list, read from the server source without starting it."""
    src = open(os.path.join(WEB, "server.py")).read()
    block = src[src.index("def examples():"):src.index("@app.get(\"/api/jobs/{jid}/fullatom\")")]
    body = block[block.index("return ["):].strip()[len("return "):]
    return eval(body, {})  # literal list of dicts


if __name__ == "__main__":
    main()

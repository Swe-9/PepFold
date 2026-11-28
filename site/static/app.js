/* PepFold front end: hash router, job submission, polling, 3Dmol viewer, plots. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const view = $("#view");
const AA = /^[ACDEFGHIKLMNPQRSTVWYX]*$/;
const PLDDT_BANDS = [[90, "#0053d6"], [70, "#65cbf3"], [50, "#ffdb13"], [0, "#ff7d45"]];
const plddtColor = (v) => PLDDT_BANDS.find(([t]) => v > t || t === 0)[1];
let pollTimer = null;
let viewer = null;

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.hidden = true), 4000);
}

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtDate = (s) => (s ? new Date(s.replace(/([+-]\d\d)(\d\d)$/, "$1:$2")).toLocaleString() : "");

/* ------------------------------------------------------------- model chip */
async function refreshModel() {
  const chip = $("#modelChip");
  try {
    const m = await api("/api/model");
    if (!m.available) {
      chip.className = "chip warn";
      chip.textContent = "No trained model yet";
      return m;
    }
    chip.className = m.kind === "main" ? "chip ok" : "chip warn";
    chip.textContent = `${m.kind === "main" ? "PepFold" : "Sanity checkpoint"} · step ${m.step.toLocaleString()} · ${m.params_m} M params` +
      " · one model for every length";
    chip.title = m.checkpoint;
    return m;
  } catch (e) {
    chip.className = "chip warn";
    chip.textContent = "Server unreachable";
  }
}

/* ------------------------------------------------------------- router */
function setNav(name) {
  document.querySelectorAll(".sidenav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === name));
}

let ME = null;  // signed-in user {id, email, name} or null
async function loadMe() {
  try { const r = await fetch("/api/auth/me"); ME = r.ok ? await r.json() : null; } catch { ME = null; }
  wsPaint();
  return ME;
}

async function route() {
  clearInterval(pollTimer);
  const h = location.hash || "#/";
  if (!route.entryChecked) {
    route.entryChecked = true;
    try { if (h === "#/" && await needsSetup()) { location.replace("static/download.html"); return; } }
    finally { if (!/download\.html/.test(location.href)) document.documentElement.classList.remove("mf-checking"); }
  }
  if (ME === null) await loadMe();
  document.body.classList.toggle("auth-mode", h.startsWith("#/signin"));
  if (h.startsWith("#/share/")) return openShared(h.slice(8));
  if (h.startsWith("#/s/")) return openShared(h.slice(4), true);
  const m = h.match(/^#\/job\/([a-z0-9]{12})(\?.*)?$/);
  if (m) return showResult(m[1]);
  if (h.startsWith("#/signin")) { location.replace("#/"); return; }
  if (h === "#/workspaces") return showWorkspaces();
  if (h === "#/about") return showAbout();
  if (h === "#/jobs") return showJobs();
  return showHome();
}

/* ------------------------------------------------------------- sign in / sign up */
function showSignin() {
  setNav("");
  mount("#tpl-signin");
  let mode = "signin";
  const setMode = (m) => {
    mode = m;
    document.querySelectorAll("#authTabs button").forEach((b) => b.classList.toggle("on", b.dataset.m === m));
    $("#auName").hidden = $("#auNameLab").hidden = m !== "signup";
    $("#auGo").textContent = m === "signup" ? "Create account" : "Sign in";
    $("#auPass").autocomplete = m === "signup" ? "new-password" : "current-password";
    $("#auErr").textContent = "";
  };
  document.querySelectorAll("#authTabs button").forEach((b) => b.onclick = () => setMode(b.dataset.m));
  $("#authForm").onsubmit = async (e) => {
    e.preventDefault();
    $("#auErr").textContent = "";
    $("#auGo").disabled = true;
    try {
      const body = { email: $("#auEmail").value, password: $("#auPass").value };
      if (mode === "signup") body.name = $("#auName").value;
      ME = await api(`/api/auth/${mode === "signup" ? "signup" : "login"}`, { method: "POST", body: JSON.stringify(body) });
      await loadMe();
      location.hash = "#/";
    } catch (err) { $("#auErr").textContent = err.message; }
    $("#auGo").disabled = false;
  };
  // demo accounts
  api("/api/auth/demos").then((demos) => {
    if (!$("#demoList")) return;
    $("#demoList").innerHTML = demos.map((d) => `<button class="demo-btn" data-k="${d.kind}">
      <span class="demo-av ${d.kind === "demo-design" ? "b" : "a"}">${esc(d.name.split(" ").map((x) => x[0]).join(""))}</span>
      <span class="demo-txt"><b>${esc(d.name)} <span class="demo-role">${esc(d.role)}</span></b><span>${d.count} jobs · ${esc(d.jobs.join(", "))}</span></span>
      <span class="demo-go">Sign in →</span></button>`).join("");
    document.querySelectorAll(".demo-btn").forEach((b) => b.onclick = async () => {
      b.disabled = true;
      try { ME = await api(`/api/auth/demo/${b.dataset.k}`, { method: "POST" }); await loadMe(); location.hash = "#/"; }
      catch (err) { $("#auErr").textContent = err.message; b.disabled = false; }
    });
  }).catch(() => {});
  sequenceDemo();
}

/* Interactive ubiquitin strip on the sign-in page. Data: PepFold's real prediction for human ubiquitin
   (DSSP secondary structure, pLDDT, and per-residue deviation from the AlphaFold DB model, TM-score 0.96). */
function sequenceDemo() {
  const SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
  const SS = "-EEEEEE----EEEEE-----EHHHHHHHHHHHH---HHHEEEEE--EE-----EHHHH-----EEEEEEE-----";
  const PL = [85,91,91,94,92,92,90,87,87,88,90,90,92,91,91,91,90,88,89,89,91,91,92,91,91,91,92,91,91,92,90,89,91,91,90,90,89,89,87,89,91,89,92,92,91,88,89,89,90,89,89,88,89,91,90,91,87,89,89,88,89,88,87,87,90,90,92,92,91,89,87,82,75,65,60,52];
  const DV = [0.91,0.34,0.51,0.12,0.24,0.5,0.51,0.52,1.18,1.13,0.24,0.36,0.36,0.45,0.28,0.39,0.49,0.26,0.2,0.29,0.28,0.29,0.09,0.28,0.19,0.17,0.25,0.18,0.08,0.35,0.29,0.44,0.46,0.52,0.79,0.36,0.45,0.39,0.24,0.32,0.46,0.3,0.26,0.42,0.34,0.08,0.2,0.39,0.29,0.21,0.28,0.44,0.28,0.53,0.15,0.53,0.39,0.32,0.39,0.14,0.35,0.37,0.1,0.83,0.53,0.37,0.16,0.24,0.3,0.48,0.67,0.4,0.88,1.05,2.89,6.58];
  const NAMES = { A: "Alanine", R: "Arginine", N: "Asparagine", D: "Aspartate", C: "Cysteine", Q: "Glutamine", E: "Glutamate", G: "Glycine",
    H: "Histidine", I: "Isoleucine", L: "Leucine", K: "Lysine", M: "Methionine", F: "Phenylalanine", P: "Proline", S: "Serine",
    T: "Threonine", W: "Tryptophan", Y: "Tyrosine", V: "Valine" };
  const CLS = { A: "hydrophobic", V: "hydrophobic", L: "hydrophobic", I: "hydrophobic", M: "hydrophobic", F: "aromatic", W: "aromatic", Y: "aromatic",
    G: "flexible", P: "rigid", S: "polar", T: "polar", N: "polar", Q: "polar", C: "polar", H: "charged +", K: "charged +", R: "charged +", D: "charged −", E: "charged −" };
  // well-known ubiquitin sites (UniProt P0CG48 / literature)
  const FACTS = { 1: "Met1: start of the chain; linear (M1) ubiquitin chains attach here.", 6: "Lys6: one of the seven lysines used to build ubiquitin chains.",
    8: "Leu8: part of the hydrophobic patch (L8, I44, V70) that binding partners recognise.", 11: "Lys11: forms K11 chains, which signal cell-cycle degradation.",
    27: "Lys27: a chain-forming lysine, buried in the helix.", 29: "Lys29: a chain-forming lysine.", 33: "Lys33: a chain-forming lysine.",
    44: "Ile44: centre of the famous hydrophobic patch, the main binding surface.", 48: "Lys48: K48 chains are the classic 'destroy me' tag for the proteasome.",
    63: "Lys63: K63 chains signal DNA repair and immune signalling rather than degradation.", 70: "Val70: part of the I44 hydrophobic patch.",
    72: "Arg72: start of the flexible C-terminal tail.", 76: "Gly76: the C-terminal glycine that is covalently attached to target proteins. Floppy, so lowest confidence." };
  const PLC = (v) => v > 90 ? "#0053d6" : v > 70 ? "#65cbf3" : v > 50 ? "#ffdb13" : "#ff7d45";
  const SSC = { H: "#d81b60", E: "#f9a825", "-": "#c7d4d0" };
  const DVC = (d) => d <= 1 ? "#0053d6" : d <= 2 ? "#65cbf3" : d <= 4 ? "#ffdb13" : "#ff7d45";
  let mode = "ss";
  const box = $("#sdSeq"), info = $("#sdInfo");
  const color = (i) => mode === "ss" ? SSC[SS[i]] : mode === "plddt" ? PLC(PL[i]) : DVC(DV[i]);
  const draw = () => {
    // each residue = letter + its own secondary-structure tick, so the track always lines up when the row wraps
    box.innerHTML = [...SEQ].map((aa, i) => `<span data-i="${i}" class="${FACTS[i + 1] ? "fact" : ""}" style="--c:${color(i)}">${aa}<i class="t-${SS[i] === "-" ? "c" : SS[i]}${SS[i] === "E" && SS[i + 1] !== "E" ? " tip" : ""}"></i></span>`).join("");
    $("#sdTrack").innerHTML = "";
    $("#sdLegend").innerHTML = mode === "ss"
      ? '<span><i style="background:#d81b60"></i>α-helix</span><span><i style="background:#f9a825"></i>β-strand</span><span><i style="background:#c7d4d0"></i>loop</span><span class="muted">• dotted = known functional site</span>'
      : mode === "plddt" ? '<span><i style="background:#0053d6"></i>&gt;90</span><span><i style="background:#65cbf3"></i>70–90</span><span><i style="background:#ffdb13"></i>50–70</span><span><i style="background:#ff7d45"></i>&lt;50 pLDDT</span>'
      : '<span><i style="background:#0053d6"></i>≤1 Å</span><span><i style="background:#65cbf3"></i>≤2 Å</span><span><i style="background:#ffdb13"></i>≤4 Å</span><span><i style="background:#ff7d45"></i>&gt;4 Å from AlphaFold</span>';
  };
  const SSN = { H: "α-helix", E: "β-strand", "-": "loop" };
  box.onmouseover = (e) => {
    const sp = e.target.closest("span[data-i]"); if (!sp) return;
    const i = +sp.dataset.i, aa = SEQ[i];
    box.querySelectorAll("span").forEach((x) => x.classList.toggle("hov", x === sp));
    info.innerHTML = `<b>${NAMES[aa]} ${i + 1}</b> <span class="muted">(${aa}, ${CLS[aa]})</span> · ${SSN[SS[i]]} · confidence ${PL[i]} · ${DV[i].toFixed(1)} Å from AlphaFold` +
      (FACTS[i + 1] ? `<br><span class="fact-txt">${FACTS[i + 1]}</span>` : "");
  };
  box.onmouseleave = () => { box.querySelectorAll("span").forEach((x) => x.classList.remove("hov"));
    info.textContent = "PepFold’s ubiquitin matches AlphaFold’s structure (TM-score 0.96, 0.9 Å). Only the floppy C-terminal tail (R74–G76) is uncertain."; };
  document.querySelectorAll("#sdMode button").forEach((b) => b.onclick = () => {
    mode = b.dataset.m; document.querySelectorAll("#sdMode button").forEach((x) => x.classList.toggle("on", x === b)); draw();
  });
  draw(); box.onmouseleave();
  // feature stepper
  const STEPS = [
    "<b>Predict.</b> Paste a sequence of 30–80 residues. PepFold (an AlphaFold 2-style Evoformer + structure module, using ESM-2 language-model features instead of an MSA) folds it 5 times and keeps the most confident model.",
    "<b>Compare.</b> The matching AlphaFold DB entry (or an ESMFold prediction) is fetched automatically. You get TM-score, RMSD, GDT, a 3D overlay and a per-residue deviation map.",
    "<b>Validate.</b> A Ramachandran plot, clash and geometry checks, and per-residue uncertainty across seeds tell you which parts of the model to trust.",
    "<b>Share a link.</b> Your jobs are stored in this browser. Press <b>Share</b> on a result to copy a link: anyone can open it and see the full result, without an account or any download.",
  ];
  const show = (k) => { document.querySelectorAll(".auth-steps .step").forEach((x) => x.classList.toggle("on", +x.dataset.s === k)); $("#stepText").innerHTML = STEPS[k]; };
  document.querySelectorAll(".auth-steps .step").forEach((b) => { b.onclick = () => show(+b.dataset.s); b.onmouseenter = () => show(+b.dataset.s); });
  show(0);
}
window.addEventListener("hashchange", route);

/* ------------------------------------------------------------- home */
function mount(tpl) {
  view.innerHTML = "";
  view.appendChild($(tpl).content.cloneNode(true));
  try { wsPaint(); } catch (e) {}
}

async function showHome() {
  setNav("home");
  mount("#tpl-home");
  if (window.MFLocal && MFLocal.warm) MFLocal.warm();
  const ta = $("#seqInput"), len = $("#seqLen"), err = $("#seqErr"), btn = $("#continueBtn");
  const validate = () => {
    let raw = ta.value;
    // FASTA: drop the header; if several records are pasted, keep only the first chain
    if (raw.trim().startsWith(">")) {
      const lines = raw.trim().split(/\r?\n/), out = [];
      for (let k = 1; k < lines.length && !lines[k].startsWith(">"); k++) out.push(lines[k]);
      raw = out.join("");
    }
    const seq = raw.replace(/\s+/g, "").toUpperCase();
    len.textContent = `${seq.length} residue${seq.length === 1 ? "" : "s"}`;
    let msg = "";
    if (!AA.test(seq)) msg = "Invalid characters: " + [...new Set(seq.replace(/[ACDEFGHIKLMNPQRSTVWYX]/g, ""))].join(" ");
    else if (seq.length && seq.length < 10) msg = "Minimum 10 residues";
    else if (seq.length > 1000) msg = "Maximum 1000 residues";
    err.textContent = msg;
    btn.disabled = !seq.length || !!msg;
    const chip = $("#lenChip");
    if (!seq.length || msg) { chip.textContent = ""; chip.className = "len-chip"; }
    else if (seq.length >= 30 && seq.length <= 150) { chip.textContent = "30–150 aa: tested range"; chip.className = "len-chip ok"; }
    else { chip.textContent = seq.length < 30 ? "Shorter than 30 aa: often flexible, expect low confidence" : "Longer than 150 aa: outside the tested range, expect low confidence"; chip.className = "len-chip warn"; }
    summarize(seq);
    return seq;
  };
  // Plain-language summary of what the current options will do.
  const summarize = (seq) => {
    const mf = $("#mfToggle").checked, msa = $("#msaToggle").checked;
    const n = +$("#nModelsSel").value, r = +$("#recycleSel").value, L = seq ? seq.length : 0;
    const secs = L ? Math.max(1, Math.round(n * (0.3 + 0.15 * r) * Math.max(1, L / 60))) : null;
    const parts = ["Fetch the AlphaFold DB / ESMFold reference"];
    if (mf) {
      parts.push(`fold with PepFold ${n}× (${r} recycle${r === 1 ? "" : "s"} each${msa ? ", with an MSA search" : ""})`);
      parts.push(n > 1 ? "keep the most confident model, estimate per-residue uncertainty" : "single model, no uncertainty estimate");
      parts.push("then compare and validate");
    }
    $("#optSummary").innerHTML = `<b>This job will:</b> ${parts.join(", ")}.` +
      (mf && secs ? ` <span class="muted">Estimated PepFold time ≈ ${secs} s${msa ? " + 1–5 min MSA search" : ""}.</span>` : "");
  };
  ["#mfToggle", "#msaToggle", "#nModelsSel", "#recycleSel"].forEach((s) => $(s).addEventListener("change", validate));
  let visibility = "private";
  if (false) document.querySelectorAll("#visSeg button").forEach((b) => b.onclick = () => {
    visibility = b.dataset.v;
    document.querySelectorAll("#visSeg button").forEach((x) => x.classList.toggle("on", x === b));
    $("#visHint").textContent = visibility === "public" ? "Anyone using this server can see this job in Public jobs." : "Only you can see this job and its results.";
  });
  window.__vis = () => visibility;
  ta.addEventListener("input", validate);
  $("#clearBtn").onclick = () => { ta.value = ""; validate(); };
  const examples = await api("/api/examples").catch(() => []);
  const grid = $("#exampleGrid");
  if (!grid) return;  // the user already left the home page (e.g. a pending job opened its result page)
  grid.innerHTML = examples.map((ex, i) => {
    const inRange = ex.length >= 30 && ex.length <= 150;
    // compact chip: name, length, fold type; the details appear in a small popover on hover / keyboard focus
    return `<button class="ex-card${inRange ? "" : " out"}" data-i="${i}">
      <span class="ex-name">${esc(ex.name)}</span>
      <span class="ex-meta"><span class="ex-len ${inRange ? "ok" : "warn"}">${ex.length} aa</span><span class="ex-fold">${esc(ex.fold)}</span></span>
      <span class="ex-pop" role="tooltip"><span class="ex-note">${esc(ex.note)}</span>
        <span class="ex-seq">${esc(ex.sequence.slice(0, 40))}${ex.sequence.length > 40 ? "…" : ""}</span>
        ${ex.pdb ? `<a class="ex-pdb" href="https://www.rcsb.org/structure/${esc(ex.pdb)}" target="_blank" rel="noopener" onclick="event.stopPropagation()">View PDB ${esc(ex.pdb)} ↗</a>` : ""}
        <span class="ex-hint">Click to load the sequence</span></span></button>`;
  }).join("");
  grid.querySelectorAll(".ex-card").forEach((b) => b.onclick = () => {
    const ex = examples[+b.dataset.i];
    ta.value = ex.sequence;
    ta.dataset.name = ex.name.replace(/[^A-Za-z0-9]+/g, "_").replace(/_$/, "");
    grid.querySelectorAll(".ex-card").forEach((x) => x.classList.toggle("on", x === b));
    validate();
    ta.scrollIntoView({ behavior: "smooth", block: "center" });
  });
  validate();
  btn.onclick = () => previewDialog(validate(), ta.dataset.name || "");
  renderJobs();
}

function previewDialog(seq, suggested) {
  const useMsa = $("#msaToggle").checked;
  const runMf = $("#mfToggle").checked;
  const recycles = +$("#recycleSel").value;
  const nModels = +($("#nModelsSel") ? $("#nModelsSel").value : 5);
  const visibility = "private";
  const back = document.createElement("div");
  back.className = "dialog-back";
  back.innerHTML = `
    <div class="dialog" role="dialog">
      <h3>Preview job</h3>
      <label class="field-label">Job name</label>
      <input id="jobNameIn" maxlength="80" value="${esc(suggested || "job_" + new Date().toISOString().slice(0, 16).replace(/[-:T]/g, ""))}">
      <dl>
        <dt>Entities</dt><dd>1 × Protein chain</dd>
        <dt>Length</dt><dd>${seq.length} residues</dd>
        <dt>Structure source</dt><dd>AlphaFold DB (exact match) → ESMFold fallback</dd>
        <dt>PepFold</dt><dd>${runMf ? `Yes · ${nModels} model${nModels > 1 ? "s" : ""} · ${useMsa ? "MSA" : "single sequence"} · ${recycles} recycles` : "No"}</dd>
        <dt>Stored</dt><dd>In this browser · share it later with a link</dd>
        <dt>Sequence</dt><dd><code>${esc(seq.length > 80 ? seq.slice(0, 80) + "…" : seq)}</code></dd>
      </dl>
      <div class="actions">
        <button class="btn text" id="dlgCancel">Go back to editing</button>
        <button class="btn primary" id="dlgSubmit">Confirm and submit job</button>
      </div>
    </div>`;
  document.body.appendChild(back);
  const close = () => back.remove();
  back.addEventListener("click", (e) => e.target === back && close());
  $("#dlgCancel", back).onclick = close;
  $("#dlgSubmit", back).onclick = async () => {
    try {
      if (runMf && window.MFLocal && MFLocal.plan) {
        const missing = (await MFLocal.plan()).some((it) => !it.cached);
        if (missing) {
          sessionStorage.setItem("mf_pending_job", JSON.stringify({ name: $("#jobNameIn", back).value, sequence: seq,
            use_msa: useMsa, run_minifold: true, recycles, n_models: nModels, visibility }));
          location.href = `static/download.html?auto=1`;
          return;
        }
      }
      const job = await api("/api/jobs", {
        method: "POST",
        body: JSON.stringify({ name: $("#jobNameIn", back).value, sequence: seq, use_msa: useMsa, run_minifold: runMf, recycles, n_models: nModels, visibility }),
      });
      close();
      location.hash = `#/job/${job.id}`;
    } catch (e) { toast(e.message); }
  };
  $("#jobNameIn", back).select();
}

/* ------------------------------------------------------------- jobs table */
let histScope = "mine", histPage = 1;
async function renderJobs() {
  const table = $("#jobsTable");
  if (!table) return;
  histScope = "mine";
  document.querySelectorAll("#histTabs button").forEach((b) => {
    b.classList.toggle("on", b.dataset.s === histScope);
    b.hidden = b.dataset.s === "mine" && !ME;
    b.onclick = () => { histScope = b.dataset.s; histPage = 1; renderJobs(); };
  });
  const q = ($("#searchJobs")?.value || "").trim();
  let res = { items: [], page: 1, pages: 1, total: 0, active: 0 };
  try { res = await api(`/api/jobs?scope=${histScope}&page=${histPage}&per_page=5&q=${encodeURIComponent(q)}`); } catch (e) { toast(e.message); }
  histPage = res.page;
  const SRC = { alphafold_db: "AlphaFold DB", esmfold: "ESMFold", minifold: "PepFold only" };
  const dot = (v) => (v != null ? `<span style="color:${plddtColor(v)};font-weight:500">●</span> ${v.toFixed(1)}` : "–");
  const pub = histScope === "public";
  table.innerHTML = `<thead><tr><th>Name</th><th>Status</th><th>Submitted</th><th>Length</th><th>Source</th><th>Ref pLDDT</th><th>PepFold pLDDT</th><th></th></tr></thead><tbody>${
    res.items.length ? res.items.map((j) => `
      <tr class="row" data-id="${j.id}">
        <td>${esc(j.name)}</td>
        <td><span class="status ${j.status}">${j.status[0].toUpperCase() + j.status.slice(1)}</span></td>
        <td>${fmtDate(j.created)}</td>
        <td>${j.length}</td>
        <td>${SRC[j.primary_source] || (j.reference_label ? esc(j.reference_label) : "–")}</td>
        <td>${dot(j.primary_plddt ?? (j.reference_label ? null : j.mean_plddt))}</td>
        <td>${dot(j.mean_plddt)}</td>
        <td>${j.mine ? `<button class="icon-btn del" data-del="${j.id}" title="Delete"><svg viewBox="0 0 24 24"><path d="M6 19a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V7H6zM19 4h-3.5l-1-1h-5l-1 1H5v2h14z"/></svg></button>` : ""}</td>
      </tr>`).join("")
    : `<tr><td class="empty" colspan="8">${q ? "No jobs match your search." : pub ? "No public jobs yet." : "No jobs yet. Submitted predictions will appear here."}</td></tr>`}</tbody>`;
  table.querySelectorAll("tr.row").forEach((tr) => tr.addEventListener("click", async (e) => {
    const del = e.target.closest("[data-del]"), vis = e.target.closest("[data-vis]");
    if (del) {
      e.stopPropagation();
      if (confirm("Delete this job?")) { await api(`/api/jobs/${del.dataset.del}`, { method: "DELETE" }); renderJobs(); }
      return;
    }
    if (vis) {
      e.stopPropagation();
      const to = vis.dataset.cur === "public" ? "private" : "public";
      await api(`/api/jobs/${vis.dataset.vis}/visibility`, { method: "POST", body: JSON.stringify({ visibility: to }) });
      toast(to === "public" ? "Job is now public" : "Job is now private");
      renderJobs();
      return;
    }
    location.hash = `#/job/${tr.dataset.id}`;
  }));
  // pager: ‹ 1 2 3 … ›
  const pg = $("#pager");
  if (pg) {
    const n = res.pages, c = res.page, nums = [];
    for (let i = 1; i <= n; i++) if (i === 1 || i === n || Math.abs(i - c) <= 1) nums.push(i); else if (nums[nums.length - 1] !== "…") nums.push("…");
    pg.innerHTML = n <= 1 ? `<span class="muted">${res.total} job${res.total === 1 ? "" : "s"}</span>` :
      `<span class="muted">${res.total} jobs · page ${c} of ${n}</span><span class="spacer"></span>` +
      `<button class="pg" data-p="${c - 1}" ${c === 1 ? "disabled" : ""}>‹</button>` +
      nums.map((x) => x === "…" ? `<span class="pg-gap">…</span>` : `<button class="pg ${x === c ? "on" : ""}" data-p="${x}">${x}</button>`).join("") +
      `<button class="pg" data-p="${c + 1}" ${c === n ? "disabled" : ""}>›</button>`;
    pg.querySelectorAll("button.pg").forEach((b) => b.onclick = () => { histPage = +b.dataset.p; renderJobs(); });
  }
  const s = $("#searchJobs");
  if (s && !s._bound) { s._bound = true; let t; s.addEventListener("input", () => { clearTimeout(t); t = setTimeout(() => { histPage = 1; renderJobs(); }, 250); }); }
  clearInterval(pollTimer);
  if (res.active) pollTimer = setInterval(renderJobs, 3000);
}

function showJobs() {
  setNav("jobs");
  mount("#tpl-jobs");
  renderJobs();
}

/* ------------------------------------------------------------- about */
async function showAbout() {
  setNav("about");
  mount("#tpl-about");
  aboutArt();
  const m = await refreshModel();
  const p = $("#aboutModel");
  if (!p) return;
  if (!m || !m.available) { p.textContent = "No trained checkpoint is loaded yet."; return; }
  p.innerHTML = `Loaded checkpoint <code>${esc(m.checkpoint)}</code> (training step ${m.step.toLocaleString()},
    ${m.params_m} M parameters${m.val_lddt_ca != null ? `, validation lDDT-Cα ${m.val_lddt_ca.toFixed(3)}` : ""}).`;
}

// About page hero: ubiquitin (AlphaFold DB) slowly rotating, coloured by secondary structure
async function aboutArt() {
  const el = $("#abArt");
  if (!el || !window.$3Dmol) return;
  try {
    const atoms = await (await fetch("static/data/ubiquitin_atoms.json")).json();
    const SS = "-EEEEEE----EEEEE-----EHHHHHHHHHHHH---HHHEEEEE--EE-----EHHHH-----EEEEEEE-----";
    const ca = atoms.filter((a) => a[1] === "CA");
    const v = $3Dmol.createViewer(el, { backgroundColor: "white", antialias: true });
    v.setBackgroundColor(0xffffff, 0);
    const C = { H: "#d81b60", E: "#f9a825", "-": "#8e9bb0" };
    ca.forEach((a, i) => {
      const c = C[SS[i]];
      v.addSphere({ center: { x: a[3], y: a[4], z: a[5] }, radius: 0.9, color: c });
      if (i < ca.length - 1) { const b = ca[i + 1]; v.addCylinder({ start: { x: a[3], y: a[4], z: a[5] }, end: { x: b[3], y: b[4], z: b[5] }, radius: 0.45, color: c, fromCap: 1, toCap: 1 }); }
    });
    v.zoomTo(); v.zoom(0.95); v.spin("y", 0.4); v.render();
  } catch (e) { /* decorative only */ }
}

/* ------------------------------------------------------------- result (AlphaFold Server-style) */
async function showResult(id) {
  setNav("jobs");
  mount("#tpl-result");
  viewer = null;
  let rendered = false;
  const tick = async () => {
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch (e) { $("#viewerMsg").textContent = e.message; clearInterval(pollTimer); return; }
    $("#jobName").textContent = job.name;
    const vb = null;
    if (vb) {
      vb.hidden = false;
      vb.textContent = job.visibility === "public" ? "🌐 Public" : "🔒 Private";
      vb.className = `vis-pill ${job.visibility}`;
      vb.title = job.mine ? `Click to make ${job.visibility === "public" ? "private" : "public"}` : (job.owner_name ? `Shared by ${job.owner_name}` : "");
      vb.onclick = job.mine ? async () => {
        const to = job.visibility === "public" ? "private" : "public";
        await api(`/api/jobs/${job.id}/visibility`, { method: "POST", body: JSON.stringify({ visibility: to }) });
        job.visibility = to; vb.textContent = to === "public" ? "🌐 Public" : "🔒 Private"; vb.className = `vis-pill ${to}`;
        toast(to === "public" ? "Job is now public" : "Job is now private");
      } : null;
    }
    const st = $("#jobStatus");
    st.className = `status ${job.status}`;
    st.textContent = job.status === "running" ? job.stage : job.status[0].toUpperCase() + job.status.slice(1);
    $("#mLen").textContent = job.length;
    if (job.status === "failed") {
      $("#viewerMsg").textContent = "Prediction failed: " + job.error;
      clearInterval(pollTimer);
    } else if (job.status !== "succeeded") {
      $("#viewerMsg").textContent = job.stage + "…";
    } else if (!rendered) {
      rendered = true;
      clearInterval(pollTimer);
      renderResult(job);
    }
  };
  await tick();
  if (!rendered) pollTimer = setInterval(tick, 1500);
}

function scoreChip(label, value, title, good) {
  const cls = good == null ? "" : good ? "ok" : "warn";
  return `<div class="score-chip ${cls}" title="${esc(title)}"><span>${label}</span><b>${value}</b></div>`;
}

function renderResult(job) {
  setTimeout(() => window.dispatchEvent(new CustomEvent("mf-result-ready", { detail: job })), 0);
  $("#viewerMsg").remove();
  const m = job.model || {};
  const ref = job.reference;
  const cmp = job.comparison;
  const models = job.models && job.models.length ? job.models
    : (job.pdb ? [{ rank: 0, pdb: job.pdb, plddt: job.plddt, mean_plddt: job.mean_plddt, ptm: job.ptm, pae: job.pae }] : []);
  const hasMf = models.length > 0;
  const banner = $("#banner");

  // ---- entries for the model selector: reference first (if any), then PepFold ranked models
  const entries = [];
  if (ref) entries.push({ key: "ref", label: ref.label, pdb: ref.pdb, plddt: ref.plddt, pae: ref.pae, mean: ref.mean_plddt, kind: "ref" });
  models.forEach((mm, i) => entries.push({
    key: `mf${i}`, label: i === 0 ? "PepFold" : `PepFold seed ${i}`, pdb: mm.pdb, plddt: mm.plddt,
    pae: mm.pae, mean: mm.mean_plddt, ptm: mm.ptm, tm: mm.tm_vs_ref, kind: "mf", rank: i, hidden: i > 0 }));

  // ---- reference card
  $("#refCard").hidden = false;
  if (ref) {
    $("#refTitle").innerHTML = `${esc(ref.label)} <a href="${esc(ref.url)}" target="_blank" rel="noopener" class="ext">open entry ↗</a>`;
    $("#rPlddt").innerHTML = `<span style="color:${plddtColor(ref.mean_plddt)}">●</span> ${ref.mean_plddt.toFixed(1)}`;
    $("#rNote").textContent = ref.note;
    const rv = job.analysis && job.analysis.validation && job.analysis.validation.ref;
    if (rv) {
      const c = rv.ss_composition;
      $("#rSS").textContent = c ? `${Math.round(100 * c.helix)}% helix · ${Math.round(100 * c.strand)}% strand` : "–";
      $("#rRama").textContent = `${Math.round(100 * rv.rama_favoured)}%`;
      $("#rRg").textContent = `${rv.rg.toFixed(1)} Å`;
    }
    $("#sourceLine").textContent = ref.source === "alphafold_db"
      ? `Reference: AlphaFold DB (exact sequence match) · ${job.length} residues`
      : `Reference: ESMFold (predicted on demand) · ${job.length} residues`;
  } else {
    $("#refTitle").textContent = "No reference structure";
    $("#rPlddt").textContent = "–";
    $("#rNote").textContent = job.reference_status || "";
    $("#sourceLine").textContent = `PepFold only · ${job.length} residues`;
  }

  // ---- PepFold card with ranked-model table
  if (hasMf) {
    $("#mfCard").hidden = false;
    $("#mTime").textContent = job.runtime_s != null ? job.runtime_s.toFixed(1) + " s" : "–";
    if (cmp) {
      $("#rTm").textContent = cmp.tm_score.toFixed(3);
      $("#rRmsd").textContent = cmp.rmsd_ca.toFixed(1) + " Å";
      $("#rLddt").textContent = cmp.lddt_ca.toFixed(3);
    }
    $("#modelsTable").innerHTML = `<thead><tr><th>Model</th><th>pTM</th><th>pLDDT</th>${ref ? "<th>TM vs ref</th>" : ""}</tr></thead><tbody>${
      models.map((mm, i) => `<tr data-k="mf${i}"><td>${i}${i === 0 ? ' <span class="tag">top</span>' : ""}</td>
        <td>${mm.ptm != null ? mm.ptm.toFixed(2) : "–"}</td>
        <td><span style="color:${plddtColor(mm.mean_plddt)}">●</span> ${mm.mean_plddt.toFixed(1)}</td>
        ${ref ? `<td>${mm.tm_vs_ref != null ? mm.tm_vs_ref.toFixed(2) : "–"}</td>` : ""}</tr>`).join("")}</tbody>`;
    const verdict = cmp ? (cmp.tm_score >= 0.5 ? "top model has the same fold as the reference (TM ≥ 0.5)" : "top model does not match the reference fold (TM < 0.5)") : "no reference to compare";
    const which = "PepFold 650M model";
    $("#mNote").innerHTML = `${models.length} model${models.length > 1 ? "s" : ""} ranked by 0.8·pTM + 0.2·pLDDT · ${job.recycles} recycles · ${verdict}.<br>
      ${which}${job.shared ? "" : `, step ${(m.step || 0).toLocaleString()}`}. PepFold pTM and PAE are estimated from the spread of its sampled models, not from a trained PAE head.`;
  } else if (job.minifold_error) {
    $("#mfCard").hidden = false;
    $("#mNote").textContent = job.minifold_error;
  }

  // ---- model selector in the top bar
  const seg = $("#modelSeg");
  if (entries.filter((e) => !e.hidden).length > 1) {
    seg.hidden = false;
    seg.innerHTML = entries.filter((e) => !e.hidden).map((e, i) => `<button data-k="${e.key}" class="${i === 0 ? "on" : ""}">${esc(e.label)}${e.kind === "mf" ? ' <span class="tag">top of ' + models.length + "</span>" : ""}</button>`).join("");
  }

  // ---- 3D viewer
  viewer = $3Dmol.createViewer($("#viewer"), { backgroundColor: "white", antialias: true });
  let color = "plddt", style = "cartoon", cur = entries[0], sel = null;

  // Mol*-like cartoon: secondary structure comes from server-side DSSP (HELIX/SHEET records), so helices are
  // drawn as wide ribbons and strands as arrows pointing N->C; coil is a rounded tube.
  const colorOf = () => (color === "plddt" ? { colorfunc: (a) => plddtColor(a.b) } : { color: "spectrum" });
  const styleSpec = (extra = {}) => {
    if (style === "cartoon") return { cartoon: { ...colorOf(), style: "rectangle", arrows: true, tubes: false,
      thickness: 0.5, width: 1.9, ...extra } };
    if (style === "trace") return { cartoon: { ...colorOf(), style: "trace", thickness: 0.35, ...extra } };
    return { stick: color === "plddt" ? { colorfunc: (a) => plddtColor(a.b), radius: 0.2, ...extra } : { colorscheme: "Jmol", radius: 0.2, ...extra } };
  };
  const termini = () => {
    const atoms = viewer.selectedAtoms({ atom: "CA" });
    if (!atoms.length) return;
    const first = atoms[0], last = atoms[atoms.length - 1];
    const lab = { fontSize: 13, fontColor: "#10201d", backgroundColor: "#ffffff", backgroundOpacity: 0.85,
      borderThickness: 1, borderColor: "#c7d4d0", inFront: true };
    viewer.addLabel("N", { ...lab, position: first });
    viewer.addLabel("C", { ...lab, position: last });
  };
  const apply = () => {
    viewer.setStyle({}, styleSpec(sel ? { opacity: 0.25 } : {}));
    if (sel) viewer.setStyle({ resi: sel.resi }, styleSpec({}));
    viewer.render();
  };
  const hoverTag = document.createElement("div");
  hoverTag.className = "hover-tag"; hoverTag.hidden = true;
  $("#viewer").appendChild(hoverTag);
  const hoverResidue = (resi, from) => {
    document.querySelectorAll("#seqStrip span").forEach((s) => s.classList.toggle("hov", resi != null && +s.dataset.i === resi));
    if (resi == null) { hoverTag.hidden = true; if (from !== "3d") ms({ mf: "hover", resi: null }); window.dispatchEvent(new CustomEvent("mf-hover", { detail: null })); return; }
    const aa = job.sequence[resi - 1], p = cur.plddt[resi - 1];
    const dev = job.analysis && job.analysis.comparison && cur.kind === "mf" ? job.analysis.comparison[0].per_residue_dev[resi - 1] : null;
    const rmsf = job.analysis && job.analysis.uncertainty ? job.analysis.uncertainty.rmsf[resi - 1] : null;
    hoverTag.textContent = `${aa}${resi} · pLDDT ${p.toFixed(1)}` + (dev != null ? ` · dev ${dev.toFixed(1)} Å` : "") + (rmsf != null ? ` · RMSF ${rmsf.toFixed(2)} Å` : "");
    hoverTag.hidden = false;
    if (from !== "3d") ms({ mf: "hover", resi });
    window.dispatchEvent(new CustomEvent("mf-hover", { detail: resi }));
  };
  window.mfLink = { hover: (r) => hoverResidue(r, "chart"), select: (resi, label) => setSel(resi, label, "chart") };
  const setSel = (resi, label, from) => {
    sel = resi && resi.length ? { resi } : null;
    if (engine === "molstar" && from !== "3d") ms({ mf: "highlight", resi: sel ? sel.resi : [] });
    $("#selLabel").textContent = sel ? label : "";
    $("#clearSel").hidden = !sel;
    $("#plotSel").textContent = sel ? label : "";
    document.querySelectorAll("#seqStrip span").forEach((s, i) => s.classList.toggle("sel", !!sel && sel.resi.includes(i + 1)));
    apply();
  };
  const scoreChips = () => {
    const chips = [];
    if (cur.kind === "mf") {
      if (cur.ptm != null) chips.push(scoreChip("pTM", cur.ptm.toFixed(2), "Predicted TM-score (estimated from PepFold's sampled models). ≥ 0.5 suggests the overall fold may be correct.", cur.ptm >= 0.5));
      chips.push(scoreChip("pLDDT", cur.mean.toFixed(1), "Mean predicted lDDT (0–100)", cur.mean >= 70));
      if (cur.tm != null) chips.push(scoreChip("TM vs ref", cur.tm.toFixed(2), "TM-score of this PepFold model against the reference structure. ≥ 0.5 = same fold.", cur.tm >= 0.5));
    } else {
      chips.push(scoreChip("pLDDT", cur.mean.toFixed(1), "Mean predicted lDDT of the reference model", cur.mean >= 70));
    }
    $("#scoreChips").innerHTML = chips.join("");
  };
  const showOverlay = (i) => {
    engine = "molstar";
    document.querySelectorAll("#engineSeg button").forEach((x) => x.classList.toggle("on", x.dataset.e === "molstar"));
    frame.hidden = false;
    $("#styleSeg").style.display = "none";
    const src = `static/molstar-view.html?job=${job.id}&overlay=${i}`;
    frame.dataset.src = src; frame.src = src;
    $("#legendNote").innerHTML = `Overlay: <b style="color:#566862">grey = ${esc(job.reference.label)}</b> · <b style="color:#d93025">red = PepFold ${i}</b> (superposed). Click a model button to return.`;
    $("#viewer").scrollIntoView({ behavior: "smooth", block: "center" });
  };
  let engine = "molstar";
  const frame = $("#molstarFrame");
  let msTheme = "plddt-confidence", msRepr = "cartoon", msReady = false, msBg = 16777215, spinning = false;
  const ms = (cmd) => { if (msReady && frame.contentWindow) frame.contentWindow.postMessage(cmd, "*"); };
  const showEngine = () => {
    const isMs = engine === "molstar";
    frame.hidden = !isMs;
    document.querySelectorAll("#viewer > canvas, #viewer > div:not(.viewer-msg)").forEach((el) => { if (el !== frame) el.style.visibility = isMs ? "hidden" : "visible"; });
    $("#styleSeg").style.display = isMs ? "none" : "";
    $("#reprSeg").style.display = isMs ? "" : "none";
    if (isMs) {
      const src = `static/molstar-view.html?job=${job.id}&model=${cur.key}&color=${msTheme}&repr=${msRepr}`;
      if (frame.dataset.src !== src) { msReady = false; frame.dataset.src = src; frame.src = src; }
    }
  };
  // messages from the Mol* frame: ready / hover / click / screenshot
  window.onmessage = (ev) => {
    const d = ev.data || {};
    if (d.mfReady) {
      msReady = true;
      if (msBg !== 16777215) ms({ mf: "bg", color: msBg });
      if (typeof motion !== "undefined" && motion !== "off") ms({ mf: "motion", mode: motion, speed: motion === "rock" ? speed / 2 : speed });
      if (sel) ms({ mf: "highlight", resi: sel.resi });
      captureImage();
    } else if ("mfHover" in d) {
      hoverResidue(d.mfHover ? d.mfHover.resi : null, "3d");
    } else if (d.mfUnfocus) {
      setSel(null, "", "3d");
    } else if (d.mfClick) {
      setSel([d.mfClick.resi], `Selected ${d.mfClick.resn} ${d.mfClick.resi}`, "3d");
    } else if (d.mfScreenshot) {
      if (d.tag === "download") {
        const a = document.createElement("a");
        a.href = d.mfScreenshot; a.download = `${job.name}_${cur.key === "ref" ? "reference" : "minifold"}.png`; a.click();
      } else {
        fetch(`/api/jobs/${job.id}/image`, { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ key: d.tag, data: d.mfScreenshot }) }).catch(() => {});
      }
    }
  };
  // store a Mol* render of each view for the ZIP download (once per model)
  const captured = new Set();
  const captureImage = () => {
    const tag = frame.dataset.src && frame.dataset.src.includes("overlay=") ? "overlay" : (cur.key === "ref" ? "ref" : "mf0");
    if (captured.has(tag) || (tag === "mf0" && cur.key !== "mf0")) return;
    captured.add(tag);
    setTimeout(() => ms({ mf: "screenshot", tag }), 1500);
  };
  const load = () => {
    viewer.removeAllModels();
    viewer.removeAllLabels();
    const mdl = viewer.addModel(cur.pdb, "pdb", { keepH: false, noComputeSecondaryStructure: true });
    // 3Dmol does not reliably read HELIX/SHEET records, so set each atom's secondary structure from the
    // server's DSSP assignment directly (h = helix, s = strand, c = coil). Strand arrows then follow N->C.
    const ssStr = ssFromPdb(cur.pdb, job.length);
    mdl.selectedAtoms({}).forEach((a) => {
      const c = ssStr[a.resi - 1];
      a.ss = c === "H" ? "h" : c === "E" ? "s" : "c";
      delete a.ssbegin; delete a.ssend;
    });
    let prev = null;
    mdl.selectedAtoms({ atom: "CA" }).forEach((a) => {
      if (!prev || prev.ss !== a.ss) { a.ssbegin = true; if (prev) prev.ssend = true; }
      prev = a;
    });
    if (prev) prev.ssend = true;
    termini();
    const ghost = cur.kind === "ref" ? (hasMf ? models[0].plddt : null) : (ref ? ref.plddt : null);
    drawPlddt(cur.plddt, job.sequence, ghost);
    drawSS(ssFromPdb(cur.pdb, job.length));
    $("#plddtLegend").textContent = ghost
      ? `Solid: ${cur.label} · dashed: ${cur.kind === "ref" ? "PepFold 0" : ref.label}. Click or drag on the sequence to select residues.` : "Click or drag on the sequence to select residues.";
    drawMatrix(cur, job);
    scoreChips();
    renderConfidence(cur, job);
    $("#legendNote").textContent = cur.kind === "mf" ? "Showing PepFold (experimental) prediction." : `Showing ${cur.label} reference structure.`;
    banner.hidden = true;
    if (!ref) {
      banner.hidden = false;
      banner.className = "banner bad";
      banner.innerHTML = `<b>No AlphaFold DB or ESMFold structure is available for this sequence</b> (${esc(job.reference_status || "lookup failed")}). Only the experimental PepFold prediction is shown — check its pLDDT before relying on it.`;
    }
    document.querySelectorAll("#modelsTable tbody tr").forEach((tr) => tr.classList.toggle("on", tr.dataset.k === cur.key));
    apply();
    showEngine();
    if (window.MFAnalysis) MFAnalysis.render(job, cur.key, { overlay: (i) => showOverlay(i) });
  };

  viewer.setHoverable({}, true, (atom, v) => {
    if (atom.label) return;
    atom.label = v.addLabel(`${atom.resn} ${atom.resi} · pLDDT ${atom.b.toFixed(1)}`, {
      position: atom, backgroundColor: "#10221f", fontColor: "white", fontSize: 12, backgroundOpacity: 0.9 });
  }, (atom, v) => { if (atom.label) { v.removeLabel(atom.label); delete atom.label; } });
  viewer.setClickable({}, true, (atom) => setSel([atom.resi], `Selected ${atom.resn} ${atom.resi}`));

  const want = new URLSearchParams(location.hash.split("?")[1] || "").get("model");
  if (want && entries.some((e) => e.key === want)) {
    cur = entries.find((e) => e.key === want);
    document.querySelectorAll("#modelSeg button").forEach((x) => x.classList.toggle("on", x.dataset.k === want));
  }
  load();
  viewer.zoomTo();
  viewer.render();

  const segBind = (selr, key, setter, rezoom) => document.querySelectorAll(`${selr} button`).forEach((b) => b.onclick = () => {
    document.querySelectorAll(`${selr} button`).forEach((x) => x.classList.toggle("on", x === b));
    setter(b.dataset[key]);
    if (rezoom) { load(); viewer.zoomTo(); viewer.render(); } else apply();
  });
  const pickTheme = (v) => {
    msTheme = v;
    color = v === "plddt-confidence" ? "plddt" : "chain";
    document.querySelectorAll("#colorSeg button").forEach((x) => x.classList.toggle("on", x.dataset.c === v));
    if (engine === "molstar") ms({ mf: "color", theme: v }); else apply();
    $("#legendNote").textContent = v === "plddt-confidence" ? "" : `Coloured by ${v.replace(/-/g, " ")} (pLDDT legend not applicable).`;
  };
  document.querySelectorAll("#colorSeg button").forEach((b) => b.onclick = () => pickTheme(b.dataset.c));
  const ATOM_VIEWS = new Set(["cartoon-sticks", "cartoon-surface", "ball-and-stick", "spacefill", "molecular-surface", "gaussian-surface"]);
  const pickRepr = (r) => {
    const needReload = ATOM_VIEWS.has(r) !== ATOM_VIEWS.has(msRepr) && cur.kind === "mf";
    msRepr = r;
    document.querySelectorAll("#reprSeg button").forEach((x) => x.classList.toggle("on", x.dataset.r === r));
    if (engine !== "molstar") { engine = "molstar"; document.querySelectorAll("#engineSeg button").forEach((x) => x.classList.toggle("on", x.dataset.e === "molstar")); }
    if (needReload) showEngine(); else ms({ mf: "style", repr: r });
    $("#legendNote").textContent = ATOM_VIEWS.has(r) && cur.kind === "mf"
      ? "Side chains rebuilt from ideal templates (PDBFixer) on PepFold's predicted backbone; they are not predicted." : "";
  };
  document.querySelectorAll("#reprSeg button").forEach((b) => b.onclick = () => pickRepr(b.dataset.r));
  // rotation: off / spin / rock + speed
  let motion = "off", speed = 0.6;
  document.querySelectorAll("#motionSeg button").forEach((b) => b.onclick = () => {
    motion = b.dataset.m;
    document.querySelectorAll("#motionSeg button").forEach((x) => x.classList.toggle("on", x === b));
    ms({ mf: "motion", mode: motion, speed: motion === "rock" ? speed / 2 : speed });
  });
  $("#speedRange").oninput = (e) => {
    speed = +e.target.value; $("#speedVal").textContent = speed.toFixed(1);
    if (motion !== "off") ms({ mf: "motion", mode: motion, speed: motion === "rock" ? speed / 2 : speed });
  };
  document.querySelectorAll("#bgSeg button, #bgSeg2 button").forEach((b) => b.onclick = () => {
    document.querySelectorAll("#bgSeg button, #bgSeg2 button").forEach((x) => x.classList.toggle("on", x.dataset.b === b.dataset.b));
    msBg = +b.dataset.b; ms({ mf: "bg", color: msBg });
  });
  $("#shotBtn").onclick = () => ms({ mf: "screenshot", tag: "download" });
  $("#settingsBtn").onclick = () => { const v = $("#vsettings"); v.hidden = !v.hidden; $("#settingsBtn").classList.toggle("on", !v.hidden); };
  segBind("#engineSeg", "e", (v) => { engine = v; showEngine(); });
  segBind("#styleSeg", "s", (v) => (style = v));
  segBind("#modelSeg", "k", (k) => { cur = entries.find((e) => e.key === k); }, true);
  document.querySelectorAll("#modelsTable tbody tr").forEach((tr) => tr.onclick = () => {
    const btn = document.querySelector(`#modelSeg button[data-k="${tr.dataset.k}"]`);
    if (btn) btn.click(); else { cur = entries.find((e) => e.key === tr.dataset.k); load(); }
  });
  $("#resetView").onclick = () => { if (engine === "molstar") ms({ mf: "reset" }); else { viewer.zoomTo(); viewer.render(); } };
  $("#clearSel").onclick = () => setSel(null);

  // ---- sequence track: click / drag to select a residue range
  let dragStart = null;
  const strip = $("#seqStrip");
  strip.onmousedown = (e) => { const s = e.target.closest("span[data-i]"); if (s) { dragStart = +s.dataset.i; e.preventDefault(); } };
  strip.onmousemove = (e) => { const s2 = e.target.closest("span[data-i]"); hoverResidue(s2 ? +s2.dataset.i : null, "seq"); };
  strip.onmouseleave = () => hoverResidue(null, "seq");
  // pLDDT chart: hover shows the residue everywhere, click selects it
  const pc = $("#plddtCanvas");
  const pcRes = (e) => { const r = pc.getBoundingClientRect(); const L = job.length; const x = (e.clientX - r.left - 34) / (r.width - 42);
    return Math.min(L, Math.max(1, Math.round(x * (L - 1)) + 1)); };
  pc.style.cursor = "pointer";
  pc.onmousemove = (e) => hoverResidue(pcRes(e), "chart");
  pc.onmouseleave = () => hoverResidue(null, "chart");
  pc.onclick = (e) => { const r = pcRes(e); setSel([r], `Selected residue ${r} (${job.sequence[r - 1]})`, "chart"); };
  strip.onmouseup = (e) => {
    const s = e.target.closest("span[data-i]");
    if (dragStart == null || !s) { dragStart = null; return; }
    const a = Math.min(dragStart, +s.dataset.i), b = Math.max(dragStart, +s.dataset.i);
    dragStart = null;
    const resi = Array.from({ length: b - a + 1 }, (_, k) => a + k);
    setSel(resi, a === b ? `Selected residue ${a} (${job.sequence[a - 1]})` : `Selected residues ${a}–${b}`);
  };

  // ---- PAE plot: drag a box to select scored (x) and aligned (y) residue ranges, like AlphaFold DB
  const cv = $("#distCanvas"), brush = $("#paeBrush");
  let b0 = null;
  const toRes = (ev) => {
    const r = cv.getBoundingClientRect(), L = job.length;
    return [Math.min(L, Math.max(1, Math.ceil((ev.clientX - r.left) / r.width * L))),
            Math.min(L, Math.max(1, Math.ceil((ev.clientY - r.top) / r.height * L))), r];
  };
  cv.onmousedown = (ev) => { b0 = toRes(ev); ev.preventDefault(); };
  window.onmousemove = (ev) => {
    if (!b0) return;
    const [x, y] = toRes(ev), L = job.length;
    const x0 = Math.min(b0[0], x), x1 = Math.max(b0[0], x), y0 = Math.min(b0[1], y), y1 = Math.max(b0[1], y);
    Object.assign(brush.style, { left: `${(x0 - 1) / L * 100}%`, top: `${(y0 - 1) / L * 100}%`,
      width: `${(x1 - x0 + 1) / L * 100}%`, height: `${(y1 - y0 + 1) / L * 100}%` });
    brush.hidden = false;
  };
  window.onmouseup = (ev) => {
    if (!b0) return;
    const [x, y] = toRes(ev);
    const x0 = Math.min(b0[0], x), x1 = Math.max(b0[0], x), y0 = Math.min(b0[1], y), y1 = Math.max(b0[1], y);
    b0 = null;
    const set = new Set();
    for (let i = x0; i <= x1; i++) set.add(i);
    for (let i = y0; i <= y1; i++) set.add(i);
    setSel([...set].sort((a, b) => a - b), `Scored ${x0}–${x1} · aligned ${y0}–${y1}`);
  };

  // ---- downloads
  const zb = $("#zipBtn");
  zb.disabled = false;
  zb.onclick = () => MFDownload(`/api/jobs/${job.id}/zip`, `fold_${job.name}.zip`);
}

// Secondary structure from the HELIX/SHEET records the server adds (DSSP).
function ssFromPdb(pdb, L) {
  const ss = Array(L).fill("-");
  for (const line of pdb.split("\n")) {
    if (line.startsWith("HELIX ")) {
      const a = +line.slice(21, 25), b = +line.slice(33, 37);  // PDB v3.3 initSeqNum 22-25, endSeqNum 34-37
      for (let i = a; i <= b; i++) if (i >= 1 && i <= L) ss[i - 1] = "H";
    } else if (line.startsWith("SHEET ")) {
      const a = +line.slice(22, 26), b = +line.slice(33, 37);  // SHEET initSeqNum 23-26, endSeqNum 34-37
      for (let i = a; i <= b; i++) if (i >= 1 && i <= L) ss[i - 1] = "E";
    }
  }
  return ss.join("");
}

function drawSS(ss) {
  const c = $("#ssCanvas"), dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = 22;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  const L = ss.length, padL = 0, w = W, x = (i) => padL + (i * w) / L, mid = H / 2;
  ctx.strokeStyle = "#9aa0a6"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
  let i = 0, nH = 0, nE = 0;
  while (i < L) {
    let j = i;
    while (j + 1 < L && ss[j + 1] === ss[i]) j++;
    const x0 = x(i), x1 = x(j + 1);
    if (ss[i] === "H") {
      nH++;
      ctx.fillStyle = "#d81b60";
      ctx.beginPath(); ctx.roundRect(x0, 3, Math.max(2, x1 - x0), H - 6, 5); ctx.fill();
    } else if (ss[i] === "E") {
      nE++;
      const head = Math.min(9, (x1 - x0) * 0.45);
      ctx.fillStyle = "#f9a825";
      ctx.beginPath();
      ctx.moveTo(x0, mid - 4); ctx.lineTo(x1 - head, mid - 4); ctx.lineTo(x1 - head, 2); ctx.lineTo(x1, mid);
      ctx.lineTo(x1 - head, H - 2); ctx.lineTo(x1 - head, mid + 4); ctx.lineTo(x0, mid + 4); ctx.closePath(); ctx.fill();
    }
    i = j + 1;
  }
  const pct = (ch) => Math.round((100 * ss.split("").filter((s) => s === ch).length) / Math.max(1, L));
  $("#ssSummary").textContent = `${nH} helices (${pct("H")}%) · ${nE} strands (${pct("E")}%) · DSSP`;
}

// Confidence-by-region card: share of residues per pLDDT band + lowest-confidence stretches (clickable).
function renderConfidence(cur, job) {
  const p = cur.plddt || [], L = p.length;
  if (!L) return;
  const bands = [["Very high", 90, 101, "#0053d6"], ["Confident", 70, 90, "#65cbf3"], ["Low", 50, 70, "#ffdb13"], ["Very low", -1, 50, "#ff7d45"]];
  const cnt = bands.map(([, lo, hi]) => p.filter((v) => v > lo && v <= hi).length);
  $("#confWho").textContent = `— ${cur.label}`;
  $("#confBar").innerHTML = bands.map(([, , , col], i) => `<i style="width:${100 * cnt[i] / L}%;background:${col}"></i>`).join("");
  $("#confLegend").innerHTML = bands.map(([nm, , , col], i) =>
    `<span><i class="rl" style="background:${col}"></i>${nm}: <b>${cnt[i]}</b> (${Math.round(100 * cnt[i] / L)}%)</span>`).join("");
  // stretches of >= 3 residues below 70, else the 3 lowest single residues
  const runs = [];
  for (let i = 0; i < L;) {
    if (p[i] < 70) { let j = i; while (j + 1 < L && p[j + 1] < 70) j++; if (j - i + 1 >= 3) runs.push([i + 1, j + 1]); i = j + 1; } else i++;
  }
  let items = runs.map(([a, b]) => ({ resi: Array.from({ length: b - a + 1 }, (_, k) => a + k), label: `${job.sequence[a - 1]}${a}–${job.sequence[b - 1]}${b}`,
    mean: p.slice(a - 1, b).reduce((x, y) => x + y, 0) / (b - a + 1) }));
  if (!items.length) items = p.map((v, i) => [v, i + 1]).sort((x, y) => x[0] - y[0]).slice(0, 3)
    .map(([v, r]) => ({ resi: [r], label: `${job.sequence[r - 1]}${r}`, mean: v }));
  $("#lowChips").innerHTML = items.map((it, k) => `<span class="chip-res ${it.mean < 50 ? "" : it.mean < 70 ? "warn" : "blue"}" data-k="${k}">${it.label} · pLDDT ${it.mean.toFixed(0)}</span>`).join("");
  document.querySelectorAll("#lowChips .chip-res").forEach((c) => c.onclick = () => window.mfLink && window.mfLink.select(items[+c.dataset.k].resi, `Low-confidence stretch ${items[+c.dataset.k].label}`));
}

function drawMatrix(cur, job) {
  const hint = $("#plotHint");
  $("#paeBrush").hidden = true;
  if (cur && cur.pae) {
    $("#plotTitle").textContent = "Predicted aligned error";
    $("#cbarMax").textContent = "30";
    $("#cbarLabel").textContent = "Expected position error (Ångströms)";
    hint.textContent = cur.kind === "ref"
      ? `${cur.label} PAE. Dark green = low expected error between the two residues' relative positions. Drag on the plot to highlight residue ranges in 3D.`
      : "PepFold estimate: spread of each residue's position in every other residue's frame across the sampled models, plus a pLDDT term. Drag on the plot to highlight residue ranges in 3D.";
    drawHeat(cur.pae, 30);
  } else if (job.distance_map) {
    $("#plotTitle").textContent = "PepFold predicted Cβ distance map";
    $("#cbarMax").textContent = "22+";
    $("#cbarLabel").textContent = "Predicted distance (Ångströms)";
    hint.textContent = cur && cur.kind === "ref" ? `${cur.label} provides no PAE for this entry; showing PepFold's distogram instead.` : "From PepFold's distogram head.";
    drawHeat(job.distance_map, 22);
  } else {
    $("#plotTitle").textContent = "Predicted aligned error";
    hint.textContent = "No PAE available for this structure.";
    const c = $("#distCanvas");
    c.getContext("2d").clearRect(0, 0, c.width, c.height);
  }
}

function heatColor(d, vmax) {
  // AlphaFold DB PAE palette: dark green (low error) -> white (high error)
  const t = Math.min(1, Math.max(0, d / vmax));
  const stops = [[0, [13, 79, 42]], [0.25, [46, 139, 87]], [0.55, [152, 209, 161]], [0.8, [232, 245, 233]], [1, [255, 255, 255]]];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1], [t1, c1] = stops[i];
      const u = (t - t0) / (t1 - t0);
      return c0.map((c, k) => Math.round(c + u * (c1[k] - c)));
    }
  }
  return [255, 255, 255];
}

function drawHeat(D, vmax) {
  const c = $("#distCanvas"), L = D.length;
  c.width = L; c.height = L;
  const ctx = c.getContext("2d"), img = ctx.createImageData(L, L);
  for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
    // row = aligned residue (y), column = scored residue (x), as in AlphaFold DB
    const [r, g, b] = heatColor(D[i][j], vmax), k = 4 * (i * L + j);
    img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawPlddt(p, seq, ghost) {
  const c = $("#plddtCanvas"), dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = 120;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  const padL = 34, padB = 20, w = W - padL - 8, h = H - padB - 8;
  [[90, 100, "#0053d6"], [70, 90, "#65cbf3"], [50, 70, "#ffdb13"], [0, 50, "#ff7d45"]].forEach(([a, b, col]) => {
    ctx.fillStyle = col + "22";
    ctx.fillRect(padL, 8 + h * (1 - b / 100), w, h * (b - a) / 100);
  });
  ctx.strokeStyle = "#c7d4d0"; ctx.fillStyle = "#566862"; ctx.font = "11px Inter, sans-serif";
  [0, 50, 70, 90, 100].forEach((v) => {
    const y = 8 + h * (1 - v / 100);
    ctx.fillText(v, 4, y + 4);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.globalAlpha = 0.4; ctx.stroke(); ctx.globalAlpha = 1;
  });
  const x = (i) => padL + (p.length === 1 ? w / 2 : (i * w) / (p.length - 1));
  if (ghost) {
    ctx.strokeStyle = "#9aa0a6"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ghost.forEach((v, i) => (i ? ctx.lineTo(x(i), 8 + h * (1 - v / 100)) : ctx.moveTo(x(i), 8 + h * (1 - v / 100))));
    ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.lineWidth = 2;
  for (let i = 1; i < p.length; i++) {
    ctx.strokeStyle = plddtColor((p[i] + p[i - 1]) / 2);
    ctx.beginPath(); ctx.moveTo(x(i - 1), 8 + h * (1 - p[i - 1] / 100)); ctx.lineTo(x(i), 8 + h * (1 - p[i] / 100)); ctx.stroke();
  }
  ctx.fillStyle = "#566862";
  const step = Math.max(10, Math.ceil(p.length / 10 / 10) * 10);
  for (let i = 0; i < p.length; i += step) ctx.fillText(i + 1, x(i) - 4, H - 4);
  $("#seqStrip").innerHTML = [...seq].map((aa, i) =>
    `<span data-i="${i + 1}" title="${aa}${i + 1} · pLDDT ${p[i].toFixed(1)}" style="background:${plddtColor(p[i])}${p[i] > 90 ? "55" : "40"}">${aa}</span>`).join("");
}

/* ------------------------------------------------------------- boot */
wsBoot();
$("#hostLabel").textContent = location.host;
refreshModel();
setInterval(refreshModel, 30000);
route();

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

(async () => {
  const p = sessionStorage.getItem("mf_pending_job");
  if (!p) return;
  sessionStorage.removeItem("mf_pending_job");
  const body = JSON.parse(p);
  if (sessionStorage.getItem("mf_skip_minifold")) { body.run_minifold = false; sessionStorage.removeItem("mf_skip_minifold"); }
  try { const job = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) }); location.hash = `#/job/${job.id}`; }
  catch (e) { toast(e.message); }
})();

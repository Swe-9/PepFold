/* PepFold result-page analysis panels: comparison, validation (Ramachandran + checks), uncertainty.
   Exposes window.MFAnalysis.render(job, curKey, hooks). Uses $, esc, plddtColor from app.js. */
"use strict";

(function () {
  const RAMA_FAV = [[-160, -45, -70, -10], [-180, -45, 100, 180], [-180, -45, -180, -165], [45, 75, 15, 60]];
  const RAMA_ALW = [[-180, -25, -110, 30], [-180, -25, 60, 180], [-180, -25, -180, -150], [25, 110, -30, 100], [-180, -30, 30, 60]];

  function setupCanvas(c, H) {
    const dpr = window.devicePixelRatio || 1, W = c.clientWidth;
    c.width = W * dpr; c.height = (H || c.clientHeight || W) * dpr;
    const ctx = c.getContext("2d");
    ctx.scale(dpr, dpr);
    return [ctx, W, H || c.clientHeight || W];
  }

  function kpi(label, value, cls, title) {
    return `<div class="kpi ${cls || ""}" title="${esc(title || "")}"><span>${label}</span><b>${value}</b></div>`;
  }


  // Linking helpers: residue index from x on a bar chart, then hover/select through window.mfLink.
  function linkBars(canvas, L, padL, padR, job) {
    canvas.style.cursor = "pointer";
    const res = (e) => { const r = canvas.getBoundingClientRect(); const x = (e.clientX - r.left - padL) / (r.width - padL - padR);
      return Math.min(L, Math.max(1, Math.floor(x * L) + 1)); };
    canvas.onmousemove = (e) => window.mfLink && window.mfLink.hover(res(e));
    canvas.onmouseleave = () => window.mfLink && window.mfLink.hover(null);
    canvas.onclick = (e) => { const r = res(e); window.mfLink && window.mfLink.select([r], `Selected residue ${r} (${job.sequence[r - 1]})`); };
  }
  function linkMatrix(canvas, L, job) {
    canvas.style.cursor = "crosshair";
    const res = (e) => { const r = canvas.getBoundingClientRect();
      return [Math.min(L, Math.max(1, Math.ceil((e.clientX - r.left) / r.width * L))), Math.min(L, Math.max(1, Math.ceil((e.clientY - r.top) / r.height * L)))]; };
    canvas.onmousemove = (e) => window.mfLink && window.mfLink.hover(res(e)[0]);
    canvas.onmouseleave = () => window.mfLink && window.mfLink.hover(null);
    canvas.onclick = (e) => { const [i, j] = res(e); window.mfLink && window.mfLink.select([i, j].sort((a, b) => a - b), `Residue pair ${job.sequence[i - 1]}${i} – ${job.sequence[j - 1]}${j}`); };
  }

  // --------------------------------------------------------------- comparison
  function devColor(d) {
    if (d == null) return "#d5e0dc";
    return d <= 1 ? "#0053d6" : d <= 2 ? "#65cbf3" : d <= 4 ? "#ffdb13" : "#ff7d45";
  }

  function drawDev(dev) {
    const [ctx, W, H] = setupCanvas($("#devCanvas"), 130);
    const padL = 30, padB = 18, w = W - padL - 6, h = H - padB - 6, L = dev.length;
    const vmax = Math.max(6, Math.ceil(Math.max(...dev.filter((x) => x != null))));
    ctx.font = "11px Inter, sans-serif"; ctx.fillStyle = "#566862"; ctx.strokeStyle = "#e1eae7";
    [0, 2, 4, vmax].forEach((v) => {
      const y = 6 + h * (1 - v / vmax);
      ctx.fillText(v, 4, y + 4);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + w, y); ctx.stroke();
    });
    const bw = w / L;
    dev.forEach((d, i) => {
      ctx.fillStyle = devColor(d);
      const v = d == null ? 0 : Math.min(d, vmax);
      ctx.fillRect(padL + i * bw + 0.5, 6 + h * (1 - v / vmax), Math.max(1, bw - 1), h * v / vmax);
    });
    ctx.fillStyle = "#566862";
    const step = Math.max(10, Math.ceil(L / 10 / 10) * 10);
    for (let i = 0; i < L; i += step) ctx.fillText(i + 1, padL + i * bw, H - 3);
  }

  function drawDDM(M) {
    const c = $("#ddmCanvas"), L = M.length;
    c.width = L; c.height = L;
    const ctx = c.getContext("2d"), img = ctx.createImageData(L, L);
    const stops = [[0, [255, 255, 255]], [0.25, [253, 224, 197]], [0.5, [245, 158, 76]], [0.75, [194, 65, 12]], [1, [124, 45, 18]]];
    const col = (v) => {
      const t = Math.min(1, v / 8);
      for (let i = 1; i < stops.length; i++) if (t <= stops[i][0]) {
        const [t0, c0] = stops[i - 1], [t1, c1] = stops[i], u = (t - t0) / (t1 - t0);
        return c0.map((x, k) => Math.round(x + u * (c1[k] - x)));
      }
      return stops[stops.length - 1][1];
    };
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
      const [r, g, b] = col(M[i][j]), k = 4 * (i * L + j);
      img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderCompare(job, idx, hooks) {
    const a = job.analysis || {}, cmp = a.comparison && a.comparison[idx];
    const ref = job.reference;
    if (!cmp || !ref) {
      $("#cmpKpis").innerHTML = "";
      $("#cmpHint").textContent = ref ? "Comparison not available for this job." : "No AlphaFold DB / ESMFold reference for this sequence, so there is nothing to compare against.";
      $("#overlayBtn").hidden = true;
      const [ctx, W] = setupCanvas($("#devCanvas"), 130); ctx.clearRect(0, 0, W, 130);
      return;
    }
    const tmc = cmp.tm_score >= 0.5 ? "ok" : "bad";
    $("#cmpKpis").innerHTML =
      kpi("TM-score", cmp.tm_score.toFixed(3), tmc, "≥ 0.5 = same fold") +
      kpi("Cα RMSD", cmp.rmsd_ca.toFixed(2) + " Å", cmp.rmsd_ca <= 2 ? "ok" : cmp.rmsd_ca <= 4 ? "warn" : "bad") +
      kpi("GDT-TS", cmp.gdt_ts.toFixed(1), cmp.gdt_ts >= 70 ? "ok" : cmp.gdt_ts >= 50 ? "warn" : "bad", "Mean % of residues within 1/2/4/8 Å") +
      kpi("GDT-HA", cmp.gdt_ha.toFixed(1), cmp.gdt_ha >= 60 ? "ok" : cmp.gdt_ha >= 40 ? "warn" : "bad", "Mean % within 0.5/1/2/4 Å") +
      kpi("Within 2 Å", Math.round(100 * cmp.frac_within_2A) + "%", cmp.frac_within_2A >= 0.8 ? "ok" : "warn");
    drawDev(cmp.per_residue_dev);
    drawDDM(cmp.distance_difference);
    linkBars($("#devCanvas"), cmp.per_residue_dev.length, 30, 6, job);
    linkMatrix($("#ddmCanvas"), cmp.distance_difference.length, job);
    const worst = cmp.per_residue_dev.map((d, i) => [d, i + 1]).filter((x) => x[0] != null).sort((x, y) => y[0] - x[0]).slice(0, 5);
    $("#cmpHint").textContent = `PepFold ${idx} superposed on ${ref.label} (TM-score superposition, ${cmp.n_aligned} residues). ` +
      `Largest deviations: ${worst.map(([d, r]) => `${job.sequence[r - 1]}${r} ${d.toFixed(1)} Å`).join(", ")}. Colours: ≤1 Å blue, ≤2 Å light blue, ≤4 Å yellow, >4 Å orange.`;
    const ob = $("#overlayBtn");
    ob.hidden = false;
    ob.onclick = () => hooks.overlay(idx);
  }

  // --------------------------------------------------------------- validation
  // Named Ramachandran regions (degrees). Drawn as coloured areas and used to classify each residue.
  const RAMA_REGIONS = [
    { key: "ah", name: "\u03b1-helix (right-handed)", color: "#f4a6c0", boxes: [[-160, -45, -70, -10]] },
    { key: "b", name: "\u03b2-sheet", color: "#9fc5f8", boxes: [[-180, -90, 100, 180], [-180, -90, -180, -165]] },
    { key: "pp", name: "polyproline II", color: "#b8e0c2", boxes: [[-90, -45, 100, 180]] },
    { key: "lh", name: "left-handed \u03b1", color: "#ffd59e", boxes: [[45, 75, 15, 60]] },
  ];
  const inBox = (b, phi, psi) => b[0] <= phi && phi <= b[1] && b[2] <= psi && psi <= b[3];
  const regionOf = (r) => {
    for (const R of RAMA_REGIONS) if (R.boxes.some((b) => inBox(b, r.phi, r.psi))) return R.key;
    return r.class === "outlier" ? "out" : "alw";
  };

  function renderValidation(job, key) {
    const a = job.analysis || {}, v = a.validation && a.validation[key];
    const name = key === "ref" ? (job.reference ? job.reference.label : "Reference") : "PepFold";
    $("#ramaTitle").textContent = `Ramachandran plot \u2014 ${name}`;
    $("#valTitle").textContent = `Structure checks \u2014 ${name}`;
    const [ctx, W] = setupCanvas($("#ramaCanvas"));
    ctx.clearRect(0, 0, W, W);
    if (!v) { $("#valTable").innerHTML = ""; $("#regionTable").innerHTML = ""; $("#valHint").textContent = "Validation not available."; return; }
    const pad = 30, s = W - pad - 8;
    const X = (phi) => pad + (phi + 180) / 360 * s, Y = (psi) => 6 + (180 - psi) / 360 * s;
    const box = (b, col) => { ctx.fillStyle = col; ctx.fillRect(X(b[0]), Y(b[3]), X(b[1]) - X(b[0]), Y(b[2]) - Y(b[3])); };
    RAMA_ALW.forEach((b) => box(b, "#eef2f7"));
    RAMA_REGIONS.forEach((R) => R.boxes.forEach((b) => box(b, R.color)));
    ctx.strokeStyle = "#c7d4d0"; ctx.lineWidth = 1; ctx.strokeRect(pad, 6, s, s);
    ctx.font = "10px Inter, sans-serif";
    [-180, -90, 0, 90, 180].forEach((t) => {
      ctx.strokeStyle = "#e3e6ea"; ctx.beginPath(); ctx.moveTo(X(t), 6); ctx.lineTo(X(t), 6 + s); ctx.moveTo(pad, Y(t)); ctx.lineTo(pad + s, Y(t)); ctx.stroke();
      ctx.fillStyle = "#566862"; ctx.fillText(t, X(t) - 8, 6 + s + 12); ctx.fillText(t, 2, Y(t) + 3);
    });
    ctx.fillStyle = "#3c4043"; ctx.font = "11px Inter, sans-serif";
    ctx.fillText("\u03c6 (deg)", pad + s / 2 - 16, W - 1);
    ctx.save(); ctx.translate(11, 6 + s / 2 + 18); ctx.rotate(-Math.PI / 2); ctx.fillText("\u03c8 (deg)", 0, 0); ctx.restore();
    // region captions on the plot
    ctx.font = "bold 10px Inter, sans-serif"; ctx.fillStyle = "rgba(60,64,67,.75)";
    ctx.fillText("\u03b1", X(-110), Y(-35)); ctx.fillText("\u03b2", X(-150), Y(150)); ctx.fillText("PII", X(-78), Y(150)); ctx.fillText("L\u03b1", X(52), Y(48));
    v.rama.forEach((r) => {
      ctx.fillStyle = r.class === "outlier" ? "#d93025" : r.gly ? "#2e7d32" : "#10201d";
      ctx.beginPath(); ctx.arc(X(r.phi), Y(r.psi), r.class === "outlier" ? 3.6 : 2.5, 0, 2 * Math.PI); ctx.fill();
    });
    const rc = $("#ramaCanvas");
    rc.style.cursor = "pointer";
    const nearest = (e) => { const r = rc.getBoundingClientRect(); const mx = (e.clientX - r.left) * (W / r.width), my = (e.clientY - r.top) * (W / r.width);
      let best = null, bd = 64; v.rama.forEach((p) => { const d = (X(p.phi) - mx) ** 2 + (Y(p.psi) - my) ** 2; if (d < bd) { bd = d; best = p; } }); return best; };
    rc.onmousemove = (e) => { const p = nearest(e); rc.title = p ? `${p.resn}${p.resi}  \u03c6 ${p.phi}\u00b0  \u03c8 ${p.psi}\u00b0  (${p.class})` : ""; window.mfLink && window.mfLink.hover(p ? p.resi : null); };
    rc.onmouseleave = () => window.mfLink && window.mfLink.hover(null);
    rc.onclick = (e) => { const p = nearest(e); if (p && window.mfLink) window.mfLink.select([p.resi], `${p.resn}${p.resi} \u03c6 ${p.phi}\u00b0 \u03c8 ${p.psi}\u00b0 (${p.class})`); };

    // region breakdown table (clickable rows select those residues in 3D)
    const groups = { ah: [], b: [], pp: [], lh: [], alw: [], out: [] };
    v.rama.forEach((r) => groups[regionOf(r)].push(r));
    const rows = [...RAMA_REGIONS.map((R) => [R.key, R.name, R.color]), ["alw", "other allowed", "#eef2f7"], ["out", "outlier", "#d93025"]];
    const n = Math.max(1, v.rama.length);
    $("#regionTable").innerHTML = `<thead><tr><th>Region</th><th>Residues</th><th></th></tr></thead><tbody>${rows.map(([k, nm, col]) => {
      const g = groups[k], pct = Math.round(100 * g.length / n);
      return `<tr data-k="${k}" style="cursor:${g.length ? "pointer" : "default"}"><td><i class="rl" style="background:${col}"></i>${nm}</td>
        <td>${g.length} <span class="muted">(${pct}%)</span></td><td><div class="bar"><i style="width:${pct}%;background:${k === "alw" ? "#c4cbd6" : col}"></i></div></td></tr>`;
    }).join("")}</tbody>`;
    document.querySelectorAll("#regionTable tbody tr").forEach((tr) => tr.onclick = () => {
      const g = groups[tr.dataset.k]; if (!g.length || !window.mfLink) return;
      window.mfLink.select(g.map((r) => r.resi), `${g.length} residues in ${tr.cells[0].innerText.trim()}`);
    });

    $("#valTable").innerHTML = `<thead><tr><th>Check</th><th>Value</th><th>Target</th><th></th></tr></thead><tbody>${
      v.checks.map((c) => `<tr><td>${esc(c.name)}</td><td>${esc(c.value)}</td><td style="color:#566862">${esc(c.target)}</td>
        <td><span class="badge ${c.status}">${c.status}</span></td></tr>`).join("")}</tbody>`;
    // clickable chips for problem residues
    const chips = [];
    v.rama_outliers.forEach((t) => chips.push([t, "Ramachandran outlier", ""]));
    v.clash_residues.forEach((r) => chips.push([`${job.sequence[r - 1]}${r}`, "backbone clash", "warn"]));
    $("#valChips").innerHTML = chips.length ? chips.map(([t, why, cls]) => `<span class="chip-res ${cls}" data-r="${t.replace(/\D/g, "")}" title="${why} \u2014 click to zoom">${t} \u00b7 ${why}</span>`).join("")
      : '<span class="muted" style="font-size:12px">No outliers or clashes.</span>';
    document.querySelectorAll("#valChips .chip-res").forEach((c) => c.onclick = () => window.mfLink && window.mfLink.select([+c.dataset.r], c.textContent));
    const bits = [];
    if (v.ss_composition) bits.push(`DSSP: ${Math.round(100 * v.ss_composition.helix)}% helix, ${Math.round(100 * v.ss_composition.strand)}% strand.`);
    bits.push(key === "ref" ? "Full-atom reference; checks use the backbone only, for a like-for-like comparison with PepFold."
      : "Backbone-only checks (PepFold predicts N, C\u03b1, C, O); region boundaries approximate MolProbity contours.");
    $("#valHint").textContent = bits.join(" ");
  }

  // --------------------------------------------------------------- uncertainty
  function renderUncertainty(job) {
    const u = (job.analysis || {}).uncertainty;
    const [ctx, W, H] = setupCanvas($("#uncCanvas"), 170);
    ctx.clearRect(0, 0, W, H);
    if (!u) {
      $("#uncKpis").innerHTML = "";
      $("#uncHint").textContent = "Needs at least 2 PepFold models (choose 3 or 5 models when submitting).";
      return;
    }
    const p = job.models[0].plddt, L = u.rmsf.length;
    $("#uncKpis").innerHTML =
      kpi("Models", u.n_models) +
      kpi("Mean RMSF", u.mean_rmsf.toFixed(2) + " Å", u.mean_rmsf < 1 ? "ok" : u.mean_rmsf < 2 ? "warn" : "bad", "Average per-residue spread across sampled models") +
      kpi("Max RMSF", u.max_rmsf.toFixed(2) + " Å", u.max_rmsf < 2 ? "ok" : u.max_rmsf < 4 ? "warn" : "bad") +
      kpi("Pairwise RMSD", u.mean_pairwise_rmsd.toFixed(2) + " Å", null, "Mean Cα RMSD between pairs of sampled models") +
      kpi("pLDDT vs spread", u.corr_plddt_rmsf != null ? `r = ${u.corr_plddt_rmsf.toFixed(2)}` : "–", null, "Pearson correlation; strongly negative = confidence and spread agree") +
      kpi("Overconfident", u.overconfident.length, u.overconfident.length ? "warn" : "ok", "Residues with pLDDT ≥ 70 but RMSF > 2 Å");
    const padL = 30, padR = 34, padB = 18, w = W - padL - padR, h = H - padB - 8, bw = w / L;
    const rmax = Math.max(2, Math.ceil(u.max_rmsf));
    ctx.font = "11px Inter, sans-serif";
    [[90, 100, "#0053d6"], [70, 90, "#65cbf3"], [50, 70, "#ffdb13"], [0, 50, "#ff7d45"]].forEach(([a, b, col]) => {
      ctx.fillStyle = col + "18"; ctx.fillRect(padL, 8 + h * (1 - b / 100), w, h * (b - a) / 100);
    });
    u.rmsf.forEach((r, i) => {
      ctx.fillStyle = u.overconfident.includes(i + 1) ? "#d93025aa" : "#7b61ff88";
      ctx.fillRect(padL + i * bw + 0.5, 8 + h * (1 - r / rmax), Math.max(1, bw - 1), h * r / rmax);
    });
    ctx.lineWidth = 2;
    for (let i = 1; i < L; i++) {
      ctx.strokeStyle = plddtColor((p[i] + p[i - 1]) / 2);
      ctx.beginPath();
      ctx.moveTo(padL + (i - 0.5) * bw, 8 + h * (1 - p[i - 1] / 100));
      ctx.lineTo(padL + (i + 0.5) * bw, 8 + h * (1 - p[i] / 100));
      ctx.stroke();
    }
    ctx.fillStyle = "#566862";
    [0, 50, 70, 90, 100].forEach((v) => ctx.fillText(v, 4, 8 + h * (1 - v / 100) + 4));
    [0, rmax / 2, rmax].forEach((v) => ctx.fillText(v.toFixed(1), padL + w + 4, 8 + h * (1 - v / rmax) + 4));
    const step = Math.max(10, Math.ceil(L / 10 / 10) * 10);
    for (let i = 0; i < L; i += step) ctx.fillText(i + 1, padL + i * bw, H - 3);
    linkBars($("#uncCanvas"), L, 30, 34, job);
    $("#uncHint").textContent = `Purple bars: RMSF of each residue's Cα across ${u.n_models} models after superposing on model 0 (dropout sampling with fixed seeds). ` +
      (u.overconfident.length ? `Red bars flag overconfident residues (pLDDT ≥ 70 but spread > 2 Å): ${u.overconfident.join(", ")}.` :
        "No residue is both confidently predicted and highly variable.");
  }

  function bindTabs() {
    document.querySelectorAll("#toolTabs button").forEach((b) => b.onclick = () => {
      document.querySelectorAll("#toolTabs button").forEach((x) => x.classList.toggle("on", x === b));
      ["compare", "validate", "uncert"].forEach((t) => ($(`#tab-${t}`).hidden = t !== b.dataset.t));
      window.dispatchEvent(new Event("mf-tab"));
    });
  }

  window.MFAnalysis = {
    render(job, curKey, hooks) {
      if (!this._bound) {
        bindTabs(); this._bound = true;
        const t = new URLSearchParams(location.hash.split("?")[1] || "").get("tab");
        const btn = t && document.querySelector(`#toolTabs button[data-t="${t}"]`);
        if (btn) setTimeout(() => btn.click(), 0);
      }
      const idx = curKey.startsWith("mf") ? +curKey.slice(2) : 0;
      const draw = () => { renderCompare(job, idx, hooks); renderValidation(job, curKey); renderUncertainty(job); };
      draw();
      window.removeEventListener("mf-tab", this._redraw || (() => {}));
      this._redraw = draw;
      window.addEventListener("mf-tab", draw);
    },
    reset() { this._bound = false; },
  };
})();

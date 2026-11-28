/* PepFold static site: an in-browser replacement for the Python server.
   Intercepts every fetch("/api/...") made by app.js / analysis.js / molstar-view.html and answers it locally:
     - models run with ONNX Runtime Web (WebGPU when available, else multi-threaded WebAssembly)
     - one model for every length: ESM-2 650M (int8) language model + the PepFold 650M network (MODEL_KEY)
     - jobs, accounts and sessions live in this browser (IndexedDB); demo accounts get copies of bundled examples
     - AlphaFold DB references are fetched directly (UniProt + EBI allow cross-origin requests)
   Model files are downloaded once from the Hugging Face model repo and kept in the Cache Storage API. */
"use strict";

(() => {
  // ?models=local (or localhost) loads model files from ./models/ instead of the Hugging Face model repo (testing).
  const LOCAL = new URLSearchParams(location.search).get("models") === "local" || ["127.0.0.1", "localhost"].includes(location.hostname);
  // site root and static/ folder, resolved from this script's own URL (works from index.html and from static/*.html)
  const SCRIPT_URL = (document.currentScript && document.currentScript.src) || new URL("static/mf-local.js", location.href).href;
  const STATIC_BASE = new URL("./", SCRIPT_URL).href;
  const SITE_BASE = new URL("../", STATIC_BASE).href;
  const MODEL_BASE = LOCAL ? new URL("models/", SITE_BASE).href
    : "https://huggingface.co/S128hj/minifold-models/resolve/main/";
  const SMALL_RANGE = [30, 80];  // range the network was trained on (shown in the UI); it runs on any length
  const MODEL_KEY = "small650", ESM_VARIANT = "esm2_650m";   // the single model used for every sequence
  const CACHE = "pepfold-models-v2";  // v2: ESM exports work at any length
  const RESTYPES = "ARNDCQEGHILKMFPSTWYV";
  // Our own Mol* viewer iframe hands its requests to the parent page's backend. When the whole site is itself shown
  // inside a frame on another origin (huggingface.co/spaces/... embeds the .static.hf.space page), touching that parent
  // throws a SecurityError, so only a same-origin parent that has a backend counts.
  const parentMF = (() => { try { return window !== window.parent && window.parent.MFLocal ? window.parent.MFLocal : null; } catch (e) { return null; } })();
  const isTop = !parentMF;

  // ------------------------------------------------------------------ IndexedDB (jobs / users / sessions)
  const db = (() => {
    let p;
    const open = () => p || (p = new Promise((res, rej) => {
      const r = indexedDB.open("pepfold", 1);
      r.onupgradeneeded = () => { for (const s of ["jobs", "users", "kv"]) r.result.createObjectStore(s); };
      r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
    }));
    const tx = async (store, mode, fn) => { const d = await open(); return new Promise((res, rej) => {
      const t = d.transaction(store, mode), s = t.objectStore(store), out = fn(s);
      t.oncomplete = () => res(out && "result" in out ? out.result : out); t.onerror = () => rej(t.error); }); };
    return {
      get: (s, k) => tx(s, "readonly", (st) => st.get(k)),
      put: (s, k, v) => tx(s, "readwrite", (st) => st.put(v, k)),
      del: (s, k) => tx(s, "readwrite", (st) => st.delete(k)),
      all: (s) => tx(s, "readonly", (st) => st.getAll()),
    };
  })();

  // ------------------------------------------------------------------ helpers
  const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
  const fail = (status, detail) => json({ detail }, status);
  const text = (t, headers = {}) => new Response(t, { status: 200, headers: { "Content-Type": "text/plain", ...headers } });
  const hex = (n) => [...crypto.getRandomValues(new Uint8Array(n))].map((b) => b.toString(16).padStart(2, "0")).join("");
  const now = () => { const d = new Date(), z = -d.getTimezoneOffset(), s = z >= 0 ? "+" : "-", a = Math.abs(z);
    return d.toISOString().slice(0, 19) + s + String(Math.floor(a / 60)).padStart(2, "0") + String(a % 60).padStart(2, "0"); };
  const r2 = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
  const ME_KEY = "mf_session";
  // Workspaces: everything lives in this browser, so there are no accounts. A workspace is a named folder of jobs
  // (stored in the old "users" table, so jobs from earlier versions keep working). One is always active; a new
  // visitor gets "My workspace" plus an "Examples" workspace filled with the bundled example jobs.
  const DEMO_WS = { "demo-structural": "Demo workspace", "demo-design": "Demo workspace 2" };
  // names used by earlier versions of the site; renamed to the current demo names when seen
  const OLD_DEMO_NAMES = new Set(["Examples", "Design examples", "Emma Collins", "Lucas Meyer"]);
  async function fixDemoName(x) {
    if (x && x.demo && DEMO_WS[x.id] && OLD_DEMO_NAMES.has(x.name)) { x.name = DEMO_WS[x.id]; await db.put("users", x.id, x); }
    return x;
  }
  let wsInit = null;
  async function currentUser() {
    let id = localStorage.getItem(ME_KEY), u = id ? await db.get("users", id) : null;
    if (u && u.workspace && !u.deleted) return fixDemoName(u);
    // first request of this page (several can arrive together): set up the workspaces exactly once
    if (!wsInit) wsInit = (async () => {
      let all = (await db.all("users")).filter((x) => !x.deleted);
      if (all.length && all.some((x) => !x.workspace) && !all.some((x) => !x.demo)) {  // only demo accounts were used: add one of their own
        const mine = { id: hex(8), name: "My workspace", email: "", created: now(), workspace: true };
        await db.put("users", mine.id, mine); all.push(mine);
      }
      for (const x of all) if (!x.workspace) {  // accounts from the sign-in era become workspaces with the same jobs
        x.workspace = true;
        x.name = x.demo ? (DEMO_WS[x.id] || x.name) : `${x.name || "My"}'s workspace`.replace("My's", "My");
        delete x.salt; delete x.pw_hash; x.email = "";
        await db.put("users", x.id, x);
      }
      let w = all.find((x) => x.id === localStorage.getItem(ME_KEY)) || all.find((x) => !x.demo) || all[0];
      if (!w) {
        w = { id: hex(8), name: "My workspace", email: "", created: now(), workspace: true };
        await db.put("users", w.id, w);
        await ensureDemo("demo-structural", DEMO_WS["demo-structural"]).catch(() => {});  // wait, so the first workspace list includes it
      }
      localStorage.setItem(ME_KEY, w.id);
      return w;
    })().finally(() => { wsInit = null; });
    return wsInit;
  }
  const pub = (u) => ({ id: u.id, email: "", name: u.name, demo: !!u.demo, workspace: true });
  async function workspaces() {
    // the demo workspace is filled from an 11 MB bundle; if a first visit left before that finished, finish it now
    const d = await db.get("users", "demo-structural");
    if (!d || (!d.deleted && !d.complete)) await ensureDemo("demo-structural", DEMO_WS["demo-structural"]).catch(() => {});
    const users = (await db.all("users")).filter((x) => !x.deleted), jobs = await db.all("jobs");
    for (const w of users) await fixDemoName(w);
    return users.map((w) => ({ id: w.id, name: w.name, examples: !!w.demo, jobs: jobs.filter((j) => j.owner === w.id).length, created: w.created }))
      .sort((a, b) => (a.examples - b.examples) || (a.created || "").localeCompare(b.created || ""));
  }

  async function sha256(s) { const b = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s)); return [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, "0")).join(""); }
  async function pbkdf2(pw, salt) {
    const k = await crypto.subtle.importKey("raw", new TextEncoder().encode(pw), "PBKDF2", false, ["deriveBits"]);
    const bits = await crypto.subtle.deriveBits({ name: "PBKDF2", hash: "SHA-256", salt: new TextEncoder().encode(salt), iterations: 200000 }, k, 256);
    return [...new Uint8Array(bits)].map((x) => x.toString(16).padStart(2, "0")).join("");
  }

  // ------------------------------------------------------------------ bundled examples / demo accounts
  let bundle = null;
  async function examplesBundle() {
    if (!bundle) bundle = await (await window.__mfOrigFetch(new URL("data/examples.json", STATIC_BASE).href)).json();
    return bundle;
  }
  async function ensureDemo(kind, rename) {
    const b = await examplesBundle(), spec = b.demos[kind];
    if (!spec) return null;
    let u = await db.get("users", kind);
    if (!u) { u = { id: kind, email: "", name: rename || DEMO_WS[kind] || spec.name, demo: true, workspace: true, created: now() }; await db.put("users", kind, u); }
    if (u.deleted) return null;  // the user removed the examples workspace: do not bring it back
    const mine = (await db.all("jobs")).filter((j) => j.owner === kind);
    const have = new Set(mine.map((j) => j.demo_src));
    let k = 0;
    for (const src of spec.jobs) {
      k++;
      if (have.has(src.demo_src)) continue;
      const j = JSON.parse(JSON.stringify(b.jobs[src.job]));
      Object.assign(j, { id: hex(6), name: src.title, owner: kind, owner_name: spec.name, visibility: src.visibility || "private",
        demo_src: src.demo_src, created: new Date(Date.now() - 3600e3 * k).toISOString().slice(0, 19) + "+0000" });
      await db.put("jobs", j.id, j);
    }
    if (!u.complete) { u.complete = true; await db.put("users", u.id, u); }
    return u;
  }

  // ------------------------------------------------------------------ model loading (cached)
  let ortReady = null;
  function loadOrt() {
    if (ortReady) return ortReady;
    ortReady = (async () => {
      if (!window.ort) await new Promise((res, rej) => {
        const s = document.createElement("script");
        s.src = new URL("vendor/ort/ort.all.min.js", STATIC_BASE).href;
        s.onload = res; s.onerror = () => rej(new Error("could not load ONNX Runtime"));
        document.head.appendChild(s);
      });
      ort.env.wasm.wasmPaths = new URL("vendor/ort/", STATIC_BASE).href;
      ort.env.wasm.numThreads = Math.min(8, navigator.hardwareConcurrency || 4);
      // the 30 MB WebAssembly engine goes through the same cached, progress-reporting download as the models
      const wasmUrl = new URL("vendor/ort/ort-wasm-simd-threaded.jsep.wasm", STATIC_BASE).href;
      ort.env.wasm.wasmBinary = await (await fetchUrl(wasmUrl, "engine")).arrayBuffer();
      return ort;
    })();
    return ortReady;
  }
  let meta = null;
  // meta.json is tiny: always fetch the current one (so model updates reach returning visitors), cache as fallback.
  async function getMeta() {
    if (meta) return meta;
    const url = MODEL_BASE + "meta.json";
    try {
      const r = await window.__mfOrigFetch(url, { cache: "no-cache" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      meta = await r.clone().json();
      (await caches.open(CACHE)).put(url, r).catch(() => {});
    } catch (e) {
      meta = await (await fetchModelFile("meta.json")).json();
    }
    return meta;
  }

  // progress.set(msg) keeps the old one-line status; progress.file(...) reports per-file download detail for the
  // download page (static/download.html), which also reads progress.state when it opens mid-download.
  const progress = {
    msg: "", state: { files: {}, phase: "" },
    set(m) { this.msg = m; this.state.phase = m; window.dispatchEvent(new CustomEvent("mf-progress", { detail: m })); },
    file(key, got, total, status) {
      this.state.files[key] = { got, total, status };
      window.dispatchEvent(new CustomEvent("mf-download", { detail: { key, got, total, status } }));
    },
  };
  async function fetchModelFile(name, label, key) { return fetchUrl(MODEL_BASE + name, key || name, label); }
  async function fetchUrl(url, key, label) {
    const cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) { progress.file(key, 1, 1, "cached"); return hit; }
    const r = await window.__mfOrigFetch(url);
    if (!r.ok) throw new Error(`download failed: ${url.split("/").pop()} (HTTP ${r.status})`);
    const total = +r.headers.get("content-length") || 0;
    const reader = r.body.getReader(), parts = [];
    let got = 0, last = 0;
    progress.file(key, 0, total, "downloading");
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      if (Date.now() - last > 150) {
        last = Date.now(); progress.file(key, got, total, "downloading");
        if (label && total) progress.set(`Downloading ${label}: ${Math.round(100 * got / total)}% of ${Math.round(total / 1e6)} MB (one time, then cached)`);
      }
    }
    progress.file(key, got, total || got, "done");
    const blob = new Blob(parts);
    // Keep it for next time if the browser allows the space; otherwise just use it for this session.
    try {
      if (navigator.storage && navigator.storage.persist) await navigator.storage.persist().catch(() => {});
      await cache.put(url, new Response(blob, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (e) {
      console.warn(`not cached (${e.name}): ${url} will be downloaded again next visit`);
      progress.set("Browser storage is full or limited: the model works now but will be downloaded again next visit");
    }
    return new Response(blob);
  }
  // ONNX Runtime Web allows ONE create/run at a time per engine instance ("Session already started" otherwise).
  // Background warm-up, a running job and a share-link rebuild can overlap, so every call goes through this queue.
  let ortQueue = Promise.resolve();
  const serial = (fn) => { const p = ortQueue.then(fn, fn); ortQueue = p.catch(() => {}); return p; };
  const sessions = {};
  const loading = {};  // name -> Promise, so concurrent callers (warm-up + a job) share one load
  async function session(name, label) {
    if (sessions[name]) return sessions[name];
    if (loading[name]) return loading[name];
    return (loading[name] = makeSession(name, label));
  }
  // WebGPU is used for the PepFold networks when the device has it (3-4x faster on tested hardware, same output to
  // 0.0002 Å); ESM-2 stays on multi-threaded WebAssembly, where its int8 weights are both faster and exact.
  let gpuOk = null;
  async function hasGpu() {
    if (gpuOk !== null) return gpuOk;
    try { gpuOk = !!(navigator.gpu && (await navigator.gpu.requestAdapter())); } catch (e) { gpuOk = false; }
    return gpuOk;
  }
  async function makeSession(name, label) {
    const o = await loadOrt();
    const buf = await (await fetchModelFile(name, label)).arrayBuffer();
    progress.set(`Loading ${label || name}…`);
    progress.file(name, buf.byteLength, buf.byteLength, "loading");
    let s = null;
    if (!name.startsWith("esm2") && (await hasGpu())) {
      try { s = await serial(() => o.InferenceSession.create(buf, { executionProviders: ["webgpu"] })); } catch (e) { s = null; }
    }
    if (!s) s = await serial(() => o.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" }));
    sessions[name] = s;
    progress.file(name, buf.byteLength, buf.byteLength, "ready");
    return s;
  }
  /** Load the models into memory in the background if they are already in this browser (never starts a download). */
  let warming = null;
  function warm() {
    if (warming) return warming;
    warming = (async () => {
      try {
        const items = await plan();
        if (items.some((it) => !it.cached)) { warming = null; return false; }
        await preload();
        return true;
      } catch (e) { warming = null; return false; }
    })();
    return warming;
  }

  // ------------------------------------------------------------------ inference
  async function esmFeatures(seq, variant) {
    const m = await getMeta();
    const e = m.esm, tok = e.tok_to_idx;
    const file = e[variant].file;
    const s = await session(file, variant === "esm2_650m" ? "ESM-2 650M language model" : "ESM-2 150M language model");
    progress.set(`Computing ${variant === "esm2_650m" ? "ESM-2 650M" : "ESM-2 150M"} language-model features…`);
    const ids = [e.cls, ...[...seq].map((c) => tok[c] ?? tok["X"] ?? tok["<unk>"]), e.eos];
    const t = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
    const out = await serial(() => s.run({ tokens: t }));
    return { single: out.single, pair: out.pair };
  }

  function aatype(seq) { return BigInt64Array.from([...seq].map((c) => { const i = RESTYPES.indexOf(c); return BigInt(i < 0 ? 20 : i); })); }

  async function fold(seq, key, feats, nRecycle, seed) {
    const m = await getMeta(), cfg = m.models[key].config, L = seq.length;
    const name = seed == null ? `minifold_${key}.onnx` : `minifold_${key}_mc.onnx`;
    const s = await session(name, "PepFold");
    let pm = new Float32Array(L * cfg.c_m), pz = new Float32Array(L * L * cfg.c_z), pc = new Float32Array(L * 3), hp = 0;
    let o;
    for (let r = 0; r <= nRecycle; r++) {
      const feed = {
        aatype: new ort.Tensor("int64", aatype(seq), [L]),
        plm_single: feats.single, plm_pair: feats.pair,
        prev_m: new ort.Tensor("float32", pm, [L, cfg.c_m]), prev_z: new ort.Tensor("float32", pz, [L, L, cfg.c_z]),
        prev_cb: new ort.Tensor("float32", pc, [L, 3]), has_prev: new ort.Tensor("float32", new Float32Array([hp]), []),
      };
      if (seed != null) feed.seed = new ort.Tensor("float32", new Float32Array([seed * 7 + r]), []);
      o = await serial(() => s.run(feed));
      pm = await o.m0.getData(); pz = await o.z.getData(); pc = await o.cb.getData(); hp = 1;
    }
    const arr = async (t) => { const d = await t.getData(); const out = []; for (let i = 0; i < L; i++) out.push([d[3 * i], d[3 * i + 1], d[3 * i + 2]]); return out; };
    return { atoms: { N: await arr(o.n), CA: await arr(o.ca), C: await arr(o.c), CB: await arr(o.cb) },
      plddt: Array.from(await o.plddt.getData()), dist: await o.dist.getData() };
  }

  /** Ensemble-derived PAE and pTM, ranking: same maths as web/server.py minifold_models. */
  function rankModels(outs, L) {
    // per sample: local coordinates of every residue j in every frame i (frame from N, CA, C)
    const frames = outs.map((o) => o.atoms.CA.map((ca, i) => {
      const n = o.atoms.N[i], c = o.atoms.C[i];
      const v1 = [c[0] - ca[0], c[1] - ca[1], c[2] - ca[2]], v2 = [n[0] - ca[0], n[1] - ca[1], n[2] - ca[2]];
      const nv1 = Math.hypot(...v1), e1 = v1.map((x) => x / nv1);
      const d = e1[0] * v2[0] + e1[1] * v2[1] + e1[2] * v2[2];
      const u2 = v2.map((x, k) => x - e1[k] * d), nu = Math.hypot(...u2), e2 = u2.map((x) => x / nu);
      const e3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      return { o: ca, e: [e1, e2, e3] };
    }));
    const S = outs.length;
    const spread = new Float32Array(L * L);
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
      const loc = [];
      for (let s = 0; s < S; s++) {
        const f = frames[s][i], x = outs[s].atoms.CA[j], d = [x[0] - f.o[0], x[1] - f.o[1], x[2] - f.o[2]];
        loc.push(f.e.map((e) => e[0] * d[0] + e[1] * d[1] + e[2] * d[2]));
      }
      const mu = [0, 1, 2].map((k) => loc.reduce((a, v) => a + v[k], 0) / S);
      spread[i * L + j] = Math.sqrt(loc.reduce((a, v) => a + (v[0] - mu[0]) ** 2 + (v[1] - mu[1]) ** 2 + (v[2] - mu[2]) ** 2, 0) / S + 1e-6);
    }
    const d0 = 1.24 * Math.cbrt(Math.max(L - 15, 19)) - 1.8;
    const models = outs.map((o) => {
      const pae = []; let ptm = 0;
      for (let i = 0; i < L; i++) {
        const row = []; let acc = 0;
        for (let j = 0; j < L; j++) {
          const err = (100 - o.plddt[j]) / 10, v = Math.min(Math.sqrt(spread[i * L + j] ** 2 + err * err), 31.75);
          row.push(r2(v, 1)); acc += 1 / (1 + (v / d0) ** 2);
        }
        pae.push(row); ptm = Math.max(ptm, acc / L);
      }
      const mean = o.plddt.reduce((a, b) => a + b, 0) / L;
      return { ...o, pae, ptm, mean, ranking_score: 0.8 * ptm + 0.2 * mean / 100 };
    });
    const order = models.map((_, i) => i).sort((a, b) => models[b].ranking_score - models[a].ranking_score);
    return { ranked: order.map((i) => models[i]), order };
  }

  // ------------------------------------------------------------------ AlphaFold DB reference (exact sequence)
  async function md5(s) {  // RFC 1321, compact implementation (crypto.subtle has no MD5)
    const k = [], r = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    for (let i = 0; i < 64; i++) k[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 2 ** 32) >>> 0;
    const bytes = new TextEncoder().encode(s), n = ((bytes.length + 8) >> 6) + 1, w = new Uint32Array(n * 16);
    bytes.forEach((b, i) => (w[i >> 2] |= b << ((i % 4) * 8)));
    w[bytes.length >> 2] |= 0x80 << ((bytes.length % 4) * 8);
    w[n * 16 - 2] = bytes.length * 8;
    let [a0, b0, c0, d0] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    for (let blk = 0; blk < n; blk++) {
      let [a, b, c, d] = [a0, b0, c0, d0];
      for (let i = 0; i < 64; i++) {
        let f, g;
        if (i < 16) { f = (b & c) | (~b & d); g = i; } else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
        else if (i < 48) { f = b ^ c ^ d; g = (3 * i + 5) % 16; } else { f = c ^ (b | ~d); g = (7 * i) % 16; }
        const tmp = d; d = c; c = b;
        const x = (a + f + k[i] + w[blk * 16 + g]) >>> 0, sh = r[(i >> 4) * 4 + (i % 4)];
        b = (b + ((x << sh) | (x >>> (32 - sh)))) >>> 0; a = tmp;
      }
      a0 = (a0 + a) >>> 0; b0 = (b0 + b) >>> 0; c0 = (c0 + c) >>> 0; d0 = (d0 + d) >>> 0;
    }
    return [a0, b0, c0, d0].map((v) => [0, 1, 2, 3].map((i) => ((v >>> (8 * i)) & 255).toString(16).padStart(2, "0")).join("")).join("");
  }
  async function alphafoldDb(seq) {
    const F = window.__mfOrigFetch;
    const h = (await md5(seq)).toUpperCase();
    const r = await F(`https://rest.uniprot.org/uniparc/search?query=checksum:${h}&fields=upi,accession&format=json`);
    if (!r.ok) throw new Error(`UniProt HTTP ${r.status}`);
    const accs = []; for (const x of (await r.json()).results || []) accs.push(...(x.uniProtKBAccessions || []));
    for (const acc of accs.slice(0, 10)) {
      const p = await F(`https://alphafold.ebi.ac.uk/api/prediction/${acc}`);
      if (!p.ok) continue;
      for (const e of await p.json()) {
        if (e.sequence !== seq) continue;
        // structure and PAE in parallel (each is a separate ~2-4 s round trip to EBI)
        const paeP = e.paeDocUrl ? F(e.paeDocUrl).then((r) => r.json()).then((doc) => { doc = Array.isArray(doc) ? doc[0] : doc; return doc.predicted_aligned_error || null; }).catch(() => null) : Promise.resolve(null);
        const [pdb, pae] = await Promise.all([F(e.pdbUrl).then((r) => r.text()), paeP]);
        return { pae, global_plddt: e.globalMetricValue, model_date: (e.modelCreatedDate || "").slice(0, 10), source: "alphafold_db",
          label: "AlphaFold DB", pdb, entry_id: e.entryId, url: `https://alphafold.ebi.ac.uk/entry/${acc}`,
          note: `${e.entryId} · ${e.toolUsed || "AlphaFold"} · ${e.organismScientificName || ""} ${e.gene || ""}`.trim() };
      }
    }
    return null;
  }
  /** ESMFold (ESM Atlas public API). A text/plain POST is a CORS "simple request" (no preflight), which the API
      allows from any origin. Up to 400 aa; the endpoint is often overloaded, so retry. */
  async function esmfold(seq) {
    if (seq.length > 400) return null;
    let last = "";
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        const r = await window.__mfOrigFetch("https://api.esmatlas.com/foldSequence/v1/pdb/",
          { method: "POST", body: seq, headers: { "Content-Type": "text/plain;charset=UTF-8" } });
        if (r.ok) { const t = await r.text(); if (t.includes("ATOM")) return { source: "esmfold", label: "ESMFold", pdb: t,
          url: "https://esmatlas.com/resources?action=fold", note: "ESMFold v1 via the ESM Metagenomic Atlas public API" }; }
        last = `HTTP ${r.status}`;
      } catch (e) { last = e.message; }
      await new Promise((res) => setTimeout(res, 5000 * (attempt + 1)));
    }
    throw new Error(`ESMFold API unavailable (${last})`);
  }
  function finalizeRef(ref, L) {
    const { ca, b } = MFCore.parseCA(ref.pdb);
    if (ca.length !== L) return null;
    let bb = b;
    if (Math.max(...b) <= 1.0) {
      bb = b.map((x) => x * 100);
      ref.pdb = ref.pdb.split("\n").map((l) => (l.startsWith("ATOM") || l.startsWith("HETATM")) && l.length >= 66
        ? l.slice(0, 60) + (parseFloat(l.slice(60, 66)) * 100).toFixed(2).padStart(6) + l.slice(66) : l).join("\n");
    }
    ref.plddt = bb.map((x) => r2(x, 2)); ref.mean_plddt = r2(bb.reduce((a, v) => a + v, 0) / bb.length, 2);
    return { ref, ca };
  }

  // ------------------------------------------------------------------ job runner
  const running = new Set();
  const live = {};  // job id -> in-memory job while it runs
  async function save(job) { await db.put("jobs", job.id, job); }
  async function runJob(job) {
    if (running.has(job.id)) return;
    running.add(job.id);
    const t0 = performance.now();
    // Speed: while it runs the job lives in memory (status polls read it there, not from IndexedDB, which can
    // take ~1.5 s per read for a large job); only the start and the final result are written to disk.
    live[job.id] = job;
    const stage = async (s) => { job.stage = s; };
    try {
      job.status = "running"; await stage("Looking up AlphaFold DB");
      const seq = job.sequence, L = seq.length;
      let refCa = null;
      const tried = [];
      // Speed: the reference lookup (network) and PepFold (this computer) run at the same time.
      const lookup = (async () => {
        for (const [name, fn] of [["AlphaFold DB", alphafoldDb], ["ESMFold", esmfold]]) {
          try {
            const r = await fn(seq);
            const f = r && finalizeRef(r, L);
            if (f) {
              const [pdb, ss] = MFCore.ssAnnotate(f.ref.pdb);
              Object.assign(f.ref, { pdb, ss });
              job.reference = f.ref; job.reference_label = f.ref.label; job.reference_status = "found";
              job.primary_source = f.ref.source; job.primary_plddt = f.ref.mean_plddt; refCa = f.ca;
              return;
            }
            tried.push(name === "AlphaFold DB" ? "AlphaFold DB: no exact-sequence entry" : `ESMFold: unavailable${L > 400 ? " (max 400 aa)" : ""}`);
          } catch (e) { tried.push(`${name}: ${e.message}`); }
        }
        job.reference_status = tried.join("; ") || "no reference found";
      })();
      let mf = null;
      if (job.run_minifold !== false) {
        const small = L >= SMALL_RANGE[0] && L <= SMALL_RANGE[1];
        const key = MODEL_KEY, variant = ESM_VARIANT;
        const m = await getMeta();
        await stage("Looking up AlphaFold DB / ESMFold · computing ESM-2 language-model features");
        const feats = await esmFeatures(seq, variant);
        const n = Math.max(1, Math.min(5, job.n_models || 5)), outs = [];
        for (let k = 0; k < n; k++) {
          await stage(`Running PepFold (model ${k + 1} of ${n})`);
          progress.set(`Running PepFold model ${k + 1} of ${n}…`);
          outs.push(await fold(seq, key, feats, job.recycles ?? 3, k === 0 ? null : 1000 + k));
        }
        mf = { outs, key, small, m };
      }
      await lookup;
      if (!mf && !refCa) {  // no reference and PepFold was switched off: run it anyway, there is nothing else to show
        const m = await getMeta(), feats = await esmFeatures(seq, ESM_VARIANT);
        mf = { outs: [await fold(seq, MODEL_KEY, feats, job.recycles ?? 3, null)], key: MODEL_KEY, small: true, m };
      }
      if (mf) {
        const { outs, key, small, m } = mf;
        await stage("Ranking models");
        const { ranked, order } = rankModels(outs, L);
        const top = ranked[0];
        const pdbOf = (o) => MFCore.ssAnnotate(MFCore.toPdb(seq, o.atoms, o.plddt))[0];
        const dist = []; for (let i = 0; i < L; i++) dist.push(Array.from(top.dist.slice(i * L, (i + 1) * L), (v) => r2(v, 1)));
        const mi = m.models[key];
        Object.assign(job, {
          pdb: pdbOf(top), plddt: top.plddt.map((x) => r2(x, 2)), mean_plddt: r2(top.mean, 2), ptm: r2(top.ptm, 3), pae: top.pae,
          distance_map: dist,
          models: ranked.map((o, r) => ({ rank: r, sample: order[r], pdb: pdbOf(o), plddt: o.plddt.map((x) => r2(x, 2)),
            mean_plddt: r2(o.mean, 2), ptm: r2(o.ptm, 3), ranking_score: r2(o.ranking_score, 3), pae: o.pae })),
          msa_depth: 1, msa_note: "single sequence (ESM-2 features)",
          model: { kind: small ? "small" : "main", checkpoint: mi.checkpoint, step: mi.step, val_lddt_ca: mi.val_lddt_ca },
          runtime_s: r2((performance.now() - t0) / 1000, 2),
        });
        if (refCa) {
          job.comparison = { tm_score: r2(MFCore.tmSuperpose(top.atoms.CA, refCa).tm, 3), rmsd_ca: r2(MFCore.kabschRmsd(top.atoms.CA, refCa), 2),
            lddt_ca: r2(MFCore.lddtCa(top.atoms.CA, refCa), 3) };
          job.models.forEach((mm, r) => (mm.tm_vs_ref = r2(MFCore.tmSuperpose(ranked[r].atoms.CA, refCa).tm, 3)));
        } else { job.primary_source = "minifold"; job.primary_plddt = job.mean_plddt; }
      }
      await stage("Analysing (comparison, validation, uncertainty)");
      const a = { validation: {} };
      if (job.reference) a.validation.ref = MFCore.validation(job.reference.pdb, job.reference.ss);
      (job.models || []).forEach((mm, i) => (a.validation[`mf${i}`] = MFCore.validation(mm.pdb, MFCore.ssAnnotate(mm.pdb)[1])));
      if (job.models && job.reference) a.comparison = job.models.map((mm) => MFCore.comparison(mm.pdb, job.reference.pdb));
      if (job.models && job.models.length >= 2) a.uncertainty = MFCore.uncertainty(job.models.map((mm) => mm.pdb), job.models[0].plddt);
      job.analysis = a;
      job.status = "succeeded"; job.stage = "Done";
      progress.set("");
    } catch (e) {
      console.error(e);
      job.status = "failed"; job.error = e.message || String(e); progress.set("");
    }
    await save(job);
    running.delete(job.id);
    delete live[job.id];
  }

  // ------------------------------------------------------------------ API router
  // ------------------------------------------------------------------ shareable links
  // A share link carries the whole result in the URL fragment (#/share/<data>), which browsers never send to a
  // server: sequence, name, every PepFold model (N/CA/C at 0.01 Å, pLDDT at 0.01) and the reference source. The
  // receiver rebuilds the job locally (reference re-fetched from AlphaFold DB / ESMFold, analysis recomputed) without
  // downloading any model. Format v1: deflate-raw( JSON header \n binary models ), base64url.
  const b64u = {
    enc: (u8) => { let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000)); return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, ""); },
    dec: (s) => { s = s.replace(/-/g, "+").replace(/_/g, "/"); while (s.length % 4) s += "="; const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; },
  };
  async function deflate(u8, inflate) {
    const cs = inflate ? new DecompressionStream("deflate-raw") : new CompressionStream("deflate-raw");
    return new Uint8Array(await new Response(new Blob([u8]).stream().pipeThrough(cs)).arrayBuffer());
  }
  function backbone(pdb) {  // [L][3][3] N, CA, C
    const res = new Map();
    for (const l of pdb.split("\n")) {
      if (!l.startsWith("ATOM")) continue;
      const nm = l.slice(12, 16).trim(), k = parseInt(l.slice(22, 26));
      if (!["N", "CA", "C"].includes(nm)) continue;
      if (!res.has(k)) res.set(k, {});
      res.get(k)[nm] = [parseFloat(l.slice(30, 38)), parseFloat(l.slice(38, 46)), parseFloat(l.slice(46, 54))];
    }
    return [...res.keys()].sort((a, b) => a - b).map((k) => [res.get(k).N, res.get(k).CA, res.get(k).C]);
  }
  async function encodeShare(job) {
    const models = job.models || [], L = job.length;
    const head = { v: 1, n: job.name, s: job.sequence, r: job.recycles ?? 3, ref: job.reference ? job.reference.source : null,
      m: models.map((m) => ({ p: m.ptm, rs: m.ranking_score, s: m.sample })), c: job.created };
    const parts = [];
    for (const m of models) {
      const bb = backbone(m.pdb), q = new Int32Array(L * 9);
      bb.forEach((r, i) => r.forEach((x, a) => x.forEach((v, k) => (q[i * 9 + a * 3 + k] = Math.round(v * 100)))));
      const d = new Int16Array(L * 9 - 3), first = new Int32Array(3);
      for (let k = 0; k < 3; k++) first[k] = q[k];
      let ok = true;
      for (let t = 3; t < L * 9; t++) { const v = q[t] - q[t - 3]; if (v > 32767 || v < -32768) ok = false; d[t - 3] = v; }
      if (!ok) throw new Error("structure too spread out to encode");
      const pl = Uint16Array.from(m.plddt, (v) => Math.round(v * 100));
      parts.push(new Uint8Array(first.buffer), new Uint8Array(d.buffer), new Uint8Array(pl.buffer));
    }
    const hb = new TextEncoder().encode(JSON.stringify(head) + "\n");
    const total = hb.length + parts.reduce((a, p) => a + p.length, 0), all = new Uint8Array(total);
    let o = 0; all.set(hb, o); o += hb.length; for (const p of parts) { all.set(p, o); o += p.length; }
    return b64u.enc(await deflate(all));
  }
  async function decodeShare(str) {
    const raw = await deflate(b64u.dec(str), true);
    const nl = raw.indexOf(10), head = JSON.parse(new TextDecoder().decode(raw.subarray(0, nl)));
    if (head.v !== 1) throw new Error("unsupported share link version");
    const L = head.s.length, per = 12 + (L * 9 - 3) * 2 + L * 2;
    const buf = raw.slice(nl + 1).buffer, models = [];
    for (let k = 0; k < head.m.length; k++) {
      // copy each block so the typed-array views are aligned (blocks follow a text header of arbitrary length)
      const off = k * per, seg = (o, n) => buf.slice(off + o, off + o + n);
      const first = new Int32Array(seg(0, 12)), d = new Int16Array(seg(12, (L * 9 - 3) * 2));
      const pl = new Uint16Array(seg(12 + (L * 9 - 3) * 2, L * 2));
      const q = new Int32Array(L * 9); q.set(first);
      for (let t = 3; t < L * 9; t++) q[t] = q[t - 3] + d[t - 3];
      const at = (a) => Array.from({ length: L }, (_, i) => [0, 1, 2].map((c) => q[i * 9 + a * 3 + c] / 100));
      const N = at(0), CA = at(1), C = at(2);
      const CB = CA.map((ca, i) => {  // ideal virtual C-beta, as in minifold/rigid.py
        const b = [0, 1, 2].map((c) => ca[c] - N[i][c]), cc = [0, 1, 2].map((c) => C[i][c] - ca[c]);
        const a = [b[1] * cc[2] - b[2] * cc[1], b[2] * cc[0] - b[0] * cc[2], b[0] * cc[1] - b[1] * cc[0]];
        return [0, 1, 2].map((c) => -0.58273431 * a[c] + 0.56802827 * b[c] - 0.54067466 * cc[c] + ca[c]);
      });
      models.push({ atoms: { N, CA, C, CB }, plddt: Array.from(pl, (v) => v / 100), meta: head.m[k] });
    }
    return { head, models };
  }
  /** Rebuild a shared result as a read-only job (kept in memory only; nothing is saved or downloaded). */
  async function openShare(str) {
    const { head, models } = await decodeShare(str);
    const seq = head.s, L = seq.length, id = "s" + (await sha256(str)).slice(0, 11);
    if (live[id] && live[id].status === "succeeded") return id;
    const job = { id, name: head.n, sequence: seq, length: L, recycles: head.r, n_models: models.length, run_minifold: models.length > 0,
      status: "running", stage: "Rebuilding the shared result", created: head.c, owner: null, owner_name: "shared link", shared: true };
    live[id] = job;
    (async () => {
      try {
        let refCa = null;
        const fns = head.ref === "alphafold_db" ? [alphafoldDb, esmfold] : head.ref === "esmfold" ? [esmfold] : [];
        for (const fn of fns) {
          job.stage = fn === alphafoldDb ? "Fetching the AlphaFold DB reference" : "Fetching the ESMFold reference";
          try {
            const r = await fn(seq), f = r && finalizeRef(r, L);
            if (f) { const [pdb, ss] = MFCore.ssAnnotate(f.ref.pdb); Object.assign(f.ref, { pdb, ss });
              job.reference = f.ref; job.reference_label = f.ref.label; job.reference_status = "found"; job.primary_source = f.ref.source;
              job.primary_plddt = f.ref.mean_plddt; refCa = f.ca; break; }
          } catch (e) { /* try the next source */ }
        }
        if (!refCa) job.reference_status = head.ref ? "reference could not be fetched right now" : "no reference";
        if (models.length) {
          const pdbOf = (o) => MFCore.ssAnnotate(MFCore.toPdb(seq, o.atoms, o.plddt))[0];
          const mean = (p) => p.reduce((a, b) => a + b, 0) / p.length;
          // PAE estimate rebuilt from the shared models, exactly as at prediction time
          const { ranked, order } = rankModels(models.map((m) => ({ atoms: m.atoms, plddt: m.plddt })), L);
          const paeOf = (k) => ranked[order.indexOf(k)].pae;  // models are shared already in rank order
          job.models = models.map((m, k) => ({ rank: k, sample: m.meta.s, pdb: pdbOf(m), plddt: m.plddt, mean_plddt: r2(mean(m.plddt), 2),
            ptm: m.meta.p, ranking_score: m.meta.rs, pae: paeOf(k) }));
          const top = job.models[0];
          Object.assign(job, { pdb: top.pdb, plddt: top.plddt, mean_plddt: top.mean_plddt, ptm: top.ptm, pae: top.pae,
            msa_depth: 1, msa_note: "single sequence (ESM-2 features)", runtime_s: null,
            model: { kind: "small", checkpoint: "runs/small650/best.pt", step: 12000 } });
          if (refCa) {
            job.comparison = { tm_score: r2(MFCore.tmSuperpose(models[0].atoms.CA, refCa).tm, 3), rmsd_ca: r2(MFCore.kabschRmsd(models[0].atoms.CA, refCa), 2),
              lddt_ca: r2(MFCore.lddtCa(models[0].atoms.CA, refCa), 3) };
            job.models.forEach((mm, k) => (mm.tm_vs_ref = r2(MFCore.tmSuperpose(models[k].atoms.CA, refCa).tm, 3)));
          } else { job.primary_source = "minifold"; job.primary_plddt = job.mean_plddt; }
        }
        job.stage = "Analysing";
        const a = { validation: {} };
        if (job.reference) a.validation.ref = MFCore.validation(job.reference.pdb, job.reference.ss);
        (job.models || []).forEach((mm, i) => (a.validation[`mf${i}`] = MFCore.validation(mm.pdb, MFCore.ssAnnotate(mm.pdb)[1])));
        if (job.models && job.reference) a.comparison = job.models.map((mm) => MFCore.comparison(mm.pdb, job.reference.pdb));
        if (job.models && job.models.length >= 2) a.uncertainty = MFCore.uncertainty(job.models.map((mm) => mm.pdb), job.models[0].plddt);
        job.analysis = a; job.status = "succeeded"; job.stage = "Done";
      } catch (e) { console.error(e); job.status = "failed"; job.error = `This share link could not be opened (${e.message}).`; }
    })();
    return id;
  }

  const summary = (j) => Object.fromEntries(["id", "name", "status", "created", "length", "use_msa", "mean_plddt", "error", "runtime_s",
    "reference_label", "primary_source", "primary_plddt", "run_minifold", "visibility", "owner_name"].map((k) => [k, j[k] ?? null]));
  const canView = (j, u) => j.shared || j.visibility === "public" || (u && j.owner === u.id);

  async function route(method, path, query, body) {
    const u = await currentUser();
    let m;
    if (path === "/api/auth/me") return u ? json(pub(u)) : fail(401, "not signed in");
    // ---- workspaces (no accounts: the active workspace is the current "user")
    if (path === "/api/workspaces" && method === "GET") return json({ active: u.id, items: await workspaces() });
    if (path === "/api/workspaces" && method === "POST") {
      const name = String(body.name || "").trim().slice(0, 40) || "Untitled workspace";
      const w = { id: hex(8), name, email: "", created: now(), workspace: true };
      await db.put("users", w.id, w); localStorage.setItem(ME_KEY, w.id); return json(pub(w));
    }
    if ((m = path.match(/^\/api\/workspaces\/([\w-]+)(\/[a-z]+)?$/))) {
      const w = await db.get("users", m[1]);
      if (!w || w.deleted) return fail(404, "workspace not found");
      if (m[2] === "/select") { localStorage.setItem(ME_KEY, w.id); return json(pub(w)); }
      if (m[2] === "/rename" || method === "PATCH") {
        w.name = String(body.name || "").trim().slice(0, 40) || w.name; await db.put("users", w.id, w); return json(pub(w));
      }
      if (method === "DELETE") {
        const all = (await db.all("users")).filter((x) => !x.deleted);
        if (all.length <= 1) return fail(400, "You need at least one workspace.");
        for (const j of (await db.all("jobs")).filter((x) => x.owner === w.id)) await db.del("jobs", j.id);
        if (w.demo) { w.deleted = true; await db.put("users", w.id, w); } else await db.del("users", w.id);  // examples stay gone
        if (localStorage.getItem(ME_KEY) === w.id) localStorage.removeItem(ME_KEY);
        return json({ deleted: w.id });
      }
    }
    if ((m = path.match(/^\/api\/jobs\/([a-z0-9]{12})\/move$/)) && method === "POST") {
      const job = await db.get("jobs", m[1]), w = await db.get("users", String(body.workspace || ""));
      if (!job || job.owner !== u.id || !w || w.deleted) return fail(404, "job or workspace not found");
      job.owner = w.id; job.owner_name = w.name; await db.put("jobs", job.id, job); return json({ id: job.id, workspace: w.id });
    }
    if (path === "/api/auth/logout") { localStorage.removeItem(ME_KEY); return json({ ok: true }); }
    if (path === "/api/auth/demos") {
      const b = await examplesBundle();
      return json(Object.entries(b.demos).map(([k, v]) => ({ kind: k, name: v.name, role: v.role, jobs: v.jobs.map((x) => x.title), count: v.jobs.length })));
    }
    if ((m = path.match(/^\/api\/auth\/demo\/([\w-]+)$/))) {
      const d = await ensureDemo(m[1]); if (!d) return fail(404, "unknown demo account");
      localStorage.setItem(ME_KEY, d.id); return json(pub(d));
    }
    if (path === "/api/auth/signup") {
      const email = String(body.email || "").trim().toLowerCase(), pw = String(body.password || "");
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) return fail(400, "Enter a valid email address.");
      if (pw.length < 8) return fail(400, "Password must be at least 8 characters.");
      if ((await db.all("users")).some((x) => x.email === email)) return fail(400, "An account with this email already exists in this browser.");
      const salt = hex(16), id = hex(8);
      const nu = { id, email, name: String(body.name || "").trim() || email.split("@")[0], salt, pw_hash: await pbkdf2(pw, salt), created: now() };
      await db.put("users", id, nu); localStorage.setItem(ME_KEY, id); return json(pub(nu));
    }
    if (path === "/api/auth/login") {
      const email = String(body.email || "").trim().toLowerCase();
      const x = (await db.all("users")).find((y) => y.email === email && !y.demo);
      if (!x || (await pbkdf2(String(body.password || ""), x.salt)) !== x.pw_hash) return fail(401, "Wrong email or password.");
      localStorage.setItem(ME_KEY, x.id); return json(pub(x));
    }
    if (path === "/api/model") {
      const mt = await getMeta().catch(() => null);
      if (!mt) return json({ available: false });
      const g = mt.models[MODEL_KEY], s = mt.models[MODEL_KEY];
      return json({ available: true, kind: "main", checkpoint: g.checkpoint, step: g.step, val_lddt_ca: g.val_lddt_ca, params_m: 1.32,
        small: { available: true, kind: "small", checkpoint: s.checkpoint, step: s.step, val_lddt_ca: s.val_lddt_ca }, small_range: SMALL_RANGE,
        runtime: "in your browser" });
    }
    if (path === "/api/examples") return json((await examplesBundle()).examples);
    if (path === "/api/share" && method === "POST") {  // make a share link for one of my jobs
      const job = live[body.id] || (await db.get("jobs", body.id));
      if (!job || !canView(job, u)) return fail(404, "job not found");
      if (job.status !== "succeeded") return fail(409, "the job has not finished yet");
      return json({ data: await encodeShare(job) });
    }
    if (path === "/api/share/open" && method === "POST") return json({ id: await openShare(String(body.data || "")) });
    // short links: the encoded result is stored as a public paste on dpaste.com (free, 365 days, CORS-enabled);
    // the link only carries its 9-character id. Falls back to the self-contained long link if that fails.
    if (path === "/api/share/short" && method === "POST") {
      const r = await window.__mfOrigFetch("https://dpaste.com/api/v2/", { method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({ content: "MINIFOLD1:" + String(body.data || ""), syntax: "text", expiry_days: "365", title: "PepFold shared result" }) });
      if (!r.ok) return fail(502, `short-link service unavailable (HTTP ${r.status})`);
      const loc = (r.headers.get("Location") || (await r.text())).trim(), id = (loc.match(/dpaste\.com\/([A-Za-z0-9]+)/) || [])[1];
      return id ? json({ id }) : fail(502, "short-link service gave no id");
    }
    if ((m = path.match(/^\/api\/share\/short\/([A-Za-z0-9]{4,16})$/))) {
      const r = await window.__mfOrigFetch(`https://dpaste.com/${m[1]}.txt`);
      if (!r.ok) return fail(404, r.status === 404 ? "this share link has expired or does not exist" : `short-link service unavailable (HTTP ${r.status})`);
      const t = (await r.text()).trim();
      if (!t.startsWith("MINIFOLD1:")) return fail(400, "not a PepFold share link");
      return json({ id: await openShare(t.slice(10)) });
    }
    if (path === "/api/jobs" && method === "POST") {
      if (!u) return fail(401, "Sign in required.");
      let seq = String(body.sequence || "").toUpperCase().replace(/\s+/g, "");
      if (seq.startsWith(">")) return fail(400, "Paste the sequence without the FASTA header line.");
      if (!seq) return fail(400, "Sequence is empty.");
      if (!/^[ACDEFGHIKLMNPQRSTVWYX]+$/.test(seq)) return fail(400, "Invalid protein residues.");
      if (seq.length < 10 || seq.length > 1000) return fail(400, `Length must be 10-1000 residues (got ${seq.length}).`);
      const job = { id: hex(6), name: String(body.name || "").trim() || `job_${now().slice(0, 19).replace(/[-:T]/g, "")}`, sequence: seq,
        length: seq.length, use_msa: false, run_minifold: body.run_minifold !== false, recycles: Math.max(0, Math.min(6, +body.recycles || 3)),
        n_models: Math.max(1, Math.min(5, +body.n_models || 5)), status: "queued", stage: "Queued", owner: u.id, owner_name: u.name,
        visibility: body.visibility === "public" ? "public" : "private", created: now() };
      await save(job); runJob(job); return json(summary(job));
    }
    if (path === "/api/jobs") {
      const scope = query.get("scope") || "mine", page = +query.get("page") || 1, per = Math.max(1, Math.min(50, +query.get("per_page") || 5));
      const q = (query.get("q") || "").toLowerCase();
      if (scope === "mine" && !u) return fail(401, "Sign in required.");
      let items = (await db.all("jobs")).filter((j) => (scope === "mine" ? j.owner === u.id : j.visibility === "public"));
      if (q) items = items.filter((j) => (j.name + " " + j.sequence).toLowerCase().includes(q));
      items = items.map((j) => ({ ...summary(j), mine: !!u && j.owner === u.id })).sort((a, b) => (b.created || "").localeCompare(a.created || ""));
      const pages = Math.max(1, Math.ceil(items.length / per)), pg = Math.max(1, Math.min(page, pages));
      return json({ items: items.slice((pg - 1) * per, pg * per), page: pg, pages, total: items.length, per_page: per,
        active: items.filter((j) => j.status === "queued" || j.status === "running").length });
    }
    if ((m = path.match(/^\/api\/jobs\/([a-z0-9]{12})(\/[a-z]+)?$/))) {
      const job = live[m[1]] || (await db.get("jobs", m[1])), sub = m[2] || "";
      if (!job || !canView(job, u)) return fail(404, "job not found");
      const mine = !!u && job.owner === u.id;
      if (!sub && method === "GET") {
        if ((job.status === "queued" || job.status === "running") && !running.has(job.id) && mine) runJob(job);  // resume after reload
        return json({ ...job, mine, stage: job.stage + (progress.msg && job.status === "running" ? ` · ${progress.msg}` : "") });
      }
      if (!sub && method === "DELETE") { if (!mine) return fail(404, "job not found"); await db.del("jobs", job.id); return json({ deleted: job.id }); }
      if (sub === "/visibility") { if (!mine) return fail(404, "job not found"); job.visibility = body.visibility; await save(job); return json({ id: job.id, visibility: job.visibility }); }
      if (sub === "/image") return json({ saved: "ignored" });
      if (sub === "/fullatom") {
        const key = query.get("model") || "mf0";
        if (key === "ref") return job.reference ? text(job.reference.pdb) : fail(404, "no reference");
        return fail(404, "side-chain rebuild needs the Python server");  // viewer falls back to the backbone model
      }
      if (sub === "/pdb") {
        const src = query.get("source"), k = +query.get("model") || 0;
        const t = src === "reference" ? job.reference && job.reference.pdb : (job.models && job.models[k] ? job.models[k].pdb : job.pdb);
        if (!t) return fail(409, "job has no structure yet");
        return text(t, { "Content-Disposition": `attachment; filename="${job.name.replace(/[^A-Za-z0-9_.-]/g, "_")}.pdb"` });
      }
      if (sub === "/zip") return downloadZip(job);
    }
    return fail(404, `not available in the browser version: ${path}`);
  }

  // minimal ZIP writer (stored, no compression): models, confidences, reference, request
  function crc32(b) { let c, t = crc32.t; if (!t) { t = crc32.t = []; for (let n = 0; n < 256; n++) { c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } }
    c = 0xffffffff; for (let i = 0; i < b.length; i++) c = t[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
  function downloadZip(job) {
    const base = job.name.replace(/[^A-Za-z0-9_.-]/g, "_").toLowerCase(), files = [];
    (job.models || []).forEach((m) => {
      files.push([`${base}_model_${m.rank}.pdb`, m.pdb]);
      files.push([`${base}_full_data_${m.rank}.json`, JSON.stringify({ atom_plddts: m.plddt, pae: m.pae })]);
      files.push([`${base}_summary_confidences_${m.rank}.json`, JSON.stringify({ ptm: m.ptm, mean_plddt: m.mean_plddt, ranking_score: m.ranking_score, tm_vs_reference: m.tm_vs_ref ?? null }, null, 1)]);
    });
    if (job.reference) files.push([`${base}_reference_${job.reference.source}.pdb`, job.reference.pdb]);
    files.push([`${base}_job_request.json`, JSON.stringify({ name: job.name, sequence: job.sequence, length: job.length, recycles: job.recycles, n_models: job.n_models, created: job.created }, null, 1)]);
    const enc = new TextEncoder(), parts = [], central = []; let off = 0;
    for (const [name, data] of files) {
      const nb = enc.encode(name), db_ = enc.encode(data), crc = crc32(db_);
      const h = new DataView(new ArrayBuffer(30)); h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint32(14, crc, true);
      h.setUint32(18, db_.length, true); h.setUint32(22, db_.length, true); h.setUint16(26, nb.length, true);
      parts.push(new Uint8Array(h.buffer), nb, db_);
      const c = new DataView(new ArrayBuffer(46)); c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true);
      c.setUint32(16, crc, true); c.setUint32(20, db_.length, true); c.setUint32(24, db_.length, true); c.setUint16(28, nb.length, true); c.setUint32(42, off, true);
      central.push(new Uint8Array(c.buffer), nb); off += 30 + nb.length + db_.length;
    }
    const csize = central.reduce((a, x) => a + x.length, 0);
    const e = new DataView(new ArrayBuffer(22)); e.setUint32(0, 0x06054b50, true); e.setUint16(8, files.length, true); e.setUint16(10, files.length, true);
    e.setUint32(12, csize, true); e.setUint32(16, off, true);
    return new Response(new Blob([...parts, ...central, new Uint8Array(e.buffer)], { type: "application/zip" }));
  }

  // ------------------------------------------------------------------ fetch interception
  const orig = window.fetch.bind(window);
  window.__mfOrigFetch = orig;
  window.fetch = async (input, init = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    const p = url.pathname.replace(/^.*?(\/api\/)/, "/api/");
    if (!p.startsWith("/api/") || url.origin !== location.origin) return orig(input, init);
    if (parentMF) return parentMF.handle(init.method || "GET", p, url.search, init.body);  // Mol* iframe
    return handle(init.method || "GET", p, url.search, init.body);
  };
  async function handle(method, path, search, rawBody) {
    let body = {};
    try { body = rawBody ? JSON.parse(rawBody) : {}; } catch (e) {}
    try { return await route(method.toUpperCase(), path, new URLSearchParams(search || ""), body); }
    catch (e) { console.error(e); return fail(500, e.message || String(e)); }
  }
  /** Download + prepare everything a prediction needs (ESM-2 650M + PepFold), without running one. */
  async function preload() {
    const small = true, key = MODEL_KEY, m = await getMeta();
    const esm = m.esm[ESM_VARIANT].file;
    await loadOrt();
    // download all files first (fast, parallel-friendly), then build the inference sessions
    await Promise.all([fetchModelFile(esm), fetchModelFile(`minifold_${key}.onnx`), fetchModelFile(`minifold_${key}_mc.onnx`)]);
    await session(esm, small ? "ESM-2 650M language model" : "ESM-2 150M language model");
    await session(`minifold_${key}.onnx`, "PepFold");
    await session(`minifold_${key}_mc.onnx`, "PepFold");
    progress.set("");
    return true;
  }
  /** Files and sizes a first prediction needs (for the download page), and which are already in this browser. */
  async function plan() {
    const small = true, key = MODEL_KEY, m = await getMeta();
    const esm = m.esm[ESM_VARIANT].file;
    const cache = await caches.open(CACHE);
    const SIZES = { "esm2_650m.int8.onnx": 652492090, "esm2_150m.int8.onnx": 149724947, "minifold_small650.onnx": 5883054,
      "minifold_small650_mc.onnx": 5956997, "minifold_general.onnx": 5714094, "minifold_general_mc.onnx": 5788037, engine: 29520971 };
    const items = [
      { key: "engine", label: "Prediction engine", url: new URL("vendor/ort/ort-wasm-simd-threaded.jsep.wasm", STATIC_BASE).href },
      { key: esm, label: "ESM-2 650M language model", url: MODEL_BASE + esm },
      { key: `minifold_${key}.onnx`, label: "PepFold network", url: MODEL_BASE + `minifold_${key}.onnx` },
      { key: `minifold_${key}_mc.onnx`, label: "PepFold sampling network", url: MODEL_BASE + `minifold_${key}_mc.onnx` },
    ];
    for (const it of items) { it.size = SIZES[it.key]; it.cached = !!(await cache.match(it.url)); }
    return items;
  }
  window.MFLocal = { handle, progress, preload, plan, warm };

  // "Download" links (location.href = /api/jobs/<id>/zip) cannot be intercepted: route them through a blob URL.
  window.MFDownload = async (path, filename) => {
    const r = await handle("GET", path, "", null);
    if (!r.ok) { alert((await r.json()).detail); return; }
    const a = document.createElement("a"); a.href = URL.createObjectURL(await r.blob()); a.download = filename; a.click();
  };
})();

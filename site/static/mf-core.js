/* PepFold in-browser core: PDB I/O, DSSP, superposition, TM-score, lDDT, comparison / validation / uncertainty.
   Line-by-line ports of minifold/io.py, minifold/secstruct.py (pydssp), minifold/metrics.py and
   minifold/analysis.py so the static site produces the same numbers as the Python server. */
"use strict";

const MFCore = (() => {
  const RES1TO3 = { A: "ALA", R: "ARG", N: "ASN", D: "ASP", C: "CYS", Q: "GLN", E: "GLU", G: "GLY", H: "HIS", I: "ILE",
    L: "LEU", K: "LYS", M: "MET", F: "PHE", P: "PRO", S: "SER", T: "THR", W: "TRP", Y: "TYR", V: "VAL", X: "UNK" };
  const C_O_BOND = 1.231;

  // ------------------------------------------------------------------ small vector helpers
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.sqrt(dot(a, a));
  const dist = (a, b) => norm(sub(a, b));
  const r2 = (x, d) => Math.round(x * 10 ** d) / 10 ** d;

  // ------------------------------------------------------------------ PDB writer (io.py)
  function toPdb(seq, atoms, plddt, chain = "A") {
    const { N, CA, C, CB } = atoms, L = seq.length;
    const O = [];
    for (let i = 0; i < L; i++) {
      let b;
      if (i < L - 1) {
        const u = scl(sub(CA[i], C[i]), 1 / norm(sub(CA[i], C[i])));
        const v = scl(sub(N[i + 1], C[i]), 1 / norm(sub(N[i + 1], C[i])));
        b = scl(add(u, v), -1);
      } else b = sub(C[i], CA[i]);
      O.push(add(C[i], scl(b, C_O_BOND / (norm(b) + 1e-8))));
    }
    const f = (x, w, d) => x.toFixed(d).padStart(w);
    const lines = [];
    let serial = 1;
    for (let i = 0; i < L; i++) {
      const aa = seq[i], res = RES1TO3[aa] || "UNK", bf = plddt ? plddt[i] : 0;
      const names = [["N", N[i], "N"], ["CA", CA[i], "C"], ["C", C[i], "C"], ["O", O[i], "O"]];
      if (aa !== "G") names.push(["CB", CB[i], "C"]);
      for (const [nm, x, el] of names) {
        lines.push(`ATOM  ${String(serial).padStart(5)} ${nm.padEnd(4)} ${res.padEnd(3)} ${chain}${String(i + 1).padStart(4)}    ` +
          `${f(x[0], 8, 3)}${f(x[1], 8, 3)}${f(x[2], 8, 3)}${f(1, 6, 2)}${f(bf, 6, 2)}          ${el.padStart(2)}`);
        serial++;
      }
    }
    lines.push(`TER   ${String(serial).padStart(5)}      ${(RES1TO3[seq[L - 1]] || "UNK").padEnd(3)} ${chain}${String(L).padStart(4)}`);
    lines.push("END");
    return lines.join("\n") + "\n";
  }

  // ------------------------------------------------------------------ PDB parsing (analysis.parse_backbone)
  const BB = ["N", "CA", "C", "O"];
  function parseBackbone(pdb) {
    const res = new Map(), order = [];
    for (const line of pdb.split("\n")) {
      if (line.startsWith("ENDMDL")) break;
      if (!line.startsWith("ATOM")) continue;
      const name = line.slice(12, 16).trim();
      if (!BB.includes(name) || !(line[16] === " " || line[16] === "A")) continue;
      const k = parseInt(line.slice(22, 26));
      if (!res.has(k)) { res.set(k, { resn: line.slice(17, 20).trim(), xyz: {}, b: parseFloat(line.slice(60, 66)) || 0 }); order.push(k); }
      res.get(k).xyz[name] = [parseFloat(line.slice(30, 38)), parseFloat(line.slice(38, 46)), parseFloat(line.slice(46, 54))];
    }
    const coords = order.map((k) => BB.map((a) => res.get(k).xyz[a] || null));
    return { resnums: order, resnames: order.map((k) => res.get(k).resn), coords, bfac: order.map((k) => res.get(k).b) };
  }
  function parseCA(pdb) {
    const ca = [], b = [], seen = new Set();
    for (const line of pdb.split("\n")) {
      if (line.startsWith("ENDMDL")) break;
      if (line.startsWith("ATOM") && line.slice(12, 16).trim() === "CA") {
        const key = line[21] + line.slice(22, 27);
        if (seen.has(key)) continue;
        seen.add(key);
        ca.push([parseFloat(line.slice(30, 38)), parseFloat(line.slice(38, 46)), parseFloat(line.slice(46, 54))]);
        b.push(parseFloat(line.slice(60, 66)));
      }
    }
    return { ca, b };
  }

  // ------------------------------------------------------------------ 3x3 SVD via Jacobi eigen-decomposition
  function jacobiEig3(A) {  // symmetric 3x3 -> {vals, vecs (columns)}
    const a = A.map((r) => r.slice()), v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (let sweep = 0; sweep < 50; sweep++) {
      let off = Math.abs(a[0][1]) + Math.abs(a[0][2]) + Math.abs(a[1][2]);
      if (off < 1e-15) break;
      for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
        if (Math.abs(a[p][q]) < 1e-18) continue;
        const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < 3; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
        for (let k = 0; k < 3; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < 3; k++) { const vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq; }
      }
    }
    return { vals: [a[0][0], a[1][1], a[2][2]], vecs: v };
  }
  const matmul = (A, B) => A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
  const T = (A) => [0, 1, 2].map((i) => [A[0][i], A[1][i], A[2][i]]);
  const det3 = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
    m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const mv = (R, x) => [R[0][0] * x[0] + R[0][1] * x[1] + R[0][2] * x[2], R[1][0] * x[0] + R[1][1] * x[1] + R[1][2] * x[2],
    R[2][0] * x[0] + R[2][1] * x[1] + R[2][2] * x[2]];

  /** Rotation R and translation t minimising |R p + t - q| (Kabsch, proper rotation). */
  function kabsch(P, Q) {
    const n = P.length, pc = [0, 0, 0], qc = [0, 0, 0];
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { pc[k] += P[i][k] / n; qc[k] += Q[i][k] / n; }
    const H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < n; i++) {
      const p = sub(P[i], pc), q = sub(Q[i], qc);
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) H[a][b] += p[a] * q[b];
    }
    // H = U S V^T. V and S^2 from eig(H^T H); U = H V S^-1.
    const { vals, vecs } = jacobiEig3(matmul(T(H), H));
    const ord = [0, 1, 2].sort((i, j) => vals[j] - vals[i]);
    const V = [0, 1, 2].map((r) => ord.map((c) => vecs[r][c]));
    const S = ord.map((i) => Math.sqrt(Math.max(vals[i], 0)));
    const HV = matmul(H, V);
    const U = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let c = 0; c < 2; c++) for (let r = 0; r < 3; r++) U[r][c] = S[c] > 1e-12 ? HV[r][c] / S[c] : 0;
    const u3 = cross([U[0][0], U[1][0], U[2][0]], [U[0][1], U[1][1], U[2][1]]);
    for (let r = 0; r < 3; r++) U[r][2] = u3[r];
    // R = V diag(1,1,d) U^T, d = sign(det(V U^T))
    const d = Math.sign(det3(matmul(V, T(U)))) || 1;
    const Vd = V.map((r) => [r[0], r[1], r[2] * d]);
    const R = matmul(Vd, T(U));
    return { R, t: sub(qc, mv(R, pc)) };
  }
  const apply = (R, t, X) => X.map((x) => add(mv(R, x), t));
  function kabschRmsd(P, Q) {
    const { R, t } = kabsch(P, Q), X = apply(R, t, P);
    let s = 0;
    for (let i = 0; i < X.length; i++) s += dot(sub(X[i], Q[i]), sub(X[i], Q[i]));
    return Math.sqrt(s / X.length);
  }

  /** TM-score search (analysis.tm_superpose): seed fragments + iterative refinement. */
  function tmSuperpose(P, Q) {
    const L = Q.length;
    const d0 = L > 21 ? Math.max(0.5, 1.24 * Math.cbrt(Math.max(L - 15, 1)) - 1.8) : 0.5;
    let best = { tm: -1, R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] };
    for (const frag of [L, Math.max(4, L >> 1), Math.max(4, L >> 2)]) {
      for (let st = 0; st < Math.max(1, L - frag + 1); st += Math.max(1, frag >> 1)) {
        let idx = []; for (let i = st; i < Math.min(L, st + frag); i++) idx.push(i);
        for (let it = 0; it < 20; it++) {
          const { R, t } = kabsch(idx.map((i) => P[i]), idx.map((i) => Q[i]));
          let tm = 0; const di = new Array(L);
          for (let i = 0; i < L; i++) { di[i] = dist(add(mv(R, P[i]), t), Q[i]); tm += 1 / (1 + (di[i] / d0) ** 2); }
          tm /= L;
          if (tm > best.tm) best = { tm, R, t };
          const nw = []; for (let i = 0; i < L; i++) if (di[i] < Math.max(d0, 4.5)) nw.push(i);
          if (nw.length < 3 || (nw.length === idx.length && nw.every((v, k) => v === idx[k]))) break;
          idx = nw;
        }
      }
    }
    return best;
  }

  /** lDDT-Cα (metrics.lddt_ca), 15 Å inclusion radius, thresholds 0.5/1/2/4 Å. */
  function lddtCa(pred, ref) {
    const L = ref.length; let num = 0, den = 0;
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
      if (i === j) continue;
      const dt = dist(ref[i], ref[j]);
      if (dt >= 15) continue;
      const df = Math.abs(dt - dist(pred[i], pred[j]));
      num += 0.25 * ((df < 0.5) + (df < 1) + (df < 2) + (df < 4)); den += 1;
    }
    return num / (den + 1e-10);
  }

  // ------------------------------------------------------------------ DSSP (pydssp numpy port, 3-state)
  function dsspAssign(X) {  // X: [L][4][3] N CA C O -> "H"/"E"/"-" string
    const L = X.length;
    if (L < 3) return "-".repeat(L);
    const Hpos = [];
    for (let i = 1; i < L; i++) {
      let cn = sub(X[i][0], X[i - 1][2]); cn = scl(cn, 1 / norm(cn));
      let can = sub(X[i][0], X[i][1]); can = scl(can, 1 / norm(can));
      let nh = add(cn, can); nh = scl(nh, 1 / norm(nh));
      Hpos.push(add(X[i][0], scl(nh, 1.01)));
    }
    // e[m][n] for donor m (1..L-1 -> index m), acceptor n (0..L-2); padded to LxL like pydssp
    const hb = Array.from({ length: L }, () => new Float64Array(L));
    for (let m = 1; m < L; m++) for (let n = 0; n < L - 1; n++) {
      const N = X[m][0], H = Hpos[m - 1], C = X[n][2], O = X[n][3];
      const e = 0.084 * (1 / dist(O, N) + 1 / dist(C, H) - 1 / dist(O, H) - 1 / dist(C, N)) * 332;
      const sep = m - n;
      if (!(sep < 0 || sep > 2)) continue;
      let v = Math.min(Math.max(-0.5 - 1.0 - e, -1.0), 1.0);
      v = (Math.sin(v / 1.0 * Math.PI / 2) + 1) / 2;
      hb[m][n] = v;
    }
    // transpose to "i: C=O, j: N-H" form
    const h = (i, j) => (i >= 0 && j >= 0 && i < L && j < L ? hb[j][i] : 0);
    // Exactly as pydssp: turn_k has L-k entries; pad(turn[:-1]*turn[1:], [1, k]) gives L entries for every k,
    // and np.roll wraps around that length.
    const turn = (k) => Array.from({ length: L - k }, (_, i) => h(i, i + k) > 0);
    const hel = (tk, k) => {
      const out = new Array(tk.length + k).fill(false);  // (L-k-1) + 1 + k = L
      for (let i = 0; i < tk.length - 1; i++) out[i + 1] = tk[i] && tk[i + 1];
      return out;
    };
    const roll = (a, s) => { const n = a.length; return a.map((_, i) => a[((i - s) % n + n) % n]); };
    let h3 = hel(turn(3), 3), h4 = hel(turn(4), 4), h5 = hel(turn(5), 5);
    const r4 = [1, 2, 3].map((s) => roll(h4, s));
    const helix4 = h4.map((v, i) => v || r4.some((r) => r[i]));
    const h4m1 = roll(helix4, -1);
    h3 = h3.map((v, i) => v && !h4m1[i] && !helix4[i]);
    h5 = h5.map((v, i) => v && !h4m1[i] && !helix4[i]);
    const r3 = [1, 2].map((s) => roll(h3, s)), r5 = [1, 2, 3, 4].map((s) => roll(h5, s));
    const helix3 = h3.map((v, i) => v || r3.some((r) => r[i]));
    const helix5 = h5.map((v, i) => v || r5.some((r) => r[i]));
    // bridges: unfold(3) along both axes; position (i, j) refers to residues i+1, j+1
    const hbb = (i, j) => h(i, j) > 0;
    const ladder = new Array(L).fill(false);
    for (let i = 0; i < L - 2; i++) for (let j = 0; j < L - 2; j++) {
      // unfoldmap[i][j][a][b] = hb(i+a, j+b); rev = unfoldmap with only the window axes (i, j) swapped:
      // rev[i][j][a][b] = unfoldmap[j][i][a][b] = hb(j+a, i+b)
      const u = (a, b) => hbb(i + a, j + b), r = (a, b) => hbb(j + a, i + b);
      const p = (u(0, 1) && r(1, 2)) || (r(0, 1) && u(1, 2));
      const an = (u(1, 1) && r(1, 1)) || (u(0, 2) && r(0, 2));
      if (p || an) ladder[i + 1] = true;
    }
    let s = "";
    for (let i = 0; i < L; i++) s += helix3[i] || helix4[i] || helix5[i] ? "H" : ladder[i] ? "E" : "-";
    return s;
  }

  function ssAnnotate(pdb) {
    const P = parseBackbone(pdb);
    const keep = P.coords.map((c, i) => (c.every((x) => x) ? i : -1)).filter((i) => i >= 0);
    const X = keep.map((i) => P.coords[i]);
    let ss;
    try { ss = dsspAssign(X); } catch (e) { return [pdb, ""]; }
    const nums = keep.map((i) => P.resnums[i]), names = keep.map((i) => P.resnames[i]);
    const ch = (pdb.split("\n").find((l) => l.startsWith("ATOM")) || "      ").slice(21, 22).trim() || "A";
    const segs = (c, mn) => { const o = []; let i = 0; while (i < ss.length) { if (ss[i] === c) { let j = i; while (j + 1 < ss.length && ss[j + 1] === c) j++; if (j - i + 1 >= mn) o.push([i, j]); i = j + 1; } else i++; } return o; };
    const place = (fields) => { const l = new Array(80).fill(" "); for (const [col, txt] of fields) for (let k = 0; k < txt.length; k++) l[col - 1 + k] = txt[k]; return l.join("").trimEnd(); };
    const p = (x, w) => String(x).padStart(w);
    const recs = [];
    segs("H", 3).forEach(([a, b], n) => recs.push(place([[1, "HELIX"], [8, p(n + 1, 3)], [12, p(n + 1, 3)], [16, p(names[a], 3)], [20, ch],
      [22, p(nums[a], 4)], [28, p(names[b], 3)], [32, ch], [34, p(nums[b], 4)], [39, p(1, 2)], [72, p(b - a + 1, 5)]])));
    const st = segs("E", 2);
    st.forEach(([a, b], n) => recs.push(place([[1, "SHEET"], [8, p(n + 1, 3)], [12, "  S"], [15, p(st.length, 2)], [18, p(names[a], 3)],
      [22, ch], [23, p(nums[a], 4)], [29, p(names[b], 3)], [33, ch], [34, p(nums[b], 4)], [39, p(0, 2)]])));
    const lines = pdb.split("\n").filter((l) => !l.startsWith("HELIX ") && !l.startsWith("SHEET "));
    let first = lines.findIndex((l) => l.startsWith("ATOM") || l.startsWith("MODEL")); if (first < 0) first = 0;
    const out = [...lines.slice(0, first), ...recs, ...lines.slice(first)].join("\n");
    return [out.endsWith("\n") ? out : out + "\n", ss];
  }

  // ------------------------------------------------------------------ analysis.comparison
  function comparison(predPdb, refPdb) {
    const P = parseBackbone(predPdb), R_ = parseBackbone(refPdb);
    const L = Math.min(P.resnums.length, R_.resnums.length);
    const pca = P.coords.slice(0, L).map((c) => c[1]), rca = R_.coords.slice(0, L).map((c) => c[1]);
    const ok = pca.map((p, i) => !!p && !!rca[i]);
    const idx = ok.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const pc = idx.map((i) => pca[i]), rc = idx.map((i) => rca[i]);
    const { tm, R, t } = tmSuperpose(pc, rc);
    const dev = pca.map((p, i) => (ok[i] ? dist(add(mv(R, p), t), rca[i]) : null));
    const rmsd = kabschRmsd(pc, rc);
    const okDev = dev.filter((d) => d != null);
    const gdt = (cuts) => cuts.reduce((s, c) => s + okDev.filter((d) => d <= c).length / okDev.length, 0) / cuts.length;
    const ddm = [];
    for (let i = 0; i < L; i++) {
      const row = [];
      for (let j = 0; j < L; j++) row.push(ok[i] && ok[j] ? r2(Math.abs(dist(pca[i], pca[j]) - dist(rca[i], rca[j])), 1) : 0);
      ddm.push(row);
    }
    const lines = predPdb.split("\n").map((line) => {
      if (!line.startsWith("ATOM") && !line.startsWith("HETATM")) return line;
      const x = add(mv(R, [parseFloat(line.slice(30, 38)), parseFloat(line.slice(38, 46)), parseFloat(line.slice(46, 54))]), t);
      return line.slice(0, 30) + x.map((v) => v.toFixed(3).padStart(8)).join("") + line.slice(54);
    });
    return {
      tm_score: r2(tm, 3), rmsd_ca: r2(rmsd, 2), gdt_ts: r2(100 * gdt([1, 2, 4, 8]), 1), gdt_ha: r2(100 * gdt([0.5, 1, 2, 4]), 1),
      per_residue_dev: dev.map((d) => (d == null ? null : r2(d, 2))),
      frac_within_2A: r2(okDev.filter((d) => d <= 2).length / okDev.length, 3),
      distance_difference: ddm, superposed_pdb: lines.join("\n").replace(/\n?$/, "\n"), n_aligned: idx.length,
    };
  }

  // ------------------------------------------------------------------ analysis.validation
  const FAV = [[-160, -45, -70, -10], [-180, -45, 100, 180], [-180, -45, -180, -165], [45, 75, 15, 60]];
  const ALW = [[-180, -25, -110, 30], [-180, -25, 60, 180], [-180, -25, -180, -150], [25, 110, -30, 100], [-180, -30, 30, 60]];
  const inB = (bs, phi, psi) => bs.some(([a, b, c, d]) => a <= phi && phi <= b && c <= psi && psi <= d);
  function ramaClass(phi, psi, rn, next) {
    if (rn === "GLY") return -20 < phi && phi < 20 ? "allowed" : "favoured";
    if (inB(FAV, phi, psi)) return "favoured";
    if (inB(ALW, phi, psi) || (next === "PRO" && -180 <= phi && phi <= -40)) return "allowed";
    return "outlier";
  }
  function dihedral(p0, p1, p2, p3) {
    const b0 = sub(p0, p1), b1 = sub(p2, p1), b2 = sub(p3, p2);
    const b1n = scl(b1, 1 / (norm(b1) + 1e-9));
    const v = sub(b0, scl(b1n, dot(b0, b1n))), w = sub(b2, scl(b1n, dot(b2, b1n)));
    return Math.atan2(dot(cross(b1n, v), w), dot(v, w)) * 180 / Math.PI;
  }
  function validation(pdb, ss) {
    const P = parseBackbone(pdb), X = P.coords, names = P.resnames, nums = P.resnums, L = nums.length;
    const rama = [], outliers = [], cis = [];
    const full = (c, k) => c.slice(0, k).every((x) => x);
    for (let i = 0; i < L; i++) {
      let phi = null, psi = null;
      if (i > 0 && X[i - 1][2] && full(X[i], 3)) phi = dihedral(X[i - 1][2], X[i][0], X[i][1], X[i][2]);
      if (i < L - 1 && full(X[i], 3) && X[i + 1][0]) {
        psi = dihedral(X[i][0], X[i][1], X[i][2], X[i + 1][0]);
        const om = dihedral(X[i][1], X[i][2], X[i + 1][0], X[i + 1][1]);
        if (Math.abs(om) < 30) cis.push(nums[i]);
      }
      if (phi != null && psi != null) {
        const cls = ramaClass(phi, psi, names[i], i + 1 < L ? names[i + 1] : null);
        rama.push({ resi: nums[i], resn: names[i], phi: r2(phi, 1), psi: r2(psi, 1), class: cls, gly: names[i] === "GLY" });
        if (cls === "outlier") outliers.push(`${names[i]}${nums[i]}`);
      }
    }
    const nr = Math.max(1, rama.length);
    const fav = rama.filter((r) => r.class === "favoured").length / nr, alw = rama.filter((r) => r.class === "allowed").length / nr;
    const ca = X.map((c) => c[1]);
    const cc = []; for (let i = 0; i < L - 1; i++) cc.push(ca[i] && ca[i + 1] ? dist(ca[i], ca[i + 1]) : NaN);
    const badCc = cc.map((d, i) => (!isNaN(d) && Math.abs(d - 3.8) > 0.3 ? `${nums[i]}-${nums[i + 1]}` : null)).filter(Boolean);
    const VDW = { N: 1.55, CA: 1.70, C: 1.70, O: 1.52 };
    const A = [];
    for (let i = 0; i < L; i++) for (let k = 0; k < 4; k++) if (X[i][k]) A.push({ x: X[i][k], o: i, kind: BB[k] });
    let nClash = 0; const clashRes = new Set();
    for (let a = 0; a < A.length; a++) for (let b = a + 1; b < A.length; b++) {
      if (Math.abs(A[a].o - A[b].o) < 3) continue;
      const hb = (A[a].kind === "N" && A[b].kind === "O") || (A[a].kind === "O" && A[b].kind === "N");
      if (hb) continue;
      if (VDW[A[a].kind] + VDW[A[b].kind] - dist(A[a].x, A[b].x) > 0.4) { nClash++; clashRes.add(nums[A[a].o]); clashRes.add(nums[A[b].o]); }
    }
    const okca = ca.filter(Boolean), cen = okca.reduce((s, x) => add(s, scl(x, 1 / okca.length)), [0, 0, 0]);
    const rg = Math.sqrt(okca.reduce((s, x) => s + dot(sub(x, cen), sub(x, cen)), 0) / okca.length);
    const rgExp = 2.2 * L ** 0.38;
    const ccOk = cc.filter((d) => !isNaN(d)), ccMean = ccOk.reduce((s, x) => s + x, 0) / ccOk.length;
    const ccStd = Math.sqrt(ccOk.reduce((s, x) => s + (x - ccMean) ** 2, 0) / ccOk.length);
    let comp = null;
    if (ss) {
      const n = Math.max(1, ss.length), h = (ss.match(/H/g) || []).length, e = (ss.match(/E/g) || []).length;
      comp = { helix: r2(h / n, 3), strand: r2(e / n, 3), coil: r2(1 - (h + e) / n, 3) };
    }
    const grade = (v, g, o) => (v >= g ? "good" : v >= o ? "ok" : "poor");
    const checks = [
      { name: "Ramachandran favoured", value: `${Math.round(100 * fav)}%`, target: "≥ 90% (good), ≥ 80% (ok)", status: grade(fav, 0.9, 0.8) },
      { name: "Ramachandran outliers", value: `${outliers.length} (${(100 * outliers.length / nr).toFixed(1)}%)`, target: "< 1%",
        status: outliers.length / nr < 0.01 ? "good" : outliers.length / nr < 0.05 ? "ok" : "poor" },
      { name: "Backbone clashes", value: String(nClash), target: "0", status: nClash === 0 ? "good" : nClash <= 3 ? "ok" : "poor" },
      { name: "Cα–Cα distance", value: `${ccMean.toFixed(2)} Å (±${ccStd.toFixed(2)})`, target: "3.80 ± 0.05 Å",
        status: !badCc.length ? "good" : badCc.length <= 2 ? "ok" : "poor" },
      { name: "cis peptides", value: String(cis.length), target: "rare (usually before Pro)", status: cis.length ? "ok" : "good" },
      { name: "Radius of gyration", value: `${rg.toFixed(1)} Å`, target: `≈ ${rgExp.toFixed(1)} Å for ${L} aa (compact)`,
        status: rg < 1.3 * rgExp ? "good" : rg < 1.6 * rgExp ? "ok" : "poor" },
    ];
    return { rama, rama_favoured: r2(fav, 3), rama_allowed: r2(alw, 3), rama_outliers: outliers, cis_peptides: cis, clashes: nClash,
      clash_residues: [...clashRes].sort((a, b) => a - b), ca_ca_mean: r2(ccMean, 3), ca_ca_bad: badCc, rg: r2(rg, 2),
      rg_expected: r2(rgExp, 2), ss_composition: comp, checks };
  }

  // ------------------------------------------------------------------ analysis.uncertainty
  function uncertainty(pdbs, plddtTop) {
    if (pdbs.length < 2) return null;
    const cas = pdbs.map((p) => parseBackbone(p).coords.map((c) => c[1]));
    const L = Math.min(...cas.map((c) => c.length)), ref = cas[0].slice(0, L);
    const A = [ref, ...cas.slice(1).map((c) => { const { R, t } = kabsch(c.slice(0, L), ref); return apply(R, t, c.slice(0, L)); })];
    const rmsf = [];
    for (let i = 0; i < L; i++) {
      const m = A.reduce((s, X) => add(s, scl(X[i], 1 / A.length)), [0, 0, 0]);
      rmsf.push(Math.sqrt(A.reduce((s, X) => s + dot(sub(X[i], m), sub(X[i], m)), 0) / A.length));
    }
    const pl = plddtTop.slice(0, L), over = [];
    for (let i = 0; i < L; i++) if (pl[i] >= 70 && rmsf[i] > 2) over.push(i + 1);
    const pair = [];
    for (let i = 0; i < A.length; i++) for (let j = i + 1; j < A.length; j++)
      pair.push(Math.sqrt(A[i].reduce((s, x, k) => s + dot(sub(x, A[j][k]), sub(x, A[j][k])), 0) / L));
    const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
    const mr = mean(rmsf), mp = mean(pl);
    const sr = Math.sqrt(mean(rmsf.map((x) => (x - mr) ** 2))), sp = Math.sqrt(mean(pl.map((x) => (x - mp) ** 2)));
    const corr = L > 2 && sr > 0 && sp > 0 ? mean(rmsf.map((x, i) => (x - mr) * (pl[i] - mp))) / (sr * sp) : null;
    return { rmsf: rmsf.map((v) => r2(v, 2)), n_models: A.length, mean_rmsf: r2(mr, 2), max_rmsf: r2(Math.max(...rmsf), 2),
      mean_pairwise_rmsd: r2(mean(pair), 2), corr_plddt_rmsf: corr == null ? null : r2(corr, 2), overconfident: over };
  }

  return { toPdb, parseBackbone, parseCA, kabsch, kabschRmsd, tmSuperpose, lddtCa, dsspAssign, ssAnnotate,
    comparison, validation, uncertainty, RES1TO3 };
})();
if (typeof module !== "undefined") module.exports = MFCore;

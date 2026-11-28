"""Reference structures for comparison in the web UI.

- AlphaFold DB (EMBL-EBI / Google DeepMind): exact-sequence lookup. The sequence MD5 is
  matched against UniParc to get UniProt accessions, then the AlphaFold DB prediction API is
  queried and accepted only if its sequence is identical to the query.
- ESMFold (Meta ESM Atlas public API): on-the-fly prediction, <= 400 residues.

Both return PDB text with pLDDT in the B-factor column (AFDB 0-100; ESM Atlas 0-1, rescaled).
"""

from __future__ import annotations

import hashlib

import numpy as np
import requests

UA = {"User-Agent": "minifold/0.1 (local research UI)"}


def parse_ca(pdb: str):
    """CA coords [L,3] and B-factors [L] from PDB text (first model, first altloc)."""
    ca, b, seen = [], [], set()
    for line in pdb.splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key in seen:
                continue
            seen.add(key)
            ca.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            b.append(float(line[60:66]))
    return np.array(ca, dtype=np.float32), np.array(b, dtype=np.float32)


def alphafold_db(seq: str, timeout=60) -> dict | None:
    md5 = hashlib.md5(seq.encode()).hexdigest().upper()
    r = requests.get("https://rest.uniprot.org/uniparc/search",
                     params={"query": f"checksum:{md5}", "fields": "upi,accession", "format": "json"},
                     headers=UA, timeout=timeout)
    r.raise_for_status()
    accs = []
    for res in r.json().get("results", []):
        accs += res.get("uniProtKBAccessions", [])
    for acc in accs[:10]:
        p = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", headers=UA, timeout=timeout)
        if p.status_code != 200:
            continue
        for entry in p.json():
            if entry.get("sequence") != seq:
                continue
            pdb = requests.get(entry["pdbUrl"], headers=UA, timeout=timeout)
            pdb.raise_for_status()
            pae = None
            if entry.get("paeDocUrl"):
                try:
                    pr = requests.get(entry["paeDocUrl"], headers=UA, timeout=timeout)
                    if pr.status_code == 200:
                        doc = pr.json()
                        doc = doc[0] if isinstance(doc, list) else doc
                        pae = doc.get("predicted_aligned_error")
                except Exception:
                    pae = None
            return {
                "pae": pae,
                "global_plddt": entry.get("globalMetricValue"),
                "model_date": (entry.get("modelCreatedDate") or "")[:10],
                "source": "alphafold_db",
                "label": "AlphaFold DB",
                "pdb": pdb.text,
                "entry_id": entry["entryId"],
                "url": f"https://alphafold.ebi.ac.uk/entry/{acc}",
                "note": (f"{entry['entryId']} · {entry.get('toolUsed', 'AlphaFold')} · "
                         f"{entry.get('organismScientificName', '')} {entry.get('gene') or ''}").strip(),
            }
    return None


def esmfold(seq: str, timeout=300) -> dict | None:
    if len(seq) > 400:
        return None
    import time

    r = None
    for attempt in range(4):  # the public endpoint often returns 504 under load
        try:
            r = requests.post("https://api.esmatlas.com/foldSequence/v1/pdb/", data=seq, headers=UA, timeout=timeout)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200 and "ATOM" in r.text:
            break
        time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"ESMFold API unavailable (HTTP {r.status_code if r is not None else 'no response'})")
    return {"source": "esmfold", "label": "ESMFold", "pdb": r.text,
            "url": "https://esmatlas.com/resources?action=fold",
            "note": "ESMFold v1 via the ESM Metagenomic Atlas public API"}


def finalize(ref: dict, length: int) -> dict | None:
    """Normalise pLDDT to 0-100, rewrite B-factors, check length; adds CA and plddt arrays."""
    ca, b = parse_ca(ref["pdb"])
    if len(ca) != length:
        return None
    if b.max() <= 1.0:  # ESM Atlas reports 0-1
        b = b * 100.0
        lines = []
        for line in ref["pdb"].splitlines():
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 66:
                line = f"{line[:60]}{float(line[60:66]) * 100:6.2f}{line[66:]}"
            lines.append(line)
        ref["pdb"] = "\n".join(lines) + "\n"
    ref["plddt"] = [round(float(x), 2) for x in b]
    ref["mean_plddt"] = round(float(b.mean()), 2)
    ref["_ca"] = ca
    return ref

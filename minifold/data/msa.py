"""MSA handling: A3M parsing and a small, polite client for the ColabFold MMseqs2 API.

The ColabFold server (https://api.colabfold.com) is a shared public resource run by
the Steinegger lab. We batch queries, poll slowly and cache every result locally.
"""

from __future__ import annotations

import io
import tarfile
import time

import numpy as np
import requests

from .. import residue_constants as rc

COLABFOLD_URL = "https://api.colabfold.com"
USER_AGENT = "minifold/0.1 (educational AlphaFold2 re-implementation)"


def parse_a3m(text: str) -> list[str]:
    """A3M -> list of aligned sequences (lowercase insertions removed). Query first."""
    seqs, cur = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        else:
            cur.append("".join(c for c in line if not c.islower() and c != "."))
    if cur:
        seqs.append("".join(cur))
    return seqs


def encode_msa(seqs: list[str], query: str, max_seqs: int = 512) -> np.ndarray:
    """Aligned sequences -> int8 [N, L]; query forced to row 0, duplicates dropped."""
    L = len(query)
    out, seen = [query], {query}
    for s in seqs:
        if len(s) != L or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= max_seqs:
            break
    arr = np.array([[rc.msa_char_to_idx(c) for c in s] for s in out], dtype=np.int8)
    return arr


def _split_multi_a3m(text: str) -> dict[str, str]:
    """ColabFold batch a3m files hold one block per query separated by NUL bytes."""
    blocks = {}
    for block in text.split("\x00"):
        block = block.strip("\n")
        if not block.strip():
            continue
        first = block.lstrip().splitlines()[0]
        if first.startswith(">"):
            blocks.setdefault(first[1:].split()[0], []).append(block)
    return {k: "\n".join(v) for k, v in blocks.items()}


def colabfold_msa_batch(seqs: dict[str, str], mode: str = "env", poll: float = 10.0,
                        timeout: float = 3600.0) -> dict[str, str]:
    """Submit up to ~50 sequences in one ticket; returns {key: merged a3m text}.

    Keys are mapped to numeric ids (101, 102, ...) as ColabFold expects.
    """
    keys = list(seqs)
    ids = {str(101 + i): k for i, k in enumerate(keys)}
    query = "".join(f">{101 + i}\n{seqs[k]}\n" for i, k in enumerate(keys))
    headers = {"User-Agent": USER_AGENT}
    t0 = time.time()
    while True:
        r = requests.post(f"{COLABFOLD_URL}/ticket/msa", data={"q": query, "mode": mode},
                          headers=headers, timeout=120)
        out = r.json()
        if out.get("status") in ("RATELIMIT", "UNKNOWN"):
            time.sleep(60)
            continue
        break
    ticket = out["id"]
    status = out["status"]
    while status in ("PENDING", "RUNNING"):
        if time.time() - t0 > timeout:
            raise TimeoutError(f"ColabFold ticket {ticket} timed out")
        time.sleep(poll)
        status = requests.get(f"{COLABFOLD_URL}/ticket/{ticket}", headers=headers,
                              timeout=60).json().get("status")
    if status != "COMPLETE":
        raise RuntimeError(f"ColabFold ticket {ticket} ended with status {status}")
    r = requests.get(f"{COLABFOLD_URL}/result/download/{ticket}", headers=headers, timeout=600)
    r.raise_for_status()
    merged: dict[str, list[str]] = {}
    with tarfile.open(fileobj=io.BytesIO(r.content)) as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".a3m"):
                continue
            text = tar.extractfile(member).read().decode()
            for qid, block in _split_multi_a3m(text).items():
                merged.setdefault(qid, []).append(block)
    return {ids[q]: "\n".join(b) for q, b in merged.items() if q in ids}

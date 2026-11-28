"""mmCIF parsing: one polymer entity chain -> sequence + backbone coordinates.

Coordinates are aligned to the full SEQRES (entity) sequence via label_seq_id, so
unobserved residues are present in the sequence with mask = 0.
"""

from __future__ import annotations

import numpy as np
import gemmi

BACKBONE_ATOMS = ("N", "CA", "C", "O", "CB")


def _one_letter(names: list[str]) -> str:
    out = []
    for n in names:
        n = n.split(",")[0]  # microheterogeneity: keep the first alternative
        info = gemmi.find_tabulated_residue(n)
        if info is not None and info.is_amino_acid():
            code = info.one_letter_code.upper()
            out.append(code if code in "ARNDCQEGHILKMFPSTWYV" else "X")
        else:
            out.append("X")
    return "".join(out)


def entity_of_auth_chain(path: str, auth_chain: str) -> str | None:
    """Entity id for an author chain id (OpenProteinSet / OpenFold chain naming), from the mmCIF itself."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    model = st[0]
    chain = model.find_chain(auth_chain)
    if chain is None:
        return None
    poly = chain.get_polymer()
    if not len(poly):
        return None
    ent = st.get_entity_of(poly)
    return ent.name if ent is not None else None


def parse_entity_chain(path: str, entity_id: str) -> dict:
    """Return {'sequence', 'coords' [L,5,3], 'atom_mask' [L,5], 'chain_id', 'resolution'}.

    Uses the first model and the first chain belonging to the requested entity.
    """
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    ent = next((e for e in st.entities if e.name == str(entity_id)), None)
    if ent is None:
        raise ValueError(f"entity {entity_id} not found in {path}")
    seq = _one_letter(list(ent.full_sequence))
    L = len(seq)
    coords = np.zeros((L, len(BACKBONE_ATOMS), 3), dtype=np.float32)
    mask = np.zeros((L, len(BACKBONE_ATOMS)), dtype=np.float32)

    model = st[0]
    chain_id = None
    for sub in model.subchains():
        if sub.subchain_id() in ent.subchains:
            chain_id = sub.subchain_id()
            for res in sub:
                if res.label_seq is None or not (1 <= res.label_seq <= L):
                    continue
                i = res.label_seq - 1
                for a, name in enumerate(BACKBONE_ATOMS):
                    atom = res.find_atom(name, "*")
                    if atom is not None:
                        p = atom.pos
                        coords[i, a] = (p.x, p.y, p.z)
                        mask[i, a] = 1.0
            break
    if chain_id is None:
        raise ValueError(f"no chain instance for entity {entity_id} in {path}")
    # A residue counts as resolved only if its full N/CA/C backbone exists.
    bb = mask[:, :3].min(-1)
    mask[bb == 0] = 0.0
    return {
        "sequence": seq,
        "coords": coords,
        "atom_mask": mask,
        "chain_id": chain_id,
        "resolution": float(st.resolution or 0.0),
    }

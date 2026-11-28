"""Residue vocabularies and ideal backbone geometry."""

import numpy as np

# 20 standard amino acids in AlphaFold order, then unknown.
RESTYPES = "ARNDCQEGHILKMFPSTWYV"
RESTYPE_X = 20  # unknown residue
NUM_RESTYPES = 21  # 20 + X (sequence / target features)

# MSA alphabet: 20 aa + X + gap + mask token.
MSA_GAP = 21
MSA_MASK = 22
NUM_MSA_TOKENS = 23

AA_TO_IDX = {aa: i for i, aa in enumerate(RESTYPES)}

RESTYPE_1TO3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    "X": "UNK",
}


def sequence_to_aatype(seq: str) -> np.ndarray:
    """One-letter sequence -> int array in [0, 20]; non-standard letters map to X."""
    return np.array([AA_TO_IDX.get(c, RESTYPE_X) for c in seq.upper()], dtype=np.int64)


def msa_char_to_idx(c: str) -> int:
    if c == "-":
        return MSA_GAP
    return AA_TO_IDX.get(c.upper(), RESTYPE_X)


# Ideal backbone atom positions in the residue's local frame (Angstrom).
# Frame convention (AlphaFold2 rigid_from_3_points): origin at CA, x-axis
# along CA->C, N in the xy-plane with positive y. Values from AlphaFold2's
# rigid_group_atom_positions for alanine.
IDEAL_N = np.array([-0.525, 1.363, 0.000], dtype=np.float32)
IDEAL_CA = np.array([0.000, 0.000, 0.000], dtype=np.float32)
IDEAL_C = np.array([1.526, 0.000, 0.000], dtype=np.float32)

C_O_BOND = 1.231  # Angstrom

# Distogram / recycling binning (AlphaFold2 values).
DISTOGRAM_BINS = 64
DISTOGRAM_MIN = 2.3125
DISTOGRAM_MAX = 21.6875
RECYCLE_BINS = 15
RECYCLE_MIN = 3.25
RECYCLE_MAX = 20.75

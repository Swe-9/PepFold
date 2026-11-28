ProteinMPNN upstream: https://github.com/dauparas/ProteinMPNN @ 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57 (MIT licence, unmodified code)

Only what PepFold uses is kept: the model code (protein_mpnn_utils.py, protein_mpnn_run.py), the licence and the
vanilla v_48_020 weights (minifold/mpnn.py). Removed: training/, colab_notebooks/, outputs/, examples/, inputs/,
helper_scripts/, the CA-only and soluble weights and the other noise levels. Re-clone upstream for those.

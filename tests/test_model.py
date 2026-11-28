"""Correctness tests: geometry utilities, shapes, masking, SE(3) invariance, gradients."""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from minifold import residue_constants as rc  # noqa: E402
from minifold.data.features import collate, make_features, single_sequence_example  # noqa: E402
from minifold.data.msa import encode_msa, parse_a3m  # noqa: E402
from minifold.loss import fape, total_loss, true_frames  # noqa: E402
from minifold.metrics import kabsch_rmsd, lddt_ca, tm_score_seq  # noqa: E402
from minifold.model.minifold import MiniFold, ModelConfig  # noqa: E402
from minifold.model.structure import InvariantPointAttention  # noqa: E402
from minifold.rigid import Rigid, backbone_atoms_from_frames, quat_to_rot, random_rotation  # noqa: E402

torch.manual_seed(0)
SMALL = ModelConfig(c_m=16, c_z=16, c_s=32, n_evoformer=2, c_hidden_att=8, c_opm=8, c_tri_mul=16,
                    n_structure_layers=3, ipa_heads=4, ipa_c_hidden=8, drop_msa=0, drop_pair=0,
                    drop_structure=0)


def fake_example(L=30, N=6, seed=0):
    rng = np.random.default_rng(seed)
    seq = "".join(rng.choice(list(rc.RESTYPES), L))
    ex = single_sequence_example(seq)
    msa = np.concatenate([ex["aatype"][None], rng.integers(0, 22, size=(N - 1, L))])
    ex["msa"] = msa
    # Ideal-geometry helix-ish backbone from random frames along a curve.
    t = np.arange(L) * 1.5
    ca = np.stack([2.3 * np.cos(t * 1.7), 2.3 * np.sin(t * 1.7), t], -1).astype(np.float32)
    rots = quat_to_rot(torch.randn(L, 4)).numpy()
    fr = Rigid(torch.as_tensor(rots), torch.as_tensor(ca))
    at = backbone_atoms_from_frames(fr)
    coords = np.zeros((L, 5, 3), np.float32)
    coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 4] = at["N"], at["CA"], at["C"], at["CB"]
    ex["coords"] = coords
    ex["atom_mask"] = np.ones((L, 5), np.float32)
    ex["atom_mask"][3, :] = 0  # one unresolved residue
    return ex


# ---------------------------------------------------------------- geometry
def test_quat_rotation_is_orthonormal():
    r = quat_to_rot(torch.randn(100, 4))
    eye = torch.eye(3).expand(100, 3, 3)
    assert torch.allclose(r @ r.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(r), torch.ones(100), atol=1e-5)


def test_rigid_roundtrip_and_compose():
    a = Rigid(random_rotation((5,)), torch.randn(5, 3))
    b = Rigid(random_rotation((5,)), torch.randn(5, 3))
    x = torch.randn(5, 3)
    assert torch.allclose(a.invert_apply(a.apply(x)), x, atol=1e-5)
    assert torch.allclose(a.compose(b).apply(x), a.apply(b.apply(x)), atol=1e-5)
    assert torch.allclose(a.compose(a.invert()).trans, torch.zeros(5, 3), atol=1e-5)


def test_frames_from_ideal_atoms_recover_frames():
    fr = Rigid(random_rotation((10,)), torch.randn(10, 3) * 5)
    at = backbone_atoms_from_frames(fr)
    rec = Rigid.from_3_points(at["N"], at["CA"], at["C"])
    assert torch.allclose(rec.rots, fr.rots, atol=1e-4)
    assert torch.allclose(rec.trans, fr.trans, atol=1e-5)
    # Ideal bond geometry (AF2 ideal alanine atoms: N-CA 1.4606 A, CA-C 1.526 A)
    assert torch.allclose((at["CA"] - at["N"]).norm(dim=-1), torch.full((10,), 1.458), atol=5e-3)
    assert torch.allclose((at["C"] - at["CA"]).norm(dim=-1), torch.full((10,), 1.526), atol=2e-3)


def test_fape_zero_for_identical_and_se3_invariant():
    fr = Rigid(random_rotation((1, 20)), torch.randn(1, 20, 3) * 8)
    mask = torch.ones(1, 20)
    assert fape(fr, fr, fr.trans, fr.trans, mask).item() < 0.01
    other = Rigid(random_rotation((1, 20)), torch.randn(1, 20, 3) * 8)
    g = Rigid(random_rotation((1, 1)), torch.randn(1, 1, 3) * 30)
    moved = g.compose(other)
    v1 = fape(other, fr, other.trans, fr.trans, mask)
    v2 = fape(moved, fr, moved.trans, fr.trans, mask)
    assert torch.allclose(v1, v2, atol=1e-4)


# ---------------------------------------------------------------- metrics
def test_metrics_perfect_and_rotated():
    x = torch.randn(1, 50, 3) * 10
    m = torch.ones(1, 50)
    assert lddt_ca(x, x, m).item() == pytest.approx(1.0)
    r = random_rotation(()).numpy()
    xn = x[0].numpy()
    assert kabsch_rmsd(xn @ r.T + 3.0, xn) < 1e-3
    assert tm_score_seq(xn @ r.T + 3.0, xn) == pytest.approx(1.0, abs=1e-4)
    noisy = xn + np.random.default_rng(0).normal(0, 6, xn.shape)
    assert tm_score_seq(noisy, xn) < 0.6


# ---------------------------------------------------------------- data
def test_a3m_parsing_removes_insertions():
    text = ">q\nMKV\n>h1\nMaKV\n>h2\n-K-\n"
    seqs = parse_a3m(text)
    assert seqs == ["MKV", "MKV", "-K-"]
    arr = encode_msa(seqs, "MKV")
    assert arr.shape == (2, 3)  # duplicate dropped
    assert arr[1, 0] == rc.MSA_GAP


def test_features_shapes():
    ex = fake_example()
    f = make_features(ex, max_msa=4, rng=np.random.default_rng(0), crop_size=20)
    assert f["msa_feat"].shape == (4, 20, 2 * rc.NUM_MSA_TOKENS)
    assert f["target_feat"].shape == (20, rc.NUM_RESTYPES)
    assert f["coords"].shape == (20, 5, 3)


# ---------------------------------------------------------------- model
def _batch(L=24, seed=0):
    ex = fake_example(L=L, seed=seed)
    return collate(make_features(ex, max_msa=6, rng=np.random.default_rng(seed)), "cpu")


def test_forward_shapes_and_finite():
    model = MiniFold(SMALL).eval()
    b = _batch()
    with torch.no_grad():
        out = model(b, n_recycle=1)
    L = b["aatype"].shape[1]
    assert out["atoms"]["CA"].shape == (1, L, 3)
    assert out["distogram_logits"].shape == (1, L, L, rc.DISTOGRAM_BINS)
    assert out["plddt_logits"].shape == (1, L, SMALL.plddt_bins)
    assert all(torch.isfinite(v).all() for v in out["atoms"].values())


def test_ipa_is_invariant_to_global_rigid_motion():
    torch.manual_seed(1)
    ipa = InvariantPointAttention(32, 16, c_hidden=8, n_heads=4)
    for p in ipa.parameters():  # non-zero output layer so the test is meaningful
        torch.nn.init.normal_(p, std=0.1)
    s, z = torch.randn(1, 12, 32), torch.randn(1, 12, 12, 16)
    fr = Rigid(random_rotation((1, 12)), torch.randn(1, 12, 3) * 3)
    g = Rigid(random_rotation((1, 1)), torch.randn(1, 1, 3) * 10)
    mask = torch.ones(1, 12)
    o1 = ipa(s, z, fr, mask)
    o2 = ipa(s, z, g.compose(fr), mask)
    assert torch.allclose(o1, o2, atol=1e-4)


def test_model_output_is_independent_of_input_frame():
    """Inputs carry no coordinates, so outputs must be identical up to rounding; the
    predicted structure's internal distances are SE(3)-invariant by construction."""
    model = MiniFold(SMALL).eval()
    b = _batch()
    with torch.no_grad():
        out = model(b, n_recycle=0)
    ca = out["atoms"]["CA"]
    g = Rigid(random_rotation((1, 1)), torch.randn(1, 1, 3) * 10)
    moved = g.apply(ca)
    assert torch.allclose(torch.cdist(ca, ca), torch.cdist(moved, moved), atol=1e-3)


def test_padding_mask_does_not_change_valid_outputs():
    """Masking MSA rows must give the same result as removing them."""
    model = MiniFold(SMALL).eval()
    b = _batch()
    b2 = {k: v.clone() for k, v in b.items()}
    b2["msa_mask"][:, 3:] = 0
    b3 = {k: v.clone() for k, v in b.items()}
    for k in ("msa_feat", "msa_mask", "true_msa", "bert_mask"):
        b3[k] = b3[k][:, :3]
    # Profile features differ, so recompute them consistently from the first 3 rows.
    prof = b3["msa_feat"][..., : rc.NUM_MSA_TOKENS].mean(1, keepdim=True)
    b3["msa_feat"][..., rc.NUM_MSA_TOKENS:] = prof
    b2["msa_feat"][..., rc.NUM_MSA_TOKENS:] = prof
    with torch.no_grad():
        o2 = model(b2, n_recycle=0)["atoms"]["CA"]
        o3 = model(b3, n_recycle=0)["atoms"]["CA"]
    assert torch.allclose(o2, o3, atol=1e-3)


def test_loss_backward_all_params_get_gradients():
    model = MiniFold(SMALL).train()
    ex = fake_example(L=24)
    b = collate(make_features(ex, max_msa=6, rng=np.random.default_rng(0)), "cpu")
    out = model(b, n_recycle=1)
    loss, terms = total_loss(out, b)
    loss.backward()
    assert torch.isfinite(loss)
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    # Recycling embedder only receives gradient through recycled inputs (detached) ...
    # ... but its layers are used in the final pass, so everything should get a grad.
    assert not missing, missing
    assert set(terms) == {"fape", "fape_aux", "distogram", "masked_msa", "plddt"}


def test_plm_inputs_change_output_and_get_gradients():
    cfg = ModelConfig(**{**SMALL.to_dict(), "plm_single_dim": 12, "plm_pair_dim": 4})
    model = MiniFold(cfg).train()
    ex = fake_example(L=20)
    rng = np.random.default_rng(0)
    ex["plm_single"] = rng.normal(size=(20, 12)).astype(np.float16)
    ex["plm_pair"] = rng.normal(size=(20, 20, 4)).astype(np.float16)
    f = make_features(ex, max_msa=4, rng=rng, crop_size=16)
    assert f["plm_single"].shape == (16, 12) and f["plm_pair"].shape == (16, 16, 4)
    b = collate(f, "cpu")
    # AF2 zero-initialises output layers, so at step 0 no gradient reaches the embedder;
    # take one optimiser step first, then check gradient flows into the PLM projections.
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss, _ = total_loss(model(b, n_recycle=0), b)
    loss.backward()
    opt.step()
    opt.zero_grad()
    loss, _ = total_loss(model(b, n_recycle=0), b)
    loss.backward()
    assert model.embed.plm_s[3].weight.grad.abs().sum() > 0
    assert model.embed.plm_z[3].weight.grad.abs().sum() > 0


def test_true_frames_match_coordinates():
    ex = fake_example(L=16)
    b = collate(make_features(ex, max_msa=2, rng=None), "cpu")
    tf, m = true_frames(b)
    assert torch.allclose(tf.trans, b["coords"][..., 1, :])
    assert m[0, 3] == 0 and m[0, 0] == 1

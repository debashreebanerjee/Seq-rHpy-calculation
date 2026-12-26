"""ESM feature extraction tests with a RANDOMLY INITIALISED ESM-2 of the real
architecture (33 layers x 20 heads, tiny width).  Weights are random, so these
tests verify the code path (BOS/EOS slicing, symmetrize+APC, feature order,
windowing), not the biology.  The notebook loads the real pretrained weights."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
esm = pytest.importorskip("esm")

from rhpy_seq.esm_features import ESMAttentionFeatures, owner_window, window_plan


def tiny_extractor(max_residues=1022, window=1022, stride=511):
    from esm.model.esm2 import ESM2
    torch.manual_seed(0)
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    model = ESM2(num_layers=33, embed_dim=40, attention_heads=20, alphabet=alphabet)
    return ESMAttentionFeatures(model=model, alphabet=alphabet, device="cpu", max_residues=max_residues,
                                window=window, stride=stride)


def original_notebook_features(ex, seq):
    """Verbatim logic of esm-final.ipynb cell 9 (compute_chain_features)."""
    from esm.modules import apc, symmetrize
    _, _, tokens = ex.batch_converter([("x", seq)])
    with torch.no_grad():
        results = ex.model(tokens, need_head_weights=True, return_contacts=False)
    attention = results["attentions"][0][..., 1:-1, 1:-1]
    L = len(seq)
    pair_i, pair_j = np.triu_indices(L, k=1)
    X = np.empty((len(pair_i), 660), dtype=np.float32)
    f = 0
    for layer in range(attention.shape[0]):
        for head in range(attention.shape[1]):
            A = apc(symmetrize(attention[layer, head]))
            X[:, f] = A[pair_i, pair_j].float().numpy()
            f += 1
    return X


def test_features_identical_to_original_notebook():
    ex = tiny_extractor()
    seq = "MKTAYIAKQRQISFVKSHFSRQ"
    ref = original_notebook_features(ex, seq)
    pi, pj = np.triu_indices(len(seq), 1)
    X = ex.features_for_pairs(seq, pi, pj)
    assert X.shape == (len(pi), 660)
    assert np.allclose(X, ref, atol=1e-6, rtol=1e-5)
    # iterator gives the same values in triu order
    chunks = [c for c in ex.iter_all_pairs(seq, chunk=50) if "X" in c]
    Xi = np.concatenate([c["X"] for c in chunks])
    assert np.allclose(Xi, ref, atol=1e-6, rtol=1e-5)


def test_window_plan_and_coverage():
    w = window_plan(25, 10, 5)
    assert w[0] == (0, 10) and w[-1][1] == 25
    pi, pj = np.triu_indices(25, 1)
    own = owner_window(pi, pj, w)
    sep = pj - pi
    assert np.all(own[sep <= 10 - 5] >= 0)          # always covered
    assert np.all(own[sep >= 10] == -1)             # never covered
    ex = tiny_extractor(max_residues=10, window=10, stride=5)
    seq = "MKTAYIAKQRQISFVKSHFSRQLEE"
    got = list(ex.iter_all_pairs(seq, chunk=7))
    cov = got[-1]["coverage"]
    n = sum(len(c["pi"]) for c in got if "pi" in c)
    assert cov["pairs_covered"] == n == int((own >= 0).sum())
    assert cov["pairs_uncovered"] == int((own < 0).sum()) and cov["windowed"]
    keys = np.concatenate([c["pi"] * 100 + c["pj"] for c in got if "pi" in c])
    assert len(np.unique(keys)) == len(keys)        # each pair exactly once

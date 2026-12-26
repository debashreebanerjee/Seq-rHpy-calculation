"""ESM-2 attention features -- a faithful re-implementation of the original notebook.

Original (esm-final.ipynb, cell 9):
    results = esm_model(tokens, need_head_weights=True, return_contacts=False)
    attention = results["attentions"][0][..., 1:-1, 1:-1]          # drop BOS/EOS
    for layer in range(33): for head in range(20):
        A = apc(symmetrize(attention[layer, head]))                  # esm.modules
        X[:, layer*20 + head] = A[pair_i, pair_j]                    # np.triu_indices(L, 1)

Here the same esm.modules.symmetrize/apc are applied to all 660 maps at once
(they act on the last two dimensions independently, so the result is the same up
to float32 rounding).  Feature order: layer-major, head-minor.  Pair order:
np.triu_indices(L, k=1).

Long sequences (L > 1022): ESM-2 has 1024 positions (1022 residues + BOS/EOS).
Windows of length W (=1022) with stride S (=511) are run independently; each
pair (i, j) takes its features from exactly ONE window: the window containing
both residues whose centre is closest to (i + j)/2.  Pairs that no window
contains (sequence separation can exceed W - S) are UNCOVERED: they receive no
prediction and are counted in the coverage manifest.  Windowed features are a
distribution shift relative to training (S2 training chains are <= 1022), so
long-chain results are reported separately.  Nothing is silently truncated.
"""
from __future__ import annotations

import numpy as np


def window_plan(L: int, W: int, S: int):
    if L <= W:
        return [(0, L)]
    starts = list(range(0, L - W + 1, S))
    if starts[-1] + W < L:
        starts.append(L - W)
    return [(s, s + W) for s in starts]


def owner_window(pi, pj, windows):
    """Index of the owning window for each pair, -1 if no window contains it."""
    pi = np.asarray(pi)
    pj = np.asarray(pj)
    best = np.full(len(pi), -1, dtype=np.int32)
    best_dist = np.full(len(pi), np.inf)
    mid = 0.5 * (pi + pj)
    for k, (s, e) in enumerate(windows):
        ok = (pi >= s) & (pj < e)
        dist = np.abs(mid - 0.5 * (s + e - 1))
        upd = ok & (dist < best_dist)
        best[upd] = k
        best_dist[upd] = dist[upd]
    return best


class ESMAttentionFeatures:
    """Computes symmetrized + APC-corrected attention maps (F = layers*heads)."""

    def __init__(self, model=None, alphabet=None, model_name="esm2_t33_650M_UR50D", device=None,
                 max_residues=1022, window=1022, stride=511, fp16=False, expected_features=660):
        import torch
        import esm
        if model is None:
            model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.eval().to(self.device)
        if fp16:
            self.model = self.model.half()
        self.alphabet = alphabet
        self.batch_converter = alphabet.get_batch_converter()
        self.n_layers = int(self.model.num_layers)
        self.n_heads = int(self.model.attention_heads)
        self.n_features = self.n_layers * self.n_heads
        if expected_features is not None and self.n_features != expected_features:
            raise ValueError(f"Model gives {self.n_features} attention features, expected {expected_features}")
        self.max_residues = int(max_residues)
        self.window = int(window)
        self.stride = int(stride)
        self.model_name = model_name

    def maps(self, seq: str):
        """(F, L, L) float32 tensor on the model device, for len(seq) <= max_residues."""
        import torch
        from esm.modules import apc, symmetrize
        L = len(seq)
        if L > self.max_residues:
            raise ValueError("maps() called on a sequence longer than the ESM limit; use windows")
        _, _, tokens = self.batch_converter([("query", seq)])
        if tokens.shape[1] != L + 2:
            raise RuntimeError("Unexpected token count (BOS/EOS handling)")
        with torch.no_grad():
            out = self.model(tokens.to(self.device), need_head_weights=True, return_contacts=False)
            att = out["attentions"][0][..., 1:-1, 1:-1].float()   # (layers, heads, L, L)
            del out
            att = att.reshape(self.n_features, L, L)
            res = torch.empty_like(att)
            for k in range(0, self.n_features, self.n_heads):   # one layer at a time (memory)
                res[k:k + self.n_heads] = apc(symmetrize(att[k:k + self.n_heads]))
            del att
        return res

    @staticmethod
    def gather(maps, pi, pj) -> np.ndarray:
        import torch
        ti = torch.as_tensor(np.asarray(pi), device=maps.device, dtype=torch.long)
        tj = torch.as_tensor(np.asarray(pj), device=maps.device, dtype=torch.long)
        return maps[:, ti, tj].T.contiguous().cpu().numpy().astype(np.float32, copy=False)

    def iter_all_pairs(self, seq: str, chunk: int = 200_000):
        """Yield dicts {pi, pj, X} covering every i<j pair that some window covers.

        The final yielded item has key 'coverage' with counts.  Memory is bounded by
        one window's maps plus one chunk of features.
        """
        import torch
        L = len(seq)
        windows = window_plan(L, self.window, self.stride) if L > self.max_residues else [(0, L)]
        total = L * (L - 1) // 2
        covered = 0
        for k, (s, e) in enumerate(windows):
            m = self.maps(seq[s:e])
            li, lj = np.triu_indices(e - s, k=1)
            gi, gj = li + s, lj + s
            if len(windows) > 1:
                keep = owner_window(gi, gj, windows) == k
                li, lj, gi, gj = li[keep], lj[keep], gi[keep], gj[keep]
            for a in range(0, len(li), chunk):
                b = a + chunk
                yield {"pi": gi[a:b].astype(np.int32), "pj": gj[a:b].astype(np.int32),
                       "X": self.gather(m, li[a:b], lj[a:b])}
            covered += len(li)
            del m
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        yield {"coverage": {"L": L, "windows": windows, "pairs_total": total, "pairs_covered": covered,
                            "pairs_uncovered": total - covered, "windowed": len(windows) > 1}}

    def features_for_pairs(self, seq: str, pi, pj, maps=None) -> np.ndarray:
        """Features for an explicit set of pairs (training; requires len <= limit)."""
        if maps is None:
            maps = self.maps(seq)
        return self.gather(maps, pi, pj)

"""ESM-2 per-residue embeddings (last layer) of the evaluation chains, for the 'sequence-only neural network with
learned representations' baseline of Experiment 1.

With thousands of evaluation chains the raw 1280-d embeddings would need tens of GB, so they are reduced to 64
dimensions by a PCA fitted (no labels involved) on the residues of a random sample of evaluation chains, and stored
as float16 in shards of 500 chains (project/derived/esm_embeddings/), so an interrupted job resumes.  Chains longer
than the ESM limit are embedded in overlapping windows and averaged.  The folder is deleted after Experiment 1 when
cleanup.delete_esm_embeddings_after_use is true.
"""
from __future__ import annotations

import time

import numpy as np

N_PCA, SHARD, N_FIT_CHAINS = 64, 500, 300


def path(c):
    return c.root / "derived" / "esm_embeddings"


def _embed(model, bc, device, seq, layer, W, S):
    import torch
    from rhpy_seq.esm_features import window_plan
    L = len(seq)
    acc, cnt = None, np.zeros(L)
    for s, e in window_plan(L, W, S):
        _, _, tok = bc([("x", seq[s:e])])
        with torch.no_grad():
            r = model(tok.to(device), repr_layers=[layer])["representations"][layer][0, 1:-1]
        r = r.float().cpu().numpy()
        if acc is None:
            acc = np.zeros((L, r.shape[1]), np.float64)
        acc[s:e] += r
        cnt[s:e] += 1
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)


def run(c):
    import joblib
    from sklearn.decomposition import PCA
    d = path(c)
    d.mkdir(parents=True, exist_ok=True)
    chains = sorted(u for u in c.eval_chains() if u in c.K.seqs and len(c.K.seqs[u]) >= 1)
    W, S = int(c.cfg["ESM_WINDOW"]), int(c.cfg["ESM_STRIDE"])
    t0 = time.time()
    pca_p = d / "pca.joblib"
    if pca_p.exists():
        pca = joblib.load(pca_p)
    else:
        ex = c.extractor()
        model, bc = ex.model, ex.alphabet.get_batch_converter()
        layer = int(model.num_layers)
        rng = np.random.default_rng(int(c.S["experiments"]["seed"]))
        fit = rng.choice(chains, min(N_FIT_CHAINS, len(chains)), replace=False)
        X = np.vstack([_embed(model, bc, ex.device, c.K.seqs[u], layer, W, S) for u in fit])
        pca = PCA(n_components=min(N_PCA, X.shape[1], X.shape[0] - 1), random_state=0).fit(X)
        joblib.dump(pca, pca_p)
        c.log(f"ESM-2 embedding PCA fitted on {len(X):,} residues of {len(fit)} chains "
              f"({pca.explained_variance_ratio_.sum():.1%} variance kept)")
    from .. import parallel as PAR
    tasks = [(k // SHARD, chains[k: k + SHARD]) for k in range(0, len(chains), SHARD)
             if not (d / f"shard_{k // SHARD:04d}.npz").exists()]
    if tasks:
        w, t, _ = PAR.plan(c.S, "esm")
        PAR.run_pool(c, "esm_embeddings", PAR.t_embed, tasks, w, t, label="shards of 500 chains",
                     extra=dict(dir=str(d), pca=str(pca_p), seqs={u: c.K.seqs[u] for _, ch in tasks for u in ch}))
    c.log(f"ESM-2 embeddings of {len(chains)} chains ready ({time.time() - t0:.0f}s)")
    return dict(chains=len(chains), dims=int(pca.n_components_))


def load(c):
    d = path(c)
    shards = sorted(d.glob("shard_*.npz")) if d.exists() else []
    if not shards:
        return None
    out = {}
    for p in shards:
        with np.load(p, allow_pickle=False) as z:
            for i, u in enumerate(z["chains"]):
                out[str(u)] = z[f"e_{i}"].astype(np.float32)
    return out

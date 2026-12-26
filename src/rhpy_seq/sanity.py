"""Automatic sanity checks.  Each returns dict(check, status in {PASS, FAIL, SKIP}, detail)."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

from .chemistry import CANONICAL_ATOM_SETS
from .config import P
from .io_utils import load_npz_checked, read_json, safe_name
from .switching import (switching_weight, switching_weight_derivative, switching_weight_paper_form,
                        switching_weight_second_derivative)


def _r(name, ok, detail="", skip=False):
    return dict(check=name, status="SKIP" if skip else ("PASS" if ok else "FAIL"), detail=str(detail)[:500])


def check_switching():
    out = []
    w = switching_weight
    out.append(_r("switching: w(4.55)=1, w(4.75)=0, w(4.65)=0.5",
                  abs(w(4.55) - 1) < 1e-12 and abs(w(4.75)) < 1e-12 and abs(w(4.65) - 0.5) < 1e-12))
    d = np.linspace(3.5, 5.0, 3001)
    out.append(_r("switching: equals the literal Eq. 2 polynomial", np.allclose(w(d), switching_weight_paper_form(d), atol=1e-12)))
    out.append(_r("switching: monotone non-increasing", bool(np.all(np.diff(w(d)) <= 1e-12))))
    eps = 1e-7
    c1 = all(abs(switching_weight_derivative(x + s * eps)) <= 151 * eps for x in (4.55, 4.75) for s in (-1, 1))
    out.append(_r("switching: first derivative continuous (=0) at both boundaries", c1))
    j = switching_weight_second_derivative(4.55 + eps)
    out.append(_r("switching: second derivative jump documented (cubic is C1, not C2)",
                  abs(j + 6 / 0.2 ** 2) < 1e-3, f"w''(4.55+) = {j:.1f} vs 0 for d<4.55"))
    return out


def check_inference_isolation():
    from . import predict
    src = inspect.getsource(predict)
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[-1])
        elif isinstance(n, ast.Import):
            mods.update(a.name.split(".")[-1] for a in n.names)
    banned = {"labels", "datasets", "Bio", "PDB", "evaluate", "pipeline", "sampling", "selection"}
    bad = mods & banned
    out = [_r("inference module imports no structure/label code", not bad, f"imports: {sorted(mods)}")]
    for name in ("models", "smoothing", "atomfeat", "chemistry", "postsmooth", "probsmooth_apply"):
        mod = __import__(f"rhpy_seq.{name}", fromlist=["x"])
        t = ast.parse(inspect.getsource(mod))
        im = {(n.module or "").split(".")[-1] for n in ast.walk(t) if isinstance(n, ast.ImportFrom)}
        out.append(_r(f"inference dependency '{name}' imports no structure/label code", not (im & banned), sorted(im)))
    return out


def check_runtime_isolation(sequence, extractor, bundle, cfg):
    """Run predict_chain with the structure parser and label loader sabotaged."""
    from . import labels, predict
    orig = labels.parse_structure, labels.chain_label_arrays
    def boom(*a, **k):
        raise RuntimeError("structure access attempted during inference")
    labels.parse_structure = labels.chain_label_arrays = boom
    try:
        r1, a1, _ = predict.predict_chain(sequence, extractor, bundle, cfg)
        r2, a2, _ = predict.predict_chain(sequence, extractor, bundle, cfg)
        same = all(np.array_equal(r1[k], r2[k], equal_nan=True) for k in r1) and a1.equals(a2)
        return [_r("inference runs with structure parsing disabled", True),
                _r("inference is reproducible (two identical runs)", same)]
    except Exception as exc:
        return [_r("inference runs with structure parsing disabled", False, exc)]
    finally:
        labels.parse_structure, labels.chain_label_arrays = orig


def check_leakage(cfg):
    a = read_json(P(cfg, "datasets", "leakage_audit.json"))
    if a is None:
        return [_r("leakage audit present", False, "missing", skip=True)]
    bad = {k: v for k, v in a["checks"].items() if (k.startswith("pdb_overlap") or k.startswith("exact_sequence")) and v}
    out = [_r("no PDB / exact-sequence overlap between S2 splits and S4", not bad, a["checks"])]
    cl = {k: v for k, v in a["checks"].items() if k.startswith("cluster_overlap")}
    out.append(_r("no sequence-cluster overlap between S2 splits", not any(cl.values()), f"{cl} ({a.get('similarity_method')})"))
    return out


def check_training_used_only_s2(cfg, s4):
    st = P(cfg, "esm_features", "train_pass_status.csv")
    if not st.exists():
        return [_r("training chains are S2 fit/calibration only", False, "no train status", skip=True)]
    tr = pd.read_csv(st)
    split = pd.read_csv(P(cfg, "datasets", "s2_split.csv"))
    allowed = set(split[split.split.isin(["fit", "calibration"])].chain_uid)
    s4_uids, s4_pdbs = set(s4.chain_uid), set(s4.pdb_id.dropna())
    used = set(tr.chain_uid)
    ok = used <= allowed and not (used & s4_uids) and not ({u.split("_")[0] for u in used} & s4_pdbs)
    sel = read_json(P(cfg, "models", "final", "frozen_selection.json"))
    flag = sel is not None and sel.get("s4_used_for_any_decision") is False
    return [_r("training chains are S2 fit/calibration only (no S4 IDs)", ok, f"{len(used)} chains"),
            _r("frozen selection certifies S4 unused", flag)]


def check_feature_dims(extractor, bundle):
    out = [_r("ESM attention features = 660", extractor is not None and extractor.n_features == 660,
              getattr(extractor, "n_features", None), skip=extractor is None)]
    out.append(_r("residue models expect 660 features", bundle["residue_model"].n_features == 660 and
                  bundle["baseline_A"].n_features == 660))
    am = bundle["atom_model"]
    if am is not None:
        exp = {"D1": 8, "D2": 8 + bundle["pca"].n_components_, "D792": 792}[am.layout]
        nf = am.multi.n_features_in_ if am.multi is not None else am.m25.n_features_in_
        out.append(_r(f"atom model {am.name} feature dimension = documented schema ({exp})", nf == exp, nf))
    return out


def check_manifest(cfg, s4):
    p = P(cfg, "s4_neighbourlists", "S4_prediction_coverage.csv")
    if not p.exists():
        return [_r("coverage manifest covers every S4 record", False, "missing", skip=True)]
    cov = pd.read_csv(p)
    ok = len(cov) == len(s4) and set(cov.record_index) == set(s4.record_index) and cov.status.notna().all()
    return [_r("coverage manifest has one row per S4 FASTA record, each with a status", ok,
               f"{len(cov)} rows for {len(s4)} records; {cov.status.value_counts().to_dict()}")]


def check_exports(cfg, max_parts=3, groups_df=None):
    from .rhpy_interface import group_lookup, provisional_groups
    out = []
    cdir = P(cfg, "s4_neighbourlists", "S4_weighted_neighbours_parts")
    parts = sorted(cdir.glob("*.parquet"))[:max_parts]
    if not parts:
        return [_r("exported pair files", False, "none found", skip=True)]
    if groups_df is None:
        # HPC fix: use the SAME group table as export.export_all (MENV functional groups, or FUNCTIONAL_GROUPS_CSV);
        # the old provisional backbone/side-chain split made this check fail on correct exports
        if cfg.get("FUNCTIONAL_GROUPS_CSV"):
            groups_df = pd.read_csv(cfg["FUNCTIONAL_GROUPS_CSV"])
        else:
            from .menv_tables import GROUPS
            groups_df = pd.DataFrame([dict(residue=a, group_id=f"{g}_{code}", atoms=";".join(atoms))
                                      for a, gl in GROUPS.items() for g, code, atoms in gl])
    gmap = group_lookup(groups_df)
    for p in parts:
        df = pd.read_parquet(p)
        if df.empty:
            continue
        valid = all(a in CANONICAL_ATOM_SETS.get(r, ()) for r, a in zip(df.res_i_aa, df.atom_i)) and \
            all(a in CANONICAL_ATOM_SETS.get(r, ()) for r, a in zip(df.res_j_aa, df.atom_j))
        out.append(_r(f"{p.name}: every atom name valid for its residue", valid))
        probs = df[["p_inner_0_4p55", "p_transition_4p55_4p75", "p_outside", "p_le_4p75", "expected_switch_weight"]].to_numpy()
        out.append(_r(f"{p.name}: probabilities/weights finite and in [0,1]",
                      np.isfinite(probs).all() and (probs >= -1e-6).all() and (probs <= 1 + 1e-6).all()))
        s = df.p_inner_0_4p55 + df.p_transition_4p55_4p75 + df.p_outside
        if "strip_conditional_weight" in df.columns:
            sc = df.strip_conditional_weight.to_numpy(dtype=np.float64)
            out.append(_r(f"{p.name}: strip-conditional weights in [0,1]",
                          bool(np.isfinite(sc).all() and (sc >= 0).all() and (sc <= 1).all())))
        out.append(_r(f"{p.name}: class probabilities sum to 1", np.allclose(s, 1, atol=1e-5), float(np.abs(s - 1).max())))
        out.append(_r(f"{p.name}: nested P(d<=4.55) <= P(d<=4.75)", bool((df.p_inner_0_4p55 <= df.p_le_4p75 + 1e-6).all())))
        inter = df.pair_scope == "inter_residue"
        out.append(_r(f"{p.name}: inter-residue rows have res_i < res_j; intra rows res_i == res_j",
                      bool((df.res_i_idx0[inter] < df.res_j_idx0[inter]).all() and
                           (df.res_i_idx0[~inter] == df.res_j_idx0[~inter]).all())))
        out.append(_r(f"{p.name}: no self contacts, no duplicate pairs",
                      bool((df.atom_i_uid != df.atom_j_uid).all()) and df.pair_id.is_unique))
        same = ~inter & np.array([gmap.get((a, x)) == gmap.get((a, y)) for a, x, y in zip(df.res_i_aa, df.atom_i, df.atom_j)], dtype=bool)
        out.append(_r(f"{p.name}: no same-functional-group (intragroup) pairs", not same.any(), int(same.sum())))
        ok_ids = all(u.startswith(c + "|") for u, c in zip(df.atom_i_uid, df.chain_uid))
        out.append(_r(f"{p.name}: pair identifiers refer to atoms of the same chain", ok_ids))
        out.append(_r(f"{p.name}: interaction scope is intrachain only", bool((df.interaction_scope == "intrachain").all())))
    a_parts = sorted(P(cfg, "s4_neighbourlists", "S4_neighbours_0_to_4p55_parts").glob("*.parquet"))[:max_parts]
    b_parts = sorted(P(cfg, "s4_neighbourlists", "S4_neighbours_4p55_to_4p75_parts").glob("*.parquet"))[:max_parts]
    if a_parts and b_parts:
        A = set(pd.concat([pd.read_parquet(x) for x in a_parts]).pair_id)
        Bs = set(pd.concat([pd.read_parquet(x) for x in b_parts]).pair_id)
        out.append(_r("Files A and B are mutually exclusive", not (A & Bs), len(A & Bs)))
    d_parts = sorted(P(cfg, "s4_neighbourlists", "S4_atomwise_neighbourlist_parts").glob("*.parquet"))[:1]
    if d_parts:
        D = pd.read_parquet(d_parts[0])
        edges = set()
        for u, nb in zip(D.atom_uid, D.neighbour_atom_uids.fillna("")):
            for v in str(nb).split(";"):
                if v:
                    edges.add((u, v))
        sym = all((v, u) in edges for u, v in edges)
        out.append(_r("File D adjacency is symmetric", sym, f"{len(edges)} directed edges"))
    return out


def check_residue_predictions(cfg, s4, n=25):
    out = []
    bad_seq = bad_prob = bad_nest = 0
    checked = 0
    for r in s4.head(n).itertuples():
        z = load_npz_checked(P(cfg, "s4_test_results", "predictions", f"{safe_name(r.chain_uid)}.npz"))
        if z is None:
            continue
        checked += 1
        bad_seq += str(z["sequence"]) != r.sequence
        c25, c45 = z["c25"].astype(np.float64), z["c45"].astype(np.float64)
        m = np.isfinite(c45)
        bad_prob += int(((c25[m] < 0) | (c25[m] > 1) | (c45[m] < 0) | (c45[m] > 1)).any())
        bad_nest += int((c25[m] > c45[m] + 1e-3).any())  # float16 storage tolerance
    out.append(_r("prediction files keep the FASTA sequence (ID mapping intact)", checked > 0 and bad_seq == 0, f"{checked} checked"))
    out.append(_r("residue probabilities finite in [0,1]", checked > 0 and bad_prob == 0))
    out.append(_r("residue nested constraint P(<=4.55) <= P(<=4.75)", checked > 0 and bad_nest == 0))
    return out


def check_bundle_reload(cfg, extractor, sequence):
    from .predict import load_bundle, predict_chain
    p = P(cfg, "models", "final", "frozen_bundle.joblib")
    if not p.exists():
        return [_r("frozen bundle reloads and reproduces predictions", False, "missing", skip=True)]
    b1, b2 = load_bundle(p), load_bundle(p)
    r1, a1, _ = predict_chain(sequence, extractor, b1, cfg)
    r2, a2, _ = predict_chain(sequence, extractor, b2, cfg)
    same = np.array_equal(r1["c45"], r2["c45"], equal_nan=True) and a1.equals(a2)
    return [_r("frozen bundle reloads and reproduces predictions", same)]


def check_posthoc_synthetic():
    """Post-prediction rHpy1 smoothing on a hand-made table (no files needed)."""
    from .postsmooth import atom_counts, check_smoothed, midpoint_weight, rhpy1_weights, smooth_neighbour_table
    out = []
    reg = np.array([1, 2, 0, 2, 1])
    w = rhpy1_weights(reg, "wbar", wbar=0.47)
    out.append(_r("post-hoc: inner weight 1, strip weight wbar, outside 0",
                  np.allclose(w, [1, 0.47, 0, 0.47, 1])))
    out.append(_r("post-hoc: midpoint strip weight w(4.65) = 0.5 (cubic and quintic)",
                  abs(midpoint_weight("charmm_cubic") - 0.5) < 1e-12 and abs(midpoint_weight("quintic_c2") - 0.5) < 1e-12))
    out.append(_r("post-hoc: hard_4p55 / hard_4p75 reproduce the unsmoothed counts",
                  np.allclose(rhpy1_weights(reg, "hard_4p55"), [1, 0, 0, 0, 1]) and
                  np.allclose(rhpy1_weights(reg, "hard_4p75"), [1, 1, 0, 1, 1])))
    d = np.array([3.9, 4.60, 5.0, 4.70, 4.1])
    out.append(_r("post-hoc: 'exact' mode equals the structural truth (1 inside, w(d) in strip)",
                  np.allclose(rhpy1_weights(reg, "exact", distance=d), np.where(d <= 4.55, 1.0, switching_weight(d)) * (reg > 0))))
    A = pd.DataFrame(dict(pair_id=["p1", "p2"], atom_i_uid=["a", "a"], atom_j_uid=["b", "c"]))
    B = pd.DataFrame(dict(pair_id=["p3"], atom_i_uid=["b"], atom_j_uid=["c"], strip_conditional_weight=[0.3]))
    sm = smooth_neighbour_table(A, B, "conditional", wbar=0.47)
    ck = check_smoothed(sm, len(A), len(B))
    out.append(_r("post-hoc: smoothed table passes its own checks", all(ck.values()), ck))
    cnt = atom_counts(sm, atoms=pd.DataFrame(dict(atom_uid=["a", "b", "c", "z"]))).set_index("atom_uid")
    out.append(_r("post-hoc: per-atom smoothed count = n_inner + sum(strip weights); zero-neighbour atom kept",
                  np.allclose(cnt.rhpy1_smoothed_count.loc[["a", "b", "c", "z"]], [2, 1.3, 1.3, 0])))
    return out


def check_posthoc_outputs(cfg, max_parts=3):
    from .export import FILE_NAMES
    from .postsmooth import FILE_G, FILE_H, check_smoothed
    nb = P(cfg, "s4_neighbourlists")
    gp = sorted((nb / f"{FILE_G}_parts").glob("*.parquet"))[:max_parts]
    if not gp:
        return [_r("post-hoc smoothed S4 files (G/H)", False, "none found", skip=True)]
    out = []
    for g in gp:
        k = g.stem.split("_part")[-1]
        G = pd.read_parquet(g)
        A = pd.read_parquet(nb / f"{FILE_NAMES['A']}_parts" / f"{FILE_NAMES['A']}_part{k}.parquet")
        Bf = pd.read_parquet(nb / f"{FILE_NAMES['B']}_parts" / f"{FILE_NAMES['B']}_part{k}.parquet")
        ck = check_smoothed(G, len(A), len(Bf))
        out.append(_r(f"{g.name}: inner=1, strip in [0,1], rows = File A + File B, no duplicates", all(ck.values()), ck))
        H = pd.read_parquet(nb / f"{FILE_H}_parts" / f"{FILE_H}_part{k}.parquet")
        okc = np.allclose(H.rhpy1_smoothed_count, H.n_inner_neighbours + H.sum_strip_weights)
        out.append(_r(f"{FILE_H}_part{k}: smoothed count = n_inner + sum of strip weights", okc))
    return out


def check_probabilistic_smoothing_math():
    from scipy.integrate import quad
    from .probsmooth_apply import bin_integrated_weights, bin_of_strip_weight
    from .switching import transition_bin_of_distance
    out = []
    wk = bin_integrated_weights(4, "charmm_cubic")
    out.append(_r("prob. smoothing: bin-integrated weights = 121/128, 87/128, 41/128, 7/128",
                  np.allclose(wk, np.array([121, 87, 41, 7]) / 128, atol=1e-15), list(map(float, wk))))
    num = [quad(lambda d: float(switching_weight(d)), 4.55 + 0.05 * k, 4.60 + 0.05 * k)[0] / 0.05 for k in range(4)]
    out.append(_r("prob. smoothing: closed-form bin weights equal numerical integration", np.allclose(wk, num, atol=1e-10)))
    out.append(_r("prob. smoothing: cubic boundary values w(4.55)=1, w(4.75)=0, w(4.65)=0.5",
                  float(switching_weight(4.55)) == 1.0 and float(switching_weight(4.75)) == 0.0 and
                  abs(float(switching_weight(4.65)) - 0.5) < 1e-12))
    d = np.random.default_rng(0).uniform(4.5501, 4.7499, 5000)
    out.append(_r("prob. smoothing: strip bin from w(d) equals bin from d",
                  np.array_equal(bin_of_strip_weight(switching_weight(d)), transition_bin_of_distance(d, 4))))
    return out


def check_probabilistic_smoothing_outputs(cfg, max_parts=2):
    from .io_utils import read_json
    from .probsmooth_apply import FILES
    out = []
    js = read_json(P(cfg, "models", "final", "probabilistic_smoothing.json"), {}) or {}
    if js:
        out.append(_r("prob. smoothing frozen on S2 only (s4_used_for_any_decision is False, leakage checked)",
                      js.get("s4_used_for_any_decision") is False and (js.get("leakage") or {}).get("checked") is True))
    O = P(cfg, "s4_probabilistic_smoothing")
    parts = sorted((O / f"{FILES['A']}_parts").glob("*.parquet"))[:max_parts]
    if not parts:
        return out + [_r("probabilistic smoothing S4 outputs", False, "none yet", skip=True)]
    for pa_ in parts:
        k = pa_.stem.split("_part")[-1]
        T = {f: pd.read_parquet(O / f"{n}_parts" / f"{n}_part{k}.parquet") for f, n in FILES.items()}
        A, B, C, D, E = (T[f] for f in "ABCDE")
        q = C[[c for c in C.columns if c.startswith("q_bin")]].to_numpy()
        out.append(_r(f"part {k}: inner weights exactly 1.0", bool((A.rhpy1_weight == 1.0).all())))
        out.append(_r(f"part {k}: strip weights in [0,1]", bool(B.rhpy1_weight.between(0, 1).all())))
        out.append(_r(f"part {k}: conditional bin probabilities sum to 1",
                      bool(len(q) == 0 or np.abs(q.sum(1) - 1).max() < 1e-9)))
        out.append(_r(f"part {k}: inner and strip hard lists disjoint; File D = A + B",
                      not (set(A.pair_id) & set(B.pair_id)) and len(D) == len(A) + len(B)))
        out.append(_r(f"part {k}: File E weighted count = n_inner + sum of strip weights",
                      bool(np.allclose(E.rhpy1_weighted_count, E.n_inner_neighbours + E.sum_strip_weights))))
        if len(A):
            uid = A.chain_uid.iloc[0]
            from .io_utils import safe_name
            src = pd.read_parquet(P(cfg, "s4_neighbourlists", "chains", f"{safe_name(uid)}.parquet"))
            same = (int((src.region == 1).sum()) == int((A.chain_uid == uid).sum()) and
                    int((src.region == 2).sum()) == int((B.chain_uid == uid).sum()) and
                    np.array_equal(np.sort(src.p_in[src.region == 1].to_numpy(np.float64)),
                                   np.sort(A.p_inner_le_4p55[A.chain_uid == uid].to_numpy(np.float64))))
            out.append(_r(f"part {k}: original hard contact assignments and probabilities unchanged ({uid})", same))
    return out


def run_all(cfg, s4, extractor=None, bundle=None, sample_sequence=None):
    rows = check_switching() + check_inference_isolation() + check_leakage(cfg)
    rows += check_training_used_only_s2(cfg, s4)
    if bundle is not None:
        rows += check_feature_dims(extractor, bundle)
        if extractor is not None and sample_sequence:
            rows += check_runtime_isolation(sample_sequence, extractor, bundle, cfg)
            rows += check_bundle_reload(cfg, extractor, sample_sequence)
    rows += check_residue_predictions(cfg, s4)
    rows += check_manifest(cfg, s4)
    rows += check_exports(cfg)
    rows += check_posthoc_synthetic() + check_posthoc_outputs(cfg)
    rows += check_probabilistic_smoothing_math() + check_probabilistic_smoothing_outputs(cfg)
    df = pd.DataFrame(rows)
    df.to_csv(P(cfg, "reports", "sanity_checks.csv"), index=False)
    return df

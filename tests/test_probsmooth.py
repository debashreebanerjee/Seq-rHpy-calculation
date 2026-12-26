"""Unit tests for the probabilistic strip smoothing and the resume safety layer.

A synthetic project (fake S4 prediction files written exactly in the format of predict.s4_predict,
tiny LightGBM models) is built in a temp folder, so these tests need no GPU, no ESM and no Drive."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from rhpy_seq import config, probsmooth_apply as pa, resume
from rhpy_seq.atomfeat import enumerate_atom_pairs_for_residue_pairs, intra_residue_atom_pairs
from rhpy_seq.chemistry import build_chain_atom_table
from rhpy_seq.io_utils import atomic_savez, atomic_to_parquet, atomic_write_json, safe_name, sha256_file
from rhpy_seq.models import assign_regions, fit_multiclass, fit_regressor
from rhpy_seq.predict import prediction_signatures
from rhpy_seq.switching import switching_weight, switching_weight_derivative, transition_bin_of_distance

# ----------------------------------------------------------------------------- math


def test_cubic_switching_boundary_values_and_shape():
    assert float(switching_weight(4.55)) == 1.0
    assert float(switching_weight(4.75)) == 0.0
    assert float(switching_weight(4.40)) == 1.0 and float(switching_weight(4.90)) == 0.0
    assert float(switching_weight(4.65)) == pytest.approx(0.5, abs=1e-12)
    assert abs(float(switching_weight_derivative(4.55 + 1e-9))) < 1e-6
    assert abs(float(switching_weight_derivative(4.75 - 1e-9))) < 1e-6
    d = np.linspace(4.55, 4.75, 1001)
    assert np.all(np.diff(switching_weight(d)) <= 0)               # monotonically decreasing


def test_paper_form_equals_fixed_cutoff_cubic():
    rm, re = 4.55, 4.75
    for r in np.linspace(4.5501, 4.7499, 50):
        paper = (re - r) ** 2 * (re + 2 * r - 3 * rm) / (re - rm) ** 3
        assert float(switching_weight(r)) == pytest.approx(paper, abs=1e-12)


def test_bin_integrated_weights_exact_and_numeric():
    wk = pa.bin_integrated_weights(4, "charmm_cubic")
    assert np.allclose(wk, np.array([121, 87, 41, 7]) / 128, atol=1e-15)
    for kind in ("charmm_cubic", "quintic_c2"):
        wk = pa.bin_integrated_weights(4, kind)
        num = [quad(lambda d: float(switching_weight(d, kind=kind)), 4.55 + 0.05 * k, 4.60 + 0.05 * k)[0] / 0.05
               for k in range(4)]
        assert np.allclose(wk, num, atol=1e-10)
        assert wk.mean() == pytest.approx(0.5, abs=1e-12)          # strip average of w
        assert np.all(np.diff(wk) < 0)


def test_bin_from_weight_matches_bin_from_distance_and_inversion():
    d = np.random.default_rng(1).uniform(4.5501, 4.7499, 20000)
    assert np.array_equal(pa.bin_of_strip_weight(switching_weight(d)), transition_bin_of_distance(d, 4))
    assert np.allclose(pa.invert_strip_weight(switching_weight(d)), d, atol=1e-6)


def test_post_features_shape_and_float32_rounding():
    F = pa.post_features([0, 5], [9, 30], [1, 7], [0.1, 0.0], [0.2, 0.0], [0.3, 0.5], [0.6, 0.7], [0.25, 0.0])
    assert F.shape == (2, len(pa.FEATURE_NAMES)) and F.dtype == np.float32
    assert np.isnan(F[1, pa.FEATURE_NAMES.index("frac_inner")])        # p_le = 0
    assert np.isnan(F[1, pa.FEATURE_NAMES.index("ew_strip_implied")])  # p_tr = 0
    a = pa.post_features([0], [9], [1], [np.float64(0.1234567891)], [0.2], [0.3], [0.6], [0.3])
    b = pa.post_features([0], [9], [1], [np.float32(0.1234567891)], [0.2], [0.3], [0.6], [0.3])
    assert np.array_equal(a, b)                                          # S2 (float64) == S4 (float32) inputs


# ----------------------------------------------------------------------------- tiny models


def _tiny_models(seed=0):
    rng = np.random.default_rng(seed)
    n = 600
    F = pa.post_features(rng.integers(0, 167, n), rng.integers(0, 167, n), rng.integers(1, 30, n),
                         rng.uniform(0, .5, n), rng.uniform(0, .5, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n),
                         rng.uniform(0, 1, n))
    y = rng.integers(0, 4, n)
    params = dict(n_estimators=5, num_leaves=4, learning_rate=0.1, min_child_samples=5)
    mD = fit_multiclass(F, y, np.ones(n), params, 0, 1, categorical=pa.CATEGORICAL)
    D = pa.StripBinModel(mD, 4, temperature=1.3, marginal=np.full(4, .25))
    w = rng.uniform(0, 1, n)
    B = pa.StripWeightRegressor(fit_regressor(F, w, np.ones(n), params, 0, 1, categorical=pa.CATEGORICAL))
    return F, D, B


def test_strip_bin_model_probabilities_sum_to_one_and_temperature():
    F, D, _ = _tiny_models()
    q = D.predict_q(F)
    assert q.shape == (len(F), 4) and np.all(q >= 0) and np.allclose(q.sum(1), 1)
    hot, cold = D.predict_q(F, temperature=0.5), D.predict_q(F, temperature=5.0)
    ent = lambda p: -(p * np.log(p)).sum(1).mean()   # noqa: E731
    assert ent(cold) > ent(q) > ent(hot)                                  # T > 1 flattens


# ----------------------------------------------------------------------------- synthetic project

SEQS = {"1AAA_A": "MKTAYIAKQR", "1AAA_B": "GSHMW", "2BBB_A": "ACDEFGHIKL", "3CCC_A": "W", "4DDD_A": "MKV"}


def _make_project(tmp_path, kind="current_v2", seed=0):
    cfg = config.make_config(tmp_path / "proj", "smoke", SHARD_CHAINS=2, N_JOBS=1)
    cfg["RUN_SIGNATURE"] = "testsig"
    bpath = config.P(cfg, "models", "final", "frozen_bundle.joblib")
    bpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"dummy": "contact bundle"}, bpath)
    contact_sha = sha256_file(bpath)
    current, accepted = prediction_signatures(cfg, contact_sha)
    legacy = [s for s, k in accepted.items() if k == "legacy_v1"][0]
    sig = {"current_v2": current, "legacy_v1": legacy, "other": "somethingelse"}[kind]
    rng = np.random.default_rng(seed)
    rows = []
    for k, (uid, seq) in enumerate(SEQS.items()):
        rows.append(dict(record_index=k, header=uid, chain_uid=uid, pdb_id=uid[:4], chain_id=uid[5:], sequence=seq,
                         length=len(seq), canonical=True))
        tab = build_chain_atom_table(seq)
        L = len(seq)
        ri, rj = np.triu_indices(L, 1)
        near = (rj - ri) <= 3
        kk, a, b = enumerate_atom_pairs_for_residue_pairs(ri[near], rj[near], tab["res_atom_start"], tab["res_atom_count"])
        ik, ia, ib = intra_residue_atom_pairs(tab["res_atom_start"], tab["res_atom_count"])
        A = np.r_[a, ia].astype(np.int32)
        Bv = np.r_[b, ib].astype(np.int32)
        scope = np.r_[np.zeros(len(a)), np.ones(len(ia))].astype(np.int8)
        p_in = rng.uniform(0, 0.8, len(A))
        p_tr = rng.uniform(0, 1, len(A)) * (1 - p_in)
        df = pd.DataFrame(dict(scope=scope, atom_i=A, atom_j=Bv,
                               res_c25=np.where(scope == 0, rng.uniform(0, 1, len(A)), np.nan).astype(np.float32),
                               res_c45=np.where(scope == 0, rng.uniform(0, 1, len(A)), np.nan).astype(np.float32),
                               p_in=p_in.astype(np.float32), p_tr=p_tr.astype(np.float32),
                               ew=(p_in + 0.47 * p_tr).astype(np.float32)))
        df = df[(df.p_in + df.p_tr) >= 0.01].reset_index(drop=True)
        df["region"] = assign_regions(df.p_in.to_numpy(), df.p_tr.to_numpy(), 0.5, 0.25)
        stem = safe_name(uid)
        pdir, cdir = config.P(cfg, "s4_test_results", "predictions"), config.P(cfg, "s4_neighbourlists", "chains")
        atomic_savez(pdir / f"{stem}.npz", c25=np.zeros(1, np.float16), c45=np.zeros(1, np.float16),
                     signature=np.asarray(sig), chain_uid=np.asarray(uid), sequence=np.asarray(seq))
        atomic_to_parquet(df, cdir / f"{stem}.parquet")
        atomic_write_json(pdir / f"{stem}.meta.json", {"status": "ok"})
    s4 = pd.DataFrame(rows)
    _, D, B = _tiny_models(seed)
    tab = pd.DataFrame([dict(ra_lo=0, ra_hi=1, n_strip=3, q1=.1, q2=.2, q3=.3, q4=.4, w_cond_mean=.33)])
    PS = dict(version=pa.PS_VERSION, n_bins=4, bin_weights_analytic=list(pa.bin_integrated_weights(4)), wbar_A=0.47,
              D=D, B=B, intra_table=tab, intra_marginal_q=np.full(4, .25), selected_method="D",
              contact_bundle_sha256=contact_sha, s4_used_for_any_decision=False)
    joblib.dump(PS, pa.ps_bundle_path(cfg))
    return cfg, s4


def _read_all(cfg):
    O = config.P(cfg, "s4_probabilistic_smoothing")
    return {f: pd.concat([pd.read_parquet(p) for p in sorted((O / f"{n}_parts").glob("*.parquet"))], ignore_index=True)
            for f, n in pa.FILES.items()}


def _hash_tree(paths):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def test_outputs_weight_rules_and_disjoint_lists(tmp_path):
    cfg, s4 = _make_project(tmp_path)
    pa.process_completed_chains(cfg, lambda *a: None, s4)
    T = _read_all(cfg)
    A, B, C, D, E = (T[f] for f in "ABCDE")
    assert len(A) and len(B)
    assert (A.rhpy1_weight == 1.0).all()                                      # inner exactly 1, never * probability
    assert B.rhpy1_weight.between(0, 1).all()
    q = C[[f"q_bin{k}" for k in range(1, 5)]].to_numpy()
    assert np.allclose(q.sum(1), 1)
    wk = C[[f"w_bin{k}" for k in range(1, 5)]].iloc[0].to_numpy()
    assert np.allclose(C.E_w_strip_D_bins, np.clip(q @ wk, 0, 1))
    assert np.allclose(C.final_expected_switch_weight, C.E_w_strip_D_bins)   # selected method D
    assert not (set(A.pair_id) & set(B.pair_id))
    assert set(D.pair_id) == set(A.pair_id) | set(B.pair_id) and len(D) == len(A) + len(B)
    assert (D.interaction_scope == "intrachain").all()
    n_atoms = sum(len(build_chain_atom_table(s)["res_idx"]) for s in SEQS.values())
    assert len(E) == n_atoms                                                  # every atom, also 0 neighbours
    assert np.allclose(E.rhpy1_weighted_count, E.n_inner_neighbours + E.sum_strip_weights)
    soft = C.expected_contribution_all_classes
    assert np.allclose(soft, np.clip(C.p_inner_le_4p55 + C.p_strip_4p55_4p75 * C.final_expected_switch_weight, 0, 1))


def test_hard_contact_predictions_unchanged_and_files_untouched(tmp_path):
    cfg, s4 = _make_project(tmp_path)
    src = sorted(config.P(cfg, "s4_neighbourlists", "chains").glob("*.parquet")) + \
        sorted(config.P(cfg, "s4_test_results", "predictions").glob("*"))
    before = _hash_tree(src)
    pa.process_completed_chains(cfg, lambda *a: None, s4)
    assert _hash_tree(src) == before
    T = _read_all(cfg)
    for uid in SEQS:
        st = pd.read_parquet(config.P(cfg, "s4_neighbourlists", "chains", f"{safe_name(uid)}.parquet"))
        a = T["A"][T["A"].chain_uid == uid]
        b = T["B"][T["B"].chain_uid == uid]
        assert len(a) == int((st.region == 1).sum()) and len(b) == int((st.region == 2).sum())
        assert np.array_equal(np.sort(a.p_inner_le_4p55.to_numpy()), np.sort(st.p_in[st.region == 1].to_numpy(np.float64)))


def test_interrupted_and_resumed_equals_uninterrupted(tmp_path):
    cfg, s4 = _make_project(tmp_path)
    pa.process_completed_chains(cfg, lambda *a: None, s4)
    full = _read_all(cfg)
    import shutil
    shutil.rmtree(config.P(cfg, "s4_probabilistic_smoothing"))
    config.P(cfg, "s4_probabilistic_smoothing").mkdir()
    pa.process_completed_chains(cfg, lambda *a: None, s4, max_shards=1)       # "disconnect"
    cfg2 = config.make_config(cfg["PROJECT_ROOT"], "smoke", SHARD_CHAINS=2, N_JOBS=1)   # "restart"
    pa.process_completed_chains(cfg2, lambda *a: None, s4)
    res = _read_all(cfg2)
    for f in full:
        pd.testing.assert_frame_equal(full[f], res[f])
    idx = config.P(cfg, "s4_probabilistic_smoothing", "INDEX_probabilistic_smoothing.csv").read_text()
    pa.process_completed_chains(cfg2, lambda *a: None, s4)                     # nothing changed
    assert idx == config.P(cfg, "s4_probabilistic_smoothing", "INDEX_probabilistic_smoothing.csv").read_text()
    zips = pa.zip_outputs(cfg2, lambda *a: None)
    assert len(zips) == 5


def test_new_chains_are_added_incrementally(tmp_path):
    cfg, s4 = _make_project(tmp_path)
    missing = config.P(cfg, "s4_neighbourlists", "chains", f"{safe_name('4DDD_A')}.parquet")
    keep = missing.read_bytes()
    missing.unlink()                                                           # chain not predicted yet
    pa.process_completed_chains(cfg, lambda *a: None, s4)
    assert "4DDD_A" not in set(_read_all(cfg)["E"].chain_uid)
    missing.write_bytes(keep)                                                  # prediction finished later
    pa.process_completed_chains(cfg, lambda *a: None, s4)
    assert "4DDD_A" in set(_read_all(cfg)["E"].chain_uid)


@pytest.mark.parametrize("kind,reused", [("current_v2", True), ("legacy_v1", True), ("other", False)])
def test_prediction_file_versions(tmp_path, kind, reused):
    cfg, s4 = _make_project(tmp_path, kind=kind)
    comp = resume.completed_s4_chains(cfg, s4, sha256_file(config.P(cfg, "models", "final", "frozen_bundle.joblib")))
    ok = comp.status.isin(pa.REUSABLE_PREDICTION_KINDS)
    assert ok.all() == reused and (ok.any() == reused)


def test_existing_frozen_bundle_is_never_refrozen(tmp_path):
    from rhpy_seq.selection import existing_frozen_selection, select_and_freeze
    cfg = config.make_config(tmp_path / "p", "smoke")
    final = config.P(cfg, "models", "final")
    final.mkdir(parents=True, exist_ok=True)
    joblib.dump({"x": 1}, final / "frozen_bundle.joblib")
    sha = sha256_file(final / "frozen_bundle.joblib")
    atomic_write_json(final / "frozen_selection.json", {"bundle_sha256": sha, "run_signature": "abc"})
    assert select_and_freeze(cfg, lambda *a: None)["bundle_sha256"] == sha      # returns without re-freezing
    assert sha256_file(final / "frozen_bundle.joblib") == sha
    atomic_write_json(final / "frozen_selection.json", {"bundle_sha256": "different"})
    with pytest.raises(RuntimeError):
        existing_frozen_selection(cfg, lambda *a: None)


def test_adopt_saved_signature_v1_v2_and_mismatch(tmp_path):
    from rhpy_seq.io_utils import signature_of
    cfg = config.make_config(tmp_path / "p", "smoke")
    split = pd.DataFrame(dict(chain_uid=["A_1", "B_1"], split=["fit", "validation"]))
    split.to_csv(config.P(cfg, "datasets", "s2_split.csv"), index=False)
    final = config.P(cfg, "models", "final")
    final.mkdir(parents=True, exist_ok=True)
    joblib.dump({"x": 1}, final / "frozen_bundle.joblib")
    base = config.run_signature(cfg)
    from rhpy_seq.pipeline import split_sha_of
    v2 = signature_of({"base": base, "split": split_sha_of(split)})
    for saved, state, expect in ((base, "match", base), (v2, "match", v2), ("zzz", "mismatch", None)):
        atomic_write_json(final / "frozen_selection.json", {"run_signature": saved})
        c = dict(cfg)
        resume.adopt_saved_signature(c, lambda *a: None)
        assert c["RESUME_STATE"] == state
        if expect:
            assert c["RUN_SIGNATURE"] == expect
        else:
            with pytest.raises(RuntimeError):
                resume.guard(c, "fit")                       # would retrain -> refused


def test_leakage_check_raises_on_overlap(tmp_path):
    from rhpy_seq.probsmooth import leakage_checks
    cfg = config.make_config(tmp_path / "p", "smoke")
    Rcal = {"pdb": np.array(["1ABC", "2XYZ"], dtype=object)}
    chains = [{"pdb_id": np.asarray("3QQQ")}]
    assert leakage_checks(cfg, Rcal, chains, pd.DataFrame(dict(pdb_id=["9ZZZ"])))["checked"]
    with pytest.raises(RuntimeError):
        leakage_checks(cfg, Rcal, [{"pdb_id": np.asarray("1ABC")}])          # calibration vs validation
    with pytest.raises(RuntimeError):
        leakage_checks(cfg, Rcal, chains, pd.DataFrame(dict(pdb_id=["2XYZ"])))   # S2 data vs S4


def test_s2_fitting_code_never_reads_s4_locations():
    import inspect
    from rhpy_seq import probsmooth
    src = inspect.getsource(probsmooth)
    for bad in ('"s4_neighbourlists"', '"s4_test_results"', '"s4_probabilistic_smoothing"', 'label_path(cfg, "S4"',
                '"pdb_ground_truth", "S4"'):
        assert bad not in src


def test_inner_split_is_group_disjoint():
    from rhpy_seq.probsmooth import _inner_split
    g = np.repeat([f"P{i}" for i in range(20)], 7)
    role, fallback = _inner_split(g, (0.6, 0.2, 0.2), 3)
    assert not fallback
    for x in set(g):
        assert len(set(role[g == x])) == 1
    assert set(role) == {0, 1, 2}

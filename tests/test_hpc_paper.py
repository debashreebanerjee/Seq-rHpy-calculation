"""Unit tests for the HPC additions: bootstrap metrics, grouped CV folds, sequence identity, clean-up, the
low-memory File G reader, the MENV JSON flattener and the settings loader."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rhpy_hpc.paper import common as C       # noqa: E402
from rhpy_hpc.paper import metrics as MX     # noqa: E402


def test_spearman_ci_and_jackknife():
    x, y, g = _data()
    s = MX.score(x, y, g, n_boot=300)
    assert s["spearman_rho_lo"] < s["spearman_rho"] < s["spearman_rho_hi"]
    jk = MX.jackknife_by_group(x, y, g)
    keep = g != "P000"
    assert jk.set_index("left_out").loc["P000", "pearson_r"] == pytest.approx(np.corrcoef(x[keep], y[keep])[0, 1])


def test_vectorised_features_match_definition():
    seqs = {"A_1": "MKTAYIAKQRGWDE"}
    m = pd.DataFrame(dict(chain_uid=pd.Categorical(["A_1", "A_1"]), res_idx0=[0, 5], group_code=pd.Categorical(
        ["AM", "HP"]), group_index=[1, 2], hpy_s=[1.0, 2.0]))
    F = C.sequence_features(m, seqs, {"A_1": [0.2] * 14})
    kd = [C.KD[a] for a in "MKTA"]
    assert F.kd_w3.iloc[0] == pytest.approx(np.mean(kd)) and F.aa_I.iloc[1] == 1 and F.rsa_res.iloc[0] == pytest.approx(0.2)
    X = C.onehot_window(m, seqs, 1)
    assert X.shape == (2, 63) and X[0, 20] == 1                       # position -1 of residue 0 = padding


def _data(n_groups=40, per=25, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat([f"P{i:03d}" for i in range(n_groups)], per)
    y = rng.normal(size=len(g)) + np.repeat(rng.normal(size=n_groups), per)
    x = y + rng.normal(scale=0.7, size=len(g))
    return x, y, g


def test_score_point_estimates_match_numpy():
    x, y, g = _data()
    s = MX.score(x, y, g, n_boot=200, n_boot_spearman=50)
    from scipy.stats import spearmanr
    assert s["pearson_r"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert s["spearman_rho"] == pytest.approx(spearmanr(x, y).correlation)
    assert s["MAE"] == pytest.approx(np.abs(x - y).mean())
    assert s["RMSE"] == pytest.approx(np.sqrt(((x - y) ** 2).mean()))
    assert s["bias"] == pytest.approx((x - y).mean())
    assert s["R2"] == pytest.approx(1 - ((x - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    for k in ("pearson_r", "MAE", "spearman_rho"):
        assert s[f"{k}_lo"] < s[k] < s[f"{k}_hi"]
    assert s["n"] == len(x) and s["n_groups"] == 40


def test_cluster_bootstrap_is_wider_than_row_bootstrap():
    x, y, g = _data(n_groups=30, per=50)
    x = x + np.repeat(np.random.default_rng(3).normal(scale=1.0, size=30), 50)   # protein-level error component
    grp = MX.score(x, y, g, n_boot=400, n_boot_spearman=0)
    row = MX.score(x, y, np.arange(len(x)).astype(str), n_boot=400, n_boot_spearman=0)
    assert (grp["MAE_hi"] - grp["MAE_lo"]) > (row["MAE_hi"] - row["MAE_lo"])


def test_paired_delta_detects_better_method():
    x, y, g = _data()
    worse = y + np.random.default_rng(1).normal(scale=2.0, size=len(y))
    d = MX.paired_delta(x, worse, y, g, n_boot=300)
    assert d["delta_pearson_r"] > 0 and d["delta_pearson_r_lo"] > 0 and d["delta_MAE"] < 0
    assert d["p_pearson_r"] < 0.05


def test_cv_folds_never_split_pdb_or_cluster():
    m = pd.DataFrame(dict(chain_uid=np.repeat([f"C{i}" for i in range(12)], 10),
                          pdb_id=np.repeat([f"P{i // 2}" for i in range(12)], 10)))
    clusters = {"C0": "K", "C5": "K", "C7": "K"}                 # links PDB P0, P2, P3
    fold, comp, k = C.cv_folds(m, clusters, k=3, seed=0)
    m["fold"] = fold
    assert m.groupby("pdb_id").fold.nunique().max() == 1
    linked = m[m.chain_uid.isin(["C0", "C1", "C4", "C5", "C6", "C7"])]
    assert linked.fold.nunique() == 1
    assert k == 3 and set(np.unique(fold)) <= {0, 1, 2}


def test_identity_and_clustering():
    rng = np.random.default_rng(0)
    s = "".join(rng.choice(list(C.AA), 200))
    t = list(s)
    for i in range(0, 200, 2):
        t[i] = "W" if s[i] != "W" else "A"
    t = "".join(t)
    u = "".join(rng.choice(list(C.AA), 200))
    assert C.identity(s, s)[0] == pytest.approx(1.0)
    assert 0.4 < C.identity(s, t)[0] < 0.6
    assert C.identity(s, u)[0] < 0.4 or C.identity(s, u)[1] < 0.5
    pairs = C.all_vs_all_identity([("a", s)], [("b", t), ("c", u)], top_k=5)
    best = pairs.sort_values("identity").iloc[-1]
    assert best.target == "b"


def test_flatten_menv_json(tmp_path):
    from rhpy_hpc.compare_lowmem import flatten_menv_json, validate_against_s4
    js = dict(proteins={"12CA_A": dict(pdb_id="12ca", chain="A", residues=[
        dict(fasta_pos=1, resname="ALA", aa="A", groups=[dict(group_no=1, group_type="AM", buried_fraction=0.2,
                                                                rhpy=0.9), dict(group_no=2, group_type="HP",
                                                                                buried_fraction=0.2, rhpy=1.1)])])})
    p = tmp_path / "m.json"
    p.write_text(json.dumps(js))
    info = flatten_menv_json(p, tmp_path / "out.parquet", log=lambda *a: None, batch_rows=1)
    df = pd.read_parquet(tmp_path / "out.parquet")
    assert info["rows"] == 2 and len(df) == 2 and set(df.group_code) == {"AM", "HP"} and df.pdb_id.iloc[0] == "12CA"
    from rhpy_hpc.compare_lowmem import scan_chain_ids
    assert scan_chain_ids(p, tmp_path / "ids.json", log=lambda *a: None) == ["12CA_A"]
    s4 = pd.DataFrame(dict(chain_uid=["12CA_A", "1ABC_B"]))
    matched, info = validate_against_s4(tmp_path / "out.parquet", s4, log=lambda *a: None)
    assert matched == ["12CA_A"] and info["matched_rows"] == 2


def test_filtered_parquet_read(tmp_path):
    from rhpy_hpc.compare_lowmem import _read_filtered
    df = pd.DataFrame(dict(chain_uid=np.repeat(["A_1", "B_1", "C_1"], 1000), v=np.arange(3000.0), w=1))
    p = tmp_path / "g.parquet"
    df.to_parquet(p, row_group_size=500)
    out = _read_filtered(p, {"B_1"}, ["chain_uid", "v", "missing_col"])
    assert list(out.columns) == ["chain_uid", "v"] and len(out) == 1000 and set(out.chain_uid) == {"B_1"}


def test_cleanup_deletes_and_logs(tmp_path):
    from rhpy_hpc.cleanup import cleanup_s4, delete_files, is_cleaned
    from rhpy_seq.io_utils import safe_name
    root = tmp_path / "proj"
    pdir = root / "s4_test_results" / "predictions"
    pdir.mkdir(parents=True)
    for u in ("1ABC_A", "2DEF_B"):
        (pdir / f"{safe_name(u)}.npz").write_bytes(b"x" * 100)
    (root / "reports").mkdir()
    cfg = dict(PROJECT_ROOT=str(root))
    out = cleanup_s4(cfg, lambda *a: None, keep_chain_uids=["1ABC_A"])
    assert out["s4_residue_pair_predictions"]["files"] == 1
    assert (pdir / f"{safe_name('1ABC_A')}.npz").exists() and not (pdir / f"{safe_name('2DEF_B')}.npz").exists()
    assert is_cleaned(root, "s4")
    log = pd.read_csv(root / "reports" / "cleanup_log.csv")
    assert len(log) == 1 and log.bytes.iloc[0] == 100
    n, b = delete_files([root / "does_not_exist"], "x", root, lambda *a: None)
    assert n == 0


def test_settings_defaults_and_merge(tmp_path, monkeypatch):
    from rhpy_hpc import settings
    p = tmp_path / "c.yaml"
    p.write_text("run_mode: smoke\nexperiments:\n  n_boot: 10\n")
    S = settings.load(p)
    assert S["run_mode"] == "smoke" and S["experiments"]["n_boot"] == 10 and S["experiments"]["cv_folds"] == 5
    assert S["cleanup"]["enabled"] is True and Path(S["project_root"]).is_absolute()


def test_driver_stage_order_is_consistent():
    from rhpy_hpc import driver
    order = driver.ORDER
    assert len(order) == len(set(order))
    for a, b in (("select_and_freeze", "cleanup_s2"), ("freeze_prob_smoothing", "cleanup_s2"),
                 ("s4_evaluate", "cleanup_final"), ("neighbour_lists", "cleanup_final"), ("oracle", "cleanup_final"),
                 ("actual_rhpy", "compare_rhpy"), ("exp2_leakage", "exp1_baselines"),
                 ("esm_embeddings", "exp1_baselines"), ("exp1_baselines", "exp3_ablation"),
                 ("sanity_tests", "cleanup_final"), ("s2_figures", "cleanup_s2")):
        assert order.index(a) < order.index(b), (a, b)
    assert set(driver.DESCRIPTION) == set(order)


def test_parallel_plan_respects_cpus_and_ram(monkeypatch):
    from rhpy_hpc import parallel as PAR
    monkeypatch.setattr(PAR.os, "cpu_count", lambda: 20)          # pretend to be the 20-CPU machine
    S = dict(parallel=dict(cpus=16, ram_gb=64, threads_per_esm_worker=4, esm_workers="auto", max_long_jobs="auto",
                           cpu_workers="auto"))
    w, t, h = PAR.plan(S, "esm")
    assert (w, t) == (4, 4) and 1 <= h <= w
    S["parallel"]["ram_gb"] = 16                       # little RAM -> fewer ESM workers
    assert PAR.plan(S, "esm")[0] == 2
    S["parallel"].update(esm_workers=3, max_long_jobs=1)
    assert PAR.plan(S, "esm") == (3, 5, 1)
    wc, tc, _ = PAR.plan(dict(parallel=dict(cpus=16, ram_gb=64)), "cpu")
    assert wc == 16 and tc == 1


def test_cutoffs_single_source_of_truth():
    from rhpy_seq import config, rhpy_compute, switching
    assert (switching.R_INNER, switching.R_OUTER) == (4.55, 4.75)
    assert (rhpy_compute.R_INNER, rhpy_compute.R_OUTER) == (switching.R_INNER, switching.R_OUTER)
    cfg = config.make_config("/tmp/_rhpy_cfg_test", "full")
    assert (cfg["R_INNER"], cfg["R_OUTER"]) == (4.55, 4.75)
    assert float(switching.switching_weight(4.65)) == pytest.approx(0.5)

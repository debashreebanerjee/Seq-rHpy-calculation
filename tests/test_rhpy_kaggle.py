"""Unit tests: MENV tables, non-redundant lists, Hpy_A / tHpy / rHpy, actual-file loading, scoring, Drive sync."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rhpy_seq import actual_rhpy as AR            # noqa: E402
from rhpy_seq import menv_tables as MT            # noqa: E402
from rhpy_seq import rhpy_compare as RCMP         # noqa: E402
from rhpy_seq import rhpy_compute as RC           # noqa: E402
from rhpy_seq.chemistry import CANONICAL_ATOMS    # noqa: E402
from rhpy_seq.kaggle_drive import DriveSync, write_rclone_config   # noqa: E402


# ------------------------------------------------------------------ tables
def test_every_heavy_atom_in_exactly_one_group():
    for aa, atoms in CANONICAL_ATOMS.items():
        grouped = [a for _, _, gatoms in MT.GROUPS[aa] for a in gatoms]
        assert sorted(grouped) == sorted(atoms), aa


def test_group_counts_match_smenv_and_paper_conventions():
    n = {a: len(g) for a, g in MT.GROUPS.items()}
    assert n["G"] == 2 and n["A"] == 3 and n["W"] == 5 and n["Y"] == 5 and n["R"] == 4
    assert [c for _, c, _ in MT.GROUPS["D"]] == ["AM", "CO", "CM"]
    assert MT.GROUPS["D"][1][2] == ("CB", "CG", "OD1", "OD2")          # Asp CB/CG/OD1/OD2 (meeting notes)
    assert MT.GROUPS["Y"][3][2] == ("CZ", "OH")                          # Tyr OH group
    assert MT.HPYS["A"] == [-10.514, -13.516, -7.706]
    assert MT.HPYS["H"] == [-10.923, -27.219, -6.765]


def test_rekker_values():
    rk, rk0 = MT.rekker_heavy(True), MT.rekker_heavy(False)
    assert rk0[("A", "CB")] == 0.70 and rk0[("L", "CG")] == 0.24 and rk0[("S", "OG")] == -1.491
    assert rk0[("R", "NH1")] == -1.428 and rk0[("R", "NE")] == -1.825
    assert rk[("A", "N")] == pytest.approx(-1.01 + 0.46)                 # HN folded
    assert rk[("P", "N")] == -1.01                                       # proline: no HN
    assert rk[("W", "NE1")] == pytest.approx(0.222 + 0.10)
    r = MT.chain_atom_rekker(["G", "G", "G", "G"], ["N", "O", "N", "O"], [0, 0, 1, 1], L=2)
    assert list(r) == pytest.approx([MT.NTER_N_REKKER, -1.01, -0.55, 2 * MT.CTER_O_REKKER])


# ------------------------------------------------------------------ weights
def test_gauss_bin_weights_match_quadrature():
    gk = RC.gauss_bin_weights(4)
    x = np.linspace(0, 0.2, 400001)
    for k in range(4):
        m = (x >= k * 0.05) & (x <= (k + 1) * 0.05)
        assert gk[k] == pytest.approx(np.exp(-10 * x[m] ** 2).mean(), abs=1e-6)
    assert RC.gauss_weight([4.55, 4.75, 4.76]).tolist() == pytest.approx([1.0, np.exp(-0.4), 0.0])
    assert RC.cubic_weight([4.55, 4.65, 4.75]).tolist() == pytest.approx([1.0, 0.5, 0.0])


# ------------------------------------------------------------------ non-redundant list + rHpy
def _toy():
    rows = [("D", 1, "OD1", "K", 5, "NZ", "inner_0_to_4p55", 1.0),
            ("D", 1, "OD2", "K", 5, "NZ", "strip_4p55_to_4p75", 0.4),
            ("D", 1, "CG", "A", 7, "CB", "strip_4p55_to_4p75", 0.6),
            ("D", 1, "CB", "D", 1, "N", "inner_0_to_4p55", 1.0)]           # same residue -> excluded
    return pd.DataFrame([dict(chain_uid="X_A", res_i_aa=a, res_i_idx0=i, atom_i=n, res_j_aa=b, res_j_idx0=j, atom_j=m,
                              predicted_region=r, rhpy1_weight=w) for a, i, n, b, j, m, r, w in rows])


def test_nonredundant_max_and_exclusion():
    F = RC.nonredundant_group_lists(_toy(), {"X_A": 8})
    co = F[(F.res_idx0 == 1) & (F.group_code == "CO")].set_index("env_atom")
    assert set(co.index) == {"NZ", "CB"}                                   # own residue excluded, NZ once
    assert co.loc["NZ", "weight"] == 1.0 and co.loc["NZ", "n_target_atoms"] == 2
    assert co.loc["NZ", "sum_pair_weights"] == pytest.approx(1.4)
    assert co.contribution.sum() == pytest.approx(-1.028 + 0.7 * 0.6)
    Fg = RC.nonredundant_group_lists(_toy(), {"X_A": 8}, exclude="group")
    assert "N" in set(Fg[(Fg.res_idx0 == 1) & (Fg.group_code == "CO")].env_atom)


def test_group_rhpy_formula_and_rsa_clipping():
    F = RC.nonredundant_group_lists(_toy(), {"X_A": 8})
    rsa = {"X_A": [0.5, 1.3, 0.2, 0.2, 0.2, -0.2, 0.2, 0.2]}
    G = RC.group_rhpy(F, pd.DataFrame([dict(chain_uid="X_A", pdb_id="X", chain_id="A", sequence="MDAAAKAA")]), rsa)
    assert len(G) == MT.n_groups("MDAAAKAA")
    d = G[(G.res_idx0 == 1) & (G.group_code == "CO")].iloc[0]
    assert d.rsa_pred_clipped == 1.0 and d.buried_fraction == 0.0 and d.rhpy == pytest.approx(1.0)
    k = G[(G.res_idx0 == 5) & (G.group_code == "AS")].iloc[0]
    assert k.buried_fraction == 1.0
    assert k.rhpy == pytest.approx(k.hpya / k.hpy_s)
    assert (G.n_env_atoms == 0).sum() > 0 and (G[G.n_env_atoms == 0].hpya == 0).all()


def test_missing_rsa_gives_nan_not_crash():
    F = RC.nonredundant_group_lists(_toy(), {"X_A": 8})
    G = RC.group_rhpy(F, pd.DataFrame([dict(chain_uid="X_A", pdb_id="X", chain_id="A", sequence="MDAAAKAA")]), {})
    assert G.rhpy.isna().all() and (G.rsa_status == "rsa_missing").all()


# ------------------------------------------------------------------ actual rHpy files
SEQ = "MGDAKY"


def _menv_raw(tmp):
    lines = []
    for n, (aa3, aa1) in enumerate((("ASP", "D"), ("ALA", "A"), ("LYS", "K")), start=1):
        for g, code, *_ in MT.GROUPS[aa1]:
            lines.append(f"12CA,  {n:4d},  {aa3},  {g:6d},  {code},   0.500,  -3.000,  -5.000,   0.{n}{g}0")
    p = tmp / "12CA_A-new.menv"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_load_raw_menv_and_align(tmp_path):
    _menv_raw(tmp_path)
    A = AR.load_actual(tmp_path, log=lambda *a: None)
    assert set(A.entry) == {"12CA_A"} and len(A) == 3 + 3 + 4
    al, info = AR.align_all(A, {"12CA_A": SEQ}, log=lambda *a: None)
    assert info.status.iloc[0] == "ok" and info.identity.iloc[0] == 1.0
    assert sorted(al.res_idx0.unique()) == [2, 3, 4]                     # D A K are FASTA positions 2..4
    assert al[al.res_idx0 == 4].group_index.tolist() == [1, 2, 3, 4]


def test_load_combined_csv_with_header(tmp_path):
    rows = [dict(chain_uid="12CA_A", fasta_pos=i + 1, resname=aa, group_no=g, rHpy=0.1 * g)
            for i, aa in enumerate(SEQ) for g, _, _ in MT.GROUPS[aa]]
    pd.DataFrame(rows).to_csv(tmp_path / "all_rhpy.csv", index=False)
    A = AR.load_actual(tmp_path / "all_rhpy.csv", log=lambda *a: None)
    al, info = AR.align_all(A, {"12CA_A": SEQ}, log=lambda *a: None)
    assert info.method.iloc[0] == "fasta_pos" and len(al) == MT.n_groups(SEQ)


def test_column_override(tmp_path):
    pd.DataFrame(dict(pdb=["12CA"] * 2, ch=["A"] * 2, res_no=[1, 1], aa=["M", "M"], value=[0.3, 0.4])).to_csv(
        tmp_path / "x.csv", index=False)
    A = AR.load_actual(tmp_path / "x.csv", overrides={"rhpy": "value", "chain": "ch"}, log=lambda *a: None)
    assert set(A.entry) == {"12CA_A"} and A.rhpy.tolist() == [0.3, 0.4]


# ------------------------------------------------------------------ scoring
def test_score_matches_numpy_and_ci_brackets():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    x = y + rng.normal(scale=0.5, size=2000)
    g = np.repeat(np.arange(100), 20).astype(str)
    s = RCMP.score(x, y, g, n_boot=100)
    assert s["pearson_r"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert s["MAE"] == pytest.approx(np.abs(x - y).mean())
    lo, hi = s["pearson_r_ci95"]
    assert lo < s["pearson_r"] < hi


# ------------------------------------------------------------------ Drive sync
def test_localdir_sync_roundtrip(tmp_path):
    remote, local = tmp_path / "remote", tmp_path / "local"
    (remote / "a").mkdir(parents=True)
    (remote / "a" / "x.txt").write_text("hi")
    s = DriveSync(local, remote, mode="localdir")
    s.pull(["a/x.txt", "a/missing.txt"])
    assert (local / "a" / "x.txt").read_text() == "hi"
    (local / "b").mkdir()
    (local / "b" / "y.txt").write_text("out")
    s.push(["b/y.txt"])
    assert (remote / "b" / "y.txt").read_text() == "out"
    ls = s.lsjson("a")
    assert list(ls.Name) == ["x.txt"]
    s.drop_local(["a/x.txt"])
    assert not (local / "a" / "x.txt").exists() and (remote / "a" / "x.txt").exists()


def test_rclone_commands(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
        calls.append(cmd)
        out = json.dumps([dict(Path="f.npz", Name="f.npz", Size=10, ModTime="2026-01-01T00:00:00.123Z",
                               IsDir=False)]) if "lsjson" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    s = DriveSync(tmp_path, "gdrive:Proj", mode="rclone", rclone="rclone", config="/x.conf")
    ls = s.lsjson("s4_test_results/predictions")
    assert ls.mtime.iloc[0] == 1767225600
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "a.parquet").write_text("x")
    s.push(["out/a.parquet"])
    c = calls[-1]
    assert c[:4] == ["rclone", "--config", "/x.conf", "copy"] and c[5] == "gdrive:Proj" and "--files-from" in c
    assert "delete" not in " ".join(c) and "sync" not in c


def test_rclone_config_from_token(tmp_path):
    path, remote = write_rclone_config(token_json='{"access_token":"a","refresh_token":"b"}', path=tmp_path / "r.conf")
    assert remote == "gdrive" and "type = drive" in Path(path).read_text()
    path, remote = write_rclone_config(conf_text="[mydrive]\ntype = drive\n", remote="gdrive", path=tmp_path / "s.conf")
    assert remote == "mydrive"


def test_rclone_pull_missing_files(monkeypatch, tmp_path):
    def fake_run(cmd, capture_output=True, text=True):
        return subprocess.CompletedProcess(cmd, 3, "", "ERROR : a/x: Failed to copy: object not found")
    monkeypatch.setattr(subprocess, "run", fake_run)
    s = DriveSync(tmp_path, "gdrive:Proj", mode="rclone", rclone="rclone", log=lambda *a: None)
    assert s.pull(["a/x"]) == 1                                  # missing allowed: no exception
    with pytest.raises(FileNotFoundError):
        s.pull(["a/x"], missing_ok=False)

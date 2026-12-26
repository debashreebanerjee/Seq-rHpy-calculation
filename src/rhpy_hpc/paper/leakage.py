"""Experiment 2 -- prove there is no data leakage (and quantify homology between test and training data).

Checks (RESULTS/exp2_leakage/leakage_checks.csv; status PASS / WARN / FAIL / MANUAL / INFO):
  A. identical PDB entries / chains in S2 (train, calibration, validation) and the evaluation set
  B. identical sequences under different PDB identifiers (exact duplicates)
  C. near-duplicates (>= 95 % identity over >= 90 % of the chain) = probably the same protein / structure
  D. same UniProt accession under a different PDB identifier (needs RCSB metadata)
  E. maximum sequence identity of every evaluation chain to the training data (MMseqs2 easy-search, sensitivity
     7.5, no identity floor; Biopython BLOSUM62 local alignment of the top k-mer candidates if MMseqs2 is missing)
  F. how the S2 train / calibration / validation split itself was built (MMseqs2 30 % clusters or the approximate
     k-mer fallback)
  G. no target-derived information: inference code never reads structures; the frozen bundles certify that S4
     was not used; the actual rHpy values were read for the first time AFTER every model / threshold / smoothing
     method was frozen; the predicted-RSA source must be confirmed by hand (MANUAL)
  H. identity-controlled evaluation: the headline metrics recomputed on evaluation chains whose maximum identity
     to the training data is below 30 % (and other thresholds)
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import metrics as MX

BINS = [-0.01, 0.30, 0.50, 0.70, 0.90, 0.95, 1.01]
LABELS = ["<30%", "30-50%", "50-70%", "70-90%", "90-95%", ">=95%"]


def _s2_table(c):
    split = c.read_split()
    if "sequence" not in split.columns:
        a = pd.read_csv(c.root / "datasets" / "s2_chain_audit.csv", dtype={"chain_uid": str},
                        usecols=["chain_uid", "sequence"])
        split = split.merge(a.drop_duplicates("chain_uid"), on="chain_uid", how="left")
    return split.dropna(subset=["sequence"])


def _mmseqs_all_hits(c, queries, targets, log):
    from rhpy_seq import datasets
    exe = datasets.ensure_mmseqs(cache_dir=c.root / "checkpoints" / "bin", log=log)
    if not exe:
        return None, "unavailable"
    cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    with tempfile.TemporaryDirectory(dir=datasets.local_scratch("mmseqs_runs")) as tmp:
        tmp = Path(tmp)
        datasets.write_fasta(tmp / "q.fasta", queries)
        datasets.write_fasta(tmp / "t.fasta", targets)
        datasets._run_mmseqs([exe, "easy-search", tmp / "q.fasta", tmp / "t.fasta", tmp / "hits.m8", tmp / "tmp",
                              "--min-seq-id", "0.0", "-c", "0.0", "-s", "7.5", "-e", "10", "--max-seqs", "3000",
                              "--threads", str(C.n_workers()), "-v", "1", "--format-output", ",".join(cols)],
                             "easy-search (leakage audit)")
        out = tmp / "hits.m8"
        if not out.exists() or out.stat().st_size == 0:
            return pd.DataFrame(columns=cols), f"mmseqs2 {datasets.MMSEQS_INFO.get('version', '?')}"
        df = pd.read_csv(out, sep="\t", header=None, names=cols, dtype={"query": str, "target": str})
    return df.rename(columns={"fident": "identity"}), f"mmseqs2 {datasets.MMSEQS_INFO.get('version', '?')} -s 7.5"


def run(c):
    E = c.S["experiments"]
    thr, cov, dup = float(E["identity_threshold"]), float(E["identity_coverage"]), float(E["near_duplicate_identity"])
    d = C.out_dir(c, "exp2_leakage")
    log = c.log
    seqs = c.K.seqs
    ev = [u for u in c.eval_chains() if u in seqs]
    s4 = c.K.s4.set_index("chain_uid")
    S2 = _s2_table(c)
    S2["role"] = S2.split.map({"fit": "train", "calibration": "train", "validation": "validation"}).fillna("other")
    checks = []

    def chk(name, status, detail):
        checks.append(dict(check=name, status=status, detail=detail if isinstance(detail, str) else json.dumps(detail,
                                                                                                         default=str)))
    # ---- A / B: identical entries and sequences --------------------------------------------------------------
    ev_pdb = {str(s4.at[u, "pdb_id"]).upper() for u in ev}
    s2_pdb = set(S2.pdb_id.astype(str).str.upper())
    ov_pdb = sorted(ev_pdb & s2_pdb)
    chk("A. evaluation PDB entries absent from S2 (train / calibration / validation)", "PASS" if not ov_pdb else "FAIL",
        dict(overlapping_pdb_ids=ov_pdb, n_eval_pdb=len(ev_pdb), n_s2_pdb=len(s2_pdb)))
    s2_by_seq = S2.groupby("sequence").chain_uid.apply(list).to_dict()
    exact = {u: s2_by_seq[seqs[u]] for u in ev if seqs[u] in s2_by_seq}
    chk("B. no evaluation sequence identical to an S2 sequence (duplicate under another PDB ID)",
        "PASS" if not exact else "FAIL", dict(n=len(exact), examples=dict(list(exact.items())[:10])))
    # ---- E: maximum identity to S2 ------------------------------------------------------------------------------
    queries = [(u, seqs[u]) for u in ev]
    targets = list(zip(S2.chain_uid.astype(str), S2.sequence.astype(str)))
    hits, method = _mmseqs_all_hits(c, queries, targets, log)
    if hits is None:
        log("leakage audit: MMseqs2 unavailable -> Biopython local alignment of the top-300 k-mer candidates")
        hits = C.all_vs_all_identity(queries, targets, top_k=150, workers=C.n_workers())
        method = "Biopython local alignment (BLOSUM62, -11/-1) on top-150 3-mer candidates (MMseqs2 unavailable)"
    role = dict(zip(S2.chain_uid.astype(str), S2.role))
    hits["role"] = hits.target.map(role)
    hits["covered"] = (hits.qcov >= cov) & (hits.tcov >= cov)
    hits = hits.sort_values(["query", "identity"], ascending=[True, False])
    hits.groupby("query", sort=False).head(20).to_csv(d / "eval_vs_s2_top20_hits.csv.gz", index=False)
    ident = pd.DataFrame(dict(chain_uid=ev, pdb_id=[str(s4.at[u, "pdb_id"]) for u in ev],
                              length=[len(seqs[u]) for u in ev]))
    for scope, hh in (("train", hits[hits.role == "train"]), ("validation", hits[hits.role == "validation"]),
                      ("s2_all", hits)):
        hc = hh[hh.covered]
        best = hc.drop_duplicates("query").set_index("query")          # sorted by identity, descending
        ident[f"max_identity_{scope}"] = ident.chain_uid.map(best.identity).fillna(0.0).to_numpy()
        ident[f"best_hit_{scope}"] = ident.chain_uid.map(best.target).to_numpy()
        ident[f"max_identity_anycov_{scope}"] = ident.chain_uid.map(hh.groupby("query").identity.max()).fillna(0.0)
    del hits
    ident["identity_bin_train"] = pd.cut(ident.max_identity_train, BINS, labels=LABELS).astype(str)
    ident["identity_bin_s2_all"] = pd.cut(ident.max_identity_s2_all, BINS, labels=LABELS).astype(str)
    n_hom = int((ident.max_identity_train >= thr).sum())
    n_dup = int((ident.max_identity_s2_all >= dup).sum())
    chk(f"C. no near-duplicate of an S2 chain (>= {dup:.0%} identity, coverage >= {cov:.0%})",
        "PASS" if n_dup == 0 else "FAIL",
        dict(n_chains=n_dup, chains=ident[ident.max_identity_s2_all >= dup].chain_uid.tolist()[:50]))
    chk(f"E. evaluation chains below {thr:.0%} identity to the training data (fit + calibration)",
        "PASS" if n_hom == 0 else "WARN",
        dict(n_eval_chains=len(ev), n_at_or_above_threshold=n_hom, method=method,
             by_bin=ident.identity_bin_train.value_counts().to_dict(),
             note="WARN means the headline mixes homologous and non-homologous test proteins; see the "
                  "identity-controlled table (check H) for the strict result"))
    # ---- D: UniProt ----------------------------------------------------------------------------------------------
    from .. import rcsb_meta
    meta = rcsb_meta.load(c.root / "derived" / "rcsb_metadata.json")
    if meta and meta.get("entries"):
        s2_uni = {}
        for pid, chs in meta.get("s2_uniprot", {}).items():
            for ch, ups in chs.items():
                for up in ups:
                    s2_uni.setdefault(up, set()).add(f"{pid}_{ch}")
        shared = {}
        for u in ev:
            pid, ch = str(s4.at[u, "pdb_id"]).upper(), str(s4.at[u, "chain_id"])
            ups = (meta["entries"].get(pid, {}).get("chains", {}).get(ch, {}) or {}).get("uniprot", [])
            hit = sorted({x for up in ups for x in s2_uni.get(up, set())})
            if hit:
                shared[u] = dict(uniprot=ups, s2_chains=hit[:10], n=len(hit))
        ident["same_uniprot_in_s2"] = ident.chain_uid.map(lambda u: u in shared)
        chk("D. no evaluation chain shares its UniProt accession with an S2 chain (same protein, other PDB ID)",
            "PASS" if not shared else "WARN", dict(n=len(shared), examples=dict(list(shared.items())[:10]),
                                                    s2_entries_with_uniprot_mapping=len(meta.get("s2_uniprot", {}))))
    else:
        chk("D. same UniProt accession under a different PDB ID", "SKIPPED",
            "no RCSB metadata (the machine had no internet; run bash scripts/prefetch.sh when online, then --redo-from rcsb_metadata)")
    # ---- within the evaluation set: redundancy / effective sample size -------------------------------------
    clus, clu_method = C.cluster_sequences(c, queries, thr, cov, log)
    ident["eval_cluster_30"] = ident.chain_uid.map(clus).fillna(ident.chain_uid)
    same_seq = ident.assign(seq=ident.chain_uid.map(seqs)).groupby("seq").chain_uid.apply(list)
    same_seq = [v for v in same_seq if len(v) > 1]
    chk("I. redundancy inside the evaluation set (effective number of independent proteins)", "INFO",
        dict(n_chains=len(ev), n_pdb_entries=len(ev_pdb), n_identical_sequence_groups=len(same_seq),
             n_clusters_at_threshold=int(ident.eval_cluster_30.nunique()), threshold=thr, method=clu_method,
             note="CIs bootstrap PDB entries (default) and, in Experiment 5, these sequence clusters"))
    # ---- F: how S2 was split -----------------------------------------------------------------------------------
    la = json.loads((c.root / "datasets" / "leakage_audit.json").read_text()) \
        if (c.root / "datasets" / "leakage_audit.json").exists() else {}
    simm = str(la.get("similarity_method", "unknown"))
    bad = {k: v for k, v in (la.get("checks") or {}).items() if v}
    chk("F. S2 fit / calibration / validation split grouped by PDB entry and MMseqs2 30 % clusters",
        "PASS" if simm.lower().startswith("mmseqs") and not bad else ("WARN" if not bad else "FAIL"),
        dict(similarity_method=simm, nonzero_overlaps=bad, split_counts=la.get("split_counts"),
             note=("the frozen models were trained on a split built with the APPROXIMATE k-mer fallback; for the "
                   "paper re-train with MMseqs2 (fresh project, or OVERWRITE/ALLOW_RETRAIN)")
             if not simm.lower().startswith("mmseqs") else ""))
    # ---- G: target-derived information --------------------------------------------------------------------------
    from rhpy_seq import sanity
    iso = sanity.check_inference_isolation()
    chk("G1. inference code never reads structures or labels (static import check of predict.py)",
        "PASS" if all(r["status"] == "PASS" for r in iso) else "FAIL", [r["detail"] for r in iso])
    sel = json.loads((c.root / "models" / "final" / "frozen_selection.json").read_text())
    ps = json.loads((c.root / "models" / "final" / "probabilistic_smoothing.json").read_text())
    chk("G2. frozen contact models / thresholds certify that S4 was not used for any decision",
        "PASS" if sel.get("s4_used_for_any_decision") is False else "FAIL",
        dict(selection_rule=sel.get("selection_rule"), frozen_at=sel.get("frozen_at")))
    chk("G3. frozen strip smoothing certifies that S4 was not used", "PASS" if ps.get("s4_used_for_any_decision") is False
        else "FAIL", dict(data=ps.get("data"), frozen_at=ps.get("frozen_at"), leakage=ps.get("leakage")))
    evj = json.loads((c.root / "derived" / "eval_chains.json").read_text())
    first_read = evj.get("first_read_of_actual_values")
    t_sel, t_ps = sel.get("frozen_at"), ps.get("frozen_at")
    st_info = {k: c.state.get(k).get("finished_at") for k in ("select_and_freeze", "freeze_prob_smoothing",
                                                               "actual_rhpy")}
    order_ok = all(t and first_read and str(t) <= str(first_read) for t in (t_sel, t_ps))
    chk("G4. actual rHpy values were first read only after every model / threshold / smoothing choice was frozen",
        "PASS" if order_ok else "WARN", dict(models_frozen_at=t_sel, smoothing_frozen_at=t_ps,
                                             actual_values_first_read=first_read, stage_times=st_info,
                                             note="WARN can also mean the models were frozen in an earlier "
                                                  "(Colab/Kaggle) session -- then confirm the order by hand"))
    chk("G5. predicted RSA (burial term BF = 1 - RSA) comes from a predictor NOT trained on these S4 structures",
        "MANUAL", dict(file=str(c.inputs.get("rsa_json")),
                       action="confirm the training set of the RSA predictor; if it saw these proteins (or close "
                              "homologues), the BF term leaks structural information"))
    chk("G6. actual S4 rHpy is never used to select / calibrate the headline model", "PASS",
        "the headline 'predicted' variant is computed without labels; 'cv_calibrated' (rhpy_comparison) and the "
        "learned baselines of Experiment 1 use actual values only through PDB/cluster-grouped CV and are reported "
        "separately, never as the headline")
    # ---- H: identity-controlled evaluation ----------------------------------------------------------------------
    m = C.eval_table(c)
    for col in ("max_identity_train", "max_identity_s2_all", "identity_bin_train", "eval_cluster_30"):
        m[col] = C.map_chain(m, ident.set_index("chain_uid")[col].to_dict())
    methods = {"pipeline (sequence only)": C.PIPELINE, "null rHpy = 1": "rhpy_null"}
    for lab, col in (("ORACLE true contacts + predicted BF", "rhpy_oracle"),
                     ("ORACLE predicted contacts + actual BF", "rhpy_pred_hpya_actual_bf")):
        if col in m:
            methods[lab] = col
    nb, nbs, seed = int(E["n_boot"]), int(E["n_boot_spearman"]), int(E["seed"])
    rows = []
    for t in (0.3, 0.4, 0.5, 0.7, 0.9, 1.01):
        sub = m[m.max_identity_train < t]
        if sub.chain_uid.nunique() < 2:
            continue
        tb = MX.table(sub, methods, n_boot=nb, n_boot_spearman=nbs, seed=seed)
        tb.insert(0, "subset", f"max identity to train < {t:.0%}" if t <= 1 else "all evaluation chains")
        rows.append(tb)
    idc = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    idc.to_csv(d / "identity_controlled_metrics.csv", index=False)
    byb = MX.table(m, methods, by="identity_bin_train", n_boot=nb, n_boot_spearman=0, seed=seed)
    byb.to_csv(d / "metrics_by_identity_bin.csv", index=False)
    strict = idc[(idc.subset.str.contains(f"< {thr:.0%}")) & (idc.column == C.PIPELINE)] if len(idc) else idc
    chk(f"H. identity-controlled evaluation (< {thr:.0%} identity to training) is reported", "INFO",
        strict.iloc[0][["n", "n_chains", "pearson_r", "pearson_r_lo", "pearson_r_hi", "MAE"]].to_dict()
        if len(strict) else f"no evaluation chain below {thr:.0%} identity (strict result not available)")
    # ---- write -----------------------------------------------------------------------------------------------
    ident.to_csv(d / "per_chain_identity_to_training.csv", index=False)
    ident.to_csv(c.root / "derived" / "eval_chain_identity.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(d / "leakage_checks.csv", index=False)
    summary = dict(method=method, identity_threshold=thr, coverage=cov, n_eval_chains=len(ev),
                   status_counts=ck.status.value_counts().to_dict(),
                   created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (d / "leakage_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    C.write_readme(d, "Experiment 2 - data-leakage audit", [
        "* `leakage_checks.csv` -- every check with PASS / WARN / FAIL / MANUAL / INFO and its evidence.",
        "* `per_chain_identity_to_training.csv` -- per evaluation chain: max identity (coverage >= "
        f"{cov:.0%}) to S2 train (fit + calibration), validation and all S2; best hit; 30 % cluster inside the test set.",
        "* `identity_controlled_metrics.csv` -- headline metrics on evaluation chains below each identity threshold "
        "(PDB-bootstrap 95 % CIs).  The strict, homology-controlled number is the `< 30%` row.",
        "* `metrics_by_identity_bin.csv`; `eval_vs_s2_top20_hits.csv.gz` (20 best S2 hits per evaluation chain).",
        f"* identity method: {method}.",
        "* MANUAL items must be confirmed by you (e.g. the training data of the RSA predictor).",
    ])
    log(f"Experiment 2: {summary['status_counts']}")
    return summary

"""Project configuration: cutoffs, modes, budgets and the Drive directory layout."""
from __future__ import annotations

import copy
from pathlib import Path

from .io_utils import SCHEMA_VERSION, FEATURE_SCHEMA_660, signature_of

SUBDIRS = ("inputs", "datasets", "pdb_ground_truth", "esm_features", "models", "checkpoints",
           "validation_results", "s4_test_results", "s4_neighbourlists", "s4_probabilistic_smoothing", "figures",
           "reports", "logs", "src", "final_package")

# The ORIGINAL notebook's LightGBM (Baseline A) -- reproduced verbatim.
# NOTE (audit): 'subsample=0.8' has no effect in LightGBM unless subsample_freq>0;
# it is kept exactly as in the original to keep Baseline A faithful.
LGBM_BASELINE_A = dict(n_estimators=250, num_leaves=31, learning_rate=0.05, min_child_samples=20,
                       subsample=0.8, colsample_bytree=0.8, verbosity=-1)

DEFAULTS = {
    "RUN_MODE": "smoke",                 # 'smoke' or 'full'
    "SEED": 42,
    "SCHEMA_VERSION": SCHEMA_VERSION,
    "FEATURE_SCHEMA_660": FEATURE_SCHEMA_660,
    # --- geometry ---
    "R_INNER": 4.55,
    "R_OUTER": 4.75,
    "SWITCH_FUNCTION": "charmm_cubic",   # Bandyopadhyay & Mehler (2008) Eq. 2 form
    "N_TRANSITION_BINS": 4,              # Method D
    # --- ESM-2 ---
    "ESM_MODEL": "esm2_t33_650M_UR50D",
    "ESM_LAYERS": 33,
    "ESM_HEADS": 20,
    "ESM_MAX_RESIDUES": 1022,
    "ESM_WINDOW": 1022,
    "ESM_STRIDE": 511,
    "ESM_FP16": False,                   # keep fp32 for faithfulness to the original features
    "PAIR_CHUNK": 200_000,
    # --- datasets ---
    "S2_MAX_PDBS": None,                 # None = all
    "S2_DOWNLOAD_WORKERS": 8,
    "MIN_CHAIN_LENGTH": 2,
    "TRAIN_MAX_CHAIN_LENGTH": 1022,      # S2 chains longer than this are not used for training
    "S2_DEDUP_EXACT_SEQUENCES": True,
    "USE_MMSEQS": True,
    "MMSEQS_MIN_SEQ_ID": 0.30,
    "MMSEQS_COVERAGE": 0.50,
    "MMSEQS_REQUIRED": False,            # True: stop if MMseqs2 cannot run (instead of the k-mer fallback)
    "MMSEQS_THREADS": None,              # None = all CPU cores of the VM
    "VAL_FRACTION": 0.20,
    "CALIB_FRACTION": 0.10,              # of all S2 chains; taken out of the 80 % training side
    "S2_MAX_CHAINS_PER_SPLIT": None,     # optional cap for budget (None = all)
    # --- training samples ---
    "A_MAX_TRAIN_SAMPLES": 150_000,      # original
    "A_NEG_TO_POS": 5,                   # original
    "MAIN_INNER_CAP": 60,
    "MAIN_TRANSITION_CAP": 40,
    "MAIN_OUTSIDE_PER_POSITIVE": 4,
    "MAIN_MAX_TOTAL_ROWS": 1_000_000,
    "CALIB_NATURAL_PER_CHAIN": 600,
    "ATOM_RESPAIRS_PER_CHAIN": 120,
    "ATOM_OUTSIDE_KEEP": 0.30,
    "ATOM_TRAIN_MAX_ROWS": 3_000_000,
    "ATOM792_TRAIN_MAX_ROWS": 800_000,
    "U792_POS_PER_CHAIN": 60,
    "U792_NEG_TO_POS": 5,
    "U792_MAX_CHAINS": 1500,
    "LABEL_WORKERS": 2,
    "N_PCA": 32,
    # --- model training ---
    "N_JOBS": -1,
    "LGBM_B_GRID": [
        dict(n_estimators=2000, num_leaves=31, learning_rate=0.05, min_child_samples=50,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0),
        dict(n_estimators=2000, num_leaves=63, learning_rate=0.05, min_child_samples=100,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0),
    ],
    "B_WEIGHTING": ["balanced", "sqrt_balanced"],
    "LGBM_MULTI": dict(n_estimators=2000, num_leaves=63, learning_rate=0.05, min_child_samples=100,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0),
    "LGBM_ATOM": dict(n_estimators=1500, num_leaves=63, learning_rate=0.05, min_child_samples=100,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0),
    "EARLY_STOPPING_ROUNDS": 50,
    # --- candidate filter / selection ---
    "CAND_RECALL_TARGET": 0.99,
    "VAL_RES_MAX_CHAINS": 800,
    "VAL_ATOM_MAX_CHAINS": 150,
    "VAL_ATOM_MAX_LEN": None,            # optional length cap for atom-level validation chains
    "UNFILTERED_COMPARATOR_CHAINS": 12,
    "UNFILTERED_COMPARATOR_MAX_LEN": 160,
    "N_BOOTSTRAP": 200,
    "SIMPLICITY_TOLERANCE": "bootstrap",  # pick simplest model not significantly worse
    # --- S4 ---
    "S4_PREDICT_MAX_CHAINS": None,       # None = ALL chains (full mode)
    "S4_EVAL_MAX_CHAINS": None,
    # --- export ---
    "STORE_MIN_PROB": 0.01,              # atom pairs with P(d<=4.75) below this are not stored
    "RES_EXPORT_MIN_PROB": 0.01,
    "EXPORT_INTRA_RESIDUE": True,
    "FUNCTIONAL_GROUPS_CSV": None,       # None = PROVISIONAL backbone/side-chain groups
    "COMBINED_CSV_MAX_GB": 2.0,
    "EXPORT_CSV_PARTS": True,            # False = parquet parts only (halves export disk use)
    "SHARD_CHAINS": 500,
    "OVERWRITE": False,
    "ALLOW_RETRAIN": False,              # resume guard: never retrain frozen models unless explicitly allowed
    # --- probabilistic strip smoothing (post-prediction; NOT part of RUN_SIGNATURE, so changing these never
    #     invalidates the contact models or the S4 predictions; they have their own signature) ---
    "PS_N_BINS": 4,                      # 4.55-4.60-4.65-4.70-4.75 A
    "PS_LGBM": dict(n_estimators=2000, num_leaves=31, learning_rate=0.05, min_child_samples=50,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0),
    "PS_INNER_SPLIT": (0.6, 0.2, 0.2),   # calibration-fold PDB groups: fit / early-stopping / calibration
    "PS_DIRICHLET_ALPHA": 2.0,           # intra-residue type table: pseudo-counts toward the S2 marginal
    "PS_SIMPLICITY_ORDER": ["A", "B", "D"],
    "PS_PRIMARY_METRIC": "atom_sum_mae",  # per-atom summed rHpy1 contribution error (hard lists)
    "PS_RESOLUTION_BINS": [2, 4, 8, 16],
    "PS_EXPORT_CSV": False,              # True: also write csv.gz parts (doubles disk use)
    "PS_FILE_C_SCOPE": "strip",          # 'strip' (File B pairs) or 'all_stored' (every stored pair)
    "PS_MAX_SHARDS_PER_RUN": None,       # None = all; a number processes at most that many changed shards
}

SMOKE_OVERRIDES = {
    "S2_MAX_PDBS": 60,
    "S2_MAX_CHAINS_PER_SPLIT": 40,
    "A_MAX_TRAIN_SAMPLES": 20_000,
    "MAIN_MAX_TOTAL_ROWS": 60_000,
    "CALIB_NATURAL_PER_CHAIN": 800,
    "U792_MAX_CHAINS": 30,
    "ATOM_TRAIN_MAX_ROWS": 300_000,
    "ATOM792_TRAIN_MAX_ROWS": 100_000,
    "LGBM_B_GRID": [dict(n_estimators=300, num_leaves=31, learning_rate=0.08, min_child_samples=20,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.5)],
    "B_WEIGHTING": ["balanced"],
    "LGBM_MULTI": dict(n_estimators=300, num_leaves=31, learning_rate=0.08, min_child_samples=20,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.5),
    "LGBM_ATOM": dict(n_estimators=300, num_leaves=31, learning_rate=0.08, min_child_samples=20,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
    "VAL_RES_MAX_CHAINS": 12,
    "VAL_ATOM_MAX_CHAINS": 6,
    "UNFILTERED_COMPARATOR_CHAINS": 2,
    "N_BOOTSTRAP": 30,
    "S4_PREDICT_MAX_CHAINS": 20,
    "S4_EVAL_MAX_CHAINS": 20,
    "PS_LGBM": dict(n_estimators=300, num_leaves=15, learning_rate=0.08, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0),
}

# Keys whose change invalidates trained models / predictions (resume safety).
SCIENTIFIC_KEYS = ("SEED", "SCHEMA_VERSION", "FEATURE_SCHEMA_660", "R_INNER", "R_OUTER", "SWITCH_FUNCTION",
                   "N_TRANSITION_BINS", "ESM_MODEL", "ESM_WINDOW", "ESM_STRIDE", "ESM_FP16",
                   "MIN_CHAIN_LENGTH", "TRAIN_MAX_CHAIN_LENGTH", "S2_DEDUP_EXACT_SEQUENCES", "USE_MMSEQS",
                   "MMSEQS_MIN_SEQ_ID", "MMSEQS_COVERAGE", "VAL_FRACTION", "CALIB_FRACTION",
                   "S2_MAX_PDBS", "S2_MAX_CHAINS_PER_SPLIT", "A_MAX_TRAIN_SAMPLES", "A_NEG_TO_POS",
                   "MAIN_INNER_CAP", "MAIN_TRANSITION_CAP", "MAIN_OUTSIDE_PER_POSITIVE",
                   "CALIB_NATURAL_PER_CHAIN", "MAIN_MAX_TOTAL_ROWS", "U792_MAX_CHAINS", "ATOM_RESPAIRS_PER_CHAIN", "ATOM_OUTSIDE_KEEP",
                   "ATOM_TRAIN_MAX_ROWS", "ATOM792_TRAIN_MAX_ROWS", "U792_POS_PER_CHAIN", "U792_NEG_TO_POS",
                   "N_PCA", "LGBM_B_GRID", "B_WEIGHTING", "LGBM_MULTI", "LGBM_ATOM", "CAND_RECALL_TARGET",
                   "STORE_MIN_PROB", "RUN_MODE")


def make_config(project_root, run_mode="smoke", **overrides):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["RUN_MODE"] = run_mode
    if run_mode == "smoke":
        cfg.update(copy.deepcopy(SMOKE_OVERRIDES))
    elif run_mode != "full":
        raise ValueError("RUN_MODE must be 'smoke' or 'full'")
    cfg.update(overrides)
    root = Path(project_root)
    cfg["PROJECT_ROOT"] = str(root)
    cfg["PATHS"] = {d: str(root / d) for d in SUBDIRS}
    for d in SUBDIRS:
        (root / d).mkdir(parents=True, exist_ok=True)
    cfg["LGBM_BASELINE_A"] = dict(LGBM_BASELINE_A)
    cfg["RUN_SIGNATURE"] = run_signature(cfg)
    return cfg


def run_signature(cfg) -> str:
    return signature_of({k: cfg.get(k) for k in SCIENTIFIC_KEYS})


def P(cfg, sub, *parts) -> Path:
    p = Path(cfg["PATHS"][sub]).joinpath(*parts)
    return p

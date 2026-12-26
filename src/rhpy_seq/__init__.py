"""Sequence-only atom-microenvironment prediction for rHpy1 (S2 -> S4).

Modules
  chemistry   canonical heavy atoms from sequence          switching  Eq. 2 switch + expected weights
  labels      STRUCTURE SIDE (labels/evaluation only)      datasets   S2/S4 preparation, leakage, split
  esm_features faithful 660-feature ESM-2 extraction       sampling   S2 training samples
  atomfeat    sequence-derived atom-pair features          models     LightGBM wrappers + calibration
  smoothing   Methods A-D                                  metrics    natural-prevalence metrics, bootstrap
  pipeline    training / validation stages                 selection  S2-validation selection + freeze
  predict     SEQUENCE-ONLY inference                      evaluate   S4 external evaluation
  export      Files A-F                                    rhpy_interface  rHpy aggregation interface
  sanity      automatic checks                             plots      figures
"""
__version__ = "1.0.0"

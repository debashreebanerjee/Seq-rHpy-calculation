"""MENV functional groups, Rekker fragmental constants and solvent reference values (Hpy_s).

Source of every number in this module
-------------------------------------
The rHpy (MENV) code of the supervising lab, https://github.com/debashreebanerjee/menv-server
(the code cited by the DeltaG_MENV manuscript, "Implementation of rHpy computation"):
  * esp_all_env_allradii.dat  -> functional groups (GROUP blocks), Rekker constant of every atom
                                 (column "Rekker coefficients" read by rdchg.f), radius of every atom
  * smenv_allh.dat            -> Hpy_s of every functional group (all-hydrogen solvent reference, the
                                 file passed to the Fortran program by script3)
  * espmain.f (GTYP)          -> two-letter group type codes (AM, HP, CO, CM, ...)
  * env.f / resfsa.f          -> the Hpy_p, tHpy and rHpy formulas implemented in rhpy_compute.py
These are the Rekker fragmental constants as used by MENV (Bandyopadhyay & Mehler 2008): CH3 0.70,
CH2 0.53, CH 0.24, aromatic CH 0.314 (Phe) / 0.28 (Tyr) / 0.222 (Trp), aliphatic OH -1.491, NH2 -1.428,
NH -1.825, backbone N -1.01 (+0.46 on its H), carbonyl O -1.01, carboxylate O -0.645 each, ...

Hydrogens
---------
MENV adds hydrogens (CHARMM/NAMD) and gives every hydrogen a Rekker constant of 0 EXCEPT
backbone HN (+0.46), His HD1/HE2/HE1 (+0.10 each, HIS is built as HSP) and Trp HE1 (+0.10).
Contacts are predicted for heavy atoms only, so by default the constant of such a polar hydrogen is
FOLDED into its parent heavy atom (N, ND1, NE2, CE1, NE1).  Set fold_polar_h=False to drop them instead.

Termini (CHARMM NTER / CTER patches)
------------------------------------
N-terminal N: -1.028 (NH3+, its three H have 0), no HN.  C-terminal carboxylate: OT1 = OT2 = -0.65.
The sequence-only atom set has no OXT, so by default the C-terminal O gets OT1 + OT2 = -1.30
(fold_missing_oxt=True) or -0.65 (False).

Groups
------
Every group of the MENV data file, with its heavy atoms (PDB names; Ile CD is CD1 in PDB).
Gly has no side-chain group (2 groups), all others 3-5 groups, exactly as smenv_allh.dat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MENV_SOURCE = "github.com/debashreebanerjee/menv-server (esp_all_env_allradii.dat, smenv_allh.dat, espmain.f)"

# --- generated from esp_all_env_allradii.dat (MENV server, github.com/debashreebanerjee/menv-server) ---
# One entry per CHARMM atom of the residue, in file order: (group_no, charmm_name, pdb_name, rekker, radius)
MENV_ATOMS = {
    'A': ('ALA', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.7, 2.06),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'HB3', 'HB3', 0.0, 1.32),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'R': ('ARG', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'CG', 'CG', 0.53, 2.175),
        (2, 'HG1', 'HG1', 0.0, 1.32),
        (2, 'HG2', 'HG2', 0.0, 1.32),
        (3, 'CD', 'CD', 0.53, 2.175),
        (3, 'HD1', 'HD1', 0.0, 1.32),
        (3, 'HD2', 'HD2', 0.0, 1.32),
        (3, 'NE', 'NE', -1.825, 1.85),
        (3, 'HE', 'HE', 0.0, 0.2245),
        (3, 'CZ', 'CZ', 0.15, 2.0),
        (3, 'NH1', 'NH1', -1.428, 1.85),
        (3, 'HH11', 'HH11', 0.0, 0.2245),
        (3, 'HH12', 'HH12', 0.0, 0.2256),
        (3, 'NH2', 'NH2', -1.428, 1.85),
        (3, 'HH21', 'HH21', 0.0, 0.2245),
        (3, 'HH22', 'HH22', 0.0, 0.2245),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.7),
    ]),
    'N': ('ASN', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'CG', 'CG', 0.0, 2.0),
        (2, 'OD1', 'OD1', -1.143, 1.7),
        (2, 'ND2', 'ND2', -0.868, 1.85),
        (2, 'HD21', 'HD21', 0.0, 0.2245),
        (2, 'HD22', 'HD22', 0.0, 0.2245),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'D': ('ASP', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'CG', 'CG', 0.0, 2.0),
        (2, 'OD1', 'OD1', -0.645, 1.7),
        (2, 'OD2', 'OD2', -0.645, 1.7),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'C': ('CYS', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'SG', 'SG', 0.0, 2.0),
        (2, 'HG1', 'HG1', 0.0, 0.45),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'Q': ('GLN', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'CG', 'CG', 0.53, 2.175),
        (3, 'HG1', 'HG1', 0.0, 1.32),
        (3, 'HG2', 'HG2', 0.0, 1.32),
        (3, 'CD', 'CD', 0.0, 2.0),
        (3, 'OE1', 'OE1', -1.143, 1.7),
        (3, 'NE2', 'NE2', -0.868, 1.85),
        (3, 'HE21', 'HE21', 0.0, 0.2245),
        (3, 'HE22', 'HE22', 0.0, 0.2245),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.7),
    ]),
    'E': ('GLU', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'CG', 'CG', 0.53, 2.175),
        (3, 'HG1', 'HG1', 0.0, 1.32),
        (3, 'HG2', 'HG2', 0.0, 1.32),
        (3, 'CD', 'CD', 0.0, 2.0),
        (3, 'OE1', 'OE1', -0.645, 1.7),
        (3, 'OE2', 'OE2', -0.645, 1.7),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.7),
    ]),
    'G': ('GLY', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.53, 2.175),
        (1, 'HA1', 'HA1', 0.0, 1.32),
        (1, 'HA2', 'HA2', 0.0, 1.32),
        (2, 'C', 'C', 0.0, 2.0),
        (2, 'O', 'O', -1.01, 1.7),
    ]),
    'H': ('HSP', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'ND1', 'ND1', -0.032, 1.85),
        (2, 'HD1', 'HD1', 0.1, 0.2245),
        (2, 'NE2', 'NE2', -0.032, 1.85),
        (2, 'HE2', 'HE2', 0.1, 0.2245),
        (2, 'CE1', 'CE1', -0.032, 1.8),
        (2, 'HE1', 'HE1', 0.1, 0.9),
        (2, 'CD2', 'CD2', -0.032, 1.8),
        (2, 'HD2', 'HD2', 0.0, 0.9),
        (2, 'CG', 'CG', -0.032, 1.8),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'I': ('ILE', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.24, 2.275),
        (2, 'HB', 'HB', 0.0, 1.32),
        (2, 'CG2', 'CG2', 0.7, 2.06),
        (2, 'HG21', 'HG21', 0.0, 1.32),
        (2, 'HG22', 'HG22', 0.0, 1.32),
        (2, 'HG23', 'HG23', 0.0, 1.32),
        (2, 'CG1', 'CG1', 0.53, 2.175),
        (2, 'HG11', 'HG11', 0.0, 1.32),
        (2, 'HG12', 'HG12', 0.0, 1.32),
        (2, 'CD', 'CD1', 0.7, 2.06),
        (2, 'HD1', 'HD1', 0.0, 1.32),
        (2, 'HD2', 'HD2', 0.0, 1.32),
        (2, 'HD3', 'HD3', 0.0, 1.32),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'L': ('LEU', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'CG', 'CG', 0.24, 2.275),
        (2, 'HG', 'HG', 0.0, 1.32),
        (2, 'CD1', 'CD1', 0.7, 2.06),
        (2, 'HD11', 'HD11', 0.0, 1.32),
        (2, 'HD12', 'HD12', 0.0, 1.32),
        (2, 'HD13', 'HD13', 0.0, 1.32),
        (2, 'CD2', 'CD2', 0.7, 2.06),
        (2, 'HD21', 'HD21', 0.0, 1.32),
        (2, 'HD22', 'HD22', 0.0, 1.32),
        (2, 'HD23', 'HD23', 0.0, 1.32),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'K': ('LYS', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'CG', 'CG', 0.53, 2.175),
        (2, 'HG1', 'HG1', 0.0, 1.32),
        (2, 'HG2', 'HG2', 0.0, 1.32),
        (2, 'CD', 'CD', 0.53, 2.175),
        (2, 'HD1', 'HD1', 0.0, 1.32),
        (2, 'HD2', 'HD2', 0.0, 1.32),
        (3, 'CE', 'CE', 0.53, 2.175),
        (3, 'HE1', 'HE1', 0.0, 1.32),
        (3, 'HE2', 'HE2', 0.0, 1.32),
        (3, 'NZ', 'NZ', -1.028, 1.85),
        (3, 'HZ1', 'HZ1', 0.0, 0.2245),
        (3, 'HZ2', 'HZ2', 0.0, 0.2245),
        (3, 'HZ3', 'HZ3', 0.0, 0.2245),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.7),
    ]),
    'M': ('MET', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'CG', 'CG', 0.53, 2.175),
        (3, 'HG1', 'HG1', 0.0, 1.32),
        (3, 'HG2', 'HG2', 0.0, 1.32),
        (3, 'SD', 'SD', -0.51, 0.0),
        (3, 'CE', 'CE', 0.7, 2.06),
        (3, 'HE1', 'HE1', 0.0, 1.32),
        (3, 'HE2', 'HE2', 0.0, 1.32),
        (3, 'HE3', 'HE3', 0.0, 1.32),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.7),
    ]),
    'F': ('PHE', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'CG', 'CG', 0.314, 1.9924),
        (3, 'CD1', 'CD1', 0.314, 1.9924),
        (3, 'HD1', 'HD1', 0.0, 1.3582),
        (3, 'CD2', 'CD2', 0.314, 1.9924),
        (3, 'HD2', 'HD2', 0.0, 1.3582),
        (3, 'CE1', 'CE1', 0.314, 1.9942),
        (3, 'HE1', 'HE1', 0.0, 1.3582),
        (3, 'CE2', 'CE2', 0.314, 1.9942),
        (3, 'HE2', 'HE2', 0.0, 1.3582),
        (3, 'CZ', 'CZ', 0.314, 1.9942),
        (3, 'HZ', 'HZ', 0.0, 1.3582),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.7),
    ]),
    'P': ('PRO', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (1, 'CD', 'CD', 0.53, 2.175),
        (1, 'HD1', 'HD1', 0.0, 1.32),
        (1, 'HD2', 'HD2', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'CG', 'CG', 0.53, 2.175),
        (2, 'HG1', 'HG1', 0.0, 1.32),
        (2, 'HG2', 'HG2', 0.0, 1.32),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'S': ('SER', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (2, 'OG', 'OG', -1.491, 1.77),
        (2, 'HG1', 'HG1', 0.0, 0.2245),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
    'T': ('THR', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.24, 2.275),
        (2, 'HB', 'HB', 0.0, 1.32),
        (2, 'OG1', 'OG1', -1.491, 1.77),
        (2, 'HG1', 'HG1', 0.0, 0.2245),
        (3, 'CG2', 'CG2', 0.7, 2.06),
        (3, 'HG21', 'HG21', 0.0, 1.32),
        (3, 'HG22', 'HG22', 0.0, 1.32),
        (3, 'HG23', 'HG23', 0.0, 1.32),
        (4, 'C', 'C', 0.0, 2.0),
        (4, 'O', 'O', -1.01, 1.0),
    ]),
    'W': ('TRP', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'CG', 'CG', 0.222, 1.9942),
        (3, 'CD2', 'CD2', 0.222, 1.8),
        (3, 'CD1', 'CD1', 0.222, 1.9942),
        (3, 'HD1', 'HD1', 0.0, 0.0),
        (3, 'NE1', 'NE1', 0.222, 1.85),
        (3, 'HE1', 'HE1', 0.1, 0.2245),
        (3, 'CE2', 'CE2', 0.222, 1.8),
        (4, 'CE3', 'CE3', 0.222, 1.9942),
        (4, 'HE3', 'HE3', 0.0, 1.3582),
        (4, 'CZ2', 'CZ2', 0.222, 1.9942),
        (4, 'HZ2', 'HZ2', 0.0, 1.3582),
        (4, 'CZ3', 'CZ3', 0.222, 1.9942),
        (4, 'HZ3', 'HZ3', 0.0, 1.3582),
        (4, 'CH2', 'CH2', 0.222, 1.9942),
        (4, 'HH2', 'HH2', 0.0, 1.3582),
        (5, 'C', 'C', 0.0, 2.0),
        (5, 'O', 'O', -1.01, 1.7),
    ]),
    'Y': ('TYR', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.53, 2.175),
        (2, 'HB1', 'HB1', 0.0, 1.32),
        (2, 'HB2', 'HB2', 0.0, 1.32),
        (3, 'CG', 'CG', 0.28, 1.9942),
        (3, 'CD1', 'CD1', 0.28, 1.9942),
        (3, 'HD1', 'HD1', 0.0, 1.3582),
        (3, 'CD2', 'CD2', 0.28, 1.9942),
        (3, 'HD2', 'HD2', 0.0, 1.3582),
        (3, 'CE1', 'CE1', 0.28, 1.9942),
        (3, 'HE1', 'HE1', 0.0, 1.3582),
        (3, 'CE2', 'CE2', 0.28, 1.9942),
        (3, 'HE2', 'HE2', 0.0, 1.3582),
        (4, 'CZ', 'CZ', 0.28, 1.9942),
        (4, 'OH', 'OH', -0.433, 1.77),
        (4, 'HH', 'HH', 0.0, 0.2245),
        (5, 'C', 'C', 0.0, 2.0),
        (5, 'O', 'O', -1.01, 1.7),
    ]),
    'V': ('VAL', [
        (1, 'N', 'N', -1.01, 1.85),
        (1, 'HN', 'HN', 0.46, 0.2245),
        (1, 'CA', 'CA', 0.24, 2.275),
        (1, 'HA', 'HA', 0.0, 1.32),
        (2, 'CB', 'CB', 0.24, 2.275),
        (2, 'HB', 'HB', 0.0, 1.32),
        (2, 'CG1', 'CG1', 0.7, 2.06),
        (2, 'HG11', 'HG11', 0.0, 1.32),
        (2, 'HG12', 'HG12', 0.0, 1.32),
        (2, 'HG13', 'HG13', 0.0, 1.32),
        (2, 'CG2', 'CG2', 0.7, 2.06),
        (2, 'HG21', 'HG21', 0.0, 1.32),
        (2, 'HG22', 'HG22', 0.0, 1.32),
        (2, 'HG23', 'HG23', 0.0, 1.32),
        (3, 'C', 'C', 0.0, 2.0),
        (3, 'O', 'O', -1.01, 1.7),
    ]),
}
GROUP_CODES = {
    'A': ('AM', 'HP', 'CM'),
    'R': ('AM', 'HP', 'GS', 'CM'),
    'N': ('AM', 'AD', 'CM'),
    'D': ('AM', 'CO', 'CM'),
    'C': ('AM', 'TO', 'CM'),
    'Q': ('AM', 'HP', 'AD', 'CM'),
    'E': ('AM', 'HP', 'CO', 'CM'),
    'G': ('AM', 'CM'),
    'H': ('AM', 'HS', 'CM'),
    'I': ('AM', 'HP', 'CM'),
    'L': ('AM', 'HP', 'CM'),
    'K': ('AM', 'HP', 'AS', 'CM'),
    'M': ('AM', 'HP', 'TE', 'CM'),
    'F': ('AM', 'HP', 'RS', 'CM'),
    'P': ('AP', 'HP', 'CM'),
    'S': ('AM', 'OL', 'CM'),
    'T': ('AM', 'OL', 'HP', 'CM'),
    'W': ('AM', 'HP', 'RS', 'RS', 'CM'),
    'Y': ('AM', 'HP', 'RS', 'PH', 'CM'),
    'V': ('AM', 'HP', 'CM'),
}


# smenv_allh.dat, verbatim (residue, Hpy_s of group 1, group 2, ...).  HIS/HSD/HSE/HSP rows are identical.
SMENV_ALLH_DAT = """GRD,0.000,/
HIS,-10.923,-27.219,-6.765,/
HSP,-10.923,-27.219,-6.765,/
HSC,-10.923,-27.219,-6.765,/
HSD,-10.923,-27.219,-6.765,/
HSE,-10.923,-27.219,-6.765,/
GLU,-10.391,-8.807,-16.415,-7.749,/
ASP,-9.474,-16.590,-6.230,/
TYR,-9.241,-8.682,-21.232,-8.127,-7.216,/
LYS,-9.700,-19.929,-19.400,-7.046,/
ARG,-10.682,-15.418,-28.486,-7.179,/
SER,-11.245,-15.061,-7.704,/
THR,-8.858,-13.125,-12.781,-8.350,/
CYS,-9.188,-17.109,-7.969,/
GLY,-14.249,-9.317,/
ALA,-10.514,-13.516,-7.706,/
LEU,-9.238,-24.912,-6.639,/
ILE,-8.051,-26.398,-6.111,/
VAL,-10.181,-22.463,-7.600,/
TRP,-8.314,-8.689,-14.066,-20.066,-6.228,/
GLN,-9.076,-9.026,-19.416,-7.739,/
ASN,-9.971,-20.634,-7.450,/
PHE,-9.931,-8.342,-24.399,-7.305,/
PRO,-15.178,-16.136,-7.725,/
MET,-10.942,-8.769,-20.739,-8.552,/
GDP,-16.424,-11.320,-11.149,-6.321,-13.010,-14.259,-12.541,-6.818,-10.000,-10.870,/
GTP,-16.025,-11.822,-13.592,-11.261,-5.419,-13.239,-12.822,-12.416,-8.333,-11.541,-10.916,/
GDQ,-58.484,/
GTQ,-66.613,/
GDR,-16.424,-11.320,-43.939,/
GTR,-16.025,-11.822,-13.592,-45.057,/
OCT,-50.888,/
ALY,-9.700,-19.929,-19.400,-7.046,-13.516,/
"""

THREE_TO_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
                "HIS": "H", "HSP": "H", "HSD": "H", "HSE": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M",
                "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

# polar hydrogens with a non-zero Rekker constant -> heavy atom they are bonded to (PDB names)
H_PARENT = {("H", "HD1"): "ND1", ("H", "HE2"): "NE2", ("H", "HE1"): "CE1", ("W", "HE1"): "NE1"}
NTER_N_REKKER = -1.028
CTER_O_REKKER = -0.65


def parse_smenv(text=SMENV_ALLH_DAT):
    """{residue three-letter: [Hpy_s group 1, group 2, ...]} from the smenv_*.dat format."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        name, rest = line[:3], line[4:]
        vals = [v for v in rest.replace("/", ",").split(",") if v.strip()]
        out[name] = [float(v) for v in vals]
    return out


HPYS_ALLH = parse_smenv()


def _hpys_one_letter():
    out = {}
    for a1, (r3, _) in MENV_ATOMS.items():
        key = "HIS" if a1 == "H" else r3
        vals = HPYS_ALLH[key]
        if len(vals) != len(GROUP_CODES[a1]):
            raise RuntimeError(f"smenv_allh.dat has {len(vals)} values for {key}, groups: {GROUP_CODES[a1]}")
        out[a1] = vals
    return out


HPYS = _hpys_one_letter()


def functional_groups():
    """{aa: [(group_index (1-based), group_code, (heavy atoms...)), ...]} in MENV order."""
    out = {}
    for a1, (_, atoms) in MENV_ATOMS.items():
        groups = []
        for g, code in enumerate(GROUP_CODES[a1], start=1):
            heavy = tuple(p for (gg, ch, p, rk, rv) in atoms if gg == g and not ch.startswith("H"))
            groups.append((g, code, heavy))
        out[a1] = groups
    return out


GROUPS = functional_groups()
ATOM_GROUP = {(a1, atom): (g, code) for a1, gl in GROUPS.items() for g, code, atoms in gl for atom in atoms}


def rekker_heavy(fold_polar_h=True):
    """{(aa, pdb heavy atom): Rekker constant}; polar-H constants folded into the parent if requested."""
    out = {}
    for a1, (_, atoms) in MENV_ATOMS.items():
        for g, ch, p, rk, rv in atoms:
            if not ch.startswith("H"):
                out[(a1, p)] = rk
    if fold_polar_h:
        for a1, (_, atoms) in MENV_ATOMS.items():
            for g, ch, p, rk, rv in atoms:
                if ch.startswith("H") and rk != 0.0:
                    parent = "N" if ch == "HN" else H_PARENT[(a1, ch)]
                    out[(a1, parent)] = round(out[(a1, parent)] + rk, 6)
    return out


def radii_heavy():
    return {(a1, p): rv for a1, (_, atoms) in MENV_ATOMS.items() for g, ch, p, rk, rv in atoms if not ch.startswith("H")}


def chain_atom_rekker(aa, atom_name, res_idx, L, fold_polar_h=True, fold_missing_oxt=True, termini=True):
    """Rekker constant of every heavy atom of a chain (arrays aligned with chemistry.build_chain_atom_table).
    Terminal patches are applied to residue 0 (N) and residue L-1 (O)."""
    table = rekker_heavy(fold_polar_h)
    aa = np.asarray(aa).astype(str)
    atom_name = np.asarray(atom_name).astype(str)
    res_idx = np.asarray(res_idx)
    rk = np.array([table.get((a, n), np.nan) for a, n in zip(aa, atom_name)], dtype=np.float64)
    if termini and len(rk):
        rk[(res_idx == 0) & (atom_name == "N")] = NTER_N_REKKER
        rk[(res_idx == L - 1) & (atom_name == "O")] = CTER_O_REKKER * (2 if fold_missing_oxt else 1)
    return rk


def rekker_table(fold_polar_h=True):
    rows = []
    heavy = rekker_heavy(False)
    folded = rekker_heavy(True)
    rad = radii_heavy()
    for (a1, p), v in sorted(heavy.items()):
        g, code = ATOM_GROUP[(a1, p)]
        rows.append(dict(residue=a1, residue_charmm=MENV_ATOMS[a1][0], atom=p, group_index=g, group_code=code,
                         rekker_heavy_atom=v, rekker_with_polar_h_folded=folded[(a1, p)],
                         rekker_used=folded[(a1, p)] if fold_polar_h else v, menv_radius=rad[(a1, p)],
                         source=MENV_SOURCE))
    rows.append(dict(residue="*", residue_charmm="NTER", atom="N (N-terminal residue)", group_index=1, group_code="AM",
                     rekker_heavy_atom=NTER_N_REKKER, rekker_with_polar_h_folded=NTER_N_REKKER,
                     rekker_used=NTER_N_REKKER, menv_radius=1.85, source=MENV_SOURCE + " PRES NTER"))
    rows.append(dict(residue="*", residue_charmm="CTER", atom="O (C-terminal residue; OT1, + OT2 folded)",
                     group_index=-1, group_code="CM", rekker_heavy_atom=CTER_O_REKKER,
                     rekker_with_polar_h_folded=2 * CTER_O_REKKER, rekker_used=2 * CTER_O_REKKER, menv_radius=1.7,
                     source=MENV_SOURCE + " PRES CTER"))
    return pd.DataFrame(rows)


def hydrogen_table():
    rows = []
    for a1, (r3, atoms) in MENV_ATOMS.items():
        for g, ch, p, rk, rv in atoms:
            if ch.startswith("H"):
                rows.append(dict(residue=a1, residue_charmm=r3, hydrogen=ch, group_index=g, rekker=rk, menv_radius=rv,
                                 folded_into=("N" if ch == "HN" else H_PARENT.get((a1, ch), "")) if rk else ""))
    return pd.DataFrame(rows)


def groups_table():
    rows = []
    for a1, gl in GROUPS.items():
        for g, code, atoms in gl:
            rows.append(dict(residue=a1, residue_charmm=MENV_ATOMS[a1][0], group_index=g, group_code=code,
                             heavy_atoms=";".join(atoms), hpy_s=HPYS[a1][g - 1], source=MENV_SOURCE))
    return pd.DataFrame(rows)


def write_reference_tables(out_dir):
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    groups_table().to_csv(out / "menv_functional_groups_and_hpys.csv", index=False)
    rekker_table().to_csv(out / "menv_rekker_fragment_constants.csv", index=False)
    hydrogen_table().to_csv(out / "menv_hydrogen_rekker_constants.csv", index=False)
    return [str(out / n) for n in ("menv_functional_groups_and_hpys.csv", "menv_rekker_fragment_constants.csv",
                                   "menv_hydrogen_rekker_constants.csv")]


def chain_groups(sequence):
    """Every functional group of a sequence: DataFrame(res_idx0, res_aa, group_index, group_code, heavy_atoms, hpy_s).
    Non-canonical letters get no group (they get no atoms either)."""
    rows = []
    for i, a in enumerate(sequence):
        for g, code, atoms in GROUPS.get(a, ()):
            rows.append((i, a, g, code, ";".join(atoms), HPYS[a][g - 1]))
    return pd.DataFrame(rows, columns=["res_idx0", "res_aa", "group_index", "group_code", "group_atoms", "hpy_s"])


def n_groups(sequence):
    return int(sum(len(GROUPS.get(a, ())) for a in sequence))

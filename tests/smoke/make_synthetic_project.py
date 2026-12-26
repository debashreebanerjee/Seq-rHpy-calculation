"""Build a SYNTHETIC project for an offline end-to-end smoke test of the whole HPC pipeline.

    python tests/smoke/make_synthetic_project.py <project_dir> <inputs_dir>

Mirrors a real fresh run: the four input files go to <inputs_dir> (like raghav_rhpy/inputs/):
  s4_deduplicated.fasta              S4 chains
  MENV_Calculation_Draft(1).docx     a minimal .docx whose "Table S2" lists 70 synthetic S2 PDB IDs
  rsa_predictions_raw.json           fake predicted RSA for every S4 chain
  menv_results.json                  fake "actual" MENV rHpy for EVERY S4 chain (nested MENV JSON format)
and, to stand in for the RCSB downloads (no internet in the smoke test), the structure files go to
  <project_dir>/pdb_ground_truth/structures/*.pdb.gz   compact random-walk proteins, every canonical heavy atom

Nothing here is scientifically meaningful: it only proves that every stage runs, resumes and writes its outputs
(no network, tiny random-weight ESM-2 via RHPY_LOCAL_TEST=1).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rhpy_seq import menv_tables as MT                   # noqa: E402
from rhpy_seq.chemistry import CANONICAL_ATOMS          # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
THREE = {v: k for k, v in MT.THREE_TO_ONE.items() if len(k) == 3}
THREE.update(dict(A="ALA", C="CYS", D="ASP", E="GLU", F="PHE", G="GLY", H="HIS", I="ILE", K="LYS", L="LEU", M="MET",
                  N="ASN", P="PRO", Q="GLN", R="ARG", S="SER", T="THR", V="VAL", W="TRP", Y="TYR"))


def walk(L, rng):
    """Compact self-avoiding-ish random walk of CA positions (3.8 A steps, pulled to the centre)."""
    X = np.zeros((L, 3))
    for i in range(1, L):
        for _ in range(50):
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            cand = X[i - 1] + 3.8 * v - 0.08 * X[i - 1]
            if i < 3 or np.min(np.linalg.norm(X[: i - 1] - cand, axis=1)) > 4.2:
                break
        X[i] = cand
    return X


def residue_atoms(aa, ca, nxt, rng):
    out = {}
    d = nxt - ca
    d = d / (np.linalg.norm(d) + 1e-9)
    perp = np.cross(d, rng.normal(size=3))
    perp /= np.linalg.norm(perp) + 1e-9
    out["N"] = ca - 1.45 * d + 0.3 * perp
    out["CA"] = ca
    out["C"] = ca + 1.52 * d + 0.2 * perp
    out["O"] = out["C"] + 1.23 * perp
    side = [a for a in CANONICAL_ATOMS[aa] if a not in ("N", "CA", "C", "O")]
    pos = ca.copy()
    sdir = -perp + 0.3 * rng.normal(size=3)
    sdir /= np.linalg.norm(sdir)
    for a in side:
        pos = pos + 1.5 * sdir + 0.4 * rng.normal(size=3)
        out[a] = pos.copy()
    return out


def pdb_text(pdb_id, chains, rng):
    lines, serial, coords = [f"HEADER    SYNTHETIC PROTEIN                       01-JAN-26   {pdb_id}"], 1, {}
    for ci, (ch, seq) in enumerate(chains.items()):
        ca = walk(len(seq), rng) + np.array([40.0 * ci, 0, 0])
        coords[ch] = []
        for i, aa in enumerate(seq):
            nxt = ca[i + 1] if i + 1 < len(seq) else ca[i] + (ca[i] - ca[i - 1])
            atoms = residue_atoms(aa, ca[i], nxt, rng)
            coords[ch].append(atoms)
            for name, xyz in atoms.items():
                nm = name if len(name) == 4 else " " + name.ljust(3)
                lines.append(f"ATOM  {serial:5d} {nm} {THREE[aa]} {ch}{i + 1:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}"
                             f"{xyz[2]:8.3f}  1.00 20.00          {name[0]:>2s}")
                serial += 1
        lines.append(f"TER   {serial:5d}      {THREE[seq[-1]]} {ch}{len(seq):4d}")
        serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n", coords


def burial(coords_chain):
    """Neighbour count of every residue (heavy atoms of other residues within 8 A of its CA)."""
    ca = np.array([r["CA"] for r in coords_chain])
    allat = np.vstack([np.array(list(r.values())) for r in coords_chain])
    owner = np.concatenate([[i] * len(r) for i, r in enumerate(coords_chain)])
    out = []
    for i, x in enumerate(ca):
        dd = np.linalg.norm(allat - x, axis=1)
        out.append(int(((dd < 8.0) & (owner != i)).sum()))
    return np.asarray(out, float)


def write_docx(path, ids):
    """Minimal .docx (only word/document.xml is read by the pipeline) with a 'Table S2' of quoted PDB IDs."""
    import zipfile
    paras = ["Supplementary information", "Table S2. PDB entries of the S2 data set",
             ", ".join(f"'{i}'" for i in ids), "Table S4. Test set (see FASTA)"]
    body = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in paras)
    xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.'
           f'openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    ct = ('<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/'
          'content-types"><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
          'officedocument.wordprocessingml.document.main+xml"/></Types>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("word/document.xml", xml)


def main(root, inputs=None):
    root = Path(root)
    rng = np.random.default_rng(7)
    inp, sdir = Path(inputs) if inputs else root / "inputs", root / "pdb_ground_truth" / "structures"
    inp.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    # ---- S2 ----
    s2_ids = [f"{d}S{k:02d}" for d, k in zip([1 + (i % 9) for i in range(70)], range(70))]
    for pid in s2_ids:
        nch = 1 + int(rng.random() < 0.3)
        chains = {chr(65 + c): "".join(rng.choice(list(AA), size=int(rng.integers(40, 110)))) for c in range(nch)}
        txt, _ = pdb_text(pid, chains, rng)
        with gzip.open(sdir / f"{pid}.pdb.gz", "wt") as f:
            f.write(txt)
    write_docx(inp / "MENV_Calculation_Draft(1).docx", s2_ids)
    # ---- S4 ----
    s4_ids = [f"9T{k:02d}" for k in range(8)]
    fasta, rsa, prot = [], [], {}
    for n, pid in enumerate(s4_ids):
        nch = 2 if n < 3 else 1
        chains = {chr(65 + c): "".join(rng.choice(list(AA), size=int(rng.integers(50, 140)))) for c in range(nch)}
        if n == 1:                                   # homodimer: identical chains (redundancy check)
            chains["B"] = chains["A"]
        txt, coords = pdb_text(pid, chains, rng)
        with gzip.open(sdir / f"{pid}.pdb.gz", "wt") as f:
            f.write(txt)
        for ch, seq in chains.items():
            uid = f"{pid}_{ch}"
            fasta.append(f">{uid}\n{seq}")
            b = burial(coords[ch])
            r = np.clip(1.0 - (b - b.min()) / (np.ptp(b) + 1e-9) + rng.normal(scale=0.1, size=len(b)), -0.05, 1.1)
            rsa.append(dict(id=uid, true_pred=[float(x) for x in r]))
            if True:                                 # actual rHpy for EVERY S4 chain (as in the real run)
                res = []
                for i, aa in enumerate(seq):
                    grs = []
                    for g, code, atoms in MT.GROUPS[aa]:
                        hs = MT.HPYS[aa][g - 1]
                        bf = float(np.clip(1 - r[i] + rng.normal(scale=0.05), 0, 1))
                        hpya = -0.05 * b[i] + rng.normal(scale=1.0)
                        rh = (bf * hpya + (1 - bf) * hs) / hs
                        grs.append(dict(group_no=g, group_type=code, buried_fraction=bf, rhpy=float(rh),
                                        rfhp_protein=float(hpya), rfht_total=float(bf * hpya + (1 - bf) * hs)))
                    res.append(dict(fasta_pos=i + 1, pdb_resseq=i + 1, resname=THREE[aa], aa=aa, groups=grs))
                prot[uid] = dict(pdb_id=pid, chain=ch, residues=res)
    (inp / "s4_deduplicated.fasta").write_text("\n".join(fasta) + "\n")
    (inp / "rsa_predictions_raw.json").write_text(json.dumps(rsa))
    (inp / "menv_results.json").write_text(json.dumps(dict(proteins=prot)))
    print(f"synthetic project in {root}: {len(s2_ids)} S2 entries, {len(fasta)} S4 chains, {len(prot)} with actual rHpy")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "smoke_project", sys.argv[2] if len(sys.argv) > 2 else None)

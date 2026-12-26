"""Stream the 1.8 GB MENV results into a compact table."""
import json, sys, os
import numpy as np
import pandas as pd

SRC = "/home/claude/newdata/menv/menv_results.json"
OUT = "/home/claude/newdata/menv_groups.parquet"

chains, pos, gtype, bf, rhpy = [], [], [], [], []
n_no_pos = 0
n_chain = 0
legend = None

with open(SRC) as f:
    first = f.readline()              # header line, ends with '"proteins": {'
    head = json.loads(first + "}}" if not first.rstrip().endswith("{") else
                      first.rstrip()[:-len('"proteins": {')].rstrip().rstrip(",") + "}")
    legend = head.get("group_legend", {})
    for line in f:
        line = line.strip().rstrip(",")
        if line in ("}}", "}", ""):
            continue
        # each line is  "CHAIN": { ... }
        key, _, body = line.partition(": ")
        uid = key.strip().strip('"')
        try:
            rec = json.loads(body)
        except json.JSONDecodeError:
            continue
        n_chain += 1
        for res in rec.get("residues", []):
            fp = res.get("fasta_pos")
            for g in res.get("groups", []):
                if fp is None:
                    n_no_pos += 1
                    continue
                chains.append(uid); pos.append(fp)
                gtype.append(g["group_type"])
                bf.append(g["buried_fraction"])
                rhpy.append(g["rhpy"])

df = pd.DataFrame({"chain_uid": pd.array(chains, dtype="string"),
                   "fasta_pos": np.asarray(pos, dtype=np.int32),
                   "group_type": pd.array(gtype, dtype="string"),
                   "buried_fraction": np.asarray(bf, dtype=np.float32),
                   "rhpy": np.asarray(rhpy, dtype=np.float32)})
df["chain_uid"] = df["chain_uid"].astype("category")
df["group_type"] = df["group_type"].astype("category")
df.to_parquet(OUT, index=False)
json.dump(legend, open("/home/claude/newdata/group_legend.json", "w"), indent=1)
print("chains parsed:", n_chain)
print("groups with a FASTA position:", len(df))
print("groups without a FASTA position (dropped):", n_no_pos)
print("group types:", sorted(df.group_type.cat.categories.tolist()))
print("saved", OUT, "%.0f MB" % (os.path.getsize(OUT) / 1e6))

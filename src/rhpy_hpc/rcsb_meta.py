"""RCSB metadata (resolution, experimental method, keywords, title, organism, Pfam, UniProt) via the RCSB
GraphQL data API.  Used for Experiment 2 (same UniProt protein under a different PDB ID) and Experiment 5
(performance by structural quality / protein class / family).  Results are cached in
project/derived/rcsb_metadata.json; entries already cached are never fetched again.  Needs internet: on HPCs
without internet the cache can be filled beforehand with scripts/prefetch.sh."""
from __future__ import annotations

import json
import time
from pathlib import Path

URL = "https://data.rcsb.org/graphql"

Q_FULL = """query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id
  rcsb_entry_info{ resolution_combined experimental_method polymer_entity_count_protein }
  struct_keywords{ pdbx_keywords } struct{ title }
  polymer_entities{ rcsb_polymer_entity_container_identifiers{ auth_asym_ids uniprot_ids }
                    rcsb_polymer_entity_annotation{ type annotation_id name }
                    rcsb_entity_source_organism{ scientific_name } } } }"""

Q_UNIPROT = """query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id
  polymer_entities{ rcsb_polymer_entity_container_identifiers{ auth_asym_ids uniprot_ids } } } }"""


def _post(query, ids, timeout=60, retries=3):
    import requests
    last = None
    for a in range(retries):
        try:
            r = requests.post(URL, json={"query": query, "variables": {"ids": ids}}, timeout=timeout)
            r.raise_for_status()
            return (r.json().get("data") or {}).get("entries") or []
        except Exception as exc:          # noqa: BLE001
            last = exc
            time.sleep(3 * (a + 1))
    raise RuntimeError(f"RCSB GraphQL failed: {last}")


def _parse_full(e):
    info = e.get("rcsb_entry_info") or {}
    res = info.get("resolution_combined") or []
    out = dict(resolution=float(res[0]) if res else None, method=info.get("experimental_method"),
               keywords=(e.get("struct_keywords") or {}).get("pdbx_keywords"),
               title=(e.get("struct") or {}).get("title"), chains={})
    for pe in e.get("polymer_entities") or []:
        ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        pf = sorted({a.get("annotation_id") for a in (pe.get("rcsb_polymer_entity_annotation") or [])
                     if a and a.get("type") == "Pfam" and a.get("annotation_id")})
        pfn = sorted({a.get("name") for a in (pe.get("rcsb_polymer_entity_annotation") or [])
                      if a and a.get("type") == "Pfam" and a.get("name")})
        org = sorted({o.get("scientific_name") for o in (pe.get("rcsb_entity_source_organism") or [])
                      if o and o.get("scientific_name")})
        for ch in ids.get("auth_asym_ids") or []:
            out["chains"][ch] = dict(uniprot=ids.get("uniprot_ids") or [], pfam=pf, pfam_names=pfn, organism=org)
    return out


def _parse_uniprot(e):
    out = {}
    for pe in e.get("polymer_entities") or []:
        ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        for ch in ids.get("auth_asym_ids") or []:
            out[ch] = ids.get("uniprot_ids") or []
    return out


def fetch(cache_path, eval_ids, s2_ids=(), log=print, batch=100):
    cache_path = Path(cache_path)
    data = json.loads(cache_path.read_text()) if cache_path.exists() else {"entries": {}, "s2_uniprot": {}}
    data.setdefault("entries", {})
    data.setdefault("s2_uniprot", {})
    todo_e = [i for i in sorted(set(eval_ids)) if i not in data["entries"]]
    todo_s = [i for i in sorted(set(s2_ids)) if i not in data["s2_uniprot"]]
    if not todo_e and not todo_s:
        log(f"RCSB metadata: all {len(data['entries'])} evaluation entries cached")
        return data
    try:
        _post(Q_UNIPROT, ["1CRN"], timeout=15, retries=1)
    except Exception as exc:              # noqa: BLE001
        log(f"RCSB data API not reachable ({exc}); metadata skipped")
        return None if not data["entries"] else data
    for s in range(0, len(todo_e), batch):
        for e in _post(Q_FULL, todo_e[s: s + batch]):
            if e:
                data["entries"][e["rcsb_id"].upper()] = _parse_full(e)
    for s in range(0, len(todo_s), batch):
        for e in _post(Q_UNIPROT, todo_s[s: s + batch]):
            if e:
                data["s2_uniprot"][e["rcsb_id"].upper()] = _parse_uniprot(e)
        if (s // batch) % 10 == 0:
            log(f"RCSB UniProt mapping of S2 entries: {min(s + batch, len(todo_s))}/{len(todo_s)}")
    data["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, indent=1))
    log(f"RCSB metadata: {len(data['entries'])} evaluation entries, {len(data['s2_uniprot'])} S2 entries cached")
    return data


def load(cache_path):
    p = Path(cache_path)
    return json.loads(p.read_text()) if p.exists() else None

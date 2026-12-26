"""
screen.py -- novelty screening for generated molecules.

Given a file of SMILES your generator produced, this answers, for each one:
  * is it already in PubChem (exact structure, by InChIKey)?
  * if novel, what is the closest known compound, and how close?

    python screen.py verify "C:\\...\\store" --sample 2000
    python screen.py run    "C:\\...\\store" generated.smi --output screened.csv
    python screen.py run    "C:\\...\\store" generated.smi --analogues --output screened.csv

`verify` FIRST, and before you trust any novelty call. It checks that the
InChIKeys in your store actually correspond to the SMILES stored beside them.
If the parquet's inchikey column was computed from the ORIGINAL compound and
desalted_smiles was derived afterwards, the two disagree, every lookup misses,
and everything is reported novel. Five seconds now, or a wrong novelty claim
in a paper later.
"""

import argparse, csv, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _ensure_dir(path):
    """Create the parent directory of an output file, if it is missing.

    Called before the work starts, not at the point of writing: these CSVs
    are written when a run finishes, so a missing folder used to discard
    the whole run at the last instant.
    """
    if path:
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)


def _store(d):
    from pubchem_pq import Store
    return Store(d)


def canonical_and_key(smiles, like_library=False):
    """-> (canonical parent SMILES, InChIKey) or (None, None).

    The structure is desalted first, so a generated molecule that differs
    from a known compound only by a counter-ion is keyed as that compound
    and reported KNOWN. Salt forms are not new chemical matter.

    Protonation state is also neutralised, which can only increase the
    chance of matching the library. Pass like_library=True to skip that and
    key exactly as the library was built -- used by `verify`, so that the
    check compares like with like rather than flagging every charged
    structure in the library as a mismatch.
    """
    from chem import desalted_key
    return desalted_key(smiles, do_neutralize=not like_library)


# ------------------------------------------------------------------ verify
def verify(store_dir, sample=2000):
    from pubchem_pq import normalize_key
    store = _store(store_dir)
    n = len(store)
    stride = max(1, n // sample)
    rows = list(range(0, n, stride))[:sample]

    print(f"store  : {n:,} molecules")
    print(f"testing: {len(rows):,} rows\n")
    print("Recomputing the InChIKey from each stored SMILES and checking it")
    print("matches the key the store was built from.\n")

    match = miss = bad = 0
    examples = []
    for row in rows:
        smi = store.smiles_at(row)
        _, key = canonical_and_key(smi, like_library=True)
        if key is None:
            bad += 1
            continue
        hit = store.lookup(key)
        if hit is not None and int(hit["cid"]) == int(store.cids[row]):
            match += 1
        else:
            miss += 1
            if len(examples) < 5:
                examples.append((int(store.cids[row]), smi, key))

    pct = 100 * match / max(match + miss, 1)
    print(f"  matched      : {match:,}  ({pct:.2f}%)")
    print(f"  not matched  : {miss:,}")
    print(f"  unparsable   : {bad:,}")
    if examples:
        print("\n  examples that did not match:")
        for cid, smi, key in examples:
            print(f"    cid {cid}  {smi}")
            print(f"      recomputed key {key}")
    print()
    if pct > 99:
        print("  GOOD -- the stored keys match the stored SMILES. Novelty")
        print("  lookups on generated molecules will behave correctly.")
    elif pct > 50:
        print("  MIXED -- a meaningful fraction disagree. Likely stereochemistry")
        print("  or salt handling differing between your parquet's inchikey")
        print("  column and its desalted_smiles column.")
    else:
        print("  BROKEN -- the inchikey column does not describe the")
        print("  desalted_smiles column. Rebuild the store with keys recomputed")
        print("  from desalted_smiles, or every molecule will look novel.")
    return pct


# --------------------------------------------------------------------- run
def run(store_dir, smiles_file, output=None, analogues=False,
        candidates=20000, min_tanimoto=0.2, check_stereo=True):
    store = _store(store_dir)
    with open(smiles_file) as f:
        queries = [ln.split()[0] for ln in f
                   if ln.strip() and not ln.startswith("#")]
    print(f"screening {len(queries):,} generated molecules "
          f"against {len(store):,} PubChem compounds\n")

    t0 = time.perf_counter()
    rows = []
    keys, idxmap = [], []
    for i, smi in enumerate(queries):
        canon, key = canonical_and_key(smi)
        if canon is None:
            rows.append({"input": smi, "canonical": "", "inchikey": "",
                         "status": "UNPARSABLE", "pubchem_cid": "",
                         "nearest_cid": "", "nearest_smiles": "",
                         "nearest_tanimoto": ""})
            continue
        rows.append({"input": smi, "canonical": canon, "inchikey": key,
                     "status": "", "pubchem_cid": "", "nearest_cid": "",
                     "nearest_smiles": "", "nearest_tanimoto": ""})
        keys.append(key); idxmap.append(len(rows) - 1)

    pos = store.positions(keys)
    from chem import classify_novelty
    for k, (key, p) in enumerate(zip(keys, pos.tolist())):
        r = rows[idxmap[k]]
        r["status"], r["pubchem_cid"] = classify_novelty(
            store, r.get("canonical") or r.get("input"), key, p,
            check_stereo=check_stereo)
    dt = time.perf_counter() - t0

    known = sum(1 for r in rows if r["status"] == "KNOWN")
    stereo = sum(1 for r in rows if r["status"] == "KNOWN_STEREOISOMER")
    novel = sum(1 for r in rows if r["status"] == "NOVEL")
    bad = sum(1 for r in rows if r["status"] == "UNPARSABLE")
    print(f"  KNOWN      : {known:,}")
    if stereo:
        print(f"  KNOWN as a stereoisomer : {stereo:,}")
    print(f"  NOVEL      : {novel:,}")
    print(f"  UNPARSABLE : {bad:,}")
    print(f"  ({dt:.2f} s)")

    if analogues and novel:
        print(f"\nfinding the closest known compound for each novel molecule")
        from morgan_index import MorganIndex
        idx = MorganIndex(store_dir)
        t0 = time.perf_counter()
        todo = [r for r in rows if r["status"] == "NOVEL"]
        for j, r in enumerate(todo, 1):
            hits, _, _, _ = idx.search(r["canonical"],
                                       threshold=min_tanimoto, n=1)
            if hits:
                r["nearest_cid"] = hits[0]["cid"]
                r["nearest_smiles"] = hits[0]["smiles"]
                r["nearest_tanimoto"] = round(hits[0]["tanimoto"], 4)
            if j % 10 == 0 or j == len(todo):
                print(f"  {j}/{len(todo)}  "
                      f"({(time.perf_counter() - t0) / j:.1f} s each)",
                      flush=True)

    print(f"\n{'status':<11} {'tanim':>6}  molecule")
    for r in rows[:25]:
        t = r["nearest_tanimoto"]
        print(f"{r['status']:<11} {str(t) if t != '' else '':>6}  "
              f"{r['canonical'] or r['input']}")
    if len(rows) > 25:
        print(f"... and {len(rows) - 25} more")

    if output:
        _ensure_dir(output)
        with open(output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "input", "canonical", "inchikey", "status", "pubchem_cid",
                "nearest_cid", "nearest_smiles", "nearest_tanimoto"])
            w.writeheader(); w.writerows(rows)
        print(f"\nsaved to {output}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("store_dir")
    v.add_argument("--sample", type=int, default=2000)
    r = sub.add_parser("run"); r.add_argument("store_dir")
    r.add_argument("smiles_file")
    r.add_argument("--output")
    r.add_argument("--no-stereo-check", action="store_true",
                   help="report novelty on the exact InChIKey alone. By "
                        "default a structure with unassigned stereocentres "
                        "is also checked against its stereoisomers.")
    r.add_argument("--analogues", action="store_true",
                   help="also find the closest known compound (needs morgan_index)")
    r.add_argument("--min-tanimoto", type=float, default=0.2)
    x = p.parse_args()
    if x.cmd == "verify":
        verify(x.store_dir, x.sample)
    else:
        run(x.store_dir, x.smiles_file, x.output, x.analogues,
            min_tanimoto=x.min_tanimoto,
            check_stereo=not x.no_stereo_check)


if __name__ == "__main__":
    main()

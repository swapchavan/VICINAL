"""
local_cddd.py -- locality-first CDDD search with an incremental cache.

The idea (yours): Morgan fingerprints are cheap over all 113.6M and good at
finding the right NEIGHBOURHOOD. CDDD is expensive but good at RANKING within
one. So use each for what it is good at:

  1. Morgan Tanimoto over all 113.6M         -> a locality of ~20k molecules
  2. CDDD-encode that locality, ONCE         -> cached on disk forever
  3. exact CDDD distances within the locality -> final ranking
  4. InChIKey store                           -> which hits are novel

The cache is what makes this practical. A first query into new chemistry pays
~5 min of encoding; every later query overlapping that region is seconds. You
never encode the 85M molecules you never look at.

  <store>/cddd_cache_rows.u32   store rows that have been encoded
  <store>/cddd_cache_emb.f32    their 512-d embeddings, same order

Prerequisites: pubchem_pq.py store built, morgan_index.py build run.

    python local_cddd.py search "C:\\...\\store" --smiles "CCOc1ccccc1" ^
        --candidates 20000 --radius 2.0 --n 100 --output hits.csv

    python local_cddd.py warm "C:\\...\\store" --scaffolds series.smi ^
        --candidates 20000            # pre-encode overnight, queries then fast

    python local_cddd.py cache "C:\\...\\store"       # how much is cached
"""

import argparse, csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROWS_NAME = "cddd_cache_rows.u32"
EMB_NAME = "cddd_cache_emb.f32"
STAMP_NAME = "cddd_cache_store.json"
DIM = 512


def _store(d):
    from pubchem_pq import Store
    return Store(d)


def _model():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from jax_cddd.inference import CDDDModel
    return CDDDModel()


def _encode(model, smis):
    v = np.asarray(model.seq_to_emb(smis), dtype=np.float32)
    v = v.reshape(len(smis), -1)
    if v.shape[1] != DIM:
        raise ValueError(f"expected {DIM} dims, got {v.shape[1]}")
    return v


# ------------------------------------------------------------------ cache
class Cache:
    """Append-only store of CDDD embeddings, keyed by store row."""

    def __init__(self, store_dir):
        self.store_dir = store_dir
        self.rows_path = os.path.join(store_dir, ROWS_NAME)
        self.emb_path = os.path.join(store_dir, EMB_NAME)
        self.stamp_path = os.path.join(store_dir, STAMP_NAME)
        self._check_stamp()
        self._load()

    # -- store identity -------------------------------------------------
    def _store_stamp(self):
        """Identity of the store this cache may be used with.

        The cache is keyed by store row index, so it is only meaningful
        for the exact store build it was written against. Rebuilding a
        store in place keeps the row files but renumbers the rows, which
        would silently pair each cached embedding with a different
        molecule. n_keys alone is not enough, because a rebuild from an
        updated source can coincidentally produce the same count.
        """
        try:
            with open(os.path.join(self.store_dir, "meta.json")) as f:
                m = json.load(f)
            return {"n_keys": m.get("n_keys"), "built_at": m.get("built_at")}
        except (OSError, ValueError):
            return None

    def _check_stamp(self):
        """Discard the cache if it was written against another store build."""
        if not os.path.exists(self.rows_path):
            self._write_stamp()
            return
        want = self._store_stamp()
        have = None
        try:
            with open(self.stamp_path) as f:
                have = json.load(f)
        except (OSError, ValueError):
            have = None
        if want is not None and have == want:
            return
        # Mismatched or unstamped cache: move it aside rather than delete
        # it, and say so, because silently reusing it would corrupt every
        # ranking and every sampled point that follows.
        reason = ("written against a different store build"
                  if have else "not stamped with a store build")
        moved = []
        for p in (self.rows_path, self.emb_path):
            if os.path.exists(p):
                alt = p + ".stale"
                n = 0
                while os.path.exists(alt):
                    n += 1
                    alt = f"{p}.stale{n}"
                os.replace(p, alt)
                moved.append(os.path.basename(alt))
        if moved:
            print(f"  embedding cache {reason}; set aside as "
                  f"{', '.join(moved)} and starting a new cache")
        self._write_stamp()

    def _write_stamp(self):
        s = self._store_stamp()
        if s is None:
            return
        try:
            with open(self.stamp_path, "w") as f:
                json.dump(s, f, indent=2)
        except OSError:
            pass

    def _load(self):
        if os.path.exists(self.rows_path):
            self.rows = np.fromfile(self.rows_path, dtype=np.uint32)
            n = self.rows.size
            self.emb = (np.memmap(self.emb_path, dtype=np.float32, mode="r",
                                  shape=(n, DIM)) if n else
                        np.empty((0, DIM), np.float32))
        else:
            self.rows = np.empty(0, np.uint32)
            self.emb = np.empty((0, DIM), np.float32)
        self._order = np.argsort(self.rows)
        self._sorted = self.rows[self._order]

    def __len__(self):
        return self.rows.size

    def positions(self, rows):
        """Index into self.emb for each row, or -1 if not cached."""
        rows = np.asarray(rows, dtype=np.uint32)
        if self._sorted.size == 0:
            return np.full(rows.size, -1, np.int64)
        p = np.searchsorted(self._sorted, rows)
        np.clip(p, 0, self._sorted.size - 1, out=p)
        ok = self._sorted[p] == rows
        out = np.where(ok, self._order[p], -1).astype(np.int64)
        return out

    def add(self, rows, embs):
        if len(rows) == 0:
            return
        with open(self.rows_path, "ab") as f:
            np.asarray(rows, dtype=np.uint32).tofile(f)
        with open(self.emb_path, "ab") as f:
            np.asarray(embs, dtype=np.float32).tofile(f)
        self._load()


# --------------------------------------------------------------- locality
def locality(store_dir, smiles, candidates=20000, min_tanimoto=0.0):
    """Top-`candidates` store rows by Morgan Tanimoto to `smiles`."""
    from morgan_index import MorganIndex, popcount64
    idx = MorganIndex(store_dir)
    q, qa = idx.fingerprint(smiles)
    total = idx.fp.shape[0]

    lo_b, hi_b = 0, 10 ** 9
    if min_tanimoto > 0:
        lo_b = int(np.ceil(min_tanimoto * qa))
        hi_b = int(np.floor(qa / min_tanimoto))

    best_t = np.empty(0, np.float32)
    best_r = np.empty(0, np.int64)
    t0 = time.perf_counter()
    for s in range(0, total, 2_000_000):
        e = min(s + 2_000_000, total)
        pc = np.asarray(idx.pc[s:e]).astype(np.int64)
        sel = np.nonzero((pc >= lo_b) & (pc <= hi_b))[0]
        if sel.size == 0:
            continue
        blk = np.asarray(idx.fp[s:e])[sel]
        common = popcount64(np.bitwise_and(blk, q))
        tan = (common / (qa + pc[sel] - common)).astype(np.float32)
        best_t = np.concatenate([best_t, tan])
        best_r = np.concatenate([best_r, sel + s])
        if best_t.size > 4 * candidates:          # keep memory flat
            top = np.argpartition(-best_t, candidates)[:candidates]
            best_t, best_r = best_t[top], best_r[top]
    k = min(candidates, best_t.size)
    top = np.argpartition(-best_t, k - 1)[:k]
    order = top[np.argsort(-best_t[top])]
    return best_r[order], best_t[order], time.perf_counter() - t0


# ------------------------------------------------------------- encode gap
def ensure_encoded(store_dir, rows, batch=256, label=""):
    """Encode whatever part of `rows` is not cached yet. Returns the Cache."""
    cache = Cache(store_dir)
    pos = cache.positions(rows)
    missing = np.asarray(rows)[pos < 0]
    if missing.size == 0:
        print(f"  {label}all {len(rows):,} already cached")
        return cache

    store = _store(store_dir)
    print(f"  {label}{missing.size:,} of {len(rows):,} not cached -- "
          f"encoding (~{missing.size / 62 / 60:.1f} min at 62 mol/s)",
          flush=True)
    model = _model()
    t0 = time.perf_counter()
    done = 0
    CHUNK = 20_000                       # append periodically so a crash keeps work
    buf_rows, buf_emb = [], []
    for i in range(0, missing.size, batch):
        chunk = missing[i:i + batch]
        smis = [store.smiles_at(int(r)) for r in chunk]
        buf_rows.append(chunk)
        buf_emb.append(_encode(model, smis))
        done += len(chunk)
        if sum(len(b) for b in buf_rows) >= CHUNK:
            cache.add(np.concatenate(buf_rows), np.concatenate(buf_emb))
            buf_rows, buf_emb = [], []
            el = time.perf_counter() - t0
            print(f"    {done:,}/{missing.size:,}  {done / el:,.0f} mol/s  "
                  f"ETA {(missing.size - done) / (done / el) / 60:.1f} min",
                  flush=True)
    if buf_rows:
        cache.add(np.concatenate(buf_rows), np.concatenate(buf_emb))
    print(f"  {label}encoded {missing.size:,} in "
          f"{(time.perf_counter() - t0) / 60:.1f} min  "
          f"(cache now {len(cache):,})")
    return cache


# ------------------------------------------------------------------ search
def search(store_dir, smiles, candidates=20000, radius=None, n=100,
           min_tanimoto=0.0, batch=256, output=None, novel_only=False):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from chem import parent_smiles
    canon = parent_smiles(smiles)
    if canon is None:
        raise ValueError("invalid query SMILES")
    store = _store(store_dir)

    print("stage 1  Morgan locality over all molecules")
    rows, tans, dt = locality(store_dir, canon, candidates, min_tanimoto)
    print(f"  {rows.size:,} candidates in {dt:.1f} s  "
          f"(Tanimoto {tans.min():.3f} - {tans.max():.3f})")

    print("stage 2  CDDD encoding, cached")
    cache = ensure_encoded(store_dir, rows, batch)

    print("stage 3  exact CDDD ranking inside the locality")
    t0 = time.perf_counter()
    q = _encode(_model(), [canon])[0].astype(np.float64)
    pos = cache.positions(rows)
    good = pos >= 0
    emb = np.asarray(cache.emb[pos[good]], dtype=np.float64)
    d = np.sqrt(((emb - q) ** 2).sum(axis=1))
    rr = np.asarray(rows)[good]
    tt = np.asarray(tans)[good]
    order_all = np.argsort(d)
    print(f"  ranked {emb.shape[0]:,} in {time.perf_counter() - t0:.2f} s")

    # Always show where the distances actually lie. A radius inherited from
    # somewhere else is the commonest reason a search looks "broken".
    pcts = [0, 1, 5, 25, 50]
    qs = np.percentile(d, pcts)
    print(f"\n  CDDD distance distribution in this neighbourhood:")
    print("    " + "  ".join(f"{p}%={v:.2f}" for p, v in zip(pcts, qs)))
    print(f"    nearest {d.min():.3f}   median {np.median(d):.3f}   "
          f"farthest {d.max():.3f}")

    if radius is None:
        order = order_all[:n]
        print(f"  no radius set -- returning the {len(order)} nearest")
    else:
        keep = np.nonzero(d <= radius)[0]
        order = keep[np.argsort(d[keep])]
        if keep.size == 0:
            sugg = np.percentile(d, 1)
            print(f"\n  Nothing within radius {radius}. The nearest molecule")
            print(f"  is at {d.min():.3f}, so this radius excludes everything.")
            print(f"  Try --radius {sugg:.1f} (the closest 1%), or drop")
            print(f"  --radius entirely to just take the {n} nearest.")

    hits = []
    for k in order:
        row = int(rr[k])
        smi = store.smiles_at(row)
        if smi == canon:
            continue
        hits.append({"cid": int(store.cids[row]), "smiles": smi,
                     "distance": float(d[k]), "tanimoto": float(tt[k])})
        if len(hits) >= n:
            break

    label = (f"within CDDD radius {radius}" if radius is not None
             else "nearest by CDDD distance")
    print(f"\n{len(hits)} hits {label}\n")
    print(f"  {'dist':>7} {'tanim':>6} {'cid':>12}  smiles")
    for h in hits[:20]:
        print(f"  {h['distance']:>7.4f} {h['tanimoto']:>6.3f} "
              f"{h['cid']:>12}  {h['smiles']}")
    if len(hits) > 20:
        print(f"  ... and {len(hits) - 20} more")

    if output:
        with open(output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["cid", "smiles", "distance",
                                              "tanimoto"])
            w.writeheader(); w.writerows(hits)
        print(f"\nsaved to {output}")
    return hits


# -------------------------------------------------------------------- warm
def warm(store_dir, scaffold_file, candidates=20000, min_tanimoto=0.0,
         batch=256):
    with open(scaffold_file) as f:
        scaffolds = [ln.split()[0] for ln in f
                     if ln.strip() and not ln.startswith("#")]
    print(f"warming {len(scaffolds)} scaffolds x {candidates:,} candidates\n")
    t0 = time.perf_counter()
    for i, smi in enumerate(scaffolds, 1):
        print(f"[{i}/{len(scaffolds)}] {smi}")
        rows, _, dt = locality(store_dir, smi, candidates, min_tanimoto)
        ensure_encoded(store_dir, rows, batch, label="")
    c = Cache(store_dir)
    print(f"\ncache holds {len(c):,} molecules "
          f"({len(c) * DIM * 4 / 1e9:.2f} GB) after "
          f"{(time.perf_counter() - t0) / 3600:.2f} h")


def cache_info(store_dir):
    c = Cache(store_dir)
    s = _store(store_dir)
    print(f"cached   : {len(c):,} molecules")
    print(f"of store : {100 * len(c) / max(len(s), 1):.3f}% of {len(s):,}")
    print(f"disk     : {len(c) * DIM * 4 / 1e9:.2f} GB")
    print(f"saved    : {(len(s) - len(c)) / 62 / 3600:.0f} h of encoding "
          f"not done (and not needed)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("search"); a.add_argument("store_dir")
    a.add_argument("--smiles", required=True)
    a.add_argument("--candidates", type=int, default=20000)
    a.add_argument("--radius", type=float, default=None,
                   help="optional cutoff; omit to take the n nearest")
    a.add_argument("--n", type=int, default=100)
    a.add_argument("--min-tanimoto", type=float, default=0.0)
    a.add_argument("--batch", type=int, default=256)
    a.add_argument("--output")

    b = sub.add_parser("warm"); b.add_argument("store_dir")
    b.add_argument("--scaffolds", required=True)
    b.add_argument("--candidates", type=int, default=20000)
    b.add_argument("--min-tanimoto", type=float, default=0.0)
    b.add_argument("--batch", type=int, default=256)

    c = sub.add_parser("cache"); c.add_argument("store_dir")

    x = p.parse_args()
    if x.cmd == "search":
        search(x.store_dir, x.smiles, x.candidates, x.radius, x.n,
               x.min_tanimoto, x.batch, x.output)
    elif x.cmd == "warm":
        warm(x.store_dir, x.scaffolds, x.candidates, x.min_tanimoto, x.batch)
    else:
        cache_info(x.store_dir)


if __name__ == "__main__":
    main()

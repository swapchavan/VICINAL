"""
morgan_index.py -- Morgan-fingerprint similarity search over the store built by
pubchem_pq.py. Needs only numpy + rdkit; no approximate-nearest-neighbour
library and no CDDD.

Builds in about 84 min over 113.6M structures, because RDKit computes
a Morgan fingerprint in microseconds where a neural encoder takes ~10 ms.

  <store>/fp.u64        packed bits, bits/64 uint64 per molecule
  <store>/popcnt.u16    bits set per molecule, used to skip most of the file
  <store>/fp_meta.json  settings

Disk, for 91.47M molecules:
  --bits 1024  ->  128 B/mol  -> 11.7 GB
  --bits 2048  ->  256 B/mol  -> 23.4 GB   (default, standard for similarity)

Build (use all cores; -1 means every core):
    python morgan_index.py build "C:\\...\\store" --bits 2048 --workers -1

Search by Tanimoto:
    python morgan_index.py search "C:\\...\\store" --smiles "CCOc1ccccc1" ^
        --threshold 0.7 --n 100 --output hits.csv

Resume an interrupted build (it skips ranges already written):
    python morgan_index.py build "C:\\...\\store" --resume
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FP_NAME = "fp.u64"
PC_NAME = "popcnt.u16"
META_NAME = "fp_meta.json"
DONE_NAME = "fp_progress.json"


# ---------------------------------------------------------------- popcount
if hasattr(np, "bitwise_count"):
    def popcount64(a):
        return np.bitwise_count(a).sum(axis=-1, dtype=np.int64)
else:
    _LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def popcount64(a):
        b = a.view(np.uint8).reshape(a.shape[:-1] + (-1,))
        return _LUT[b].sum(axis=-1, dtype=np.int64)


def fp_settings(store_dir):
    """The (radius, bits) the store's Morgan index was actually built with.

    Every component that computes a Morgan fingerprint must use these, not
    a hardcoded size. A folded fingerprint's Tanimoto depends on the fold
    width, so scoring a query at 2048 bits against an index built at 1024
    silently mixes two similarity measures: the retrieval step would use
    one and the reported `tanimoto_to_scaffold` the other. On one
    iminodibenzyl run 34 of 35 cores scored identically either way and one
    differed by 0.0103, which is small but not reportable as a single
    method.

    Falls back to the build default when no index has been built yet, so
    the commands that do not need the index still work.
    """
    import json
    path = os.path.join(store_dir, META_NAME)
    try:
        with open(path) as f:
            m = json.load(f)
        return int(m.get("radius", 2)), int(m.get("bits", 2048))
    except (OSError, ValueError, KeyError):
        return 2, 2048


def make_generator(store_dir):
    """A Morgan generator matching the store's index settings."""
    from rdkit.Chem import rdFingerprintGenerator
    radius, bits = fp_settings(store_dir)
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius,
                                                     fpSize=bits)


def _store(store_dir):
    from pubchem_pq import Store
    return Store(store_dir)


def _fingerprint_block(args):
    """Worker: fingerprint rows [lo, hi) and write them straight to the memmap."""
    store_dir, lo, hi, bits, radius, n_total = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    words = bits // 64
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    store = _store(store_dir)
    fp = np.memmap(os.path.join(store_dir, FP_NAME), dtype=np.uint64,
                   mode="r+", shape=(n_total, words))
    pc = np.memmap(os.path.join(store_dir, PC_NAME), dtype=np.uint16,
                   mode="r+", shape=(n_total,))

    block = np.zeros((hi - lo, words), dtype=np.uint64)
    counts = np.zeros(hi - lo, dtype=np.uint16)
    bad = 0
    for i, row in enumerate(range(lo, hi)):
        mol = Chem.MolFromSmiles(store.smiles_at(row))
        if mol is None:
            bad += 1
            continue
        bv = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        block[i] = np.packbits(bv, bitorder="little").view(np.uint64)
        counts[i] = int(bv.sum())
    fp[lo:hi] = block
    pc[lo:hi] = counts
    fp.flush(); pc.flush()
    return lo, hi, bad


def build(store_dir, bits=2048, radius=2, workers=-1, block=50_000,
          resume=False):
    store = _store(store_dir)
    n = len(store)
    words = bits // 64
    if workers is None or workers < 1:
        workers = max(1, (os.cpu_count() or 2))

    fp_path = os.path.join(store_dir, FP_NAME)
    pc_path = os.path.join(store_dir, PC_NAME)
    done_path = os.path.join(store_dir, DONE_NAME)

    print(f"Molecules   : {n:,}")
    print(f"Fingerprint : Morgan radius {radius}, {bits} bits "
          f"({bits // 8} bytes/molecule)")
    print(f"Workers     : {workers}")
    print(f"Index size  : {n * bits / 8 / 1e9:.2f} GB + "
          f"{n * 2 / 1e9:.2f} GB popcounts")

    done = set()
    if resume and os.path.exists(done_path):
        with open(done_path) as f:
            done = {tuple(x) for x in json.load(f)["blocks"]}
        print(f"Resuming    : {len(done):,} blocks already written")
    else:
        np.memmap(fp_path, dtype=np.uint64, mode="w+",
                  shape=(n, words)).flush()
        np.memmap(pc_path, dtype=np.uint16, mode="w+", shape=(n,)).flush()

    tasks = [(store_dir, lo, min(lo + block, n), bits, radius, n)
             for lo in range(0, n, block)
             if (lo, min(lo + block, n)) not in done]

    t0 = time.perf_counter()
    processed, bad_total = 0, 0
    with mp.Pool(workers) as pool:
        for lo, hi, bad in pool.imap_unordered(_fingerprint_block, tasks,
                                               chunksize=1):
            done.add((lo, hi))
            processed += hi - lo
            bad_total += bad
            el = time.perf_counter() - t0
            rate = processed / el
            if processed % (block * 10) < block:
                with open(done_path, "w") as f:
                    json.dump({"blocks": sorted(done)}, f)
                print(f"  {processed:,}/{len(tasks) * block:,}  "
                      f"{rate:,.0f} mol/s  ETA "
                      f"{(n - processed) / rate / 60:.0f} min", flush=True)

    with open(os.path.join(store_dir, META_NAME), "w") as f:
        json.dump({"bits": bits, "radius": radius, "n": n,
                   "unparsable": bad_total,
                   "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2)
    if os.path.exists(done_path):
        os.remove(done_path)
    el = time.perf_counter() - t0
    print(f"\nDone in {el / 60:.1f} min  ({processed / max(el, 1e-9):,.0f} mol/s)")
    print(f"Unparsable SMILES: {bad_total:,}")
    print(f"Wrote {fp_path}  ({os.path.getsize(fp_path) / 1e9:.2f} GB)")


# ---------------------------------------------------------------- search
class MorganIndex:
    def __init__(self, store_dir):
        with open(os.path.join(store_dir, META_NAME)) as f:
            self.meta = json.load(f)
        self.store = _store(store_dir)
        n, self.words = self.meta["n"], self.meta["bits"] // 64
        self.fp = np.memmap(os.path.join(store_dir, FP_NAME), dtype=np.uint64,
                            mode="r", shape=(n, self.words))
        self.pc = np.memmap(os.path.join(store_dir, PC_NAME), dtype=np.uint16,
                            mode="r", shape=(n,))

    def fingerprint(self, smiles):
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("invalid query SMILES")
        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.meta["radius"], fpSize=self.meta["bits"])
        bv = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        return np.packbits(bv, bitorder="little").view(np.uint64), int(bv.sum())

    def search(self, smiles, threshold=0.7, n=100, chunk=2_000_000):
        q, qa = self.fingerprint(smiles)
        # Tanimoto >= t is impossible unless the target's bit count lies here.
        lo_b, hi_b = int(np.ceil(threshold * qa)), int(np.floor(qa / threshold))
        total = self.fp.shape[0]
        best_s, best_i = np.empty(0, np.float32), np.empty(0, np.int64)
        scanned = 0
        t0 = time.perf_counter()
        for start in range(0, total, chunk):
            stop = min(start + chunk, total)
            pc = np.asarray(self.pc[start:stop]).astype(np.int64)
            sel = np.nonzero((pc >= lo_b) & (pc <= hi_b))[0]
            if sel.size == 0:
                continue
            scanned += sel.size
            blk = np.asarray(self.fp[start:stop])[sel]
            common = popcount64(np.bitwise_and(blk, q))
            tan = (common / (qa + pc[sel] - common)).astype(np.float32)
            keep = np.nonzero(tan >= threshold)[0]
            if keep.size == 0:
                continue
            best_s = np.concatenate([best_s, tan[keep]])
            best_i = np.concatenate([best_i, sel[keep] + start])
            if best_s.size > 20 * n:                 # trim so memory stays flat
                top = np.argpartition(-best_s, n)[:n]
                best_s, best_i = best_s[top], best_i[top]
        order = np.argsort(-best_s)[:n]
        dt = time.perf_counter() - t0
        hits = [{"cid": int(self.store.cids[int(best_i[k])]),
                 "smiles": self.store.smiles_at(int(best_i[k])),
                 "tanimoto": float(best_s[k])} for k in order]
        return hits, dt, scanned, total


def search_cmd(store_dir, smiles, threshold, n, output):
    idx = MorganIndex(store_dir)
    hits, dt, scanned, total = idx.search(smiles, threshold=threshold, n=n)
    print(f"scanned {scanned:,} of {total:,} molecules "
          f"({100 * scanned / total:.1f}%, bit-count pruning skipped the rest) "
          f"in {dt:.2f} s\n")
    print(f"{len(hits)} hits at Tanimoto >= {threshold}\n")
    for h in hits[:20]:
        print(f"  {h['tanimoto']:.3f}  {h['cid']:>12}  {h['smiles']}")
    if len(hits) > 20:
        print(f"  ... and {len(hits) - 20} more")
    if output:
        with open(output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["cid", "smiles", "tanimoto"])
            w.writeheader(); w.writerows(hits)
        print(f"\nsaved to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("store_dir")
    b.add_argument("--bits", type=int, default=2048, choices=[512, 1024, 2048, 4096])
    b.add_argument("--radius", type=int, default=2)
    b.add_argument("--workers", type=int, default=-1)
    b.add_argument("--block", type=int, default=50_000)
    b.add_argument("--resume", action="store_true")

    s = sub.add_parser("search")
    s.add_argument("store_dir")
    s.add_argument("--smiles", required=True)
    s.add_argument("--threshold", type=float, default=0.7)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--output")

    a = p.parse_args()
    if a.cmd == "build":
        build(a.store_dir, bits=a.bits, radius=a.radius, workers=a.workers,
              block=a.block, resume=a.resume)
    else:
        search_cmd(a.store_dir, a.smiles, a.threshold, a.n, a.output)


if __name__ == "__main__":
    mp.freeze_support()
    main()

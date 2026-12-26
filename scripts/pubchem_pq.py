"""
pubchem_pq.py -- PubChem parquet to a compact, memory-mappable structure store.

Builds, from columns (cid, desalted_smiles, inchikey):

  <store>/keys.u64     sorted xxh3-64 hashes of the InChIKeys   (8 B/mol)
  <store>/cids.u32     compound identifier per key              (4 B/mol)
  <store>/offs.u64     offset of each SMILES in smiles.bin      (8 B/mol)
  <store>/lens.u32     length of each SMILES                    (4 B/mol)
  <store>/smiles.bin   all SMILES concatenated, ASCII          (~41 B/mol)
  <store>/meta.json    counts and settings

About 78 bytes per structure, so ~8.8 GB for 113.6M. Needs only numpy, xxhash and
pyarrow -- no chemistry toolkit required at this stage.

Commands
--------
  store   parquet -> store
  novel   exact InChIKey lookup (microseconds, nothing else required)

  python pubchem_pq.py store pubchem.parquet store
  python pubchem_pq.py novel store AAAAAANDZDFVQI-UHFFFAOYSA-N

Import it instead, if you prefer:
    from pubchem_pq import Store
    s = Store("store")
    s.contains("AAAAAANDZDFVQI-UHFFFAOYSA-N")   # -> True / False
    s.lookup("AAAAAANDZDFVQI-UHFFFAOYSA-N")     # -> {'cid':..., 'smiles':...}
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import xxhash

KEY_LEN = 27
DIM = 512


# --------------------------------------------------------------------------
# InChIKey hashing
# --------------------------------------------------------------------------

def normalize_key(key):
    if key is None:
        return ""
    s = str(key).strip()
    if s.upper().startswith("INCHIKEY="):
        s = s[9:]
    return s.upper()


def hash_key(key):
    return xxhash.xxh3_64_intdigest(key.encode("ascii"))


def hash_keys(keys):
    return np.fromiter((hash_key(normalize_key(k)) for k in keys),
                       dtype=np.uint64, count=len(keys))


# --------------------------------------------------------------------------
# Step 1: parquet -> store   (no chemistry toolkit required)
# --------------------------------------------------------------------------

def build_store(parquet_path, store_dir, key_col="inchikey",
                smiles_col="desalted_smiles", cid_col="cid",
                row_batch=1_000_000):
    import pyarrow.parquet as pq

    os.makedirs(store_dir, exist_ok=True)
    t0 = time.perf_counter()

    pf = pq.ParquetFile(parquet_path)
    have = set(pf.schema_arrow.names)
    for col in (key_col, smiles_col, cid_col):
        if col not in have:
            raise ValueError(f"column {col!r} not found; parquet has "
                             f"{sorted(have)}")

    hs, cs, os_, ls = [], [], [], []
    n_kept = n_skipped = cursor = 0
    blob_path = os.path.join(store_dir, "smiles.bin")

    with open(blob_path, "wb", buffering=1 << 24) as blob:
        for batch in pf.iter_batches(batch_size=row_batch,
                                     columns=[key_col, smiles_col, cid_col]):
            keys = batch.column(key_col).to_pylist()
            smis = batch.column(smiles_col).to_pylist()
            cids = batch.column(cid_col).to_pylist()

            h = np.empty(len(keys), dtype=np.uint64)
            c = np.empty(len(keys), dtype=np.uint32)
            o = np.empty(len(keys), dtype=np.uint64)
            L = np.empty(len(keys), dtype=np.uint32)
            k = 0

            for key, smi, cid in zip(keys, smis, cids):
                nk = normalize_key(key)
                if len(nk) != KEY_LEN or cid is None or not smi:
                    n_skipped += 1
                    continue
                data = str(smi).strip().encode("ascii", "ignore")
                if not data:
                    n_skipped += 1
                    continue
                h[k] = hash_key(nk)
                c[k] = np.uint32(cid)
                o[k] = cursor
                L[k] = len(data)
                blob.write(data)
                cursor += len(data)
                k += 1

            hs.append(h[:k].copy())
            cs.append(c[:k].copy())
            os_.append(o[:k].copy())
            ls.append(L[:k].copy())
            n_kept += k
            print(f"  read {n_kept:,} rows", file=sys.stderr, flush=True)

    if n_kept == 0:
        raise ValueError("no usable rows found")

    hashes = np.concatenate(hs); del hs
    cids_a = np.concatenate(cs); del cs
    offs = np.concatenate(os_);  del os_
    lens = np.concatenate(ls);   del ls

    order = np.argsort(hashes, kind="stable")
    hashes, cids_a, offs, lens = (hashes[order], cids_a[order],
                                  offs[order], lens[order])
    del order

    keep = np.empty(hashes.size, dtype=bool)
    keep[0] = True
    np.not_equal(hashes[1:], hashes[:-1], out=keep[1:])
    n_dupes = int(hashes.size - keep.sum())
    hashes, cids_a, offs, lens = (hashes[keep], cids_a[keep],
                                  offs[keep], lens[keep])
    del keep

    hashes.tofile(os.path.join(store_dir, "keys.u64"))
    cids_a.tofile(os.path.join(store_dir, "cids.u32"))
    offs.tofile(os.path.join(store_dir, "offs.u64"))
    lens.tofile(os.path.join(store_dir, "lens.u32"))

    meta = {
        "source": os.path.abspath(parquet_path),
        "n_keys": int(hashes.size),
        "n_skipped_rows": int(n_skipped),
        "n_duplicate_keys": int(n_dupes),
        "smiles_bytes": int(cursor),
        "hash": "xxh3_64_intdigest(ascii)",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(store_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    total = sum(os.path.getsize(os.path.join(store_dir, f))
                for f in os.listdir(store_dir))
    print(f"\nStore written to {store_dir}")
    print(f"  unique molecules : {hashes.size:,}")
    print(f"  duplicate keys   : {n_dupes:,}")
    print(f"  skipped rows     : {n_skipped:,}")
    print(f"  size on disk     : {total / 1e9:.2f} GB "
          f"({total / hashes.size:.1f} bytes/molecule)")
    print(f"  elapsed          : {time.perf_counter() - t0:.0f} s")
    return meta


# --------------------------------------------------------------------------
# Reading the store
# --------------------------------------------------------------------------

class Store:
    def __init__(self, store_dir):
        self.dir = store_dir
        with open(os.path.join(store_dir, "meta.json")) as f:
            self.meta = json.load(f)
        n = self.meta["n_keys"]
        mm = lambda name, dt: np.memmap(os.path.join(store_dir, name),
                                        dtype=dt, mode="r", shape=(n,))
        self.keys = mm("keys.u64", np.uint64)
        self.cids = mm("cids.u32", np.uint32)
        self.offs = mm("offs.u64", np.uint64)
        self.lens = mm("lens.u32", np.uint32)
        self._blob = open(os.path.join(store_dir, "smiles.bin"), "rb")

    def __len__(self):
        return self.meta["n_keys"]

    def smiles_at(self, row):
        self._blob.seek(int(self.offs[row]))
        return self._blob.read(int(self.lens[row])).decode("ascii")

    def positions(self, keys):
        q = hash_keys(list(keys))
        pos = np.searchsorted(self.keys, q)
        np.clip(pos, 0, self.keys.size - 1, out=pos)
        found = np.asarray(self.keys[pos]) == q
        pos = pos.astype(np.int64)
        pos[~found] = -1
        return pos

    def contains_many(self, keys):
        return self.positions(keys) >= 0

    def contains(self, key):
        return bool(self.contains_many([key])[0])

    def lookup(self, key):
        row = int(self.positions([key])[0])
        if row < 0:
            return None
        return {"inchikey": normalize_key(key),
                "cid": int(self.cids[row]),
                "smiles": self.smiles_at(row)}

    def iter_batches(self, batch_size, limit=None, stride=1):
        stop = len(self) if limit is None else min(len(self), limit * stride)
        rows, smis = [], []
        for row in range(0, stop, stride):
            smi = self.smiles_at(row)
            if not smi:
                continue
            rows.append(row); smis.append(smi)
            if len(smis) >= batch_size:
                yield rows, smis
                rows, smis = [], []
        if smis:
            yield rows, smis


# --------------------------------------------------------------------------
# CDDD
# --------------------------------------------------------------------------

def novel(store_dir, keys):
    store = Store(store_dir)
    t0 = time.perf_counter()
    rows = store.positions(keys)
    dt = time.perf_counter() - t0
    for key, row in zip(keys, rows.tolist()):
        if row < 0:
            print(f"{normalize_key(key)}\tNOVEL\t-\t-")
        else:
            print(f"{normalize_key(key)}\tKNOWN\t{int(store.cids[row])}\t"
                  f"{store.smiles_at(row)}")
    print(f"\n{len(keys):,} lookups in {dt * 1e3:.1f} ms against "
          f"{len(store):,} molecules", file=sys.stderr)


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="PubChem parquet -> compact, memory-mappable structure store",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    common_cols = lambda sp: (
        sp.add_argument("--key-col", default="inchikey"),
        sp.add_argument("--smiles-col", default="desalted_smiles"),
        sp.add_argument("--cid-col", default="cid"))

    s1 = sub.add_parser("store", help="parquet -> searchable store")
    s1.add_argument("parquet"); s1.add_argument("store_dir")
    common_cols(s1)

    s4 = sub.add_parser("novel", help="exact InChIKey lookup")
    s4.add_argument("store_dir"); s4.add_argument("keys", nargs="*")
    s4.add_argument("--keys-file")

    a = p.parse_args()

    if a.cmd == "store":
        if not os.path.isfile(a.parquet):
            p.error(f"parquet not found: {a.parquet}")
        build_store(a.parquet, a.store_dir, key_col=a.key_col,
                    smiles_col=a.smiles_col, cid_col=a.cid_col)
    if a.cmd == "novel":
        keys = list(a.keys)
        if a.keys_file:
            with open(a.keys_file) as f:
                keys += [ln.strip() for ln in f if ln.strip()]
        if not keys:
            p.error("pass InChIKeys as arguments or use --keys-file")
        novel(a.store_dir, keys)


if __name__ == "__main__":
    main()

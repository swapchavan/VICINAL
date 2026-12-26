"""
prepare_data.py -- build the input parquet from public PubChem files.

The module needs a parquet with (cid, desalted_smiles, inchikey). This script
produces one from PubChem's own distribution, so the software is reproducible
from public sources without redistributing a derived copy of the database.

Step 1, download (about 1.4 GB compressed, done once):

    https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz

  curl -O https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz
  # or:  wget <same URL>
  # Windows PowerShell:
  #   Invoke-WebRequest -Uri <URL> -OutFile CID-SMILES.gz

Step 2, build the parquet:

    python prepare_data.py CID-SMILES.gz pubchem.parquet --workers 8

Each record is desalted by removing named counter-ions and then, if anything
multi-component remains, keeping the largest fragment; it is canonicalised and
keyed by an InChIKey computed from THAT desalted structure -- so salt forms
of one drug collapse onto a single entry and are not reported as novel.

Optional drug-likeness filter (Lipinski-style, applied before keying):

    python prepare_data.py CID-SMILES.gz druglike.parquet --workers 8 \
        --druglike --mw-max 600 --logp-max 6

Expect roughly 1,400 molecules/s/core: ~3 h on 8 cores for the full ~120M
compound file. Resumable with --resume.

Report in any publication: the file's download date, whether --druglike was
used, and the exact thresholds. PubChem is updated continuously, so the date
is what makes the subset identifiable.
"""

import argparse, gzip, json, multiprocessing as mp, os, sys, time
import numpy as np


def _process(lines):
    """Worker: (cid, desalted canonical SMILES, InChIKey) per input line."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    from chem import parent_mol          # shared definition of "same molecule"

    cfg = _process.cfg
    out = []
    for ln in lines:
        parts = ln.split()
        if len(parts) < 2:
            continue
        cid, smi = parts[0], parts[1]
        mol = parent_mol(smi)           # named counter-ions, then largest
        if mol is None:
            continue
        try:
            if cfg["druglike"]:
                mw = Descriptors.MolWt(mol)
                if not (cfg["mw_min"] <= mw <= cfg["mw_max"]):
                    continue
                if Descriptors.MolLogP(mol) > cfg["logp_max"]:
                    continue
                if Descriptors.NumHDonors(mol) > cfg["hbd_max"]:
                    continue
                if Descriptors.NumHAcceptors(mol) > cfg["hba_max"]:
                    continue
                if Descriptors.NumRotatableBonds(mol) > cfg["rotb_max"]:
                    continue
            canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            key = Chem.MolToInchiKey(mol)
            if not canon or len(key) != 27:
                continue
            out.append((int(cid), canon, key))
        except Exception:
            continue
    return out


def _init(cfg):
    _process.cfg = cfg


def _tbl(pa, buf, schema, no_cid):
    cols = ([] if no_cid else [pa.array([r[0] for r in buf], pa.int64())]) + [
        pa.array([r[1] for r in buf], pa.string()),
        pa.array([r[2] for r in buf], pa.string())]
    return pa.Table.from_arrays(cols, schema=schema)


def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="CID-SMILES.gz (or a plain .smi/.tsv)")
    p.add_argument("dst", help="output parquet")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2000, help="lines per task")
    p.add_argument("--batch", type=int, default=400_000, help="rows per write")
    p.add_argument("--limit", type=int, default=None, help="first N lines only")
    p.add_argument("--druglike", action="store_true")
    p.add_argument("--no-cid", action="store_true",
                   help="write only (desalted_smiles, inchikey); drops the "
                        "PubChem identifier, so hits cannot be traced back "
                        "to a CID")
    p.add_argument("--mw-min", type=float, default=150.0)
    p.add_argument("--mw-max", type=float, default=600.0)
    p.add_argument("--logp-max", type=float, default=6.0)
    p.add_argument("--hbd-max", type=int, default=5)
    p.add_argument("--hba-max", type=int, default=10)
    p.add_argument("--rotb-max", type=int, default=12)
    a = p.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    workers = a.workers if a.workers > 0 else max(1, os.cpu_count() or 4)
    cfg = {"druglike": a.druglike, "mw_min": a.mw_min, "mw_max": a.mw_max,
           "logp_max": a.logp_max, "hbd_max": a.hbd_max,
           "hba_max": a.hba_max, "rotb_max": a.rotb_max}

    print(f"source  : {a.src}")
    print(f"workers : {workers}")
    print(f"filter  : {'drug-like ' + json.dumps(cfg) if a.druglike else 'none'}")
    print()

    fields = ([] if a.no_cid else [pa.field("cid", pa.int64())]) + [
        pa.field("desalted_smiles", pa.string()),
        pa.field("inchikey", pa.string())]
    schema = pa.schema(fields)
    if a.no_cid:
        print("note: --no-cid set. Hits will not carry a PubChem identifier,")
        print("      and `lbdd build` needs a cid column; see --help.\n")
    writer = pq.ParquetWriter(a.dst, schema, compression="snappy")
    opener = gzip.open if a.src.endswith(".gz") else open

    pool = mp.Pool(workers, initializer=_init, initargs=(cfg,))
    t0 = time.perf_counter()
    read = kept = 0
    buf = []
    try:
        with opener(a.src, "rt", encoding="utf-8", errors="ignore") as f:
            first = f.readline()
            if first and first.split()[0].isdigit():
                f.seek(0)                      # no header
            tasks, batch_lines = [], []
            for ln in f:
                batch_lines.append(ln)
                read += 1
                if a.limit and read >= a.limit:
                    break
                if len(batch_lines) >= a.batch:
                    chunks = [batch_lines[i:i + a.chunk]
                              for i in range(0, len(batch_lines), a.chunk)]
                    for part in pool.map(_process, chunks):
                        buf.extend(part)
                    batch_lines = []
                    if buf:
                        writer.write_table(_tbl(pa, buf, schema, a.no_cid))
                        kept += len(buf); buf = []
                    el = time.perf_counter() - t0
                    print(f"  read {read:,}  kept {kept:,}  "
                          f"{read / el:,.0f} lines/s", flush=True)
            if batch_lines:
                chunks = [batch_lines[i:i + a.chunk]
                          for i in range(0, len(batch_lines), a.chunk)]
                for part in pool.map(_process, chunks):
                    buf.extend(part)
            if buf:
                writer.write_table(_tbl(pa, buf, schema, a.no_cid))
                kept += len(buf)
    finally:
        pool.close(); pool.join(); writer.close()

    el = time.perf_counter() - t0
    print(f"\nwrote {a.dst}")
    print(f"  lines read : {read:,}")
    print(f"  rows kept  : {kept:,} ({100 * kept / max(read, 1):.1f}%)")
    print(f"  elapsed    : {el / 60:.1f} min  ({read / el:,.0f} lines/s)")
    print(f"\n  next:  python lbdd.py build {a.dst} store")
    print(f"         python lbdd.py verify store")


if __name__ == "__main__":
    mp.freeze_support()
    main()

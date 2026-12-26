"""
generate.py -- scaffold-based molecule generation in CDDD latent space,
with novelty checked against all 113.6M PubChem structures.

Pipeline
    scaffold SMILES
      -> Morgan neighbourhood over 113.6M         (local_cddd.locality)
      -> CDDD encodings of those neighbours       (cached)
      -> sample NEW points in latent space
      -> decode to SMILES                         (CDDD decoder)
      -> validate, canonicalise, deduplicate
      -> InChIKey lookup against 113.6M           -> NOVEL or KNOWN
      -> properties + similarity to the scaffold

Sampling modes
    perturb      gaussian noise around the scaffold's own embedding; noise
                 scaled by the neighbourhood's spread, not an arbitrary number
    interpolate  points between the scaffold and its neighbours, which tends
                 to give valid molecules more often than noise does
    both         half of each (default)

    python generate.py store --smiles "<scaffold>" --n 2000 --output gen.csv
    python generate.py store --smiles "<scaffold>" --n 2000 --mode interpolate
    python generate.py store --smiles "<scaffold>" --n 2000 --sigma 0.5 ^
        --min-tanimoto-to-scaffold 0.3 --novel-only

Requires the decoder. CDDD is an autoencoder, so the model that gave you
seq_to_emb should also offer the inverse; this script looks for emb_to_seq,
emb_to_smiles, decode or seq_from_emb and reports clearly if none is there.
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

DIM = 512
DECODER_NAMES = ("emb_to_seq", "emb_to_smiles", "decode", "seq_from_emb",
                 "emb_to_sequence", "decode_emb")


def _store(d):
    from pubchem_pq import Store
    return Store(d)


def get_model():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from jax_cddd.inference import CDDDModel
    return CDDDModel()


def find_decoder(model):
    """Return (callable, name) for the latent->SMILES direction."""
    for name in DECODER_NAMES:
        fn = getattr(model, name, None)
        if callable(fn):
            return fn, name
    available = [a for a in dir(model)
                 if not a.startswith("_") and callable(getattr(model, a, None))]
    raise SystemExit(
        "No decoder found on CDDDModel.\n"
        f"  looked for: {', '.join(DECODER_NAMES)}\n"
        f"  model offers: {', '.join(available)}\n\n"
        "  CDDD is an autoencoder, so a decoder should exist. If yours is\n"
        "  named differently, add its name to DECODER_NAMES at the top of\n"
        "  this file. If the package genuinely ships encoder-only weights,\n"
        "  generation needs the full model.")


def encode(model, smis):
    v = np.asarray(model.seq_to_emb(smis), dtype=np.float32)
    return v.reshape(len(smis), -1)


def _as_list(res, expect):
    """Normalise whatever the decoder returned into a list of `expect` items."""
    if isinstance(res, str):
        return [res] if expect == 1 else None
    try:
        out = [str(x) for x in res]
    except TypeError:
        return None
    return out if len(out) == expect else None


def decode(decoder, vecs, batch=256):
    """Decode latent points, whether or not the model accepts batches.

    model.emb_to_seq(v) is documented for a single (512,) vector. Some builds
    also take an (n, 512) array; others silently return one string for the
    whole array, which would misalign every result. So probe with 2 vectors
    and only batch if exactly 2 come back.
    """
    vecs = np.asarray(vecs, dtype=np.float32)
    if len(vecs) == 0:
        return []

    batched = False
    if len(vecs) >= 2:
        try:
            probe = _as_list(decoder(vecs[:2]), 2)
            batched = probe is not None
        except Exception:
            batched = False
    print(f"    decoder {'accepts batches' if batched else 'is one-at-a-time'}"
          f"{'' if batched else ' -- slower, but correct'}")

    out = []
    t0 = time.perf_counter()
    if batched:
        for i in range(0, len(vecs), batch):
            chunk = vecs[i:i + batch]
            res = _as_list(decoder(chunk), len(chunk))
            if res is None:                     # inconsistent: fall back
                print("    batch returned the wrong count -- "
                      "switching to one-at-a-time")
                batched = False
                break
            out.extend(res)
            print(f"    decoded {len(out):,}/{len(vecs):,}", flush=True)
        if batched:
            return out

    out = []
    for i, v in enumerate(vecs, 1):
        try:
            r = decoder(v)
            out.append(r if isinstance(r, str) else
                       (list(r)[0] if r is not None else ""))
        except Exception:
            out.append("")
        if i % 200 == 0 or i == len(vecs):
            el = time.perf_counter() - t0
            print(f"    decoded {i:,}/{len(vecs):,}  {i / el:,.0f}/s  "
                  f"ETA {(len(vecs) - i) / (i / el) / 60:.1f} min", flush=True)
    return out


# ------------------------------------------------------------------ sampling
def sample_points(scaffold_vec, neigh, n, mode="both", sigma=1.0, rng=None):
    """New latent points, noise scaled by the neighbourhood's own spread."""
    rng = rng or np.random.default_rng(0)
    spread = neigh.std(axis=0) if len(neigh) > 1 else np.ones(DIM, np.float32)
    pts = []

    n_pert = n if mode == "perturb" else (0 if mode == "interpolate" else n // 2)
    n_int = n - n_pert

    if n_pert:
        noise = rng.normal(0, 1, size=(n_pert, DIM)).astype(np.float32)
        pts.append(scaffold_vec[None, :] + noise * spread[None, :] * sigma)

    if n_int and len(neigh):
        pick = rng.integers(0, len(neigh), size=n_int)
        t = rng.uniform(0.05, 0.95, size=(n_int, 1)).astype(np.float32)
        # interpolate scaffold -> neighbour, then nudge slightly off the line
        line = scaffold_vec[None, :] * (1 - t) + neigh[pick] * t
        jitter = rng.normal(0, 0.1, size=(n_int, DIM)).astype(np.float32)
        pts.append(line + jitter * spread[None, :] * sigma)

    return np.concatenate(pts).astype(np.float32) if pts else np.empty((0, DIM),
                                                                       np.float32)


# ----------------------------------------------------------------- properties
def properties(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        qed = round(QED.qed(mol), 3)
    except Exception:
        qed = ""
    return {"mw": round(Descriptors.MolWt(mol), 1),
            "logp": round(Descriptors.MolLogP(mol), 2),
            "hbd": Descriptors.NumHDonors(mol),
            "hba": Descriptors.NumHAcceptors(mol),
            "tpsa": round(Descriptors.TPSA(mol), 1),
            "rotb": Descriptors.NumRotatableBonds(mol),
            "qed": qed}


def tanimoto_to(ref_fp, smiles, gen):
    from rdkit import Chem, DataStructs
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    return DataStructs.TanimotoSimilarity(ref_fp, gen.GetFingerprint(mol))


# ----------------------------------------------------------------------- main
def run(store_dir, scaffold, n=2000, mode="both", sigma=1.0, candidates=20000,
        min_tanimoto=0.2, min_tan_scaffold=0.0, novel_only=False,
        batch=256, output=None, seed=0, require_smarts=None,
        check_stereo=True):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    from local_cddd import locality, ensure_encoded, Cache

    from chem import (parent_smiles, desalted_key, is_reasonable,
                      alert_for, implausible)
    canon = parent_smiles(scaffold)
    if canon is None:
        raise SystemExit("invalid scaffold SMILES")
    mol = Chem.MolFromSmiles(canon)
    store = _store(store_dir)
    rng = np.random.default_rng(seed)

    print(f"scaffold : {canon}\n")

    print("stage 1  Morgan neighbourhood over all molecules")
    rows, tans, dt = locality(store_dir, canon, candidates, min_tanimoto)
    print(f"  {rows.size:,} neighbours in {dt:.1f} s "
          f"(Tanimoto {tans.min():.3f}-{tans.max():.3f})")

    print("stage 2  CDDD encodings of the neighbourhood")
    cache = ensure_encoded(store_dir, rows, batch)
    pos = cache.positions(rows)
    neigh = np.asarray(cache.emb[pos[pos >= 0]], dtype=np.float32)

    print("stage 3  sampling new points in latent space")
    model = get_model()
    decoder, dname = find_decoder(model)
    print(f"  decoder: model.{dname}()")
    svec = encode(model, [canon])[0]
    pts = sample_points(svec, neigh, n, mode, sigma, rng)
    print(f"  {len(pts):,} points  (mode={mode}, sigma={sigma})")

    print("stage 4  decoding to SMILES")
    t0 = time.perf_counter()
    raw = decode(decoder, pts, batch)
    print(f"  decoded {len(raw):,} in {(time.perf_counter() - t0) / 60:.1f} min")

    print("stage 5  validating and deduplicating")
    seen, mols = set(), []
    invalid = 0
    for smi in raw:
        if not smi or not isinstance(smi, str):
            invalid += 1
            continue
        if not is_reasonable(smi):      # radicals, carbocations: as decoded
            invalid += 1
            continue
        if implausible(smi):            # N-halamines, peroxides, P-N
            invalid += 1
            continue
        c = parent_smiles(smi)          # then desalt and neutralise
        if c is None:
            invalid += 1
            continue
        if c == canon or c in seen:
            continue
        seen.add(c)
        mols.append(c)
    print(f"  valid {len(raw) - invalid:,}/{len(raw):,} "
          f"({100 * (len(raw) - invalid) / max(len(raw), 1):.1f}%)")
    print(f"  unique new structures: {len(mols):,}")

    print("stage 6  novelty against all PubChem compounds")
    keys, keep_mols = [], []
    for s in mols:
        _, k = desalted_key(s)
        if k is None:
            continue
        keys.append(k)
        keep_mols.append(s)          # InChI can fail on exotic valences
    if len(keep_mols) != len(mols):
        print(f"  {len(mols) - len(keep_mols):,} dropped: no InChIKey")
    mols = keep_mols
    hit = store.positions(keys) if keys else np.empty(0, np.int64)
    # Status per molecule, so that an unspecified stereocentre does not
    # read as novel just because the library carries stereochemistry.
    from chem import classify_novelty
    statuses, cids = [], []
    for smi, k, h in zip(mols, keys, hit.tolist()):
        st, cid = classify_novelty(store, smi, k, h,
                                   check_stereo=check_stereo)
        statuses.append(st); cids.append(cid)
    n_known = sum(1 for st in statuses if st == "KNOWN")
    n_stereo = sum(1 for st in statuses if st == "KNOWN_STEREOISOMER")
    n_nov = sum(1 for st in statuses if st == "NOVEL")
    extra = f"   KNOWN(stereoisomer) {n_stereo:,}" if n_stereo else ""
    print(f"  KNOWN {n_known:,}{extra}   NOVEL {n_nov:,}")

    from morgan_index import fp_settings as _fps
    _r, _b = _fps(store_dir)
    print(f"stage 7  properties and similarity to scaffold "
          f"(Morgan radius {_r}, {_b} bits)")
    from morgan_index import make_generator
    # matches the store's index settings; see morgan_index.fp_settings
    gen = make_generator(store_dir)
    ref_fp = gen.GetFingerprint(mol)
    patt = Chem.MolFromSmarts(require_smarts) if require_smarts else None
    if require_smarts and patt is None:
        raise SystemExit(f"--require-smarts is not valid SMARTS: {require_smarts}")
    if patt is not None and not mol.HasSubstructMatch(patt):
        print(f"  warning: the scaffold itself does not match "
              f"--require-smarts; nothing will pass")
    n_nomatch = 0
    qvec = svec.astype(np.float64)
    rows_out = []
    enc = encode(model, mols) if mols else np.empty((0, DIM), np.float32)
    for i, (smi, key, st, cid) in enumerate(zip(mols, keys, statuses, cids)):
        if patt is not None:
            mm = Chem.MolFromSmiles(smi)
            if mm is None or not mm.HasSubstructMatch(patt):
                n_nomatch += 1
                continue
        p = properties(smi) or {}
        t = tanimoto_to(ref_fp, smi, gen)
        if t < min_tan_scaffold:
            continue
        if novel_only and st != "NOVEL":
            continue
        rows_out.append({
            "smiles": smi, "inchikey": key, "alert": alert_for(smi),
            "status": st,
            "pubchem_cid": cid,
            "tanimoto_to_scaffold": round(float(t), 4),
            "cddd_distance": round(float(np.sqrt(((enc[i].astype(np.float64)
                                                   - qvec) ** 2).sum())), 4),
            **p})
    rows_out.sort(key=lambda r: -r["tanimoto_to_scaffold"])

    if patt is not None:
        print(f"  dropped for not containing the required substructure: "
              f"{n_nomatch:,}")
    n_alert = sum(1 for r in rows_out if r.get("alert"))
    if rows_out:
        print(f"  carrying a structural alert: {n_alert:,}/{len(rows_out):,} "
              f"(annotated, not removed -- check the 'alert' column)")
    novel = sum(1 for r in rows_out if r["status"] == "NOVEL")
    print(f"\n  after filters: {len(rows_out):,} molecules "
          f"({novel:,} novel)\n")
    print(f"  {'status':<7} {'tanim':>6} {'cddd':>7} {'qed':>5}  smiles")
    for r in rows_out[:20]:
        print(f"  {r['status']:<7} {r['tanimoto_to_scaffold']:>6.3f} "
              f"{r['cddd_distance']:>7.2f} {str(r.get('qed','')):>5}  "
              f"{r['smiles'][:70]}")
    if len(rows_out) > 20:
        print(f"  ... and {len(rows_out) - 20} more")

    if output and rows_out:
        cols = ["smiles", "inchikey", "status", "pubchem_cid",
                "tanimoto_to_scaffold", "cddd_distance", "mw", "logp",
                "hbd", "hba", "tpsa", "rotb", "qed", "alert"]
        _ensure_dir(output)
        with open(output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows_out)
        print(f"\nsaved to {output}")
    return rows_out


def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store_dir")
    p.add_argument("--smiles", required=True, help="scaffold SMILES")
    p.add_argument("--n", type=int, default=2000, help="latent points to sample")
    p.add_argument("--mode", choices=["perturb", "interpolate", "both"],
                   default="both")
    p.add_argument("--sigma", type=float, default=1.0,
                   help="noise scale, in units of the neighbourhood's spread")
    p.add_argument("--candidates", type=int, default=20000)
    p.add_argument("--min-tanimoto", type=float, default=0.2,
                   help="neighbourhood cutoff for stage 1")
    p.add_argument("--min-tanimoto-to-scaffold", type=float, default=0.0,
                   help="drop generated molecules less similar than this")
    p.add_argument("--novel-only", action="store_true")
    p.add_argument("--no-stereo-check", action="store_true",
                   help="report novelty on the exact InChIKey alone. By "
                        "default a structure with unassigned stereocentres "
                        "is also checked against its stereoisomers.")
    p.add_argument("--require-smarts", default=None,
                   help="keep only molecules containing this SMARTS, e.g. "
                        "a beta-lactam: \"[NX3]1[CX3](=O)[CX4][CX4]1\". "
                        "Similarity alone does not preserve a pharmacophore.")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output")
    a = p.parse_args()
    run(a.store_dir, a.smiles, a.n, a.mode, a.sigma, a.candidates,
        a.min_tanimoto, a.min_tanimoto_to_scaffold, a.novel_only,
        a.batch, a.output, a.seed, a.require_smarts,
        check_stereo=not a.no_stereo_check)


if __name__ == "__main__":
    main()

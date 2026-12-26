#!/usr/bin/env python
"""
lbdd -- one entry point for the whole module.

    lbdd doctor                       check the environment is usable
    lbdd demo                         build a tiny synthetic store and self-test
    lbdd build    <parquet> <store>   parquet -> searchable store
    lbdd verify   <store>             confirm keys match stored structures
    lbdd fingerprint <store>          build the Morgan retrieval index
    lbdd novel    <store> KEY...       look up one or more InChIKeys
    lbdd screen   <store> <smi>       novelty-screen generated molecules
    lbdd search   <store> --smiles X  find known neighbours of a scaffold
    lbdd warm     <store> --scaffolds f   pre-encode neighbourhoods
    lbdd generate <store> --smiles X  generate novel analogues
    lbdd agent    <store> --smiles X  adaptive generation to a target count
    lbdd decorate <store> --seeds f   R-group enumeration on discovered cores
    lbdd cache    <store>             how much has been encoded so far
    lbdd sample   <store> <parquet>   extract a small shareable subset
    lbdd selftest                     check the chemistry rules against
                                      marketed drugs and known bad motifs

Every subcommand forwards unrecognised flags to the underlying tool, so
`lbdd search store --smiles X --candidates 50000` works exactly as the
standalone script does. Run `lbdd <subcommand> --help` for its own options.
"""
import os
import runpy
import shutil
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# subcommand -> (module file, extra argv to inject after the program name)
ROUTES = {
    "build":       ("pubchem_pq.py",      ["store"]),
    "novel":       ("pubchem_pq.py",      ["novel"]),
    "verify":      ("screen.py",          ["verify"]),
    "screen":      ("screen.py",          ["run"]),
    "fingerprint": ("morgan_index.py",    ["build"]),
    "search":      ("local_cddd.py",      ["search"]),
    "warm":        ("local_cddd.py",      ["warm"]),
    "cache":       ("local_cddd.py",      ["cache"]),
    "generate":    ("generate.py",        []),
    "agent":       ("generator_agent.py", []),
    "decorate":    ("decorate.py",        []),
    "selftest":    ("test_chem.py",        []),
}

BANNER = "VICINAL -- scaffold-directed ligand-based design with exact novelty assessment"


def doctor():
    """Report what is installed and what each missing piece would block."""
    print(BANNER)
    print("\nenvironment check\n" + "-" * 58)
    ok = True

    print(f"  {'python':<22} {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        print("      ^ too old; 3.10 or newer recommended")
        ok = False

    checks = [
        ("numpy",    "core arrays",            True),
        ("xxhash",   "InChIKey hashing",       True),
        ("pyarrow",  "reading parquet",        True),
        ("rdkit",    "chemistry",              True),
        ("jax_cddd", "CDDD embeddings",        False),
        ("langgraph", "adaptive agent",        False),
    ]
    for mod, what, required in checks:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "")
            print(f"  {mod:<22} ok {ver}   ({what})")
        except Exception as e:
            tag = "MISSING " if required else "absent  "
            print(f"  {mod:<22} {tag}({what})")
            if required:
                ok = False
            else:
                blocked = {"jax_cddd": "search, warm, generate, agent",
                           "langgraph": "agent falls back to its built-in runner"}
                print(f"      -> blocks: {blocked[mod]}")

    if "jax_cddd" in sys.modules:
        try:
            from jax_cddd.inference import CDDDModel
            import generate as G
            model = CDDDModel()
            _, name = G.find_decoder(model)
            print(f"  {'cddd decoder':<22} model.{name}()")
        except SystemExit:
            print(f"  {'cddd decoder':<22} NOT FOUND -> generation unavailable")
        except Exception as e:
            print(f"  {'cddd decoder':<22} could not check ({type(e).__name__})")

    free = shutil.disk_usage(HERE).free / 1e9
    print(f"\n  free disk here         {free:.1f} GB")
    if free < 20:
        print("      ^ a full build needs ~18 GB (store 6 + fingerprints 12)")

    print("-" * 58)
    print("ready" if ok else "required packages are missing -- see above")
    print("\n  conda env create -f environment.yml")
    print("  conda activate vicinal")
    return 0 if ok else 1


def demo():
    """Build a tiny SYNTHETIC store and run the parts that need no CDDD."""
    import random, subprocess, tempfile
    print(BANNER)
    print("\nSelf-test on synthetic data. These are machine-generated valid")
    print("structures, NOT real compounds -- this checks the installation,")
    print("it is not a scientific demonstration.\n")
    try:
        import pandas as pd
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
    except ImportError as e:
        print(f"cannot run demo: {e}")
        return 1

    work = os.path.join(tempfile.gettempdir(), "lbdd_demo")
    os.makedirs(work, exist_ok=True)
    pq = os.path.join(work, "demo.parquet")
    store = os.path.join(work, "store")

    frag = ["c1ccccc1", "C(=O)N", "CCO", "c1ccncc1", "C1CCCCC1", "CC(C)",
            "N1CCOCC1", "c1ccsc1", "C(=O)O", "CN", "c1ccc2ccccc2c1", "OC"]
    r = random.Random(0)
    rows, seen, tries = [], set(), 0
    while len(rows) < 5000 and tries < 200000:
        tries += 1
        s = "".join(r.choice(frag) for _ in range(r.randint(3, 6)))
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        c = Chem.MolToSmiles(m)
        if c in seen:
            continue
        seen.add(c)
        rows.append({"cid": r.randint(1, 10 ** 8), "desalted_smiles": c,
                     "inchikey": Chem.MolToInchiKey(m)})
    pd.DataFrame(rows).to_parquet(pq)
    print(f"  wrote {len(rows):,} synthetic molecules -> {pq}\n")

    py = sys.executable
    steps = [
        ("build store",       [py, "lbdd.py", "build", pq, store]),
        ("verify keys",       [py, "lbdd.py", "verify", store, "--sample", "300"]),
        ("fingerprint index", [py, "lbdd.py", "fingerprint", store,
                               "--bits", "1024", "--block", "1000"]),
    ]
    for label, cmd in steps:
        print(f"--- {label} ---")
        if subprocess.run(cmd, cwd=HERE).returncode != 0:
            print(f"\n{label} FAILED")
            return 1
        print()

    gen = os.path.join(work, "generated.smi")
    with open(gen, "w") as f:
        import pyarrow.parquet as pqa
        t = pqa.ParquetFile(pq).read(columns=["desalted_smiles"]).to_pylist()
        f.write("\n".join(x["desalted_smiles"] for x in t[:3]))
        f.write("\nOCCc1ccccc1CCN(C)CC\nCCOc1ccccc1C(=O)NCCCN1CCOCC1\n")
    print("--- novelty screen (3 known + 2 invented) ---")
    subprocess.run([py, "lbdd.py", "screen", store, gen], cwd=HERE)

    # The demo index is deliberately built at 1024 bits while the build
    # default is 2048, so this check fails loudly if any component ever
    # goes back to hardcoding a width. A folded fingerprint's Tanimoto
    # depends on the fold width, so retrieval and scaffold similarity must
    # use the same one.
    print("\n--- fingerprint width is read from the index ---")
    sys.path.insert(0, HERE)
    from morgan_index import fp_settings, make_generator
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    radius, bits = fp_settings(store)
    width = make_generator(store).GetFingerprint(
        Chem.MolFromSmiles("c1ccccc1")).GetNumBits()
    print(f"  index built at   : Morgan radius {radius}, {bits} bits")
    print(f"  generator yields : {width} bits")
    if width != bits or bits != 1024:
        print("  MISMATCH -- a component is hardcoding a fingerprint width")
        return 1
    print("  match")

    print(f"\nInstallation works. Demo files are in {work}")
    print("CDDD-dependent steps (search, generate, agent) were not exercised;")
    print("run `lbdd doctor` to confirm jax_cddd is importable.")
    return 0


def sample(argv):
    """Extract a small subset of a built store as a parquet others can use.

    Intended for making an example dataset to deposit alongside the code, so
    a user can exercise the real pipeline without rebuilding from PubChem.
    """
    import argparse
    ap = argparse.ArgumentParser(prog="lbdd sample", description=sample.__doc__)
    ap.add_argument("store_dir")
    ap.add_argument("out_parquet")
    ap.add_argument("--n", type=int, default=100_000,
                    help="molecules to extract (evenly strided)")
    a = ap.parse_args(argv)

    import pandas as pd
    from pubchem_pq import Store
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    st = Store(a.store_dir)
    stride = max(1, len(st) // a.n)
    rows, skipped = [], 0
    for i, row in enumerate(range(0, len(st), stride)):
        if len(rows) >= a.n:
            break
        smi = st.smiles_at(row)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            skipped += 1
            continue
        try:
            rows.append({"cid": int(st.cids[row]), "desalted_smiles": smi,
                         "inchikey": Chem.MolToInchiKey(m)})
        except Exception:
            skipped += 1
        if len(rows) % 20000 == 0 and rows:
            print(f"  {len(rows):,}/{a.n:,}", flush=True)
    pd.DataFrame(rows).to_parquet(a.out_parquet, compression="snappy")
    size = os.path.getsize(a.out_parquet) / 1e6
    print(f"\nwrote {a.out_parquet}")
    print(f"  molecules : {len(rows):,} (every {stride}th of {len(st):,})")
    print(f"  size      : {size:.1f} MB")
    print(f"  skipped   : {skipped:,}")
    print("\n  Keys are recomputed from the stored structures, so this subset")
    print("  is self-consistent and passes `lbdd verify` on its own.")
    print("  Check the source database's redistribution terms before")
    print("  depositing a derived subset.")
    return 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(textwrap.dedent(__doc__).strip())
        return 0
    cmd = sys.argv[1]
    if cmd == "doctor":
        return doctor()
    if cmd == "demo":
        return demo()
    if cmd == "sample":
        return sample(sys.argv[2:])
    if cmd not in ROUTES:
        print(f"unknown subcommand: {cmd}\n")
        print(textwrap.dedent(__doc__).strip())
        return 2
    script, inject = ROUTES[cmd]
    sys.argv = [os.path.join(HERE, script)] + inject + sys.argv[2:]
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())

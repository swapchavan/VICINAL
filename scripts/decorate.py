"""
decorate.py -- step 2 of the two-step strategy: R-group enumeration on cores.

Step 1 (generate.py / generator_agent.py) explores latent space to propose new
CORES -- ring systems the scaffold itself does not have. It is good at that and
poor at decoration: in our runs roughly a quarter of decoded structures were
chemically implausible.

Step 2 is the reverse. Enumeration cannot invent a ring system, but every
product is a valid, synthesisable substitution by construction. Run it on the
cores step 1 found, screen the result against the reference library, and the
two cover each other's weakness.

    # decorate one core
    python decorate.py <store> --smiles "<core>" --n 300 --output deco.csv

    # decorate every novel core a generate/agent run produced
    python decorate.py <store> --seeds novel.csv --n-per-seed 100 \
        --output decorated.csv

Substitution rule, and why it matters
-------------------------------------
A naive "any atom with a free H" rule puts halogens on ring nitrogens and
produces N-chloro and N-bromo amines, peroxides and hydrazines -- structures
that pass every similarity and drug-likeness check and that no chemist would
make. Here, heteroatom sites accept only carbon-anchored groups, so N-methyl
is allowed and N-Cl is not. Use --carbon-sites-only to restrict further, or
--allow-any-on-heteroatom to disable the rule.
"""

import argparse, csv, itertools, os, random, sys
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

RGROUPS = {
    "F": "[*]F", "Cl": "[*]Cl", "Br": "[*]Br", "I": "[*]I",
    "methyl": "[*]C", "ethyl": "[*]CC", "propyl": "[*]CCC",
    "isopropyl": "[*]C(C)C", "cyclopropyl": "[*]C1CC1",
    "methoxy": "[*]OC", "ethoxy": "[*]OCC", "hydroxy": "[*]O",
    "amino": "[*]N", "dimethylamino": "[*]N(C)C",
    "cyano": "[*]C#N", "trifluoromethyl": "[*]C(F)(F)F",
    "carboxyl": "[*]C(=O)O", "carboxamide": "[*]C(N)=O",
    "acetyl": "[*]C(C)=O", "sulfonamide": "[*]S(=O)(=O)N",
    "phenyl": "[*]c1ccccc1", "pyridyl": "[*]c1ccncc1",
}


def _store(d):
    from pubchem_pq import Store
    return Store(d)


def validate_fragment(name, smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid fragment SMILES for {name}: {smiles}")
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1 or dummies[0].GetDegree() != 1:
        raise ValueError(f"group {name} needs exactly one terminal [*]: {smiles}")
    if dummies[0].GetBonds()[0].GetBondType() != Chem.BondType.SINGLE:
        raise ValueError(f"group {name} must attach by a single bond")
    anchor = dummies[0].GetNeighbors()[0]
    return mol, anchor.GetAtomicNum()      # 6 = carbon-anchored


def load_groups(selected_names, groups_file):
    out = {}
    names = (list(RGROUPS) if selected_names == "all"
             else [x.strip() for x in selected_names.split(",") if x.strip()])
    unknown = sorted(set(names) - set(RGROUPS))
    if unknown:
        raise ValueError(f"unknown R groups {unknown}; choices: {list(RGROUPS)}")
    for n in names:
        out[n] = RGROUPS[n]
    if groups_file:
        with open(groups_file, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                nm, sm = row["name"].strip(), row["smiles"].strip()
                if not nm or nm in out:
                    raise ValueError(f"empty or duplicate R-group name: {nm!r}")
                out[nm] = sm
    return {n: validate_fragment(n, s) for n, s in out.items()}


def find_sites(mol, include_sidechains=False, carbon_only=False):
    """Atoms carrying a replaceable hydrogen that may bear a substituent."""
    sites = []
    for a in mol.GetAtoms():
        if not include_sidechains and not a.IsInRing():
            continue
        if a.GetAtomicNum() not in (6, 7, 8, 15, 16):
            continue
        if carbon_only and a.GetAtomicNum() != 6:
            continue
        if a.GetTotalNumHs(includeNeighbors=True) < 1:
            continue
        sites.append(a.GetIdx())
    return sites


def attach(mol, site, fragment):
    from rdkit import Chem
    dummy = next(a for a in fragment.GetAtoms() if a.GetAtomicNum() == 0)
    anchor = dummy.GetNeighbors()[0].GetIdx()
    rw = Chem.RWMol(Chem.CombineMols(mol, fragment))
    offset = mol.GetNumAtoms()
    at = rw.GetAtomWithIdx(site)
    if at.GetTotalNumHs(includeNeighbors=True) < 1:
        return None
    if at.GetNumExplicitHs() > 0:
        at.SetNumExplicitHs(at.GetNumExplicitHs() - 1)
    rw.AddBond(site, offset + anchor, Chem.BondType.SINGLE)
    rw.RemoveAtom(offset + dummy.GetIdx())
    prod = rw.GetMol()
    try:
        Chem.SanitizeMol(prod)
        return prod
    except (ValueError, RuntimeError):
        return None


def decorate_one(core_smiles, groups, n, min_sub, max_sub, rng,
                 include_sidechains, carbon_only, allow_any_on_het,
                 max_attempts):
    """Enumerate decorations of one core. Returns list of (smiles, sites, names)."""
    from rdkit import Chem
    core = Chem.MolFromSmiles(core_smiles)
    if core is None:
        return []
    eligible = find_sites(core, include_sidechains, carbon_only)
    if not eligible:
        return []
    is_carbon = {i: core.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in eligible}
    names = list(groups)

    # Carbon-anchored but still unstable on nitrogen: N-C(=O)OH is a carbamic
    # acid, which decomposes to the amine and CO2. The carbon-anchor rule alone
    # would let it through.
    UNSTABLE_ON_N = {"carboxyl"}

    def allowed(site, gname):
        if allow_any_on_het:
            return True
        if is_carbon[site]:
            return True
        if groups[gname][1] != 6:             # carbon-anchored only on N/O/S
            return False
        el = core.GetAtomWithIdx(site).GetSymbol()
        return not (el == "N" and gname in UNSTABLE_ON_N)

    seen = {Chem.MolToSmiles(core)}
    out, attempts = [], 0
    hi = min(max_sub, len(eligible))
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        k = rng.randint(min_sub, hi)
        sites = sorted(rng.sample(eligible, k))
        assign = []
        for s in sites:
            ok = [g for g in names if allowed(s, g)]
            if not ok:
                break
            assign.append((s, rng.choice(ok)))
        if len(assign) != k:
            continue
        m = core
        for s, g in assign:
            m = attach(m, s, groups[g][0])
            if m is None:
                break
        if m is None:
            continue
        smi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
        if smi in seen:
            continue
        seen.add(smi)
        out.append((smi, ";".join(str(s) for s, _ in assign),
                    ";".join(g for _, g in assign)))
    return out


def read_seeds(path):
    """SMILES from a .smi/.txt (first field) or a CSV with a 'smiles' column."""
    seeds = []
    if path.lower().endswith(".csv"):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                s = (row.get("smiles") or "").strip()
                if s:
                    seeds.append(s)
    else:
        with open(path) as f:
            for ln in f:
                ln = ln.strip()
                if ln and not ln.startswith("#"):
                    seeds.append(ln.split()[0])
    return seeds


def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store_dir")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--smiles", help="a single core to decorate")
    src.add_argument("--seeds", help="file of cores (.smi, or .csv with a smiles column)")
    p.add_argument("--n", type=int, default=300, help="products for a single core")
    p.add_argument("--n-per-seed", type=int, default=100)
    p.add_argument("--min-substitutions", type=int, default=1)
    p.add_argument("--max-substitutions", type=int, default=2)
    p.add_argument("--groups", default="all")
    p.add_argument("--groups-file")
    p.add_argument("--include-sidechains", action="store_true")
    p.add_argument("--carbon-sites-only", action="store_true",
                   help="substitute carbon atoms only")
    p.add_argument("--allow-any-on-heteroatom", action="store_true",
                   help="disable the carbon-anchor rule (permits N-halo, etc.)")
    p.add_argument("--mw-max", type=float)
    p.add_argument("--logp-max", type=float)
    p.add_argument("--novel-only", action="store_true")
    p.add_argument("--no-stereo-check", action="store_true",
                   help="report novelty on the exact InChIKey alone; see "
                        "chem.stereoisomer_keys")
    p.add_argument("--keep-liabilities", action="store_true",
                   help="decorate cores carrying a soft liability (free "
                        "thiol, hydrazine, aromatic nitro, azide, "
                        "isocyanate) as well. Each appears in a marketed "
                        "drug, so they are reported rather than impossible.")
    p.add_argument("--max-attempts", type=int, default=200000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output")
    a = p.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    from chem import (alert_for, is_reasonable, desalted_key, implausible,
                      liability)

    groups = load_groups(a.groups, a.groups_file)
    raw_cores = [a.smiles] if a.smiles else read_seeds(a.seeds)
    cores, bad, soft = [], [], []
    for c in raw_cores:
        why = implausible(c)
        if why:
            bad.append((c, why))
            continue
        lia = "" if a.keep_liabilities else liability(c)
        if lia:
            soft.append((c, lia))
            continue
        cores.append(c)
    if bad:
        print(f"skipping {len(bad)} implausible core(s):")
        for c, why in bad:
            print(f"    {c:<40} {why}")
    if soft:
        print(f"skipping {len(soft)} core(s) carrying a liability "
              f"(--keep-liabilities overrides):")
        for c, why in soft:
            print(f"    {c:<40} {why}")
    per = a.n if a.smiles else a.n_per_seed
    rng = random.Random(a.seed)
    store = _store(a.store_dir)

    print(f"cores        : {len(cores)}")
    print(f"R groups     : {len(groups)}")
    print(f"per core     : up to {per}")
    print(f"heteroatom N/O/S sites: "
          f"{'excluded' if a.carbon_sites_only else ('any group' if a.allow_any_on_heteroatom else 'carbon-anchored groups only')}\n")

    rows, skipped = [], 0
    for i, core in enumerate(cores, 1):
        prods = decorate_one(core, groups, per, a.min_substitutions,
                             a.max_substitutions, rng, a.include_sidechains,
                             a.carbon_sites_only, a.allow_any_on_heteroatom,
                             a.max_attempts)
        for smi, sites, names in prods:
            m = Chem.MolFromSmiles(smi)
            if m is None or not is_reasonable(m) or implausible(m):
                skipped += 1
                continue
            mw = Descriptors.MolWt(m)
            lp = Descriptors.MolLogP(m)
            if a.mw_max and mw > a.mw_max:
                continue
            if a.logp_max is not None and lp > a.logp_max:
                continue
            rows.append({"smiles": smi, "core": core, "sites": sites,
                         "r_groups": names, "mw": round(mw, 1),
                         "logp": round(lp, 2),
                         "tpsa": round(Descriptors.TPSA(m), 1),
                         "hbd": Descriptors.NumHDonors(m),
                         "hba": Descriptors.NumHAcceptors(m),
                         "rotb": Descriptors.NumRotatableBonds(m),
                         "qed": round(QED.qed(m), 3),
                         "alert": alert_for(m),
                         "liability": liability(m)})
        if i % 10 == 0 or i == len(cores):
            print(f"  {i}/{len(cores)} cores -> {len(rows):,} products", flush=True)

    # novelty against the reference library.  Deduplicate on the InChIKey
    # while doing it: two different cores can be decorated to the same
    # structure, and the per-core `seen` set cannot see across cores.
    keys, keep, seen_keys = [], [], set()
    for r in rows:
        _, k = desalted_key(r["smiles"])
        if k is None or k in seen_keys:
            continue
        seen_keys.add(k)
        keys.append(k); keep.append(r)
    pos = list(store.positions(keys)) if keys else []
    from chem import classify_novelty
    chk = not a.no_stereo_check
    for r, k, h in zip(keep, keys, pos):
        r["inchikey"] = k
        r["status"], r["pubchem_cid"] = classify_novelty(
            store, r["smiles"], k, h, check_stereo=chk)
    rows = [r for r in keep
            if not (a.novel_only and r["status"] != "NOVEL")]

    n_novel = sum(1 for r in rows if r["status"] == "NOVEL")
    n_stereo = sum(1 for r in rows if r["status"] == "KNOWN_STEREOISOMER")
    n_alert = sum(1 for r in rows if r["alert"])
    _ = n_stereo
    rows.sort(key=lambda r: (-r["qed"],))
    print(f"\nproducts     : {len(rows):,}")
    print(f"  NOVEL      : {n_novel:,}   KNOWN: {len(rows)-n_novel:,}")
    print(f"  alerts     : {n_alert:,} (annotated, not removed)")
    if skipped:
        print(f"  discarded  : {skipped:,} implausible")
    print(f"\n  {'status':<7} {'qed':>5} {'mw':>7}  r-groups            smiles")
    for r in rows[:20]:
        print(f"  {r['status']:<7} {r['qed']:>5.3f} {r['mw']:>7.1f}  "
              f"{r['r_groups'][:18]:<18}  {r['smiles'][:46]}")
    if len(rows) > 20:
        print(f"  ... and {len(rows)-20:,} more")

    if a.output and rows:
        cols = ["smiles", "inchikey", "status", "pubchem_cid", "core",
                "sites", "r_groups", "mw", "logp", "tpsa", "hbd", "hba",
                "rotb", "qed", "alert", "liability"]
        _ensure_dir(a.output)
        with open(a.output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"\nsaved to {a.output}")


if __name__ == "__main__":
    main()

"""
generator_agent.py -- scaffold-to-novel-molecules as a LangGraph agent.

Why an agent rather than the straight-line script: the sampling width that
works depends on the scaffold and on how crowded its region of chemical space
is, and you cannot know it in advance. Pick sigma too high and most decodes
are invalid; too low and you regenerate molecules PubChem already has. This
runs in rounds, measures validity / novelty / duplication each round, retunes
itself, and stops as soon as it has enough. You set the goal, not the knobs.

Graph
                 setup -> locality -> encode_neighbourhood
                                              |
                                              v
             +--------------------------->  sample
             |                                |
             |                                v
             |                             decode
             |                                |
             |                                v
             |                            validate
             |                                |
             |                                v
             |                              screen        (InChIKey vs 113.6M)
             |                                |
             |                                v
             |                             evaluate
             |                            /          \\
             +------- adapt <--- keep going        done ---> report
                  (retune sigma/mode)

Control rules in `adapt`:
  validity low            -> sigma down   (sampling off the trained manifold)
  validity high, few novel-> sigma up     (too timid, rediscovering PubChem)
  many duplicates         -> sigma up     (collapsed onto one mode)
  nothing passing filters -> widen the net, then relax the similarity floor

    pip install langgraph
    python generator_agent.py store --smiles "<scaffold>" --target 200 ^
        --output novel.csv

    python generator_agent.py store --smiles "<scaffold>" --target 500 ^
        --max-rounds 8 --per-round 1000 --min-qed 0.5 --trace agent_log.json

Needs generate.py beside it (shared encode/decode/property helpers) plus the
rest of the module: pubchem_pq.py, morgan_index.py, local_cddd.py.
LangGraph is used when installed; without it an identical built-in runner
executes the same graph, so the script never hard-fails on a missing package.
"""

import argparse, csv, json, os, sys, time
from typing import Any, Dict, List, Optional
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict


class GenState(TypedDict, total=False):
    # inputs
    store_dir: str
    scaffold: str
    canon: str
    target: int
    per_round: int
    max_rounds: int
    candidates: int
    min_tanimoto: float
    min_tan_scaffold: float
    min_qed: float
    require_smarts: str
    exclude_core_alerts: bool
    keep_liabilities: bool
    no_stereo_check: bool
    select: str
    decorate_all: bool
    selected: list
    additional: list
    do_decorate: bool
    n_per_core: int
    max_substitutions: int
    groups: str
    decorated: List[Dict]
    batch: int
    seed: int
    # working
    model: Any
    decoder: Any
    store: Any
    svec: Any
    neigh: Any
    rows: Any
    sigma: float
    mode: str
    round: int
    raw: List[str]
    fresh: List[str]
    screened: List[Dict]
    accepted: List[Dict]
    seen: set
    history: List[Dict]
    note: str
    done: bool
    # per-round working values. LangGraph only carries keys declared here,
    # so anything a node passes to the next node must be in this schema.
    pts: Any
    validity: float
    dup_rate: float
    novel_rate: float
    pass_rate: float


# ---------------------------------------------------------------- nodes
def n_setup(s: GenState) -> GenState:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    import generate as G

    from chem import parent_smiles
    canon = parent_smiles(s["scaffold"])
    if canon is None:
        raise SystemExit("invalid scaffold SMILES")
    print(f"scaffold : {canon}")
    print(f"target   : {s['target']} novel molecules "
          f"(max {s['max_rounds']} rounds x {s['per_round']})")
    # State the fingerprint the store was built with. Every Tanimoto in
    # this run -- retrieval and scaffold similarity alike -- uses it, so
    # the number to quote in a methods section is printed here.
    from morgan_index import fp_settings
    _r, _b = fp_settings(s["store_dir"])
    print(f"fingerprint: Morgan radius {_r}, {_b} bits (from the store's "
          f"index)\n")

    model = G.get_model()
    decoder, dname = G.find_decoder(model)
    print(f"  decoder: model.{dname}()")
    from pubchem_pq import Store
    return {"canon": canon, "model": model, "decoder": decoder,
            "store": Store(s["store_dir"]), "round": 0, "accepted": [],
            "seen": set(), "history": [], "done": False}


def n_locality(s: GenState) -> GenState:
    from local_cddd import locality
    print("locality : Morgan neighbourhood over all molecules")
    rows, tans, dt = locality(s["store_dir"], s["canon"], s["candidates"],
                              s["min_tanimoto"])
    print(f"  {rows.size:,} neighbours in {dt:.1f} s "
          f"(Tanimoto {tans.min():.3f}-{tans.max():.3f})")
    return {"rows": rows}


def n_encode_neighbourhood(s: GenState) -> GenState:
    from local_cddd import ensure_encoded
    import generate as G
    print("encode   : CDDD embeddings of the neighbourhood (cached)")
    cache = ensure_encoded(s["store_dir"], s["rows"], s["batch"])
    pos = cache.positions(s["rows"])
    neigh = np.asarray(cache.emb[pos[pos >= 0]], dtype=np.float32)
    svec = G.encode(s["model"], [s["canon"]])[0]
    return {"neigh": neigh, "svec": svec}


def n_sample(s: GenState) -> GenState:
    import generate as G
    rnd = s["round"] + 1
    rng = np.random.default_rng(s["seed"] + rnd * 1009)
    pts = G.sample_points(s["svec"], s["neigh"], s["per_round"],
                          s["mode"], s["sigma"], rng)
    print(f"\n--- round {rnd}  sigma={s['sigma']:.2f}  mode={s['mode']}  "
          f"points={len(pts):,} ---")
    return {"round": rnd, "pts": pts}


def n_decode(s: GenState) -> GenState:
    import generate as G
    t0 = time.perf_counter()
    raw = G.decode(s["decoder"], s["pts"], s["batch"])
    print(f"  decoded in {(time.perf_counter() - t0) / 60:.1f} min")
    return {"raw": raw}


def n_validate(s: GenState) -> GenState:
    from rdkit import Chem
    seen = s["seen"]
    fresh, invalid, dup = [], 0, 0
    for smi in s["raw"]:
        if not smi or not isinstance(smi, str):
            invalid += 1
            continue
        from chem import parent_smiles, is_reasonable, implausible
        # is_reasonable() deliberately runs on the string AS DECODED: a
        # carbocation must be rejected, not silently repaired.
        if not is_reasonable(smi):
            invalid += 1
            continue
        c = parent_smiles(smi)
        if c is None:
            invalid += 1
            continue
        # implausible() runs on the canonical parent, NOT on the raw string.
        # A decoder that emits a protonated form puts the nitrogen at NX4,
        # where the aminal and hemiaminal patterns cannot match; screening
        # the raw string let such a molecule through step 1 and it was then
        # refused by step 2, so the two steps disagreed.
        if implausible(smi) or implausible(c):
            invalid += 1
            continue
        if c == s["canon"] or c in seen:
            dup += 1
            continue
        seen.add(c)
        fresh.append(c)
    n = max(len(s["raw"]), 1)
    print(f"  valid {n - invalid:,}/{n:,} ({100 * (n - invalid) / n:.0f}%)   "
          f"duplicates {dup:,}   new structures {len(fresh):,}")
    return {"fresh": fresh, "seen": seen,
            "validity": (n - invalid) / n, "dup_rate": dup / n}


def n_screen(s: GenState) -> GenState:
    from rdkit import Chem
    store = s["store"]
    from chem import desalted_key, classify_novelty
    keys, mols = [], []
    for smi in s["fresh"]:
        _, k = desalted_key(smi)
        if k is None:
            continue
        keys.append(k); mols.append(smi)
    hit = store.positions(keys) if keys else np.empty(0, np.int64)
    chk = not s.get("no_stereo_check")
    out = []
    for smi, key, h in zip(mols, keys, hit.tolist()):
        st, cid = classify_novelty(store, smi, key, h, check_stereo=chk)
        out.append({"smiles": smi, "inchikey": key,
                    "status": st, "pubchem_cid": cid})
    n_novel = sum(1 for r in out if r["status"] == "NOVEL")
    n_stereo = sum(1 for r in out if r["status"] == "KNOWN_STEREOISOMER")
    n_known = len(out) - n_novel - n_stereo
    extra = f"   KNOWN(stereoisomer) {n_stereo:,}" if n_stereo else ""
    print(f"  novelty: KNOWN {n_known:,}{extra}   NOVEL {n_novel:,}")
    return {"screened": out,
            "novel_rate": n_novel / max(len(out), 1)}


def n_evaluate(s: GenState) -> GenState:
    import generate as G
    from rdkit import Chem
    from morgan_index import make_generator
    # Must match the store's index, not a hardcoded size: a folded
    # fingerprint's Tanimoto depends on the fold width, so scoring here at
    # a different width than the retrieval step used would mix two
    # similarity measures under one name.
    gen = make_generator(s["store_dir"])
    ref = gen.GetFingerprint(Chem.MolFromSmiles(s["canon"]))

    patt = (Chem.MolFromSmarts(s["require_smarts"])
            if s.get("require_smarts") else None)
    kept = []
    for r in s["screened"]:
        if r["status"] != "NOVEL":
            continue
        if patt is not None:
            mm = Chem.MolFromSmiles(r["smiles"])
            if mm is None or not mm.HasSubstructMatch(patt):
                continue
        t = G.tanimoto_to(ref, r["smiles"], gen)
        if t < s["min_tan_scaffold"]:
            continue
        p = G.properties(r["smiles"]) or {}
        if s["min_qed"] and isinstance(p.get("qed"), float) \
                and p["qed"] < s["min_qed"]:
            continue
        from chem import alert_for, liability
        kept.append({**r, "tanimoto_to_scaffold": round(float(t), 4),
                     "round": s["round"], "alert": alert_for(r["smiles"]),
                     "liability": liability(r["smiles"]),
                     **p})

    accepted = s["accepted"] + kept
    pass_rate = len(kept) / max(len(s["screened"]), 1)
    print(f"  passed filters: {len(kept):,}   "
          f"total accepted: {len(accepted):,}/{s['target']}")

    hist = s["history"] + [{
        "round": s["round"], "sigma": round(s["sigma"], 3), "mode": s["mode"],
        "validity": round(s["validity"], 3),
        "duplicate_rate": round(s["dup_rate"], 3),
        "novel_rate": round(s["novel_rate"], 3),
        "passed": len(kept), "cumulative": len(accepted)}]

    done = len(accepted) >= s["target"] or s["round"] >= s["max_rounds"]
    out = {"accepted": accepted, "history": hist, "done": done,
           "pass_rate": pass_rate}
    if done:
        # Split into the cores that satisfy the target and the surplus.
        # Done here rather than at reporting time because decoration
        # consumes the selected set.
        sel, extra = select_cores(accepted, s["target"],
                                  s.get("select") or "tanimoto",
                                  s["store_dir"])
        out["selected"], out["additional"] = sel, extra
        if extra:
            print(f"  target {s['target']}: {len(sel):,} selected by "
                  f"{s.get('select') or 'tanimoto'}, {len(extra):,} "
                  f"additional")
        elif len(accepted) < s["target"]:
            print(f"  target {s['target']} not reached: {len(accepted):,} "
                  f"accepted in {s['round']} round(s)")
    return out


def n_adapt(s: GenState) -> GenState:
    """Retune from what the last round measured."""
    sigma, mode, notes = s["sigma"], s["mode"], []
    v, d, nv = s["validity"], s["dup_rate"], s["novel_rate"]

    if v < 0.35:
        sigma *= 0.65
        notes.append(f"validity {v:.0%} low -> sigma down")
    elif v > 0.85 and nv < 0.35:
        sigma *= 1.3
        notes.append(f"validity {v:.0%} but only {nv:.0%} novel -> sigma up")
    elif d > 0.5:
        sigma *= 1.25
        notes.append(f"{d:.0%} duplicates -> sigma up")
    elif s["pass_rate"] < 0.05:
        if s.get("require_smarts"):
            # A substructure constraint inverts the usual response. Widening
            # the search makes the required core LESS likely to survive, so
            # starvation here means move closer to the scaffold, not further.
            sigma *= 0.8
            notes.append(f"few passing under a substructure constraint "
                         f"-> sigma DOWN, closer to the scaffold")
        elif mode != "perturb":
            mode = "perturb"
            notes.append("few passing -> switch to perturb for more diversity")
        else:
            sigma *= 1.15
            notes.append("few passing -> sigma up")
    else:
        notes.append("rates healthy -> settings unchanged")

    sigma = float(np.clip(sigma, 0.15, 4.0))
    note = "; ".join(notes)
    print(f"  adapt: {note}  -> sigma={sigma:.2f}, mode={mode}")
    return {"sigma": sigma, "mode": mode, "note": note}


# --------------------------------------------------------------------------
# Choosing which accepted cores satisfy the target
# --------------------------------------------------------------------------
def select_cores(accepted, target, mode, store_dir):
    """Split accepted cores into (selected, additional).

    The stopping condition is evaluated after a complete round, so a run
    ends at or above its target rather than exactly on it. Truncating
    silently would discard molecules that passed every filter, so the
    surplus is written to its own file instead and the rule used to split
    them is named in the output.

    Modes:
      tanimoto  most similar to the query scaffold first. The default,
                because similarity to the scaffold is the quantity the
                user constrained with --min-tanimoto-to-scaffold.
      diverse   maximally dissimilar subset by MaxMin over the Morgan
                fingerprints, seeded with the core closest to the query.
                Use when the point is to span the neighbourhood rather
                than to stay near it.
      discovery the order in which they were found: round, then position
                within the round.
      qed       highest QED first. Offered for completeness and not the
                default: a drug-likeness score does not express whether a
                structure can be isolated, and on development data it
                mildly favoured motifs that cannot.
    """
    n = len(accepted)
    if target is None or n <= target:
        order = list(range(n))
    elif mode == "discovery":
        order = sorted(range(n), key=lambda i: (accepted[i].get("round", 0), i))
    elif mode == "qed":
        order = sorted(range(n),
                       key=lambda i: -(accepted[i].get("qed") or 0))
    elif mode == "diverse":
        from rdkit import Chem, DataStructs, RDLogger
        RDLogger.DisableLog("rdApp.*")
        from morgan_index import make_generator
        gen = make_generator(store_dir)
        fps, ok = [], []
        for i, r in enumerate(accepted):
            m = Chem.MolFromSmiles(r["smiles"])
            if m is not None:
                fps.append(gen.GetFingerprint(m)); ok.append(i)
        if not ok:
            order = list(range(n))
        else:
            # seed with the core closest to the query, then repeatedly add
            # whichever remaining core is furthest from everything chosen
            start = max(range(len(ok)),
                        key=lambda j: accepted[ok[j]].get("tanimoto_to_scaffold", 0))
            chosen = [start]
            mind = [1.0 - DataStructs.TanimotoSimilarity(fps[start], f)
                    for f in fps]
            mind[start] = -1.0
            while len(chosen) < len(ok):
                nxt = max(range(len(ok)), key=lambda j: mind[j])
                if mind[nxt] < 0:
                    break
                chosen.append(nxt)
                mind[nxt] = -1.0
                for j in range(len(ok)):
                    if mind[j] >= 0:
                        d = 1.0 - DataStructs.TanimotoSimilarity(fps[nxt], fps[j])
                        if d < mind[j]:
                            mind[j] = d
            order = [ok[j] for j in chosen]
            order += [i for i in range(n) if i not in set(order)]
    else:  # tanimoto
        order = sorted(range(n),
                       key=lambda i: -(accepted[i].get("tanimoto_to_scaffold") or 0))

    for rank, i in enumerate(order, 1):
        accepted[i]["rank"] = rank
    cut = n if target is None else min(target, n)
    sel = [accepted[i] for i in order[:cut]]
    extra = [accepted[i] for i in order[cut:]]
    for r in sel:
        r["selected"] = "yes"
    for r in extra:
        r["selected"] = "no"
    return sel, extra


def overflow_path(output):
    """Companion file for cores beyond the target."""
    if not output:
        return None
    base, ext = os.path.splitext(output)
    return base + "_additional" + (ext or ".csv")


def n_decorate(s: GenState) -> GenState:
    """Step 2: R-group enumeration on the novel cores step 1 found.

    Latent sampling proposes ring systems but decorates them badly;
    enumeration cannot invent a ring system but every product is a valid
    substitution. Running the second on the output of the first is the whole
    point of the two-step design, and keeping it in one graph means the cores
    never leave memory.
    """
    import random
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    from decorate import load_groups, decorate_one
    from chem import (alert_for, is_reasonable, desalted_key, implausible,
                      liability)

    # Step 2 multiplies whatever step 1 hands it. A core carrying a hard
    # implausible motif would contribute n_per_core products, every one of
    # them unusable, so cores are screened again here.
    # Decorate the cores that satisfy the target, not every accepted
    # core: a user who asked for 30 expects 30 decorated, and the
    # surplus is still written to its own file. --decorate-all
    # restores enumeration over everything accepted.
    source = s["accepted"] if s.get("decorate_all") else s["selected"]
    cores, dropped_impl, dropped_liab, dropped_alert = [], [], [], []
    for r in source:
        smi = r["smiles"]
        why = implausible(smi)
        if why:
            dropped_impl.append((smi, why))
            continue
        if not s.get("keep_liabilities"):
            lia = liability(smi)
            if lia:
                dropped_liab.append((smi, lia))
                continue
        if s.get("exclude_core_alerts"):
            al = alert_for(smi)
            if al:
                dropped_alert.append((smi, al))
                continue
        cores.append(smi)
    if not cores:
        print("\nstep 2 skipped: step 1 found no cores")
        return {"decorated": []}

    print(f"\n{'=' * 64}")
    print(f"step 2  R-group enumeration on {len(cores)} cores")
    print(f"{'=' * 64}")
    if dropped_impl:
        print(f"  {len(dropped_impl)} core(s) not decorated (implausible):")
        for smi, why in dropped_impl:
            print(f"    {smi:<40} {why}")
    if dropped_liab:
        print(f"  {len(dropped_liab)} core(s) not decorated (liability; "
              f"--keep-liabilities overrides):")
        for smi, why in dropped_liab:
            print(f"    {smi:<40} {why}")
    if dropped_alert:
        print(f"  {len(dropped_alert)} core(s) not decorated (alert):")
        for smi, why in dropped_alert:
            print(f"    {smi:<40} {why}")
    groups = load_groups(s.get("groups") or "all", None)
    rng = random.Random(s["seed"] + 7919)
    store = s["store"]
    t0 = time.perf_counter()

    rows = []
    for i, core in enumerate(cores, 1):
        for smi, sites, names in decorate_one(
                core, groups, s["n_per_core"], 1, s["max_substitutions"],
                rng, False, False, False, 200_000):
            m = Chem.MolFromSmiles(smi)
            if m is None or not is_reasonable(m) or implausible(m):
                continue
            rows.append({"smiles": smi, "core": core, "sites": sites,
                         "r_groups": names,
                         "mw": round(Descriptors.MolWt(m), 1),
                         "logp": round(Descriptors.MolLogP(m), 2),
                         "tpsa": round(Descriptors.TPSA(m), 1),
                         "hbd": Descriptors.NumHDonors(m),
                         "hba": Descriptors.NumHAcceptors(m),
                         "rotb": Descriptors.NumRotatableBonds(m),
                         "qed": round(QED.qed(m), 3),
                         "alert": alert_for(m),
                         "liability": liability(m)})
        if i % 10 == 0 or i == len(cores):
            print(f"  {i}/{len(cores)} cores -> {len(rows):,} products",
                  flush=True)

    # Deduplicate on the InChIKey: two different cores can be decorated to
    # the same structure, and the per-core `seen` set cannot see across
    # cores.
    keys, keep, seen_keys = [], [], set()
    for r in rows:
        _, k = desalted_key(r["smiles"])
        if k is None or k in seen_keys:
            continue
        seen_keys.add(k)
        keys.append(k); keep.append(r)
    pos = list(store.positions(keys)) if keys else []
    chk = not s.get("no_stereo_check")
    from chem import classify_novelty
    for r, k, h in zip(keep, keys, pos):
        r["inchikey"] = k
        r["status"], r["pubchem_cid"] = classify_novelty(
            store, r["smiles"], k, h, check_stereo=chk)
    novel = [r for r in keep if r["status"] == "NOVEL"]
    n_st = sum(1 for r in keep if r["status"] == "KNOWN_STEREOISOMER")
    alerts = sum(1 for r in novel if r["alert"])
    print(f"  products   : {len(keep):,}")
    if n_st:
        print(f"  KNOWN as a stereoisomer: {n_st:,} "
              f"(skeleton already in the library)")
    print(f"  NOVEL      : {len(novel):,}   KNOWN: {len(keep)-len(novel):,}")
    print(f"  alerts     : {alerts:,} of the novel (annotated, not removed)")
    print(f"  elapsed    : {time.perf_counter() - t0:.0f} s")
    keep.sort(key=lambda r: -r["qed"])
    return {"decorated": keep}


def n_report(s: GenState) -> GenState:
    sel = s.get("selected") or s["accepted"]
    extra = s.get("additional") or []
    acc = sorted(sel, key=lambda r: -r.get("tanimoto_to_scaffold", 0))
    print(f"\n{'=' * 64}")
    if extra:
        print(f"{len(acc):,} novel molecules (target {s['target']}) after "
              f"{s['round']} round(s); {len(extra):,} additional")
    else:
        print(f"{len(acc):,} novel molecules after {s['round']} round(s)")
    print(f"{'=' * 64}\n")
    print(f"  {'rnd':>3} {'tanim':>6} {'qed':>5} {'mw':>7}  smiles")
    for r in acc[:25]:
        print(f"  {r.get('round',''):>3} {r.get('tanimoto_to_scaffold',0):>6.3f} "
              f"{str(r.get('qed','')):>5} {str(r.get('mw','')):>7}  "
              f"{r['smiles'][:60]}")
    if len(acc) > 25:
        print(f"  ... and {len(acc) - 25} more")

    dec = s.get("decorated") or []
    if dec:
        dn = [r for r in dec if r["status"] == "NOVEL"]
        print(f"\n  step 2 produced {len(dec):,} decorated structures, "
              f"{len(dn):,} novel")
        print(f"  {'qed':>5} {'mw':>7}  {'r-groups':<20} smiles")
        for r in dn[:15]:
            print(f"  {r['qed']:>5.3f} {r['mw']:>7.1f}  "
                  f"{r['r_groups'][:18]:<20} {r['smiles'][:44]}")
        if len(dn) > 15:
            print(f"  ... and {len(dn)-15:,} more")
    na = sum(1 for r in acc if r.get("alert"))
    nl = sum(1 for r in acc if r.get("liability"))
    if extra:
        print(f"\n  additional cores beyond the target: {len(extra):,} "
              f"(written to their own file; selection rule: "
              f"{s.get('select') or 'tanimoto'})")
    print(f"\n  carrying a structural alert: {na:,}/{len(acc):,} "
          f"(annotated, not removed)")
    if nl:
        print(f"  carrying a liability       : {nl:,}/{len(acc):,} "
              f"(reported; not carried into step 2 without "
              f"--keep-liabilities)")
        print(f"  usable cores               : {len(acc) - nl:,}/{len(acc):,}")
    print(f"\n  round-by-round:")
    print(f"  {'rnd':>3} {'sigma':>6} {'mode':>11} {'valid':>6} {'dup':>5} "
          f"{'novel':>6} {'kept':>5} {'total':>6}")
    for h in s["history"]:
        print(f"  {h['round']:>3} {h['sigma']:>6.2f} {h['mode']:>11} "
              f"{h['validity']:>6.0%} {h['duplicate_rate']:>5.0%} "
              f"{h['novel_rate']:>6.0%} {h['passed']:>5} {h['cumulative']:>6}")
    return {"accepted": acc}


# ------------------------------------------------------------- the graph
def build_graph():
    """LangGraph if present; otherwise an identical built-in runner."""
    try:
        from langgraph.graph import StateGraph, START, END
    except ImportError:
        return None

    g = StateGraph(GenState)
    for name, fn in [("setup", n_setup), ("locality", n_locality),
                     ("encode_neighbourhood", n_encode_neighbourhood),
                     ("sample", n_sample), ("decode", n_decode),
                     ("validate", n_validate), ("screen", n_screen),
                     ("evaluate", n_evaluate), ("adapt", n_adapt),
                     ("decorate", n_decorate), ("report", n_report)]:
        g.add_node(name, fn)

    g.add_edge(START, "setup")
    g.add_edge("setup", "locality")
    g.add_edge("locality", "encode_neighbourhood")
    g.add_edge("encode_neighbourhood", "sample")
    g.add_edge("sample", "decode")
    g.add_edge("decode", "validate")
    g.add_edge("validate", "screen")
    g.add_edge("screen", "evaluate")
    def route(s):
        if not s["done"]:
            return "adapt"
        return "decorate" if s.get("do_decorate") else "report"

    g.add_conditional_edges("evaluate", route,
                            {"adapt": "adapt", "decorate": "decorate",
                             "report": "report"})
    g.add_edge("adapt", "sample")
    g.add_edge("decorate", "report")
    g.add_edge("report", END)
    return g.compile()


def run_builtin(state: GenState) -> GenState:
    """Same graph, executed without langgraph."""
    for fn in (n_setup, n_locality, n_encode_neighbourhood):
        state.update(fn(state))
    while True:
        for fn in (n_sample, n_decode, n_validate, n_screen, n_evaluate):
            state.update(fn(state))
        if state["done"]:
            break
        state.update(n_adapt(state))
    if state.get("do_decorate"):
        state.update(n_decorate(state))
    state.update(n_report(state))
    return state


# -------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__,
          formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("store_dir")
    p.add_argument("--smiles", required=True, help="scaffold SMILES")
    p.add_argument("--target", type=int, default=200,
                   help="novel molecules wanted; stops early when reached")
    p.add_argument("--per-round", type=int, default=500)
    p.add_argument("--max-rounds", type=int, default=6)
    p.add_argument("--sigma", type=float, default=1.0, help="starting width")
    p.add_argument("--mode", choices=["perturb", "interpolate", "both"],
                   default="both")
    p.add_argument("--candidates", type=int, default=20000)
    p.add_argument("--min-tanimoto", type=float, default=0.2)
    p.add_argument("--min-tanimoto-to-scaffold", type=float, default=0.0)
    p.add_argument("--min-qed", type=float, default=0.0)
    p.add_argument("--require-smarts", default=None,
                   help="keep only molecules containing this SMARTS")
    p.add_argument("--exclude-core-alerts", action="store_true",
                   help="step 2: skip cores that carry any structural alert. "
                        "Off by default, because an alert is target-class "
                        "dependent (BRENK flags betalactam).")
    p.add_argument("--select", default="tanimoto",
                   choices=["tanimoto", "diverse", "discovery", "qed"],
                   help="which cores satisfy --target when a round ends "
                        "above it. tanimoto (default): closest to the query "
                        "scaffold first. diverse: a maximally dissimilar "
                        "subset. discovery: the order found. qed: highest "
                        "QED first, offered but not advised, since a "
                        "drug-likeness score does not express whether a "
                        "structure can be isolated.")
    p.add_argument("--additional-output", default=None,
                   help="where to write cores beyond the target. Defaults "
                        "to the --output name with _additional appended.")
    p.add_argument("--no-additional", action="store_true",
                   help="do not write the surplus cores to a file. They are "
                        "still reported in the summary.")
    p.add_argument("--decorate-all", action="store_true",
                   help="run step 2 over every accepted core rather than "
                        "only those satisfying --target.")
    p.add_argument("--no-stereo-check", action="store_true",
                   help="report novelty on the exact InChIKey alone. By "
                        "default a structure with unassigned stereocentres "
                        "is also checked against its stereoisomers, because "
                        "the library carries stereochemistry and an "
                        "unspecified centre would otherwise read as novel.")
    p.add_argument("--keep-liabilities", action="store_true",
                   help="keep cores carrying a soft liability (free thiol, "
                        "hydrazine, aromatic nitro, azide, isocyanate). Each "
                        "appears in a marketed drug, so they are reported "
                        "rather than impossible; off by default they are not "
                        "carried into step 2.")
    p.add_argument("--decorate", action="store_true",
                   help="step 2: enumerate R groups on the cores found")
    p.add_argument("--n-per-core", type=int, default=100)
    p.add_argument("--max-substitutions", type=int, default=2)
    p.add_argument("--groups", default="all")
    p.add_argument("--decorated-output",
                   help="CSV for the step-2 products (default: alongside --output)")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output")
    p.add_argument("--trace", help="write the round-by-round log as JSON")
    p.add_argument("--no-langgraph", action="store_true")
    a = p.parse_args()

    state: GenState = {
        "store_dir": a.store_dir, "scaffold": a.smiles, "target": a.target,
        "per_round": a.per_round, "max_rounds": a.max_rounds,
        "candidates": a.candidates, "min_tanimoto": a.min_tanimoto,
        "min_tan_scaffold": a.min_tanimoto_to_scaffold, "min_qed": a.min_qed,
        "require_smarts": a.require_smarts,
        "exclude_core_alerts": a.exclude_core_alerts,
        "keep_liabilities": a.keep_liabilities,
        "no_stereo_check": a.no_stereo_check,
        "select": a.select,
        "decorate_all": a.decorate_all,
        "selected": [], "additional": [],
        "do_decorate": a.decorate, "n_per_core": a.n_per_core,
        "max_substitutions": a.max_substitutions, "groups": a.groups,
        "decorated": [],
        "batch": a.batch, "seed": a.seed, "sigma": a.sigma, "mode": a.mode}

    # Create the output directories BEFORE the run, not after it: these
    # files are written only when the run finishes, so a missing folder
    # used to discard half an hour of work at the last instant.
    for path in (a.output, a.decorated_output, a.trace,
                 a.additional_output,
                 overflow_path(a.output) if a.output else None):
        if path:
            d = os.path.dirname(os.path.abspath(path))
            if d:
                os.makedirs(d, exist_ok=True)

    app = None if a.no_langgraph else build_graph()
    if app is not None:
        print("runner   : langgraph\n")
        final = app.invoke(state, {"recursion_limit": 4 * a.max_rounds + 20})
    else:
        print("runner   : built-in (langgraph not installed)\n")
        final = run_builtin(state)

    acc = final["accepted"]
    sel = final.get("selected") or acc
    extra = final.get("additional") or []
    cols = ["smiles", "inchikey", "status", "pubchem_cid", "round", "rank",
            "selected", "tanimoto_to_scaffold", "mw", "logp", "hbd", "hba",
            "tpsa", "rotb", "qed", "alert", "liability"]

    def _write(path, rows, label):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"saved {len(rows):,} {label} to {path}")

    if a.output and sel:
        print()
        _write(a.output, sel, "molecules")
        # The surplus is never discarded: every core in it passed the same
        # filters and only lost a tie-break against the target.
        if extra and not a.no_additional:
            _write(a.additional_output or overflow_path(a.output), extra,
                   "additional molecules")
    dec = final.get("decorated") or []
    if dec:
        out2 = a.decorated_output
        if not out2 and a.output:
            root, ext = os.path.splitext(a.output)
            out2 = root + "_decorated" + (ext or ".csv")
        if out2:
            cols = ["smiles", "inchikey", "status", "pubchem_cid", "core",
                    "sites", "r_groups", "mw", "logp", "tpsa", "hbd", "hba",
                    "rotb", "qed", "alert", "liability"]
            with open(out2, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                w.writeheader(); w.writerows(dec)
            print(f"saved {len(dec):,} decorated structures to {out2}")
    if a.trace:
        with open(a.trace, "w") as f:
            json.dump({"scaffold": final.get("canon"),
                       "rounds": final["history"]}, f, indent=2)
        print(f"trace written to {a.trace}")


if __name__ == "__main__":
    main()

"""Regression tests for the chemistry rules in chem.py.

Run:  python test_chem.py

The point of this file is that the two motif tiers are checked against
real molecules rather than against themselves.  MARKETED holds drugs that
are on the market and that deliberately stress the SMARTS -- a free
thiol, a hydrazine, a hydroxamic acid, an N-hydroxyurea, a cyclic
peroxide, an isolated epoxide, a phosphonate.  None of them may be
hard-rejected.  IMPLAUSIBLE_CASES holds motifs a decoder invents that
must be rejected.  Both lists are small enough to read.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chem import (implausible, liability, desalted_key, parent_smiles,
                  is_reasonable, stereoisomer_keys, undefined_stereocentres)

# Marketed drugs. None may be hard-rejected. The expected soft tier is
# given where the drug legitimately carries one.
MARKETED = [
    ("captopril",        "CC(CS)C(=O)N1CCCC1C(=O)O",                 "free thiol"),
    ("tiopronin",        "CC(S)C(=O)NCC(=O)O",                       "free thiol"),
    ("penicillamine",    "CC(C)(S)C(N)C(=O)O",                       "free thiol"),
    ("hydralazine",      "NNc1nncc2ccccc12",                         "hydrazine"),
    ("phenelzine",       "NNCCc1ccccc1",                             "hydrazine"),
    ("carbidopa",        "CC(Cc1ccc(O)c(O)c1)(NN)C(=O)O",            "hydrazine"),
    ("metronidazole",    "Cc1ncc([N+](=O)[O-])n1CCO",                "aromatic nitro"),
    # the acyl guard must spare these
    ("isoniazid",        "NNC(=O)c1ccncc1",                          ""),
    ("hydroxyurea",      "NC(=O)NO",                                 ""),
    ("vorinostat",       "O=C(CCCCCCC(=O)Nc1ccccc1)NO",              ""),
    # peroxide and epoxide must be scoped, not blanket
    ("artemisinin",      "CC1CCC2C(C)C(=O)OC3OC4(C)CCC1C32OO4",      ""),
    ("eplerenone",       "CCOC(=O)C1CC2(C)C(=O)CCC3C2CC2OC2C23CCC(=O)O2C13", ""),
    # P(V), not P-H
    ("fosfomycin",       "CC1OC1P(=O)(O)O",                          ""),
    ("alendronate",      "NCCCC(O)(P(=O)(O)O)P(=O)(O)O",             ""),
    # S(VI)/S(IV) on N, not sulfenamide
    ("sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1",          ""),
    ("acetazolamide",    "CC(=O)Nc1nnc(S(N)(=O)=O)s1",               ""),
    ("omeprazole",       "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1", ""),
    ("cefalexin",        "CC1=C(C(=O)O)N2C(=O)C(NC(=O)C(N)c3ccccc3)C2SC1", ""),
    ("penicillin G",     "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O", ""),
    ("imipramine",       "CN(C)CCCN1c2ccccc2CCc2ccccc21",            ""),
    ("carbamazepine",    "NC(=O)N1c2ccccc2C=Cc2ccccc21",             ""),
    ("metformin",        "CN(C)C(=N)N=C(N)N",                        ""),
    ("cimetidine",       "CN=C(NCCSCc1nc[nH]c1C)NC#N",               ""),
    ("aspirin",          "CC(=O)Oc1ccccc1C(=O)O",                    ""),
    ("dapsone",          "Nc1ccc(S(=O)(=O)c2ccc(N)cc2)cc1",          ""),
    ("chlorpromazine",   "CN(C)CCCN1c2ccccc2Sc2ccc(Cl)cc21",         ""),
    # quaternary ammonium drugs: their desalted parent is a cation, which
    # is why net charge is a soft liability and not an impossibility
    ("thiamine",         "Cc1ncc(C[n+]2csc(CCO)c2C)c(N)n1",
                         "net charge +1, no counter-ion"),
    ("glycopyrronium",   "C[N+]1(C)CCCC1COC(=O)C(O)(c1ccccc1)C1CCCC1",
                         "net charge +1, no counter-ion"),
    # marketed alkylating agents
    ("chlorambucil",     "OC(=O)CCCc1ccc(N(CCCl)CCCl)cc1",  "2-haloethylamine"),
    ("cyclophosphamide", "O=P1(N(CCCl)CCCl)NCCCO1",         "2-haloethylamine"),
    ("thiotepa",         "S=P(N1CC1)(N1CC1)N1CC1",          "aziridine"),
    # correctly written N-oxides and nitrate esters must not be mistaken
    # for the charge-unbalanced N-oxide the decoder produces
    ("nicotinamide N-oxide", "NC(=O)c1ccc[n+]([O-])c1",      ""),
    ("nitroglycerin",    "O=[N+]([O-])OCC(O[N+](=O)[O-])CO[N+](=O)[O-]", ""),
    # seven-membered aromatic rings are real and must survive the
    # ring-size rule added in 1.5.2
    ("colchicine",       "CC(=O)NC1CCc2cc(OC)c(OC)c(OC)c2-c2ccc(OC)c(=O)cc21", ""),
    ("azulene",          "c1ccc2cccc-2cc1",                  ""),
    ("guaiazulene",      "Cc1ccc2cccc-2c(C)c1C(C)C",         ""),
]

# Motifs observed leaving real generative runs. Each must be rejected.
IMPLAUSIBLE_CASES = [
    ("diazonium",        "N#Cc1ccc2c(c1)CCc1cc([N+]#N)ccc1N2"),
    ("phosphine P-H",    "Pc1ccc2c(c1)CCc1ccccc1N2"),
    ("N-hemiaminal",     "OCN1c2ccccc2CCc2ccccc21"),
    ("N-hemiaminal",     "CN(CO)Cc1ccc2c(c1)CCc1ccccc1N2"),
    ("N-hydroxylamine",  "ONN1c2ccccc2CCc2ccccc21"),
    ("sulfenamide N-S",  "SNN1c2ccccc2CCc2ccccc21"),
    ("N,N-aminal",       "CCN1CCN(C(=O)Nc2ccc3c(c2)Nc2ccccc2CC3)N(C)C1"),
    ("arene-fused 3-ring", "O=c1[nH]c2cc3c(cc2cc1CNc1ccc2c(c1)Nc1ccccc1CC2)O3"),
    ("N-halogen",        "ClN1c2ccccc2CCc2ccccc21"),
    ("acyclic peroxide", "CCOOCC"),
    # methenamine is a marketed formaldehyde prodrug and IS rejected: the
    # instability is the mechanism, not an exception to it
    ("N,N-aminal",       "C1N2CN3CN1CN(C2)C3"),
    # --- added in 1.5.1, all four from one real run ---------------------
    ("N-nitrosamine",    "CN(C)N=O"),
    ("C-nitroso",        "O=NC1CC(c2ccccc2)C=CN1"),
    ("iminium",          "C1=C[N+](=C2CCCCC2)CCC1c1ccccc1"),
    ("N-oxide missing O-", "O=[N+]1C=CC(c2ccccc2)CC1"),
    # --- added in 1.5.2 -------------------------------------------------
    # annulenes: a dropped or repeated ring-closure digit. RDKit accepts
    # them as aromatic and the similarity floor cannot see them.
    ("[10]annulene",     "c1ccccccccc1"),
    ("[10]annulene core","c1ccccc(Nc2ncnc3ccccc23)cccc1"),
]

# Cores from the iminodibenzyl run that must survive both tiers. BRENK
# flags several of them; aniline, aryl iodide and a terminal alkyne all
# appear in marketed drugs, so an alert alone must not disqualify a core.
MUST_SURVIVE = [
    "c1ccc2c(c1)CCc1ccccc1N2",
    "COc1ccc2c(c1)CCc1ccccc1N2",
    "Ic1cccc2c1CCc1ccccc1N2",
    "Nc1cccc2c1Nc1ccccc1CC2",
    "C#Cc1ccc2c(c1)CCc1ccccc1N2",
    "OCCCCc1cccc2c1Nc1ccccc1CC2",
    "Oc1cccc2c1Nc1ccc(Cl)cc1CC2",
    "CCCc1ccc2c(c1)CCc1ccccc1N2",
]

# Salt handling: the parent must key identically however the salt is drawn
SALTS = [
    ("aspirin free acid",  "CC(=O)Oc1ccccc1C(=O)O"),
    ("aspirin sodium",     "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"),
    ("aspirin pamoate-ish","CC(=O)Oc1ccccc1C(=O)O.OC(=O)c1cc2ccccc2c(Cc2c(O)c3ccccc3cc2C(=O)O)c1O"),
]



# Forms a decoder actually emits. implausible() must catch the motif after
# canonicalisation even when the raw string hides it: protonating the
# nitrogen next to an aminal carbon puts it at NX4, where the pattern
# cannot match. v1.3.3 screened the raw string only, so one such core
# passed step 1 and was then refused by step 2.
DECODED_FORMS = [
    ("protonated aminal",
     "CC[NH+]1CCN(C(=O)Nc2ccc3c(c2)Nc2ccccc2CC3)N(C)C1"),
    ("salted aminal",
     "CCN1CCN(C(=O)Nc2ccc3c(c2)Nc2ccccc2CC3)N(C)C1.Cl"),
    ("protonated hemiaminal", "OC[NH+]1c2ccccc2CCc2ccccc21"),
]


# Stereochemistry. The reference library is built from PubChem SMILES,
# which carry stereochemistry, so a decoder that emits none produces a key
# that matches no entry and an exact-key lookup calls the molecule novel
# when only its configuration is unstated. Each entry is
# (smiles, expected number of unassigned centres, expected isomer count).
STEREO = [
    # one unassigned centre -> two isomers, same skeleton block
    ("COc1ccc2c(c1)CC(C(=O)O)c1ccccc1N2C(C)=O", 1, 2),
    ("CC(N)C(=O)O", 1, 2),
    ("CC(O)c1ccccc1", 1, 2),
    # already specified -> nothing to enumerate
    ("C[C@H](N)C(=O)O", 0, 0),
    # no centres at all
    ("c1ccccc1", 0, 0),
    ("Cc1ccccc1O", 0, 0),
]

def main():
    fails = []

    for name, smi, want_soft in MARKETED:
        got_hard = implausible(smi)
        if got_hard:
            fails.append(f"MARKETED {name}: hard-rejected as {got_hard!r}")
        got_soft = liability(smi)
        if got_soft != want_soft:
            fails.append(f"MARKETED {name}: liability {got_soft!r}, expected {want_soft!r}")

    for want, smi in IMPLAUSIBLE_CASES:
        got = implausible(smi)
        if not got:
            fails.append(f"IMPLAUSIBLE not caught ({want}): {smi}")

    for smi in MUST_SURVIVE:
        h, l = implausible(smi), liability(smi)
        if h or l:
            fails.append(f"MUST_SURVIVE rejected: {smi} -> {h or l}")


    for name, smi in DECODED_FORMS:
        p = parent_smiles(smi)
        if p is None:
            fails.append(f"DECODED {name}: parent_smiles returned None")
        elif not (implausible(smi) or implausible(p)):
            fails.append(f"DECODED {name}: not caught on raw or parent: {smi}")

    for smi, n_want, iso_want in STEREO:
        n_got = len(undefined_stereocentres(smi))
        if n_got != n_want:
            fails.append(f"STEREO {smi}: {n_got} unassigned centres, "
                         f"expected {n_want}")
        isos = stereoisomer_keys(smi)
        if len(isos) != iso_want:
            fails.append(f"STEREO {smi}: {len(isos)} isomer keys, "
                         f"expected {iso_want}")
        if isos:
            base = desalted_key(smi)[1]
            # every isomer shares the skeleton block and differs in the
            # stereo block, which is exactly why an exact-key lookup misses
            if any(k.split("-")[0] != base.split("-")[0] for k in isos):
                fails.append(f"STEREO {smi}: isomer skeleton block differs")
            if any(k == base for k in isos):
                fails.append(f"STEREO {smi}: an isomer key equals the flat key")
    keys = {desalted_key(s) for _, s in SALTS}
    if len(keys) != 1:
        fails.append(f"SALTS keyed to {len(keys)} different keys, expected 1")

    # a carbocation must be rejected as decoded, not silently repaired
    if is_reasonable("O=C1C[CH+]C2SCCN12"):
        fails.append("is_reasonable accepted a carbocation")

    n = (len(MARKETED) + len(IMPLAUSIBLE_CASES) + len(MUST_SURVIVE)
         + len(DECODED_FORMS) + len(STEREO) + 2)
    if fails:
        print(f"FAILED {len(fails)} of {n} checks\n")
        for f in fails:
            print("  " + f)
        return 1
    print(f"all {n} checks passed")
    print(f"  {len(MARKETED)} marketed drugs not hard-rejected, soft tier as expected")
    print(f"  {len(IMPLAUSIBLE_CASES)} implausible motifs caught")
    print(f"  {len(MUST_SURVIVE)} alert-carrying but sound cores retained")
    print(f"  {len(DECODED_FORMS)} protonated/salted forms caught after canonicalisation")
    print(f"  {len(STEREO)} structures checked for stereoisomer enumeration")
    print("  salt forms key to one parent; carbocation rejected as decoded")
    return 0


if __name__ == "__main__":
    sys.exit(main())

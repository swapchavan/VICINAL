"""
chem.py -- one definition of "the same molecule", shared by every component.

The reference library is keyed on desalted parent structures, so anything
compared against it must be reduced the same way. Without this, a generated
molecule carrying a counter-ion is keyed as a multi-component structure, finds
no match, and is wrongly reported novel -- a salt of a known drug presented as
new chemical matter.

    parent_smiles("CC(=O)Oc1ccccc1C(=O)O.Cl")  -> "CC(=O)Oc1ccccc1C(=O)O"
    desalted_key(...)                          -> (parent SMILES, InChIKey)
"""

_chooser = None
_remover = None

# Counter-ions that RDKit's default list does not carry and that are LARGER
# than many drugs, so a largest-fragment rule alone would discard the drug and
# keep the counter-ion. Pamoate (embonate) is 29 heavy atoms; aspirin is 13.
EXTRA_SALTS = [
    "OC(=O)c1cc2ccccc2c(Cc2c(O)c3ccccc3cc2C(=O)O)c1O",   # pamoate / embonate
    "OC(=O)c1cc2ccccc2cc1O",                              # xinafoate
    "OS(=O)(=O)c1ccc2cc(ccc2c1)S(=O)(=O)O",               # napadisylate
    "OC(=O)CC(O)(CC(=O)O)C(=O)O",                         # citrate
    "OC(=O)C(O)C(O)C(=O)O",                               # tartrate
    "OC(=O)CCC(=O)O",                                     # succinate
    "OC(=O)c1ccccc1O",                                    # salicylate
    "OS(=O)(=O)c1ccc(C)cc1",                              # tosylate
    "OS(=O)(=O)c1ccccc1",                                 # besylate
    "OC(=O)C=CC(=O)O",                                    # maleate / fumarate
    "OC(=O)c1ccccc1",                                     # benzoate
    "OP(=O)(O)O", "OS(=O)(=O)O", "OC(=O)C(F)(F)F",        # phosphate, sulfate, TFA
]


def _init():
    global _chooser, _remover
    from rdkit import Chem
    from rdkit.Chem.SaltRemover import SaltRemover
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if _chooser is None:
        _chooser = rdMolStandardize.LargestFragmentChooser()
    if _remover is None:
        _remover = SaltRemover()                       # RDKit's default list
        for smi in EXTRA_SALTS:                        # plus the large ones
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                _remover.salts.append(m)


def _largest_fragment(mol):
    """Reduce to the parent structure.

    Named counter-ions are removed first, whatever their size, because a
    largest-fragment rule alone keeps the counter-ion when it is bigger than
    the drug. Anything still multi-component then falls back to the largest
    fragment.
    """
    from rdkit import Chem
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    _init()
    try:
        out = _remover.StripMol(mol, dontRemoveEverything=True)
    except Exception:
        out = mol
    if out is None or out.GetNumAtoms() == 0:
        out = mol
    if len(Chem.GetMolFrags(out)) > 1:
        try:
            out = _chooser.choose(out)
        except Exception:
            return None
    return out if (out is not None and out.GetNumAtoms() > 0) else None


_uncharger = None


def neutralize(mol):
    """Remove formal charges that come from protonation state.

    A generated carboxylate or amide anion is the same chemical matter as its
    neutral form; without this it keys differently and is reported novel even
    when the neutral compound is in the library. Permanent charges, such as a
    quaternary ammonium, are left alone.
    """
    global _uncharger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if mol is None:
        return None
    if _uncharger is None:
        _uncharger = rdMolStandardize.Uncharger()
    try:
        out = _uncharger.uncharge(mol)
    except Exception:
        return mol
    return out if out is not None else mol


def is_reasonable(smiles_or_mol):
    """False for species that are not candidate molecules.

    Apply this to the structure AS DECODED, before neutralisation. A decoded
    carbocation means the model landed off the manifold it was trained on;
    neutralising it would silently substitute a different, plausible-looking
    molecule that the model never proposed. Radicals and carbenes are
    rejected for the same reason.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = (Chem.MolFromSmiles(str(smiles_or_mol).strip())
           if isinstance(smiles_or_mol, str) else smiles_or_mol)
    if mol is None:
        return False
    for a in mol.GetAtoms():
        if a.GetNumRadicalElectrons() > 0:
            return False
        if a.GetSymbol() == "C" and a.GetFormalCharge() != 0:
            return False
    return True


def parent_mol(smiles, do_neutralize=False):
    """SMILES -> RDKit mol of the desalted parent, or None.

    do_neutralize is off by default so that library construction keeps the
    keys of an already-built store valid. Query-side callers turn it on: a
    neutralised query can only match more of the library, never less.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    mol = _largest_fragment(mol)
    return neutralize(mol) if (mol is not None and do_neutralize) else mol


def parent_smiles(smiles, do_neutralize=True):
    """SMILES -> canonical SMILES of the desalted, neutralised parent."""
    from rdkit import Chem
    mol = parent_mol(smiles, do_neutralize)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def desalted_key(smiles, do_neutralize=True):
    """SMILES -> (canonical parent SMILES, InChIKey of that parent).

    Returns (None, None) when the input cannot be parsed. The key describes
    the desalted, neutralised parent, so a salt, a free base and a
    deprotonated form all give the same key.
    """
    from rdkit import Chem
    mol = parent_mol(smiles, do_neutralize)
    if mol is None:
        return None, None
    try:
        return (Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True),
                Chem.MolToInchiKey(mol))
    except Exception:
        return None, None


def had_salt(smiles):
    """True when the input carried more than one fragment."""
    return bool(smiles) and "." in str(smiles)


# --------------------------------------------------------------------------
# Hard implausibility
# --------------------------------------------------------------------------
# A deliberately SHORT list. These are motifs a generative decoder invents
# that essentially never appear in a drug, and which similarity, QED and a
# substructure constraint all fail to catch. Everything more debatable is
# left to the alert annotation, because alerts are target-class dependent:
# BRENK flags "betalactam", and artemisinin contains a cyclic peroxide.
IMPLAUSIBLE = [
    # --- original three -----------------------------------------------
    ("N-halogen",              "[NX3][F,Cl,Br,I]"),
    ("acyclic peroxide",       "[OX2;!R][OX2;!R]"),
    ("phosphorus on nitrogen", "[NX3][PX3]"),

    # --- added in 1.3.3, from motifs observed leaving a real agent run -
    # diazonium: explosive, and not isolable as a formulated solid
    ("diazonium",              "[N+]#[N]"),
    # P-H phosphine: pyrophoric, air-oxidised in minutes.  PX4 phosphonates
    # and phosphates (fosfomycin, alendronate) are NOT matched.
    ("phosphine P-H",          "[PX3;H1,H2,H3]"),
    # N-CH2-OH hemiaminal: dissociates to the amine + formaldehyde.  The
    # CH2 must carry both N and OH, so serine and the aminoglycosides are
    # not matched.
    ("N-hemiaminal",           "[NX3][CX4;H2][OX2H1]"),
    # N-CH(R)-N aminal: hydrolytically labile.  Methenamine is a marketed
    # drug and IS rejected here -- it is a formaldehyde prodrug, which is
    # the instability, not an exception to it.
    ("N,N-aminal",             "[NX3][CX4;H1,H2][NX3]"),
    # sulfenamide: S(II) on N.  Sulfonamides and sulfinamides are SX4/SX3
    # and are not matched; aromatic ring N in thiadiazoles is NX2.
    ("sulfenamide N-S",        "[NX3][SX2;H0,H1]"),
    # N-OH: the acyl guard keeps the hydroxamic acids (vorinostat) and
    # N-hydroxyureas (hydroxyurea) that are marketed drugs.
    ("N-hydroxylamine",        "[NX3;!$(N[C,S]=[O,S])][OX2H1]"),
    # three-membered ring fused to an aromatic ring: arene oxide or
    # benz-aziridine, a reactive-metabolite motif.  Scoped to aromatic
    # carbon so the isolated epoxide of eplerenone survives.
    ("arene-fused 3-ring",     "[c;r3]"),
    # carbamic acid: decarboxylates to the amine
    ("carbamic acid",          "[NX3]C(=O)[OX2H1]"),
    # acyl halide / sulfonyl halide: hydrolysed on contact with water
    ("acyl halide",            "[CX3](=[OX1])[F,Cl,Br,I]"),
    ("sulfonyl halide",        "[SX4](=[OX1])(=[OX1])[F,Cl,Br,I]"),
    # N-nitrosamine: the genotoxic impurity class behind the sartan and
    # ranitidine recalls. Nothing in the published alert sets flagged it
    # in the run that prompted this, so it is caught here explicitly.
    ("N-nitrosamine",          "[NX3][NX2]=[OX1]"),
    # C-nitroso bearing an alpha hydrogen tautomerises to the oxime, so
    # the structure as drawn is not the species that would be isolated.
    # C-nitroso without an alpha H (nitrosobenzene) is left alone.
    ("C-nitroso with alpha-H", "[CX4;H1,H2][NX2]=[OX1]"),
    # Free iminium: not isolable without a counter-ion and a
    # non-nucleophilic medium. The guard excludes amidinium and
    # guanidinium, which are delocalised and are real (metformin).
    ("iminium",                "[CX3;!$(C[NX3])]=[NX3+,NX4+]"),
    # N=O on a positively charged nitrogen with no O- on the same atom:
    # a charge-unbalanced N-oxide, which is what a decoder produces when
    # it drops the [O-]. Nitro and nitrate esters carry the O- and are
    # not matched; correctly written N-oxides are not matched either.
    ("N-oxide missing O-",     "[NX3,NX4;+1;!$([N+][O-])]=[OX1]"),
]

# A second, softer tier: motifs that are perfectly real -- each one appears
# in a marketed drug -- but that are rarely what a medicinal chemist wants
# handed to them unflagged from a generative run.  These are NOT rejected
# by implausible(); the agent rejects them for core selection unless
# --keep-liabilities is passed, and they are always reported.
LIABILITY = [
    # captopril, tiopronin and penicillamine are marketed free thiols, so
    # this is a liability and not an implausibility
    ("free thiol",             "[SX2H1]"),
    # hydralazine, phenelzine and carbidopa are marketed hydrazines; the
    # acyl guard additionally spares the acylhydrazides (isoniazid)
    ("hydrazine",              "[NX3;!$(N[C,S]=[O,S])][NX3;!$(N[C,S]=[O,S])]"),
    # metronidazole and nitrofurantoin carry aromatic nitro groups
    ("aromatic nitro",         "[c][NX3+](=[OX1])[OX1-]"),
    ("azide",                  "[NX2]=[NX2+]=[NX1-]"),
    ("isocyanate",             "[NX2]=[CX2]=[OX1]"),
    # chlorambucil, melphalan and cyclophosphamide are marketed nitrogen
    # mustards, so this is a liability rather than an impossibility
    ("2-haloethylamine",       "[NX3,NX4][CX4][CX4][Cl,Br,I]"),
    # thiotepa and the mitomycins are marketed aziridines
    ("aziridine",              "[NX3;r3]"),
]

_impl = None


def implausible(smiles_or_mol):
    """Name of the first hard-implausible motif found, or "" if none.

    Scoped narrowly on purpose: a cyclic peroxide (artemisinin) and an
    acylhydrazide (isoniazid) are real drugs and are NOT rejected here.
    """
    global _impl
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if _impl is None:
        _impl = [(n, Chem.MolFromSmarts(p)) for n, p in IMPLAUSIBLE]
    mol = (Chem.MolFromSmiles(str(smiles_or_mol).strip())
           if isinstance(smiles_or_mol, str) else smiles_or_mol)
    if mol is None:
        return ""
    for name, patt in _impl:
        if patt is not None and mol.HasSubstructMatch(patt):
            return name
    # Ring size is not a substructure and needs its own check. A decoder
    # that drops or repeats a ring-closure digit produces an annulene:
    # RDKit perceives [10]annulene as aromatic and it parses cleanly, but
    # it is not a planar aromatic system and not a ring anyone makes. The
    # similarity floor gives no protection either, because a radius-2
    # Morgan fingerprint scores the [10] analogue of a benzene-containing
    # query at Tanimoto 1.000: every environment within two bonds is
    # unchanged. The threshold is 7 rather than 6 so that the tropolone of
    # colchicine and the seven-membered ring of azulene survive.
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) > 7 and all(mol.GetAtomWithIdx(i).GetIsAromatic()
                                 for i in ring):
            return f"aromatic ring of {len(ring)} atoms"
    return ""


_liab = None


def liability(smiles_or_mol):
    """Name of the first soft-liability motif found, or "" if none.

    Separate from implausible() on purpose.  Every motif listed in
    LIABILITY appears in at least one marketed drug, so rejecting them
    outright would be wrong; but a generative run that hands over a free
    thiol or a hydrazine without saying so is also wrong.
    """
    global _liab
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if _liab is None:
        _liab = [(n, Chem.MolFromSmarts(p)) for n, p in LIABILITY]
    mol = (Chem.MolFromSmiles(str(smiles_or_mol).strip())
           if isinstance(smiles_or_mol, str) else smiles_or_mol)
    if mol is None:
        return ""
    for name, patt in _liab:
        if patt is not None and mol.HasSubstructMatch(patt):
            return name
    # Net formal charge is not a substructure and needs its own check. A
    # decoder emits a cation with no counter-ion, which is not a species
    # that can be weighed out; but thiamine, glycopyrronium and the other
    # quaternary ammonium drugs are marketed as exactly such cations once
    # desalted, so this is reported rather than rejected.
    charge = Chem.GetFormalCharge(mol)
    if charge != 0:
        return f"net charge {charge:+d}, no counter-ion"
    return ""


# --------------------------------------------------------------------------
# Stereochemistry and novelty
# --------------------------------------------------------------------------
def undefined_stereocentres(smiles_or_mol):
    """Indices of tetrahedral centres with no assigned configuration."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = (Chem.MolFromSmiles(str(smiles_or_mol).strip())
           if isinstance(smiles_or_mol, str) else smiles_or_mol)
    if mol is None:
        return []
    try:
        found = Chem.FindMolChiralCenters(mol, includeUnassigned=True,
                                          useLegacyImplementation=False)
    except Exception:
        return []
    return [i for i, tag in found if tag == "?"]


def stereoisomer_keys(smiles, cap=16):
    """InChIKeys of the stereoisomers of an under-specified structure.

    A standard InChIKey puts the skeleton in the first block and the
    stereochemistry in the second, so the flat form and each stereoisomer
    of one molecule carry the same first block and different second
    blocks:

        COc1ccc2c(c1)CC(C(=O)O)c1ccccc1N2C(C)=O
          flat  QWLCJEYTBGNVPC-UHFFFAOYSA-N
          (S)   QWLCJEYTBGNVPC-HNNXBMFYSA-N
          (R)   QWLCJEYTBGNVPC-OAHLLOKOSA-N

    The reference library is built from PubChem SMILES, which do carry
    stereochemistry. A decoder that emits no stereochemistry therefore
    produces a key that matches neither enantiomer, and an exact-key
    lookup calls the molecule novel when only its configuration is
    unstated. Enumerating the unassigned centres and checking those keys
    as well distinguishes "this skeleton is new" from "this skeleton is
    known and we did not specify which enantiomer".

    Returns [] when the structure is fully specified or has no centres,
    and [] rather than a partial list when the count exceeds `cap`, so
    the cost stays bounded.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    try:
        from rdkit.Chem.rdEnumerateStereoisomers import (
            EnumerateStereoisomers, StereoEnumerationOptions)
    except ImportError:
        from rdkit.Chem.EnumerateStereoisomers import (
            EnumerateStereoisomers, StereoEnumerationOptions)
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return []
    n = len(undefined_stereocentres(mol))
    if n == 0 or 2 ** n > cap:
        return []
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True,
                                    maxIsomers=cap)
    out = []
    for iso in EnumerateStereoisomers(mol, options=opts):
        _, k = desalted_key(Chem.MolToSmiles(iso))
        if k:
            out.append(k)
    return out


def classify_novelty(store, smiles, key, hit, check_stereo=True):
    """("KNOWN"|"KNOWN_STEREOISOMER"|"NOVEL", cid) for one structure.

    `hit` is the store position of the exact key, or <0 if absent.
    """
    if hit is not None and hit >= 0:
        return "KNOWN", int(store.cids[hit])
    if check_stereo:
        alts = stereoisomer_keys(smiles)
        if alts:
            for k, h in zip(alts, list(store.positions(alts))):
                if h >= 0:
                    return "KNOWN_STEREOISOMER", int(store.cids[h])
    return "NOVEL", ""


# --------------------------------------------------------------------------
# Structural alerts
# --------------------------------------------------------------------------
_catalog = None


def alert_for(smiles_or_mol):
    """First structural-alert description matching, or "" if none.

    Uses RDKit's BRENK, PAINS and NIH catalogues. These are ANNOTATED, never
    enforced, because an alert is not a verdict: BRENK flags "betalactam",
    so filtering on alerts would discard every penicillin analogue in a
    beta-lactam campaign. The chemist decides what counts as a liability in
    their series; the software only reports what it sees.
    """
    global _catalog
    from rdkit import Chem, RDLogger
    from rdkit.Chem import FilterCatalog
    RDLogger.DisableLog("rdApp.*")
    if _catalog is None:
        p = FilterCatalog.FilterCatalogParams()
        for c in ("BRENK", "PAINS", "NIH"):
            p.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, c))
        _catalog = FilterCatalog.FilterCatalog(p)
    mol = (Chem.MolFromSmiles(str(smiles_or_mol).strip())
           if isinstance(smiles_or_mol, str) else smiles_or_mol)
    if mol is None:
        return ""
    try:
        e = _catalog.GetFirstMatch(mol)
    except Exception:
        return ""
    return e.GetDescription() if e is not None else ""

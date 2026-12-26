# VICINAL

**VIC**inity-**I**ndexed **N**eural **A**nalogue **L**atent-space — scaffold-directed
ligand-based design with exact novelty assessment against 113,572,202 unique
PubChem structures. No approximate-nearest-neighbour library; the novelty test
is exact, not probabilistic.

## Why it is built this way

Three questions need three different tools.

**"Does this molecule already exist?"** is exact structural identity. Answered by
a sorted array of 64-bit InChIKey hashes in microseconds.

**"What is near this scaffold?"** needs a measure cheap enough to run over the
whole library. Morgan fingerprints: about an hour to build, seconds to query.

**"Which neighbour is most similar?"** is where a learned descriptor earns its
cost. Encoding the whole collection with CDDD is not practical; encoding only
the ~20,000 structures a neighbourhood contains is, and the result is cached
permanently against the store build it belongs to.

The trade-off is explicit: CDDD only ranks what the fingerprint layer
nominated, so a scaffold hop below the Tanimoto cutoff is never retrieved.

## Install

```bash
conda env create -f environment.yml
conda activate vicinal
python lbdd.py doctor      # what is installed, what each gap blocks
python lbdd.py demo        # 1-minute self-test on synthetic data
```

`doctor` and `demo` need no data and no CDDD. Run both before anything else.

CDDD is not on conda-forge; install the implementation you use and uncomment it
in `environment.yml`. The module needs a `CDDDModel` exposing `seq_to_emb()`
and a decoder (`emb_to_seq()`).

Then check the chemistry rules, which needs no data and takes a second:

```bash
python lbdd.py selftest
```

## Getting the data

The deposit contains the software, not a copy of PubChem. Build the input from
the public distribution:

```bash
# 1. download once (~1.4 GB compressed)
curl -O https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz

# 2. desalt, canonicalise, compute InChIKeys, write the parquet (~3 h, 8 cores)
python prepare_data.py CID-SMILES.gz pubchem.parquet --workers 8

```

`prepare_data.py` keeps the largest organic fragment of each record and
computes the InChIKey from **that** structure, so salt forms collapse onto
their parent and are not later reported as novel.

### Trying it without the full build

`example.parquet`, if included with this deposit, is a small subset that
exercises the real pipeline in minutes rather than hours:

```bash
python lbdd.py build example.parquet example_store
python lbdd.py verify example_store
python lbdd.py fingerprint example_store --bits 1024
python lbdd.py screen example_store your_molecules.smi
```

To make such a subset from your own build: `python lbdd.py sample store out.parquet --n 100000`

## Input

A parquet file with three columns:

| column | contents |
|---|---|
| `cid` | compound identifier |
| `desalted_smiles` | structure, salts stripped |
| `inchikey` | key **computed from the desalted structure** |

Keys must be computed from the desalted structure. If they came from the
original salted compounds, rebuild with `prepare_data.py`; otherwise a
generated free base of a known hydrochloride is reported novel.

## Build

```bash
python lbdd.py build pubchem.parquet store      # ~5 min, 6 GB
python lbdd.py verify store                     # must report ~100%
python lbdd.py fingerprint store --bits 1024 --workers -1   # ~1 h, 12 GB
```

`verify` is not optional. It recomputes each key from its stored structure and
checks they agree. Below 99%, stop: every novelty call would be wrong.

## Use

```bash
# novelty screening -- works after `build`, needs nothing else
python lbdd.py screen store generated.smi --analogues --output screened.csv

# known compounds near a scaffold
python lbdd.py search store --smiles "<scaffold>" --candidates 20000 \
    --min-tanimoto 0.2 --n 100 --output hits.csv

# pre-encode a series overnight; queries then return in seconds
python lbdd.py warm store --scaffolds series.smi --candidates 20000
python lbdd.py cache store

# step 1: find novel cores
python lbdd.py generate store --smiles "<scaffold>" --n 2000 \
    --require-smarts "<core SMARTS>" --min-tanimoto-to-scaffold 0.3 \
    --output cores.csv

# step 2: enumerate R groups on those cores, screened for novelty
python lbdd.py decorate store --seeds cores.csv --n-per-seed 100 \
    --novel-only --output decorated.csv

# same, but you state a target and it tunes itself
python lbdd.py agent store --smiles "<scaffold>" --target 200 \
    --output novel.csv --trace agent_log.json
```

`lbdd <subcommand> --help` lists that tool's own options. Each subcommand is
also a standalone script if you prefer to call it directly.


## Files

| file | role |
|---|---|
| `lbdd.py` | entry point for everything below |
| `prepare_data.py` | PubChem CID-SMILES.gz to the input parquet |
| `pubchem_pq.py` | parquet to store; exact novelty lookup |
| `screen.py` | key/structure verification; batch novelty screening |
| `morgan_index.py` | fingerprint index and Tanimoto search |
| `local_cddd.py` | neighbourhood retrieval, cached CDDD, exact ranking |
| `generate.py` | latent-space sampling and decoding |
| `generator_agent.py` | adaptive generation to a target count |
| `decorate.py` | R-group enumeration on discovered cores |
| `chem.py` | one definition of the same molecule; both plausibility tiers |
| `test_chem.py` | regression panel for the rules in `chem.py` |

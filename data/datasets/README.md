---
license: cc-by-4.0
language:
- en
tags:
- chemistry
- drug-discovery
- blind-challenge
- free-energy
- computational-chemistry
pretty_name: Alchemistry 2027 Antiviral Blind Challenge — Test Set
size_categories:
- n<1K
task_categories:
- tabular-regression
annotations_creators:
- expert-generated
source_datasets:
- original
configs:
- config_name: default
  data_files:
  - split: test
    path: alchemistry-2027-challenge_TEST_BLINDED.csv
---

# Alchemistry 2027 Antiviral Blind Challenge — Test Set

The blinded test set for the **Alchemistry 2027 Antiviral Blind Challenge**:
predicting binding free energies for 54 compounds against the **dengue virus
serotype 2 NS2B-NS3 protease**.

The compounds come from the ASAP Discovery Consortium's open pan-flavivirus
antiviral programme and were explored during hit-to-lead and lead optimisation.
They are a congeneric series sharing a common scaffold. Every measurement was 
made in-house under a single fluorogenic FRET protocol, so the values are 
internally consistent rather than aggregated from the literature.

**Produced by:** The Free Energy Workshop committee in collaboration with the ASAP Discovery Consortium, OpenADMET and OpenBind.

## Contents

| File | Description |
|---|---|
| `alchemistry-2027-challenge_TEST_BLINDED.csv` | The 54 test compounds — identifier and CXSMILES only |
| `alchemistry-2027-challenge_reference_complex.pdb` | One protein–ligand crystal structure, as a modelling template |

Experimental potencies are withheld until submissions close. There is no
training set: this is a fully prospective challenge.

## The test set

```csv
Molecule_Name,CXSMILES (CDD Compatible)
A_001,...
A_002,...
```

Both column names match the submission format exactly, so you can load this
file, add your two prediction columns and submit it without renaming anything.


## The reference structure

`alchemistry-2027-challenge_reference_complex.pdb` is a crystal structure of
the NS2B-NS3 protease with one of the series bound (ligand residue `LIG`),
provided so you have an experimentally determined binding mode to build on
rather than having to dock blind.

**The bound ligand is one of the 54 test compounds** and can be identified by
matching its chemistry against the CSV. This is stated explicitly so nobody
mistakes it for an advantage they alone have found. Its potency is not
disclosed, and it is scored exactly like every other compound.

## Submitting

Predictions go to the challenge Space, which generates the schema and a worked
example directly from its own configuration:

**Challenge Space:** https://huggingface.co/spaces/openadmet/alchemistry-2027-challenge

One row per compound: a binding free energy and an uncertainty estimate, both
**in kcal/mol**. Relative (edge-based) methods additionally submit their
perturbation network; machine-learning submissions are ranked on their own
leaderboard.

## Loading

```python
from datasets import load_dataset

ds = load_dataset("openadmet/alchemistry-2027-antiviral-blind-challenge")
test = ds["test"]
```

```python
import pandas as pd

test = pd.read_csv(
    "hf://datasets/openadmet/alchemistry-2027-antiviral-blind-challenge/"
    "alchemistry-2027-challenge_TEST_BLINDED.csv"
)
```

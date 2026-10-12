# Minimize examples and validation

Replace placeholder paths, residue indices, and metal-site declarations before
running these configurations. Submit from the directory containing those inputs;
relative paths use the submission working directory. Use a fresh run directory.

- The five mode files demonstrate the same default 5 Å pocket and 5 Å pocket-based
  shell, with explicit restraint strengths and convergence settings.
- `component_overrides.yaml` illustrates a restrained organic cofactor and mobile
  retained water. Indices refer to the original input identity manifest.
- `prepared_metal.yaml` requires independently validated nonperiodic Amber
  parameters and the checksum-bound atom mapping described in the main README.
- `pipeline_scatter.yaml` scatters one pose per job, collects diagnostics, and
  filters quality flags. It does not rank ligands by total molecular energy.

```bash
caddforge run md minimize --config examples/minimize/pocket_restrained.yaml
caddforge pipeline run examples/minimize/pipeline_scatter.yaml
```

The generated scientific panel in `tests/test_minimize_scientific_panel.py`
contains a protonated peptide and ethanol with a deliberate mild contact, then
adds retained water, a methanol cofactor, or a declared nonbonded sodium site.
All five modes are exercised on each starting system. A separate supplied bonded
sodium model checks preservation of protein–environment bonds through export.
These are software/scientific-contract fixtures, not calibrated metal chemistry
or evidence of improved binding affinity.

Checks cover exact fixed-atom coordinates, unchanged physical-system masses,
ligand chemistry, separate physical/restraint energies, independent convergence
evidence, quality flags, and checksums of reissued protein-state/link records.
Analytic and boundary fixtures additionally cover constrained forces, disulfides,
caps, pathological contacts, finite iteration budgets, and strict-mode failures.
The optional GPU test compares energies and forces at identical coordinates with
numerical tolerances and skips when no usable GPU platform exists.

Initial release validation used Python 3.13, OpenMM 8.2.0, AmberTools 24.8,
ParmEd 4.3.1, RDKit 2024.09.2, NumPy 2.4.3, and SciPy 1.17.1. Activate the scientific
environment so AmberTools binaries are on `PATH` when running the entire suite.

```bash
python -m pytest -q tests/test_minimize_*.py
python -m pytest -q tests -m 'not slow'
```

Local execution, gzip input staging, simulated single-node/multi-node Slurm
runtime contexts, scratch copyback, canonical result loading, CLI discovery,
and scatter provenance are covered. Validation ran on CPU; no usable GPU was
available. Slurm runtime contracts were tested locally without submitting to a
scheduler. The existing GUI HTTP-client tests required execution outside the
restricted sandbox and passed there, including after their stall was reproduced
on the baseline commit.

This fixture retains five columns of rows 1 and 180 (ligand_idx) from
[the authors’ PIM1 results](https://github.com/molML/STRIPES/blob/8830cb6696b524d371da555c629a1a2dca5478d6/MD/PIM1/results_sim.csv).
The [upstream MIT notice](../../../src/cadd_md/stripes/vendor/LICENSE) applies.
To verify all 316 rows, set STRIPES_PIM1_CSV to the original CSV path and run
`python -m pytest tests/test_stripes_similarity.py -k full_pim1`.
The test checks the source SHA-256 before scoring.

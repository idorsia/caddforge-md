# Structure repair examples

### Terminal chemistry

`termini_policy` controls terminal chemistry separately from side-chain protonation:

| Policy | Behavior |
| --- | --- |
| `charged` (default) | Prepare free N-termini as positively charged and free C-termini as negatively charged, independently of pH. Repair missing terminal OXT when the backbone permits reconstruction. |
| `preserve` | Preserve the input terminal state and validate against the supplied force fields. Ambiguous or incomplete terminal groups fail with a residue-specific explanation. |
| `cap` | Add ACE/NME caps to eligible neutral or incomplete termini. Already charged or capped termini remain unchanged. |

A protonated, uncapped C-terminus (`–COOH`) is neutral. A deprotonated C-terminus
(`–COO⁻`) is charged. A neutral NME cap (`–CONHCH₃`) is chemically different from
an uncapped neutral acid. Capping can affect both N- and C-termini.

Terminal policy takes precedence over `protonation_policy` **only at terminal
groups**. Thus the default `charged` policy can remove HXT even when
`protonation_policy: preserve`; unrelated residue substitutions remain forbidden.
Missing terminal hydrogens can make preservation ambiguous (for example, only
one H on an ordinary free N-terminus). Prepare the intended terminal state
explicitly rather than relying on pH to select it in preserve mode. Hydrogen
repair still fills unrelated missing hydrogens.

Stock OpenMM `amber14-all.xml` supports standard charged termini and ACE/NME caps,
but does not include a neutral uncapped `–COOH` template. To preserve that form,
supply a compatible force field or additional, scientifically validated templates:

```yaml
input_pdb: data/protein_with_explicit_terminal_states.pdb
forcefields:
  - amber14-all.xml
  - /absolute/path/to/your_validated_terminal_templates.xml
protonation_policy: preserve
termini_policy: preserve
```

The extra XML above is user-supplied, not bundled with CADDForge. Force-field
compatibility is checked; preserve mode never silently converts an unsupported
neutral terminus. Setting `validate_openmm_system: never` does not disable
protein/cap template matching or terminal-state validation. This feature concerns
terminal states of recognized protein residues, not arbitrary modified residues.

For standard charged preparation, set `termini_policy: charged`. For explicitly
requested caps, set `termini_policy: cap`; side-chain preservation can stay enabled.
Approximate reconstructed atoms and caps should be minimized before production MD.

**Migration:** `cap_neutral_termini: true` is a deprecated alias for
`termini_policy: cap`. Combining it with an explicit different policy fails.
`false` does not override the new policy. `fix_nonstandard_residues` now controls
modified-residue normalization only; setting it to `never` does not disable
terminal treatment. Users who previously relied on `protonation_policy: preserve`
to reject terminal conversions must now also set `termini_policy: preserve`.

The report at `paths.normalization` records requested/effective policy, original
terminal evidence, normalization edits or added caps, final decisions, and
validation status under `normalization.terminal_treatment`. It is retained on
failure. Successful results also expose `repair_metadata.terminal_treatment`.

### Pipeline example

```yaml
version: 1
name: prepare-protein
stages:
  - id: repair
    tool: md/fix-structure
    config:
      input_pdb: data/protein.pdb
      forcefields: [amber14-all.xml, amber14/tip3p.xml]
      protonation_policy: preserve
      termini_policy: charged
    outputs:
      protein: output_pdb
  - id: cleanup
    tool: md/minimize
    inputs:
      protein: repair.protein
    config:
      ligand_path: data/ligand.sdf
      mode: ligand_only
```

The input must be a protein-only receptor for this example; ligand chemistry is
supplied separately to `minimize`. The repair tool's existing input port
`structure` and output port `repaired_structure` are unchanged. The explicit
`protein: output_pdb` output alias above binds the same PDB for the next stage.

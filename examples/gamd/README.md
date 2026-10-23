# Gaussian accelerated molecular dynamics

`md/gamd` prepares solvated proteins and ordinary noncovalent protein–ligand
complexes, runs independent GaMD replicas, and analyzes production samples.
This source feature targets MD **0.14.0** with core **0.23.0**. Neither version
has been tagged or published by this change. Install matching development
wheels together; the released bundle retains its released component pins.

## Installation and inputs

Install `caddforge-md[gamd]` from the matching source/wheel and provide AmberTools
(`tleap`, and for ligands `antechamber`, `parmchk2`, `sqm`) on the worker PATH.
OpenMM 8.2–8.x, ParmEd, RDKit, MDTraj, NumPy, SciPy and Matplotlib are used.
CUDA requires a compatible OpenMM installation and driver. `platform: CUDA`
fails if unavailable; `auto` chooses CUDA when present and otherwise CPU.
CPU thread count follows the allocated runtime context. All scientific programs
run in workers, including Slurm preparation.

Supply a protein PDB or a complex PDB plus an authoritative, single-molecule
ligand SDF. Resolve protonation, termini, disulfides, missing heavy atoms and
alternate conformations first. Existing `fix-structure` outputs and paired
`protein_states_path` / `protein_links_path` records are supported. The ligand
SDF supplies bond orders, stereochemistry and formal charges; atom mapping must
be unambiguous. Preparation preserves supplied coordinates up to the documented
solvation translation. Added hydrogens, solvent, ions and virtual sites are
recorded in `atom_mapping.json`.

The automatic model is Amber ff19SB (including CMAP), GAFF2/AM1-BCC, four-site
OPC, neutralization and configurable NaCl. Metal sites, covalent ligands,
cofactors, membranes, arbitrary force fields, HMR and timesteps above 2 fs are
outside this first version. Unsupported components fail explicitly.

Prepared Amber input requires all three of `amber_topology_path`,
`amber_coordinates_path` and `amber_mapping_path`, alongside the original
PDB/SDF inputs. The supported mapping is the `atom_mapping.json` produced by
this tool, tied to the exact source/topology/coordinate checksums and declared
model. Atom correspondence, ligand connectivity, charge, force forms, hydrogen
masses, OPC charges, rigid geometry, virtual-site weights and Lennard-Jones
parameters are rechecked. An imported model declaration still requires the
scientist to know how those parameters were generated.

## Running replicas

```bash
caddforge show-config md gamd
caddforge run md gamd --config examples/gamd/protein.yaml
caddforge run md gamd --config examples/gamd/complex.yaml --backend slurm
caddforge status JOB_ID
caddforge logs JOB_ID
```

`show-config` includes every user option, including backend/job settings, phase
durations, synchronization controls and all nested analysis fields. Its editable
RMSD/profile entries expose the list-item options; customize selections and bin
edges, or set `analysis.cvs: []` and `analysis.profiles: []` for boost diagnostics
only. The model defaults for both lists remain empty.

```python
from cadd_md.gamd import GaMDConfig, GaMDWorkflow
from caddforge.core.execution import load_result_for_job

config = GaMDConfig(
    complex_pdb_path="complex.pdb", ligand_path="ligand.sdf",
    production_ns=200, repeats=3, seed=42, platform="CUDA",
)
job = GaMDWorkflow(config).submit()
result = load_result_for_job(job)
```

`production_ns` is required and is the production duration **per replica**.
`repeats` defaults to one. A master seed is persisted before submission, with
distinct labelled nonzero streams for velocities, thermostats, barostat and
analysis. The pilot prepares the chemical model once, including GAFF2/AM1-BCC
charges, solvation and ion placement. Replicas stage the pilot's checksum-verified
`prepared.prmtop`, `prepared.inpcrd` and `atom_mapping.json` through the validated
Amber import route. They use identical parameters and the pristine pre-dynamics
coordinates; charge fitting is not repeated. Each replica independently
minimizes, heats, equilibrates and calibrates its boost. Equilibrated pilot
coordinates, velocities and boost statistics are never reused as starting states.

Local execution runs children serially. The core submission API's
`local_async=True` detaches one coordinator that completes the whole graph.
Slurm submits the conventional pilot, all replicas and a terminal analysis job
immediately, with native `afterok`/`afterany` dependencies. Replicas can run
concurrently after the pilot. Scheduler options stay in core. The reducer uses
the same resource options as the other nodes; account for that allocation.
Status queries only inspect execution evidence and do not trigger analysis.
The Python core API `cancel_task_graph(job, config)` cancels persisted child and
coordinator/reducer handles. Pipeline scatter remains a separate core feature;
each scattered GaMD job owns its requested replicas.

Monitor all stages with `caddforge logs <parent-job-id> -f`. Core combines the
parent and child stdout/stderr without an additional Slurm allocation. UTC log
timestamps, quiet-stage heartbeats and phase progress/ETA use the configured
`log_sync_interval_seconds` (30 seconds by default). ETAs cover the current phase
only, excluding queue time; the pilot estimate targets its maximum duration and
may finish earlier on convergence. Minimization has no reliable ETA.

## Protocol and scientific controls

| Setting | Default |
| --- | --- |
| Temperature / pilot pressure | 310 K / 1 bar |
| Timestep / friction | 2 fs / 1 ps⁻¹ |
| PME cutoff / LJ switch / tolerance | 1.2 nm / 1.0 nm / 0.0005 |
| Solvent padding / NaCl | 1.5 nm / 0.15 M |
| Heating / restraint release / NVT relaxation | 0.1 / 0.3 / 1 ns |
| Conventional preparation / statistics | 0.5 / 5 ns |
| Boost preparation / adaptation | 0.5 / 5 ns |
| Fixed-bias relaxation | 0.5 ns |
| Averaging / reporting / checkpoints | 100 / 5 / 100 ps |
| Boost type / sigma targets | `lower-dual` / 6 kcal mol⁻¹ for each boost |

Pilot and replica minimization/heating use temporary solute heavy-atom
restraints with minimum-image distances, so wrapping a molecule into another
periodic image does not change its restraint energy or forces. Restraints are
released before the NPT pilot and each replica's unrestrained NVT relaxation.

The unrestrained conventional NPT pilot starts with 2 ns and extends in 1 ns
increments up to 10 ns. Screening requires the last three 0.5 ns mean volumes
to span no more than 1% of their mean. The mean volume over the last 1 ns
defines a common orthogonal box. These criteria screen volume stability;
they do not demonstrate conformational equilibration. Replica solvent molecule
centres are scaled to this box; the protein–ligand assembly is translated
intact and independently relaxed. Every GaMD stage then uses fixed-volume NVT,
with no barostat or production restraints.

Public boost choices are `lower-total`, `lower-dihedral` and `lower-dual`.
Dual boosting applies a torsion boost to periodic torsions **and CMAP**, then a
total boost to physical energy plus the torsion boost. Forces include the
dependent chain rule. After adaptation the parameters are frozen; fixed-bias
relaxation is discarded. All recorded biases are recomputed at the exact saved
coordinates from immutable parameters, in kJ/mol. Runtime guards reject invalid
calibration, nonfinite states, negative force scaling at any integration step,
unsafe boxes and protein contacts with periodic images within the cutoff.
Do not reinterpret a failed monotonicity check as a usable trajectory: improve
calibration or lower the boost strength in a **new** run.

Recent calibration-window drift is reported as a screening flag.
`strict_quality: true` makes such flags fatal. Defaults are starting values;
increase statistics and equilibration when the target system requires it.
The volume and drift criteria are explicit heuristics, not universal convergence
tests. GaMD time does not directly yield unbiased kinetics or binding affinity.

## Outputs, restart and provenance

The parent canonical `results/result_record.json` points to
`results/gamd/replicas_manifest.csv` and analysis artifacts. Each pilot/replica
has its own registered child job, logs and preparation evidence. Replica
`results/gamd/simulation/` contains `trajectory.xtc`, `topology.pdb`, `bias.csv`,
`boost_parameters.json`, `production_system.xml`, `simulation.json`, native
checkpoints and atomic commit journals.

`coordinate_storage: trajectory` is the default for **new jobs**. During production
and after a scientific failure, committed NPY chunks remain the full-precision recovery
source. After a replica completes production, the worker verifies every archived frame
against those chunks: atom inventory/order, frame count, step/time, box, bounded
format rounding, and exact bias rows. Version-2 `simulation.json` and `committed.json`
declare the authoritative trajectory, checksums, precision and frame/bias offsets.
Only after the archive and manifests are verified on persistent storage are superseded
NPY files retired in scratch and on the share. Cleanup retries separately and cannot
invalidate stored science. `artifact_retirement.json` records pending cleanup. Exports
exclude authorized superseded NPY files even if physical deletion is delayed.

Analysis and combined-trajectory export stream through the same bounded reader.
XTC uses 0.001 nm coordinate precision; DCD stores float32 Angstrom coordinates.
Coordinate rounding may slightly change CVs, bins and derived profiles; original bias
energies and reweighting inputs remain exact. Set `coordinate_storage: full_precision`
to retain float64 NPY analysis coordinates. Legacy jobs without a pinned storage policy
retain full precision on resume; changing a new job's pinned policy/format on resume
is rejected. There is no migration of existing completed runs. Completed archived
replicas can recover interrupted framework finalization without NPY files or reintegration.

Peak storage during production still includes NPY chunks and the trajectory assembled
at completion. Once verified publication finishes, the entire redundant NPY allocation
is removed: an 11 GB NPY collection releases approximately 11 GB. Per-replica and combined
trajectories, native checkpoints and small exact bias CSVs remain.

Only the **three most recent native checkpoints per pilot or replica** are
retained, ordered by simulation advancement. Replica checkpoints follow
`checkpoint_interval_ps` (and phase boundaries); pilot checkpoints are written
every 0.5 ns. Trajectories and exact bias chunks are retained in full. NPY
retention follows the coordinate storage policy above. The commit journal records the retained checkpoints and drops expired
checkpoint hashes without dropping scientific data hashes. On Slurm, cleanup
in scratch and persistent storage follows verified publication of the replacement
journal and its dependencies. During a storage outage, additional checkpoints
are kept for recovery and pruned after synchronization succeeds. Commit publication
cannot be starved by continuously arriving checkpoint updates: one pending journal
is published before its coalesced latest successor. Deletion errors are retried
even while dynamics is quiet, with bounded final retries. Cleanup-only failures
leave scientific success intact and are recorded in `extra.checkpoint_retention`,
the parent warning summary and `caddforge logs`. Missing required scientific files
still fail persistence and retain recovery evidence. Older runs are migrated after
successful resume validation; completed child jobs reused without execution are
left unchanged. This source change requires matching updated core and MD workers.

With `export_results: true`, only the parent exports when it finishes. Its existing
named export directory contains combined `gamd/` results and separate `pilot/`,
`replica_0/`, etc. subdirectories with each child's results and logs. The export
includes diagnostics from failed children; `export_index.json` identifies each
component. Canonical records keep their original provenance paths. Copies are verified
without preserving filesystem metadata. Interrupted exports retry into the same
reserved directory; the run's `results_export.json` records per-file progress,
pending components, errors and the next retry. Transient failures get five immediate
passes (1, 2, 4, 8 second delays), then the running GUI's shared maintenance worker
retries in the background (30 seconds to five minutes). Permission/ownership/quota
errors need attention. `caddforge export JOB_ID --status` only reads state;
`caddforge export JOB_ID` retries the same destination. The GUI's common Result export
panel offers status and retry without rerunning science. Older partial exports are
adopted automatically. Unknown child state keeps family export incomplete.
Refreshing an export removes only obsolete, unmodified files recorded in its inventory,
so expired checkpoints do not accumulate there. User files and old standalone export
directories are preserved. Explicit manual child export remains available.

The parent exports `topology.pdb`, `topology.prmtop`, a complete production
`trajectory.xtc` and `trajectory_manifest.csv`. Frames are concatenated in replica
order; zero-based frame boundaries and sampling intervals preserve each
independent run. This is not a continuous trajectory across replica boundaries.
Per-replica files remain available through `replicas_manifest.csv`. The combined
trajectory is an additional copy; budget storage accordingly. Warm-up frames are excluded.

`trajectory_format: xtc` is the default. Set `trajectory_format: dcd` for DCD
instead. Simulations use the selected format for both replica and combined
exports; analysis-only jobs use it for the new combined export. XTC has standard
0.001 nm coordinate precision and explicit
frame times and steps. Replica times match `bias.csv`; the combined trajectory
uses a continuous indexing clock starting at one reporting interval, with original
replica step ranges preserved in the manifest. CV analysis uses the declared
coordinate archive or full-precision chunks, while bias weights remain exact. For downstream time-based selection, prefer XTC: current
MDTraj-based tools do not recover DCD times, and `center-and-align` DCD output
defaults to 1 ps spacing. Frame-index selections remain independent of that clock.

The pilot Result exposes `prepared_topology`, `prepared_coordinates`,
`atom_mapping` and `preparation_summary`. Replica Results record
`preparation_source_job_id` in their extra metadata, linking shared parameters
to the pilot's original charge-fitting and preparation evidence.

Resume with the same explicit `run_directory` and `resume: true`. Configurations,
source checksums, prepared files, integrator identity and committed chunks must
match. Native OpenMM checkpoint compatibility (platform/version/hardware) is
required; failures do not fall back to velocities-only or XML restarts. Resume
starts at the last committed GaMD/NPT checkpoint; earlier warm-up without a
checkpoint is repeated. Interrupted pilot chemical preparation requires a fresh
run. A completed pilot can also be reused from runs made before the shared-model
handoff was introduced: if a replica has no committed GaMD checkpoint, an
incompatible preparation is archived under `preparation-attempt-*` before
importing the pilot model. A differing model with a committed checkpoint is
rejected. Finished replicas are reused. Submission/resume is serialized by a per-run advisory lock. A live coordinator
is not submitted twice. Uncertain scheduler state or lost submission acknowledgement
blocks automatic resubmission until execution is reconciled through core's
`execution_state.reconcile_submission` API. The scheduler must independently
confirm a handle or absence; a failed query does not establish absence. Failed attempt results are archived before resubmission.
Uncommitted orphan chunks are ignored. Outputs are never silently overwritten
by a new job.

To continue a crashed run, create `resume.yaml` from the original YAML
configuration (or convert the saved **parent** `config.json` to YAML), keep the
original scientific settings and inputs, and set:

```yaml
run_directory: /absolute/path/to/original/parent-run
resume: true
```

Then submit it through the same interface:

```bash
caddforge run md gamd --config resume.yaml
caddforge status ORIGINAL_PARENT_JOB_ID
caddforge logs ORIGINAL_PARENT_JOB_ID --follow
```

The original parent/child identities and persisted seed streams are reused;
unfinished children load their latest committed native checkpoints. Supply the
parent directory, not `replica_0/` or a `.chk` filename, and keep the entire run
directory, including preparation files, journals and scientific chunks. A GUI
**Restart** creates a fresh run; it does not continue this existing checkpoint
history. There is no automatic fallback to an older checkpoint if the latest
committed checkpoint is corrupt or incompatible: validation fails explicitly.

On Slurm, all preparation, dynamics and analysis execute in the scratch directory
provided by core's `RuntimeContext` (the backend-selected `SLURM_TMPDIR`). Required
inputs are staged and checksum-verified before calculation. Stage-in reads retry
up to `input_retry_attempts: 3` times with exponential delays starting at
`input_retry_delay_seconds: 1.0`, capped at 30 seconds per delay. The existing core
scratch-selection policy applies to GaMD as it does to other tools.

Core `LogSync` mirrors stdout/stderr and progress every
`log_sync_interval_seconds: 30`. Core `ArtifactSyncQueue` copies closed artifacts
in the background, retrying every `result_sync_interval_seconds: 5.0` seconds.
Transient copy errors do not interrupt the calculation after inputs are staged.
Changing manifests are queued as immutable local snapshots; preparation records
and checkpoint/commit manifests publish only after their dependencies have been
copied and SHA-256 verified. Consolidated trajectories and analysis outputs are
published at completion. These operational settings can change on resume without
changing the scientific configuration fingerprint.

Final publication and log synchronization must succeed before a job reports
success. Pending artifacts or logs fail the job and preserve scratch with a
`.caddforge-retain` marker and local `recovery.json` containing the hostname,
paths, result and pending-copy details. Failure to save final shared metadata
also preserves this record. The outer worker also writes `recovery-JOB_ID.json`
if its own final publication fails; it releases scratch protection only after
framework persistence completes. Recover files from that node before site cleanup;
the marker controls CADDForge's cleanup, not a cluster epilog. Submission,
stage-in and final metadata still require shared storage. These helpers tolerate
copy errors and recovery during a running allocation; they cannot impose a
timeout on a hung filesystem call or guarantee recovery after node loss,
allocation teardown or site removal of scratch.

The terminal reducer retains every child outcome. Any missing/failed/cancelled
replica fails the requested ensemble and suppresses combined analysis. Analysis
failure retains successful simulation outputs and the complete replica manifest;
reanalyze those files independently after correcting the analysis specification.

## Free-energy analysis

Configure `analysis.cvs` and `analysis.profiles` before simulation, or use
`mode: analyze` and `source_result_path` in a new job. The Python API is:

```python
from pathlib import Path
from cadd_md.gamd import AnalysisConfig, CV, Profile, analyze_gamd

analysis = AnalysisConfig(
    cvs=[CV(name="separation", kind="distance", selections=[
        "protein and name CA", "resname LIG and element C",
    ])],
    profiles=[Profile(name="separation", cvs=["separation"],
                      edges=[[0, 0.5, 1, 1.5, 2, 2.5, 3, 4]])],
)
report = analyze_gamd(Path("RUN/results/result_record.json"), analysis,
                      Path("new-analysis"), seed=42)
```

For existing completed runs, `mode: analyze` with the parent canonical result as
`source_result_path`, the desired analysis settings and a new `run_directory`
regenerates plots and the complete production trajectory/PDB in the selected
`trajectory_format`, with replica boundaries.
No dynamics are rerun. The Python function above writes analysis only.
The exchange format does not change dynamics or invalidate older resume identities.
Completed child outputs are reused in their existing format; use a new analysis
job to convert a completed ensemble, including older DCD-only runs.

Selections use MDTraj syntax and resolve to audited atom indices. Distances
are minimum-image distances between **geometric centroids** of reconstructed
groups (nm). Each centroid must belong to one bonded molecule; select a
protein chain explicitly for multichain systems. Dihedrals require four single atoms and full 360° periodic profile
domains (degrees). RMSD uses selected atoms after fitting at least three atoms
from `align_selection`, with bonded molecules reconstructed and ligand images
placed near the protein before fitting. Use a reference with the exact topology
atom order. One common pilot reference is chosen for automatic ensemble RMSD.
External CV CSVs require unique `(replica_index, step)` rows and explicitly
named units/column; row order and nearest-time matching are never used.

Profiles need explicit edges and support one or two CVs. Reweighting uses
the combined boost with the second-order cumulant expansion (CE2), including
dual-boost covariance. Each replica's probabilities are normalized on the same
supported domain and then averaged with equal replica weights. Free energies
are calculated from this mixture with explicit bin-volume normalization and one
common reference bin. Unsupported bins remain blank; no arbitrary energy cap
is applied. These are marginal CV free energies in the stated measure, without
geometric Jacobian corrections.

Raw CV time traces and unweighted distributions are always exported to
`analysis/cv_diagnostics/<cv-name>.png`. Thus `cv_diagnostics/backbone_rmsd.png`
shows RMSD in nm, while the profile's `backbone_rmsd.png` is a free-energy plot.
Single supported bins are visible points and flagged; no supported bins produce
an explanatory figure. CV ranges are recorded in `analysis.json`. Unsupported
free-energy values remain masked and sampling thresholds are unchanged.

Retained frame fractions and out-of-domain counts describe the fraction of
production represented by each surface. Minimum bin occupancy defaults to 50 frames **in every replica**. Uncertainty
uses 1,000 hierarchical bootstrap draws: resample replicas and correlated
circular blocks within each replica. Block length is at least 100 ps and five
estimated integrated autocorrelation times. Confidence intervals require at
least ten blocks in every replica; otherwise they remain absent. Fewer than
three replicas, replica disagreement and conditional boost anharmonicity above
0.1 are reported. Saved-frame autocorrelation estimates and occupancy/entropy
thresholds cannot certify adequate sampling.

Outputs include per-replica/combined profile CSVs, combined 1D/2D PNGs, confidence
limits, counts, conditional boost moments, anharmonicity, direct exponential
weight diagnostics/ESS, block sizes, resolved CV definitions, and per-replica
CV/bias tables and boost plots. With no profiles the run produces boost
diagnostics only. Inspect support coverage, replica consistency and CE2
assumptions before interpreting a surface.

## Scientific qualification

Automated checks exercise formulas, energy-offset invariance, actual OpenMM
force weights, every GaMD phase, fixed parameters, checkpoint replay,
frame/bias alignment, analysis and generated protein/complex Amber preparation.
They establish implementation behavior, not scientific convergence for a target.
Long alanine-dipeptide free-energy benchmarks against conventional MD,
timestep sensitivity, and CUDA/cluster qualification remain required before
calling this implementation scientifically qualified for production decisions.
Keep external runtime and long sampling tests separate from lightweight CI.

The vendored MIT integrator subset is pinned to
[`fb738c9037a48800ddba726657db3a19e394ebad`](https://github.com/MiaoLab20/gamd-openmm/tree/fb738c9037a48800ddba726657db3a19e394ebad).
Its NOTICE lists local numerical/ordering corrections; upstream defaults and
interfaces are not exposed wholesale. Cite
[Miao, Feher and McCammon (2015)](https://doi.org/10.1021/acs.jctc.5b00436)
for GaMD and [Copeland et al. (2022)](https://doi.org/10.1021/acs.jpcb.2c03765)
for the OpenMM implementation, along with the force-field and preparation methods.

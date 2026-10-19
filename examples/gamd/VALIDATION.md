# GaMD development validation

Local implementation validation on 2026-10-16 used installed wheels labelled
core 0.23.0 and MD 0.14.0 for compatibility testing. These are local build labels,
not release tags or published versions. Runtime: Python 3.13, OpenMM 8.2.0,
AmberTools 24.8, CPU and OpenMM Reference platforms.

Completed checks:

- Core installed-wheel suite: 297 passed, including detached task execution,
  native Slurm dependency construction, failed attempts and resume handling.
- MD installed-wheel CI selection: 287 passed, 2 existing skips. This includes
  independent boost equations, energy-offset invariance, actual OpenMM force
  weights above/below threshold, all three boost modes, phase boundaries,
  fixed parameters, exact Reference-platform checkpoint replay from every
  GaMD phase, CVs and frame/bias joins, ensemble
  reduction, analysis-only execution and pipeline artifact collections.
- The installed `show-config md gamd` command emits all top-level and nested
  user options, round-trips through YAML validation and preserves model defaults
  outside the documented editable examples.
- Fault-injection tests cover transient artifact/log copy failures while dynamics
  continue in scratch, recovery before completion, persistent outages, immutable
  manifest snapshots, publication dependencies, equal-size copy corruption,
  replacement during an in-flight copy, stage-in retries, final metadata failure
  and retained recovery records. Allocated-runtime ensemble and analysis-only
  tests verify staged inputs and persistent output paths.
- Shared worker/graph tests cover full scientific-failure preservation and native
  failure exit, worker handle reconstruction, stale attempts, concurrent resume,
  uncertain scheduler state and submission acknowledgement, known submission
  rejection, explicit reconciliation, terminal dependency policy on both backends,
  cancellation (including a real detached local process group), dead coordinators,
  final result/metadata failure, recovery without shared reads, and interrupted
  archival of earlier logs/results/handles. Queue tests reject replacement-created
  cycles and safely handle changed dependencies, snapshot cleanup and pending-copy
  retention. GaMD checkpoints publish explicit newly committed file lists.
- GNINA workflow regression selection against the updated core helper: 33 passed.
- Shared preparation, ion placement, minimization and plain-MD regression
  selection: 71 passed.
- External generated-protein and protein–ligand preparation/Amber round-trip
  checks: 2 passed. These exercise ff19SB CMAP, GAFF2/AM1-BCC, OPC geometry and
  charges, neutralization, atom correspondence and tamper rejection.
- Documentation example schemas, a strict site build and rendered local links
  passed. Documentation public-guide/example/asset tests: 16 passed.
- Wheel/sdist contents include the pinned upstream MIT licence and NOTICE.
  New runtime sources also parse with Python 3.10 grammar.

A separate 7,485-particle ff19SB/OPC CPU smoke run completed all shortened GaMD
stages and trajectory/bias output (90 integration steps in the GaMD integrator).
It started from a frame minimized in an earlier smoke run, used very small boost
targets and abbreviated equilibration, and used a supplied fixed box. This
checks the physical-system execution path; it does not qualify the full NPT
pilot, default boost calibration or scientific sampling. The pilot extension
and restart tests use controlled volume streams. Protein–ligand preparation is
tested with real AmberTools; long protein–ligand dynamics were not run here.

Remaining scientific qualification includes a sustained conventional NPT pilot,
alanine-dipeptide free-energy comparisons against converged conventional MD,
timestep sensitivity, and representative solvated protein–ligand sampling.
Actual CUDA and Slurm-cluster execution and Python 3.10/3.12 runtime checks were
not performed locally. Network failures were injected as copy exceptions on a
local filesystem; a real shared-mount outage, hung NFS operation, cluster epilog
and node loss were not exercised. Quantitative free energies require review of
bin support, boost distributions, replica agreement and uncertainty for the target system.

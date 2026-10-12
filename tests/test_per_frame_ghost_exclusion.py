"""Property-based test for per-frame ghost-water exclusion.

Property 12: Per-frame ghost exclusion.
Validates: Requirements 4.1

For any analysed frame and its ghost-water residue set, none of that frame's
ghost residues appear in the active water atoms used for downstream selection or
written to any output for that frame, and every active (non-ghost) water residue's
atoms ARE included.

The test drives the production helper
``cadd_md.grand.selection_stage._active_water_atom_indices`` directly, reusing the
real ghost-exclusion logic rather than reimplementing it. A lightweight fake
topology/trajectory stub matches only the attributes the helper accesses:
``trajectory.topology.residues`` where each residue exposes ``.index``,
``.is_water``, and ``.atoms`` (each atom exposing ``.index``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from hypothesis import given, settings
from hypothesis import strategies as st

from cadd_md.grand.selection_stage import _active_water_atom_indices


@dataclass
class _FakeAtom:
    """Minimal MDTraj-like atom exposing only ``.index``."""

    index: int


@dataclass
class _FakeResidue:
    """Minimal MDTraj-like residue exposing ``.index``, ``.is_water``, ``.atoms``."""

    index: int
    is_water: bool
    atoms: list[_FakeAtom] = field(default_factory=list)


@dataclass
class _FakeTopology:
    """Minimal MDTraj-like topology exposing ``.residues``."""

    residues: list[_FakeResidue]


@dataclass
class _FakeTrajectory:
    """Minimal MDTraj-like trajectory exposing ``.topology``."""

    topology: _FakeTopology


@st.composite
def _topology_and_ghosts(draw: st.DrawFn):
    """Generate a synthetic topology with water/non-water residues and a ghost subset.

    Returns a tuple of:
      - the fake trajectory,
      - the full mapping ``residue_index -> set(atom indices)`` for water residues,
      - the generated ghost residue-index subset.
    """

    # Per-residue: is it a water residue, and how many atoms does it have (>= 1).
    residue_specs = draw(
        st.lists(
            st.tuples(st.booleans(), st.integers(min_value=1, max_value=4)),
            min_size=1,
            max_size=12,
        )
    )

    residues: list[_FakeResidue] = []
    water_atoms: dict[int, set[int]] = {}
    next_atom_index = 0
    for residue_index, (is_water, n_atoms) in enumerate(residue_specs):
        atoms = [_FakeAtom(index=next_atom_index + i) for i in range(n_atoms)]
        next_atom_index += n_atoms
        residues.append(_FakeResidue(index=residue_index, is_water=is_water, atoms=atoms))
        if is_water:
            water_atoms[residue_index] = {atom.index for atom in atoms}

    trajectory = _FakeTrajectory(topology=_FakeTopology(residues=residues))

    water_residue_indices = sorted(water_atoms)
    # Generate an arbitrary ghost subset drawn from the water residue indices.
    if water_residue_indices:
        ghost_list = draw(
            st.lists(
                st.sampled_from(water_residue_indices),
                max_size=len(water_residue_indices),
            )
        )
    else:
        ghost_list = []
    ghost_residues: set[int] = set(ghost_list)

    return trajectory, water_atoms, ghost_residues


@settings(max_examples=100, deadline=None)
@given(_topology_and_ghosts())
def test_per_frame_ghost_exclusion(inputs) -> None:
    trajectory, water_atoms, ghost_residues = inputs

    active_indices = set(int(i) for i in _active_water_atom_indices(trajectory, ghost_residues))

    # Atom indices belonging to ghosted water residues must never be returned.
    ghost_atom_indices: set[int] = set()
    for residue_index in ghost_residues:
        ghost_atom_indices |= water_atoms[residue_index]
    assert active_indices.isdisjoint(ghost_atom_indices)

    # Every non-ghost water residue's atoms ARE included.
    expected_active: set[int] = set()
    for residue_index, atom_indices in water_atoms.items():
        if residue_index not in ghost_residues:
            expected_active |= atom_indices
    assert active_indices == expected_active

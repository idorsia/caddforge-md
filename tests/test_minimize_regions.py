"""Analytic selection and force tests independent of Amber parameterization."""

import numpy as np
import pytest

from cadd_md.minimize.config import MinimizeConfig
from cadd_md.minimize.regions import select_regions, build_minimization_system
from cadd_md.minimize.validation import PreparedComplex
from cadd_md.structure_contract import (
    PdbStructure,
    PdbAtom,
    AtomIdentity,
    ResidueIdentity,
)


@pytest.fixture
def region_model():
    openmm = pytest.importorskip("openmm")
    # Distances in Å. One pocket side chain extends beyond the ligand cutoff;
    # the shell is consequently >10 Å from the ligand, at exactly 5 Å from CB.
    specs = [
        (
            "ALA",
            "protein",
            [
                ("N", "N", 4, 0),
                ("H", "H", 4, 1),
                ("CA", "C", 5, 0),
                ("HA", "H", 5, 1),
                ("C", "C", 6, 0),
                ("O", "O", 7, 0),
                ("CB", "C", 8, 0),
                ("HB1", "H", 8, 1),
            ],
            [(0, 1), (0, 2), (2, 3), (2, 4), (4, 5), (2, 6), (6, 7)],
        ),
        (
            "GLY",
            "protein",
            [
                ("N", "N", 13, 0),
                ("H", "H", 13, 1),
                ("CA", "C", 14, 0),
                ("HA2", "H", 14, 1),
            ],
            [(0, 1), (0, 2), (2, 3)],
        ),
        (
            "PRO",
            "protein",
            [("CA", "C", 21, 0), ("HA", "H", 21, 1), ("CD", "C", 22, 0)],
            [(0, 1), (0, 2)],
        ),
        (
            "ACE",
            "protein",
            [
                ("CH3", "C", -5, 0),
                ("H1", "H", -5, 1),
                ("C", "C", -6, 0),
                ("O", "O", -7, 0),
            ],
            [(0, 1), (0, 2), (2, 3)],
        ),
        ("CYS", "protein", [("CA", "C", 0, 5), ("SG", "S", 0, 4)], [(0, 1)]),
        ("CYS", "protein", [("CA", "C", 0, 7), ("SG", "S", 0, 6.03)], [(0, 1)]),
        ("LIG", "ligand", [("C1", "C", 0, 0), ("H1", "H", 0, -1)], [(0, 1)]),
        (
            "HOH",
            "water",
            [("O", "O", -2, -2), ("H1", "H", -2, -3), ("H2", "H", -3, -2)],
            [(0, 1), (0, 2)],
        ),
    ]
    atoms, residues, bonds, kinds = [], [], [], {}
    labels = {}
    for ri, (name, kind, rows, edges) in enumerate(specs):
        residues.append(
            ResidueIdentity(
                index=ri, chain_index=0, chain_id="A", number=str(ri + 1), name=name
            )
        )
        kinds[ri] = kind
        offset = len(atoms)
        for atom_name, element, x, y in rows:
            i = len(atoms)
            atoms.append(
                PdbAtom(
                    identity=AtomIdentity(
                        index=i, residue_index=ri, name=atom_name, element=element
                    ),
                    serial=i + 1,
                    record="ATOM",
                    xyz=(x, y, 0),
                )
            )
            labels[(ri, atom_name)] = i
        bonds.extend((offset + a, offset + b, 1) for a, b in edges)
    bonds.append((labels[(4, "SG")], labels[(5, "SG")], 1))
    structure = PdbStructure(
        atoms=atoms,
        residues=residues,
        bonds=bonds,
        source_sha256="a" * 64,
        raw_atom_count=len(atoms),
        ter_count=0,
    )
    system = openmm.System()
    physical = openmm.HarmonicBondForce()
    xyz = np.array([atom.xyz for atom in atoms]) / 10
    for atom in atoms:
        system.addParticle(1 if atom.identity.element == "H" else 12)
    for a, b, _ in bonds:
        physical.addBond(a, b, float(np.linalg.norm(xyz[a] - xyz[b])), 100.0)
    system.addForce(physical)
    model = PreparedComplex(
        system,
        None,
        xyz,
        structure,
        list(range(len(atoms))),
        list(range(len(residues))),
        kinds,
        {},
        None,
        {},
    )
    return model, labels


def config(**options):
    # Geometry/force tests require no input files or preparation side effects.
    return MinimizeConfig.model_construct(**options)


@pytest.mark.parametrize(
    "mode,backbone,sidechain,shell",
    [
        ("ligand_only", "fixed", "fixed", "fixed"),
        ("sidechains_free_backbone_fixed", "fixed", "free", "fixed"),
        ("sidechains_free_backbone_restrained", "restrained", "free", "fixed"),
        ("pocket_restrained", "restrained", "free", "restrained"),
        ("pocket_free_shell_restrained", "free", "free", "restrained"),
    ],
)
def test_five_modes_complete_assignment(region_model, mode, backbone, sidechain, shell):
    model, labels = region_model
    regions = select_regions(model, config(mode=mode))
    assert set(regions.pocket_residues) == {0, 3, 4}
    assert set(regions.shell_residues) == {1, 5}
    expected = {
        "pocket_backbone": backbone,
        "pocket_sidechain": sidechain,
        "shell": shell,
        "distant": "fixed",
        "ligand": "free",
        "environment": "fixed",
    }
    assert all(
        mobility == expected[region]
        for mobility, region in zip(regions.mobility, regions.atom_regions)
    )
    for name in ("N", "H", "CA", "HA", "C", "O"):
        assert regions.atom_regions[labels[(0, name)]] == "pocket_backbone"
    for name in ("CB", "HB1"):
        assert regions.atom_regions[labels[(0, name)]] == "pocket_sidechain"
    assert all(
        regions.atom_regions[i] == "pocket_backbone"
        for i, a in enumerate(model.structure.atoms)
        if a.identity.residue_index == 3
    )
    assert regions.mobility[labels[(7, "O")]] == "fixed"
    assert all(
        regions.restraint_k[i] == 0
        for i, a in enumerate(model.structure.atoms)
        if a.identity.element == "H"
    )
    # Protein glycine and proline H inherit their bonded heavy atom policy.
    assert regions.mobility[labels[(1, "HA2")]] == shell
    assert regions.mobility[labels[(2, "HA")]] == "fixed"


def test_whole_residue_shell_boundary_and_static_membership(region_model):
    model, labels = region_model
    regions = select_regions(model, config())
    assert model.positions_nm[labels[(1, "N")], 0] * 10 == 13
    assert 1 in regions.shell_residues
    assert (
        1
        not in select_regions(model, config(shell_radius_angstrom=4.999)).shell_residues
    )
    assert (
        3
        not in select_regions(
            model, config(pocket_radius_angstrom=4.999)
        ).pocket_residues
    )
    model.positions_nm += 100
    assert regions.pocket_residues == (0, 3, 4)


def test_explicit_selection_insertion_codes_and_ambiguity(region_model):
    model, _ = region_model
    model.structure.residues[2].insertion_code = "B"
    regions = select_regions(model, config(pocket_residues=["A:3:B"]))
    assert regions.pocket_residues == (2,)
    with pytest.raises(ValueError, match="unknown or ambiguous"):
        select_regions(model, config(pocket_residues=["A:3"]))
    model.structure.residues[1].number = "3"
    model.structure.residues[1].insertion_code = "B"
    with pytest.raises(ValueError, match="ambiguous"):
        select_regions(model, config(pocket_residues=["A:3:B"]))
    with pytest.raises(ValueError, match="empty"):
        select_regions(model, config(pocket_radius_angstrom=0.01))


def test_component_overrides_and_hydrogen_restraints(region_model):
    from cadd_md.minimize.config import ComponentMobility

    model, labels = region_model
    options = config(
        component_mobility={
            7: ComponentMobility(mobility="restrained", restraint_strength="weak")
        }
    )
    regions = select_regions(model, options)
    assert regions.restraint_k[labels[(7, "O")]] == 100
    assert regions.restraint_k[labels[(7, "H1")]] == 0
    options.restrain_hydrogens = True
    assert select_regions(model, options).restraint_k[labels[(7, "H1")]] == 100
    options.component_mobility = {0: ComponentMobility(mobility="free")}
    with pytest.raises(ValueError, match="cannot change protein"):
        select_regions(model, options)


def test_analytic_restraint_energy_force_and_original_masses(region_model):
    from openmm import Context, VerletIntegrator, Platform, unit

    model, labels = region_model
    options = config(mode="pocket_restrained")
    regions = select_regions(model, options)
    system = build_minimization_system(model, regions, options)
    context = Context(
        system, VerletIntegrator(0.001), Platform.getPlatformByName("Reference")
    )
    xyz = model.positions_nm.copy()
    i, j = labels[(0, "CA")], labels[(1, "N")]
    xyz[i, 2] += 0.1
    xyz[j, 2] += 0.2
    context.setPositions(xyz)
    state = context.getState(getEnergy=True, getForces=True, groups={2})
    assert state.getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    ) == pytest.approx(0.5 * 1000 * 0.1**2 + 0.5 * 10000 * 0.2**2)
    forces = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    assert forces[i, 2] == pytest.approx(-100)
    assert forces[j, 2] == pytest.approx(-2000)
    assert all(
        model.system.getParticleMass(int(i)).value_in_unit(unit.dalton) > 0
        for i in regions.fixed_indices
    )
    assert all(
        system.getParticleMass(int(i)).value_in_unit(unit.dalton) == 0
        for i in regions.fixed_indices
    )


def test_mobile_hydrogen_constraints_keep_fixed_atoms_and_bond_energy(region_model):
    from openmm import Context, VerletIntegrator, LocalEnergyMinimizer, Platform, unit

    model, labels = region_model
    options = config(mode="sidechains_free_backbone_fixed", constraints="mobile_hbonds")
    regions = select_regions(model, options)
    system = build_minimization_system(model, regions, options)
    assert system.getForce(0).getNumBonds() == model.system.getForce(0).getNumBonds()
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        assert a not in regions.fixed_indices and b not in regions.fixed_indices
    context = Context(
        system, VerletIntegrator(0.001), Platform.getPlatformByName("Reference")
    )
    xyz = model.positions_nm.copy()
    xyz[labels[(0, "CB")], 2] += 0.1
    context.setPositions(xyz)
    LocalEnergyMinimizer.minimize(context, 10, 100)
    final = (
        context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    np.testing.assert_array_equal(
        final[regions.fixed_indices], xyz[regions.fixed_indices]
    )
    # The cross-boundary disulfide remains present in the physical potential.
    edges = {
        frozenset(system.getForce(0).getBondParameters(i)[:2])
        for i in range(system.getForce(0).getNumBonds())
    }
    assert frozenset((labels[(4, "SG")], labels[(5, "SG")])) in edges
    model.system.addConstraint(labels[(0, "CA")], labels[(0, "CB")], 0.3)
    with pytest.raises(ValueError, match="fixed atom"):
        build_minimization_system(model, regions, options)


@pytest.mark.parametrize(
    "mode",
    [
        "ligand_only",
        "sidechains_free_backbone_fixed",
        "sidechains_free_backbone_restrained",
        "pocket_restrained",
        "pocket_free_shell_restrained",
    ],
)
def test_every_mode_preserves_fixed_coordinates_during_lbfgs(region_model, mode):
    from openmm import Context, VerletIntegrator, LocalEnergyMinimizer, Platform, unit

    model, labels = region_model
    options = config(mode=mode)
    regions = select_regions(model, options)
    system = build_minimization_system(model, regions, options)
    context = Context(
        system, VerletIntegrator(0.001), Platform.getPlatformByName("Reference")
    )
    xyz = model.positions_nm.copy()
    xyz[labels[(6, "H1")], 2] += 0.2
    context.setPositions(xyz)
    LocalEnergyMinimizer.minimize(context, 1, 100)
    final = (
        context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    np.testing.assert_array_equal(
        final[regions.fixed_indices], xyz[regions.fixed_indices]
    )
    assert np.linalg.norm(final[labels[(6, "H1")]] - xyz[labels[(6, "H1")]]) > 0


@pytest.mark.parametrize("name", ["ACE", "NME"])
def test_terminal_caps_are_entirely_backbone(region_model, name):
    model, _ = region_model
    model.structure.residues[3].name = name
    regions = select_regions(model, config(mode="sidechains_free_backbone_fixed"))
    indices = [
        i for i, a in enumerate(model.structure.atoms) if a.identity.residue_index == 3
    ]
    assert all(
        regions.atom_regions[i] == "pocket_backbone" and regions.mobility[i] == "fixed"
        for i in indices
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "unknown"),
        ("pocket_radius_angstrom", 0),
        ("shell_radius_angstrom", float("nan")),
        ("backbone_restraint_strength", -1),
        ("shell_restraint_strength", float("inf")),
        ("pocket_residues", []),
        ("pocket_residues", ["A:1", "A:1"]),
    ],
)
def test_invalid_region_configuration_rejected(tmp_path, field, value):
    from pydantic import ValidationError

    path = tmp_path / "input"
    path.touch()
    with pytest.raises(ValidationError):
        MinimizeConfig(complex_pdb_path=path, ligand_path=path, **{field: value})

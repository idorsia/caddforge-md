"""Generated ParmEd systems for protected-water and salt bookkeeping checks."""

import numpy as np
import pytest
import parmed as pmd

from cadd_md.openbpmd.solvent import add_bulk_ions


def ion_template(name, number, charge):
    ion = pmd.Structure()
    ion.add_atom(
        pmd.Atom(
            name=name,
            atomic_number=number,
            charge=charge,
            mass=23 if charge > 0 else 35.5,
        ),
        name,
        1,
    )
    ion.coordinates = np.zeros((1, 3))
    return ion


def generated_system(charge=0):
    system = pmd.Structure()
    system.add_atom(
        pmd.Atom(name="C", atomic_number=6, mass=12, charge=charge), "ALA", 1
    )
    coordinates = [[0, 0, 0]]

    def water(center):
        residue_number = len(system.residues) + 1
        atoms = []
        for name, number, partial, offset in (
            ("O", 8, -0.834, [0, 0, 0]),
            ("H1", 1, 0.417, [0.95, 0, 0]),
            ("H2", 1, 0.417, [0, 0.95, 0]),
        ):
            atom = pmd.Atom(
                name=name,
                atomic_number=number,
                mass=16 if number == 8 else 1,
                charge=partial,
            )
            system.add_atom(atom, "WAT", residue_number)
            coordinates.append(np.asarray(center) + offset)
            atoms.append(atom)
        system.bonds.extend(
            [pmd.Bond(atoms[0], atoms[1]), pmd.Bond(atoms[0], atoms[2])]
        )

    water([1, 0, 0])  # Certified retained water.
    water([2, 0, 0])  # Fresh water inserted into the certified sphere by solvation.
    for x in (8, 16, 24, 32):
        for y in (8, 16, 24, 32):
            for z in (8, 16, 24, 32):
                water([x, y, z])
    system.coordinates = np.asarray(coordinates)
    system.box = np.array([40, 40, 40, 90, 90, 90])
    return system


@pytest.mark.parametrize(
    "charge,concentration,pairs,sodium,chloride",
    [(0, 0, 0, 0, 0), (1, 0, 0, 0, 1), (-1, 0.15, 6, 7, 6)],
)
def test_new_box_salt_pairs_and_neutralizing_ions_preserve_pocket(
    charge, concentration, pairs, sodium, chloride
):
    source = generated_system(charge)
    protected_coordinates = source.coordinates[:4].copy()
    result, report = add_bulk_ions(
        source,
        first_bulk_residue=2,
        sodium=ion_template("Na+", 11, 1),
        chloride=ion_template("Cl-", 17, -1),
        ionic_strength_molar=concentration,
        pocket_center_angstrom=np.zeros(3),
        pocket_radius_angstrom=5,
    )
    assert report["salt_pairs"] == pairs
    assert report["sodium_count"] == sodium
    assert report["chloride_count"] == chloride
    assert report["removed_fresh_pocket_water_indices"] == [2]
    assert report["volume_angstrom3"] == pytest.approx(64000)
    assert sum(a.charge for a in result.atoms) == pytest.approx(0, abs=1e-9)
    assert np.array_equal(result.coordinates[:4], protected_coordinates)
    assert sum(r.name == "WAT" for r in result.residues) == 65 - sodium - chloride
    assert sum(r.name == "Na+" for r in result.residues) == sodium
    assert sum(r.name == "Cl-" for r in result.residues) == chloride
    if sodium + chloride:
        placed = [
            result.coordinates[r.atoms[0].idx]
            for r in result.residues
            if r.name in {"Na+", "Cl-"}
        ]
        assert all(np.linalg.norm(x) > 5 for x in placed)


def test_fractional_charge_and_insufficient_bulk_fail_before_mutation():
    sodium, chloride = ion_template("Na+", 11, 1), ion_template("Cl-", 17, -1)
    with pytest.raises(ValueError, match="not close to an integer"):
        add_bulk_ions(
            generated_system(0.3),
            first_bulk_residue=2,
            sodium=sodium,
            chloride=chloride,
            ionic_strength_molar=0.15,
        )
    source = generated_system()
    count = len(source.atoms)
    with pytest.raises(ValueError, match="Insufficient fresh bulk"):
        add_bulk_ions(
            source,
            first_bulk_residue=2,
            sodium=sodium,
            chloride=chloride,
            ionic_strength_molar=10,
        )
    assert len(source.atoms) == count

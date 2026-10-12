"""Generated dry and certified-pocket inputs for preparation policy checks."""

import numpy as np
import pytest

from cadd_md.openbpmd.input_policy import (
    validate_system_input,
    write_retained_waters,
    check_reduce_diagnostics,
)
from cadd_md.grand.pocket import PocketManifest, pocket_coordinates, write_pocket
from cadd_md.structure_contract import (
    read_pdb,
    sha256_file,
    write_record,
    write_pdb_subset,
)
from test_grand_pocket import generated_system, select


def generated_pocket(tmp_path):
    topology, xyz = generated_system()
    selection = select(topology, xyz)
    coordinates, center = pocket_coordinates(topology, xyz, xyz, selection)
    path = tmp_path / "pocket.pdb"
    structure = write_pocket(
        topology,
        coordinates,
        path,
        selection,
        frame_index=1,
        center_view_nm=center,
        ligand_resname="LIG",
    )
    manifest = PocketManifest(
        structure=structure,
        selection=selection,
        complex_sha256=sha256_file(path),
        source_archive_sha256="a" * 64,
        ligand_resname="LIG",
    )
    manifest_path = tmp_path / "pocket.hydration.json"
    write_record(manifest_path, manifest)
    return path, manifest_path, manifest


def test_certified_pocket_and_water_normalization_preserve_whole_molecules(tmp_path):
    path, manifest_path, _ = generated_pocket(tmp_path)
    source = read_pdb(path)
    components = validate_system_input(
        source,
        kind="pocket_hydrated",
        manifest_path=manifest_path,
        ligand_resname="LIG",
        require_ligand=True,
    )
    assert len(components.water_atoms) == 6
    water_file = tmp_path / "waters.pdb"
    water_mapping = write_retained_waters(source, components.water_atoms, water_file)
    waters = read_pdb(water_file)
    assert [a.xyz for a in waters.atoms] == [
        source.atoms[i].xyz for i in components.water_atoms
    ]
    assert {r.name for r in waters.residues} == {"WAT"}
    assert {a.identity.name for a in waters.atoms} == {"O", "H1", "H2"}
    assert water_mapping.inventory.residues == 2
    assert len(waters.bonds) == 4


def test_undeclared_solvent_and_missing_certificate_fail(tmp_path):
    path, manifest_path, _ = generated_pocket(tmp_path)
    structure = read_pdb(path)
    with pytest.raises(ValueError, match="undeclared solvent"):
        validate_system_input(
            structure,
            kind="dry",
            manifest_path=None,
            ligand_resname="LIG",
            require_ligand=True,
        )
    with pytest.raises(ValueError, match="hydration manifest"):
        validate_system_input(
            structure,
            kind="pocket_hydrated",
            manifest_path=None,
            ligand_resname="LIG",
            require_ligand=True,
        )
    with pytest.raises(ValueError, match="full periodic reuse"):
        validate_system_input(
            structure,
            kind="periodic",
            manifest_path=manifest_path,
            ligand_resname="LIG",
            require_ligand=True,
        )


def test_crystal_metadata_alone_does_not_make_a_dry_input_periodic(tmp_path):
    path, _, _ = generated_pocket(tmp_path)
    source = read_pdb(path)
    dry_path = tmp_path / "dry.pdb"
    write_pdb_subset(source, dry_path, [0, 1, 2, 3])
    dry = read_pdb(dry_path)
    dry.cryst1 = "CRYST1 crystallographic provenance"
    components = validate_system_input(
        dry, kind="dry", manifest_path=None, ligand_resname="LIG", require_ligand=True
    )
    assert components.water_atoms == []


@pytest.mark.parametrize(
    "damage", ["hash", "periodic", "water_inventory", "mapping", "sphere"]
)
def test_pocket_certificate_must_match_the_actual_export(tmp_path, damage):
    path, manifest_path, manifest = generated_pocket(tmp_path)
    if damage == "hash":
        manifest.complex_sha256 = "wrong"
    elif damage == "periodic":
        manifest.structure.periodic = True
    elif damage == "water_inventory":
        manifest.structure.retained_water_indices = []
    elif damage == "mapping":
        manifest.structure.export_atoms.pop(next(iter(manifest.structure.export_atoms)))
    else:
        manifest.structure.sphere_center_angstrom = (0, 100, 0)
    write_record(manifest_path, manifest)
    with pytest.raises(ValueError):
        validate_system_input(
            read_pdb(path),
            kind="pocket_hydrated",
            manifest_path=manifest_path,
            ligand_resname="LIG",
            require_ligand=True,
        )


def test_reduce_failure_signature_is_fatal_but_ordinary_warnings_are_not():
    check_reduce_diagnostics("Warning: alternative residue label used")
    with pytest.raises(RuntimeError, match="Reduce failure"):
        check_reduce_diagnostics(
            "REDUCE returned non-zero exit status: See reduce_info.log for more details"
        )


def test_config_requires_authoritative_chemistry_and_explicit_pocket_policy(tmp_path):
    from cadd_md.openbpmd.workflow import OpenBPMDConfig
    from test_openbpmd_ligand_contract import generated_ligand

    path, manifest_path, _ = generated_pocket(tmp_path)
    ligand = tmp_path / "ligand.sdf"
    generated_ligand(ligand, "C")
    with pytest.raises(ValueError, match="ligand_path is required"):
        OpenBPMDConfig(complex_pdb_path=path)
    with pytest.raises(ValueError, match="Pocket-hydrated input requires"):
        OpenBPMDConfig(
            complex_pdb_path=path,
            ligand_path=ligand,
            input_system_kind="pocket_hydrated",
        )
    with pytest.raises(ValueError, match="structure_manifest_path requires"):
        OpenBPMDConfig(
            complex_pdb_path=path,
            ligand_path=ligand,
            structure_manifest_path=manifest_path,
        )
    for bad in (True, 0.5):
        with pytest.raises(ValueError):
            OpenBPMDConfig(
                complex_pdb_path=path, ligand_path=ligand, ligand_net_charge=bad
            )
    config = OpenBPMDConfig(
        complex_pdb_path=path,
        ligand_path=ligand,
        ligand_net_charge=0,
        input_system_kind="pocket_hydrated",
        structure_manifest_path=manifest_path,
    )
    assert config.ligand_net_charge == 0
    assert config.hydrogen_policy == "preserve"
    assert config.structure_manifest_path.is_absolute()


def test_leap_paths_are_quoted_and_cannot_inject_commands(tmp_path):
    from cadd_md.openbpmd.preparation import _leap_path

    assert _leap_path(tmp_path / "space directory/input.pdb").startswith('"')
    with pytest.raises(ValueError, match="unsupported LEaP characters"):
        _leap_path(tmp_path / 'bad"\nquit')


def test_old_pocket_schema_requires_reselection(tmp_path):
    import json

    path, manifest_path, _ = generated_pocket(tmp_path)
    old = json.loads(manifest_path.read_text())
    old["schema_version"] = 1
    old.pop("solute_imaging_policy")
    manifest_path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="schema_version"):
        validate_system_input(
            read_pdb(path),
            kind="pocket_hydrated",
            manifest_path=manifest_path,
            ligand_resname="LIG",
            require_ligand=True,
        )

"""Producer review of mapped molecular inputs before a worker is dispatched."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def review(config: Any, evidence: dict[str, Any]) -> dict[str, Any]:
    from .host_profiles import paired

    if "trajectory" in evidence:
        producer = paired(evidence, "topology", "trajectory")
        return dict(order="issued" if producer else "user asserted", source=producer)
    if "structure" in evidence:
        from openmm.app import ForceField

        from .forcefield_assets import installed_forcefields

        files = installed_forcefields(config.forcefields)
        ForceField(*files)
        return dict(
            engine="OpenMM",
            forcefields=config.forcefields,
            protonation=config.protonation_policy,
        )
    if "sources" in evidence:
        return dict(
            sources=[
                dict(
                    id=s.id,
                    source_job=s.source_job_id,
                    format=s.trajectory_format,
                    clock="producer or DCD header"
                    if s.frame_time_segments
                    else "native XTC",
                    time_unit="ps",
                )
                for s in config.sources
            ]
        )
    if "receptor" in evidence:
        from rdkit import Chem

        from .structure_contract import read_pdb

        receptor = read_pdb(config.receptor_pdb_path)
        for path in (
            config.query_ligand_sdf_path,
            config.template_ligand_sdf_path,
            config.autobox_ligand_path,
        ):
            if path:
                mol = Chem.SDMolSupplier(str(path), removeHs=False)[0]
                if mol is None or (
                    path != config.query_ligand_sdf_path
                    and not mol.GetConformer().Is3D()
                ):
                    raise ValueError("Use a positioned template")
        return dict(
            frame="receptor",
            unit="angstrom",
            receptor=receptor.source_sha256,
            center=config.box_center,
            size=config.box_size,
            mode=config.mode,
            radius=config.grand.sphere_radius_angstrom,
        )
    if hasattr(config, "cofactors"):
        from .minimize.inputs import read_inputs

        with TemporaryDirectory() as tmp:
            inputs = read_inputs(config, Path(tmp))
            if config.amber_topology_path:
                from .minimize.preparation import prepare_complex

                prepare_complex(config, Path(tmp) / "prepared")
            return dict(
                profile="supplied nonperiodic Amber"
                if config.amber_topology_path
                else "fixed ff14SB / GAFF2 / TIP3P",
                engine="OpenMM",
                components={
                    str(i): dict(
                        role=inputs.kinds[i],
                        charge=sum(a.GetFormalCharge() for a in mol.GetAtoms()),
                        atom_mapping={
                            str(k): v for k, v in inputs.molecule_input_maps[i].items()
                        },
                    )
                    for i, mol in inputs.molecules.items()
                },
            )
    if (
        "ligand_template" in evidence and hasattr(config, "complex_pdb_path")
    ) or "ligand_atom_map" in evidence:
        from .ligand_pose import resolve_ligand
        from .structure_contract import read_pdb

        structure = read_pdb(config.complex_pdb_path)
        with TemporaryDirectory() as tmp:
            _, report = resolve_ligand(
                getattr(config, "ligand_template_sdf", None) or config.ligand_path,
                structure,
                getattr(config, "ligand_resname", None) or config.lig_resname,
                Path(tmp),
                atom_map_path=config.ligand_atom_map_path,
            )
        if report["heavy_mapping_candidates"] != 1:
            raise ValueError("Supply an unambiguous atom map")
        return dict(
            frame="complex",
            unit="angstrom",
            radius=getattr(config, "sphere_radius_angstrom", None),
            binding=report,
        )
    return dict(inputs=sorted(evidence))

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
    if "source" in evidence:
        from .gamd.gui import source_entries

        records = source_entries(config.source_result_path)
        selected = config.replica_indices
        indices = [int(r["replica_index"]) for r in records]
        if (
            not indices
            or len(indices) != len(set(indices))
            or not set(selected or []).issubset(indices)
        ):
            raise ValueError("Unknown or duplicate replica")
        chosen = [
            r
            for r in records
            if selected is None or int(r["replica_index"]) in selected
        ]
        if any(
            r["status"].upper() != "COMPLETED" or not r.get("simulation_record")
            for r in chosen
        ):
            raise ValueError("Explicitly select completed replicas")
        return dict(
            replicas=[int(r["replica_index"]) for r in chosen],
            jobs=[r["job_id"] for r in chosen],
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

        import numpy as np

        receptor = read_pdb(config.receptor_pdb_path)
        xyz = np.asarray([atom.xyz for atom in receptor.atoms])
        center, size = config.box_center, config.box_size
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
                positions = mol.GetConformer().GetPositions()
                if not np.isfinite(positions).all():
                    raise ValueError("Nonfinite ligand coordinates")
                if path in (
                    config.template_ligand_sdf_path,
                    config.autobox_ligand_path,
                ):
                    low = positions.min(axis=0) - config.gnina.autobox_add
                    high = positions.max(axis=0) + config.gnina.autobox_add
                    center = ((high + low) / 2).tolist()
                    size = (high - low).tolist()
        half = np.asarray(size) / 2
        # Include the hydration sphere so a surface pocket can extend outside the receptor.
        reach = half + config.grand.sphere_radius_angstrom
        if (
            not np.isfinite(reach).all()
            or np.any(np.asarray(center) + reach < xyz.min(axis=0))
            or np.any(np.asarray(center) - reach > xyz.max(axis=0))
        ):
            raise ValueError("Search region is disjoint from the receptor frame")
        return dict(
            frame="receptor",
            unit="angstrom",
            receptor=receptor.source_sha256,
            center=center,
            size=size,
            receptor_bounds=[xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
            autobox_padding=config.gnina.autobox_add
            if config.box_size is None
            else None,
            mode=config.mode,
            radius=config.grand.sphere_radius_angstrom,
        )
    if hasattr(config, "system_pdb_path"):
        from .structure_contract import read_pdb
        from .plain_md.workflow import PlainMDWorkflow

        structure = read_pdb(config.system_pdb_path)
        PlainMDWorkflow(config)._protein_chemistry()
        return dict(
            system=structure.source_sha256,
            atoms=len(structure.atoms),
            preparation=config.system_preparation_mode,
            unit="angstrom",
        )
    if hasattr(config, "input_system_kind"):
        from .structure_contract import read_pdb
        from .openbpmd.input_policy import validate_system_input
        from .ligand_chemistry import validate_ligand

        structure = read_pdb(config.complex_pdb_path or config.protein_pdb_path)
        validate_system_input(
            structure,
            kind=config.input_system_kind,
            manifest_path=config.structure_manifest_path,
            ligand_resname=config.lig_resname,
            require_ligand=config.complex_pdb_path is not None,
        )
        with TemporaryDirectory() as tmp:
            _, ligand = validate_ligand(
                config.ligand_path,
                asserted_charge=config.ligand_net_charge,
                complex_structure=structure if config.complex_pdb_path else None,
                ligand_resname=config.lig_resname,
                report_path=Path(tmp) / "ligand.json",
            )
        return dict(
            system=structure.source_sha256,
            ligand=ligand.model_dump(mode="json"),
            unit="angstrom",
        )
    if hasattr(config, "boost_type"):
        from .gamd.preparation import _inputs, prepare_system

        with TemporaryDirectory() as tmp:
            inputs, _ = _inputs(config, Path(tmp))
            if config.amber_topology_path:
                prepare_system(config, Path(tmp) / "prepared", config.seed or 1)
            return dict(
                system=inputs.structure.source_sha256,
                components={str(k): v for k, v in inputs.kinds.items()},
                preparation="supplied Amber"
                if config.amber_topology_path
                else "ff19SB/OPC/GAFF2",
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

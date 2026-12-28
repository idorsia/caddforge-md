"""Nonperiodic Amber preparation with complete component and coordinate accounting."""

from __future__ import annotations

import os
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from cadd_md.amber import leap_path, parameterize_gaff2
from cadd_md.protein_handoff import (
    canonicalize_protein_states,
    export_residue_mapping,
    remap_protein_records,
    normalize_pdb4amber_ter_serials,
    unchanged_residue_mapping,
)
from cadd_md.protein_links import (
    ProteinLinkRecord,
    detect_protein_links,
    validate_protein_links,
    write_protein_links,
)
from cadd_md.protein_states import (
    ProteinStateRecord,
    plan_protein_states,
    validate_heavy_inventory,
    _check_hydrogens,
    residue_key,
)
from cadd_md.provenance import software_provenance
from cadd_md.structure_contract import (
    PdbStructure,
    read_pdb,
    write_pdb_subset,
    write_record,
    sha256_file,
)
from cadd_md.openbpmd.input_policy import check_reduce_diagnostics
from .config import MinimizeConfig, PreparedAmberMapping
from .inputs import InputComplex, ION_NAMES, read_inputs
from .validation import PreparedComplex, coordinate_mapping, validate_prepared

logger = logging.getLogger(__name__)


class CommandRunner:
    """Retain every external command and its logs, including failed commands."""

    def __init__(self, directory: Path, summary: dict[str, Any], summary_path: Path):
        self.directory, self.summary, self.summary_path = (
            directory,
            summary,
            summary_path,
        )

    def __call__(self, command: list[str], label: str) -> tuple[Path, Path]:
        directory = self.directory / label
        directory.mkdir(parents=True, exist_ok=True)
        executable = shutil.which(command[0])
        if executable is None:
            candidate = Path(sys.prefix) / "bin" / command[0]
            if candidate.is_file():
                executable = str(candidate)
        if executable is None:
            raise RuntimeError(
                f"Required AmberTools executable is unavailable: {command[0]}"
            )
        argv = [executable, *command[1:]]
        entry = {"argv": argv, "working_directory": str(directory), "status": "running"}
        self.summary.setdefault("commands", []).append(entry)
        stdout, stderr = directory / "stdout.log", directory / "stderr.log"
        environment = dict(os.environ)
        binary_dir = Path(executable).resolve().parent
        environment["PATH"] = (
            str(binary_dir) + os.pathsep + environment.get("PATH", os.defpath)
        )
        environment.setdefault("AMBERHOME", str(binary_dir.parent))
        started = time.monotonic()
        logger.info("Amber preparation: starting %s (%s)", label, command[0])
        try:
            with stdout.open("w") as out, stderr.open("w") as err:
                result = subprocess.run(
                    argv,
                    cwd=directory,
                    env=environment,
                    stdout=out,
                    stderr=err,
                    check=False,
                )
            if result.returncode:
                raise RuntimeError(
                    f"{command[0]} failed ({result.returncode}); inspect {stdout} and {stderr}"
                )
            entry["status"] = "completed"
            logger.info("Amber preparation: completed %s in %.1fs", label, time.monotonic() - started)
        except Exception as error:
            entry.update(status="failed", error=str(error))
            raise
        finally:
            write_record(self.summary_path, self.summary)
        return stdout, stderr


def _protein_records(
    config: MinimizeConfig, inputs: InputComplex
) -> tuple[ProteinStateRecord, ProteinLinkRecord]:
    structure = inputs.structure
    if config.protein_states_path is not None:
        states = ProteinStateRecord.model_validate_json(
            config.protein_states_path.read_text()
        )
        links = ProteinLinkRecord.model_validate_json(
            config.protein_links_path.read_text()
        )
        if (states.output_sha256 or states.source_sha256) != structure.source_sha256:
            raise ValueError(
                "Protein-state checksum does not match the input structure"
            )
        validate_heavy_inventory(structure, states)
        validate_protein_links(structure, links)
    else:
        links = detect_protein_links(structure)
        states = plan_protein_states(
            structure,
            states=config.residue_states,
            disulfide_residues=links.disulfide_residue_indices(),
        )
    return states, links


def _automatic(
    config: MinimizeConfig,
    inputs: InputComplex,
    directory: Path,
    summary: dict[str, Any],
    summary_path: Path,
    *,
    protein_forcefield: str = "ff14SB",
    water_forcefield: str = "tip3p",
    solvent_padding_angstrom: float | None = None,
) -> tuple[Path, Path, list[int]]:
    states, links = _protein_records(config, inputs)
    if any(link.kind != "disulfide" for link in links.links):
        raise ValueError("Non-disulfide cross-links require prepared Amber parameters")
    original = inputs.structure
    protein_residues = [i for i, kind in inputs.kinds.items() if kind == "protein"]
    protein_atoms = [
        a.identity.index
        for a in original.atoms
        if a.identity.residue_index in protein_residues
    ]
    protein_input = directory / "protein_input.pdb"
    protein_output = directory / "protein.pdb"
    export = write_pdb_subset(original, protein_input, protein_atoms)
    source = read_pdb(protein_input)
    states, links = remap_protein_records(
        states, links, export_residue_mapping(original.residues, source, export)
    )
    canonicalize_protein_states(
        protein_input, states, report_path=directory / "protein_input.states.json"
    )
    write_protein_links(protein_input, links)
    run = CommandRunner(directory / "commands", summary, summary_path)
    out, err = run(
        ["pdb4amber", "-i", str(protein_input), "-o", str(protein_output)], "pdb4amber"
    )
    check_reduce_diagnostics(
        out.read_text(errors="replace") + err.read_text(errors="replace")
    )
    normalize_pdb4amber_ter_serials(protein_output, directory / "protein_diagnostics")
    # pdb4amber may rename H aliases; supplied coordinates are validated independently.
    states, links = remap_protein_records(
        states, links, unchanged_residue_mapping(source, read_pdb(protein_output))
    )
    canonicalize_protein_states(
        protein_output, states, report_path=directory / "protein_output.states.json"
    )
    write_protein_links(protein_output, links)
    write_record(directory / "protein_states.json", states)
    write_record(directory / "protein_links.json", links)
    lines = [
        f"source leaprc.protein.{protein_forcefield}",
        "source leaprc.gaff2",
        f"source leaprc.water.{water_forcefield}",
        "set default PBRadii mbondi2",
        f"PROT = loadpdb {leap_path(protein_output)}",
    ]
    output_structure = read_pdb(protein_output)
    protein_keys = {
        (r.chain_id, r.number, r.insertion_code): i + 1
        for i, r in enumerate(output_structure.residues)
    }
    # tleap's loadpdb honors the PDB's CONECT records, and an explicit ``bond``
    # command for the same atom pair is then a duplicate bond specification that
    # aborts LEaP. Only request bonds the loaded file does not already carry.
    output_atoms = {
        (residue_key(output_structure.residues[a.identity.residue_index]), a.identity.name): a
        for a in output_structure.atoms
    }
    serialized_bonds = {
        frozenset((first, second)) for first, second, _ in output_structure.bonds
    }
    for link in links.links:
        first_atom = output_atoms[link.first.key()]
        second_atom = output_atoms[link.second.key()]
        if frozenset((first_atom.identity.index, second_atom.identity.index)) in serialized_bonds:
            continue
        a, b = link.first.residue, link.second.residue
        first = protein_keys[(a.chain_id, a.number, a.insertion_code)]
        second = protein_keys[(b.chain_id, b.number, b.insertion_code)]
        lines.append(f"bond PROT.{first}.SG PROT.{second}.SG")
    units, residue_order = ["PROT"], list(protein_residues)
    for residue in original.residues:
        i, kind = residue.index, inputs.kinds[residue.index]
        if kind == "protein":
            continue
        component_dir = directory / f"component_{i}"
        component_dir.mkdir()
        variable = f"C{i}"
        if i in inputs.molecules:
            mol2, frcmod = (
                component_dir / "component.mol2",
                component_dir / "component.frcmod",
            )
            if config.ligand_parameters_path is not None and i == inputs.ligand_residue_index:
                from cadd_md.ligand_parameters.core import apply_ligand_parameters

                mol2, frcmod, evidence = apply_ligand_parameters(
                    config.ligand_parameters_path,
                    inputs.molecules[i],
                    component_dir,
                    residue_name=residue.name,
                )
                summary["physical_model"]["charges"] = (
                    "AM1-BCC (supplied by md/ligand-parameters; charges from the parameter conformer)"
                )
            else:
                evidence = parameterize_gaff2(
                    inputs.molecules[i],
                    sdf_path=component_dir / "authoritative.sdf",
                    mol2_path=mol2,
                    frcmod_path=frcmod,
                    residue_name=residue.name,
                    run=CommandRunner(component_dir / "commands", summary, summary_path),
                    ac_path=component_dir / "commands" / "antechamber" / "ANTECHAMBER_AC.AC",
                    parmchk_forcefield="gaff2",
                    charge_reports=summary.setdefault("charge_validation", []),
                )
            if "ATTN" in frcmod.read_text():
                raise ValueError(
                    f"Component residue {i} has unresolved GAFF2 parameters; "
                    "review parmchk2 diagnostics and supply validated parameters"
                )
            summary.setdefault("generated_parameters", {})[str(i)] = evidence
            write_record(component_dir / "parameterization.json", evidence)
            lines.extend(
                [
                    f"loadamberparams {leap_path(frcmod)}",
                    f"{variable} = loadmol2 {leap_path(mol2)}",
                ]
            )
        elif kind == "ion":
            atom = next(a for a in original.atoms if a.identity.residue_index == i)
            name = ION_NAMES[atom.identity.element]
            charge = -1 if atom.identity.element == "Cl" else 1
            if (
                atom.identity.formal_charge is not None
                and atom.identity.formal_charge != charge
            ):
                raise ValueError(
                    f"Isolated ion residue {i} has a conflicting formal charge"
                )
            lines.extend(
                [
                    f"{variable} = sequence {{ {name} }}",
                    f"set {variable}.1.1 position {{ {' '.join(map(str, atom.xyz))} }}",
                ]
            )
        else:
            path = component_dir / "water.pdb"
            indices = [
                a.identity.index
                for a in original.atoms
                if a.identity.residue_index == i
            ]
            write_pdb_subset(original, path, indices)
            lines.append(f"{variable} = loadpdb {leap_path(path)}")
        units.append(variable)
        residue_order.append(i)
    topology, coordinates = directory / "physical.prmtop", directory / "physical.inpcrd"
    lines.extend(
        [
            f"COMPLEX = combine {{ {' '.join(units)} }}",
            *([f"solvatebox COMPLEX OPCBOX {solvent_padding_angstrom}"]
              if solvent_padding_angstrom is not None else []),
            "check COMPLEX",
            f"saveamberparm COMPLEX {leap_path(topology)} {leap_path(coordinates)}",
            "quit",
            "",
        ]
    )
    leap = directory / "leap.in"
    leap.write_text("\n".join(lines))
    run(["tleap", "-f", str(leap)], "tleap")
    if not topology.is_file() or not coordinates.is_file():
        raise RuntimeError(
            "LEaP did not produce topology/coordinates; inspect retained command logs"
        )
    return topology, coordinates, residue_order


def prepare_complex(config: MinimizeConfig, directory: Path) -> PreparedComplex:
    """Prepare a fully accounted physical system, preserving failure evidence."""
    import openmm
    from openmm import app
    import parmed

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "preparation_summary.json"
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "software": software_provenance(
            [
                *sorted(Path(__file__).parent.glob("*.py")),
                Path(__file__).parent.parent / "amber.py",
                Path(__file__).parent.parent / "charge_normalization.py",
                Path(__file__).parent.parent / "bond_validation.py",
                Path(__file__).parent.parent / "ligand_chemistry.py",
            ]
        ),
        "route": "prepared_amber" if config.amber_topology_path else "automatic",
        "solvation_count": 0,
        "periodic": False,
        "commands": [],
        "physical_model": {
            "protein_forcefield": "ff14SB",
            "small_molecule_forcefield": "GAFF2",
            "charges": "AM1-BCC",
            "implicit_solvent": "OBC2",
            "gb_radii": "mbondi2",
            "solute_dielectric": 1.0,
            "solvent_dielectric": 78.5,
            "salt_concentration_molar": 0.0,
            "surface_area": "ACE",
            "nonbonded_method": "NoCutoff",
        },
        "retained_water_model": "TIP3P as explicit solute in GB; hybrid approximation",
    }
    try:
        inputs = read_inputs(config, directory / "inputs")
        summary["input_files"] = {
            str(path): sha256_file(path)
            for path in (
                config.complex_pdb_path or config.protein_pdb_path,
                config.ligand_path,
                *([config.ligand_parameters_path] if config.ligand_parameters_path else []),
            )
        }
        if config.amber_topology_path is None:
            topology_path, coordinates_path, source_residues = _automatic(
                config, inputs, directory, summary, summary_path
            )
            parm = parmed.load_file(str(topology_path), xyz=str(coordinates_path))
            source_atoms = coordinate_mapping(parm, inputs, source_residues)
        else:
            topology_path, coordinates_path = (
                directory / "physical.prmtop",
                directory / "physical.inpcrd",
            )
            mapping = PreparedAmberMapping.model_validate_json(
                config.amber_mapping_path.read_text()
            )
            if mapping.schema_version != 1:
                raise ValueError("Unsupported Amber mapping schema_version")
            for expected, path in (
                (mapping.input_sha256, config.complex_pdb_path),
                (mapping.topology_sha256, config.amber_topology_path),
                (mapping.coordinates_sha256, config.amber_coordinates_path),
            ):
                if expected != sha256_file(path):
                    raise ValueError(
                        f"Prepared Amber mapping checksum mismatch: {path}"
                    )
            shutil.copyfile(config.amber_topology_path, topology_path)
            shutil.copyfile(config.amber_coordinates_path, coordinates_path)
            parm = parmed.load_file(str(topology_path), xyz=str(coordinates_path))
            source_atoms, source_residues = (
                mapping.input_atom_indices,
                mapping.input_residue_indices,
            )
            summary["physical_model"].update(
                protein_forcefield="supplied Amber parameters",
                small_molecule_forcefield="supplied Amber parameters",
                charges="supplied Amber charges",
                gb_radii="supplied Amber radii",
            )
            summary["retained_water_model"] = (
                "Supplied Amber water parameters as explicit solute in GB; hybrid approximation"
            )
            summary["metal_sites"] = [
                s.model_dump(mode="json") for s in config.metal_sites
            ]
        if getattr(parm, "box", None) is not None:
            raise ValueError(
                "Periodic prepared Amber systems are unsupported; supply a nonperiodic topology"
            )
        structure, ligand_map, validation = validate_prepared(
            parm, inputs, source_atoms, source_residues
        )
        from cadd_md.charge_normalization import validate_generated_amber_charges

        for source_index, evidence in summary.get("generated_parameters", {}).items():
            residue = parm.residues[source_residues.index(int(source_index))]
            validate_generated_amber_charges(residue.atoms, evidence)
        states, links = _protein_records(config, inputs)
        for decision in states.residues:
            ri = source_residues.index(decision.residue.index)
            residue = parm.residues[ri]
            if residue.name != decision.state:
                raise ValueError(
                    f"Amber changed protein protonation at {residue_key(decision.residue)}"
                )
            # OpenMM's Amber reader may collapse variant labels (e.g. ASH to
            # ASP); the validated chemical state remains authoritative for PDB export.
            structure.residues[ri].name = decision.state
            _check_hydrogens(
                decision.state,
                {a.name for a in residue.atoms if a.atomic_number == 1},
                complete=True,
                key=residue_key(decision.residue),
                amber_names=True,
            )
        input_to_prepared = {
            source: i for i, source in enumerate(source_atoms) if source is not None
        }
        input_identity = {
            (
                residue_key(inputs.structure.residues[a.identity.residue_index]),
                a.identity.name,
            ): a.identity.index
            for a in inputs.structure.atoms
        }
        edges = {frozenset((a, b)) for a, b, _ in structure.bonds}
        for link in links.links:
            pair = frozenset(
                input_to_prepared[input_identity[end.key()]]
                for end in (link.first, link.second)
            )
            if pair not in edges:
                raise ValueError("Amber topology lost a recorded protein cross-link")
        summary["validation"] = validation
        # Save restored full-precision coordinates and an identity map for reproducibility.
        positions_nm = np.asarray(parm.coordinates, dtype=float) / 10
        np.save(directory / "prepared_positions_nm.npy", positions_nm)
        app_topology = app.AmberPrmtopFile(str(topology_path))
        _validate_standard_protein_bonds(
            app_topology.topology, structure, inputs, source_residues
        )
        system = app_topology.createSystem(
            nonbondedMethod=app.NoCutoff,
            constraints=None,
            rigidWater=False,
            implicitSolvent=app.OBC2,
            soluteDielectric=1.0,
            solventDielectric=78.5,
            implicitSolventSaltConc=0.0,
            removeCMMotion=False,
            gbsaModel="ACE",
        )
        allowed = {
            "HarmonicBondForce",
            "HarmonicAngleForce",
            "PeriodicTorsionForce",
            "NonbondedForce",
            "CustomGBForce",
            "GBSAOBCForce",
        }
        gb_count = 0
        for force in system.getForces():
            name = type(force).__name__
            if name not in allowed:
                raise ValueError(f"Unsupported physical force type: {name}")
            is_gb = name in {"CustomGBForce", "GBSAOBCForce"}
            force.setForceGroup(1 if is_gb else 0)
            gb_count += int(is_gb)
        if (
            gb_count != 1
            or system.getNumConstraints()
            or system.getNumParticles() != len(structure.atoms)
        ):
            raise ValueError(
                "Physical system violates unconstrained OBC2 atom/force inventory"
            )
        if any(system.isVirtualSite(i) for i in range(system.getNumParticles())):
            raise ValueError("Virtual-site models are unsupported")
        (directory / "physical_system.xml").write_text(
            openmm.XmlSerializer.serialize(system)
        )
        write_record(
            directory / "atom_mapping.json",
            {
                "schema_version": 1,
                "input_atom_indices": source_atoms,
                "input_residue_indices": source_residues,
                "ligand_atom_mapping": ligand_map,
                "input_identity": inputs.structure.manifest().model_dump(mode="json"),
                "prepared_identity": structure.manifest().model_dump(mode="json"),
            },
        )
        write_pdb_subset(
            structure,
            directory / "prepared_complex.pdb",
            list(range(len(structure.atoms))),
        )
        summary.update(
            status="completed",
            component_kinds={i: inputs.kinds[s] for i, s in enumerate(source_residues)},
            topology_sha256=sha256_file(topology_path),
            coordinates_sha256=sha256_file(coordinates_path),
        )
        return PreparedComplex(
            system,
            app_topology.topology,
            positions_nm,
            structure,
            source_atoms,
            source_residues,
            {i: inputs.kinds[s] for i, s in enumerate(source_residues)},
            ligand_map,
            inputs.molecules[inputs.ligand_residue_index],
            summary,
        )
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_record(summary_path, summary)


def _validate_standard_protein_bonds(
    topology: Any,
    structure: PdbStructure,
    inputs: InputComplex,
    source_residues: list[int],
) -> None:
    """Check template connectivity even when a PDB omits standard CONECT records.

    Rebuild only protein chains using original chain boundaries, and use OpenMM's
    canonical atom/residue aliases. Extra declared cross-links are checked above.
    """
    from openmm import app

    expected = app.Topology()
    chains, residues, index_map = {}, {}, {}
    for atom in topology.atoms():
        original = structure.residues[atom.residue.index]
        if inputs.kinds[source_residues[original.index]] != "protein":
            continue
        chain_key = original.chain_index
        if chain_key not in chains:
            chains[chain_key] = expected.addChain(original.chain_id)
        if original.index not in residues:
            residues[original.index] = expected.addResidue(
                atom.residue.name,
                chains[chain_key],
                original.number,
                original.insertion_code,
            )
        added = expected.addAtom(atom.name, atom.element, residues[original.index])
        index_map[added.index] = atom.index
    expected.createStandardBonds()
    actual_edges = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    for a, b in expected.bonds():
        pair = (index_map[a.index], index_map[b.index])
        if frozenset(pair) not in actual_edges:
            raise ValueError(f"Amber topology is missing standard protein bond {pair}")

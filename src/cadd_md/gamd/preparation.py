"""One reviewed explicit-solvent physical model per pilot or replica job."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import hashlib
import json
import shutil

import numpy as np

from .config import GaMDConfig
from .science import stream_seed
from cadd_md.structure_contract import read_pdb, write_record, sha256_file
from cadd_md.provenance import software_provenance


@dataclass
class PreparedSystem:
    """System, exact coordinates and topology with auditable source correspondence."""

    system: Any
    topology: Any
    positions: Any
    summary: dict[str, Any]
    topology_path: Path


def atomic_json(path: Path, value: Any) -> None:
    """Commit a complete JSON record in the destination filesystem."""
    from caddforge.core.filesystem import atomic_write_json

    atomic_write_json(path, value, default=str)


def physical_fingerprint(system: Any, topology: Any) -> str:
    """Hash physical parameters, independently of coordinates, box and force groups."""
    from openmm import XmlSerializer, MonteCarloBarostat, CMMotionRemover
    import xml.etree.ElementTree as ET

    clone = XmlSerializer.deserialize(XmlSerializer.serialize(system))
    for i in reversed(range(clone.getNumForces())):
        if isinstance(clone.getForce(i), (MonteCarloBarostat, CMMotionRemover)):
            clone.removeForce(i)
    root = ET.fromstring(XmlSerializer.serialize(clone))
    box = root.find("PeriodicBoxVectors")
    if box is not None:
        root.remove(box)
    for force in root.findall("./Forces/Force"):
        force.set("forceGroup", "0")
    identity = [
        (a.name, a.element.symbol if a.element else None, a.residue.name) for a in topology.atoms()
    ]
    return hashlib.sha256(ET.tostring(root) + json.dumps(identity).encode()).hexdigest()


def validate_system(system: Any, topology: Any) -> dict[str, Any]:
    """Allow supported physical force forms and verify charges, masses and OPC sites."""
    from openmm import NonbondedForce, ThreeParticleAverageSite
    from openmm import unit

    allowed = {
        "HarmonicBondForce",
        "HarmonicAngleForce",
        "PeriodicTorsionForce",
        "CMAPTorsionForce",
        "NonbondedForce",
        "CMMotionRemover",
    }
    if system.getNumParticles() != topology.getNumAtoms():
        raise ValueError("Topology and System particle counts differ")
    if any(type(f).__name__ not in allowed for f in system.getForces()):
        raise ValueError("Prepared System contains an unsupported force or barostat")
    atoms = list(topology.atoms())
    for i, atom in enumerate(atoms):
        mass = system.getParticleMass(i).value_in_unit(unit.dalton)
        if not np.isfinite(mass) or (mass <= 0 and not system.isVirtualSite(i)):
            raise ValueError("Massless real particle or nonfinite mass")
        if atom.element is not None and atom.element.symbol == "H" and not 1.0 <= mass <= 1.02:
            raise ValueError("Hydrogen mass repartitioning/isotopic H is not supported")
        if system.isVirtualSite(i) and atom.residue.name not in {"WAT", "HOH"}:
            raise ValueError("Only OPC water virtual sites are supported")
    nbs = [f for f in system.getForces() if isinstance(f, NonbondedForce)]
    if len(nbs) != 1 or nbs[0].getNonbondedMethod() != NonbondedForce.PME:
        raise ValueError("Require exactly one PME NonbondedForce")
    nb = nbs[0]
    charge = 0.0
    for i in range(nb.getNumParticles()):
        q, sigma, epsilon = nb.getParticleParameters(i)
        values = [
            q.value_in_unit(unit.elementary_charge),
            sigma.value_in_unit(unit.nanometer),
            epsilon.value_in_unit(unit.kilojoule_per_mole),
        ]
        if not np.isfinite(values).all() or min(values[1:]) < 0:
            raise ValueError("Invalid nonbonded parameters")
        charge += values[0]
    # Amber charge tokens have finite decimal precision. Four-site water residuals
    # accumulate over thousands of residues when ParmEd writes an E16.8 topology.
    # Bound that rounding explicitly; never alter supplied particle charges.
    charge_tolerance = 1e-6 + system.getNumParticles() * 5e-9
    if abs(charge) > charge_tolerance:
        raise ValueError("Prepared system is not neutral within the Amber token-rounding bound")
    constraints = {
        frozenset((i, j)): d.value_in_unit(unit.nanometer)
        for i, j, d in (
            system.getConstraintParameters(k) for k in range(system.getNumConstraints())
        )
    }
    waters = 0
    for residue in topology.residues():
        if residue.name in {"HOH", "WAT"}:
            waters += 1
            indices = [a.index for a in residue.atoms()]
            if len(indices) != 4 or sum(system.isVirtualSite(i) for i in indices) != 1:
                raise ValueError("Every water must have four OPC sites")
            charges = sorted(
                nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                for i in indices
            )
            if not np.allclose(charges, [-1.358284, 0, 0.679142, 0.679142], atol=1e-7, rtol=0):
                raise ValueError("Water charges do not match OPC")
            oxygen = [
                a.index
                for a in residue.atoms()
                if a.element is not None and a.element.symbol == "O"
            ]
            hydrogens = [
                a.index
                for a in residue.atoms()
                if a.element is not None and a.element.symbol == "H"
            ]
            if len(oxygen) != 1 or len(hydrogens) != 2:
                raise ValueError("Invalid OPC atom inventory")
            site_index = next(i for i in indices if system.isVirtualSite(i))
            site = system.getVirtualSite(site_index)
            if not isinstance(site, ThreeParticleAverageSite):
                raise ValueError("OPC requires a three-particle average virtual site")
            weights = {site.getParticle(j): site.getWeight(j) for j in range(3)}
            target = {oxygen[0]: 0.704558781, **{h: 0.1477206095 for h in hydrogens}}
            if set(weights) != set(target) or any(
                abs(weights[i] - target[i]) > 1e-7 for i in target
            ):
                raise ValueError("OPC virtual-site geometry changed")
            for i, j, length in [(oxygen[0], h, 0.087243313) for h in hydrogens] + [
                (hydrogens[0], hydrogens[1], 0.137120510)
            ]:
                if abs(constraints.get(frozenset((i, j)), -1) - length) > 1e-7:
                    raise ValueError("OPC rigid geometry changed")
            for i in indices:
                _, sigma, epsilon = nb.getParticleParameters(i)
                expected_epsilon = 0.890358602 if i == oxygen[0] else 0
                if abs(
                    epsilon.value_in_unit(unit.kilojoule_per_mole) - expected_epsilon
                ) > 1e-7 or (
                    i == oxygen[0] and abs(sigma.value_in_unit(unit.nanometer) - 0.316655208) > 1e-7
                ):
                    raise ValueError("OPC Lennard-Jones parameters changed")
    if not waters:
        raise ValueError("Explicit OPC solvent is required")
    return {
        "particle_count": len(atoms),
        "total_charge_e": charge,
        "charge_rounding_bound_e": charge_tolerance,
        "forces": [type(f).__name__ for f in system.getForces()],
    }


def _inputs(config: GaMDConfig, directory: Path) -> tuple[Any, Any]:
    """Reuse existing component chemistry resolution without implicit-solvent validation."""
    from cadd_md.minimize.inputs import InputComplex, read_inputs
    from cadd_md.protein_states import PROTEIN_NAMES

    config_view = SimpleNamespace(**config.model_dump())
    config_view.ligand_parameters_path = None
    config_view.terminal_oxt = "require"
    config_view.cofactors, config_view.isolated_ion_residue_indices, config_view.metal_sites = (
        [],
        [],
        [],
    )
    if config.ligand_path is not None:
        return read_inputs(config_view, directory), config_view
    structure = read_pdb(config.protein_pdb_path)
    kinds = {}
    for residue in structure.residues:
        if residue.name in PROTEIN_NAMES:
            kinds[residue.index] = "protein"
        elif residue.name in {"HOH", "WAT"}:
            kinds[residue.index] = "water"
        else:
            raise ValueError(f"Unsupported automatic component {residue.name}")
    if "protein" not in kinds.values():
        raise ValueError("Protein atoms are required")
    write_record(directory / "input_identity.json", structure.manifest())
    return InputComplex(structure, kinds, {}, {}, -1), config_view


def prepare_system(config: GaMDConfig, directory: Path, master_seed: int) -> PreparedSystem:
    """Prepare ff19SB/GAFF2/OPC with isolated AmberTools evidence, or validate Amber input."""
    import parmed
    import openmm as mm
    from openmm import app, unit
    from cadd_md.minimize.preparation import _automatic, CommandRunner
    from cadd_md.openbpmd.solvent import add_bulk_ions

    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "commands": [],
        "model": "ff19SB/GAFF2-AM1BCC/OPC",
        "software": software_provenance(
            [*Path(__file__).parent.glob("*.py"), *Path(__file__).parent.glob("vendor/**/*.py")]
        ),
    }
    summary_path = directory / "preparation_summary.json"
    if config.resume and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous.get("status") != "completed":
            raise ValueError(
                "Interrupted preparation requires a fresh run; partial parameter evidence is preserved"
            )
        for filename, digest in previous.get("file_sha256", {}).items():
            if sha256_file(directory / filename) != digest:
                raise ValueError("Prepared input checksum changed: " + filename)
        top = app.AmberPrmtopFile(str(directory / "prepared.prmtop"))
        coords = app.AmberInpcrdFile(str(directory / "prepared.inpcrd"))
        system = mm.XmlSerializer.deserialize((directory / "physical_system.xml").read_text())
        if physical_fingerprint(system, top.topology) != previous["model_hash"]:
            raise ValueError("Prepared physical-system fingerprint changed")
        validate_system(system, top.topology)
        return PreparedSystem(
            system, top.topology, coords.positions, previous, directory / "topology.pdb"
        )
    try:
        inputs, view = _inputs(config, directory / "inputs")
        if config.amber_topology_path is None:
            top, crd, order = _automatic(
                view,
                inputs,
                directory,
                summary,
                summary_path,
                protein_forcefield="ff19SB",
                water_forcefield="opc",
                solvent_padding_angstrom=config.padding_nm * 10,
            )
            parm = parmed.load_file(str(top), xyz=str(crd))
            # LEaP translates the assembly during solvation. Prove that the
            # transformation was a translation only before restoring its frame.
            _map_solute(parm, inputs, order, restore_translation=True)
            run = CommandRunner(directory / "ion_commands", summary, summary_path)
            ion_script = directory / "ions.in"
            from cadd_md.amber import leap_path

            ion_script.write_text(
                "source leaprc.water.opc\nS=sequence { Na+ }\nC=sequence { Cl- }\n"
                f'saveamberparm S {leap_path(directory / "sodium.prmtop")} {leap_path(directory / "sodium.inpcrd")}\n'
                f'saveamberparm C {leap_path(directory / "chloride.prmtop")} {leap_path(directory / "chloride.inpcrd")}\nquit\n'
            )
            run(["tleap", "-f", str(ion_script)], "ions")
            sodium = parmed.load_file(
                str(directory / "sodium.prmtop"), xyz=str(directory / "sodium.inpcrd")
            )
            chloride = parmed.load_file(
                str(directory / "chloride.prmtop"), xyz=str(directory / "chloride.inpcrd")
            )
            parm, summary["ions"] = add_bulk_ions(
                parm,
                first_bulk_residue=len(order),
                sodium=sodium,
                chloride=chloride,
                ionic_strength_molar=config.salt_molar,
                water_atom_numbers=(0, 1, 1, 8),
                placement_seed=stream_seed(master_seed, "chemistry/ions"),
            )
            top, crd = directory / "prepared.prmtop", directory / "prepared.inpcrd"
            parm.save(str(top), overwrite=False)
            parm.save(str(crd), overwrite=False)
            mapping = _map_solute(parm, inputs, order, restore_translation=False)
        else:
            top, crd = directory / "prepared.prmtop", directory / "prepared.inpcrd"
            shutil.copyfile(config.amber_topology_path, top)
            shutil.copyfile(config.amber_coordinates_path, crd)
            mapping = json.loads(config.amber_mapping_path.read_text())
            if (
                mapping.get("input_sha256") != inputs.structure.source_sha256
                or mapping.get("topology_sha256") != sha256_file(top)
                or mapping.get("coordinates_sha256") != sha256_file(crd)
            ):
                raise ValueError("Prepared mapping checksums do not match inputs")
            if mapping.get("model") != summary["model"]:
                raise ValueError("Prepared mapping must declare ff19SB/GAFF2-AM1BCC/OPC")
            parm = parmed.load_file(str(top), xyz=str(crd))
            order = mapping["input_residue_indices"]
            actual = _map_solute(parm, inputs, order, restore_translation=False)
            if actual["input_atom_indices"] != mapping["input_atom_indices"]:
                raise ValueError("Prepared mapping disagrees with the actual atom correspondence")
        prmtop, inpcrd = app.AmberPrmtopFile(str(top)), app.AmberInpcrdFile(str(crd))
        if inpcrd.boxVectors is None:
            raise ValueError("Prepared Amber coordinates require a periodic box")
        system = prmtop.createSystem(
            nonbondedMethod=app.PME,
            nonbondedCutoff=config.cutoff_nm * unit.nanometer,
            constraints=app.HBonds,
            rigidWater=True,
            ewaldErrorTolerance=config.ewald_tolerance,
        )
        system.setDefaultPeriodicBoxVectors(*inpcrd.boxVectors)
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setUseSwitchingFunction(True)
                force.setSwitchingDistance(config.switch_nm * unit.nanometer)
                force.setUseDispersionCorrection(True)
        summary["validation"] = validate_system(system, prmtop.topology)
        mapping.update(
            model=summary["model"],
            input_sha256=inputs.structure.source_sha256,
            topology_sha256=sha256_file(top),
            coordinates_sha256=sha256_file(crd),
        )
        atomic_json(directory / "atom_mapping.json", mapping)
        topology_path = directory / "topology.pdb"
        with topology_path.open("w") as handle:
            app.PDBFile.writeFile(prmtop.topology, inpcrd.positions, handle, keepIds=True)
        (directory / "physical_system.xml").write_text(mm.XmlSerializer.serialize(system))
        summary.update(
            status="completed",
            model_hash=physical_fingerprint(system, prmtop.topology),
            solute_indices=[
                i
                for i, a in enumerate(prmtop.topology.atoms())
                if a.residue.name not in {"WAT", "HOH", "Na+", "Cl-", "NA", "CL"}
            ],
            topology_sha256=sha256_file(topology_path),
        )
        from cadd_md.protein_states import PROTEIN_NAMES

        summary["ligand_indices"] = [
            a.index for a in prmtop.topology.atoms()
            if a.residue.index < len(order) and order[a.residue.index] == inputs.ligand_residue_index
        ]
        summary["protein_indices"] = [
            a.index for a in prmtop.topology.atoms() if a.residue.name in PROTEIN_NAMES
        ]
        summary["file_sha256"] = {
            name: sha256_file(directory / name)
            for name in (
                "prepared.prmtop",
                "prepared.inpcrd",
                "physical_system.xml",
                "topology.pdb",
                "atom_mapping.json",
            )
        }
        return PreparedSystem(system, prmtop.topology, inpcrd.positions, summary, topology_path)
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json(summary_path, summary)


def _map_solute(
    parm: Any, inputs: Any, order: list[int], *, restore_translation: bool
) -> dict[str, Any]:
    """Prove supplied atom/ligand correspondence; account explicitly for additions."""
    from rdkit import Chem

    if len(order) != len(inputs.structure.residues) or sorted(order) != list(range(len(order))):
        raise ValueError("Solute residue correspondence is not a bijection")
    xyz = np.asarray(parm.coordinates, dtype=float)
    differences, pairs = [], []
    source_map = [None] * len(parm.atoms)
    for ri, source in enumerate(order):
        residue = parm.residues[ri]
        expected = [a for a in inputs.structure.atoms if a.identity.residue_index == source]
        actual = {a.name: a for a in residue.atoms}
        is_water = inputs.kinds[source] == "water"
        if len(actual) != len(residue.atoms):
            raise ValueError("Duplicate prepared atom names")
        molecule = inputs.molecules.get(source)
        if molecule is not None:
            # Authoritative ligand mapping includes template-added hydrogens.
            coords = molecule.GetConformer().GetPositions()
            for index, atom in enumerate(residue.atoms):
                candidates = [
                    a.GetIdx()
                    for a in molecule.GetAtoms()
                    if a.GetAtomicNum() == atom.atomic_number
                ]
                if not candidates:
                    raise ValueError("Prepared ligand has an unexpected element")
            if len(residue.atoms) != molecule.GetNumAtoms():
                raise ValueError("Prepared ligand inventory changed")
        for atom in expected:
            # GAFF2 names are generated; map the supplied ligand using its
            # authoritative graph map and nearest common translated coordinates.
            if molecule is not None:
                # A common translation is inferred from protein atoms first.
                translation = np.mean(differences, axis=0) if differences else np.zeros(3)
                candidates = [
                    a
                    for a in residue.atoms
                    if a.atomic_number
                    == Chem.GetPeriodicTable().GetAtomicNumber(atom.identity.element)
                    and np.linalg.norm(xyz[a.idx] - translation - np.asarray(atom.xyz)) < 0.002
                ]
                if len(candidates) != 1:
                    raise ValueError("Ambiguous or moved prepared ligand atom")
                target = candidates[0]
            else:
                target = actual.get(atom.identity.name)
                if target is None:
                    raise ValueError(f"Missing supplied atom {atom.identity.name}")
            if target.atomic_number != Chem.GetPeriodicTable().GetAtomicNumber(
                atom.identity.element
            ):
                raise ValueError("Prepared atom element changed")
            source_map[target.idx] = atom.identity.index
            if not is_water or target.atomic_number == 8:
                differences.append(xyz[target.idx] - np.asarray(atom.xyz))
                pairs.append((target.idx, np.asarray(atom.xyz)))
        for atom in residue.atoms:
            if source_map[atom.idx] is None and atom.atomic_number not in (
                {0, 1} if is_water else {1}
            ):
                raise ValueError("Preparation added an unreviewed solute heavy atom")
        if molecule is not None:
            # Construct graph correspondence by common translated coordinates;
            # compare mapped bonds and final formal-charge sum.
            translation = np.mean(differences, axis=0)
            mapping = {}
            for atom in residue.atoms:
                matches = [
                    i
                    for i, a in enumerate(molecule.GetAtoms())
                    if a.GetAtomicNum() == atom.atomic_number
                    and np.linalg.norm(xyz[atom.idx] - translation - coords[i]) < 0.002
                ]
                if len(matches) != 1:
                    raise ValueError("Prepared ligand mapping is ambiguous")
                mapping[atom.idx] = matches[0]
            observed = {
                frozenset((mapping[b.atom1.idx], mapping[b.atom2.idx]))
                for b in parm.bonds
                if b.atom1.idx in mapping and b.atom2.idx in mapping
            }
            expected_bonds = {
                frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in molecule.GetBonds()
            }
            if observed != expected_bonds or len(set(mapping.values())) != len(mapping):
                raise ValueError("Prepared ligand connectivity changed")
            if any((b.atom1.idx in mapping) != (b.atom2.idx in mapping) for b in parm.bonds):
                raise ValueError("Covalent ligands are unsupported")
            charge = sum(a.charge for a in residue.atoms)
            if (
                abs(charge - sum(a.GetFormalCharge() for a in molecule.GetAtoms()))
                > 1e-6 + len(residue.atoms) * 5e-9
            ):
                raise ValueError("Prepared ligand charge changed")
    translation = np.mean(differences, axis=0) if restore_translation else np.zeros(3)
    if (
        not differences
        or np.max(np.linalg.norm(np.asarray(differences) - translation, axis=1)) > 0.002
    ):
        raise ValueError("Preparation changed supplied solute coordinates beyond a translation")
    if restore_translation:
        parm.coordinates = xyz - translation
    supplied = [i for i in source_map if i is not None]
    if sorted(supplied) != list(range(len(inputs.structure.atoms))):
        raise ValueError("Input atoms are not covered exactly once")
    return {
        "schema_version": 1,
        "input_atom_indices": source_map,
        "input_residue_indices": order,
        "added_particles": [
            {
                "index": a.idx,
                "role": (
                    "solvent_or_ion"
                    if a.residue.idx >= len(order)
                    else "virtual_site" if a.atomic_number == 0 else "hydrogen"
                ),
            }
            for a in parm.atoms
            if source_map[a.idx] is None
        ],
    }

"""Complete and validate a bound ligand without consulting template coordinates."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .ligand_binding import (
    BoundTemplate,
    MAX_MAPPINGS,
    COVALENT_RADIUS_FACTOR,
    bind_template,
    _element_number,
    _source_index,
)
from .ligand_chemistry import (
    load_authoritative_ligand,
    map_ligand_molecule,
    validate_ligand_stereochemistry,
)
from .structure_contract import PdbStructure, sha256_file, write_record


def _hydrogen_maps(
    binding: BoundTemplate, structure: PdbStructure, heavy_map: dict[int, int]
) -> Iterator[dict[int, int]]:
    """Enumerate parent/isotope assignments, collapsing equivalent H permutations."""
    from rdkit import Chem

    molecule = binding.molecule
    hydrogens = [i for i in binding.ligand_indices if i not in heavy_map]
    slots: dict[int, list[int]] = {}
    for p, t in heavy_map.items():
        slots[p] = [
            a.GetIdx()
            for a in molecule.GetAtomWithIdx(t).GetNeighbors()
            if a.GetAtomicNum() == 1
        ]
    if len(hydrogens) > sum(map(len, slots.values())):
        raise ValueError("Complex ligand has excess hydrogens for template protonation")
    table = Chem.GetPeriodicTable()
    options: dict[int, list[tuple[int, int]]] = {}
    for h in hydrogens:
        atom = structure.atoms[h]
        isotope = {"D": 2, "T": 3}.get(atom.identity.element, 0)
        required = {
            next(iter(edge - {h})) for edge in binding.supplied_bonds if h in edge
        }
        choices = []
        for p, available in slots.items():
            if required and required != {p}:
                continue
            distance = np.linalg.norm(np.array(atom.xyz) - structure.atoms[p].xyz)
            limit = COVALENT_RADIUS_FACTOR * (
                table.GetRcovalent(1)
                + table.GetRcovalent(
                    _element_number(structure.atoms[p].identity.element)
                )
            )
            if not 0.4 < distance <= limit:
                continue
            for t in available:
                target = molecule.GetAtomWithIdx(t)
                if h in binding.explicit_pairs and binding.explicit_pairs[h] != t:
                    continue
                if target.GetIsotope() != isotope and (
                    isotope != 0 or h not in binding.explicit_pairs
                ):
                    continue
                if (
                    atom.identity.formal_charge is not None
                    and atom.identity.formal_charge != target.GetFormalCharge()
                ):
                    continue
                choices.append((p, t))
        if not choices:
            raise ValueError(
                "Supplied hydrogen conflicts with template attachment, isotope, protonation or geometry"
            )
        options[h] = choices
    order = sorted(hydrogens, key=lambda h: (len(options[h]), h))
    reserved = {t: h for h, t in binding.explicit_pairs.items() if h in hydrogens}
    used = set(heavy_map.values())
    current = dict(heavy_map)

    visited = 0

    def visit(depth: int) -> Iterator[dict[int, int]]:
        nonlocal visited
        visited += 1
        if visited > MAX_MAPPINGS * max(1, len(order)):
            raise ValueError(
                "Hydrogen assignment search exceeds limit; provide ligand_atom_map_path"
            )
        if depth == len(order):
            yield dict(current)
            return
        h = order[depth]
        equivalent = set()
        for parent, t in options[h]:
            if t in used or (t in reserved and reserved[t] != h):
                continue
            key = (parent, molecule.GetAtomWithIdx(t).GetIsotope())
            if key in equivalent:
                continue
            equivalent.add(key)
            used.add(t)
            current[h] = t
            yield from visit(depth + 1)
            del current[h]
            used.remove(t)

    yield from visit(0)


def _construct_pose(
    binding: BoundTemplate, structure: PdbStructure, mapping: dict[int, int]
) -> Any:
    """Retain supplied atom positions, then add only missing H using bound geometry."""
    from rdkit import Chem

    molecule = Chem.Mol(binding.molecule)
    reverse = {t: p for p, t in mapping.items()}
    # Supplied atoms first in original complex order; missing H last.
    order = [mapping[p] for p in sorted(mapping)]
    missing = sorted(
        set(range(molecule.GetNumAtoms())) - set(order),
        key=lambda t: (
            next(a.GetIdx() for a in molecule.GetAtomWithIdx(t).GetNeighbors()),
            molecule.GetAtomWithIdx(t).GetIsotope(),
            t,
        ),
    )
    molecule = Chem.RenumberAtoms(molecule, order + missing)
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    conformer.Set3D(True)
    for index, original in enumerate(order + missing):
        atom = molecule.GetAtomWithIdx(index)
        atom.SetAtomMapNum(0)
        if original in reverse:
            p = reverse[original]
            atom.SetIntProp("_binding_complex_index", p)
            conformer.SetAtomPosition(index, structure.atoms[p].xyz)
            # RemoveHs can preserve mapped supplied hydrogens while correctly
            # adjusting chiral tags for the hydrogens it removes.
            if atom.GetAtomicNum() == 1:
                atom.SetAtomMapNum(index + 1)
    molecule.AddConformer(conformer)
    parameters = Chem.RemoveHsParameters()
    parameters.removeMapped = False
    parameters.removeAndTrackIsotopes = True
    partial = Chem.RemoveHs(molecule, parameters)
    result = Chem.AddHs(partial, addCoords=True)
    for atom in result.GetAtoms():
        atom.SetAtomMapNum(0)
    # Reattach original-template lineage to newly generated hydrogens.
    remaining: dict[tuple[int, int], list[int | None]] = {}
    for t in missing:
        atom = binding.molecule.GetAtomWithIdx(t)
        parent = atom.GetNeighbors()[0].GetIdx()
        remaining.setdefault((reverse[parent], atom.GetIsotope()), []).append(
            _source_index(atom)
        )
    for atom in result.GetAtoms():
        if atom.HasProp("_binding_complex_index"):
            continue
        parent = atom.GetNeighbors()[0].GetIntProp("_binding_complex_index")
        key = (parent, atom.GetIsotope())
        if key not in remaining or not remaining[key]:
            raise ValueError(
                "Hydrogen generation changed template isotope or hydrogen inventory"
            )
        source = remaining[key].pop(0)
        if source is not None:
            atom.SetIntProp("_binding_source_index", source)
    if result.GetNumAtoms() != binding.molecule.GetNumAtoms() or any(
        remaining.values()
    ):
        raise ValueError("Hydrogen generation changed template atom inventory")
    xyz = result.GetConformer().GetPositions()
    if not np.isfinite(xyz).all():
        raise ValueError("Hydrogen placement produced non-finite coordinates")
    for atom in result.GetAtoms():
        if atom.HasProp("_binding_complex_index"):
            original = structure.atoms[atom.GetIntProp("_binding_complex_index")]
            if not np.allclose(xyz[atom.GetIdx()], original.xyz, rtol=0, atol=1e-6):
                raise ValueError("Ligand preparation moved a supplied atom")
    table = Chem.GetPeriodicTable()
    for bond in result.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        length = np.linalg.norm(xyz[a.GetIdx()] - xyz[b.GetIdx()])
        limit = COVALENT_RADIUS_FACTOR * (
            table.GetRcovalent(a.GetAtomicNum()) + table.GetRcovalent(b.GetAtomicNum())
        )
        if not 0.4 < length <= limit:
            raise ValueError("Resolved ligand has invalid bonded geometry")
    validate_ligand_stereochemistry(result)
    return result


def _chemical_signature(molecule: Any) -> str:
    """Compare chemistry on fixed pose atom identities, including resonance equivalence."""
    from rdkit import Chem

    labeled = Chem.Mol(molecule)
    for atom in labeled.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    supplier = Chem.ResonanceMolSupplier(labeled, maxStructs=MAX_MAPPINGS + 1)
    if len(supplier) > MAX_MAPPINGS:
        raise ValueError(
            "Resonance enumeration limit exceeded; ligand chemistry cannot be certified"
        )
    signatures = []
    for resonance in supplier:
        resonance = Chem.Mol(resonance)
        Chem.SanitizeMol(resonance)
        Chem.AssignStereochemistry(resonance, cleanIt=True, force=True)
        atoms = [
            (
                a.GetAtomicNum(),
                a.GetIsotope(),
                a.GetFormalCharge(),
                a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "",
            )
            for a in resonance.GetAtoms()
        ]
        bonds = sorted(
            (
                min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                "aromatic" if b.GetIsAromatic() else str(b.GetBondType()),
                str(b.GetStereo()),
            )
            for b in resonance.GetBonds()
        )
        signatures.append(repr((atoms, bonds)))
    return min(signatures)


def resolve_ligand(
    template_path: Path,
    structure: PdbStructure,
    ligand_resname: str,
    output_dir: Path,
    *,
    atom_map_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Persist complete pose chemistry and an actionable report on every outcome."""
    from rdkit import Chem

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "ligand_binding.json"
    resolved_path = output_dir / "resolved_ligand.sdf"
    report: dict[str, Any] = {
        "schema_version": 1,
        "policy_version": 1,
        "status": "running",
        "complex_sha256": structure.source_sha256,
        "coordinate_source": "complex",
        "stage": "template_and_heavy_atom_mapping",
    }
    try:
        report["template_sha256"] = sha256_file(template_path)
        if atom_map_path is not None:
            report["atom_map_sha256"] = sha256_file(atom_map_path)
        binding = bind_template(
            template_path, structure, ligand_resname, atom_map_path=atom_map_path
        )
        report.update(
            heavy_mapping_candidates=len(binding.mappings),
            inferred_connectivity=binding.inferred_connectivity,
        )
        report["stage"] = "hydrogen_placement_and_stereochemistry"
        signatures = set()
        successful: list[tuple[str, Any]] = []
        failures = []
        count = 0
        for mapping in binding.mappings:
            try:
                assignments_before = count
                for complete in _hydrogen_maps(binding, structure, mapping):
                    count += 1
                    if count > MAX_MAPPINGS:
                        raise ValueError(
                            f"Ligand mapping exceeds {MAX_MAPPINGS} hydrogen assignments; provide explicit connectivity or ligand_atom_map_path"
                        )
                    try:
                        molecule = _construct_pose(binding, structure, complete)
                    except ValueError as error:
                        failures.append(str(error))
                        continue
                    signature = _chemical_signature(molecule)
                    signatures.add(signature)
                    if len(signatures) > 1:
                        raise ValueError(
                            "Ambiguous ligand mapping produces different chemical interpretations; provide ligand_atom_map_path or explicit ligand connectivity"
                        )
                    # Select a representation by pose-ordered chemistry, not source
                    # template atom order. Keep only the best candidate in memory.
                    key = repr(
                        [
                            (a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
                            for a in molecule.GetAtoms()
                        ]
                    ) + repr(
                        sorted(
                            (
                                min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                                max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                                str(b.GetBondType()),
                            )
                            for b in molecule.GetBonds()
                        )
                    )
                    if not successful or key < successful[0][0]:
                        successful = [(key, molecule)]
                if count == assignments_before:
                    failures.append(
                        "Supplied hydrogens cannot be assigned one-to-one to template attachment sites"
                    )
            except ValueError as error:
                if (
                    "Ambiguous ligand" in str(error)
                    or "exceeds" in str(error)
                    or "enumeration limit" in str(error)
                ):
                    raise
                failures.append(str(error))
        if not successful:
            raise ValueError(
                "No complete ligand assignment passed validation: "
                + "; ".join(dict.fromkeys(failures[:5]))
            )
        molecule = successful[0][1]
        # Atom renumbering may discard molecule-level SDF properties. Carry
        # user provenance and the title across pose reconstruction explicitly.
        for name in binding.molecule.GetPropNames(includePrivate=False, includeComputed=False):
            molecule.SetProp(name, binding.molecule.GetProp(name))
        if binding.molecule.HasProp("_Name"):
            molecule.SetProp("_Name", binding.molecule.GetProp("_Name"))
        report.update(
            stage="serialization",
            candidate_assignments=count,
            equivalent_chemical_interpretations=len(signatures),
            complex_atom_mapping={
                a.GetIntProp("_binding_complex_index"): a.GetIdx()
                for a in molecule.GetAtoms()
                if a.HasProp("_binding_complex_index")
            },
            original_template_atom_mapping={
                a.GetIdx(): _source_index(a) for a in molecule.GetAtoms()
            },
            preserved_hydrogens=sum(
                a.GetAtomicNum() == 1 and a.HasProp("_binding_complex_index")
                for a in molecule.GetAtoms()
            ),
            generated_hydrogens=sum(
                a.GetAtomicNum() == 1 and not a.HasProp("_binding_complex_index")
                for a in molecule.GetAtoms()
            ),
            formal_charge=sum(a.GetFormalCharge() for a in molecule.GetAtoms()),
            heavy_atom_max_displacement_angstrom=0.0,
        )
        temporary = resolved_path.with_suffix(".tmp.sdf")
        writer = Chem.SDWriter(str(temporary))
        try:
            writer.write(molecule)
        finally:
            writer.close()
        persisted = load_authoritative_ligand(temporary)
        map_ligand_molecule(molecule, persisted)
        temporary.replace(resolved_path)
        report.update(
            status="completed",
            stage="completed",
            resolved_ligand_file=resolved_path.name,
            resolved_ligand_sha256=sha256_file(resolved_path),
        )
        return persisted, report
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_record(report_path, report)

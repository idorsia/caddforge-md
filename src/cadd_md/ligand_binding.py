"""Bind template chemistry to an independently positioned, generated or supplied pose.

Template coordinates never participate in atom matching or hydrogen placement.
The strict same-frame checks in ligand_chemistry remain the downstream contract.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, StrictInt

from .structure_contract import ContractRecord, PdbStructure, sha256_file

MAX_MAPPINGS = 4096
COVALENT_RADIUS_FACTOR = 1.3


class AtomMapPair(ContractRecord):
    complex_atom_serial: StrictInt = Field(gt=0)
    template_atom_index: StrictInt = Field(ge=0)


class ExplicitLigandMap(ContractRecord):
    schema_version: Literal[1] = 1
    complex_sha256: str
    template_sha256: str
    atom_pairs: list[AtomMapPair]


def validate_map_inputs(path: Path, complex_path: Path, template: Path) -> None:
    """Check explicit serial correspondence before dispatch without generating poses."""
    from caddforge.core.compression import materialize_uncompressed

    with materialize_uncompressed(path) as data:
        record = ExplicitLigandMap.model_validate_json(data.read_bytes())
    pairs = record.atom_pairs
    if not pairs or len({p.complex_atom_serial for p in pairs}) != len(pairs) or len(
        {p.template_atom_index for p in pairs}
    ) != len(pairs):
        raise ValueError("Explicit ligand atom map must be nonempty and one-to-one")
    for source, expected in (
        (complex_path, record.complex_sha256),
        (template, record.template_sha256),
    ):
        with materialize_uncompressed(source) as plain:
            if sha256_file(plain) != expected:
                raise ValueError("Explicit ligand atom-map checksum does not match its inputs")


@dataclass
class BoundTemplate:
    molecule: Any
    source_sha256: str
    # Complex atom indices -> original explicit-H-normalized template indices.
    mappings: list[dict[int, int]]
    ligand_indices: list[int]
    supplied_bonds: set[frozenset[int]]
    explicit_pairs: dict[int, int]
    inferred_connectivity: bool


def load_chemistry_template(path: Path) -> Any:
    """Read chemistry independently of 2D/3D pose; retain original atom lineage."""
    from rdkit import Chem

    suffix = path.suffix.lower()
    if suffix in {".sdf", ".sd"}:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
        if len(supplier) != 1 or supplier[0] is None:
            raise ValueError("Ligand template must contain exactly one readable molecule")
        molecule = supplier[0]
    elif suffix == ".mol":
        molecule = Chem.MolFromMolFile(str(path), removeHs=False)
    elif suffix == ".mol2":
        molecule = Chem.MolFromMol2File(str(path), removeHs=False)
    else:
        raise ValueError("Ligand template requires SDF, MOL, or MOL2 chemistry")
    if molecule is None:
        raise ValueError("Ligand template must contain exactly one readable molecule")
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("Ligand template must be one connected molecule")
    if not any(a.GetAtomicNum() > 1 for a in molecule.GetAtoms()):
        raise ValueError("Ligand template needs at least one heavy atom")
    if any(a.GetNumRadicalElectrons() for a in molecule.GetAtoms()):
        raise ValueError("Radical ligands are unsupported")
    for stereo in Chem.FindPotentialStereo(molecule):
        if str(stereo.specified) != "Specified":
            raise ValueError(
                "Ligand template has undefined stereochemistry; specify the intended isomer"
            )
    for atom in molecule.GetAtoms():
        atom.SetIntProp("_binding_source_index", atom.GetIdx())
        atom.SetAtomMapNum(0)
    molecule.RemoveAllConformers()
    return Chem.AddHs(molecule)


def _element_number(symbol: str) -> int:
    from rdkit import Chem

    if symbol in {"D", "T"}:
        return 1
    try:
        value = Chem.GetPeriodicTable().GetAtomicNumber(symbol)
    except RuntimeError as error:
        raise ValueError(
            f"Unsupported PDB element {symbol!r}; check element columns"
        ) from error
    if value <= 0:
        raise ValueError(f"Unsupported PDB element {symbol!r}")
    return value


def _source_index(atom: Any) -> int | None:
    return (
        atom.GetIntProp("_binding_source_index")
        if atom.HasProp("_binding_source_index")
        else None
    )


def bind_template(
    template_path: Path,
    structure: PdbStructure,
    ligand_resname: str,
    *,
    atom_map_path: Path | None = None,
) -> BoundTemplate:
    """Enumerate bounded heavy-atom correspondences using only complex geometry."""
    from rdkit import Chem

    molecule = load_chemistry_template(template_path)
    residues = [r.index for r in structure.residues if r.name == ligand_resname]
    if len(residues) != 1:
        raise ValueError(
            f"Expected exactly one ligand residue {ligand_resname}, found {len(residues)}"
        )
    indices = [
        a.identity.index
        for a in structure.atoms
        if a.identity.residue_index == residues[0]
    ]
    selected = set(indices)
    bonds = set()
    for first, second, _ in structure.bonds:
        if (first in selected) != (second in selected):
            raise ValueError(
                "Covalent ligand attachments require coupled parameterization"
            )
        if first in selected:
            bonds.add(frozenset((first, second)))
    heavy = [
        i for i in indices if _element_number(structure.atoms[i].identity.element) > 1
    ]
    template_heavy = [a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() > 1]
    if Counter(
        _element_number(structure.atoms[i].identity.element) for i in heavy
    ) != Counter(molecule.GetAtomWithIdx(i).GetAtomicNum() for i in template_heavy):
        raise ValueError(
            "Complex/template ligand heavy-atom inventories differ; missing or extra atoms cannot be repaired"
        )
    explicit: dict[int, int] = {}
    if atom_map_path is not None:
        record = ExplicitLigandMap.model_validate_json(atom_map_path.read_text())
        if (
            record.complex_sha256 != structure.source_sha256
            or record.template_sha256 != sha256_file(template_path)
        ):
            raise ValueError(
                "Explicit ligand atom-map checksum does not match its inputs"
            )
        serials = {structure.atoms[i].serial: i for i in indices}
        original = {
            _source_index(a): a.GetIdx()
            for a in molecule.GetAtoms()
            if _source_index(a) is not None
        }
        for pair in record.atom_pairs:
            if (
                pair.complex_atom_serial not in serials
                or pair.template_atom_index not in original
            ):
                raise ValueError(
                    "Explicit atom map refers to an absent ligand/template atom"
                )
            source, target = (
                serials[pair.complex_atom_serial],
                original[pair.template_atom_index],
            )
            if source in explicit or target in explicit.values():
                raise ValueError("Explicit ligand atom map must be one-to-one")
            if (
                _element_number(structure.atoms[source].identity.element)
                != molecule.GetAtomWithIdx(target).GetAtomicNum()
            ):
                raise ValueError(
                    "Explicit ligand atom map contradicts element identity"
                )
            explicit[source] = target
        if not set(heavy) <= set(explicit) or {explicit[i] for i in heavy} != set(
            template_heavy
        ):
            raise ValueError("Explicit ligand atom map must cover every heavy atom")

    xyz = np.array([structure.atoms[i].xyz for i in heavy])
    table = Chem.GetPeriodicTable()
    radii = np.array(
        [
            table.GetRcovalent(_element_number(structure.atoms[i].identity.element))
            for i in heavy
        ]
    )
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    proximity = (
        distances <= COVALENT_RADIUS_FACTOR * (radii[:, None] + radii[None, :])
    ) & (distances > 0.4)
    observed = Chem.RWMol()
    for i in heavy:
        observed.AddAtom(
            Chem.Atom(_element_number(structure.atoms[i].identity.element))
        )
    for first in range(len(heavy)):
        for second in range(first):
            if proximity[first, second]:
                observed.AddBond(first, second, Chem.BondType.SINGLE)
    observed = observed.GetMol()
    observed.UpdatePropertyCache(strict=False)
    query = Chem.RWMol()
    for i in template_heavy:
        query.AddAtom(
            Chem.AtomFromSmarts(f"[#{molecule.GetAtomWithIdx(i).GetAtomicNum()}]")
        )
    local = {i: n for n, i in enumerate(template_heavy)}
    template_edges = set()
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if first in local and second in local:
            query.AddBond(local[first], local[second], Chem.BondType.SINGLE)
            query.ReplaceBond(query.GetNumBonds() - 1, Chem.BondFromSmarts("~"))
            template_edges.add(frozenset((first, second)))
    if explicit:
        candidates = [
            tuple(
                heavy.index(next(i for i in heavy if explicit[i] == t))
                for t in template_heavy
            )
        ]
    else:
        candidates = observed.GetSubstructMatches(
            query.GetMol(), uniquify=False, maxMatches=MAX_MAPPINGS + 1
        )
        if len(candidates) > MAX_MAPPINGS:
            raise ValueError(
                f"Ligand mapping exceeds {MAX_MAPPINGS} candidates; provide ligand_atom_map_path"
            )
    maps = []
    supplied_heavy = {b for b in bonds if b <= set(heavy)}
    for candidate in candidates:
        mapping = {heavy[p]: template_heavy[t] for t, p in enumerate(candidate)}
        reverse = {t: p for p, t in mapping.items()}
        mapped_edges = {frozenset(reverse[t] for t in edge) for edge in template_edges}
        if not supplied_heavy <= mapped_edges:
            continue
        if any(
            not proximity[heavy.index(a), heavy.index(b)]
            for a, b in (tuple(e) for e in mapped_edges)
        ):
            continue
        if any(
            structure.atoms[p].identity.formal_charge is not None
            and structure.atoms[p].identity.formal_charge
            != molecule.GetAtomWithIdx(t).GetFormalCharge()
            for p, t in mapping.items()
        ):
            continue
        maps.append(mapping)
    if not maps:
        raise ValueError(
            "No chemically consistent heavy-atom mapping satisfies complex geometry, connectivity and charge evidence"
        )
    return BoundTemplate(
        molecule,
        sha256_file(template_path),
        maps,
        indices,
        bonds,
        explicit,
        len(supplied_heavy) < len(template_edges),
    )

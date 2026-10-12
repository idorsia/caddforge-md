"""Authoritative ligand chemistry and same-frame coordinate/parameter checks."""

from __future__ import annotations

from math import fsum
from pathlib import Path
from typing import Any

import numpy as np

from .structure_contract import ContractRecord, PdbStructure, sha256_file, write_record

COORDINATE_TOLERANCE_ANGSTROM = 0.002
CHARGE_TOLERANCE_E = 0.001


class LigandEvidence(ContractRecord):
    source_sha256: str
    canonical_smiles: str
    formal_charge: int
    atom_count: int
    explicit_hydrogen_count: int
    # Original complex topology index -> authoritative molecule atom index.
    complex_atom_mapping: dict[int, int]
    coordinate_tolerance_angstrom: float = COORDINATE_TOLERANCE_ANGSTROM


def load_authoritative_ligand(path: Path) -> Any:
    """Require one complete, explicitly hydrogenated 3D molecular graph."""
    from rdkit import Chem

    suffix = path.suffix.lower()
    if suffix in {".sdf", ".sd"}:
        supplier = Chem.SDMolSupplier(str(path), removeHs=False)
        if len(supplier) != 1:
            raise ValueError("Authoritative ligand must contain exactly one molecule")
        molecule = supplier[0]
    elif suffix == ".mol":
        molecule = Chem.MolFromMolFile(str(path), removeHs=False)
    elif suffix == ".mol2":
        molecule = Chem.MolFromMol2File(str(path), removeHs=False)
    else:
        raise ValueError(
            "Authoritative ligand chemistry requires SDF, MOL, or MOL2; PDB-only ligand perception is unsupported"
        )
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError(
            "Authoritative ligand must be one readable connected molecular graph"
        )
    if molecule.GetNumConformers() != 1 or not molecule.GetConformer().Is3D():
        raise ValueError("Authoritative ligand requires exactly one 3D conformer")
    if not np.isfinite(molecule.GetConformer().GetPositions()).all():
        raise ValueError("Authoritative ligand has non-finite coordinates")
    if any(
        atom.GetNumImplicitHs() or atom.GetNumExplicitHs()
        for atom in molecule.GetAtoms()
    ):
        raise ValueError(
            "Authoritative ligand requires explicit hydrogen atoms with coordinates; repair the ligand upstream"
        )
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        raise ValueError("Radical ligands are unsupported by this preparation policy")
    validate_ligand_stereochemistry(molecule)
    return molecule


def validate_ligand_stereochemistry(molecule: Any) -> None:
    """Check coordinates before a writer can normalize encoded stereo from 3D."""
    from rdkit import Chem

    observed = Chem.Mol(molecule)
    Chem.AssignStereochemistryFrom3D(observed, replaceExistingTags=True)
    for expected, actual in zip(molecule.GetAtoms(), observed.GetAtoms()):
        if (
            expected.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            and expected.GetChiralTag() != actual.GetChiralTag()
        ):
            raise ValueError(
                f"Ligand 3D coordinates contradict stereochemistry at atom {expected.GetIdx()}"
            )
    for expected, actual in zip(molecule.GetBonds(), observed.GetBonds()):
        if (
            expected.GetStereo()
            not in {Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY}
            and expected.GetStereo() != actual.GetStereo()
        ):
            raise ValueError(
                f"Ligand 3D coordinates contradict double-bond stereochemistry at bond {expected.GetIdx()}"
            )


def _coordinate_mapping(
    reference: np.ndarray,
    observed: np.ndarray,
    allowed: np.ndarray,
    *,
    comparison: str = "ligand atom mapping",
) -> list[int]:
    """Map by individual unchanged positions; ambiguous matches cannot be guessed."""
    if (
        reference.shape != observed.shape
        or reference.ndim != 2
        or reference.shape[1] != 3
    ):
        raise ValueError("Ligand explicit atom/hydrogen inventory does not match")
    distances = np.linalg.norm(observed[:, None, :] - reference[None, :, :], axis=2)
    candidates = (distances <= COORDINATE_TOLERANCE_ANGSTROM) & allowed
    if not np.all(candidates.sum(axis=1) == 1) or not np.all(
        candidates.sum(axis=0) == 1
    ):
        incompatible = int(np.count_nonzero(~allowed.any(axis=1)))
        unmatched = int(np.count_nonzero(candidates.sum(axis=1) == 0))
        ambiguous = int(np.count_nonzero(candidates.sum(axis=1) > 1))
        reference_conflicts = int(np.count_nonzero(candidates.sum(axis=0) != 1))
        nearest = np.min(np.where(allowed, distances, np.inf), axis=1)
        finite_nearest = nearest[np.isfinite(nearest)]
        max_distance = (
            f"{float(finite_nearest.max()):.6f} angstrom"
            if finite_nearest.size
            else "unavailable"
        )
        raise ValueError(
            "Ligand atom coordinates do not uniquely match the authoritative same-frame molecule; "
            f"comparison: {comparison}; tolerance={COORDINATE_TOLERANCE_ANGSTROM} angstrom; "
            f"unmatched observed atoms={unmatched}; ambiguous observed atoms={ambiguous}; "
            f"reference atoms without exactly one match={reference_conflicts}; "
            f"observed atoms without a compatible reference element={incompatible}; "
            f"maximum nearest compatible distance={max_distance}. "
            "All explicit hydrogens are included and no alignment is performed. "
            "Check element fields when compatible elements are missing."
        )
    return candidates.argmax(axis=1).tolist()


def map_ligand_molecule(authoritative: Any, observed: Any) -> list[int]:
    """Prove an importer's atom order against the source graph and coordinates."""
    original_elements = np.asarray([a.GetAtomicNum() for a in authoritative.GetAtoms()])
    observed_elements = np.asarray([a.GetAtomicNum() for a in observed.GetAtoms()])
    mapping = _coordinate_mapping(
        authoritative.GetConformer().GetPositions(),
        observed.GetConformer().GetPositions(),
        observed_elements[:, None] == original_elements[None, :],
        comparison="imported ligand vs authoritative ligand",
    )
    for atom, index in zip(observed.GetAtoms(), mapping):
        expected = authoritative.GetAtomWithIdx(index)
        if atom.GetFormalCharge() != expected.GetFormalCharge():
            raise ValueError("Ligand importer changed an atom's formal charge")
    expected_edges = {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in authoritative.GetBonds()
    }
    observed_edges = {
        frozenset((mapping[b.GetBeginAtomIdx()], mapping[b.GetEndAtomIdx()]))
        for b in observed.GetBonds()
    }
    if observed_edges != expected_edges:
        missing = sorted(
            tuple(sorted(edge)) for edge in expected_edges - observed_edges
        )
        extra = sorted(tuple(sorted(edge)) for edge in observed_edges - expected_edges)
        raise ValueError(
            "Ligand importer changed the authoritative bond graph: "
            f"missing bonds {missing[:5]}, extra bonds {extra[:5]} "
            "(zero-based authoritative atom indices)"
        )
    # OpenFF uses MDL aromaticity; RDKit's default also recognizes five-membered
    # heteroaromatics. Compare under one model without modifying either molecule,
    # changing formal charges, or accepting arbitrary resonance/tautomer changes.
    expected_graph = _shared_aromaticity_graph(authoritative)
    observed_graph = _shared_aromaticity_graph(observed)
    for bond in observed_graph.GetBonds():
        first, second = mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()]
        expected = expected_graph.GetBondBetweenAtoms(first, second)
        if bond.GetBondType() != expected.GetBondType():
            raise ValueError(
                "Ligand importer changed the authoritative bond graph: "
                f"bond {first}-{second} has order {bond.GetBondType()}, "
                f"expected {expected.GetBondType()} after shared aromaticity normalization "
                "(zero-based authoritative atom indices)"
            )
    return mapping


def _shared_aromaticity_graph(molecule: Any) -> Any:
    """Normalize only aromatic bond representation on a private graph copy."""
    from rdkit import Chem

    graph = Chem.Mol(molecule)
    try:
        Chem.Kekulize(graph, clearAromaticFlags=True)
        graph.UpdatePropertyCache(strict=True)
        Chem.SetAromaticity(graph, Chem.AromaticityModel.AROMATICITY_RDKIT)
    except (ValueError, RuntimeError) as error:
        raise ValueError(
            "Ligand importer bond comparison could not normalize aromaticity: "
            f"{error}"
        ) from error
    return graph


def validate_ligand(
    path: Path,
    *,
    asserted_charge: int | None,
    complex_structure: PdbStructure | None,
    ligand_resname: str,
    report_path: Path,
) -> tuple[Any, LigandEvidence]:
    """Bind the declared graph to every complex ligand atom without alignment."""
    from rdkit import Chem

    molecule = load_authoritative_ligand(path)
    charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    if asserted_charge is not None and asserted_charge != charge:
        raise ValueError(
            f"ligand_net_charge={asserted_charge} contradicts authoritative formal charge {charge}"
        )
    mapping: dict[int, int] = {}
    if complex_structure is not None:
        residues = [r for r in complex_structure.residues if r.name == ligand_resname]
        if len(residues) != 1:
            raise ValueError(
                f"Expected exactly one ligand residue {ligand_resname}, found {len(residues)}"
            )
        atoms = [
            a
            for a in complex_structure.atoms
            if a.identity.residue_index == residues[0].index
        ]
        reference_elements = np.asarray([a.GetSymbol() for a in molecule.GetAtoms()])
        observed_elements = np.asarray([a.identity.element for a in atoms])
        reference = molecule.GetConformer().GetPositions()
        observed = np.asarray([a.xyz for a in atoms])
        indices = _coordinate_mapping(
            reference,
            observed,
            observed_elements[:, None] == reference_elements[None, :],
            comparison="complex PDB ligand vs authoritative ligand",
        )
        mapping = {atom.identity.index: index for atom, index in zip(atoms, indices)}
        for atom, index in zip(atoms, indices):
            if (
                atom.identity.formal_charge is not None
                and atom.identity.formal_charge
                != molecule.GetAtomWithIdx(index).GetFormalCharge()
            ):
                raise ValueError(
                    f"Complex ligand formal charge contradicts its template at atom {atom.identity.index}"
                )
        provided = set()
        for first, second, _ in complex_structure.bonds:
            if (first in mapping) != (second in mapping):
                raise ValueError(
                    "Covalent protein-ligand or ligand-component links require a coupled parameterization"
                )
            if first in mapping:
                provided.add(frozenset((mapping[first], mapping[second])))
        expected = {
            frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
            for b in molecule.GetBonds()
        }
        if provided and provided != expected:
            raise ValueError(
                "Complex ligand connectivity does not match the authoritative graph"
            )
    evidence = LigandEvidence(
        source_sha256=sha256_file(path),
        canonical_smiles=Chem.MolToSmiles(molecule, isomericSmiles=True),
        formal_charge=charge,
        atom_count=molecule.GetNumAtoms(),
        explicit_hydrogen_count=sum(a.GetAtomicNum() == 1 for a in molecule.GetAtoms()),
        complex_atom_mapping=mapping,
    )
    write_record(report_path, evidence)
    return molecule, evidence


def validate_parameterized_mol2(
    path: Path, molecule: Any, *, ac_path: Path | None = None
) -> dict[str, Any]:
    """Verify GAFF MOL2 topology, coordinates, and total partial charge."""
    evidence = inspect_parameterized_mol2(path, molecule, ac_path=ac_path)
    if (
        abs(evidence["partial_charge_sum"] - evidence["formal_charge"])
        > CHARGE_TOLERANCE_E + 1e-9
    ):
        raise ValueError(
            f"Parameterized MOL2 charge sum {evidence['partial_charge_sum']:.6f} "
            f"disagrees with formal charge {evidence['formal_charge']}"
        )
    return evidence


def inspect_parameterized_mol2(
    path: Path,
    molecule: Any,
    *,
    ac_path: Path | None = None,
    graph_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate structure and finite charges without enforcing their total."""
    from .bond_validation import validate_bond_representation

    sections: dict[str, list[list[str]]] = {}
    section = ""
    for line in path.read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            section = line[9:].strip()
            if section in sections:
                raise ValueError("Duplicate MOL2 section")
            sections[section] = []
        elif line.strip() and not line.startswith("#"):
            sections.setdefault(section, []).append(line.split())
    atoms = sections.get("ATOM", [])
    if not atoms or any(len(row) < 9 for row in atoms):
        raise ValueError("Parameterized MOL2 has incomplete atom/charge records")
    serials = [int(row[0]) for row in atoms]
    if any(i <= 0 for i in serials) or len(set(serials)) != len(serials):
        raise ValueError("Parameterized MOL2 has duplicate atom IDs")
    if (
        len({row[1] for row in atoms}) != len(atoms)
        or len({(row[6], row[7]) for row in atoms}) != 1
    ):
        raise ValueError(
            "Parameterized MOL2 requires unique atom names and one ligand residue"
        )
    coordinates = np.asarray([[float(v) for v in row[2:5]] for row in atoms])
    indices = _coordinate_mapping(
        molecule.GetConformer().GetPositions(),
        coordinates,
        np.ones((len(atoms), molecule.GetNumAtoms()), dtype=bool),
        comparison="parameterized MOL2 vs authoritative ligand (coordinates only)",
    )
    mapping = dict(zip(serials, indices))
    charges = np.asarray([float(row[8]) for row in atoms])
    charge = sum(a.GetFormalCharge() for a in molecule.GetAtoms())
    if not np.isfinite(charges).all():
        raise ValueError("Parameterized MOL2 has non-finite charges")
    if graph_report is None:
        graph_report = {}
    graph_report["mol2_sha256"] = sha256_file(path)
    graph_evidence = validate_bond_representation(
        molecule,
        atoms,
        sections.get("BOND", []),
        mapping,
        ac_path=ac_path,
        report=graph_report,
    )
    return {
        "graph_validation": graph_evidence,
        "charges_by_name": {row[1]: float(row[8]) for row in atoms},
        "formal_charge": charge,
        "partial_charge_sum": fsum(charges),
        "charge_tolerance_e": CHARGE_TOLERANCE_E,
        "atom_count": len(atoms),
        "mol2_atom_mapping": mapping,
        "mol2_atom_names": {row[1]: mapping[int(row[0])] for row in atoms},
        "residue_name": atoms[0][7],
    }

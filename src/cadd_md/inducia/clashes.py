"""Protein-ligand van der Waals clash detection for template poses."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from rdkit import Chem

from cadd_md.protein_links import ProteinLinkRecord, detect_protein_links
from cadd_md.protein_states import PROTEIN_NAMES, protein_structure, residue_key

from .models import TemplatePoseRecord, TemplatePoseStatus

_EXCLUDED_RESIDUE_NAMES = {
    "CA",
    "CL",
    "DOD",
    "HOH",
    "K",
    "MG",
    "MN",
    "NA",
    "SOL",
    "TIP3",
    "TIP3P",
    "WAT",
    "ZN",
}


class ResidueFormatError(ValueError):
    """Raised when a clashing residue cannot be represented for gnina."""


@dataclass(frozen=True, order=True)
class ResidueIdentifier:
    """Unambiguous PDB residue identifier."""

    chain_id: str
    residue_number: int
    insertion_code: str = ""
    residue_name: str = ""

    def stable_key(self) -> str:
        key = f"{self.chain_id.strip() or '_'}:{self.residue_number}"
        return key + (
            f":{self.insertion_code.strip()}" if self.insertion_code.strip() else ""
        )

    def to_gnina(self) -> str:
        """Convert to gnina's supported `chain:residue-number` representation."""
        chain_id = self.chain_id.strip()
        insertion_code = self.insertion_code.strip()
        if not chain_id:
            raise ResidueFormatError(
                f"Residue {self.residue_name} {self.residue_number} has a blank chain ID; "
                "gnina flexible residues require an explicit chain."
            )
        if insertion_code:
            raise ResidueFormatError(
                f"Residue {chain_id}:{self.residue_number}{insertion_code} uses an insertion "
                "code that gnina flexible-residue syntax cannot represent unambiguously."
            )
        return f"{chain_id}:{self.residue_number}"


@dataclass(frozen=True)
class ProteinAtom:
    """Protein heavy-atom coordinates parsed from one PDB ATOM record."""

    atom_name: str
    altloc: str
    residue: ResidueIdentifier
    element: str
    x: float
    y: float
    z: float
    occupancy: float


def parse_protein_heavy_atoms(receptor_pdb: Path) -> tuple[ProteinAtom, ...]:
    """Parse ATOM heavy atoms and resolve alternate locations by occupancy."""
    path = Path(receptor_pdb)
    if not path.is_file():
        raise ValueError(f"Receptor PDB not found: {path}")

    grouped: dict[tuple[str, int, str, str, str], list[ProteinAtom]] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = line[:6].strip().upper()
            if record != "ATOM" and not (
                record == "HETATM" and line[17:20].strip() in PROTEIN_NAMES
            ):
                continue
            atom = _parse_atom_line(line, path=path, line_number=line_number)
            if atom.element in {"H", "D"}:
                continue
            if atom.residue.residue_name.upper() in _EXCLUDED_RESIDUE_NAMES:
                continue
            key = (
                atom.residue.chain_id,
                atom.residue.residue_number,
                atom.residue.insertion_code,
                atom.residue.residue_name,
                atom.atom_name,
            )
            grouped.setdefault(key, []).append(atom)

    selected = [
        min(atoms, key=_alternate_location_sort_key) for atoms in grouped.values()
    ]
    return tuple(
        sorted(
            selected,
            key=lambda atom: (
                atom.residue.chain_id,
                atom.residue.residue_number,
                atom.residue.insertion_code,
                atom.atom_name,
            ),
        )
    )


def detect_clashing_residues(
    receptor_pdb: Path,
    ligand_sdf: Path,
    *,
    allowed_vdw_overlap_angstrom: float,
) -> tuple[ResidueIdentifier, ...]:
    """Return residues whose heavy atoms overlap ligand heavy atoms beyond tolerance."""
    if (
        not math.isfinite(allowed_vdw_overlap_angstrom)
        or allowed_vdw_overlap_angstrom < 0
    ):
        raise ValueError(
            "allowed_vdw_overlap_angstrom must be finite and non-negative."
        )

    protein_atoms = parse_protein_heavy_atoms(receptor_pdb)
    ligand_atoms = _load_ligand_heavy_atoms(ligand_sdf)
    periodic_table = Chem.GetPeriodicTable()
    clashes: set[ResidueIdentifier] = set()
    for protein_atom in protein_atoms:
        protein_atomic_number = periodic_table.GetAtomicNumber(protein_atom.element)
        if protein_atomic_number <= 0:
            raise ValueError(
                f"Unsupported protein element {protein_atom.element!r} in {receptor_pdb}."
            )
        protein_radius = periodic_table.GetRvdw(protein_atomic_number)
        for ligand_atomic_number, ligand_x, ligand_y, ligand_z in ligand_atoms:
            threshold = (
                protein_radius
                + periodic_table.GetRvdw(ligand_atomic_number)
                - allowed_vdw_overlap_angstrom
            )
            if threshold <= 0:
                continue
            distance_squared = (
                (protein_atom.x - ligand_x) ** 2
                + (protein_atom.y - ligand_y) ** 2
                + (protein_atom.z - ligand_z) ** 2
            )
            if distance_squared < threshold * threshold:
                clashes.add(protein_atom.residue)
                break
    return tuple(sorted(clashes))


def annotate_pose_clashes(
    record: TemplatePoseRecord,
    receptor_pdb: Path,
    *,
    allowed_vdw_overlap_angstrom: float,
    links: ProteinLinkRecord | None = None,
) -> TemplatePoseRecord:
    """Attach clash and gnina-flexible residue provenance to a retained pose."""
    if record.status is not TemplatePoseStatus.RETAINED:
        raise ValueError(
            f"Pose {record.pose_id} is not a retained cluster representative."
        )
    if record.aligned_ligand_sdf is None:
        raise ValueError(f"Pose {record.pose_id} has no aligned ligand structure.")
    residues = detect_clashing_residues(
        receptor_pdb,
        record.aligned_ligand_sdf,
        allowed_vdw_overlap_angstrom=allowed_vdw_overlap_angstrom,
    )
    if links is None:
        structure = protein_structure(receptor_pdb)
        if structure is None:
            raise ValueError("Receptor has no protein atoms")
        links = detect_protein_links(structure)
    flexible_residues, exclusions = protected_flexible_residues(residues, links)
    return replace(
        record,
        clashing_residues=tuple(residue.stable_key() for residue in residues),
        flexible_residues=flexible_residues,
        flexibility_exclusions=tuple(
            f"{key}: {reason}" for key, reason in exclusions.items()
        ),
    )


def protected_flexible_residues(
    candidates: tuple[ResidueIdentifier, ...],
    links: ProteinLinkRecord,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Exclude both link partners and GNINA's nonflexible residue types."""
    partners: dict[str, list[str]] = {}
    for link in links.links:
        for first, second in ((link.first, link.second), (link.second, link.first)):
            partners.setdefault(residue_key(first.residue), []).append(
                f"{residue_key(second.residue)} ({link.kind})"
            )
    selected: list[str] = []
    exclusions: dict[str, str] = {}
    for candidate in candidates:
        key = candidate.stable_key()
        if key in partners:
            exclusions[key] = "covalently linked to " + ", ".join(sorted(partners[key]))
        elif candidate.residue_name in {"ALA", "GLY", "PRO"}:
            exclusions[key] = "GNINA does not flex Ala/Gly/Pro"
        else:
            selected.append(candidate.to_gnina())
    return tuple(selected), exclusions


def auto_flexible_residues(
    receptor_pdb: Path,
    ligand_sdf: Path,
    links: ProteinLinkRecord,
    *,
    radius_angstrom: float,
    maximum: int,
) -> tuple[tuple[str, ...], dict]:
    """Use GNINA's strict side-chain-heavy to ligand-atom distance cutoff.

    Unlike GNINA's cap ranking, ranking also uses side-chain heavy atoms, so it
    cannot change when receptor hydrogens are repaired. Ties use residue identity.
    Protected links are removed before applying the maximum.
    """
    if not math.isfinite(radius_angstrom) or radius_angstrom <= 0 or maximum < 0:
        raise ValueError("Flex radius must be positive and maximum nonnegative")
    ligand = _load_ligand_heavy_atoms(ligand_sdf, include_hydrogens=True)
    distances: dict[ResidueIdentifier, float] = {}
    for atom in parse_protein_heavy_atoms(receptor_pdb):
        if atom.atom_name in {"CA", "N", "C", "O", "H", "HN"}:
            continue
        distance = min(math.dist((atom.x, atom.y, atom.z), xyz[1:]) for xyz in ligand)
        if distance < radius_angstrom:
            distances[atom.residue] = min(
                distance, distances.get(atom.residue, math.inf)
            )
    candidates = tuple(
        sorted(distances, key=lambda residue: (distances[residue], residue))
    )
    permitted, exclusions = protected_flexible_residues(candidates, links)
    for key in permitted[maximum:]:
        exclusions[key] = "configured maximum after protected-residue exclusion"
    selected = permitted[:maximum]
    return selected, {
        "radius_angstrom": radius_angstrom,
        "maximum": maximum,
        "distance_semantics": "side_chain_heavy_to_any_ligand_atom; strict cutoff; same distance for ranking",
        "candidate_distances_angstrom": {
            r.stable_key(): distances[r] for r in candidates
        },
        "flexible_residues": list(selected),
        "exclusions": exclusions,
    }


def _parse_atom_line(line: str, *, path: Path, line_number: int) -> ProteinAtom:
    if len(line.rstrip("\n")) < 54:
        raise ValueError(f"Malformed PDB ATOM record at {path}:{line_number}.")
    atom_name = line[12:16].strip()
    altloc = line[16:17].strip()
    residue_name = line[17:20].strip().upper()
    chain_id = line[21:22].strip()
    insertion_code = line[26:27].strip()
    try:
        residue_number = int(line[22:26])
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        occupancy_text = line[54:60].strip()
        occupancy = float(occupancy_text) if occupancy_text else 0.0
    except ValueError as exc:
        raise ValueError(f"Malformed PDB ATOM record at {path}:{line_number}.") from exc
    if not all(math.isfinite(value) for value in (x, y, z, occupancy)):
        raise ValueError(
            f"Non-finite PDB coordinate/occupancy at {path}:{line_number}."
        )
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if not element:
        element = _infer_protein_element(atom_name)
    return ProteinAtom(
        atom_name=atom_name,
        altloc=altloc,
        residue=ResidueIdentifier(
            chain_id=chain_id,
            residue_number=residue_number,
            insertion_code=insertion_code,
            residue_name=residue_name,
        ),
        element=element,
        x=x,
        y=y,
        z=z,
        occupancy=occupancy,
    )


def _alternate_location_sort_key(atom: ProteinAtom) -> tuple[float, int, str]:
    if not atom.altloc:
        preference = 0
    elif atom.altloc.upper() == "A":
        preference = 1
    else:
        preference = 2
    return (-atom.occupancy, preference, atom.altloc)


def _infer_protein_element(atom_name: str) -> str:
    stripped = atom_name.strip()
    while stripped and stripped[0].isdigit():
        stripped = stripped[1:]
    if not stripped:
        raise ValueError(
            f"Cannot infer element from blank PDB atom name {atom_name!r}."
        )
    return stripped[0].upper()


def _load_ligand_heavy_atoms(
    ligand_sdf: Path, *, include_hydrogens: bool = False
) -> tuple[tuple[int, float, float, float], ...]:
    path = Path(ligand_sdf)
    if not path.is_file():
        raise ValueError(f"Ligand SDF not found: {path}")
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError(
            f"Ligand SDF must contain exactly one readable molecule: {path}"
        )
    molecule = supplier[0]
    if molecule.GetNumConformers() != 1 or not molecule.GetConformer().Is3D():
        raise ValueError(f"Ligand SDF must contain exactly one 3D conformer: {path}")
    conformer = molecule.GetConformer()
    atoms: list[tuple[int, float, float, float]] = []
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() <= (0 if include_hydrogens else 1):
            continue
        point = conformer.GetAtomPosition(atom.GetIdx())
        coordinates = (float(point.x), float(point.y), float(point.z))
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"Ligand SDF contains non-finite coordinates: {path}")
        atoms.append((atom.GetAtomicNum(), *coordinates))
    if not atoms:
        raise ValueError(f"Ligand SDF contains no heavy atoms: {path}")
    return tuple(atoms)


__all__ = [
    "ProteinAtom",
    "ResidueFormatError",
    "ResidueIdentifier",
    "annotate_pose_clashes",
    "detect_clashing_residues",
    "parse_protein_heavy_atoms",
]

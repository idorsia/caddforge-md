"""Residue-level heavy-atom contact fingerprints.

This is a geometric fingerprint, not an interaction model: it uses heavy-atom
distances only (no hydrogens, angles or protonation-state assignment) and
assumes standard residue charges. It is intended to separate hypotheses with
different contact patterns, not to annotate interactions.
"""

from __future__ import annotations

from .config import ContactSettings, ResidueKey, format_residue_key
from .inputs import BACKBONE_ATOMS, LigandPose, Receptor

HYDROPHOBIC_RESIDUES = frozenset({"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR", "CYS"})
RESIDUE_CHARGES: dict[tuple[str, str], int] = {
    ("ASP", "OD1"): -1,
    ("ASP", "OD2"): -1,
    ("GLU", "OE1"): -1,
    ("GLU", "OE2"): -1,
    ("LYS", "NZ"): 1,
    ("ARG", "NE"): 1,
    ("ARG", "NH1"): 1,
    ("ARG", "NH2"): 1,
}
POLAR = frozenset({"N", "O"})

Fingerprint = frozenset[tuple[str, str]]


def contact_fingerprint(
    ligand: LigandPose,
    receptor: Receptor,
    to_reference: dict[ResidueKey, ResidueKey],
    settings: ContactSettings,
) -> Fingerprint:
    """Set of ``(reference residue, contact type)`` bits for one complex.

    Args:
        ligand: Ligand pose in the receptor's frame.
        receptor: Receptor of the same complex.
        to_reference: Receptor residue key to group-reference residue key.
        settings: Distance cutoffs.
    """
    cutoff = max(
        settings.contact_cutoff_angstrom,
        settings.polar_cutoff_angstrom,
        settings.hydrophobic_cutoff_angstrom,
        settings.ionic_cutoff_angstrom,
    )
    tree = receptor.tree()
    bits: set[tuple[str, str]] = set()
    for index, neighbours in enumerate(tree.query_ball_point(ligand.coordinates, cutoff)):
        element = ligand.elements[index]
        charge = ligand.formal_charges[index]
        for atom in neighbours:
            key = receptor.atom_residues[atom]
            reference = to_reference.get(key)
            if reference is None:
                continue
            label = format_residue_key(reference)
            residue = receptor.residues[key]
            name = receptor.atom_names[atom]
            distance = float(((receptor.atom_coordinates[atom] - ligand.coordinates[index]) ** 2).sum() ** 0.5)
            if distance <= settings.contact_cutoff_angstrom:
                bits.add((label, "contact"))
            receptor_element = residue.elements[name]
            if distance <= settings.polar_cutoff_angstrom and element in POLAR and receptor_element in POLAR:
                bits.add((label, "polar"))
            if (
                distance <= settings.hydrophobic_cutoff_angstrom
                and ligand.hydrophobic[index]
                and receptor_element == "C"
                and name not in BACKBONE_ATOMS
                and residue.name in HYDROPHOBIC_RESIDUES
            ):
                bits.add((label, "hydrophobic"))
            residue_charge = RESIDUE_CHARGES.get((residue.name, name), 0)
            if distance <= settings.ionic_cutoff_angstrom and charge * residue_charge < 0:
                bits.add((label, "ionic"))
    return frozenset(bits)


def tanimoto(first: Fingerprint, second: Fingerprint) -> float:
    """Tanimoto similarity; two empty fingerprints are identical (1.0)."""
    union = len(first | second)
    return 1.0 if union == 0 else len(first & second) / union

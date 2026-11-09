#!/usr/bin/env python3
"""
Structure repair for OpenMM/Amber

Conservatively repair protein hydrogens for OpenMM/Amber-style force fields,
while leaving ligands/cofactors/other HET residues in the output structure.

Main ideas:
  * Preserve existing side-chain protonation choices where they are explicit
    in the input hydrogens/residue names.
  * Use OpenMM's Modeller.addHydrogens() to add missing hydrogens.
  * Validate protein/cap residues with ForceField.getUnmatchedResidues().
  * If a protein residue still fails template matching, rebuild hydrogens only
    for that residue, not for the whole system.
  * Optionally detect neutral or incomplete uncapped protein termini and add ACE/NME caps.
  * Preserve ligand/cofactor CONECT records and PDB formal-charge fields.

The capping coordinates are approximate but chemically connected and named for
OpenMM/Amber templates. You should still minimize before production MD.

Examples
--------
python -m cadd_md.fix_structure.repair in.pdb out.pdb \
    --forcefield amber14-all.xml --forcefield amber14/tip3p.xml

python -m cadd_md.fix_structure.repair in.pdb out_capped.pdb \
    --forcefield amber14-all.xml --forcefield amber14/tip3p.xml \
    --cap-neutral-termini
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from caddforge.core.reporting import report_stage

from cadd_md.protein_states import (
    ProteinStateRecord,
    ProtonationPolicy,
    finalize_protein_states,
    hydrogen_variants,
    plan_protein_states,
    protein_structure,
    topology_residue_key,
    validate_state_output,
    canonicalize_state_aliases,
    canonicalize_amber_hydrogen_names,
)
from cadd_md.protein_links import (
    apply_protein_links,
    detect_protein_links,
    validate_protein_links,
)
from cadd_md.structure_contract import sha256_file, write_record

# Residue names that should be treated as standard protein residues for the
# purpose of hydrogen repair and template validation.  This list includes common
# protonation aliases used by Amber/OpenMM, CHARMM, and structure preparation
# tools such as Maestro.
PROTEIN_RESNAMES: Set[str] = {
    "ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYM", "CYX", "GLN",
    "GLU", "GLH", "GLY", "HIS", "HID", "HIE", "HIP", "HIN", "HSD",
    "HSE", "HSP", "ILE", "LEU", "LYS", "LYN", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
    # Common PDB/force-field aliases. They will not all necessarily match the
    # requested force field, but they are protein-like and should not be ignored.
    "MSE", "SEC", "PYL",
}

# Terminal caps recognized by Amber/OpenMM-style force fields.
CAP_RESNAMES: Set[str] = {"ACE", "NME"}

DEFAULT_MEMBRANE_LIPID_RESNAMES: Set[str] = {"POPC", "POPE"}
VALIDATE_OPENMM_SYSTEM_MODES: Set[str] = {"auto", "always", "never"}
SANITIZE_MIXED_RESIDUES_MODES: Set[str] = {"auto", "always", "never"}
STANDARD_SOLVENT_ION_RESNAMES: Set[str] = {
    "HOH", "WAT", "SOL", "TIP3", "TIP3P",
    "NA", "NA+", "SOD", "K", "K+", "CL", "CL-", "CLA",
    "MG", "MG2", "CA", "CA2", "ZN", "ZN2",
}

HIS_ALIASES = {
    "HSD": "HID",
    "HSE": "HIE",
    "HSP": "HIP",
}

# Atom names used by OpenMM's Amber ACE/NME templates/tests.
ACE_ATOMS = ("CH3", "HH31", "HH32", "HH33", "C", "O")
NME_ATOMS = ("N", "H", "C", "H1", "H2", "H3")

FIX_NONSTANDARD_RESIDUES_MODES: Set[str] = {"auto", "always", "never"}

# Standard heavy-atom names for the 20 canonical amino acids (backbone + side
# chain).  The C-terminal carboxylate oxygen ``OXT`` is allowed on every residue.
# These sets are used to strip modification-specific heavy atoms when a
# non-standard residue is mapped back onto its standard parent, so that OpenMM's
# force-field templates match and hydrogens can be rebuilt cleanly.
STANDARD_AA_HEAVY_ATOMS: Dict[str, Set[str]] = {
    "ALA": {"N", "CA", "C", "O", "CB"},
    "ARG": {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"},
    "ASN": {"N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"},
    "ASP": {"N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"},
    "CYS": {"N", "CA", "C", "O", "CB", "SG"},
    "GLN": {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"},
    "GLU": {"N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"},
    "GLY": {"N", "CA", "C", "O"},
    "HIS": {"N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"},
    "ILE": {"N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"},
    "LEU": {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"},
    "LYS": {"N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"},
    "MET": {"N", "CA", "C", "O", "CB", "CG", "SD", "CE"},
    "PHE": {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "PRO": {"N", "CA", "C", "O", "CB", "CG", "CD"},
    "SER": {"N", "CA", "C", "O", "CB", "OG"},
    "THR": {"N", "CA", "C", "O", "CB", "OG1", "CG2"},
    "TRP": {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "TYR": {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"},
    "VAL": {"N", "CA", "C", "O", "CB", "CG1", "CG2"},
}

# Alternate terminal-oxygen names sometimes emitted by preparation tools.
TERMINAL_OXYGEN_ALIASES: Dict[str, str] = {"OT1": "O", "OT2": "OXT", "O1": "O", "O2": "OXT"}

# Names of the acidic proton on a protonated free C-terminus (``-C(=O)-O-H``).
# Amber/OpenMM standard C-terminal templates model a deprotonated carboxylate
# (``COO-``) and therefore do not include this proton.  Leaving it in place makes
# template matching fail with "the set of atoms matches ... but the bonds are
# different".  Removing it deprotonates the terminus to the standard carboxylate.
TERMINAL_ACID_PROTON_NAMES: Set[str] = {"HXT", "HOXT", "HO2", "HT2", "HOT", "HO"}

# Curated mapping of common non-standard / chemically modified amino-acid PDB
# residue names to their standard parent residue, plus any atom renames needed to
# preserve the side-chain heavy atoms.  For each mapped residue the normalization
# pass renames the residue, applies the atom renames, drops modification-specific
# heavy atoms that are not part of the standard parent, and drops the residue's
# existing hydrogens so the repair step can rebuild standard hydrogens.
#
# D-amino acids and ring-rearranged residues such as pyroglutamate (PCA) are
# intentionally excluded: mapping them onto an L-amino-acid template would change
# chirality or connectivity silently.
NONSTANDARD_RESIDUE_SUBSTITUTIONS: Dict[str, Tuple[str, Dict[str, str]]] = {
    # Selenium-containing residues (rename the selenium to the parent's sulfur).
    "MSE": ("MET", {"SE": "SD"}),
    "SEC": ("CYS", {"SE": "SG"}),
    # Oxidized / adducted cysteines (drop the extra side-chain heavy atoms).
    "CSO": ("CYS", {}),
    "CSD": ("CYS", {}),
    "CSS": ("CYS", {}),
    "CSX": ("CYS", {}),
    "CME": ("CYS", {}),
    "CAS": ("CYS", {}),
    "OCS": ("CYS", {}),
    "SMC": ("CYS", {}),
    # Modified lysines (drop the N-zeta adduct heavy atoms).
    "KCX": ("LYS", {}),
    "LLP": ("LYS", {}),
    "MLY": ("LYS", {}),
    "MLZ": ("LYS", {}),
    "M3L": ("LYS", {}),
    "ALY": ("LYS", {}),
    # Modified serines / threonines / tyrosines (drop phosphate / sulfate / acetyl).
    "SEP": ("SER", {}),
    "SAC": ("SER", {}),
    "TPO": ("THR", {}),
    "PTR": ("TYR", {}),
    "TYS": ("TYR", {}),
    # Modified histidines and methionines.
    "HIC": ("HIS", {}),
    "NEP": ("HIS", {}),
    "FME": ("MET", {}),
    "MHO": ("MET", {}),
    # Hydroxyproline (drop the 4-hydroxyl oxygen).
    "HYP": ("PRO", {}),
    "HPR": ("PRO", {}),
}


@dataclass(frozen=True)
class NeutralTerminus:
    chain_index: int
    chain_id: str
    terminus: str  # "N" or "C"
    residue_index: int
    residue_id: str
    residue_name: str
    segment_atom_indices: Tuple[int, ...]
    reason: str


def require_openmm():
    try:
        from openmm import Vec3, unit  # type: ignore
        from openmm.app import ForceField, Modeller, PDBFile, Topology  # type: ignore
        import openmm.app.element as elem  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on local environment
        raise SystemExit(
            "This script requires OpenMM. Install it, for example, with:\n"
            "  conda install -c conda-forge openmm\n"
            f"Original import error: {exc}"
        )
    return Vec3, unit, ForceField, Modeller, PDBFile, Topology, elem


def is_hydrogen(atom) -> bool:
    if getattr(atom, "element", None) is not None:
        return atom.element.symbol.upper() == "H"
    return atom.name.upper().startswith("H")


def is_oxygen(atom) -> bool:
    if getattr(atom, "element", None) is not None:
        return atom.element.symbol.upper() == "O"
    return atom.name.upper().startswith("O")


def is_protein_residue(residue) -> bool:
    return residue.name.upper() in PROTEIN_RESNAMES


def is_cap_residue(residue) -> bool:
    return residue.name.upper() in CAP_RESNAMES


def is_protein_or_cap(residue) -> bool:
    return is_protein_residue(residue) or is_cap_residue(residue)


def normalize_membrane_lipid_resnames(resnames: Sequence[str] | None = None) -> Set[str]:
    if resnames is None:
        return set(DEFAULT_MEMBRANE_LIPID_RESNAMES)
    return {str(resname).strip().upper() for resname in resnames if str(resname).strip()}


def membrane_lipid_resname_aliases(resnames: Set[str] | Sequence[str] | None = None) -> Set[str]:
    names = normalize_membrane_lipid_resnames(resnames)
    aliases = set(names)
    aliases.update(name[:3] for name in names if len(name) > 3)
    return aliases


def is_membrane_lipid_residue(residue, membrane_lipid_resnames: Set[str] | Sequence[str] | None = None) -> bool:
    return residue.name.upper() in membrane_lipid_resname_aliases(membrane_lipid_resnames)


def is_repair_residue(residue, membrane_lipid_resnames: Set[str] | Sequence[str] | None = None) -> bool:
    return is_protein_or_cap(residue) or is_membrane_lipid_residue(residue, membrane_lipid_resnames)


def atom_by_name(residue, name: str):
    for atom in residue.atoms():
        if atom.name == name:
            return atom
    return None


def atoms_by_names(residue, names: Iterable[str]) -> List:
    wanted = set(names)
    return [atom for atom in residue.atoms() if atom.name in wanted]


def build_neighbors(topology) -> Dict[object, List[object]]:
    neighbors: Dict[object, List[object]] = {}
    for atom in topology.atoms():
        neighbors[atom] = []
    for a, b in topology.bonds():
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    return neighbors


def pos_nm_list(positions, unit):
    """Return positions as unitless OpenMM Vec3 values in nm."""
    return list(positions.value_in_unit(unit.nanometer))


def norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    Vec3, *_ = require_openmm()
    return Vec3(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def scale(v, s):
    Vec3, *_ = require_openmm()
    return Vec3(v[0] * s, v[1] * s, v[2] * s)


def add(a, b):
    Vec3, *_ = require_openmm()
    return Vec3(a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    Vec3, *_ = require_openmm()
    return Vec3(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def unitvec(v, fallback=None):
    Vec3, *_ = require_openmm()
    n = norm(v)
    if n < 1e-8:
        if fallback is not None:
            return unitvec(fallback)
        return Vec3(1.0, 0.0, 0.0)
    return scale(v, 1.0 / n)


def perpendicular_unit(axis):
    Vec3, *_ = require_openmm()
    axis = unitvec(axis)
    trial = Vec3(1.0, 0.0, 0.0)
    if abs(dot(axis, trial)) > 0.8:
        trial = Vec3(0.0, 1.0, 0.0)
    return unitvec(cross(axis, trial))


def rotate_about_axis(v, axis, angle_rad):
    """Rodrigues rotation for unitless Vec3 values."""
    axis = unitvec(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return add(add(scale(v, c), scale(cross(axis, v), s)), scale(axis, dot(axis, v) * (1.0 - c)))


def methyl_h_positions(ch3_pos, anchor_pos, bond_length_nm=0.109):
    """Place three tetrahedral methyl hydrogens around CH3-anchor bond."""
    axis_away = unitvec(sub(ch3_pos, anchor_pos))
    p = perpendicular_unit(axis_away)
    q = unitvec(cross(axis_away, p))
    # H-C-anchor angle ~=109.47 deg means projection on axis_away is +1/3.
    axial = 1.0 / 3.0
    radial = math.sqrt(1.0 - axial * axial)
    out = []
    for angle in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        d = add(scale(axis_away, axial), add(scale(p, radial * math.cos(angle)), scale(q, radial * math.sin(angle))))
        out.append(add(ch3_pos, scale(d, bond_length_nm)))
    return out


def nearby_hydrogens(atom, residue, positions_nm, max_dist_nm=0.135) -> List:
    """Fallback H detection by distance inside one residue."""
    pos = positions_nm[atom.index]
    out = []
    for candidate in residue.atoms():
        if candidate is atom or not is_hydrogen(candidate):
            continue
        if norm(sub(positions_nm[candidate.index], pos)) <= max_dist_nm:
            out.append(candidate)
    return out


def bonded_hydrogens(atom, residue, neighbors, positions_nm) -> List:
    bonded = [other for other in neighbors.get(atom, []) if is_hydrogen(other)]
    if bonded:
        return bonded
    return nearby_hydrogens(atom, residue, positions_nm)


def terminal_segments_by_chain(topology) -> List[List[object]]:
    """Return consecutive protein/cap segments, separating ligands/cofactors."""
    segments: List[List[object]] = []
    for chain in topology.chains():
        current: List[object] = []
        for residue in chain.residues():
            if is_protein_or_cap(residue):
                current.append(residue)
            else:
                if current:
                    segments.append(current)
                    current = []
        if current:
            segments.append(current)
    return segments


def detect_neutral_uncapped_termini(topology, positions) -> List[NeutralTerminus]:
    _, unit, *_ = require_openmm()
    positions_nm = pos_nm_list(positions, unit)
    neighbors = build_neighbors(topology)
    out: List[NeutralTerminus] = []

    for segment in terminal_segments_by_chain(topology):
        protein_residues = [r for r in segment if is_protein_residue(r)]
        if not protein_residues:
            continue
        first = protein_residues[0]
        last = protein_residues[-1]
        first_i = segment.index(first)
        last_i = segment.index(last)
        segment_atom_indices = tuple(atom.index for r in segment for atom in r.atoms())

        # N terminus: not already capped by ACE immediately before the first protein residue.
        n_already_capped = any(r.name.upper() == "ACE" for r in segment[:first_i])
        if not n_already_capped:
            n_atom = atom_by_name(first, "N")
            if n_atom is not None:
                n_h = bonded_hydrogens(n_atom, first, neighbors, positions_nm)
                n_h_count = len(n_h)
                if first.name.upper() == "PRO":
                    # N-terminal neutral proline has one N-H; protonated has two.
                    if n_h_count == 1:
                        out.append(
                            NeutralTerminus(
                                first.chain.index,
                                first.chain.id,
                                "N",
                                first.index,
                                first.id,
                                first.name,
                                segment_atom_indices,
                                "neutral N-terminus inferred from one N-bound H on PRO",
                            )
                        )
                else:
                    # Neutral free N-terminus is usually NH2; charged is NH3+.
                    if n_h_count == 2:
                        out.append(
                            NeutralTerminus(
                                first.chain.index,
                                first.chain.id,
                                "N",
                                first.index,
                                first.id,
                                first.name,
                                segment_atom_indices,
                                "neutral N-terminus inferred from two N-bound H atoms",
                            )
                        )

        # C terminus: not already capped by NME immediately after the last protein residue.
        c_already_capped = any(r.name.upper() == "NME" for r in segment[last_i + 1 :])
        if not c_already_capped:
            c_atom = atom_by_name(last, "C")
            if c_atom is not None:
                c_neighbors = neighbors.get(c_atom, [])
                c_external_neighbors = [a for a in c_neighbors if a.residue is not last]

                terminal_oxygens = atoms_by_names(last, ("O", "OXT", "OT1", "OT2"))
                if not terminal_oxygens:
                    terminal_oxygens = [a for a in last.atoms() if is_oxygen(a) and a in c_neighbors]

                has_oh = False
                for oxy in terminal_oxygens:
                    if bonded_hydrogens(oxy, last, neighbors, positions_nm):
                        has_oh = True
                        break

                # Fallback for common atom names when PDB connectivity is absent.
                h_names = {a.name.upper() for a in last.atoms() if is_hydrogen(a)}
                has_oh = has_oh or bool(h_names & {"HXT", "HOXT", "HOT", "HO", "HO2", "HT2"})

                # Maestro and related tools sometimes represent a neutral free
                # C-terminus as a terminal carbonyl only: C=O with no OXT/OT2
                # and no downstream peptide/cap atom. That is chemically
                # incomplete for an Amber protein template. Under the explicit
                # --cap-neutral-termini mode, treat this as an uncapped neutral
                # C-terminus and add NME. This is intentionally not done in the
                # default hydrogen-only mode.
                oxt_like = {"OXT", "OT2"}
                has_second_terminal_oxygen = any(a.name.upper() in oxt_like for a in last.atoms())
                c_bound_oxygen_count = sum(1 for a in c_neighbors if a.residue is last and is_oxygen(a))
                looks_like_terminal_carbonyl_only = (
                    not c_external_neighbors
                    and not has_second_terminal_oxygen
                    and c_bound_oxygen_count == 1
                    and atom_by_name(last, "O") is not None
                )

                if has_oh:
                    reason = "neutral C-terminus inferred from protonated terminal oxygen"
                elif looks_like_terminal_carbonyl_only:
                    reason = (
                        "neutral/incomplete C-terminus inferred from terminal carbonyl only "
                        "(no OXT/OT2 and no downstream peptide/cap bond)"
                    )
                else:
                    reason = ""

                if reason:
                    out.append(
                        NeutralTerminus(
                            last.chain.index,
                            last.chain.id,
                            "C",
                            last.index,
                            last.id,
                            last.name,
                            segment_atom_indices,
                            reason,
                        )
                    )

    return out


def infer_variants(topology) -> List[Optional[str]]:
    """Infer OpenMM protonation variants from existing hydrogens/residue names."""
    variants: List[Optional[str]] = []
    for res in topology.residues():
        r = res.name.upper()
        atomnames = {a.name.upper() for a in res.atoms()}
        variant: Optional[str] = None

        if r in {"ASH", "GLH", "HID", "HIE", "HIP", "LYN", "CYX"}:
            variant = r
        elif r in HIS_ALIASES:
            variant = HIS_ALIASES[r]
        elif r == "HIS":
            has_hd1 = "HD1" in atomnames
            has_he2 = "HE2" in atomnames
            if has_hd1 and has_he2:
                variant = "HIP"
            elif has_hd1:
                variant = "HID"
            elif has_he2:
                variant = "HIE"
        elif r == "ASP" and ({"HD1", "HD2"} & atomnames):
            variant = "ASH"
        elif r == "GLU" and ({"HE1", "HE2"} & atomnames):
            variant = "GLH"
        elif r == "LYS":
            hz = {"HZ1", "HZ2", "HZ3"} & atomnames
            if len(hz) == 2:
                variant = "LYN"

        variants.append(variant)
    return variants


def normalize_residue_names_for_openmm(topology) -> None:
    """Rename aliases that OpenMM/Amber usually expects under different names."""
    for res in topology.residues():
        upper = res.name.upper()
        if upper in HIS_ALIASES:
            # Keep the tautomer via variants; use HIS as residue name.
            res.name = "HIS"
        # Leave ASH/GLH/HID/HIE/HIP/LYN/CYX/CYM names untouched: they are
        # recognized by Amber-style force fields as distinct templates/variants.


def add_residue_compat(topology, name, chain, residue_id=None, insertion_code=""):
    try:
        return topology.addResidue(name, chain, id=residue_id, insertionCode=insertion_code)
    except TypeError:
        try:
            return topology.addResidue(name, chain, id=residue_id)
        except TypeError:
            return topology.addResidue(name, chain)


def add_atom_compat(topology, name, element, residue, atom_id=None, formal_charge=None):
    kwargs = {}
    if atom_id is not None:
        kwargs["id"] = atom_id
    if formal_charge is not None:
        kwargs["formalCharge"] = formal_charge
    try:
        return topology.addAtom(name, element, residue, **kwargs)
    except TypeError:
        kwargs.pop("formalCharge", None)
        try:
            return topology.addAtom(name, element, residue, **kwargs)
        except TypeError:
            return topology.addAtom(name, element, residue)


def residue_id_before(resid: str) -> str:
    try:
        return str(int(resid) - 1)
    except Exception:
        return f"{resid}A"


def residue_id_after(resid: str) -> str:
    try:
        return str(int(resid) + 1)
    except Exception:
        return f"{resid}Z"


def atoms_to_remove_for_capping(topology, positions, terms: Sequence[NeutralTerminus]) -> Set[int]:
    _, unit, *_ = require_openmm()
    positions_nm = pos_nm_list(positions, unit)
    neighbors = build_neighbors(topology)
    remove: Set[int] = set()
    term_keys = {(t.terminus, t.residue_index) for t in terms}

    for res in topology.residues():
        if ("N", res.index) in term_keys:
            n_atom = atom_by_name(res, "N")
            if n_atom is not None:
                for h in bonded_hydrogens(n_atom, res, neighbors, positions_nm):
                    remove.add(h.index)
                # Extra fallback by common terminal N-H names.
                for a in res.atoms():
                    if a.name.upper() in {"H1", "H2", "H3", "HT1", "HT2", "HT3"} and is_hydrogen(a):
                        remove.add(a.index)

        if ("C", res.index) in term_keys:
            c_atom = atom_by_name(res, "C")
            terminal_oxygen_indices: Set[int] = set()
            if c_atom is not None:
                for oxy in atoms_by_names(res, ("OXT", "OT2")):
                    terminal_oxygen_indices.add(oxy.index)
                # Remove hydrogens on any terminal oxygen; after NME capping the
                # original residue should have only a normal carbonyl oxygen.
                for oxy in atoms_by_names(res, ("O", "OXT", "OT1", "OT2")):
                    for h in bonded_hydrogens(oxy, res, neighbors, positions_nm):
                        remove.add(h.index)
                for a in res.atoms():
                    if a.name.upper() in {"HXT", "HOXT", "HOT", "HO", "HO2", "HT2"} and is_hydrogen(a):
                        remove.add(a.index)
                remove.update(terminal_oxygen_indices)

    return remove


def cap_terms_manually(
    input_pdb: Path, output_pdb: Path, terms: Sequence[NeutralTerminus]
) -> None:
    """Add ACE/NME caps for selected termini and write a new PDB."""
    Vec3, unit, _, _, PDBFile, Topology, elem = require_openmm()
    pdb = PDBFile(str(input_pdb))
    topology = pdb.topology
    positions_nm = pos_nm_list(pdb.positions, unit)
    terms_by_key = {(t.terminus, t.residue_index): t for t in terms}
    to_remove = atoms_to_remove_for_capping(topology, pdb.positions, terms)

    new_top = Topology()
    try:
        new_top.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    except Exception:
        pass

    atom_map: Dict[object, object] = {}
    new_positions = []
    pending_bonds: List[Tuple[object, object]] = []

    def append_atom(name, element, residue, xyz_nm):
        atom = add_atom_compat(new_top, name, element, residue)
        new_positions.append(xyz_nm)
        return atom

    for old_chain in topology.chains():
        new_chain = new_top.addChain(old_chain.id)
        old_residues = list(old_chain.residues())
        for old_res in old_residues:
            # Insert ACE immediately before the selected first protein residue.
            if ("N", old_res.index) in terms_by_key:
                n = atom_by_name(old_res, "N")
                ca = atom_by_name(old_res, "CA")
                c_backbone = atom_by_name(old_res, "C")
                if n is None or ca is None:
                    raise RuntimeError(
                        f"Cannot cap N-terminus {old_res}: missing N or CA atom"
                    )
                npos = positions_nm[n.index]
                capos = positions_nm[ca.index]
                if c_backbone is not None:
                    cpos = positions_nm[c_backbone.index]
                    plane_hint = sub(cpos, npos)
                else:
                    plane_hint = perpendicular_unit(sub(capos, npos))
                u_n_ca = unitvec(sub(capos, npos))
                p = sub(plane_hint, scale(u_n_ca, dot(plane_hint, u_n_ca)))
                p = unitvec(p, perpendicular_unit(u_n_ca))
                # Direction from N to preceding carbonyl C: about 120 deg from N-CA.
                u_n_cace = add(
                    scale(u_n_ca, math.cos(2.0 * math.pi / 3.0)),
                    scale(p, -math.sin(2.0 * math.pi / 3.0)),
                )
                cace_pos = add(npos, scale(unitvec(u_n_cace), 0.133))

                u_cace_n = unitvec(sub(npos, cace_pos))
                p2 = sub(
                    scale(u_n_ca, -1.0),
                    scale(u_cace_n, dot(scale(u_n_ca, -1.0), u_cace_n)),
                )
                p2 = unitvec(p2, perpendicular_unit(u_cace_n))
                u_cace_ch3 = add(
                    scale(u_cace_n, math.cos(2.0 * math.pi / 3.0)),
                    scale(p2, math.sin(2.0 * math.pi / 3.0)),
                )
                u_cace_o = add(
                    scale(u_cace_n, math.cos(2.0 * math.pi / 3.0)),
                    scale(p2, -math.sin(2.0 * math.pi / 3.0)),
                )
                ch3_pos = add(cace_pos, scale(unitvec(u_cace_ch3), 0.151))
                o_pos = add(cace_pos, scale(unitvec(u_cace_o), 0.123))
                hpos = methyl_h_positions(ch3_pos, cace_pos)

                ace = add_residue_compat(
                    new_top, "ACE", new_chain, residue_id=residue_id_before(old_res.id)
                )
                ace_ch3 = append_atom("CH3", elem.carbon, ace, ch3_pos)
                ace_h1 = append_atom("HH31", elem.hydrogen, ace, hpos[0])
                ace_h2 = append_atom("HH32", elem.hydrogen, ace, hpos[1])
                ace_h3 = append_atom("HH33", elem.hydrogen, ace, hpos[2])
                ace_c = append_atom("C", elem.carbon, ace, cace_pos)
                ace_o = append_atom("O", elem.oxygen, ace, o_pos)
                pending_bonds.extend(
                    [
                        (ace_ch3, ace_h1),
                        (ace_ch3, ace_h2),
                        (ace_ch3, ace_h3),
                        (ace_ch3, ace_c),
                        (ace_c, ace_o),
                    ]
                )
                # Bond to the original residue N after it is copied.
                terms_by_key[("N", old_res.index)] = (terms_by_key[("N", old_res.index)], ace_c)  # type: ignore

            # Copy old residue, except atoms removed by terminal conversion.
            new_res = add_residue_compat(
                new_top,
                old_res.name,
                new_chain,
                residue_id=old_res.id,
                insertion_code=getattr(old_res, "insertionCode", ""),
            )
            for old_atom in old_res.atoms():
                if old_atom.index in to_remove:
                    continue
                new_atom = add_atom_compat(
                    new_top,
                    old_atom.name,
                    old_atom.element,
                    new_res,
                    atom_id=getattr(old_atom, "id", None),
                    formal_charge=getattr(old_atom, "formalCharge", None),
                )
                atom_map[old_atom] = new_atom
                new_positions.append(positions_nm[old_atom.index])

            # Now that the residue exists, add ACE C - residue N bond.
            n_key = ("N", old_res.index)
            if n_key in terms_by_key and isinstance(terms_by_key[n_key], tuple):  # type: ignore
                _, ace_c = terms_by_key[n_key]  # type: ignore
                old_n = atom_by_name(old_res, "N")
                if old_n in atom_map:
                    pending_bonds.append((ace_c, atom_map[old_n]))

            # Insert NME immediately after the selected last protein residue.
            if ("C", old_res.index) in terms_by_key:
                c = atom_by_name(old_res, "C")
                ca = atom_by_name(old_res, "CA")
                o = atom_by_name(old_res, "O")
                if c is None or ca is None:
                    raise RuntimeError(
                        f"Cannot cap C-terminus {old_res}: missing C or CA atom"
                    )
                cpos = positions_nm[c.index]
                capos = positions_nm[ca.index]
                if o is not None and o.index not in to_remove:
                    opos = positions_nm[o.index]
                    u_to_ca = unitvec(sub(capos, cpos))
                    u_to_o = unitvec(sub(opos, cpos))
                    u_c_n = unitvec(
                        scale(add(u_to_ca, u_to_o), -1.0), fallback=sub(cpos, capos)
                    )
                else:
                    u_c_n = unitvec(sub(cpos, capos))
                nme_n_pos = add(cpos, scale(u_c_n, 0.133))

                u_n_c = unitvec(sub(cpos, nme_n_pos))
                if o is not None:
                    plane_hint = sub(positions_nm[o.index], cpos)
                else:
                    plane_hint = perpendicular_unit(u_n_c)
                p = sub(plane_hint, scale(u_n_c, dot(plane_hint, u_n_c)))
                p = unitvec(p, perpendicular_unit(u_n_c))
                u_n_ch3 = add(
                    scale(u_n_c, math.cos(2.0 * math.pi / 3.0)),
                    scale(p, math.sin(2.0 * math.pi / 3.0)),
                )
                u_n_h = add(
                    scale(u_n_c, math.cos(2.0 * math.pi / 3.0)),
                    scale(p, -math.sin(2.0 * math.pi / 3.0)),
                )
                ch3_pos = add(nme_n_pos, scale(unitvec(u_n_ch3), 0.145))
                n_h_pos = add(nme_n_pos, scale(unitvec(u_n_h), 0.101))
                hpos = methyl_h_positions(ch3_pos, nme_n_pos)

                nme = add_residue_compat(
                    new_top, "NME", new_chain, residue_id=residue_id_after(old_res.id)
                )
                nme_n = append_atom("N", elem.nitrogen, nme, nme_n_pos)
                nme_h = append_atom("H", elem.hydrogen, nme, n_h_pos)
                nme_ch3 = append_atom("C", elem.carbon, nme, ch3_pos)
                nme_h1 = append_atom("H1", elem.hydrogen, nme, hpos[0])
                nme_h2 = append_atom("H2", elem.hydrogen, nme, hpos[1])
                nme_h3 = append_atom("H3", elem.hydrogen, nme, hpos[2])
                pending_bonds.extend(
                    [
                        (nme_n, nme_h),
                        (nme_n, nme_ch3),
                        (nme_ch3, nme_h1),
                        (nme_ch3, nme_h2),
                        (nme_ch3, nme_h3),
                    ]
                )
                old_c = atom_by_name(old_res, "C")
                if old_c in atom_map:
                    pending_bonds.append((atom_map[old_c], nme_n))

    # Copy old bonds except those involving removed atoms.
    for a, b in topology.bonds():
        if a.index in to_remove or b.index in to_remove:
            continue
        if a in atom_map and b in atom_map:
            try:
                new_top.addBond(
                    atom_map[a],
                    atom_map[b],
                    type=getattr((a, b), "type", None),
                    order=getattr((a, b), "order", None),
                )
            except TypeError:
                new_top.addBond(atom_map[a], atom_map[b])
    for a, b in pending_bonds:
        try:
            new_top.addBond(a, b)
        except Exception:
            pass

    with open(output_pdb, "w") as f:
        PDBFile.writeFile(
            new_top, unit.Quantity(new_positions, unit.nanometer), f, keepIds=True
        )


def get_unmatched(forcefield, topology):
    try:
        unmatched = list(forcefield.getUnmatchedResidues(topology))
    except Exception as exc:
        raise RuntimeError(f"ForceField.getUnmatchedResidues() failed: {exc}") from exc
    if getattr(forcefield, "_patches", None) and any(
        is_protein_or_cap(r) for r in unmatched
    ):
        # OpenMM's diagnostic matcher does not apply patches. Its public system
        # builder does. Check the protein/cap subset without requiring parameters
        # for intentionally untouched ligands. No Context or dynamics is created.
        from openmm import Vec3, unit
        from openmm.app import Modeller, NoCutoff

        subset = topology
        untouched = [r for r in topology.residues() if not is_protein_or_cap(r)]
        if untouched:
            model = Modeller(
                topology, [Vec3(0, 0, 0)] * topology.getNumAtoms() * unit.nanometer
            )
            model.delete(untouched)
            subset = model.topology
        try:
            forcefield.createSystem(
                subset, nonbondedMethod=NoCutoff, constraints=None, rigidWater=False
            )
        except Exception:
            # Missing hydrogens or unsupported chemistry still need the ordinary
            # repair/error path; do not accept unmatched residues on speculation.
            pass
        else:
            unmatched = [r for r in unmatched if not is_protein_or_cap(r)]
    return unmatched


def format_residue(res) -> str:
    atom_names = " ".join(a.name for a in res.atoms())
    return f"chain={res.chain.id!r} index={res.index} id={res.id!r} name={res.name!r} atoms=[{atom_names}]"


def is_pdb_atom_line(line: str) -> bool:
    return line.startswith(("ATOM  ", "HETATM"))


def parse_pdb_serial(line: str) -> Optional[int]:
    try:
        return int(line[6:11])
    except Exception:
        parts = line.split()
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except Exception:
                return None
    return None


def pdb_line_resname(line: str, membrane_lipid_resnames: Set[str] | Sequence[str] | None = None) -> str:
    """Return the residue name from a PDB atom line, including configured 4-char lipids."""
    lipid_resnames = normalize_membrane_lipid_resnames(membrane_lipid_resnames)
    four_char = line[17:21].strip().upper()
    if four_char in lipid_resnames:
        return four_char
    fields = line.split()
    if len(fields) >= 4 and fields[0] in {"ATOM", "HETATM"}:
        token_resname = fields[3].upper()
        if token_resname in lipid_resnames:
            return token_resname
    return line[17:20].strip()


def atom_record_key(
    line: str,
    include_altloc: bool = True,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> Tuple[str, str, str, str, str, str]:
    """
    Build a stable-enough PDB atom identity key from a coordinate line.

    We intentionally do not use the atom serial, because OpenMM rewrites serials
    after hydrogen repair and after capping.  The occurrence counter added by
    build_pdb_atom_maps() disambiguates rare duplicate atom names in the same
    residue.
    """
    atom_name = line[12:16].strip()
    altloc = line[16].strip() if include_altloc else ""
    resname = pdb_line_resname(line, membrane_lipid_resnames)
    chain_id = line[21].strip()
    resseq = line[22:26].strip()
    icode = line[26].strip()
    return (chain_id, resseq, icode, resname, atom_name, altloc)


def build_pdb_atom_maps(pdb_path: Path, membrane_lipid_resnames: Set[str] | Sequence[str] | None = None):
    """
    Return maps for matching input atom serials to output atom serials.

    Returns:
      serial_to_key, key_to_serial, serial_to_noalt_key, noalt_key_to_serial,
      serial_to_resname
    where keys include an occurrence index as their last item.
    """
    counters: Dict[Tuple[str, str, str, str, str, str], int] = defaultdict(int)
    counters_noalt: Dict[Tuple[str, str, str, str, str, str], int] = defaultdict(int)
    serial_to_key = {}
    key_to_serial = {}
    serial_to_noalt_key = {}
    noalt_key_to_serial = {}
    serial_to_resname = {}

    for line in pdb_path.read_text().splitlines():
        if not is_pdb_atom_line(line):
            continue
        serial = parse_pdb_serial(line)
        if serial is None:
            continue

        base = atom_record_key(line, include_altloc=True, membrane_lipid_resnames=membrane_lipid_resnames)
        counters[base] += 1
        key = base + (counters[base],)
        serial_to_key[serial] = key
        key_to_serial[key] = serial

        base_noalt = atom_record_key(line, include_altloc=False, membrane_lipid_resnames=membrane_lipid_resnames)
        counters_noalt[base_noalt] += 1
        key_noalt = base_noalt + (counters_noalt[base_noalt],)
        serial_to_noalt_key[serial] = key_noalt
        noalt_key_to_serial[key_noalt] = serial

        serial_to_resname[serial] = base[3]

    return serial_to_key, key_to_serial, serial_to_noalt_key, noalt_key_to_serial, serial_to_resname


def iter_pdb_atom_records(pdb_path: Path, membrane_lipid_resnames: Set[str] | Sequence[str] | None = None):
    """Yield lightweight atom records from a PDB file in file order.

    The returned dictionaries are deliberately based on the PDB text, not on
    OpenMM objects.  This gives us a robust way to track untouched ligand/cofactor
    atoms through the repair workflow even when OpenMM rewrites atom serials,
    chain placement, altloc fields, or HETATM/ATOM formatting.
    """
    for line_no, line in enumerate(pdb_path.read_text().splitlines(), start=1):
        if not is_pdb_atom_line(line):
            continue
        serial = parse_pdb_serial(line)
        if serial is None:
            continue
        yield {
            "line_no": line_no,
            "serial": serial,
            "record": line[0:6].strip(),
            "atom_name": line[12:16].strip(),
            "altloc": line[16].strip(),
            "resname": pdb_line_resname(line, membrane_lipid_resnames),
            "chain_id": line[21].strip(),
            "resseq": line[22:26].strip(),
            "icode": line[26].strip(),
            # PDB formal charge field, columns 79-80.  OpenMM may drop this
            # when rewriting untouched ligand/cofactor atoms, so v6 copies it
            # back exactly for untouched residues.
            "charge": (line.rstrip("\n").ljust(80))[78:80],
        }


def parse_pdb_resseq(line: str) -> Optional[int]:
    try:
        return int(line[22:26])
    except Exception:
        parts = line.split()
        if len(parts) >= 5:
            try:
                return int(parts[4])
            except Exception:
                return None
    return None


def set_pdb_resseq(line: str, resseq: int) -> str:
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n").ljust(80)
    return body[:22] + f"{resseq:4d}" + body[26:] + newline


def pdb_residue_text_key(line: str) -> Tuple[str, str, str]:
    return (line[21].strip(), line[22:26].strip(), line[26].strip())


def sanitize_mixed_residue_pdb(
    input_pdb: Path,
    output_pdb: Path,
    *,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
    mode: str = "auto",
) -> Dict[str, object]:
    """Rewrite residue ids when a PDB text residue key contains mixed molecules.

    Maestro can export HETATM records where unrelated residues share the same
    chain/residue id and are interleaved inside a lipid block.  OpenMM then
    parses them as one residue.  This text-level pass separates such records by
    residue name before PDBFile sees the structure.
    """
    mode = str(mode).lower()
    if mode not in SANITIZE_MIXED_RESIDUES_MODES:
        raise ValueError(
            f"sanitize_mixed_residues must be one of {sorted(SANITIZE_MIXED_RESIDUES_MODES)}, got {mode!r}"
        )
    metadata: Dict[str, object] = {
        "mode": mode,
        "sanitized": False,
        "mixed_residue_key_count": 0,
        "interleaved_residue_key_count": 0,
        "reassigned_residue_count": 0,
        "reordered_atom_record_count": 0,
        "affected_residues": [],
    }
    if mode == "never":
        return metadata

    lines = input_pdb.read_text().splitlines(keepends=True)
    atom_entries: list[dict[str, object]] = []
    used_resseq_by_chain: Dict[str, Set[int]] = defaultdict(set)
    names_by_text_key: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
    first_seen_key_by_text_key: Dict[
        Tuple[str, str, str], Tuple[str, str, str, str]
    ] = {}
    key_order: list[Tuple[str, str, str, str]] = []
    segment_order: list[Tuple[str, str, str, str]] = []
    previous_residue_key: Tuple[str, str, str, str] | None = None

    for line_index, line in enumerate(lines):
        if not is_pdb_atom_line(line):
            continue
        chain_id, resseq_text, icode = pdb_residue_text_key(line)
        resname = pdb_line_resname(line, membrane_lipid_resnames).upper()
        text_key = (chain_id, resseq_text, icode)
        residue_key = (chain_id, resseq_text, icode, resname)
        resseq_int = parse_pdb_resseq(line)
        if resseq_int is not None:
            used_resseq_by_chain[chain_id].add(resseq_int)
        names_by_text_key[text_key].add(resname)
        if text_key not in first_seen_key_by_text_key:
            first_seen_key_by_text_key[text_key] = residue_key
        if residue_key not in key_order:
            key_order.append(residue_key)
        if residue_key != previous_residue_key:
            segment_order.append(residue_key)
            previous_residue_key = residue_key
        atom_entries.append(
            {
                "line_index": line_index,
                "text_key": text_key,
                "residue_key": residue_key,
                "resname": resname,
                "resseq_int": resseq_int,
            }
        )

    mixed_text_keys = {
        text_key for text_key, names in names_by_text_key.items() if len(names) > 1
    }
    seen_segments: Set[Tuple[str, str, str, str]] = set()
    completed_segments: Set[Tuple[str, str, str, str]] = set()
    previous_segment: Tuple[str, str, str, str] | None = None
    interleaved_keys: Set[Tuple[str, str, str, str]] = set()
    for residue_key in segment_order:
        if previous_segment is not None and residue_key != previous_segment:
            completed_segments.add(previous_segment)
        if residue_key in completed_segments:
            interleaved_keys.add(residue_key)
        seen_segments.add(residue_key)
        previous_segment = residue_key

    should_sanitize = mode == "always" or bool(mixed_text_keys or interleaved_keys)
    metadata["mixed_residue_key_count"] = len(mixed_text_keys)
    metadata["interleaved_residue_key_count"] = len(interleaved_keys)
    if not should_sanitize:
        return metadata

    next_resseq_by_chain = {
        chain_id: max(used_resseqs or {0}) + 1
        for chain_id, used_resseqs in used_resseq_by_chain.items()
    }
    key_to_new_resseq: Dict[Tuple[str, str, str, str], int] = {}
    affected: list[dict[str, object]] = []

    for residue_key in key_order:
        chain_id, resseq_text, icode, resname = residue_key
        text_key = (chain_id, resseq_text, icode)
        original_resseq = None
        try:
            original_resseq = int(resseq_text)
        except Exception:
            pass
        keep_original = (
            original_resseq is not None
            and first_seen_key_by_text_key.get(text_key) == residue_key
            and mode != "always"
        )
        if keep_original:
            key_to_new_resseq[residue_key] = original_resseq
            continue
        next_resseq = next_resseq_by_chain.get(chain_id, 1)
        used = used_resseq_by_chain.setdefault(chain_id, set())
        while next_resseq in used and next_resseq <= 9999:
            next_resseq += 1
        if next_resseq > 9999:
            raise RuntimeError(
                "Cannot sanitize mixed PDB residues: residue sequence numbers exceeded 9999."
            )
        used.add(next_resseq)
        next_resseq_by_chain[chain_id] = next_resseq + 1
        key_to_new_resseq[residue_key] = next_resseq
        affected.append(
            {
                "chain": chain_id,
                "original_resseq": resseq_text,
                "icode": icode,
                "resname": resname,
                "new_resseq": next_resseq,
            }
        )

    new_lines = list(lines)
    residue_group_order: list[Tuple[str, str, str, str]] = []
    residue_groups: Dict[Tuple[str, str, str, str], list[str]] = defaultdict(list)
    for entry in atom_entries:
        residue_key = entry["residue_key"]
        if not isinstance(residue_key, tuple):
            continue
        new_resseq = key_to_new_resseq.get(residue_key)
        if new_resseq is None:
            continue
        line_index = int(entry["line_index"])
        old_line = new_lines[line_index]
        current_resseq = parse_pdb_resseq(old_line)
        if current_resseq != new_resseq:
            new_lines[line_index] = set_pdb_resseq(old_line, new_resseq)
        if residue_key not in residue_groups:
            residue_group_order.append(residue_key)
        residue_groups[residue_key].append(new_lines[line_index])

    # OpenMM's PDB parser treats non-contiguous records with the same residue
    # identity as separate residues.  Maestro can place waters/ions between a
    # lipid's heavy atoms and hydrogens while reusing the lipid residue id, so
    # separating the foreign records is not enough: the lipid atom records must
    # also be contiguous before PDBFile parses them.
    grouped_atom_lines = [
        line
        for residue_key in residue_group_order
        for line in residue_groups.get(residue_key, [])
    ]
    atom_line_indices = [int(entry["line_index"]) for entry in atom_entries]
    original_atom_lines = [new_lines[index] for index in atom_line_indices]
    reordered_count = sum(
        1
        for before, after in zip(original_atom_lines, grouped_atom_lines)
        if before != after
    )
    for line_index, grouped_line in zip(atom_line_indices, grouped_atom_lines):
        new_lines[line_index] = grouped_line

    output_pdb.write_text("".join(new_lines), encoding="utf-8")
    metadata.update(
        {
            "sanitized": True,
            "reassigned_residue_count": len(affected),
            "reordered_atom_record_count": reordered_count,
            "affected_residues": affected,
            "affected_residue_count_truncated": 0,
            "output_pdb": str(output_pdb),
        }
    )
    return metadata


def pdb_line_atom_name(line: str) -> str:
    """Return the atom name from a PDB ATOM/HETATM line."""
    return line[12:16].strip()


def pdb_line_element(line: str) -> str:
    """Return the element symbol for a PDB atom line, columns 77-78 or name fallback."""
    body = line.rstrip("\n").ljust(80)
    element = body[76:78].strip()
    if element:
        return element.upper()
    name = pdb_line_atom_name(line)
    stripped = name.lstrip("0123456789")
    if not stripped:
        return ""
    # Two-letter elements only when the name clearly encodes them; for protein
    # atoms a single leading letter is the element in practice.
    return stripped[0].upper()


def pdb_line_is_hydrogen(line: str) -> bool:
    return pdb_line_element(line) in {"H", "D"}


def pdb_line_xyz(line: str) -> Optional[Tuple[float, float, float]]:
    body = line.rstrip("\n").ljust(80)
    try:
        return (float(body[30:38]), float(body[38:46]), float(body[46:54]))
    except ValueError:
        return None


def pdb_line_serial(line: str) -> Optional[int]:
    """Return the atom serial from a PDB atom line, or ``None`` if invalid."""
    try:
        return int(line[6:11])
    except ValueError:
        return None


def set_pdb_serial(line: str, serial: int) -> str:
    """Return the line with a valid fixed-width PDB atom serial."""
    if serial < 1 or serial > 99999:
        raise ValueError(f"PDB atom serial must be in the range 1..99999, got {serial}")
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n").ljust(80)
    return body[:6] + f"{serial:5d}" + body[11:] + newline


def set_pdb_atom_name(line: str, new_name: str) -> str:
    """Return the line with the atom-name field replaced, preserving leading padding."""
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n").ljust(80)
    field = body[12:16]
    leading = len(field) - len(field.lstrip(" "))
    new_field = ((" " * leading) + new_name)[:4].ljust(4)
    return body[:12] + new_field + body[16:] + newline


def canonicalize_nme_atom_names(input_pdb: Path, output_pdb: Path) -> List[Dict[str, str]]:
    """Record NME aliases before OpenMM can silently change atom identities.

    Only atom-name fields change. Reject aliases that would merge atoms instead
    of allowing PDBFile to discard them as duplicates.
    """
    aliases = {"CH3": "C", "HH31": "H1", "HH32": "H2", "HH33": "H3"}
    elements = {"N": "N", "H": "H", "C": "C", "H1": "H", "H2": "H", "H3": "H"}
    lines = input_pdb.read_text().splitlines(keepends=True)
    changes: List[Dict[str, str]] = []
    current_key = None
    seen: Set[str] = set()
    for index, line in enumerate(lines):
        if line[:6].strip() in {"TER", "MODEL", "ENDMDL"}:
            current_key = None
        if not is_pdb_atom_line(line):
            continue
        key = (pdb_residue_text_key(line), line[17:20].strip())
        if key != current_key:
            current_key = key
            seen = set()
        if key[1] != "NME":
            continue
        chain, number, insertion = key[0]
        residue = f"{chain.strip() or '_'}:{number.strip()}"
        if insertion.strip():
            residue += f":{insertion.strip()}"
        old = pdb_line_atom_name(line)
        new = aliases.get(old, old)
        if new in seen:
            raise ValueError(f"Ambiguous NME atom aliases at {residue}: {new}")
        seen.add(new)
        if new in elements and pdb_line_element(line) != elements[new]:
            raise ValueError(f"Unexpected element for NME atom {old} at {residue}")
        if new != old:
            lines[index] = set_pdb_atom_name(line, new)
            changes.append(
                {
                    "residue": residue,
                    "input_atom": old,
                    "output_atom": new,
                    "stage": "NME input canonicalization",
                }
            )
    output_pdb.write_text("".join(lines))
    return changes


def set_pdb_resname(line: str, new_resname: str) -> str:
    """Return the line with the residue-name field (columns 18-20) replaced."""
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n").ljust(80)
    new_field = new_resname.strip().upper()[:3].rjust(3)
    return body[:17] + new_field + body[20:] + newline


def set_pdb_xyz(line: str, x: float, y: float, z: float) -> str:
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n").ljust(80)
    coords = f"{x:8.3f}{y:8.3f}{z:8.3f}"
    return body[:30] + coords + body[54:] + newline


def set_pdb_element(line: str, element: str) -> str:
    """Return the line with the element field (columns 77-78) replaced."""
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n").ljust(80)
    field = element.strip().upper()[:2].rjust(2)
    return body[:76] + field + body[78:] + newline


def _element_from_atom_name(name: str) -> str:
    """Best-effort single-letter element from a heavy-atom name (e.g. SD -> S)."""
    for ch in name:
        if ch.isalpha():
            return ch.upper()
    return ""


def _vec_sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_add(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vec_scale(a: Tuple[float, float, float], s: float) -> Tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vec_unit(a: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    if n < 1e-6:
        return (1.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def reconstruct_oxt_position(
    c_pos: Tuple[float, float, float],
    o_pos: Tuple[float, float, float],
    ca_pos: Tuple[float, float, float],
    bond_length: float = 1.25,
) -> Tuple[float, float, float]:
    """Return an approximate OXT position for a trigonal-planar C-terminal carboxyl.

    OXT is placed on the carboxyl carbon roughly opposite the bisector of the
    C->CA and C->O directions, giving a chemically reasonable carboxylate that
    OpenMM/Amber templates match.  Coordinates are in angstrom; the geometry is
    approximate and should be relaxed by minimization before production MD.
    """
    u_ca = _vec_unit(_vec_sub(ca_pos, c_pos))
    u_o = _vec_unit(_vec_sub(o_pos, c_pos))
    direction = _vec_unit(_vec_scale(_vec_add(u_ca, u_o), -1.0))
    return _vec_add(c_pos, _vec_scale(direction, bond_length))


def _effective_protein_parent(resname: str, substitutions: Dict[str, Tuple[str, Dict[str, str]]]) -> Optional[str]:
    """Return the standard protein parent for a residue name, or None if not protein.

    Force-field protonation variants (HID/HIE/HIP/ASH/GLH/LYN/CYX/CYM/HSD/...) are
    recognized as protein so their chain termini are still handled; only the
    substitution branch relies on a residue having a known heavy-atom set.
    """
    upper = resname.upper()
    if upper in substitutions:
        return substitutions[upper][0]
    if upper in STANDARD_AA_HEAVY_ATOMS:
        return upper
    if upper in PROTEIN_RESNAMES:
        return upper
    return None


def remove_deleted_atom_conect(
    original: List[str], edited: List[str], drop_indices: Set[int]
) -> List[str]:
    """Remove only connectivity involving atoms this normalization deleted.

    Shared CONECT records outside MODEL blocks must have an unambiguous deletion
    status across models. Malformed or unknown endpoints still fail validation.
    """
    if not drop_indices:
        return edited
    status: Dict[int, Dict[int, bool]] = defaultdict(dict)
    model = 0
    next_model = 0
    for index, line in enumerate(original):
        kind = line[:6].strip()
        if kind == "MODEL":
            next_model += 1
            model = next_model
        elif kind == "ENDMDL":
            model = 0
        elif is_pdb_atom_line(line):
            serial = pdb_line_serial(line)
            if serial is not None:
                if model in status[serial]:
                    raise ValueError(f"Duplicate atom serial {serial} during normalization")
                status[serial][model] = index in drop_indices

    def deleted(serial: int, model: int) -> bool:
        by_model = status.get(serial, {})
        if model:
            return by_model.get(model, False)
        values = set(by_model.values())
        if len(values) > 1:
            raise ValueError(f"Ambiguous shared CONECT deletion for serial {serial}")
        return values == {True}

    result: List[str] = []
    model = next_model = 0
    for line in edited:
        kind = line[:6].strip()
        if kind == "MODEL":
            next_model += 1
            model = next_model
        elif kind == "ENDMDL":
            model = 0
        if kind == "CONECT":
            # Do not use the permissive CONECT parser here: malformed fields
            # must not disappear when normalization also removes valid atoms.
            try:
                fields = [
                    int(line[i : i + 5])
                    for i in range(6, len(line.rstrip()), 5)
                    if line[i : i + 5].strip()
                ]
            except ValueError as exc:
                raise ValueError("Malformed CONECT during normalization") from exc
            if len(fields) < 2:
                result.append(line)
                continue
            if any(
                serial not in status or (model and model not in status[serial])
                for serial in fields
            ):
                raise ValueError("Dangling CONECT endpoint during normalization")
            flags = [deleted(serial, model) for serial in fields]
            if flags[0]:
                continue
            destinations = [
                serial for serial, drop in zip(fields[1:], flags[1:]) if not drop
            ]
            if not destinations:
                continue
            if any(flags):
                line = (
                    "CONECT"
                    + "".join(f"{serial:5d}" for serial in [fields[0], *destinations])
                    + "\n"
                )
        result.append(line)
    return result


def normalize_nonstandard_residues_pdb(
    input_pdb: Path,
    output_pdb: Path,
    *,
    mode: str = "auto",
    reconstruct_terminal_oxt: bool = True,
    terminal_treatment: str = "charged",
    substitutions: Dict[str, Tuple[str, Dict[str, str]]] | None = None,
) -> Dict[str, object]:
    """Normalize non-standard residues and free C-termini at the PDB text level.

    This text-level pass runs before OpenMM parses the structure and performs
    three preparatory operations so that standard force-field templates match:

    * Maps common non-standard / chemically modified amino acids (for example
      ``MSE``, ``SEP``, ``PTR``, ``KCX``, ``CSO``, ``HYP``) onto their standard
      parent residue.  It applies any required atom renames (such as selenium to
      sulfur for ``MSE``), drops modification-specific side-chain heavy atoms, and
      drops the residue's existing hydrogens so the repair step rebuilds standard
      hydrogens.
    * Deprotonates protonated free C-termini by removing the acidic carboxyl
      proton (``HXT`` and aliases).  Amber/OpenMM model the free C-terminus as a
      deprotonated carboxylate, so an explicit ``HXT`` makes template matching
      fail with "the set of atoms matches ... but the bonds are different".
    * Optionally reconstructs a missing ``OXT`` on the terminal residue of each
      chain (renaming ``OT1``/``OT2`` aliases when present).  A C-terminal residue
      that carries only a backbone carbonyl ``O`` triggers OpenMM's "Perhaps the
      chain is missing a terminal group?" error; adding ``OXT`` completes the
      standard carboxylate.

    Returns a metadata dictionary describing the changes.  When ``mode`` is
    ``"auto"`` the output file is only written if at least one change is made;
    when ``mode`` is ``"always"`` the output is always written; ``"never"``
    disables the pass entirely. ``terminal_treatment`` separates alias-only or
    no terminal edits from the legacy charged-terminal behavior. The workflow
    invokes this helper separately for residue normalization and terminal policy.
    """
    if terminal_treatment not in {"none", "aliases", "charged"}:
        raise ValueError("terminal_treatment must be none, aliases, or charged")
    mode = str(mode).lower()
    if mode not in FIX_NONSTANDARD_RESIDUES_MODES:
        raise ValueError(
            f"fix_nonstandard_residues must be one of {sorted(FIX_NONSTANDARD_RESIDUES_MODES)}, got {mode!r}"
        )
    table = dict(
        NONSTANDARD_RESIDUE_SUBSTITUTIONS if substitutions is None else substitutions
    )
    metadata: Dict[str, object] = {
        "mode": mode,
        "normalized": False,
        "substituted_residues": [],
        "deprotonated_termini": [],
        "reconstructed_oxt": [],
        "renamed_terminal_oxygens": [],
        "skipped_terminal_repairs": [],
    }
    if mode == "never":
        return metadata

    lines = input_pdb.read_text().splitlines(keepends=True)

    # First pass: group atom records into residues in file order.  PDB chain IDs
    # are not unique segment identifiers: TER records can split multiple chains
    # that reuse the same (often blank) ID, and MODEL records repeat the same
    # topology.  Retain those boundaries so every molecular segment is handled
    # independently.
    residues: List[Dict[str, object]] = []
    current_key: Optional[Tuple[int, int, str, str, str]] = None
    model_index = 0
    segment_index = 0
    for index, line in enumerate(lines):
        record_name = line[0:6].strip().upper()
        if record_name == "MODEL":
            model_index += 1
            segment_index = 0
            current_key = None
            continue
        if record_name in {"TER", "ENDMDL"}:
            segment_index += 1
            current_key = None
            continue
        if not is_pdb_atom_line(line):
            continue
        chain_id, resseq_text, icode = pdb_residue_text_key(line)
        key = (model_index, segment_index, chain_id, resseq_text, icode)
        if key != current_key:
            residues.append(
                {
                    "model": model_index,
                    "segment": segment_index,
                    "chain": chain_id,
                    "resseq": resseq_text,
                    "icode": icode,
                    "resname": line[17:20].strip().upper(),
                    "atom_indices": [],
                }
            )
            current_key = key
        residues[-1]["atom_indices"].append(index)  # type: ignore[index]

    # Parse explicit connectivity as an undirected graph.  A backbone carbon
    # bonded to another residue is not a free terminus and must not gain OXT.
    conect_neighbors: Dict[int, Set[int]] = defaultdict(set)
    for source, destinations in parse_conect_records(input_pdb).items():
        for destination in destinations:
            conect_neighbors[source].add(destination)
            conect_neighbors[destination].add(source)

    atom_serial_to_residues: Dict[int, Set[int]] = defaultdict(set)
    used_atom_serials: Set[int] = set()
    for residue_index, residue in enumerate(residues):
        for atom_index in residue["atom_indices"]:  # type: ignore[union-attr]
            serial = pdb_line_serial(lines[atom_index])
            if serial is not None:
                atom_serial_to_residues[serial].add(residue_index)
                used_atom_serials.add(serial)

    # Identify the last protein residue in every consecutive protein/cap run.
    # Ligands/cofactors break a run, as do TER/MODEL boundaries.  A following
    # NME cap or an explicit inter-residue bond marks the residue as non-free.
    cterminal_repair_status: Dict[int, Optional[str]] = {}
    current_run: List[int] = []
    current_segment_key: Optional[Tuple[int, int, str]] = None

    def _finish_protein_cap_run() -> None:
        if not current_run:
            return
        protein_indices = [
            index
            for index in current_run
            if _effective_protein_parent(str(residues[index]["resname"]), table)
            is not None
        ]
        if not protein_indices:
            return
        last_protein_index = protein_indices[-1]
        last_position = current_run.index(last_protein_index)
        trailing_residues = current_run[last_position + 1 :]
        if any(
            str(residues[index]["resname"]).upper() == "NME"
            for index in trailing_residues
        ):
            cterminal_repair_status[last_protein_index] = "capped_by_nme"
            return

        carbon_serials = []
        for atom_index in residues[last_protein_index]["atom_indices"]:  # type: ignore[union-attr]
            if pdb_line_atom_name(lines[atom_index]) != "C":
                continue
            serial = pdb_line_serial(lines[atom_index])
            if serial is not None:
                carbon_serials.append(serial)
        has_external_carbon_bond = any(
            neighbor_residue_index != last_protein_index
            and residues[neighbor_residue_index]["model"]
            == residues[last_protein_index]["model"]
            for serial in carbon_serials
            for neighbor in conect_neighbors.get(serial, set())
            for neighbor_residue_index in atom_serial_to_residues.get(neighbor, set())
        )
        cterminal_repair_status[last_protein_index] = (
            "external_c_bond" if has_external_carbon_bond else None
        )

    for residue_index, residue in enumerate(residues):
        segment_key = (
            int(residue["model"]),
            int(residue["segment"]),
            str(residue["chain"]),
        )
        if segment_key != current_segment_key:
            _finish_protein_cap_run()
            current_run = []
            current_segment_key = segment_key

        resname = str(residue["resname"]).upper()
        if (
            _effective_protein_parent(resname, table) is not None
            or resname in CAP_RESNAMES
        ):
            current_run.append(residue_index)
        else:
            _finish_protein_cap_run()
            current_run = []
    _finish_protein_cap_run()

    used_atom_serials.update(
        serial
        for line in lines
        if line[:6].strip() == "TER"
        and (serial := pdb_line_serial(line)) is not None
    )
    next_atom_serial = max(used_atom_serials, default=0) + 1

    def _allocate_atom_serial() -> int:
        nonlocal next_atom_serial
        while next_atom_serial <= 99999 and next_atom_serial in used_atom_serials:
            next_atom_serial += 1
        if next_atom_serial > 99999:
            next_atom_serial = 1
            while next_atom_serial in used_atom_serials and next_atom_serial <= 99999:
                next_atom_serial += 1
        if next_atom_serial > 99999:
            raise RuntimeError(
                "Cannot reconstruct OXT: no unused PDB atom serial is available."
            )
        serial = next_atom_serial
        used_atom_serials.add(serial)
        next_atom_serial += 1
        return serial

    substituted: List[Dict[str, object]] = []
    deprotonated: List[Dict[str, object]] = []
    reconstructed: List[Dict[str, object]] = []
    renamed_oxygens: List[Dict[str, object]] = []
    skipped_terminal_repairs: List[Dict[str, object]] = []
    drop_indices: Set[int] = set()
    # index -> replacement line
    line_edits: Dict[int, str] = {}
    # index -> list of extra lines to emit immediately after that index
    line_inserts: Dict[int, List[str]] = {}

    for residue_index, residue in enumerate(residues):
        resname = str(residue["resname"])
        atom_indices: List[int] = list(residue["atom_indices"])  # type: ignore[arg-type]
        is_cterminus = residue_index in cterminal_repair_status

        # --- Non-standard residue substitution -------------------------------
        if resname in table:
            parent, renames = table[resname]
            allowed = set(STANDARD_AA_HEAVY_ATOMS.get(parent, set())) | {"OXT"}
            dropped_atoms: List[str] = []
            for atom_index in atom_indices:
                line = lines[atom_index]
                name = pdb_line_atom_name(line)
                renamed = renames.get(name, name)
                if pdb_line_is_hydrogen(line):
                    drop_indices.add(atom_index)
                    continue
                if renamed not in allowed:
                    drop_indices.add(atom_index)
                    dropped_atoms.append(name)
                    continue
                new_line = line
                if renamed != name:
                    new_line = set_pdb_atom_name(new_line, renamed)
                    element = _element_from_atom_name(renamed)
                    if element:
                        new_line = set_pdb_element(new_line, element)
                new_line = set_pdb_resname(new_line, parent)
                line_edits[atom_index] = new_line
            substituted.append(
                {
                    "chain": residue["chain"],
                    "resseq": residue["resseq"],
                    "icode": residue["icode"],
                    "from": resname,
                    "to": parent,
                    "dropped_atoms": dropped_atoms,
                }
            )
            resname = parent  # for downstream terminus handling

        if not is_cterminus or terminal_treatment == "none":
            continue

        terminal_skip_reason = cterminal_repair_status[residue_index]
        if terminal_skip_reason is not None:
            skipped_terminal_repairs.append(
                {
                    "chain": residue["chain"],
                    "resseq": residue["resseq"],
                    "icode": residue["icode"],
                    "resname": resname,
                    "reason": terminal_skip_reason,
                }
            )
            continue

        # Effective (post-substitution) atom names for this residue.
        def _current_name(atom_index: int) -> str:
            edited = line_edits.get(atom_index)
            source = edited if edited is not None else lines[atom_index]
            return pdb_line_atom_name(source)

        live_indices = [i for i in atom_indices if i not in drop_indices]
        present_names = {_current_name(i) for i in live_indices}

        # --- Terminal-oxygen alias renaming ----------------------------------
        for atom_index in live_indices:
            name = _current_name(atom_index)
            alias = TERMINAL_OXYGEN_ALIASES.get(name)
            if alias is None or alias in present_names:
                continue
            source = line_edits.get(atom_index, lines[atom_index])
            line_edits[atom_index] = set_pdb_element(
                set_pdb_atom_name(source, alias), "O"
            )
            present_names.discard(name)
            present_names.add(alias)
            renamed_oxygens.append(
                {
                    "chain": residue["chain"],
                    "resseq": residue["resseq"],
                    "icode": residue["icode"],
                    "resname": resname,
                    "from": name,
                    "to": alias,
                }
            )

        # --- Deprotonate protonated free C-terminus --------------------------
        removed_protons: List[str] = []
        for atom_index in list(live_indices):
            if atom_index in drop_indices:
                continue
            name = _current_name(atom_index)
            if (
                terminal_treatment == "charged"
                and name in TERMINAL_ACID_PROTON_NAMES
                and pdb_line_is_hydrogen(lines[atom_index])
            ):
                drop_indices.add(atom_index)
                removed_protons.append(name)
        if removed_protons:
            live_indices = [i for i in live_indices if i not in drop_indices]
            present_names = {_current_name(i) for i in live_indices}
            deprotonated.append(
                {
                    "chain": residue["chain"],
                    "resseq": residue["resseq"],
                    "icode": residue["icode"],
                    "resname": resname,
                    "removed_protons": removed_protons,
                }
            )

        # --- Reconstruct a missing OXT ---------------------------------------
        if not reconstruct_terminal_oxt or terminal_treatment != "charged":
            continue
        if "OXT" in present_names:
            continue
        if (
            "O" not in present_names
            or "C" not in present_names
            or "CA" not in present_names
        ):
            skipped_terminal_repairs.append(
                {
                    "chain": residue["chain"],
                    "resseq": residue["resseq"],
                    "icode": residue["icode"],
                    "resname": resname,
                    "reason": "missing_backbone_atom",
                }
            )
            continue

        def _find_index(target: str) -> Optional[int]:
            for atom_index in live_indices:
                if _current_name(atom_index) == target:
                    return atom_index
            return None

        c_index = _find_index("C")
        o_index = _find_index("O")
        ca_index = _find_index("CA")
        if c_index is None or o_index is None or ca_index is None:
            continue
        c_pos = pdb_line_xyz(lines[c_index])
        o_pos = pdb_line_xyz(lines[o_index])
        ca_pos = pdb_line_xyz(lines[ca_index])
        if c_pos is None or o_pos is None or ca_pos is None:
            skipped_terminal_repairs.append(
                {
                    "chain": residue["chain"],
                    "resseq": residue["resseq"],
                    "icode": residue["icode"],
                    "resname": resname,
                    "reason": "invalid_coordinates",
                }
            )
            continue
        oxt_pos = reconstruct_oxt_position(c_pos, o_pos, ca_pos)
        o_source = line_edits.get(o_index, lines[o_index])
        oxt_line = set_pdb_atom_name(o_source, "OXT")
        oxt_line = set_pdb_serial(oxt_line, _allocate_atom_serial())
        oxt_line = set_pdb_resname(oxt_line, resname)
        oxt_line = set_pdb_xyz(oxt_line, *oxt_pos)
        # Blank the PDB formal-charge field on the reconstructed atom.
        oxt_line = set_pdb_formal_charge_field(oxt_line, "  ")
        # Emit OXT right after the last live atom of the residue so it stays
        # inside the residue's contiguous atom block.
        anchor_index = live_indices[-1] if live_indices else o_index
        line_inserts.setdefault(anchor_index, []).append(oxt_line)
        reconstructed.append(
            {
                "chain": residue["chain"],
                "resseq": residue["resseq"],
                "icode": residue["icode"],
                "resname": resname,
                "position": [round(value, 3) for value in oxt_pos],
            }
        )

    changed = bool(
        substituted
        or deprotonated
        or reconstructed
        or renamed_oxygens
        or drop_indices
        or line_edits
    )
    metadata.update(
        {
            "substituted_residues": substituted,
            "substituted_residue_count": len(substituted),
            "deprotonated_termini": deprotonated,
            "reconstructed_oxt": reconstructed,
            "renamed_terminal_oxygens": renamed_oxygens,
            "skipped_terminal_repairs": skipped_terminal_repairs,
            "skipped_terminal_repair_count": len(skipped_terminal_repairs),
        }
    )

    if not (changed or mode == "always"):
        return metadata

    new_lines: List[str] = []
    for index, line in enumerate(lines):
        if index not in drop_indices:
            new_lines.append(line_edits.get(index, line))
        for extra in line_inserts.get(index, []):
            new_lines.append(extra)

    new_lines = remove_deleted_atom_conect(lines, new_lines, drop_indices)
    output_pdb.write_text("".join(new_lines), encoding="utf-8")
    metadata["normalized"] = True
    metadata["output_pdb"] = str(output_pdb)
    return metadata


def iter_pdb_residue_names(pdb_path: Path, membrane_lipid_resnames: Set[str] | Sequence[str] | None = None):
    """Yield residue names from PDB text in residue order."""
    previous_key = None
    for rec in iter_pdb_atom_records(pdb_path, membrane_lipid_resnames):
        key = (rec["chain_id"], rec["resseq"], rec["icode"], rec["resname"])
        if key == previous_key:
            continue
        previous_key = key
        yield rec["resname"]


def normalize_membrane_lipid_names_from_pdb(
    topology,
    source_pdb: Path,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> Dict[str, int]:
    """Restore configured 4-character lipid names on an OpenMM topology."""
    lipid_resnames = normalize_membrane_lipid_resnames(membrane_lipid_resnames)
    raw_names = list(iter_pdb_residue_names(source_pdb, lipid_resnames))
    residues = list(topology.residues())
    counts: Dict[str, int] = {}
    if len(raw_names) != len(residues):
        return counts
    for residue, raw_name in zip(residues, raw_names):
        upper = raw_name.upper()
        if upper not in lipid_resnames:
            continue
        if residue.name != upper:
            residue.name = upper
        counts[upper] = counts.get(upper, 0) + 1
    return dict(sorted(counts.items()))


def untouched_atom_order_map(
    source_pdb: Path,
    output_pdb: Path,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> Tuple[Dict[int, int], int, int]:
    """Map untouched source atom serials to output atom serials by file order.

    Identity matching can fail after OpenMM split/merge/write operations because
    chain IDs or residue formatting may be normalized.  Ligands/cofactors are not
    edited by this script, however, so their relative atom order is stable.  This
    function therefore provides a conservative fallback mapping for atoms whose
    residue names are outside PROTEIN_RESNAMES/CAP_RESNAMES.

    Returns (old_to_new, n_source_untouched, n_output_untouched).  If the counts
    differ, the map is returned empty because order-based matching would be unsafe.
    """
    source_atoms = [
        rec for rec in iter_pdb_atom_records(source_pdb, membrane_lipid_resnames)
        if residue_name_is_untouched(rec["resname"], membrane_lipid_resnames)
    ]
    output_atoms = [
        rec for rec in iter_pdb_atom_records(output_pdb, membrane_lipid_resnames)
        if residue_name_is_untouched(rec["resname"], membrane_lipid_resnames)
    ]

    if len(source_atoms) != len(output_atoms):
        return {}, len(source_atoms), len(output_atoms)

    order_map: Dict[int, int] = {}
    for source_rec, output_rec in zip(source_atoms, output_atoms):
        # Guard against accidental mapping of unrelated atoms.  Residue names and
        # atom names should match for untouched molecules.  If either differs,
        # the source/output atom order is not trustworthy enough for CONECT.
        if source_rec["resname"].upper() != output_rec["resname"].upper():
            return {}, len(source_atoms), len(output_atoms)
        if source_rec["atom_name"].upper() != output_rec["atom_name"].upper():
            return {}, len(source_atoms), len(output_atoms)
        order_map[source_rec["serial"]] = output_rec["serial"]

    return order_map, len(source_atoms), len(output_atoms)


def untouched_atom_trailing_block_map(
    source_pdb: Path,
    output_pdb: Path,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> Tuple[Dict[int, int], int, int, int]:
    """Map untouched input atoms to the final output atom block by order.

    This is the most reliable map for this script's split/repair/merge workflow:
    repair_modeller.add(untouched_modeller.topology, ...) appends the untouched
    residues after the repaired protein/cap subset.  Therefore the last N atom
    records in the written PDB correspond, in order, to the N untouched input
    atoms.

    We intentionally do not reject the map because OpenMM may rewrite atom-name
    justification, element-derived capitalization, chain IDs, residue numbers, or
    ATOM/HETATM formatting.  The atoms themselves were not edited.

    Returns (old_to_new, n_source_untouched, n_output_atoms, n_name_mismatches).
    """
    source_atoms = [
        rec for rec in iter_pdb_atom_records(source_pdb, membrane_lipid_resnames)
        if residue_name_is_untouched(rec["resname"], membrane_lipid_resnames)
    ]
    output_atoms = list(iter_pdb_atom_records(output_pdb, membrane_lipid_resnames))

    if not source_atoms:
        return {}, 0, len(output_atoms), 0
    if len(output_atoms) < len(source_atoms):
        return {}, len(source_atoms), len(output_atoms), 0

    output_block = output_atoms[-len(source_atoms):]
    order_map: Dict[int, int] = {}
    name_mismatches = 0
    for source_rec, output_rec in zip(source_atoms, output_block):
        if source_rec["resname"].upper() != output_rec["resname"].upper():
            name_mismatches += 1
        if source_rec["atom_name"].upper() != output_rec["atom_name"].upper():
            name_mismatches += 1
        order_map[source_rec["serial"]] = output_rec["serial"]

    return order_map, len(source_atoms), len(output_atoms), name_mismatches


def set_pdb_formal_charge_field(line: str, charge: str) -> str:
    """Return an ATOM/HETATM line with PDB columns 79-80 set to charge.

    PDB formal charge is a two-character field in columns 79-80, such as
    "1+", "2-", or two spaces.  We preserve the source text exactly instead of
    interpreting it, because some preparation tools use slightly different but
    still PDB-like formatting.
    """
    newline = "\n" if line.endswith("\n") else ""
    body = line.rstrip("\n")
    body = body.ljust(80)
    charge = (charge or "  ")[:2].ljust(2)
    return body[:78] + charge + body[80:] + newline


def preserve_untouched_formal_charges(
    source_pdb: Path,
    output_pdb: Path,
    quiet: bool = False,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> int:
    """Copy PDB formal charge fields for untouched ligand/cofactor atoms.

    OpenMM's PDB writer may drop atom formal-charge text from columns 79-80
    even when the ligand/cofactor atoms are otherwise left untouched.  This
    post-processing step remaps input untouched atoms to output untouched atoms
    using the same trailing-block strategy as the CONECT preservation code, then
    copies the charge field exactly.  It copies blank fields too, so the output
    mirrors the input for all untouched residues rather than accidentally
    inheriting any writer-generated charge text.
    """
    source_atoms = [
        rec for rec in iter_pdb_atom_records(source_pdb, membrane_lipid_resnames)
        if residue_name_is_untouched(rec["resname"], membrane_lipid_resnames)
    ]
    if not source_atoms:
        return 0

    # Prefer the permissive trailing-block map, because the script appends the
    # untouched molecules after the repaired protein/caps.  Add the stricter
    # same-residue map first only as a fallback where trailing-map information is
    # unavailable; the trailing map is allowed to override it.
    strict_map, _, _ = untouched_atom_order_map(source_pdb, output_pdb, membrane_lipid_resnames)
    trailing_map, n_source_untouched, n_output_atoms, n_name_mismatches = untouched_atom_trailing_block_map(
        source_pdb,
        output_pdb,
        membrane_lipid_resnames,
    )

    old_to_new: Dict[int, int] = {}
    old_to_new.update(strict_map)
    old_to_new.update(trailing_map)

    if not old_to_new:
        if not quiet:
            print(
                "WARNING: could not preserve ligand/cofactor formal charge fields because untouched atoms could not be remapped.",
                file=sys.stderr,
            )
        return 0

    new_serial_to_charge: Dict[int, str] = {}
    nonblank_source_charges = 0
    skipped_source_atoms = 0
    for rec in source_atoms:
        old_serial = rec["serial"]
        new_serial = old_to_new.get(old_serial)
        if new_serial is None:
            skipped_source_atoms += 1
            continue
        charge = rec.get("charge", "  ")
        if charge.strip():
            nonblank_source_charges += 1
        new_serial_to_charge[new_serial] = charge

    if not new_serial_to_charge:
        return 0

    output_lines = output_pdb.read_text().splitlines(keepends=True)
    changed_lines = 0
    copied_nonblank_charges = 0
    remapped_output_atoms = 0
    new_lines: List[str] = []

    for line in output_lines:
        if is_pdb_atom_line(line):
            serial = parse_pdb_serial(line)
            if serial in new_serial_to_charge:
                remapped_output_atoms += 1
                charge = new_serial_to_charge[serial]
                old_charge = (line.rstrip("\n").ljust(80))[78:80]
                new_line = set_pdb_formal_charge_field(line, charge)
                if new_line != line:
                    changed_lines += 1
                if charge.strip():
                    copied_nonblank_charges += 1
                line = new_line
        new_lines.append(line)

    output_pdb.write_text("".join(new_lines))

    if not quiet:
        msg = (
            f"Preserved PDB formal-charge fields for {remapped_output_atoms} ligand/cofactor atom record(s); "
            f"{copied_nonblank_charges} nonblank charge field(s) copied."
        )
        if changed_lines:
            msg += f" Updated {changed_lines} output atom line(s)."
        if skipped_source_atoms:
            msg += f" Skipped {skipped_source_atoms} untouched source atom(s) that could not be remapped."
        if n_output_atoms < n_source_untouched:
            msg += (
                f" Untouched-atom count mismatch: source has {n_source_untouched}, "
                f"output has only {n_output_atoms} total atom records."
            )
        elif n_name_mismatches:
            msg += f" Used trailing-block atom mapping despite {n_name_mismatches} text-field mismatch(es)."
        print(msg, file=sys.stderr)

    return remapped_output_atoms


def parse_conect_records(pdb_path: Path) -> Dict[int, List[int]]:
    """Parse PDB CONECT records as directed adjacency lists."""
    conect: Dict[int, List[int]] = {}
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("CONECT"):
            continue
        fields: List[int] = []
        # Strict PDB-style fixed-width fields first.
        for i in range(6, len(line), 5):
            chunk = line[i : i + 5].strip()
            if not chunk:
                continue
            try:
                fields.append(int(chunk))
            except ValueError:
                fields = []
                break
        # Fallback for whitespace-formatted CONECT records.
        if not fields:
            for item in line.split()[1:]:
                try:
                    fields.append(int(item))
                except ValueError:
                    pass
        if len(fields) < 2:
            continue
        src = fields[0]
        conect.setdefault(src, [])
        seen = set(conect[src])
        for dst in fields[1:]:
            if dst == src or dst in seen:
                continue
            conect[src].append(dst)
            seen.add(dst)
    return conect


def parse_conect_lines(pdb_path: Path) -> List[Tuple[int, List[int]]]:
    """Parse raw PDB CONECT records while preserving record order and grouping.

    Unlike parse_conect_records(), this does not de-duplicate destinations and
    it does not combine multiple records with the same source atom.  That is
    intentional: many tools write ligand connectivity as directed CONECT records
    whose exact line count/grouping should survive a PDB rewrite.
    """
    records: List[Tuple[int, List[int]]] = []
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("CONECT"):
            continue
        fields: List[int] = []
        fixed_width_failed = False
        for i in range(6, len(line), 5):
            chunk = line[i : i + 5].strip()
            if not chunk:
                continue
            try:
                fields.append(int(chunk))
            except ValueError:
                fixed_width_failed = True
                break
        if fixed_width_failed or len(fields) < 2:
            fields = []
            for item in line.split()[1:]:
                try:
                    fields.append(int(item))
                except ValueError:
                    pass
        if len(fields) >= 2:
            records.append((fields[0], fields[1:]))
    return records


def residue_name_is_untouched(
    resname: str,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> bool:
    upper = resname.upper()
    lipid_resnames = membrane_lipid_resname_aliases(membrane_lipid_resnames)
    return upper not in PROTEIN_RESNAMES and upper not in CAP_RESNAMES and upper not in lipid_resnames


def add_edge_once(adjacency: Dict[int, List[int]], src: int, dst: int) -> None:
    if src == dst:
        return
    adjacency.setdefault(src, [])
    if dst not in adjacency[src]:
        adjacency[src].append(dst)


def format_conect_line(src: int, dsts: Sequence[int]) -> List[str]:
    """Format one source atom's connections as one or more PDB CONECT lines."""
    lines = []
    for i in range(0, len(dsts), 4):
        chunk = dsts[i : i + 4]
        lines.append("CONECT" + f"{src:5d}" + "".join(f"{dst:5d}" for dst in chunk) + "\n")
    return lines


def preserve_untouched_conect_records(
    source_pdb: Path,
    output_pdb: Path,
    quiet: bool = False,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> int:
    """
    Reinsert CONECT records for ligands/cofactors/other untouched residues.

    OpenMM's PDB writer may not preserve arbitrary ligand CONECT records after
    the repair/merge workflow.  We therefore copy input CONECT records involving
    untouched residues and remap atom serials to the output PDB.

    v5 fix: preserve raw input CONECT records, not just unique graph edges.
    Earlier versions parsed CONECT as an adjacency graph and reserialized it,
    which can merge duplicate source records and change the number/grouping of
    lines.  This version remaps each input CONECT line that involves an
    untouched residue and writes one output line for that input line whenever
    possible.  Identity matching is retained only as a fallback for protein-side
    atoms in rare protein-ligand cross-links.
    """
    source_conect_lines = parse_conect_lines(source_pdb)
    if not source_conect_lines:
        return 0

    (
        source_serial_to_key,
        _,
        source_serial_to_noalt_key,
        _,
        source_serial_to_resname,
    ) = build_pdb_atom_maps(source_pdb, membrane_lipid_resnames)
    _, output_key_to_serial, _, output_noalt_key_to_serial, _ = build_pdb_atom_maps(output_pdb, membrane_lipid_resnames)

    # Primary map: input untouched atoms -> trailing untouched output block.
    # This matches the script's workflow: the repaired protein/caps are written
    # first and untouched ligands/cofactors are appended after them.
    untouched_order_map, n_source_untouched, n_output_atoms, n_name_mismatches = untouched_atom_trailing_block_map(
        source_pdb,
        output_pdb,
        membrane_lipid_resnames,
    )

    # Strict identity/order map retained only as an additional fallback.  It is
    # not allowed to override the trailing-block map.
    strict_untouched_order_map, _, _ = untouched_atom_order_map(source_pdb, output_pdb, membrane_lipid_resnames)

    old_to_new: Dict[int, int] = {}
    old_to_new.update(strict_untouched_order_map)
    old_to_new.update(untouched_order_map)

    # Identity fallback for any atoms not covered by the untouched maps,
    # especially the protein atom in a protein-ligand CONECT record.
    for old_serial, key in source_serial_to_key.items():
        if old_serial in old_to_new:
            continue
        new_serial = output_key_to_serial.get(key)
        if new_serial is None:
            noalt_key = source_serial_to_noalt_key.get(old_serial)
            if noalt_key is not None:
                new_serial = output_noalt_key_to_serial.get(noalt_key)
        if new_serial is not None:
            old_to_new[old_serial] = new_serial

    # Any output CONECT line involving these serials corresponds to the untouched
    # input molecules and should be replaced by the remapped original records,
    # otherwise OpenMM-generated partial ligand CONECT records can duplicate or
    # conflict with the preserved raw records.
    output_untouched_serials: Set[int] = set(untouched_order_map.values())

    remapped_conect_lines: List[str] = []
    preserved_records = 0
    preserved_fields = 0
    skipped_records = 0
    skipped_fields = 0
    considered_records = 0

    for old_src, old_dsts in source_conect_lines:
        src_resname = source_serial_to_resname.get(old_src, "")
        dst_resnames = [source_serial_to_resname.get(old_dst, "") for old_dst in old_dsts]

        # Only preserve records involving the untouched part of the system.
        # Standard protein connectivity should be inferred from force-field
        # templates.  Protein-ligand/cofactor cross-links are kept if all atoms
        # can be remapped, but users should still treat covalent adducts as a
        # parameterization problem rather than a pure PDB cleanup problem.
        if not (
            residue_name_is_untouched(src_resname, membrane_lipid_resnames)
            or any(residue_name_is_untouched(dst_resname, membrane_lipid_resnames) for dst_resname in dst_resnames)
        ):
            continue

        considered_records += 1
        new_src = old_to_new.get(old_src)
        if new_src is None:
            skipped_records += 1
            skipped_fields += len(old_dsts)
            continue

        new_dsts: List[int] = []
        line_skipped_fields = 0
        for old_dst in old_dsts:
            new_dst = old_to_new.get(old_dst)
            if new_dst is None:
                line_skipped_fields += 1
                continue
            # Preserve the raw direction/grouping, but avoid invalid self-links.
            if new_dst == new_src:
                line_skipped_fields += 1
                continue
            new_dsts.append(new_dst)

        if not new_dsts:
            skipped_records += 1
            skipped_fields += line_skipped_fields
            continue

        # PDB CONECT allows up to four bonded atom serials per line.  Most input
        # records already have at most four; if a whitespace-formatted input line
        # had more, split it without otherwise regrouping records.
        remapped_conect_lines.extend(format_conect_line(new_src, new_dsts))
        preserved_records += 1
        preserved_fields += len(new_dsts)
        skipped_fields += line_skipped_fields

    original_output_lines = output_pdb.read_text().splitlines(keepends=True)
    retained_output_conect_lines: List[str] = []
    body_lines: List[str] = []

    for line in original_output_lines:
        if line.startswith("END"):
            continue
        if not line.startswith("CONECT"):
            body_lines.append(line)
            continue

        # Keep non-ligand/non-cofactor CONECT records already generated by
        # OpenMM, such as records for added caps.  Drop output CONECT records
        # involving untouched atoms because they are replaced by the input's raw,
        # remapped records below.
        parsed = parse_conect_line_text(line)
        if parsed is None:
            retained_output_conect_lines.append(line if line.endswith("\n") else line + "\n")
            continue
        src, dsts = parsed
        if src in output_untouched_serials or any(dst in output_untouched_serials for dst in dsts):
            continue
        retained_output_conect_lines.append(line if line.endswith("\n") else line + "\n")

    with open(output_pdb, "w") as f:
        f.writelines(body_lines)
        f.writelines(retained_output_conect_lines)
        f.writelines(remapped_conect_lines)
        f.write("END\n")

    if not quiet:
        msg = (
            f"Preserved {preserved_records} ligand/cofactor CONECT record(s) "
            f"with {preserved_fields} destination field(s) from the input PDB."
        )
        if skipped_records or skipped_fields:
            msg += f" Skipped {skipped_records} record(s) and {skipped_fields} destination field(s) that could not be remapped."
        if considered_records and preserved_records != considered_records:
            msg += f" Considered {considered_records} input CONECT record(s) involving untouched residues."
        if not untouched_order_map and n_output_atoms < n_source_untouched:
            msg += (
                f" Untouched-atom count mismatch: source has {n_source_untouched}, "
                f"output has only {n_output_atoms} total atom records."
            )
        elif n_name_mismatches:
            msg += f" Used trailing-block atom mapping despite {n_name_mismatches} text-field mismatch(es)."
        print(msg, file=sys.stderr)

    return preserved_records


def parse_conect_line_text(line: str) -> Optional[Tuple[int, List[int]]]:
    """Parse a single CONECT line, preserving destinations in file order."""
    if not line.startswith("CONECT"):
        return None
    fields: List[int] = []
    fixed_width_failed = False
    for i in range(6, len(line.rstrip("\n")), 5):
        chunk = line[i : i + 5].strip()
        if not chunk:
            continue
        try:
            fields.append(int(chunk))
        except ValueError:
            fixed_width_failed = True
            break
    if fixed_width_failed or len(fields) < 2:
        fields = []
        for item in line.split()[1:]:
            try:
                fields.append(int(item))
            except ValueError:
                pass
    if len(fields) < 2:
        return None
    return fields[0], fields[1:]


def topology_has_atoms(topology) -> bool:
    return any(True for _ in topology.atoms())


def residues_matching(topology, predicate) -> List[object]:
    return [r for r in topology.residues() if predicate(r)]


def cross_bonds_between_repaired_and_untouched(
    topology,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> List[Tuple[object, object]]:
    """Return bonds crossing the repaired vs untouched-residue boundary."""
    out = []
    for a, b in topology.bonds():
        a_repair = is_repair_residue(a.residue, membrane_lipid_resnames)
        b_repair = is_repair_residue(b.residue, membrane_lipid_resnames)
        if a_repair != b_repair:
            out.append((a, b))
    return out


def split_repair_lipid_and_untouched(
    topology,
    positions,
    Modeller,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
):
    """
    Build three Modeller objects from the same input:
      * repair_modeller: protein/cap residues only
      * lipid_modeller: supported membrane lipid residues only
      * untouched_modeller: everything else, e.g. ligands/cofactors/waters

    This prevents unmatched ligands from making Modeller.addHydrogens(forcefield)
    fall back to the non-force-field hydrogen definitions for the protein/lipids.
    """
    lipid_resnames = normalize_membrane_lipid_resnames(membrane_lipid_resnames)
    repair_modeller = Modeller(topology, positions)
    lipid_modeller = Modeller(topology, positions)
    untouched_modeller = Modeller(topology, positions)

    repair_modeller.delete(residues_matching(repair_modeller.topology, lambda r: not is_protein_or_cap(r)))
    lipid_modeller.delete(
        residues_matching(lipid_modeller.topology, lambda r: not is_membrane_lipid_residue(r, lipid_resnames))
    )
    untouched_modeller.delete(
        residues_matching(
            untouched_modeller.topology,
            lambda r: is_protein_or_cap(r) or is_membrane_lipid_residue(r, lipid_resnames),
        )
    )

    return repair_modeller, lipid_modeller, untouched_modeller


def split_repair_and_untouched(topology, positions, Modeller):
    """Backward-compatible wrapper for callers that only need protein/cap splitting."""
    repair_modeller, _, untouched_modeller = split_repair_lipid_and_untouched(
        topology,
        positions,
        Modeller,
        membrane_lipid_resnames=[],
    )
    return repair_modeller, untouched_modeller


def delete_hydrogens_on_residues(modeller, residues: Sequence[object]) -> int:
    bad_ids = {r.index for r in residues}
    hydrogens_to_delete = []
    for r in modeller.topology.residues():
        if r.index in bad_ids:
            hydrogens_to_delete.extend([a for a in r.atoms() if is_hydrogen(a)])
    if hydrogens_to_delete:
        modeller.delete(hydrogens_to_delete)
    return len(hydrogens_to_delete)


def add_hydrogens_forcefield_only(modeller, forcefield, pH: float, variants: List[Optional[str]], quiet: bool = False):
    """
    Add hydrogens using the supplied force field.  This function intentionally
    does not fall back to forcefield=None; ligands/cofactors should have been
    split out before this point.
    """
    try:
        return modeller.addHydrogens(forcefield, pH=pH, variants=variants)
    except Exception as exc:
        unmatched = []
        try:
            unmatched = get_unmatched(forcefield, modeller.topology)
        except Exception:
            pass
        msg = [
            "OpenMM force-field-guided hydrogen repair failed on the protein/cap subset.",
            f"Original OpenMM error: {exc}",
        ]
        if unmatched:
            msg.append("Currently unmatched protein/cap residues:")
            msg.extend("  " + format_residue(r) for r in unmatched)
        msg.append(
            "Because ligands/cofactors are excluded before hydrogen repair, this is no longer "
            "caused merely by an unmatched ligand. It likely reflects a protein/cap naming, "
            "bonding, capping, missing-heavy-atom, or unsupported-residue problem."
        )
        raise RuntimeError("\n".join(msg)) from exc


def repair_protein_cap_hydrogens(
    modeller,
    forcefield,
    pH: float,
    quiet: bool,
    *,
    state_record: ProteinStateRecord | None = None,
    terminal_decisions: list[dict] | None = None,
) -> None:
    """Repair hydrogens on a topology that contains only protein/cap residues."""
    if not topology_has_atoms(modeller.topology):
        return

    if state_record is None:
        raise ValueError("Protein hydrogen repair requires an explicit state record")
    variants = hydrogen_variants(modeller.topology, state_record)
    # pH does not override a preserve-mode decision. Ordinary residues without
    # OpenMM named variants (e.g. TYR) retain their standard template hydrogens.
    hydrogen_ph = pH if state_record.policy == "assign" else 7.0

    from cadd_md.fix_structure.termini import (
        terminal_hydrogen_variants,
        validate_termini,
    )

    sidechain_variants = list(variants)
    if terminal_decisions:
        variants = terminal_hydrogen_variants(
            modeller, variants, hydrogen_ph, terminal_decisions
        )

    initially_unmatched = get_unmatched(forcefield, modeller.topology)
    if initially_unmatched:
        if not quiet:
            print(
                "Protein/cap residues unmatched before hydrogen repair; rebuilding H only on those residues:",
                file=sys.stderr,
            )
            for r in initially_unmatched:
                print("  " + format_residue(r), file=sys.stderr)
        n_deleted = delete_hydrogens_on_residues(modeller, initially_unmatched)
        if not quiet and n_deleted:
            print(
                f"Deleted {n_deleted} existing hydrogen atom(s) on initially unmatched protein/cap residues.",
                file=sys.stderr,
            )

    selected_variants = add_hydrogens_forcefield_only(
        modeller, forcefield, hydrogen_ph, variants, quiet=quiet
    )
    if selected_variants is not None:
        variants = selected_variants

    # One targeted clean-up pass for residues that are still not template-clean.
    still_unmatched = get_unmatched(forcefield, modeller.topology)
    if still_unmatched:
        if not quiet:
            print(
                "Protein/cap residues still unmatched after first hydrogen pass; rebuilding H only on those residues:",
                file=sys.stderr,
            )
            for r in still_unmatched:
                print("  " + format_residue(r), file=sys.stderr)
        n_deleted = delete_hydrogens_on_residues(modeller, still_unmatched)
        if not quiet and n_deleted:
            print(
                f"Deleted {n_deleted} hydrogen atom(s) on still-unmatched protein/cap residues.",
                file=sys.stderr,
            )
        selected_variants = add_hydrogens_forcefield_only(
            modeller, forcefield, hydrogen_ph, variants, quiet=quiet
        )
        if selected_variants is not None:
            variants = selected_variants

    final_unmatched = get_unmatched(forcefield, modeller.topology)
    if final_unmatched:
        msg = ["Could not repair all protein/cap residues by hydrogen-only operations."]
        msg.extend("  " + format_residue(r) for r in final_unmatched)
        msg.append(
            "This is likely a missing-heavy-atom, naming, capping, bond, or unsupported-residue problem."
        )
        raise RuntimeError("\n".join(msg))

    if selected_variants is not None:
        state_record.selected_variants = {
            topology_residue_key(residue): selected_variants[residue.index]
            for residue in modeller.topology.residues()
        }
    if terminal_decisions:
        validate_termini(modeller.topology, modeller.positions, terminal_decisions)
        # Explicit hydrogen lists are terminal implementation details, not named side-chain states.
        state_record.selected_variants = {
            topology_residue_key(r): (
                sidechain_variants[r.index]
                if isinstance(variants[r.index], list)
                else variants[r.index]
            )
            for r in modeller.topology.residues()
        }
    finalize_protein_states(modeller.topology, state_record)


def repair_membrane_lipid_hydrogens(
    modeller,
    forcefield,
    pH: float,
    quiet: bool,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> None:
    """Repair hydrogens on supported membrane lipid residues."""
    if not topology_has_atoms(modeller.topology):
        return

    lipid_resnames = normalize_membrane_lipid_resnames(membrane_lipid_resnames)
    initially_unmatched = get_unmatched(forcefield, modeller.topology)
    if initially_unmatched:
        if not quiet:
            print(
                "Membrane lipid residues unmatched before hydrogen repair; rebuilding H on those residues:",
                file=sys.stderr,
            )
            for r in initially_unmatched:
                print("  " + format_residue(r), file=sys.stderr)
        n_deleted = delete_hydrogens_on_residues(modeller, initially_unmatched)
        if not quiet and n_deleted:
            print(f"Deleted {n_deleted} existing hydrogen atom(s) on unmatched membrane lipids.", file=sys.stderr)

    try:
        modeller.addHydrogens(forcefield, pH=pH)
    except Exception as exc:
        unmatched = []
        try:
            unmatched = get_unmatched(forcefield, modeller.topology)
        except Exception:
            pass
        msg = [
            "OpenMM force-field-guided hydrogen repair failed on the membrane lipid subset.",
            f"Supported membrane lipid residue names: {', '.join(sorted(lipid_resnames)) or '(none)'}",
            f"Original OpenMM error: {exc}",
        ]
        if unmatched:
            msg.append("Currently unmatched membrane lipid residues:")
            msg.extend("  " + format_residue(r) for r in unmatched)
        raise RuntimeError("\n".join(msg)) from exc

    final_unmatched = get_unmatched(forcefield, modeller.topology)
    if final_unmatched:
        msg = ["Could not repair all membrane lipid residues by hydrogen-only operations."]
        msg.extend("  " + format_residue(r) for r in final_unmatched)
        msg.append("This usually indicates missing lipid force-field templates, nonstandard residue names, or missing heavy atoms.")
        raise RuntimeError("\n".join(msg))


def count_residues_by_name(topology, resnames: Set[str] | Sequence[str] | None) -> Dict[str, int]:
    wanted = membrane_lipid_resname_aliases(resnames)
    counts = {name: 0 for name in sorted(wanted)}
    for residue in topology.residues():
        upper = residue.name.upper()
        if upper in wanted:
            counts[upper] = counts.get(upper, 0) + 1
    return {name: count for name, count in counts.items() if count}


def count_pdb_lipid_residues(pdb_path: Path, resnames: Set[str] | Sequence[str] | None) -> Dict[str, int]:
    """Count configured membrane lipid residues directly from PDB text."""
    wanted = normalize_membrane_lipid_resnames(resnames)
    seen: Set[Tuple[str, str, str, str]] = set()
    for rec in iter_pdb_atom_records(pdb_path, wanted):
        resname = rec["resname"].upper()
        if resname not in wanted:
            continue
        seen.add((rec["chain_id"], rec["resseq"], rec["icode"], resname))
    counts: Dict[str, int] = {}
    for *_residue_id, resname in seen:
        counts[resname] = counts.get(resname, 0) + 1
    return dict(sorted(counts.items()))


def should_validate_openmm_system(validate_mode: str, lipid_counts: Dict[str, int]) -> bool:
    mode = validate_mode.lower()
    if mode not in VALIDATE_OPENMM_SYSTEM_MODES:
        raise ValueError(
            f"validate_openmm_system must be one of {sorted(VALIDATE_OPENMM_SYSTEM_MODES)}, got {validate_mode!r}"
        )
    return mode == "always" or (mode == "auto" and any(lipid_counts.values()))


def residue_requires_openmm_validation(
    residue,
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> bool:
    upper = residue.name.upper()
    return is_protein_or_cap(residue) or is_membrane_lipid_residue(residue, membrane_lipid_resnames) or upper in STANDARD_SOLVENT_ION_RESNAMES


def residue_summary(residue) -> Dict[str, object]:
    return {
        "chain": residue.chain.id,
        "index": residue.index,
        "id": residue.id,
        "name": residue.name,
        "atoms": [atom.name for atom in residue.atoms()],
    }


def validate_repaired_openmm_system(
    output_pdb: Path,
    forcefield_files: Sequence[str],
    membrane_lipid_resnames: Set[str] | Sequence[str] | None = None,
) -> Dict[str, object]:
    """Validate that OpenMM can parameterize the repaired structure for MD."""
    _, unit, ForceField, Modeller, PDBFile, *_ = require_openmm()
    try:
        from openmm.app import HBonds, PME  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on local OpenMM install
        raise RuntimeError(f"Could not import OpenMM system-creation constants: {exc}") from exc

    pdb = PDBFile(str(output_pdb))
    normalize_membrane_lipid_names_from_pdb(pdb.topology, output_pdb, membrane_lipid_resnames)
    forcefield = ForceField(*forcefield_files)
    unmatched = get_unmatched(forcefield, pdb.topology)
    required_unmatched = [
        residue for residue in unmatched if residue_requires_openmm_validation(residue, membrane_lipid_resnames)
    ]
    ignored_unmatched = [
        residue for residue in unmatched if not residue_requires_openmm_validation(residue, membrane_lipid_resnames)
    ]
    if required_unmatched:
        msg = [
            "OpenMM system validation failed because required residues are unmatched by the supplied force fields:"
        ]
        msg.extend("  " + format_residue(r) for r in required_unmatched)
        msg.append(
            "Supply force fields/templates for every protein, configured membrane lipid, water, and ion residue."
        )
        raise RuntimeError("\n".join(msg))

    validation_topology = pdb.topology
    if ignored_unmatched:
        modeller = Modeller(pdb.topology, pdb.positions)
        ignored_indexes = {residue.index for residue in ignored_unmatched}
        modeller.delete(residues_matching(modeller.topology, lambda residue: residue.index in ignored_indexes))
        validation_topology = modeller.topology

    try:
        forcefield.createSystem(
            validation_topology,
            nonbondedMethod=PME,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=HBonds,
        )
    except Exception as exc:
        raise RuntimeError(f"OpenMM system validation failed during ForceField.createSystem(): {exc}") from exc

    return {
        "enabled": True,
        "unmatched_residue_count": 0,
        "ignored_unmatched_residue_count": len(ignored_unmatched),
        "ignored_unmatched_residues": [residue_summary(residue) for residue in ignored_unmatched],
        "create_system": "passed",
    }


def repair_hydrogens(
    input_pdb: Path,
    output_pdb: Path,
    forcefield_files: Sequence[str],
    pH: float,
    strict_all: bool,
    quiet: bool,
    preserve_conect: bool = True,
    conect_source_pdb: Optional[Path] = None,
    membrane_lipid_resnames: Sequence[str] | None = None,
    validate_openmm_system: str = "auto",
    restore_membrane_lipid_names_from_pdb: bool = True,
    protonation_policy: ProtonationPolicy = "preserve",
    residue_states: Dict[str, str] | None = None,
) -> Dict[str, object]:
    """Repair from canonical NME identities without modifying the source PDB."""
    with tempfile.TemporaryDirectory() as tmpdir:
        canonical = Path(tmpdir) / "canonical_nme.pdb"
        aliases = canonicalize_nme_atom_names(input_pdb, canonical)
        summary = _repair_hydrogens(
            input_pdb=canonical,
            output_pdb=output_pdb,
            forcefield_files=forcefield_files,
            pH=pH,
            strict_all=strict_all,
            quiet=quiet,
            preserve_conect=preserve_conect,
            conect_source_pdb=conect_source_pdb or input_pdb,
            membrane_lipid_resnames=membrane_lipid_resnames,
            validate_openmm_system=validate_openmm_system,
            restore_membrane_lipid_names_from_pdb=restore_membrane_lipid_names_from_pdb,
            protonation_policy=protonation_policy,
            residue_states=residue_states,
        )
    summary["nme_atom_aliases"] = aliases
    write_record(
        output_pdb.with_suffix(".atom_aliases.json"),
        {"aliases": aliases + summary.get("amber_atom_aliases", [])},
    )
    return summary


def _repair_hydrogens(
    input_pdb: Path,
    output_pdb: Path,
    forcefield_files: Sequence[str],
    pH: float,
    strict_all: bool,
    quiet: bool,
    preserve_conect: bool = True,
    conect_source_pdb: Optional[Path] = None,
    membrane_lipid_resnames: Sequence[str] | None = None,
    validate_openmm_system: str = "auto",
    restore_membrane_lipid_names_from_pdb: bool = True,
    protonation_policy: ProtonationPolicy = "preserve",
    residue_states: Dict[str, str] | None = None,
    terminal_policy: str | None = None,
    terminal_report: dict | None = None,
) -> Dict[str, object]:
    _, _, ForceField, Modeller, PDBFile, *_ = require_openmm()
    from cadd_md.fix_structure.termini import (
        analyze_termini,
        validate_termini,
        write_terminal_bonds,
    )

    pdb = PDBFile(str(input_pdb))
    terminal_decisions = (
        analyze_termini(pdb.topology, pdb.positions, terminal_policy)
        if terminal_policy
        else []
    )
    if terminal_report is not None:
        terminal_report["decisions"] = terminal_decisions
    protein_input = protein_structure(input_pdb)
    link_record = (
        detect_protein_links(protein_input) if protein_input is not None else None
    )
    state_record = (
        plan_protein_states(
            protein_input,
            policy=protonation_policy,
            states=residue_states,
            disulfide_residues=link_record.disulfide_residue_indices(),
            ph=pH,
            managed_terminal_residues={item["residue"] for item in terminal_decisions},
        )
        if protein_input is not None
        else None
    )
    if protein_input is None and residue_states:
        raise ValueError("Residue-state map supplied for a structure without protein")
    if state_record is not None:
        write_record(output_pdb.with_suffix(".protein_states.json"), state_record)
        write_record(output_pdb.with_suffix(".protein_links.json"), link_record)
    if link_record is not None:
        apply_protein_links(pdb.topology, link_record)
    restored_lipid_names = (
        normalize_membrane_lipid_names_from_pdb(
            pdb.topology, input_pdb, membrane_lipid_resnames
        )
        if restore_membrane_lipid_names_from_pdb
        else {}
    )
    forcefield = ForceField(*forcefield_files)
    lipid_resnames = normalize_membrane_lipid_resnames(membrane_lipid_resnames)
    topology_lipid_counts = count_residues_by_name(pdb.topology, lipid_resnames)
    pdb_lipid_counts = count_pdb_lipid_residues(input_pdb, lipid_resnames)
    lipid_counts = pdb_lipid_counts or topology_lipid_counts
    validate_mode = validate_openmm_system.lower()
    should_validate = should_validate_openmm_system(validate_mode, lipid_counts)
    summary: Dict[str, object] = {
        "membrane_lipid_resnames": sorted(lipid_resnames),
        "protein_detected": protein_input is not None,
        "detected_membrane_lipids": lipid_counts,
        "detected_membrane_lipids_by_topology": topology_lipid_counts,
        "detected_membrane_lipids_by_pdb_text": pdb_lipid_counts,
        "restored_membrane_lipid_names_from_pdb": restored_lipid_names,
        "validate_openmm_system": validate_mode,
        "openmm_system_validation": {
            "enabled": False,
            "reason": (
                "disabled"
                if validate_mode == "never"
                else "no_membrane_lipids_detected"
            ),
        },
    }

    cross_bonds = cross_bonds_between_repaired_and_untouched(
        pdb.topology, lipid_resnames
    )
    if cross_bonds and not quiet:
        print(
            "WARNING: detected bond(s) between repaired residues and residues that are supposed to be left untouched. "
            "This often means a covalent ligand/cofactor or unusual linkage; such cross-bonds may not be preserved by this simple split/merge workflow:",
            file=sys.stderr,
        )
        for a, b in cross_bonds[:20]:
            print(
                f"  {a.residue.name} {a.residue.id}:{a.name} -- {b.residue.name} {b.residue.id}:{b.name}",
                file=sys.stderr,
            )
        if len(cross_bonds) > 20:
            print(f"  ... and {len(cross_bonds) - 20} more", file=sys.stderr)

    repair_modeller, lipid_modeller, untouched_modeller = (
        split_repair_lipid_and_untouched(
            pdb.topology,
            pdb.positions,
            Modeller,
            lipid_resnames,
        )
    )
    try:
        repair_protein_cap_hydrogens(
            repair_modeller,
            forcefield,
            pH,
            quiet=quiet,
            state_record=state_record,
            terminal_decisions=terminal_decisions,
        )
    except Exception as exc:
        if terminal_decisions:
            details = ", ".join(
                f"{d['residue']} {d['terminus']}-terminus={d['state']}"
                for d in terminal_decisions
            )
            raise RuntimeError(
                f"Hydrogen repair failed with termini_policy={terminal_policy}: {details}. "
                f"Supplied force fields: {list(forcefield_files)}. Supply compatible terminal "
                f"templates or explicitly choose a different terminal policy. Original error: {exc}"
            ) from exc
        raise
    repair_membrane_lipid_hydrogens(
        lipid_modeller,
        forcefield,
        pH,
        quiet=quiet,
        membrane_lipid_resnames=lipid_resnames,
    )

    final_modeller = None
    if topology_has_atoms(repair_modeller.topology):
        final_modeller = repair_modeller
    if topology_has_atoms(lipid_modeller.topology):
        if final_modeller is None:
            final_modeller = lipid_modeller
        else:
            final_modeller.add(lipid_modeller.topology, lipid_modeller.positions)
    if topology_has_atoms(untouched_modeller.topology):
        if final_modeller is None:
            final_modeller = untouched_modeller
        else:
            final_modeller.add(
                untouched_modeller.topology, untouched_modeller.positions
            )
    if final_modeller is None:
        final_modeller = repair_modeller

    unmatched = get_unmatched(forcefield, final_modeller.topology)
    bad_protein = [r for r in unmatched if is_protein_or_cap(r)]
    bad_lipids = [r for r in unmatched if is_membrane_lipid_residue(r, lipid_resnames)]
    ignored_nonprotein = [
        r
        for r in unmatched
        if not is_protein_or_cap(r) and not is_membrane_lipid_residue(r, lipid_resnames)
    ]

    if bad_protein:
        msg = [
            "Protein/cap residues became unmatched after merging repaired and untouched residues back in."
        ]
        msg.extend("  " + format_residue(r) for r in bad_protein)
        msg.append(
            "This can indicate a topology ordering/bonding problem or a covalent protein-ligand linkage."
        )
        raise RuntimeError("\n".join(msg))

    if bad_lipids:
        msg = [
            "Membrane lipid residues became unmatched after merging repaired and untouched residues back in."
        ]
        msg.extend("  " + format_residue(r) for r in bad_lipids)
        msg.append(
            "Check lipid residue/atom names and include a compatible lipid force field."
        )
        raise RuntimeError("\n".join(msg))

    if strict_all and ignored_nonprotein:
        msg = [
            "Non-protein/non-membrane residues are unmatched by the supplied force field and --strict-all was set:"
        ]
        msg.extend("  " + format_residue(r) for r in ignored_nonprotein)
        raise RuntimeError("\n".join(msg))

    if ignored_nonprotein and not quiet:
        print(
            "Note: non-protein/non-membrane residues unmatched by the supplied force field were left untouched:",
            file=sys.stderr,
        )
        for r in ignored_nonprotein:
            print("  " + format_residue(r), file=sys.stderr)

    with open(output_pdb, "w") as f:
        PDBFile.writeFile(
            final_modeller.topology, final_modeller.positions, f, keepIds=True
        )
    summary["amber_atom_aliases"] = canonicalize_amber_hydrogen_names(output_pdb)

    if terminal_policy:
        write_terminal_bonds(output_pdb, terminal_decisions)

    source_for_preservation = conect_source_pdb or input_pdb
    if preserve_conect:
        preserve_untouched_conect_records(
            source_for_preservation,
            output_pdb,
            quiet=quiet,
            membrane_lipid_resnames=lipid_resnames,
        )

    # Always preserve formal charge fields for untouched residues.  This is
    # independent of CONECT handling: even users who disable CONECT copying
    # generally still expect ligand/cofactor atom charges from the input PDB to
    # survive a coordinate rewrite.
    preserve_untouched_formal_charges(
        source_for_preservation,
        output_pdb,
        quiet=quiet,
        membrane_lipid_resnames=lipid_resnames,
    )

    if terminal_policy:
        serialized = PDBFile(str(output_pdb))
        bad = [
            r
            for r in get_unmatched(forcefield, serialized.topology)
            if is_protein_or_cap(r)
        ]
        if bad:
            raise ValueError(
                "Serialized protein/terminal chemistry does not match supplied force fields: "
                + ", ".join(format_residue(r) for r in bad)
            )
        validate_termini(serialized.topology, serialized.positions, terminal_decisions)
        if terminal_report is not None:
            terminal_report["validation"] = "passed"
        summary["terminal_treatment"] = terminal_report

    if state_record is not None:
        from cadd_md.protein_handoff import (
            remap_protein_records,
            unchanged_residue_mapping,
        )

        output_protein = protein_structure(output_pdb)
        if output_protein is None:
            raise ValueError("Hydrogen repair lost all protein atoms")
        state_record, link_record = remap_protein_records(
            state_record,
            link_record,
            unchanged_residue_mapping(protein_input, output_protein),
        )
        state_path = output_pdb.with_suffix(".protein_states.json")
        validate_state_output(output_pdb, state_record, report_path=state_path)
        summary["protein_links_validation"] = validate_protein_links(
            output_protein, link_record
        )
        link_path = output_pdb.with_suffix(".protein_links.json")
        write_record(link_path, link_record)
        summary["protein_states"] = state_record.model_dump(mode="json")
        summary["protein_links"] = link_record.model_dump(mode="json")

    report_stage("validation", summary="Checking repaired chemistry and configured OpenMM system validation")
    if should_validate:
        summary["openmm_system_validation"] = validate_repaired_openmm_system(
            output_pdb,
            forcefield_files,
            lipid_resnames,
        )
    else:
        summary["openmm_system_validation"] = {
            "enabled": False,
            "reason": (
                "disabled"
                if validate_mode == "never"
                else "no_membrane_lipids_detected"
            ),
        }
    return summary


def fix_structure(
    *,
    input_pdb: Path,
    output_pdb: Path,
    forcefields: Sequence[str],
    ph: float = 7.0,
    cap_neutral_termini: bool = False,
    termini_policy: str | None = None,
    strict_all: bool = False,
    preserve_conect: bool = True,
    quiet: bool = False,
    temporary_dir: Path | None = None,
    membrane_lipid_resnames: Sequence[str] | None = None,
    validate_openmm_system: str = "auto",
    sanitize_mixed_residues: str = "auto",
    fix_nonstandard_residues: str = "auto",
    protonation_policy: ProtonationPolicy = "preserve",
    residue_states: Dict[str, str] | None = None,
) -> Dict[str, object]:
    """Repair a PDB file using the same behavior as the standalone CLI script."""
    _, _, _, _, PDBFile, *_ = require_openmm()
    input_pdb = Path(input_pdb)
    output_pdb = Path(output_pdb)
    if not input_pdb.exists():
        raise SystemExit(f"Input PDB does not exist: {input_pdb}")
    if not forcefields:
        raise SystemExit(
            "At least one --forcefield XML file/name is required, e.g. --forcefield amber14-all.xml"
        )
    if protonation_policy not in {"preserve", "assign"}:
        raise ValueError("protonation_policy must be preserve or assign")

    from cadd_md.fix_structure.termini import prepare_termini, resolve_policy

    effective_termini_policy = resolve_policy(termini_policy, cap_neutral_termini)
    with tempfile.TemporaryDirectory(dir=temporary_dir) as tmpdir:
        working = Path(tmpdir) / "working.pdb"
        shutil.copyfile(input_pdb, working)
        report_stage("normalization", summary="Normalizing structure identifiers and reviewed residue policies")
        sanitization_metadata = sanitize_mixed_residue_pdb(
            working,
            Path(tmpdir) / "sanitized_mixed_residues.pdb",
            membrane_lipid_resnames=membrane_lipid_resnames,
            mode=sanitize_mixed_residues,
        )
        if sanitization_metadata.get("sanitized"):
            working = Path(str(sanitization_metadata["output_pdb"]))
            if not quiet:
                print(
                    "Sanitized mixed PDB residue records before OpenMM parsing: "
                    f"{sanitization_metadata.get('reassigned_residue_count', 0)} residue id(s) reassigned.",
                    file=sys.stderr,
                )

        # Modified-residue normalization and terminal treatment have independent
        # policies. Record substitutions before enforcing side-chain preservation.
        normalization_metadata = normalize_nonstandard_residues_pdb(
            working,
            Path(tmpdir) / "normalized_residues.pdb",
            mode=fix_nonstandard_residues,
            terminal_treatment="none",
        )
        write_record(
            output_pdb.with_suffix(".normalization.json"),
            {
                "source_sha256": sha256_file(input_pdb),
                "sanitization": sanitization_metadata,
                "normalization": normalization_metadata,
                "protonation_policy": protonation_policy,
            },
        )
        if protonation_policy == "preserve" and normalization_metadata.get(
            "substituted_residue_count", 0
        ):
            raise ValueError(
                "Preserve mode forbids automatic residue substitution; "
                "prepare these chemical changes explicitly before hydrogen repair"
            )
        if normalization_metadata.get("normalized"):
            working = Path(str(normalization_metadata["output_pdb"]))
            if not quiet:
                print(
                    "Normalized non-standard residues before OpenMM parsing: "
                    f"{normalization_metadata.get('substituted_residue_count', 0)} residue substitution(s), "
                    f"{len(normalization_metadata.get('deprotonated_termini', []))} deprotonated C-terminus(es), "
                    f"{len(normalization_metadata.get('reconstructed_oxt', []))} reconstructed OXT atom(s).",
                    file=sys.stderr,
                )

        canonical_nme = Path(tmpdir) / "canonical_nme.pdb"
        nme_aliases = canonicalize_nme_atom_names(working, canonical_nme)
        working = canonical_nme

        report_stage("terminal_treatment", summary="Applying the reviewed terminal policy")
        terminal_report = {
            "requested_policy": termini_policy,
            "effective_policy": effective_termini_policy,
            "legacy_cap_neutral_termini": cap_neutral_termini,
            "validation": "pending",
        }
        normalization_metadata["terminal_treatment"] = terminal_report
        normalization_path = output_pdb.with_suffix(".normalization.json")

        def save_normalization() -> None:
            write_record(
                normalization_path,
                {
                    "source_sha256": sha256_file(input_pdb),
                    "sanitization": sanitization_metadata,
                    "normalization": normalization_metadata,
                    "protonation_policy": protonation_policy,
                },
            )

        try:
            working = prepare_termini(
                working,
                Path(tmpdir),
                effective_termini_policy,
                terminal_report,
                quiet=quiet,
            )
            # Retain the original terminal-normalization fields for report consumers.
            terminal_edits = terminal_report.get("edits", {})
            for key in (
                "deprotonated_termini",
                "reconstructed_oxt",
                "skipped_terminal_repairs",
            ):
                normalization_metadata[key] = terminal_edits.get(key, [])
            normalization_metadata["renamed_terminal_oxygens"] = terminal_report[
                "aliases"
            ].get("renamed_terminal_oxygens", [])
            normalization_metadata["skipped_terminal_repair_count"] = len(
                normalization_metadata["skipped_terminal_repairs"]
            )
            normalization_metadata["normalized"] = bool(
                normalization_metadata.get("normalized")
                or terminal_edits.get("normalized")
                or terminal_report["aliases"].get("normalized")
                or terminal_report.get("caps")
            )
        except Exception as exc:
            terminal_report.update(validation="failed", error=str(exc))
            raise
        finally:
            save_normalization()

        aliased = Path(tmpdir) / "canonical_states.pdb"
        # State-map keys address the user's input, before optional PDB sanitation.
        mapped_states = dict(residue_states or {})
        if mapped_states and sanitization_metadata.get("sanitized"):
            source_names: Dict[str, Set[str]] = defaultdict(set)
            for line in input_pdb.read_text().splitlines():
                if is_pdb_atom_line(line):
                    chain, number, insertion = pdb_residue_text_key(line)
                    key = f"{chain.strip() or '_'}:{number.strip()}"
                    if insertion.strip():
                        key += f":{insertion.strip()}"
                    source_names[key].add(
                        pdb_line_resname(line, membrane_lipid_resnames)
                    )
            for key in mapped_states:
                if len(source_names[key]) != 1:
                    raise ValueError(
                        f"Residue-state key {key} is ambiguous before PDB sanitation"
                    )
            replacements = {}
            for item in sanitization_metadata.get("affected_residues", []):
                chain = str(item["chain"]).strip() or "_"
                insertion = str(item["icode"]).strip()
                old = f"{chain}:{str(item['original_resseq']).strip()}" + (
                    f":{insertion}" if insertion else ""
                )
                new = f"{chain}:{item['new_resseq']}" + (
                    f":{insertion}" if insertion else ""
                )
                replacements[old] = new
            mapped_states = {
                replacements.get(key, key): value
                for key, value in mapped_states.items()
            }
        alias_mapping = canonicalize_state_aliases(
            working, aliased, states=mapped_states
        )
        alias_mapping = nme_aliases + alias_mapping
        working = aliased
        write_record(
            output_pdb.with_suffix(".atom_aliases.json"), {"aliases": alias_mapping}
        )
        try:
            report_stage("hydrogen_repair", summary="Repairing hydrogens within the reviewed chemistry decisions")
            summary = _repair_hydrogens(
                input_pdb=working,
                output_pdb=output_pdb,
                forcefield_files=forcefields,
                pH=ph,
                strict_all=strict_all,
                quiet=quiet,
                preserve_conect=preserve_conect,
                conect_source_pdb=input_pdb,
                membrane_lipid_resnames=membrane_lipid_resnames,
                validate_openmm_system=validate_openmm_system,
                restore_membrane_lipid_names_from_pdb=True,
                protonation_policy=protonation_policy,
                residue_states=mapped_states,
                terminal_policy=effective_termini_policy,
                terminal_report=terminal_report,
            )
        except Exception as exc:
            terminal_report.update(validation="failed", error=str(exc))
            raise
        finally:
            save_normalization()
        summary["nme_atom_aliases"] = nme_aliases
        summary["pdb_sanitization"] = sanitization_metadata
        write_record(output_pdb.with_suffix(".atom_aliases.json"), {
            "aliases": alias_mapping + summary.get("amber_atom_aliases", []),
        })
        summary["nonstandard_residue_normalization"] = normalization_metadata
        from cadd_md.fix_structure.artifacts import artifact_manifest

        summary["artifacts"] = artifact_manifest(
            output_pdb, protein_detected=summary["protein_detected"]
        )

    if not quiet:
        print(f"Wrote corrected PDB: {output_pdb}", file=sys.stderr)
    return summary


def run(args: argparse.Namespace) -> None:
    fix_structure(
        input_pdb=Path(args.input_pdb),
        output_pdb=Path(args.output_pdb),
        forcefields=args.forcefield,
        ph=args.ph,
        cap_neutral_termini=args.cap_neutral_termini,
        termini_policy=args.termini_policy,
        strict_all=args.strict_all,
        preserve_conect=not args.no_preserve_conect,
        quiet=args.quiet,
        membrane_lipid_resnames=args.membrane_lipid_resname,
        validate_openmm_system=args.validate_openmm_system,
        sanitize_mixed_residues=args.sanitize_mixed_residues,
        fix_nonstandard_residues=args.fix_nonstandard_residues,
        protonation_policy=args.protonation_policy,
        residue_states=(
            json.loads(Path(args.residue_states_json).read_text())
            if args.residue_states_json
            else None
        ),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Conservatively repair protein hydrogens for OpenMM/Amber-style force fields.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input_pdb", help="Input PDB file, e.g. exported from Maestro")
    p.add_argument("output_pdb", help="Corrected output PDB file")
    p.add_argument(
        "--forcefield",
        action="append",
        required=True,
        help="OpenMM force-field XML/name. Repeat this option for multiple files, e.g. --forcefield amber14-all.xml --forcefield amber14/tip3p.xml",
    )
    p.add_argument(
        "--ph",
        type=float,
        default=7.0,
        help="pH used by OpenMM when it must choose unspecified variants",
    )
    p.add_argument(
        "--protonation-policy",
        choices=["preserve", "assign"],
        default="preserve",
        help="Preserve deliberate states, or explicitly assign unresolved states at --ph",
    )
    p.add_argument(
        "--residue-states-json",
        help="JSON object mapping chain:number[:insertion] to Amber states",
    )
    p.add_argument(
        "--termini-policy",
        choices=["charged", "preserve", "cap"],
        default=None,
        help="Terminal chemistry policy (default: charged); overrides protonation policy at terminal groups",
    )
    p.add_argument(
        "--cap-neutral-termini",
        action="store_true",
        help="Deprecated alias for --termini-policy cap",
    )
    p.add_argument(
        "--strict-all",
        action="store_true",
        help="Fail if ligands/cofactors/other non-protein residues are unmatched by the supplied force fields. By default they are kept and ignored.",
    )
    p.add_argument(
        "--no-preserve-conect",
        action="store_true",
        help="Do not copy input CONECT records for ligands/cofactors/other untouched residues into the output PDB.",
    )
    p.add_argument(
        "--membrane-lipid-resname",
        action="append",
        default=None,
        help="Residue name to treat as a supported membrane lipid. Repeat for multiple names. Defaults to POPC and POPE.",
    )
    p.add_argument(
        "--validate-openmm-system",
        choices=sorted(VALIDATE_OPENMM_SYSTEM_MODES),
        default="auto",
        help="Validate that OpenMM can create a System after repair. 'auto' validates when configured membrane lipids are present.",
    )
    p.add_argument(
        "--sanitize-mixed-residues",
        choices=sorted(SANITIZE_MIXED_RESIDUES_MODES),
        default="auto",
        help="Rewrite mixed Maestro-style PDB residue ids before OpenMM parsing. 'auto' sanitizes only when mixed residue ids are detected.",
    )
    p.add_argument(
        "--fix-nonstandard-residues",
        choices=sorted(FIX_NONSTANDARD_RESIDUES_MODES),
        default="auto",
        help=(
            "Map common non-standard/modified amino acids (e.g. MSE, SEP, PTR, KCX, CSO, HYP) to standard "
            "parents. Terminal treatment is independently controlled by --termini-policy."
        ),
    )
    p.add_argument(
        "--quiet", action="store_true", help="Suppress progress/warning messages"
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

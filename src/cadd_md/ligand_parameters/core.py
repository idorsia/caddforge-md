"""Reusable GAFF2/AM1-BCC ligand parameters bound to an ordered ligand graph.

AM1-BCC charges and GAFF2 types depend on the ligand graph, and the charges also
on the conformer antechamber starts from. Generating them once per microstate and
reusing them for every pose of that microstate avoids one semiempirical charge
calculation per pose and gives all poses of a microstate identical charges.

A parameter set is published as ``ligand_parameters.json`` next to its MOL2 and
FRCMOD files. The manifest binds the parameters to the *ordered* heavy- and
hydrogen-atom graph of the ligand they were generated for: elements, formal
charges and isotopes in atom order, and every bond with its order. Reuse requires
the pose to have exactly that ordered graph, so each MOL2 atom maps to the pose
atom with the same index. The pose coordinates then replace the MOL2 coordinates,
and the result is validated like freshly generated parameters (graph, coordinates
and charge). Stereochemistry is not part of the digest; callers check it on the
pose.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from cadd_md.structure_contract import sha256_file, write_record

MANIFEST_KIND = "cadd_md.ligand_parameters"
MANIFEST_NAME = "ligand_parameters.json"
MOL2_NAME = "ligand.mol2"
FRCMOD_NAME = "ligand.frcmod"
SCHEMA_VERSION = 2
SOURCE_NAME = "authoritative.sdf"
AC_NAME = "commands/antechamber/ANTECHAMBER_AC.AC"
FILES = {"mol2": MOL2_NAME, "frcmod": FRCMOD_NAME, "conformer": SOURCE_NAME, "ac": AC_NAME}


class LigandParameterError(ValueError):
    """Supplied ligand parameters cannot be used for this ligand."""


def ligand_graph_sha256(molecule: Any) -> str:
    """Digest of the ordered ligand graph (all atoms, including hydrogens).

    Args:
        molecule: RDKit molecule with explicit hydrogens.

    Returns:
        str: SHA-256 over atoms (atomic number, formal charge, isotope) in atom
        order and bonds (sorted atom indices, bond order).
    """
    atoms = [[a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsotope()] for a in molecule.GetAtoms()]
    bonds = sorted(
        [min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
         b.GetBondTypeAsDouble()]
        for b in molecule.GetBonds()
    )
    payload = json.dumps({"atoms": atoms, "bonds": bonds}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def generate_ligand_parameters(
    molecule: Any,
    directory: Path,
    *,
    residue_name: str,
    run: Callable[[list[str], str], Any],
    source: dict[str, Any],
) -> dict[str, Any]:
    """Generate GAFF2/AM1-BCC parameters for one ligand and publish their manifest.

    Args:
        molecule: Authoritative ligand (explicit hydrogens, one 3D conformer).
        directory: New output directory.
        residue_name: Amber residue name of the ligand.
        run: Command runner retaining AmberTools logs.
        source: Provenance of the ligand input (path, digest, record).

    Returns:
        dict: The manifest written to ``ligand_parameters.json``.

    Raises:
        ValueError: If antechamber, charge normalization or parmchk2 rejects the
            ligand, or GAFF2 parameters remain unresolved.
    """
    from cadd_md.amber import parameterize_gaff2

    directory.mkdir(parents=True, exist_ok=True)
    mol2, frcmod = directory / MOL2_NAME, directory / FRCMOD_NAME
    evidence = parameterize_gaff2(
        molecule,
        sdf_path=directory / SOURCE_NAME,
        mol2_path=mol2,
        frcmod_path=frcmod,
        residue_name=residue_name,
        run=run,
        ac_path=directory / AC_NAME,
        parmchk_forcefield="gaff2",
    )
    if "ATTN" in frcmod.read_text():
        raise ValueError(
            "The ligand has unresolved GAFF2 parameters; review parmchk2 diagnostics and supply validated parameters"
        )
    mapping = {int(k): int(v) for k, v in evidence["mol2_atom_mapping"].items()}
    if sorted(mapping.values()) != list(range(molecule.GetNumAtoms())):
        raise ValueError("Generated MOL2 atoms do not cover the ligand atoms exactly once")
    manifest = {
        "kind": MANIFEST_KIND,
        "schema_version": SCHEMA_VERSION,
        "forcefield": "GAFF2",
        "charges": "AM1-BCC",
        "residue_name": residue_name,
        "net_charge": sum(atom.GetFormalCharge() for atom in molecule.GetAtoms()),
        "atom_count": molecule.GetNumAtoms(),
        "ligand_graph_sha256": ligand_graph_sha256(molecule),
        **{key: {"file": name, "sha256": sha256_file(directory / name)} for key, name in FILES.items()},
        "mol2_atom_to_ligand_atom": {str(k): v for k, v in sorted(mapping.items())},
        "charge_conformer": "the ligand input conformer (antechamber/sqm geometry handling)",
        "source": source,
        "evidence": {key: value for key, value in evidence.items() if key != "mol2_atom_mapping"},
    }
    write_record(directory / MANIFEST_NAME, manifest)
    return manifest


def read_manifest(path: Path) -> dict[str, Any]:
    """Load and verify a ligand-parameter manifest and its files.

    Raises:
        LigandParameterError: If the manifest is unsupported or a file changed.
    """
    path = Path(path)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LigandParameterError(f"Cannot read ligand parameters {path}: {error}") from error
    if manifest.get("kind") != MANIFEST_KIND or manifest.get("schema_version") != SCHEMA_VERSION:
        raise LigandParameterError(f"{path} is not a supported {MANIFEST_KIND} manifest")
    if manifest.get("forcefield") != "GAFF2" or manifest.get("charges") != "AM1-BCC":
        raise LigandParameterError("Expected GAFF2/AM1-BCC parameters")
    for key, name in FILES.items():
        file = path.parent / name
        if manifest.get(key, {}).get("file") != name or not file.resolve().is_relative_to(path.parent.resolve()):
            raise LigandParameterError(f"Unexpected ligand parameter file for {key}")
        if not file.is_file() or sha256_file(file) != manifest[key]["sha256"]:
            raise LigandParameterError(f"{file} is missing or does not match its digest in {path}")
    return manifest


def apply_ligand_parameters(
    manifest_path: Path, molecule: Any, directory: Path, *, residue_name: str
) -> tuple[Path, Path, dict[str, Any]]:
    """Bind supplied parameters to one pose and validate them like generated ones.

    Args:
        manifest_path: ``ligand_parameters.json``.
        molecule: Pose ligand with the authoritative chemistry and the pose conformer.
        directory: New component directory receiving the pose MOL2 and FRCMOD.
        residue_name: Amber residue name the pose uses.

    Returns:
        tuple: Pose MOL2, FRCMOD and the validation evidence.

    Raises:
        LigandParameterError: If the parameters belong to another ligand graph or
            residue name, or the rewritten MOL2 fails validation.
    """
    import numpy as np
    from cadd_md.ligand_chemistry import (
        _coordinate_mapping, load_authoritative_ligand, validate_parameterized_mol2,
    )

    manifest_path = Path(manifest_path).resolve()
    manifest = read_manifest(manifest_path)
    digest = ligand_graph_sha256(molecule)
    if digest != manifest["ligand_graph_sha256"]:
        raise LigandParameterError(
            f"Ligand parameters {manifest_path} were generated for another ordered ligand graph "
            f"(sha256 {manifest['ligand_graph_sha256'][:12]}…, pose {digest[:12]}…); "
            "generate parameters from a record with the same atom order"
        )
    if manifest["residue_name"] != residue_name:
        raise LigandParameterError(
            f"Ligand parameters use residue name {manifest['residue_name']!r}, the pose {residue_name!r}"
        )
    coordinates = molecule.GetConformer().GetPositions()
    mapping = {int(k): int(v) for k, v in manifest["mol2_atom_to_ligand_atom"].items()}
    source = manifest_path.parent / manifest["mol2"]["file"]
    # The AC records describe the charge conformer, not the new pose.
    # Revalidate that exact graph before replacing only the xyz tokens.
    original = load_authoritative_ligand(manifest_path.parent / SOURCE_NAME)
    if ligand_graph_sha256(original) != digest:
        raise LigandParameterError("Charge conformer and ordered ligand graph differ")
    evidence = validate_parameterized_mol2(source, original, ac_path=manifest_path.parent / AC_NAME)
    if (
        evidence["mol2_atom_mapping"] != mapping
        or evidence["residue_name"] != residue_name
        or evidence["atom_count"] != manifest.get("atom_count")
        or evidence["formal_charge"] != manifest.get("net_charge")
        or abs(evidence["partial_charge_sum"] - evidence["formal_charge"]) > 1e-8
    ):
        raise LigandParameterError("Parameter evidence disagrees with mapping, residue, atom count or charge")
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    section, rewritten, replaced = "", [], 0
    observed, expected = [], []
    for line in lines:
        if line.startswith("@<TRIPOS>"):
            section = line[9:].strip()
        elif section == "ATOM" and line.strip() and not line.startswith("#"):
            tokens = list(re.finditer(r"\S+", line))
            atom_id = int(tokens[0].group())
            x, y, z = coordinates[mapping[atom_id]]
            # Replace only the coordinate fields; names, types and charges stay byte-identical.
            start, end = tokens[2].start(), tokens[4].end()
            line = f"{line[:start]}{x:10.4f} {y:10.4f} {z:10.4f}{line[end:]}"
            observed.append([float(value) for value in line.split()[2:5]])
            expected.append(mapping[atom_id])
            replaced += 1
        rewritten.append(line)
    if replaced != len(mapping):
        raise LigandParameterError(f"{source} has {replaced} atom records, the manifest maps {len(mapping)}")
    if _coordinate_mapping(coordinates, np.asarray(observed), np.ones((replaced, replaced), dtype=bool)) != expected:
        raise LigandParameterError("Rewritten pose coordinates disagree with the parameter atom mapping")
    directory.mkdir(parents=True, exist_ok=True)
    mol2, frcmod = directory / "component.mol2", directory / "component.frcmod"
    if mol2.exists() or frcmod.exists():
        raise FileExistsError("Supplied parameters require unused output paths")
    mol2.write_text("".join(rewritten), encoding="utf-8")
    frcmod.write_bytes((manifest_path.parent / manifest["frcmod"]["file"]).read_bytes())
    evidence["pose_mol2_sha256"] = sha256_file(mol2)
    evidence["supplied_parameters"] = {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "ligand_graph_sha256": digest,
        "charge_conformer": manifest.get("charge_conformer"),
        "source": manifest.get("source"),
    }
    return mol2, frcmod, evidence

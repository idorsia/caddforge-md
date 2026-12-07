"""Inventory and authoritative chemistry for every retained component."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cadd_md.ligand_chemistry import load_authoritative_ligand
from cadd_md.ligand_binding import ExplicitLigandMap
from cadd_md.ligand_pose import resolve_ligand
from cadd_md.protein_states import PROTEIN_NAMES
from cadd_md.structure_contract import (
    AtomIdentity,
    PdbAtom,
    PdbStructure,
    ResidueIdentity,
    WATER_NAMES,
    read_pdb,
    write_pdb_subset,
    write_record,
    sha256_file,
)
from .config import MinimizeConfig

# Automatic parameters are deliberately limited to monovalent, isolated ions.
ION_NAMES = {"Na": "Na+", "K": "K+", "Cl": "Cl-"}
# Include transition, post-transition, lanthanide and actinide metals so a
# supplied topology cannot bypass the metal-site contract through classification.
METAL_ELEMENTS = frozenset(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc "
    "Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf "
    "Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv".split()
)
ORGANIC_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}


@dataclass
class InputComplex:
    structure: PdbStructure
    kinds: dict[int, str]
    molecules: dict[int, Any]
    molecule_input_maps: dict[int, dict[int, int]]
    ligand_residue_index: int


def _append_ligand(structure: PdbStructure, molecule: Any, name: str) -> PdbStructure:
    """Combine a same-frame ligand pose without changing receptor identities."""
    result = structure.model_copy(deep=True)
    offset, residue_index = len(result.atoms), len(result.residues)
    result.residues.append(
        ResidueIdentity(
            index=residue_index,
            chain_index=max(r.chain_index for r in result.residues) + 1,
            chain_id="L",
            number="1",
            name=name,
        )
    )
    for atom in molecule.GetAtoms():
        i = atom.GetIdx()
        result.atoms.append(
            PdbAtom(
                identity=AtomIdentity(
                    index=offset + i,
                    residue_index=residue_index,
                    name=f"{atom.GetSymbol()}{i + 1}",
                    element=atom.GetSymbol(),
                    formal_charge=atom.GetFormalCharge(),
                ),
                serial=offset + i + 1,
                record="HETATM",
                xyz=tuple(molecule.GetConformer().GetAtomPosition(i)),
            )
        )
    for bond in molecule.GetBonds():
        result.bonds.append(
            (offset + bond.GetBeginAtomIdx(), offset + bond.GetEndAtomIdx(), 1)
        )
    result.raw_atom_count = len(result.atoms)
    return result


def _reconstruct_terminal_oxt(source: Path, directory: Path) -> Path:
    """Copy the input with missing chain-terminal OXT atoms placed geometrically.

    Reuses the md/fix-structure text-level terminal repair without residue
    substitutions. The repair record lists reconstructed atoms, oxygen aliases,
    and removed terminal acid protons.
    """
    from cadd_md.fix_structure.repair import normalize_nonstandard_residues_pdb

    repaired = directory / "terminal_oxt_input.pdb"
    metadata = normalize_nonstandard_residues_pdb(
        source,
        repaired,
        mode="always",
        reconstruct_terminal_oxt=True,
        terminal_treatment="charged",
        substitutions={},
    )
    if metadata.get("skipped_terminal_repairs"):
        raise ValueError(
            f"Terminal OXT could not be reconstructed: {metadata['skipped_terminal_repairs']}"
        )
    write_record(
        directory / "terminal_oxt_repair.json",
        {
            "schema_version": 1,
            "source": str(source),
            "source_sha256": sha256_file(source),
            "output_sha256": sha256_file(repaired),
            "reconstructed_oxt": metadata.get("reconstructed_oxt", []),
            "deprotonated_termini": metadata.get("deprotonated_termini", []),
            "renamed_terminal_oxygens": metadata.get("renamed_terminal_oxygens", []),
            "geometry": "planar carboxylate, 1.25 A C-OXT; relaxed by the minimization",
        },
    )
    return repaired


def read_inputs(config: MinimizeConfig, directory: Path) -> InputComplex:
    """Resolve identities and reject unaccounted components before parameterization."""
    directory.mkdir(parents=True, exist_ok=True)
    source = config.complex_pdb_path or config.protein_pdb_path
    if config.terminal_oxt == "reconstruct":
        source = _reconstruct_terminal_oxt(source, directory)
    structure = read_pdb(source)
    if config.protein_pdb_path is not None:
        if any(r.name == config.lig_resname for r in structure.residues):
            raise ValueError(
                "Protein/environment input already contains the target ligand residue name"
            )
        ligand = load_authoritative_ligand(config.ligand_path)
        structure = _append_ligand(structure, ligand, config.lig_resname)
        # Preserve original receptor identities in memory; record both sources.
    write_record(directory / "input_identity.json", structure.manifest())
    ligand_residues = [
        r.index for r in structure.residues if r.name == config.lig_resname
    ]
    if len(ligand_residues) != 1:
        raise ValueError("Target ligand residue name must select exactly one residue")
    ligand_index = ligand_residues[0]
    ligand, evidence = resolve_ligand(
        config.ligand_path,
        structure,
        config.lig_resname,
        directory / "ligand",
        atom_map_path=config.ligand_atom_map_path,
    )
    if config.ligand_net_charge is not None and config.ligand_net_charge != sum(
        a.GetFormalCharge() for a in ligand.GetAtoms()
    ):
        raise ValueError("ligand_net_charge contradicts authoritative ligand chemistry")
    if any(a.GetSymbol() not in ORGANIC_ELEMENTS for a in ligand.GetAtoms()):
        raise ValueError(
            "Target ligand contains unsupported elements for GAFF2 chemistry"
        )
    molecules = {ligand_index: ligand}
    maps = {
        ligand_index: {int(k): v for k, v in evidence["complex_atom_mapping"].items()}
    }
    cofactor_specs = {c.residue_index: c for c in config.cofactors}
    isolated = set(config.isolated_ion_residue_indices)
    known = set(range(len(structure.residues)))
    if not (set(cofactor_specs) | isolated) <= known:
        raise ValueError(
            "Component specification addresses an unknown input residue index"
        )
    if (
        ligand_index in cofactor_specs
        or ligand_index in isolated
        or set(cofactor_specs) & isolated
    ):
        raise ValueError("Component specifications overlap")
    kinds = {}
    for residue in structure.residues:
        i = residue.index
        atoms = [a for a in structure.atoms if a.identity.residue_index == i]
        if i == ligand_index:
            kinds[i] = "ligand"
        elif residue.name in PROTEIN_NAMES:
            if i in cofactor_specs or i in isolated:
                raise ValueError(
                    f"Protein residue {i} cannot be reclassified as a component"
                )
            kinds[i] = "protein"
        elif residue.name in WATER_NAMES:
            if i in cofactor_specs or i in isolated:
                raise ValueError(
                    f"Water residue {i} cannot be reclassified as a component"
                )
            if sorted(a.identity.element for a in atoms) not in (
                ["O"],
                ["H", "O"],
                ["H", "H", "O"],
            ):
                raise ValueError(f"Water residue {i} has unsupported atom inventory")
            kinds[i] = "water"
        elif i in cofactor_specs:
            spec = cofactor_specs[i]
            indices = [a.identity.index for a in atoms]
            part_dir = directory / f"cofactor_{i}"
            part_dir.mkdir()
            path = part_dir / "input.pdb"
            export = write_pdb_subset(structure, path, indices)
            map_path = None
            if spec.atom_map_path is not None:
                mapping = ExplicitLigandMap.model_validate_json(
                    spec.atom_map_path.read_text()
                )
                if (
                    mapping.complex_sha256 != structure.source_sha256
                    or mapping.template_sha256 != sha256_file(spec.chemistry_path)
                ):
                    raise ValueError(
                        f"Cofactor {i} atom-map checksum does not match its inputs"
                    )
                serial_to_index = {a.serial: a.identity.index for a in atoms}
                for pair in mapping.atom_pairs:
                    if pair.complex_atom_serial not in serial_to_index:
                        raise ValueError(
                            f"Cofactor {i} atom map addresses another component"
                        )
                    pair.complex_atom_serial = export.export_atoms[
                        serial_to_index[pair.complex_atom_serial]
                    ]
                mapping.complex_sha256 = sha256_file(path)
                map_path = part_dir / "atom_map.json"
                write_record(map_path, mapping)
            mol, report = resolve_ligand(
                spec.chemistry_path,
                read_pdb(path),
                residue.name,
                part_dir,
                atom_map_path=map_path,
            )
            if any(a.GetSymbol() not in ORGANIC_ELEMENTS for a in mol.GetAtoms()):
                raise ValueError(
                    f"Cofactor residue {i} requires supplied metal/cofactor parameters"
                )
            kinds[i], molecules[i] = "cofactor", mol
            maps[i] = {
                indices[int(k)]: v for k, v in report["complex_atom_mapping"].items()
            }
        elif i in isolated:
            if len(atoms) != 1 or atoms[0].identity.element not in ION_NAMES:
                raise ValueError(
                    f"Isolated ion residue {i} supports only Na+, K+, or Cl- automatically"
                )
            kinds[i] = "ion"
        elif config.amber_topology_path is not None:
            kinds[i] = (
                "metal"
                if any(a.identity.element in METAL_ELEMENTS for a in atoms)
                else "cofactor"
            )
        else:
            raise ValueError(
                f"Unsupported component residue {i} ({residue.name}); supply cofactor chemistry, declare an isolated ion, or use prepared Amber"
            )
    if "protein" not in kinds.values():
        raise ValueError("A protein–ligand complex must contain protein residues")
    ligand_atoms = {
        a.identity.index
        for a in structure.atoms
        if a.identity.residue_index == ligand_index
    }
    for a, b, _ in structure.bonds:
        if (a in ligand_atoms) != (b in ligand_atoms):
            raise ValueError("Covalent target ligands are unsupported")
    for link in structure.cross_links:
        a, b = link.atom_indices
        if (a in ligand_atoms) != (b in ligand_atoms):
            raise ValueError("Covalent target ligands are unsupported")
    sites = {site.atom_index: site for site in config.metal_sites}
    if len(sites) != len(config.metal_sites):
        raise ValueError("Duplicate metal-site atom indices")
    for index, site in sites.items():
        if (
            index >= len(structure.atoms)
            or structure.atoms[index].identity.element not in METAL_ELEMENTS
        ):
            raise ValueError(
                f"Metal-site atom {index} is not a supported metal identity"
            )
        if len(set(site.coordinating_atom_indices)) != len(
            site.coordinating_atom_indices
        ) or any(
            i < 0 or i >= len(structure.atoms) or i == index
            for i in site.coordinating_atom_indices
        ):
            raise ValueError(
                f"Metal site {index} has invalid coordinating atom indices"
            )
    for atom in structure.atoms:
        if (
            atom.identity.element in METAL_ELEMENTS
            and atom.identity.residue_index not in isolated
            and atom.identity.index not in sites
        ):
            raise ValueError(
                f"Metal atom {atom.identity.index} requires explicit oxidation state, coordination, and parameter source"
            )
    return InputComplex(structure, kinds, molecules, maps, ligand_index)

"""Explicit terminal chemistry, independent of side-chain protonation policy.

OpenMM imports are lazy. The existing PDB repair helpers own coordinate edits;
this module owns decisions and their enforcement through hydrogen placement.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterator, Literal, cast

from cadd_md.protein_states import topology_residue_key

TerminalPolicy = Literal["charged", "preserve", "cap"]
logger = logging.getLogger(__name__)


def resolve_policy(policy: str | None, legacy_cap: bool = False) -> TerminalPolicy:
    if policy is not None and policy not in {"charged", "preserve", "cap"}:
        raise ValueError("termini_policy must be charged, preserve, or cap")
    if legacy_cap and policy not in {None, "cap"}:
        raise ValueError("cap_neutral_termini=true conflicts with termini_policy")
    if legacy_cap:
        logger.warning("cap_neutral_termini is deprecated; use termini_policy: cap")
    return cast(TerminalPolicy, policy or ("cap" if legacy_cap else "charged"))


def _terminal_groups(topology: Any) -> Iterator[tuple[str, Any, Any]]:
    from . import repair as r

    neighbors = r.build_neighbors(topology)
    for segment in r.terminal_segments_by_chain(topology):
        protein = [res for res in segment if r.is_protein_residue(res)]
        if not protein:
            continue
        for kind, residue, atom_name in (
            ("N", protein[0], "N"),
            ("C", protein[-1], "C"),
        ):
            atom = r.atom_by_name(residue, atom_name)
            # Caps and any other explicit covalent partner prevent a free terminus.
            if atom is not None and any(
                a.residue is not residue for a in neighbors.get(atom, [])
            ):
                continue
            if kind == "N" and any(
                r.is_cap_residue(x) for x in segment[: segment.index(residue)]
            ):
                continue
            if kind == "C" and any(
                r.is_cap_residue(x) for x in segment[segment.index(residue) + 1 :]
            ):
                continue
            yield kind, residue, atom


def _hydrogens(parent: Any, residue: Any, topology: Any, positions: Any) -> list[Any]:
    """Use explicit connectivity, or an unambiguous local covalent distance.

    Unlike the legacy capping heuristic, a proton name alone is not evidence.
    Populate missing O-H bonds so OpenMM can match a neutral terminal template.
    """
    from . import repair as r
    from openmm import unit

    if parent is None:
        return []
    neighbors = r.build_neighbors(topology)
    xyz = positions.value_in_unit(unit.nanometer)
    result = []
    for h in residue.atoms():
        if not r.is_hydrogen(h):
            continue
        bonded = neighbors.get(h, [])
        if bonded:
            if parent in bonded:
                if len(bonded) != 1:
                    raise ValueError(
                        f"Ambiguous hydrogen bonding at {topology_residue_key(residue)}:{h.name}"
                    )
                result.append(h)
            continue
        candidates = [
            a
            for a in residue.atoms()
            if not r.is_hydrogen(a)
            and 0.04 < r.norm(r.sub(xyz[a.index], xyz[h.index])) <= 0.135
        ]
        if len(candidates) == 1 and candidates[0] is parent:
            topology.addBond(parent, h)
            result.append(h)
    return result


def analyze_termini(
    topology: Any, positions: Any, policy: str, *, strict: bool = True
) -> list[dict]:
    """Record evidence and lock the requested terminal hydrogen inventory."""
    from . import repair as r

    decisions = []
    seen: set[tuple[str, str]] = set()
    for kind, residue, atom in _terminal_groups(topology):
        key = topology_residue_key(residue)
        if (key, kind) in seen:
            raise ValueError(
                f"Ambiguous repeated terminal residue identifier {key}; use unique residue IDs within repeated chain IDs"
            )
        seen.add((key, kind))
        names = {a.name: a for a in residue.atoms()}
        if len(names) != len(list(residue.atoms())):
            raise ValueError(f"Duplicate atom names at terminal residue {key}")
        evidence: list[tuple[str, str]] = []
        if kind == "N":
            evidence = [
                (h.name, "N") for h in _hydrogens(atom, residue, topology, positions)
            ]
            neutral_count = 1 if residue.name == "PRO" else 2
            state = (
                "neutral"
                if len(evidence) == neutral_count
                else ("charged" if len(evidence) == neutral_count + 1 else "ambiguous")
            )
            target = (
                [
                    (name, "N")
                    for name in (
                        ("H2", "H3") if residue.name == "PRO" else ("H", "H2", "H3")
                    )
                ]
                if policy == "charged"
                else evidence
            )
            complete = atom is not None and "CA" in names
        else:
            complete = all(name in names for name in ("C", "CA", "O", "OXT"))
            for name in ("O", "OXT"):
                if name in names:
                    evidence.extend(
                        (h.name, name)
                        for h in _hydrogens(names[name], residue, topology, positions)
                    )
            acid_names = {
                a.name
                for a in residue.atoms()
                if r.is_hydrogen(a) and a.name in r.TERMINAL_ACID_PROTON_NAMES
            }
            # A recognized acid proton without a proven oxygen parent is incomplete,
            # not an instruction to silently deprotonate in preserve mode.
            unattached = acid_names - {h for h, _ in evidence}
            # HT2 can also be a terminal N hydrogen: connectivity disambiguates it.
            n_h = {
                h.name for h in _hydrogens(names.get("N"), residue, topology, positions)
            }
            unattached -= n_h
            state = (
                "neutral"
                if complete and len(evidence) == 1 and not unattached
                else (
                    "charged"
                    if complete and not evidence and not unattached
                    else "ambiguous"
                )
            )
            target = [] if policy == "charged" else evidence
        if strict and (not complete or (policy != "charged" and state == "ambiguous")):
            raise ValueError(
                f"Ambiguous or incomplete {kind}-terminus at {key} ({residue.name}); "
                f"termini_policy={policy} cannot infer its chemistry. Prepare the terminal atoms "
                "and protonation explicitly (a free C-terminus needs both O and OXT)."
            )
        decisions.append(
            {
                "residue": key,
                "resname": residue.name,
                "terminus": kind,
                "input_state": state,
                "input_hydrogens": evidence,
                "state": "charged" if policy == "charged" else state,
                "hydrogens": target,
                "policy": policy,
            }
        )
    return decisions


def prepare_termini(
    source: Path, directory: Path, policy: str, report: dict, *, quiet: bool
) -> Path:
    from openmm.app import PDBFile
    from . import repair as r

    # Alias-only pass permits recognition without changing protonation or atoms.
    alias_path = directory / "terminal_aliases.pdb"
    aliases = r.normalize_nonstandard_residues_pdb(
        source,
        alias_path,
        substitutions={},
        terminal_treatment="aliases",
        reconstruct_terminal_oxt=False,
    )
    if aliases.get("normalized"):
        source = alias_path
    report["aliases"] = aliases
    pdb = PDBFile(str(source))
    report["input_termini"] = analyze_termini(
        pdb.topology, pdb.positions, policy, strict=False
    )
    if policy == "charged":
        target = directory / "charged_termini.pdb"
        changes = r.normalize_nonstandard_residues_pdb(source, target, substitutions={})
        report["edits"] = changes
        if changes.get("normalized"):
            source = target
    elif policy == "cap":
        eligible = {(d["residue"], d["terminus"]) for d in report["input_termini"]}
        terms = [
            t
            for t in r.detect_neutral_uncapped_termini(pdb.topology, pdb.positions)
            if (
                topology_residue_key(list(pdb.topology.residues())[t.residue_index]),
                t.terminus,
            )
            in eligible
        ]
        report["caps"] = [
            {
                "residue": topology_residue_key(
                    list(pdb.topology.residues())[t.residue_index]
                ),
                "terminus": t.terminus,
                "cap": "ACE" if t.terminus == "N" else "NME",
                "reason": t.reason,
            }
            for t in terms
        ]
        removed = r.atoms_to_remove_for_capping(pdb.topology, pdb.positions, terms)
        report["removed_atoms"] = [
            {"residue": topology_residue_key(a.residue), "atom": a.name}
            for a in pdb.topology.atoms()
            if a.index in removed
        ]
        if terms:
            target = directory / "capped.pdb"
            r.cap_terms_manually(source, target, terms)
            source = target
    if not quiet:
        logger.info(
            "Terminal treatment: policy=%s, input=%s", policy, report["input_termini"]
        )
    return source


def terminal_hydrogen_variants(
    modeller: Any, variants: list, ph: float, decisions: list[dict]
) -> list:
    """Combine OpenMM's standard side-chain H definitions with locked termini.

    This small adapter uses OpenMM's loaded hydrogen definitions; explicit H
    lists are a public Modeller API. No force-field templates are modified.
    """
    from openmm.app import Modeller

    Modeller._loadStandardHydrogenDefinitions()
    result = list(variants)
    for residue in modeller.topology.residues():
        selected = [
            d for d in decisions if d["residue"] == topology_residue_key(residue)
        ]
        if not selected:
            continue
        definition = Modeller._residueHydrogens.get(residue.name)
        if definition is None:
            raise ValueError(
                f"No hydrogen definitions for terminal residue {topology_residue_key(residue)} ({residue.name})"
            )
        variant = variants[residue.index]
        if variant is None and residue.name == "HIS":
            names = {a.name for a in residue.atoms()}
            variant = (
                "HIP"
                if ph <= 6.5 or {"HD1", "HE2"} <= names
                else ("HIE" if "HE2" in names else "HID")
            )
        is_n = residue == list(residue.chain.residues())[0]
        is_c = residue == list(residue.chain.residues())[-1]
        names = {a.name for a in residue.atoms()}
        hydrogens = [
            (h.name, h.parent)
            for h in definition.hydrogens
            if (
                (variant is None and ph <= h.maxph)
                or (h.variants is None and ph <= h.maxph)
                or (h.variants is not None and variant in h.variants)
            )
            and (
                h.terminal is None
                or (is_n and "N" in h.terminal)
                or (is_c and "C" in h.terminal)
                or (not is_n and not is_c and "-" in h.terminal)
            )
            and h.parent in names
        ]
        for decision in selected:
            parents = {"N"} if decision["terminus"] == "N" else {"O", "OXT"}
            hydrogens = [
                (h, parent) for h, parent in hydrogens if parent not in parents
            ]
            hydrogens.extend(tuple(pair) for pair in decision["hydrogens"])
        result[residue.index] = hydrogens
    return result


def validate_termini(topology: Any, positions: Any, expected: list[dict]) -> None:
    actual = analyze_termini(topology, positions, "preserve")
    by_key = {(d["residue"], d["terminus"]): d for d in actual}
    if set(by_key) != {(d["residue"], d["terminus"]) for d in expected}:
        raise ValueError("Terminal identities changed during hydrogen repair")
    for decision in expected:
        current = by_key[decision["residue"], decision["terminus"]]

        # H -> H1 is a chemistry-equivalent Amber serialization alias.
        def signature(pairs):
            return sorted(
                ("H1" if h == "H" and parent == "N" else h, parent)
                for h, parent in pairs
            )

        if current["state"] != decision["state"] or signature(
            current["hydrogens"]
        ) != signature(decision["hydrogens"]):
            raise ValueError(
                f"Terminal chemistry changed during hydrogen repair at {decision['residue']} ({decision['terminus']})"
            )


def write_terminal_bonds(path: Path, decisions: list[dict]) -> None:
    """Persist terminal N-H and O-H connectivity even for standard residues.

    PDBFile omits CONECT for standard amino acids. These bonds are essential for
    a subsequent reader to retain terminal chemistry with custom H names.
    """
    from openmm.app import PDBFile

    pdb = PDBFile(str(path))
    lines = path.read_text().splitlines()
    atom_lines = [line for line in lines if line.startswith(("ATOM  ", "HETATM"))]
    serials = {
        a.index: int(line[6:11]) for a, line in zip(pdb.topology.atoms(), atom_lines)
    }
    bonds = []
    for residue in pdb.topology.residues():
        names = {a.name: a for a in residue.atoms()}
        for decision in decisions:
            if decision["residue"] != topology_residue_key(residue):
                continue
            for h, parent in decision["hydrogens"]:
                if h not in names or parent not in names:
                    raise ValueError(
                        f"Terminal atom lost on serialization at {decision['residue']}"
                    )
                bonds.append(
                    f"CONECT{serials[names[parent].index]:5d}{serials[names[h].index]:5d}"
                )
    if bonds:
        index = next(
            (i for i, line in enumerate(lines) if line.strip() == "END"), len(lines)
        )
        lines[index:index] = bonds
        path.write_text("\n".join(lines) + "\n")

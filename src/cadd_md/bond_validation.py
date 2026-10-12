"""Read-only comparison of authoritative chemistry and Amber bond encodings.

Encoding rules follow AmberClassic src/antechamber/{bondtype,mol2}.c. AC partial
charges are deliberately not interpreted as atomic formal charges.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .structure_contract import sha256_file

MAX_RESONANCE_FORMS = 1000
AROMATIC_MOL2_TYPES = {"C.ar", "N.ar", "ca", "cp", "pb", "nb"}
AC_CODES = {1, 2, 3, 6, 7, 8, 9, 10}


def _edges(
    rows: list[list[str]], mapping: dict[int, int], *, ac: bool
) -> dict[tuple[int, int], str]:
    result: dict[tuple[int, int], str] = {}
    serials: set[int] = set()
    for row in rows:
        if len(row) < 4:
            raise ValueError("Incomplete parameterized bond record")
        serial, first, second = map(int, row[:3])
        if serial <= 0 or serial in serials:
            raise ValueError("Duplicate parameterized bond ID")
        serials.add(serial)
        if first not in mapping or second not in mapping:
            raise ValueError("Parameterized bond has unknown atom endpoint")
        edge = tuple(sorted((mapping[first], mapping[second])))
        if first == second or edge in result:
            raise ValueError("Parameterized graph has a self-bond or duplicate bond")
        token = row[3]
        if (ac and int(token) not in AC_CODES) or (
            not ac and token not in {"1", "2", "3", "ar", "am"}
        ):
            raise ValueError(f"Unsupported {'AC' if ac else 'MOL2'} bond code: {token}")
        result[edge] = token
    return result


def _terminal_chalcogen(atom: Any) -> bool:
    return atom.GetAtomicNum() in (8, 16) and atom.GetDegree() == 1


def _special_environment(bond: Any, code: int) -> bool:
    """Guard Amber's delocalized encodings using the complete candidate graph."""
    order = bond.GetBondTypeAsDouble()
    if order not in (1, 2):
        return False
    for end, center in (
        (bond.GetBeginAtom(), bond.GetEndAtom()),
        (bond.GetEndAtom(), bond.GetBeginAtom()),
    ):
        if not _terminal_chalcogen(end):
            continue
        count = sum(_terminal_chalcogen(a) for a in center.GetNeighbors())
        number, degree = center.GetAtomicNum(), center.GetDegree()
        if code == 6:
            if number == 7 and degree in (2, 3) and count >= 2:
                return True
        elif code == 9:
            # finalize part4: terminal single O/S; parts2/5: supported delocalized groups.
            if order == 1:
                return True
            if (
                (number == 6 and degree == 3 and count >= 2)
                or (number == 15 and degree == 4 and count >= 2)
                or (number == 16 and degree == 4 and count >= 3)
                or (number == 16 and degree == 3 and count == 2)
                or (number == 7 and degree == 3 and count >= 2)
            ):
                return True
    return False


def _is_amide(bond: Any) -> bool:
    if bond.GetBondTypeAsDouble() != 1:
        return False
    for carbon, nitrogen in (
        (bond.GetBeginAtom(), bond.GetEndAtom()),
        (bond.GetEndAtom(), bond.GetBeginAtom()),
    ):
        if carbon.GetAtomicNum() == 6 and nitrogen.GetAtomicNum() == 7:
            if any(
                b.GetBondTypeAsDouble() == 2
                and b.GetOtherAtom(carbon).GetAtomicNum() == 8
                for b in carbon.GetBonds()
            ):
                return True
    return False


def _serialized_token(code: int, types: tuple[str, str], bond: Any) -> str:
    if code == 1:
        return "am" if set(types) == {"N.am", "C.2"} and _is_amide(bond) else "1"
    if code == 2:
        return "1" if set(types) == {"C.2", "O.co2"} else "2"
    if code in (7, 8):
        return "ar" if all(t in AROMATIC_MOL2_TYPES for t in types) else str(code - 6)
    return {3: "3", 6: "2", 9: "1", 10: "ar"}[code]


def _candidate_matches(
    candidate: Any,
    observed: dict[tuple[int, int], str],
    codes: dict[tuple[int, int], str] | None,
    types: dict[int, str],
) -> bool:
    for edge, token in observed.items():
        bond = candidate.GetBondBetweenAtoms(*edge)
        order = bond.GetBondTypeAsDouble()
        if codes is None:
            if token == "ar":
                accepted = bond.GetIsAromatic()
            elif token == "am":
                accepted = _is_amide(bond)
            else:
                accepted = order == int(token)
            if not accepted:
                return False
            continue
        code = int(codes[edge])
        if code in (1, 2, 3):
            accepted = order == code
        elif code in (7, 8):
            accepted = bond.GetIsAromatic() and order == code - 6
        elif code == 10:
            accepted = bond.GetIsAromatic()
        else:
            accepted = _special_environment(bond, code)
        if not accepted or token != _serialized_token(
            code, (types[edge[0]], types[edge[1]]), bond
        ):
            return False
    return True


def _candidates(molecule: Any) -> Iterator[Any]:
    from rdkit import Chem

    original = Chem.Mol(molecule)
    Chem.Kekulize(original, clearAromaticFlags=False)
    yield original

    def signature(candidate: Any) -> tuple:
        return (
            tuple(a.GetFormalCharge() for a in candidate.GetAtoms()),
            tuple(b.GetBondTypeAsDouble() for b in candidate.GetBonds()),
        )

    seen = {signature(original)}
    supplier = Chem.ResonanceMolSupplier(
        molecule, flags=Chem.KEKULE_ALL, maxStructs=MAX_RESONANCE_FORMS + 1
    )
    supplier.SetNumThreads(1)
    for candidate in supplier:
        key = signature(candidate)
        if key not in seen:
            seen.add(key)
            yield candidate


def _ac_evidence(
    path: Path, molecule: Any, atoms: list[list[str]], mapping: dict[int, int]
) -> dict[tuple[int, int], str]:
    from .ligand_chemistry import _coordinate_mapping

    if not path.is_file():
        raise ValueError(
            "Unsupported Amber output: required ANTECHAMBER_AC.AC evidence is missing"
        )
    records = [line.split() for line in path.read_text().splitlines()]
    ac_atoms = [row[1:] for row in records if row and row[0] == "ATOM"]
    if not ac_atoms or any(len(row) != 9 for row in ac_atoms):
        raise ValueError("Incomplete AC atom evidence")
    ids = [int(row[0]) for row in ac_atoms]
    if (
        any(i <= 0 for i in ids)
        or len(set(ids)) != len(ids)
        or len({row[1] for row in ac_atoms}) != len(ids)
    ):
        raise ValueError("Duplicate AC atom identity")
    if len({(row[2], row[3]) for row in ac_atoms}) != 1:
        raise ValueError("AC evidence requires one organic residue")
    xyz = np.array([[float(value) for value in row[4:7]] for row in ac_atoms])
    indices = _coordinate_mapping(
        molecule.GetConformer().GetPositions(),
        xyz,
        np.ones((len(ac_atoms), molecule.GetNumAtoms()), dtype=bool),
        comparison="AC vs authoritative ligand",
    )
    ac_mapping = dict(zip(ids, indices))
    by_index = {mapping[int(row[0])]: row for row in atoms}
    for row in ac_atoms:
        other = by_index[ac_mapping[int(row[0])]]
        if row[8] != other[5] or row[2] != other[7]:
            raise ValueError("AC/MOL2 atom types or residue identities disagree")
        if (
            np.linalg.norm(
                np.array([float(v) for v in row[4:7]])
                - np.array([float(v) for v in other[2:5]])
            )
            > 0.002
        ):
            raise ValueError("AC/MOL2 coordinates disagree")
    charge = [row for row in records if row and row[0] == "CHARGE"]
    if (
        len(charge) != 1
        or len(charge[0]) < 2
        or float(charge[0][1]) != sum(a.GetFormalCharge() for a in molecule.GetAtoms())
    ):
        raise ValueError("AC total formal charge disagrees with authoritative ligand")
    return _edges(
        [row[1:] for row in records if row and row[0] == "BOND"], ac_mapping, ac=True
    )


def validate_bond_representation(
    molecule: Any,
    atoms: list[list[str]],
    rows: list[list[str]],
    mapping: dict[int, int],
    *,
    ac_path: Path | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Require a complete, mapped resonance witness for supported Amber encodings."""
    evidence = report if report is not None else {}
    evidence.update(
        policy_version=1,
        status="rejected",
        candidate_limit=MAX_RESONANCE_FORMS,
        candidates_examined=0,
        atom_mapping=mapping,
        ac_path=str(ac_path) if ac_path else None,
    )
    try:
        observed = _edges(rows, mapping, ac=False)
        expected = {
            tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
            for b in molecule.GetBonds()
        }
        if set(observed) != expected:
            raise ValueError(
                "Parameterized graph connectivity differs from authoritative ligand chemistry"
            )
        codes = None
        if ac_path is not None:
            if ac_path.is_file():
                evidence["ac_sha256"] = sha256_file(ac_path)
            codes = _ac_evidence(ac_path, molecule, atoms, mapping)
            if set(codes) != expected:
                raise ValueError("AC/MOL2 graph connectivity disagrees")
        types = {mapping[int(row[0])]: row[5] for row in atoms}
        for index, atom_type in types.items():
            token = atom_type.split(".")[0].lower()
            element = next(
                (p for p in ("cl", "br", "si") if token.startswith(p)), token[:1]
            )
            if element != molecule.GetAtomWithIdx(index).GetSymbol().lower():
                raise ValueError(
                    "MOL2 atom type element differs from authoritative atom identity"
                )
        for count, candidate in enumerate(_candidates(molecule)):
            if count >= MAX_RESONANCE_FORMS:
                raise ValueError(
                    "Resonance search limit reached without a matching representation"
                )
            evidence["candidates_examined"] = count + 1
            if _candidate_matches(candidate, observed, codes, types):
                evidence.update(
                    status="accepted",
                    interpretation="amber_encoding" if codes else "resonance",
                    affected_bonds=[
                        {
                            "atoms": list(edge),
                            "mol2": observed[edge],
                            "ac": codes[edge] if codes else None,
                            "candidate_order": candidate.GetBondBetweenAtoms(
                                *edge
                            ).GetBondTypeAsDouble(),
                        }
                        for edge in observed
                        if observed[edge]
                        != str(
                            int(
                                candidate.GetBondBetweenAtoms(
                                    *edge
                                ).GetBondTypeAsDouble()
                            )
                        )
                    ],
                    candidate_formal_charges=[
                        a.GetFormalCharge() for a in candidate.GetAtoms()
                    ],
                )
                return evidence
        raise ValueError(
            "Parameterized MOL2 graph differs from authoritative ligand chemistry: no matching supported representation"
        )
    except Exception as exc:
        evidence["reason"] = f"{type(exc).__name__}: {exc}"
        raise

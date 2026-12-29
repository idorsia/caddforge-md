"""Bind an SDF to a bonded topology once, then reuse features for all frames."""

import json
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace

from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

from ..ligand_binding import MAX_MAPPINGS, load_chemistry_template
from ..protein_states import ALIASES, PROTEIN_NAMES, STATE_PARENT
from ..trajectory_analysis.analysis import _selection
from ..trajectory_common import protein_atom_indices


@dataclass
class Features:
    donors: dict[int, list[int]] = field(default_factory=dict)
    acceptors: set[int] = field(default_factory=set)
    hydrophobic: set[int] = field(default_factory=set)
    charge: dict[int, int] = field(default_factory=dict)
    halogen: dict[int, int] = field(default_factory=dict)
    rings: list[tuple[int, ...]] = field(default_factory=list)

    def labels(self, index):
        labels = [
            name
            for name in ("donors", "acceptors", "hydrophobic", "halogen")
            if index in getattr(self, name)
        ]
        if index in self.charge:
            labels.append(f"charge{self.charge[index]:+d}")
        if any(index in ring for ring in self.rings):
            labels.append("aromatic")
        return labels

    def as_dict(self):
        return {
            "donors": self.donors,
            "acceptors": sorted(self.acceptors),
            "hydrophobic": sorted(self.hydrophobic),
            "charge": self.charge,
            "halogen": self.halogen,
            "rings": self.rings,
        }


def _heavy_graph(elements, neighbors):
    """Element/connectivity matching independent of missing topology bond orders."""
    graph = Chem.RWMol()
    heavy = [i for i, z in elements.items() if z > 1]
    local = {}
    for i in heavy:
        atom = Chem.Atom(elements[i])
        atom.SetNoImplicit(True)
        # Attached hydrogen count is part of the graph label, even for zero.
        atom.SetIsotope(1 + sum(elements[j] == 1 for j in neighbors[i]))
        local[i] = graph.AddAtom(atom)
    for i in heavy:
        for j in neighbors[i]:
            if j in local and i < j:
                graph.AddBond(local[i], local[j], Chem.BondType.SINGLE)
    return graph.GetMol(), heavy


def _ligand_features(mol, features, mapping):
    result = Features()
    for feature in features:
        family = feature.GetFamily()
        group = [mol.GetAtomWithIdx(j) for j in feature.GetAtomIds()]
        net_charge = sum(atom.GetFormalCharge() for atom in group)
        for j in feature.GetAtomIds():
            a = mol.GetAtomWithIdx(j)
            i = mapping[j]
            if family == "Donor":
                hs = sorted(
                    mapping[h.GetIdx()]
                    for h in a.GetNeighbors()
                    if h.GetAtomicNum() == 1
                )
                if hs:
                    result.donors[i] = hs
            elif family == "Acceptor" and a.GetFormalCharge() <= 0:
                result.acceptors.add(i)
            elif family in {"Hydrophobe", "LumpedHydrophobe"} and a.GetSymbol() in {
                "C",
                "S",
                "Cl",
                "Br",
                "I",
            }:
                result.hydrophobic.add(i)
            # For delocalized groups, equivalently bound atoms carry the
            # same contact feature regardless of the chosen resonance form.
            elif (
                family == "NegIonizable"
                and net_charge < 0
                and a.GetSymbol() == "O"
                and a.GetDegree() == 1
            ):
                result.charge[i] = -1
                result.acceptors.add(i)
            elif family == "PosIonizable" and net_charge > 0 and a.GetSymbol() == "N":
                result.charge[i] = 1
    for a in mol.GetAtoms():
        i = mapping[a.GetIdx()]
        charge = a.GetFormalCharge()
        if charge and not any(
            charge * b.GetFormalCharge() < 0 for b in a.GetNeighbors()
        ):
            result.charge[i] = 1 if charge > 0 else -1
            if charge < 0 and a.GetSymbol() in {"O", "S"}:
                result.acceptors.add(i)
        if a.GetSymbol() in {"Cl", "Br", "I"} and a.GetDegree() == 1:
            result.halogen[i] = mapping[a.GetNeighbors()[0].GetIdx()]
    result.rings = sorted(
        tuple(sorted(mapping[i] for i in ring))
        for ring in mol.GetRingInfo().AtomRings()
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
    )
    return result


def _bind(cfg, ligand, elements, adj):
    mol = load_chemistry_template(cfg.ligand_template_sdf)
    z = {a.GetIdx(): a.GetAtomicNum() for a in mol.GetAtoms()}
    bonds = {a.GetIdx(): {b.GetIdx() for b in a.GetNeighbors()} for a in mol.GetAtoms()}
    target, indices = _heavy_graph({i: elements[i] for i in ligand}, adj)
    template, heavy = _heavy_graph(z, bonds)
    if (
        len(z) != len(ligand)
        or len(indices) != len(heavy)
        or template.GetNumBonds() != target.GetNumBonds()
    ):
        raise ValueError("Ligand template and explicit-H topology inventories differ")
    if cfg.ligand_atom_map_path:
        pairs = json.loads(cfg.ligand_atom_map_path.read_text())
        if (
            not isinstance(pairs, dict)
            or any(type(v) != int for v in pairs.values())
            or set(pairs) != {str(i) for i in heavy}
            or set(pairs.values()) != set(indices)
        ):
            raise ValueError(
                "Expected a complete SDF heavy index to topology index JSON object"
            )
        candidates = [{int(k): v for k, v in pairs.items()}]
    else:
        matches = target.GetSubstructMatches(
            template, uniquify=False, maxMatches=MAX_MAPPINGS + 1
        )
        if len(matches) > MAX_MAPPINGS:
            raise ValueError("Too many atom mappings. Supply ligand_atom_map_path")
        candidates = [
            dict(zip(heavy, (indices[j] for j in match))) for match in matches
        ]
    factory = ChemicalFeatures.BuildFeatureFactory(
        str(RDConfig.RDDataDir) + "/BaseFeatures.fdef"
    )
    features = factory.GetFeaturesForMol(mol)
    best = None
    for mapping in candidates:
        for j in heavy:
            i = mapping[j]
            if z[j] != elements[i] or {mapping[k] for k in bonds[j] if z[k] > 1} != {
                k for k in adj[i] if elements[k] > 1
            }:
                break
            hs = sorted(k for k in bonds[j] if z[k] == 1)
            positions = sorted(k for k in adj[i] if elements[k] == 1)
            if len(hs) != len(positions):
                break
            mapping.update(zip(hs, positions))
        else:
            assigned = _ligand_features(mol, features, mapping)
            if best and best[0] != assigned:
                raise ValueError(
                    "Ambiguous ligand features. Supply ligand_atom_map_path"
                )
            if not best:
                best = assigned, {i: j for j, i in mapping.items()}
    if not best:
        raise ValueError("No matching ligand graph and hydrogen assignment")
    return best


_PHENYL = "CG CD1 CD2 CE1 CE2 CZ"
_RINGS = {
    "PHE": [_PHENYL],
    "TYR": [_PHENYL],
    "TYM": [_PHENYL],
    "HIS": ["CG ND1 CD2 CE1 NE2"],
    "TRP": ["CG CD1 NE1 CE2 CD2", "CD2 CE2 CE3 CZ2 CZ3 CH2"],
}


def _protein_features(atoms, protein, elements, adj):
    result = Features()
    residues = defaultdict(dict)
    for i in protein:
        a = atoms[i]
        if elements[i] > 1 and a.name in residues[a.residue]:
            raise ValueError(f"Ambiguous heavy atom name {a.name} in {a.residue}")
        residues[a.residue][a.name] = i
    for residue, by_name in residues.items():
        state = ALIASES.get(residue.name, residue.name)
        parent = STATE_PARENT.get(state, state)
        hs = {
            i: sorted(j for j in adj[i] if elements.get(j) == 1)
            for i in by_name.values()
        }
        if not any(hs.values()):
            raise ValueError(f"Explicit bonded hydrogens required for {residue}")
        terminal = "OXT" in by_name and not any(
            hs[by_name[k]] for k in ("O", "OXT") if k in by_name
        )
        histidine_protons = sum(
            bool(hs[by_name[k]]) for k in ("ND1", "NE2") if k in by_name
        )
        acid_proton = any(
            hs[i] for k, i in by_name.items() if k.startswith(("OD", "OE"))
        )
        for name, i in by_name.items():
            element = elements[i]
            if element in (7, 8, 16) and hs[i]:
                result.donors[i] = hs[i]
            if (
                (
                    element == 8
                    and not (
                        hs[i] and (parent in {"ASP", "GLU"} or name in {"O", "OXT"})
                    )
                )
                or (parent == "HIS" and name in {"ND1", "NE2"} and not hs[i])
                or (parent == "LYS" and name == "NZ" and len(hs[i]) == 2)
                or (element == 16 and state in {"MET", "CYM"})
            ):
                result.acceptors.add(i)
            if (
                element == 6
                and name not in {"C", "CA"}
                and not any(elements.get(j) in (7, 8) for j in adj[i])
            ):
                result.hydrophobic.add(i)
            if (
                (
                    state in {"ASP", "GLU"}
                    and name in {"OD1", "OD2", "OE1", "OE2"}
                    and not acid_proton
                )
                or (state == "CYM" and name == "SG")
                or (state == "TYM" and name == "OH")
                or (terminal and name in {"O", "OXT"})
            ):
                result.charge[i] = -1
            if (
                (state == "LYS" and name == "NZ" and len(hs[i]) == 3)
                or (state == "ARG" and name in {"NH1", "NH2", "NE"})
                or (
                    parent == "HIS"
                    and histidine_protons == 2
                    and name in {"ND1", "NE2"}
                )
                or (name == "N" and element == 7 and len(adj[i]) == 4)
            ):
                result.charge[i] = 1
        for names in _RINGS.get(parent, []):
            if not set(names.split()) <= by_name.keys():
                raise ValueError(f"Incomplete aromatic ring in {residue}")
            result.rings.append(tuple(by_name[k] for k in names.split()))
    return result


class Chemistry:
    def __init__(self, cfg, top):
        self.atoms = atoms = list(top.atoms)
        ligand = set(map(int, _selection(top, cfg.ligand_selection, "Ligand")))
        residue = atoms[min(ligand)].residue
        if (
            residue.is_water
            or residue.name in PROTEIN_NAMES
            or ligand != {a.index for a in residue.atoms}
        ):
            raise ValueError("Select one complete nonprotein, nonwater ligand residue")
        self.ligand = sorted(ligand)
        if cfg.protein_selection == "protein":
            protein = set(
                map(int, protein_atom_indices(SimpleNamespace(topology=top), None))
            )
            protein.update(a.index for a in atoms if a.residue.name in PROTEIN_NAMES)
        else:
            protein = set(map(int, _selection(top, cfg.protein_selection, "Protein")))
        if protein & ligand or any(
            a.residue.name not in PROTEIN_NAMES or a.index not in protein
            for res in {atoms[i].residue for i in protein}
            for a in res.atoms
        ):
            raise ValueError(
                "Select complete supported protein residues disjoint from the ligand"
            )
        self.protein = sorted(protein)
        adj = defaultdict(set)
        for a, b in top.bonds:
            if (a.index in ligand) != (b.index in ligand):
                raise ValueError("Covalently attached ligands are unsupported")
            adj[a.index].add(b.index)
            adj[b.index].add(a.index)
        if any(not atoms[i].element or not adj[i] for i in protein | ligand):
            raise ValueError("Explicit elements and bonds required on selected atoms")
        elements = {a.index: a.element.atomic_number for a in atoms if a.element}
        for group in (protein, ligand):
            hydrogen = [i for i in group if elements[i] == 1]
            if (group is protein and not hydrogen) or any(
                len(adj[i]) != 1 or not adj[i] <= group for i in hydrogen
            ):
                raise ValueError(
                    "Explicit bonded hydrogens required on ligand and protein"
                )
        self.lig, self.mapping = _bind(cfg, self.ligand, elements, adj)
        self.pro = _protein_features(atoms, self.protein, elements, adj)

    def residue_id(self, i):
        r = self.atoms[i].residue
        return f"{r.chain.chain_id or r.chain.index}:{r.name}{r.resSeq}#{r.index}"

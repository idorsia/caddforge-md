"""Repeat GAFF2 parameterization in separate directories and audit mapped charges."""

import argparse
import json
import subprocess
from decimal import Decimal
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_md.amber import parameterize_gaff2

PANEL = {
    "ethanol": "CCO",
    "acetate": "CC(=O)[O-]",
    "ammonium": "CC[NH3+]",
    "glycine": "[NH3+]CC(=O)[O-]",
    "phenol": "Oc1ccccc1",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "alkane16": "C" * 16,
    "alkane20": "C" * 20,
}


def generate(directory: Path, molecule: Chem.Mol) -> None:
    """Keep all AmberTools intermediates, including rejected parameterizations."""
    directory.mkdir(parents=True)

    def run(cmd: list[str], stage: str) -> None:
        with (directory / (stage + ".log")).open("w") as out:
            subprocess.run(
                cmd,
                cwd=directory,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=180,
            )

    try:
        parameterize_gaff2(
            molecule,
            sdf_path=directory / "input.sdf",
            mol2_path=directory / "output.mol2",
            frcmod_path=directory / "out.frcmod",
            residue_name="LIG",
            run=run,
            ac_path=directory / "ANTECHAMBER_AC.AC",
        )
    except ValueError as exc:
        if "exceeds normalization bounds" not in str(exc):
            raise


def audit(directory: Path) -> dict[int, Decimal]:
    """Compare pre-BCC and post-BCC totals and map raw charges to input indices."""
    report = json.loads((directory / "output.charge_validation.json").read_text())
    graph = report["graph_validation"]
    if (
        graph["status"] != "accepted"
        or "geometry converged" not in (directory / "sqm.out").read_text()
    ):
        raise ValueError(f"Unverified chemistry or SQM convergence in {directory}")
    mapping = graph["atom_mapping"]
    raw = (
        (directory / "output.raw.mol2")
        .read_text()
        .split("@<TRIPOS>ATOM")[1]
        .split("@<TRIPOS>")[0]
    )
    rows = [line.split() for line in raw.splitlines() if line.strip()]
    charges = {mapping[row[0]]: Decimal(row[8]) for row in rows}
    if len(rows) != len(charges) or set(charges) != set(range(report["atom_count"])):
        raise ValueError("Incomplete or ambiguous atom mapping")
    totals = []
    for name in ("ANTECHAMBER_AM1BCC_PRE.AC", "ANTECHAMBER_AM1BCC.AC"):
        atoms = [
            line.split()
            for line in (directory / name).read_text().splitlines()
            if line.startswith("ATOM")
        ]
        if [a[1:3] for a in atoms] != [row[:2] for row in rows]:
            raise ValueError("Atom IDs or names changed across intermediates")
        totals.append(sum(Decimal(a[-2]) for a in atoms))
    print(
        directory.name,
        report["status"],
        "pre-BCC, BCC, raw, formal (e):",
        *totals,
        sum(charges.values()),
        report["formal_charge"],
    )
    return charges


def main() -> None:
    """Generate three replicates per case or recheck an existing panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for label, smiles in PANEL.items():
        print(label)
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        if AllChem.EmbedMolecule(molecule, randomSeed=2026) != 0:
            raise ValueError(label)
        status = AllChem.MMFFOptimizeMolecule(molecule)
        if status < 0:
            raise ValueError(f"MMFF setup failed for {label}")
        if status:
            print("MMFF reached iteration limit. Keeping the fixed starting geometry.")
        inputs = set()
        samples = []
        for repeat in range(3):
            directory = args.root.resolve() / label / str(repeat)
            if not args.audit_only:
                generate(directory, molecule)
            inputs.add((directory / "input.sdf").read_bytes())
            samples.append(audit(directory))
        if len(inputs) != 1:
            raise ValueError("SDF changed between replicates")
        ranges = []
        for i in range(molecule.GetNumAtoms()):
            values = [sample[i] for sample in samples]
            ranges.append(max(values) - min(values))
        print("maximum mapped atom range (e):", max(ranges))


if __name__ == "__main__":
    main()

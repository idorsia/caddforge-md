"""One explicit Amber preparation from dry or certified pocket coordinates."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..ligand_chemistry import (
    CHARGE_TOLERANCE_E,
    validate_ligand,
)
from ..protein_handoff import (
    canonicalize_protein_states,
    export_residue_mapping,
    remap_protein_records,
    unchanged_residue_mapping,
    normalize_pdb4amber_ter_serials,
)
from ..protein_links import (
    ProteinLinkRecord,
    detect_protein_links,
    validate_protein_links,
    write_protein_links,
)
from ..protein_states import (
    ProteinStateRecord,
    plan_protein_states,
    validate_heavy_inventory,
)
from ..structure_contract import read_pdb, write_pdb_subset, write_record, sha256_file
from .amber_validation import validate_amber_solute
from .input_policy import (
    validate_system_input,
    write_retained_waters,
    check_reduce_diagnostics,
)
from .solvent import add_bulk_ions
from ..provenance import software_provenance
from ..amber import leap_path as _leap_path, parameterize_gaff2


def prepare_system(
    config: Any,
    prep_dir: Path,
    run_command: Callable,
    stdout_path: Path,
    stderr_path: Path,
) -> tuple[Path, Path]:
    """Retain all preparation evidence, including when a sub-tool fails."""
    prep_dir = prep_dir.resolve()
    prep_dir.mkdir(parents=True, exist_ok=True)
    diagnostics = prep_dir / "structure_validation"
    diagnostics.mkdir(exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "preparation_policy_version": 1,
        "status": "running",
        "input_system_kind": config.input_system_kind,
        "hydrogen_policy": config.hydrogen_policy,
        "solvation_owner": "openbpmd",
        "solvation_count": 0,
        "commands": [],
        "software": software_provenance(
            [
                *(Path(__file__).parent / name for name in (
                    "preparation.py", "input_policy.py", "amber_validation.py", "solvent.py"
                )),
                Path(__file__).parent.parent / "amber.py",
                Path(__file__).parent.parent / "charge_normalization.py",
                Path(__file__).parent.parent / "bond_validation.py",
                Path(__file__).parent.parent / "ligand_chemistry.py",
            ]
        ),
    }
    summary_path = prep_dir / "preparation_summary.json"

    def run(command: list[str], label: str) -> tuple[Path, Path]:
        directory = prep_dir / "commands" / label
        directory.mkdir(parents=True, exist_ok=True)
        out, err = directory / "stdout.log", directory / "stderr.log"
        out.touch()
        err.touch()
        entry = {
            "argv": command,
            "working_directory": str(directory.relative_to(prep_dir)),
            "status": "running",
        }
        summary["commands"].append(entry)
        try:
            run_command(command, directory, out, err)
            entry["status"] = "completed"
        except Exception as exc:
            entry.update(status="failed", error=str(exc))
            raise
        finally:
            for source, destination in ((out, stdout_path), (err, stderr_path)):
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("ab") as stream:
                    stream.write(source.read_bytes())
            write_record(summary_path, summary)
        return out, err

    try:
        original_path = config.complex_pdb_path or config.protein_pdb_path
        original = read_pdb(original_path, report_path=diagnostics / "input.json")
        write_record(diagnostics / "input.identity.json", original.manifest())
        components = validate_system_input(
            original,
            kind=config.input_system_kind,
            manifest_path=config.structure_manifest_path,
            ligand_resname=config.lig_resname,
            require_ligand=config.complex_pdb_path is not None,
        )
        summary["input_sha256"] = original.source_sha256
        if config.structure_manifest_path is not None:
            shutil.copyfile(
                config.structure_manifest_path, prep_dir / "input.hydration.json"
            )
        ligand, ligand_evidence = validate_ligand(
            config.ligand_path,
            asserted_charge=config.ligand_net_charge,
            complex_structure=original if config.complex_pdb_path is not None else None,
            ligand_resname=config.lig_resname,
            report_path=diagnostics / "ligand_input.json",
        )
        summary["ligand"] = ligand_evidence.model_dump(mode="json")
        if config.protein_states_path is not None:
            states = ProteinStateRecord.model_validate_json(
                config.protein_states_path.read_text()
            )
            links = ProteinLinkRecord.model_validate_json(
                config.protein_links_path.read_text()
            )
            if (states.output_sha256 or states.source_sha256) != original.source_sha256:
                raise ValueError(
                    "Protein-state record checksum does not match OpenBPMD input"
                )
            validate_heavy_inventory(original, states)
            validate_protein_links(original, links)
        else:
            links = detect_protein_links(original)
            states = plan_protein_states(
                original, disulfide_residues=links.disulfide_residue_indices()
            )
        if any(link.kind != "disulfide" for link in links.links):
            raise ValueError(
                "OpenBPMD does not support non-disulfide covalent cross-links"
            )
        protein_input = prep_dir / "protein_input.pdb"
        protein_pdb = prep_dir / "protein.pdb"
        protein_export = write_pdb_subset(
            original, protein_input, components.protein_atoms
        )
        protein_source = read_pdb(
            protein_input, report_path=diagnostics / "protein_input.json"
        )
        write_record(diagnostics / "protein_input.export.json", protein_export)
        states, links = remap_protein_records(
            states,
            links,
            export_residue_mapping(original.residues, protein_source, protein_export),
        )
        canonicalize_protein_states(
            protein_input, states, report_path=diagnostics / "protein_input.states.json"
        )
        write_protein_links(protein_input, links)
        write_record(diagnostics / "protein_input.links.json", links)
        water_path = prep_dir / "retained_waters.pdb"
        water_export = write_retained_waters(
            original, components.water_atoms, water_path
        )
        waters = read_pdb(water_path) if water_export is not None else None
        command = ["pdb4amber", "-i", str(protein_input), "-o", str(protein_pdb)]
        if config.hydrogen_policy == "reduce":
            command.append("--reduce")
        out, err = run(command, "pdb4amber")
        check_reduce_diagnostics(
            out.read_text(errors="replace") + err.read_text(errors="replace")
        )
        normalize_pdb4amber_ter_serials(protein_pdb, diagnostics)
        protein_output = read_pdb(
            protein_pdb, report_path=diagnostics / "pdb4amber_output.json"
        )
        states, links = remap_protein_records(
            states, links, unchanged_residue_mapping(protein_source, protein_output)
        )
        canonicalize_protein_states(
            protein_pdb, states, report_path=diagnostics / "protein_output.states.json"
        )
        write_protein_links(protein_pdb, links)
        canonicalize_protein_states(
            protein_pdb, states, report_path=diagnostics / "protein_output.states.json"
        )
        write_record(diagnostics / "protein_output.links.json", links)
        protein_output = read_pdb(protein_pdb)
        mol2 = prep_dir / "ligand_gaff2.mol2"
        frcmod = prep_dir / "ligand.frcmod"
        ligand_parameters = parameterize_gaff2(
            ligand,
            sdf_path=prep_dir / "authoritative_ligand.sdf",
            mol2_path=mol2,
            frcmod_path=frcmod,
            residue_name=config.lig_resname,
            run=run,
            ac_path=prep_dir / "commands" / "antechamber" / "ANTECHAMBER_AC.AC",
            charge_reports=summary.setdefault("charge_validation", []),
        )
        summary["ligand_parameters"] = ligand_parameters
        leap = prep_dir / "leap.in"
        assembly = [
            f"PROT = loadpdb {_leap_path(protein_pdb)}",
            f"LIG = loadmol2 {_leap_path(mol2)}",
        ]
        if waters is not None:
            assembly += [
                f"POCKET = loadpdb {_leap_path(water_path)}",
                "COMPLEX = combine { PROT LIG POCKET }",
            ]
        else:
            assembly += ["COMPLEX = combine { PROT LIG }"]
        leap.write_text(
            "\n".join(
                [
                    "source leaprc.protein.ff14SB",
                    "source leaprc.gaff2",
                    "source leaprc.water.tip3p",
                    f"loadamberparams {_leap_path(frcmod)}",
                    "loadamberparams frcmod.ions234lm_126_tip3p",
                    *assembly,
                    f"solvatebox COMPLEX TIP3PBOX {config.solvent_padding_angstrom}",
                    "check COMPLEX",
                    f"saveamberparm COMPLEX {_leap_path(prep_dir / 'solvated_raw.prm7')} {_leap_path(prep_dir / 'solvated_raw.rst7')}",
                    "SOD = sequence { Na+ }",
                    f"saveamberparm SOD {_leap_path(prep_dir / 'sodium.prm7')} {_leap_path(prep_dir / 'sodium.rst7')}",
                    "CHL = sequence { Cl- }",
                    f"saveamberparm CHL {_leap_path(prep_dir / 'chloride.prm7')} {_leap_path(prep_dir / 'chloride.rst7')}",
                    "quit",
                    "",
                ]
            )
        )
        summary["solvation_count"] = 1
        run(["tleap", "-f", str(leap)], "tleap")
        import parmed

        def load(stem: str) -> Any:
            return parmed.load_file(
                str(prep_dir / f"{stem}.prm7"), xyz=str(prep_dir / f"{stem}.rst7")
            )

        system = load("solvated_raw")
        validation_arguments = dict(
            protein=protein_output,
            ligand=ligand,
            ligand_parameters=ligand_parameters,
            waters=waters,
            states=states,
            links=links,
        )
        summary["initial_amber_validation"] = validate_amber_solute(
            system, **validation_arguments, restore_translation=True
        )
        pocket = components.pocket
        system, summary["solvent"] = add_bulk_ions(
            system,
            first_bulk_residue=summary["initial_amber_validation"][
                "solute_residue_count"
            ],
            sodium=load("sodium"),
            chloride=load("chloride"),
            ionic_strength_molar=config.ionic_strength_molar,
            pocket_center_angstrom=(
                np.asarray(pocket.structure.sphere_center_angstrom) if pocket else None
            ),
            pocket_radius_angstrom=(
                pocket.structure.sphere_radius_angstrom if pocket else None
            ),
        )
        topology_path, structure_path = (
            prep_dir / "solvated.prm7",
            prep_dir / "solvated.rst7",
        )
        system.save(str(topology_path), format="amber", overwrite=True)
        system.save(str(structure_path), format="rst7", overwrite=True)
        final = load("solvated")
        summary["final_amber_validation"] = validate_amber_solute(
            final, **validation_arguments, restore_translation=False
        )
        if (
            len(final.atoms) != len(system.atoms)
            or not np.isfinite(final.coordinates).all()
            or not np.allclose(final.coordinates, system.coordinates, atol=1e-6, rtol=0)
            or not np.allclose(final.box, system.box, atol=1e-6, rtol=0)
        ):
            raise ValueError(
                "Amber topology/restart round trip changed the atom inventory, coordinates, or box"
            )
        for name, key in (("Na+", "sodium_count"), ("Cl-", "chloride_count")):
            if sum(r.name == name for r in final.residues) != summary["solvent"][key]:
                raise ValueError(f"Final Amber ion inventory differs for {name}")
        final_charge = float(sum(a.charge for a in final.atoms))
        if (
            not np.isfinite(final_charge)
            or abs(final_charge) > CHARGE_TOLERANCE_E + 1e-6
        ):
            raise ValueError(
                "Final Amber topology is not neutral within charge tolerance"
            )
        summary["final_amber_validation"]["total_charge_e"] = final_charge
        from openmm import app

        simulation_system = app.AmberPrmtopFile(str(topology_path)).createSystem(
            nonbondedMethod=app.NoCutoff
        )
        if simulation_system.getNumParticles() != len(final.atoms):
            raise ValueError(
                "OpenMM parameter loading does not match the Amber atom count"
            )
        summary.update(
            status="completed",
            atom_count=len(final.atoms),
            residue_count=len(final.residues),
            output_sha256={
                "topology": sha256_file(topology_path),
                "restart": sha256_file(structure_path),
            },
        )
        return structure_path, topology_path
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_record(summary_path, summary)

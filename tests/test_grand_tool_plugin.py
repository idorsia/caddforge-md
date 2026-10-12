"""Unit tests for the ``grand`` tool plugin contract.

These tests assert the plugin metadata, input/output port declarations, and
package/config structure of the ``grand`` tool (spec: ``.kiro/specs/grand``).

Requirements traceability:

- 1.1  — plugin section/name registration.
- 1.2  — config/workflow class resolution.
- 1.3  — exactly two input ports with expected bindings and artifact kinds.
- 1.4  — exactly four output ports with expected bindings and artifact kinds.
- 10.1 — the ``cadd_md/grand`` package layout exists.
- 10.5 — ``GrandConfig`` extends the core ``BaseConfig``.
"""

from __future__ import annotations

from pathlib import Path

from caddforge.config import BaseConfig
from caddforge.core import ArtifactKind

from cadd_md.grand.workflow import GrandConfig, GrandWorkflow
from cadd_md.tool import GrandTool


# --------------------------------------------------------------------------- #
# Requirement 1.1 — Registration metadata
# --------------------------------------------------------------------------- #

def test_grand_tool_section_and_name() -> None:
    """GrandTool registers under section ``md`` with name ``grand`` (Req 1.1)."""
    assert GrandTool.section == "md"
    assert GrandTool.name == "grand"


# --------------------------------------------------------------------------- #
# Requirement 1.2 — Config/workflow resolution
# --------------------------------------------------------------------------- #

def test_grand_tool_resolves_config_and_workflow_classes() -> None:
    """GrandTool resolves GrandConfig and GrandWorkflow (Req 1.2)."""
    assert GrandTool.config_cls is GrandConfig
    assert GrandTool.workflow_cls is GrandWorkflow


# --------------------------------------------------------------------------- #
# Requirement 1.3 — Input ports
# --------------------------------------------------------------------------- #

def test_grand_tool_declares_structures_and_optional_chemistry_input_ports() -> None:
    """Chemistry records are explicit pipeline inputs."""
    assert len(GrandTool.input_ports) == 5


def test_grand_tool_input_port_bindings() -> None:
    """Input ports bind expected names to config fields and kinds (Req 1.3)."""
    by_name = {port.name: port for port in GrandTool.input_ports}
    assert set(by_name) == {"complex", "ligand_template", "ligand_atom_map", "protein_states", "protein_links"}
    assert by_name["protein_states"].config_field == "protein_states_path"
    assert by_name["protein_links"].config_field == "protein_links_path"

    complex_port = by_name["complex"]
    assert complex_port.config_field == "complex_pdb_path"
    assert complex_port.kind is ArtifactKind.COMPLEX_STRUCTURE

    ligand_port = by_name["ligand_template"]
    assert ligand_port.config_field == "ligand_template_sdf"
    assert ligand_port.kind is ArtifactKind.FILE


# --------------------------------------------------------------------------- #
# Requirement 1.4 — Output ports
# --------------------------------------------------------------------------- #

def test_grand_tool_declares_topology_alongside_structure_output_ports() -> None:
    """Trajectory consumers receive the lossless companion as an explicit artifact."""
    assert len(GrandTool.output_ports) == 15


def test_grand_tool_output_port_bindings() -> None:
    """Output ports bind expected names to result keys and kinds (Req 1.4)."""
    by_name = {port.name: port for port in GrandTool.output_ports}
    assert set(by_name) == {"complex", "protein", "ligand", "output_dir", "trajectory_topology", "protein_states", "protein_links", "pocket_complex", "pocket_manifest", "raw_periodic_trajectory", "aligned_trajectory", "periodic_archive", "ghost_water_states", "resolved_ligand", "ligand_binding"}
    assert by_name["trajectory_topology"].result_path_key == "trajectory_topology"
    assert by_name["trajectory_topology"].kind is ArtifactKind.FILE

    complex_port = by_name["complex"]
    assert complex_port.result_path_key == "representative_complex"
    assert complex_port.kind is ArtifactKind.COMPLEX_STRUCTURE

    protein_port = by_name["protein"]
    assert protein_port.result_path_key == "representative_protein"
    assert protein_port.kind is ArtifactKind.PROTEIN_STRUCTURE

    ligand_port = by_name["ligand"]
    assert ligand_port.result_path_key == "representative_ligand"
    assert ligand_port.kind is ArtifactKind.FILE

    output_dir_port = by_name["output_dir"]
    assert output_dir_port.result_path_key == "output_dir"
    assert output_dir_port.kind is ArtifactKind.DIRECTORY


# --------------------------------------------------------------------------- #
# Requirement 10.1 — Package layout
# --------------------------------------------------------------------------- #

def test_grand_package_layout_exists() -> None:
    """The cadd_md/grand package provides the expected modules (Req 10.1)."""
    import cadd_md.grand as grand_pkg

    package_dir = Path(grand_pkg.__file__).parent
    for module_name in ("__init__.py", "workflow.py", "gcmc_stage.py", "selection_stage.py"):
        assert (package_dir / module_name).is_file(), f"missing {module_name}"


# --------------------------------------------------------------------------- #
# Requirement 10.5 — Config inheritance
# --------------------------------------------------------------------------- #

def test_grand_config_subclasses_base_config() -> None:
    """GrandConfig extends the core BaseConfig (Req 10.5)."""
    assert issubclass(GrandConfig, BaseConfig)

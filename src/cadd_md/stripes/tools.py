"""Pipeline bindings shared by CLI and external workers."""

from caddforge.core import ArtifactKind, InputPort, OutputPort, ToolPlugin

from .config import StripesConfig, StripesSimilarityConfig
from .workflow import StripesSimilarityWorkflow, StripesWorkflow


class StripesTool(ToolPlugin):
    """Extract CADDForge STRIPES interaction histories from a bonded MD trajectory."""

    section = "md"
    name = "stripes"
    config_cls = StripesConfig
    workflow_cls = StripesWorkflow
    input_ports = (
        InputPort("topology", ArtifactKind.FILE, "topology_path"),
        InputPort("trajectory", ArtifactKind.FILE, "trajectory_path"),
        InputPort("ligand_template", ArtifactKind.FILE, "ligand_template_sdf"),
        InputPort(
            "ligand_atom_map", ArtifactKind.FILE, "ligand_atom_map_path", required=False
        ),
    )
    output_ports = tuple(
        OutputPort(k, ArtifactKind.FILE, k) for k in StripesWorkflow.files
    )


class StripesSimilarityTool(ToolPlugin):
    """Compare STRIPES profiles and evaluate size-matched reference controls."""

    section = "md"
    name = "stripes-similarity"
    config_cls = StripesSimilarityConfig
    workflow_cls = StripesSimilarityWorkflow
    input_ports = (
        InputPort("profiles", ArtifactKind.FILE, "input_paths"),
        InputPort("references", ArtifactKind.FILE, "reference_paths", required=False),
    )
    output_ports = tuple(
        OutputPort(
            k,
            ArtifactKind.TABULAR_SCORES
            if k in {"similarities", "controls"}
            else ArtifactKind.FILE,
            k,
        )
        for k in StripesSimilarityWorkflow.files
    )

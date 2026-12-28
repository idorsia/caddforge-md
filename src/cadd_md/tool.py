"""Plugin entry point wiring for MD tools."""

from __future__ import annotations

from caddforge.core import ArtifactKind, InputCompressionPolicy, InputPort, OutputPort, SplitContract, ToolPlugin

from .center_and_align.workflow import CenterAndAlignConfig, CenterAndAlignWorkflow
from .cluster_complexes import ClusterComplexesConfig, ClusterComplexesWorkflow
from .cluster_representative.workflow import ClusterRepresentativeConfig, ClusterRepresentativeWorkflow
from .extract_frames.workflow import ExtractFramesConfig, ExtractFramesWorkflow
from .grand.workflow import GrandConfig, GrandWorkflow
from .inducia.workflow import InduciaConfig, InduciaWorkflow
from .openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow
from .fix_structure.workflow import FixStructureConfig, FixStructureWorkflow
from .pose_stability import (
    PoseAnalysisConfig, PoseAnalysisWorkflow, PoseStabilityConfig, PoseStabilityWorkflow,
)
from .plain_md.workflow import PlainMDConfig, PlainMDWorkflow
from .trajectory_analysis import TrajectoryAnalysisConfig, TrajectoryAnalysisWorkflow
from .minimize import MinimizeConfig, MinimizeWorkflow
from .ligand_parameters import LigandParametersConfig, LigandParametersWorkflow
from .gamd import GaMDConfig, GaMDWorkflow
from .gamd.analysis_workflow import GaMDAnalysisConfig, GaMDAnalysisWorkflow
from .gamd.resume import RESUME_SPEC


class GaMDTool(ToolPlugin):
    """NVT GaMD with explicit chemistry, independent replicas and reweighting."""
    section = "md"
    name = "gamd"
    config_cls = GaMDConfig
    workflow_cls = GaMDWorkflow
    resume_spec = RESUME_SPEC
    input_ports = (
        InputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "protein_pdb_path", required=False),
        InputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "complex_pdb_path", required=False),
        InputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "ligand_path", required=False),
    ) + tuple(InputPort(name, ArtifactKind.FILE, field, required=False) for name, field in (
        ("protein_states", "protein_states_path"), ("protein_links", "protein_links_path"),
        ("ligand_atom_map", "ligand_atom_map_path"), ("amber_topology", "amber_topology_path"),
        ("amber_coordinates", "amber_coordinates_path"), ("amber_mapping", "amber_mapping_path"),
        ("source_result", "source_result_path"))) + (
        InputPort("analysis_references", ArtifactKind.FILE, "analysis", required=False, runtime_selector="analysis.cvs[].reference_path"),
        InputPort("external_observations", ArtifactKind.FILE, "analysis", required=False, runtime_selector="analysis.external_tables[]"),
    )

    output_ports = (
        OutputPort("simulation_manifest", ArtifactKind.FILE, "simulation_manifest", required=False),
        OutputPort("gui_analysis_manifest", ArtifactKind.FILE, "gui_analysis_manifest", required=False),
        OutputPort("bonded_topology", ArtifactKind.FILE, "bonded_topology", required=False),
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
        OutputPort("replicas_manifest", ArtifactKind.TABULAR_SCORES, "replicas_manifest", required=False),
        OutputPort("trajectories", ArtifactKind.FILE, "replicas_manifest", path_collection_column="trajectory", required=False),
        OutputPort("topologies", ArtifactKind.FILE, "replicas_manifest", path_collection_column="topology", required=False),
        OutputPort("bias_tables", ArtifactKind.FILE, "replicas_manifest", path_collection_column="bias", required=False),
        OutputPort("analysis", ArtifactKind.FILE, "analysis", required=False),
        OutputPort("analysis_manifest", ArtifactKind.FILE, "analysis_manifest", required=False),
        OutputPort("trajectory", ArtifactKind.FILE, "trajectory", required=False),
        OutputPort("topology", ArtifactKind.FILE, "topology", required=False),
        OutputPort("trajectory_manifest", ArtifactKind.TABULAR_SCORES, "trajectory_manifest", required=False),
        OutputPort("amber_topology", ArtifactKind.FILE, "amber_topology", required=False),
    )


class GaMDAnalysisTool(ToolPlugin):
    """Independent reweighting of explicitly selected committed GaMD sources."""
    section = "md"
    name = "gamd-analysis"
    config_cls = GaMDAnalysisConfig
    workflow_cls = GaMDAnalysisWorkflow
    input_ports = (
        InputPort("source", ArtifactKind.FILE, "source_result_path"),
        InputPort("analysis_references", ArtifactKind.FILE, "analysis", required=False, runtime_selector="analysis.cvs[].reference_path"),
        InputPort("external_observations", ArtifactKind.FILE, "analysis", required=False, runtime_selector="analysis.external_tables[]"),
    )
    output_ports = (
        OutputPort("analysis", ArtifactKind.FILE, "analysis"),
        OutputPort("gui_analysis_manifest", ArtifactKind.FILE, "gui_analysis_manifest"),
        OutputPort("selected_replicas", ArtifactKind.TABULAR_SCORES, "selected_replicas"),
    )


class MinimizeTool(ToolPlugin):
    """OpenMM pose cleanup with explicit mobility and scientific diagnostics."""

    section = "md"
    name = "minimize"
    config_cls = MinimizeConfig
    workflow_cls = MinimizeWorkflow
    input_ports = (
        InputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "complex_pdb_path", required=False),
        InputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "protein_pdb_path", required=False),
        InputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "ligand_path"),
        InputPort("ligand_atom_map", ArtifactKind.FILE, "ligand_atom_map_path", required=False),
        InputPort("protein_states", ArtifactKind.FILE, "protein_states_path", required=False),
        InputPort("protein_links", ArtifactKind.FILE, "protein_links_path", required=False),
        InputPort("amber_topology", ArtifactKind.FILE, "amber_topology_path", required=False),
        InputPort("amber_coordinates", ArtifactKind.FILE, "amber_coordinates_path", required=False),
        InputPort("amber_mapping", ArtifactKind.FILE, "amber_mapping_path", required=False),
        InputPort("ligand_parameters", ArtifactKind.FILE, "ligand_parameters_path", required=False),
    )
    output_ports = (
        OutputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "minimized_complex"),
        OutputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "minimized_protein"),
        OutputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "minimized_ligand"),
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
        OutputPort("diagnostics", ArtifactKind.FILE, "diagnostics"),
        OutputPort("regions", ArtifactKind.FILE, "regions"),
        OutputPort("atom_mapping", ArtifactKind.FILE, "atom_mapping"),
        OutputPort("output_mapping", ArtifactKind.FILE, "output_mapping"),
        OutputPort("preparation_summary", ArtifactKind.FILE, "preparation_summary"),
        OutputPort("physical_system", ArtifactKind.FILE, "physical_system"),
        OutputPort("prepared_positions", ArtifactKind.FILE, "prepared_positions"),
        OutputPort("minimized_positions", ArtifactKind.FILE, "minimized_positions"),
        OutputPort("amber_topology", ArtifactKind.FILE, "amber_topology"),
        OutputPort("amber_coordinates", ArtifactKind.FILE, "amber_coordinates"),
        OutputPort("structure_manifest", ArtifactKind.FILE, "structure_manifest"),
        OutputPort("protein_states", ArtifactKind.FILE, "protein_states"),
        OutputPort("protein_links", ArtifactKind.FILE, "protein_links"),
        OutputPort("receptor_protein_states", ArtifactKind.FILE, "receptor_protein_states"),
        OutputPort("receptor_protein_links", ArtifactKind.FILE, "receptor_protein_links"),
        OutputPort("iteration_trace", ArtifactKind.FILE, "iteration_trace", required=False),
        OutputPort("output_dir", ArtifactKind.DIRECTORY, "output_dir"),
    )


class LigandParametersTool(ToolPlugin):
    """GAFF2/AM1-BCC parameters of one ligand, reusable by md/minimize for all its poses."""

    section = "md"
    name = "ligand-parameters"
    config_cls = LigandParametersConfig
    workflow_cls = LigandParametersWorkflow
    input_ports = (InputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "ligand_path"),)
    output_ports = (
        OutputPort("ligand_parameters", ArtifactKind.FILE, "ligand_parameters",
                   description="ligand_parameters.json for md/minimize ligand_parameters_path."),
        OutputPort("mol2", ArtifactKind.FILE, "mol2"),
        OutputPort("frcmod", ArtifactKind.FILE, "frcmod"),
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
    )


class OpenBPMDTool(ToolPlugin):
    """Plugin entry class for OpenBPMD workflows."""

    section = "md"
    name = "openbpmd"
    config_cls = OpenBPMDConfig
    workflow_cls = OpenBPMDWorkflow
    input_ports = (
        InputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "complex_pdb_path", required=False),
        InputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "protein_pdb_path", required=False),
        InputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "ligand_path", required=False),
        InputPort("script", ArtifactKind.FILE, "openbpmd_script_path", required=False),
        InputPort("protein_states", ArtifactKind.FILE, "protein_states_path", required=False),
        InputPort("protein_links", ArtifactKind.FILE, "protein_links_path", required=False),
        InputPort("structure_manifest", ArtifactKind.FILE, "structure_manifest_path", required=False),
    )
    output_ports = (
        OutputPort("results_json", ArtifactKind.FILE, "results_json"),
        OutputPort("simulation_output_dir", ArtifactKind.DIRECTORY, "simulation_output_dir", required=False),
        OutputPort("analysis_dir", ArtifactKind.DIRECTORY, "analysis_dir", required=False),
        OutputPort("stdout_log", ArtifactKind.FILE, "stdout_log"),
        OutputPort("stderr_log", ArtifactKind.FILE, "stderr_log"),
        OutputPort("progress_snapshot", ArtifactKind.FILE, "progress_snapshot", required=False),
        OutputPort("structure_validation", ArtifactKind.DIRECTORY, "structure_validation", required=False),
        OutputPort("preparation_dir", ArtifactKind.DIRECTORY, "preparation_dir"),
        OutputPort("runtime_summary", ArtifactKind.FILE, "runtime_summary", required=False),
        OutputPort("preparation_summary", ArtifactKind.FILE, "preparation_summary", required=False),
    )


class PlainMDTool(ToolPlugin):
    """Plugin entry class for plain OpenMM MD workflows."""

    section = "md"
    name = "plain-md"
    config_cls = PlainMDConfig
    workflow_cls = PlainMDWorkflow
    input_ports = (
        InputPort("system", ArtifactKind.COMPLEX_STRUCTURE, "system_pdb_path"),
        InputPort(
            "molecules",
            ArtifactKind.MOLECULE_COLLECTION,
            "molecule_sdf_paths",
            required=False,
        ),
        InputPort("protein_states", ArtifactKind.FILE, "protein_states_path", required=False),
        InputPort("protein_links", ArtifactKind.FILE, "protein_links_path", required=False),
        InputPort("checkpoint", ArtifactKind.FILE, "checkpoint_path", required=False),
        InputPort(
            "original_trajectory",
            ArtifactKind.FILE,
            "original_trajectory_path",
            required=False,
        ),
    )
    output_ports = (
        OutputPort("trajectory", ArtifactKind.FILE, "trajectory", required=False),
        OutputPort(
            "prepared_structure",
            ArtifactKind.FILE,
            "prepared_structure",
            required=False,
        ),
        OutputPort(
            "minimized_structure",
            ArtifactKind.FILE,
            "minimized_structure",
            required=False,
        ),
        OutputPort("checkpoint", ArtifactKind.FILE, "checkpoint", required=False),
        OutputPort("output_dir", ArtifactKind.DIRECTORY, "output_dir", required=False),
        OutputPort("topology", ArtifactKind.FILE, "topology", required=False),
        OutputPort("state_data", ArtifactKind.FILE, "state_data", required=False),
        OutputPort("simulation_manifest", ArtifactKind.FILE, "simulation_manifest"),
        OutputPort(
            "replicas_manifest", ArtifactKind.FILE, "replicas_manifest", required=False
        ),
    )


class TrajectoryAnalysisTool(ToolPlugin):
    """Reusable streaming trajectory analysis and bounded playback artifacts."""

    section = "md"
    name = "trajectory-analysis"
    config_cls = TrajectoryAnalysisConfig
    workflow_cls = TrajectoryAnalysisWorkflow
    input_ports = (
        InputPort(
            "sources",
            ArtifactKind.FILE,
            "sources",
            runtime_selector="sources[].trajectory_path",
        ),
        InputPort(
            "topologies",
            ArtifactKind.FILE,
            "sources",
            runtime_selector="sources[].topology_path",
        ),
        InputPort(
            "state_data",
            ArtifactKind.FILE,
            "sources",
            required=False,
            runtime_selector="sources[].state_data_path",
        ),
        InputPort("reference", ArtifactKind.FILE, "reference_path", required=False),
    )
    output_ports = (
        OutputPort("analysis_manifest", ArtifactKind.FILE, "analysis_manifest"),
        OutputPort("analysis_dir", ArtifactKind.DIRECTORY, "analysis_dir"),
    )


class FixStructureTool(ToolPlugin):
    """Plugin entry class for Fix Structure workflows."""

    section = "md"
    name = "fix-structure"
    config_cls = FixStructureConfig
    workflow_cls = FixStructureWorkflow
    @staticmethod
    def input_fingerprint(config):
        from .forcefield_assets import input_fingerprint
        return input_fingerprint(config)
    input_ports = (
        InputPort("structure", ArtifactKind.FILE, "input_pdb"),
    )
    output_ports = (
        OutputPort("repaired_structure", ArtifactKind.FILE, "output_pdb"),
        OutputPort("protein_states", ArtifactKind.FILE, "protein_states", required=False),
        OutputPort("protein_links", ArtifactKind.FILE, "protein_links", required=False),
        OutputPort("normalization", ArtifactKind.FILE, "normalization"),
        OutputPort("atom_aliases", ArtifactKind.FILE, "atom_aliases"),
        OutputPort("output_dir", ArtifactKind.DIRECTORY, "output_dir"),
    )


class CenterAndAlignTool(ToolPlugin):
    """Plugin entry class for trajectory centering/alignment workflows."""

    section = "md"
    name = "center-and-align"
    config_cls = CenterAndAlignConfig
    workflow_cls = CenterAndAlignWorkflow
    input_ports = (
        InputPort("topology", ArtifactKind.FILE, "topology_path"),
        InputPort("trajectory", ArtifactKind.FILE, "trajectory_path"),
    )


class ExtractFramesTool(ToolPlugin):
    """Plugin entry class for trajectory frame extraction workflows."""

    section = "md"
    name = "extract-frames"
    config_cls = ExtractFramesConfig
    workflow_cls = ExtractFramesWorkflow
    input_ports = (
        InputPort("topology", ArtifactKind.FILE, "topology_path"),
        InputPort("trajectory", ArtifactKind.FILE, "trajectory_path"),
        InputPort("ligand_template", ArtifactKind.FILE, "ligand_template_sdf", required=False),
    )
    output_ports = (
        OutputPort("trajectory", ArtifactKind.FILE, "output_trajectory"),
        OutputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "output_structure"),
        OutputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "protein_structure"),
        OutputPort("ligand", ArtifactKind.FILE, "ligand_sdf"),
        OutputPort("manifest", ArtifactKind.FILE, "manifest"),
    )


class ClusterRepresentativeTool(ToolPlugin):
    """Plugin entry class for representative-frame clustering workflows."""

    section = "md"
    name = "cluster-representative"
    config_cls = ClusterRepresentativeConfig
    workflow_cls = ClusterRepresentativeWorkflow
    input_ports = (
        InputPort("topology", ArtifactKind.FILE, "topology_path"),
        InputPort("trajectory", ArtifactKind.FILE, "trajectory_path"),
        InputPort("ligand_template", ArtifactKind.FILE, "ligand_template_sdf", required=False),
    )
    output_ports = (
        OutputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "complex_structure"),
        OutputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "protein_structure", required=False),
        OutputPort("ligand", ArtifactKind.FILE, "ligand_sdf", required=False),
        OutputPort("clustering_summary", ArtifactKind.FILE, "clustering_summary"),
        OutputPort("representatives", ArtifactKind.TABULAR_SCORES, "representatives_csv"),
        OutputPort("complexes", ArtifactKind.COMPLEX_STRUCTURE, "representatives_csv",
                   path_collection_column="complex_structure"),
        OutputPort("proteins", ArtifactKind.PROTEIN_STRUCTURE, "representatives_csv",
                   path_collection_column="protein_structure", required=False),
        OutputPort("ligands", ArtifactKind.POSE_COLLECTION, "representatives_csv",
                   path_collection_column="ligand_sdf", required=False),
    )


class ClusterComplexesTool(ToolPlugin):
    """Joint receptor-ligand clustering of pose manifests from any producer."""

    section = "md"
    name = "cluster-complexes"
    config_cls = ClusterComplexesConfig
    workflow_cls = ClusterComplexesWorkflow
    input_ports = (
        InputPort(
            "pose_manifest",
            ArtifactKind.POSE_MANIFEST,
            "pose_manifest_paths",
            description="Pose manifest(s) with pose_file, source_record_index and receptor_file.",
            # Relative paths resolve against the manifest's own directory, so the
            # manifest must be read in place (gzip is handled by the tool).
            compression=InputCompressionPolicy.NATIVE,
        ),
    )
    output_ports = (
        OutputPort("representatives", ArtifactKind.POSE_MANIFEST, "representatives_manifest"),
        OutputPort("membership", ArtifactKind.TABULAR_SCORES, "membership"),
        OutputPort("clusters", ArtifactKind.TABULAR_SCORES, "clusters"),
        OutputPort("pockets", ArtifactKind.FILE, "pockets"),
        OutputPort("pairwise_metrics", ArtifactKind.FILE, "pairwise_metrics", required=False),
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
        OutputPort("complexes", ArtifactKind.COMPLEX_STRUCTURE, "representatives_manifest",
                   path_collection_column="complex_file", required=False),
        OutputPort("proteins", ArtifactKind.PROTEIN_STRUCTURE, "representatives_manifest",
                   path_collection_column="receptor_file"),
        OutputPort("ligands", ArtifactKind.POSE_COLLECTION, "representatives_manifest",
                   path_collection_column="pose_file"),
        OutputPort("output_dir", ArtifactKind.DIRECTORY, "output_dir"),
    )


class GrandTool(ToolPlugin):
    """Plugin entry class for the grand GCMC water-sampling and representative-selection workflow."""

    section = "md"
    name = "grand"
    config_cls = GrandConfig
    workflow_cls = GrandWorkflow
    input_ports = (
        InputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "complex_pdb_path"),
        InputPort("ligand_template", ArtifactKind.FILE, "ligand_template_sdf"),
        InputPort("ligand_atom_map", ArtifactKind.FILE, "ligand_atom_map_path", required=False),
        InputPort("protein_states", ArtifactKind.FILE, "protein_states_path", required=False),
        InputPort("protein_links", ArtifactKind.FILE, "protein_links_path", required=False),
    )
    output_ports = (
        OutputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "representative_complex", required=False),
        OutputPort("pocket_complex", ArtifactKind.COMPLEX_STRUCTURE, "representative_pocket_complex"),
        OutputPort("pocket_manifest", ArtifactKind.FILE, "pocket_manifest"),
        OutputPort("raw_periodic_trajectory", ArtifactKind.FILE, "raw_periodic_trajectory"),
        OutputPort("aligned_trajectory", ArtifactKind.FILE, "aligned_trajectory", required=False),
        OutputPort("periodic_archive", ArtifactKind.FILE, "periodic_archive"),
        OutputPort("ghost_water_states", ArtifactKind.FILE, "ghost_water_states"),
        OutputPort("resolved_ligand", ArtifactKind.FILE, "resolved_ligand", required=False),
        OutputPort("ligand_binding", ArtifactKind.FILE, "ligand_binding", required=False),
        OutputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "representative_protein"),
        OutputPort("ligand", ArtifactKind.FILE, "representative_ligand"),
        OutputPort("trajectory_topology", ArtifactKind.FILE, "trajectory_topology"),
        OutputPort("protein_states", ArtifactKind.FILE, "protein_states"),
        OutputPort("protein_links", ArtifactKind.FILE, "protein_links"),
        OutputPort("output_dir", ArtifactKind.DIRECTORY, "output_dir"),
    )


class InduciaTool(ToolPlugin):
    """Plugin contract for the Inducia composite workflow."""

    section = "md"
    name = "inducia"
    config_cls = InduciaConfig
    workflow_cls = InduciaWorkflow
    input_ports = (
        InputPort("receptor", ArtifactKind.PROTEIN_STRUCTURE, "receptor_pdb_path"),
        InputPort(
            "query_ligand",
            ArtifactKind.MOLECULE_COLLECTION,
            "query_ligand_sdf_path",
        ),
        InputPort(
            "template_ligand",
            ArtifactKind.FILE,
            "template_ligand_sdf_path",
            required=False,
        ),
        InputPort(
            "autobox_ligand",
            ArtifactKind.FILE,
            "autobox_ligand_path",
            required=False,
        ),
    )
    output_ports = (
        OutputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "best_complex"),
        OutputPort("pocket_complex", ArtifactKind.COMPLEX_STRUCTURE, "best_pocket_complex"),
        OutputPort("pocket_manifest", ArtifactKind.FILE, "best_pocket_manifest"),
        OutputPort("protein", ArtifactKind.PROTEIN_STRUCTURE, "best_protein"),
        OutputPort("ligand", ArtifactKind.FILE, "best_ligand"),
        OutputPort("ranking_table", ArtifactKind.TABULAR_SCORES, "ranking_table"),
        OutputPort("template_failures", ArtifactKind.FILE, "template_failures", required=False),
        OutputPort("gnina_failures", ArtifactKind.FILE, "gnina_failures", required=False),
        OutputPort("downstream_failures", ArtifactKind.FILE, "downstream_failures", required=False),
        OutputPort("pose_manifest", ArtifactKind.POSE_MANIFEST, "pose_manifest"),
        OutputPort(
            "complexes",
            ArtifactKind.COMPLEX_STRUCTURE,
            "pose_manifest",
            path_collection_column="final_complex",
        ),
        OutputPort(
            "proteins",
            ArtifactKind.PROTEIN_STRUCTURE,
            "pose_manifest",
            path_collection_column="final_protein",
        ),
        OutputPort(
            "ligands",
            ArtifactKind.POSE_COLLECTION,
            "pose_manifest",
            path_collection_column="final_ligand",
        ),
        OutputPort("output_dir", ArtifactKind.DIRECTORY, "output_dir"),
    )
    split_contracts = (
        SplitContract(
            input_field="query_ligand_sdf_path",
            kind=ArtifactKind.MOLECULE_COLLECTION,
            strategy="sdf",
            merge_outputs={
                "ranking_table": "csv",
                "pose_manifest": "manifest",
                "best_ligand": "sdf",
            },
        ),
    )


class PoseAnalysisTool(TrajectoryAnalysisTool):
    """Filter docked poses using unbiased plain-MD trajectories."""

    name = "pose-stability-analysis"
    config_cls = PoseAnalysisConfig
    workflow_cls = PoseAnalysisWorkflow
    output_ports = (
        *TrajectoryAnalysisTool.output_ports,
        OutputPort("pose_summary", ArtifactKind.FILE, "pose_summary"),
        OutputPort("pose_table", ArtifactKind.FILE, "pose_table"),
    )


class PoseStabilityTool(ToolPlugin):
    """Run explicit-solvent OpenMM dynamics and score a docked complex."""

    section = "md"
    name = "pose-stability"
    config_cls = PoseStabilityConfig
    workflow_cls = PoseStabilityWorkflow
    input_ports = (
        InputPort("complex", ArtifactKind.COMPLEX_STRUCTURE, "complex_pdb_path"),
        InputPort("ligand", ArtifactKind.MOLECULE_COLLECTION, "ligand_path"),
        InputPort(
            "ligand_atom_map", ArtifactKind.FILE, "ligand_atom_map_path", required=False
        ),
        InputPort(
            "protein_states", ArtifactKind.FILE, "protein_states_path", required=False
        ),
        InputPort(
            "protein_links", ArtifactKind.FILE, "protein_links_path", required=False
        ),
    )
    output_ports = (
        *PoseAnalysisTool.output_ports,
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
        OutputPort("simulation_manifest", ArtifactKind.FILE, "simulation_manifest"),
        OutputPort("windows", ArtifactKind.FILE, "windows"),
        OutputPort(
            "retained_complex",
            ArtifactKind.COMPLEX_STRUCTURE,
            "retained_complex",
            required=False,
        ),
        OutputPort(
            "retained_ligand",
            ArtifactKind.MOLECULE_COLLECTION,
            "retained_ligand",
            required=False,
        ),
        OutputPort("trajectory", ArtifactKind.FILE, "trajectory", required=False),
        OutputPort("topology", ArtifactKind.FILE, "topology", required=False),
        OutputPort("equilibration", ArtifactKind.FILE, "equilibration", required=False),
    )


from importlib import import_module
from importlib.util import find_spec

if find_spec("caddforge.host") is not None and hasattr(import_module("caddforge.host.catalog"), "host_outputs"):
    from .portable import configure

    configure(FixStructureTool, CenterAndAlignTool)
    from .method_profiles import configure_methods

    configure_methods(MinimizeTool, ExtractFramesTool, ClusterRepresentativeTool, GrandTool, InduciaTool)

    from .requirements import describe_only

    describe_only(
        ClusterComplexesTool,
        LigandParametersTool,
        GaMDTool,
        GaMDAnalysisTool,
        OpenBPMDTool,
        PlainMDTool,
        TrajectoryAnalysisTool,
        PoseAnalysisTool,
        PoseStabilityTool,
    )

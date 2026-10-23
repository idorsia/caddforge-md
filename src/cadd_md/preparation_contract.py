"""MD-specific applicability and exact chemistry handoff for optional preparation."""

from __future__ import annotations

from caddforge.gui import GuiPreparationSpec


def compatibility(config: dict) -> list[str]:
    blockers = []
    for key in (
        "checkpoint_path",
        "original_trajectory_path",
        "resume",
        "amber_topology_path",
        "amber_coordinates_path",
        "amber_mapping_path",
        "ligand_atom_map_path",
        "structure_manifest_path",
        "protein_states_path",
        "protein_links_path",
    ):
        if config.get(key):
            blockers.append(
                f"{key} is tied to the original structure. Prepare independently and regenerate matching inputs before using it."
            )
    if config.get("mode", "simulate") != "simulate":
        blockers.append("Preparation applies to fresh simulations")
    if config.get("hydrogen_policy", "preserve") != "preserve":
        blockers.append(
            "Select hydrogen_policy=preserve to retain repaired protein chemistry"
        )
    if config.get("openbpmd_script_path"):
        blockers.append("A custom OpenBPMD script has no verified preparation handoff")
    return blockers


def plain_defaults(config: dict) -> dict:
    from types import SimpleNamespace

    from .plain_md.workflow import effective_forcefields

    return {
        "forcefields": effective_forcefields(
            SimpleNamespace(forcefields=config.get("forcefields", []))
        ),
        "ph": config.get("ph", 7.4),
    }


def preparation_specs(tool: str) -> tuple[GuiPreparationSpec, ...]:
    targets = ("system",) if tool == "plain-md" else ("protein", "complex")
    return tuple(
        GuiPreparationSpec(
            id=f"repair-{target}",
            title="Structure preparation",
            tool_id="md/fix-structure",
            target_input=target,
            output_bindings={
                "repaired_structure": target,
                "protein_states": "protein_states",
                "protein_links": "protein_links",
            },
            compatibility=compatibility,
            defaults=plain_defaults if tool == "plain-md" else None,
        )
        for target in targets
    )

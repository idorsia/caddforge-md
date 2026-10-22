"""GUI extension manifest for MD tools."""

from __future__ import annotations

import importlib.resources as resources
from importlib import metadata
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter

from caddforge.core.job import Job
from caddforge.core.result import Result
from caddforge.gui import (
    GuiNavItem,
    GuiRemoteModule,
    GuiToolSpec,
    GuiFieldGroup,
    GuiResultView,
)

from .gui_api.openbpmd_api import router as openbpmd_router

router = APIRouter()
router.include_router(openbpmd_router)


def openbpmd_analysis(job: Job, result: Result | None) -> dict:
    """Expose the workflow's committed analysis plots without recomputing science."""
    paths = result.paths if result else {}
    directory = paths.get("analysis_dir")
    images = []
    if directory:
        for name, label in (
            ("CompScore", "Composite score"),
            ("PoseScore", "Pose score"),
            ("ContactScore", "Contact score"),
        ):
            path = Path(directory) / f"multi_rep_{name}.png"
            if path.is_file():
                images.append({"path": str(path), "label": label})
    return {"kind": "metrics", "images": images}


class MDGuiExtension:
    """GUI extension manifest for MD tools."""

    tools = (
        GuiToolSpec(
            "md/openbpmd",
            "OpenBPMD",
            "Evaluate binding-pose stability with metadynamics and replicate analysis.",
            "Molecular dynamics",
            "activity",
            groups=(
                GuiFieldGroup(
                    "Structures",
                    ("complex_pdb_path", "protein_pdb_path", "ligand_path"),
                    step="inputs",
                ),
                GuiFieldGroup(
                    "Additional inputs",
                    (
                        "openbpmd_script_path",
                        "protein_states_path",
                        "protein_links_path",
                        "structure_manifest_path",
                    ),
                    step="inputs",
                    advanced=True,
                ),
                GuiFieldGroup(
                    "Pose stability",
                    (
                        "nreps",
                        "hill_height",
                        "deposit_interval_ps",
                        "ligand_net_charge",
                    ),
                ),
            ),
            results=(GuiResultView("metrics"), GuiResultView("images")),
            analysis_adapter=openbpmd_analysis,
        ),
    )
    plugin_id = "md"
    display_name = "MD"
    api_version = "v1"
    ui_compat_version = "1"
    nav_items = [
        GuiNavItem(
            path="/md",
            label="MD",
            module="default",
            export="default",
            order=35,
        )
    ]
    remote_modules = [GuiRemoteModule(module="default", export="default")]
    router = router
    frontend_dir = str(resources.files("cadd_md").joinpath("gui_static"))
    remote_entry = "md.js"

    def __init__(self) -> None:
        try:
            version = metadata.version("caddforge-md")
        except metadata.PackageNotFoundError:
            version = "dev"
        static_dir = Path(self.frontend_dir)
        entry_path = static_dir / "md.js"
        cache_buster = "0"
        try:
            cache_buster = str(entry_path.stat().st_mtime_ns)
        except OSError:
            pass
        version_q = quote(version, safe="")
        self.remote_entry = f"md.js?v={version_q}&cb={cache_buster}"

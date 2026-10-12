"""GUI extension manifest for MD tools."""

from __future__ import annotations

import importlib.resources as resources
from importlib import metadata
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter

from caddforge.gui import GuiNavItem, GuiRemoteModule

from .gui_api.openbpmd_api import router as openbpmd_router

router = APIRouter()
router.include_router(openbpmd_router)


class MDGuiExtension:
    """GUI extension manifest for MD tools."""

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

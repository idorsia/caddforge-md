"""Runtime version evidence is independent of the optional toolbox bundle."""

from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from cadd_md import provenance


@pytest.mark.parametrize("bundle_version", [None, "1.0.0"])
def test_runtime_and_bundle_versions_are_distinct(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bundle_version: str | None
) -> None:
    versions = {"caddforge-core": "0.21.0", "caddforge-md": "0.12.0"}
    if bundle_version is not None:
        versions["caddforge"] = bundle_version

    def installed_version(name: str) -> str:
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(provenance, "version", installed_version)
    monkeypatch.setattr(provenance.sys, "prefix", str(tmp_path))
    report = provenance.software_provenance()
    assert report["schema_version"] == 1
    assert report["packages"]["caddforge-core"] == "0.21.0"
    assert report["packages"]["caddforge"] == bundle_version

"""MD execution requirements. Describe the selected target independently of GUI setup."""

from __future__ import annotations

from caddforge.host import HostSpec, Requirement, Requirements


def package(
    name: str,
    versions: str = "",
    *,
    extra: str | None = None,
    remedy: str | None = None,
) -> Requirement:
    """Expose Python distribution constraints separately from engine checks."""
    return Requirement(
        kind="package",
        name=name,
        versions=versions,
        extra=extra,
        remedy=remedy or f"Install {name}{versions} in the target environment",
    )


def amber(profile: str, *, conditional: bool = False) -> tuple[Requirement, ...]:
    """Probe only Amber components used by this preparation route."""
    automatic = ("pdb4amber", "tleap") if profile != "gaff" else ()
    conditions = (
        {"required": False, "required_without_input": "amber_topology"}
        if conditional
        else {}
    )
    if conditional and "required_without_input" not in Requirement.model_fields:
        # Earlier Hosts cannot enforce a conditional route, so require the full profile.
        conditions = {}
    return tuple(
        Requirement(
            kind="executable",
            name=name,
            arguments=("-h",),
            remedy=f"Install AmberTools with {name} on PATH for automatic preparation",
            **conditions,
        )
        for name in ("antechamber", *automatic)
    ) + (
        Requirement(
            kind="executable",
            name="caddforge-md-check",
            arguments=(profile,),
            timeout_seconds=15,
            remedy="Activate the MD environment with parmchk2, sqm and Amber data for "
            + {
                "openbpmd": "ff14SB/TIP3P/GAFF2 and frcmod.ions234lm_126_tip3p",
                "automatic": "ff14SB/TIP3P/GAFF2",
                "gamd": "ff19SB/OPC/GAFF2",
                "gaff": "GAFF2",
            }[profile],
            **conditions,
        ),
    )


def requirements(name: str) -> Requirements:
    """Return planning, local and allocated requirements without probing the login node."""
    extra = {
        "fix-structure": "fix-structure",
        "minimize": "minimize",
        "gamd": "gamd",
    }.get(name)
    engine = package(
        "openmm",
        ">=8.2,<9",
        extra=extra,
        remedy="Install OpenMM 8.2 or newer in the 8.x series with its force-field XML files",
    )
    traj = package("mdtraj", ">=1.10.3")
    analysis = package("MDAnalysis", ">=2.9")
    chemistry = package("rdkit", ">=2022.9.5")
    amber_io = package("parmed", ">=4.3")
    math = (package("numpy", ">=1.26"), package("scipy", ">=1.11"))
    openff = (
        package("openff-toolkit"),
        package("openmmforcefields"),
        package("openff-units"),
    )
    clustering = package("scikit-learn", ">=1.1.0")
    planning = ()
    if name == "fix-structure":
        planning = local = (engine,)
    elif name == "cluster-complexes":
        local = (chemistry, package("gemmi", "==0.7.5"), *math)
    elif name == "ligand-parameters":
        local = (chemistry, *math, *amber("gaff"))
    elif name == "center-and-align":
        planning = local = (analysis,)
    elif name in ("extract-frames", "cluster-representative"):
        planning = (analysis,)
        local = (analysis, traj, chemistry)
        if name == "cluster-representative":
            local += (clustering,)
    elif name in ("gamd", "minimize"):
        planning = (chemistry,)
        local = (
            engine,
            amber_io,
            chemistry,
            *math,
            *amber("gamd" if name == "gamd" else "automatic", conditional=True),
        )
        if name == "gamd":
            local += (traj, package("matplotlib"))
    elif name in ("gamd-analysis", "trajectory-analysis", "pose-stability-analysis"):
        local = (traj, package("matplotlib"), *math)
    elif name == "pose-stability":
        local = (
            engine,
            *openff,
            package("openff-interchange"),
            package("openforcefields"),  # Python distribution of openff-forcefields
            package("openff-nagl"),
            package("openff-nagl-models"),
            chemistry,
            traj,
            package("matplotlib"),
            *math,
        )
    elif name == "plain-md":
        local = (engine, *openff, traj)
    elif name in ("grand", "openbpmd", "inducia"):
        planning = (chemistry,)
        local = (engine, chemistry, traj, amber_io)
        if name != "openbpmd":
            local += (*openff, package("openmmtools"), package("grand"), clustering)
        if name == "grand":
            local += amber("gaff")
        else:
            local += (
                analysis,
                package("pandas"),
                *amber("openbpmd"),
                Requirement(
                    kind="executable",
                    name="caddforge-md-check",
                    arguments=("cuda",),
                    timeout_seconds=30,
                    remedy="Select a CUDA-capable OpenMM worker for bundled OpenBPMD",
                    administrator=True,
                ),
            )
        if name == "inducia":
            local += (
                package("caddforge-docking", ">=0.8.0"),
                package("caddforge-descriptors", ">=0.12.0"),
                package("pyocl-idor", ">=0.8.3"),
                Requirement(
                    kind="executable", name="gnina", remedy="Install GNINA on PATH"
                ),
                Requirement(
                    kind="executable",
                    name="java",
                    arguments=("-version",),
                    versions=">=21",
                    version_pattern=r'(?:openjdk|java) version "([0-9.]+)',
                    remedy="For template alignment configure Java 21 or newer on PATH and in JAVA_HOME",
                ),
            )
    else:
        raise ValueError(f"No MD profile for {name}")
    return Requirements(planning=planning, local=local, allocated=local)


def describe_only(*tools: type) -> None:
    """Readiness alone does not enable portable setup, execution or results."""
    for tool in tools:
        tool.host_spec = HostSpec(requirements=requirements(tool.name))

"""Verify GRAND documentation presence, structure, and required topics."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


def _find_repo_root() -> Path:
    """Locate the repository root that holds ``caddforge-md`` and ``caddforge-docs``.

    Walks upward from this test file until a directory is found that contains
    both the ``caddforge-md`` and ``caddforge-docs`` sibling directories.

    Returns:
        The repository-root :class:`~pathlib.Path`.
    """
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "caddforge-md").is_dir() and (
            candidate / "caddforge-docs"
        ).is_dir():
            return candidate
    # Fallback: the caddforge-md package root is two levels up from tests/.
    return here.parents[2]


def _readme_path() -> Path:
    """Return the path to the ``caddforge-md`` README, robustly located."""
    # The README lives directly inside the caddforge-md package directory, which
    # is the parent of this tests/ directory.
    direct = Path(__file__).resolve().parents[1] / "README.md"
    if direct.is_file():
        return direct
    return _find_repo_root() / "caddforge-md" / "README.md"


def _docs_path() -> Path:
    """Return the path to the ``caddforge-docs`` MD plugins documentation page."""
    return _find_repo_root() / "caddforge-docs" / "docs" / "plugins" / "md.md"


def _extract_section(text: str, heading_pattern: str, heading_level: int) -> str:
    """Extract a Markdown section from ``heading_pattern`` to the next same-level heading.

    Args:
        text: The full Markdown document text.
        heading_pattern: A regex matching the *rest* of the heading line after
            the ``#`` markers and the single space (for example
            ``r"Tool: `grand`"``).
        heading_level: The number of leading ``#`` characters of the heading.

    Returns:
        The section text, starting at the matched heading line and ending just
        before the next heading of the same level (or end of document).
    """
    marker = "#" * heading_level
    start_re = re.compile(
        rf"^{re.escape(marker)} {heading_pattern}\s*$", re.MULTILINE
    )
    start_match = start_re.search(text)
    assert start_match is not None, (
        f"Could not find a level-{heading_level} heading matching "
        f"{heading_pattern!r} in the document."
    )
    section_start = start_match.start()

    # Find the next heading of the same level after the section start.
    next_re = re.compile(rf"^{re.escape(marker)} ", re.MULTILINE)
    next_match = next_re.search(text, start_match.end())
    section_end = next_match.start() if next_match else len(text)
    return text[section_start:section_end]


@pytest.fixture(scope="module")
def readme_text() -> str:
    """The full README text."""
    path = _readme_path()
    assert path.is_file(), f"README not found at {path}"
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def docs_text() -> str:
    """The full docs-page text."""
    path = _docs_path()
    assert path.is_file(), f"Docs page not found at {path}"
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def readme_grand_section(readme_text: str) -> str:
    """The README ``grand`` tool section (level-2 heading to next level-2 heading)."""
    return _extract_section(readme_text, r"Tool: `grand`", heading_level=2)


@pytest.fixture(scope="module")
def docs_grand_section(docs_text: str) -> str:
    """The docs ``grand`` section (level-2 heading to next level-2 heading)."""
    return _extract_section(docs_text, r"`grand`", heading_level=2)


# --- Requirement 12.2: implemented-tools list links to the grand section -----


def test_implemented_tools_list_links_to_grand_section(readme_text: str) -> None:
    """The implemented-tools list contains a link to the grand section.

    **Validates: Requirements 12.2**
    """
    # The README implemented-tools list uses anchor links of the form
    # ``[`grand`](#tool-grand)``.
    assert re.search(
        r"\[`grand`\]\(#tool-grand\)", readme_text
    ), "Implemented-tools list is missing a link to the grand tool section."


# --- Requirement 12.1: README grand section required subsections -------------


# Maps a human-readable subsection description to a regex that matches its
# level-3 heading line within the grand section.
_REQUIRED_README_SUBSECTIONS: dict[str, str] = {
    "description of what the tool does": r"^### What it does\s*$",
    "external dependencies": r"^### External dependencies\s*$",
    "CLI usage": r"^### CLI usage\s*$",
    "Python API usage": r"^### Python API usage\s*$",
    "example configuration": r"^### Example config\s*$",
    "tool-specific configuration options": r"^### Tool-specific config options\s*$",
    "outputs": r"^### Outputs\s*$",
}


@pytest.mark.parametrize(
    ("label", "pattern"),
    list(_REQUIRED_README_SUBSECTIONS.items()),
    ids=list(_REQUIRED_README_SUBSECTIONS),
)
def test_readme_grand_section_has_required_subsection(
    readme_grand_section: str, label: str, pattern: str
) -> None:
    """Each required README subsection is present in the grand section.

    **Validates: Requirements 12.1**
    """
    assert re.search(pattern, readme_grand_section, re.MULTILINE), (
        f"README grand section is missing the {label!r} subsection "
        f"(expected a heading matching {pattern!r})."
    )


def test_readme_grand_section_is_non_trivial(readme_grand_section: str) -> None:
    """Guard: the extracted README grand section is real and substantive."""
    assert readme_grand_section.startswith("## Tool: `grand`")
    # Guard against accidentally capturing the whole file: the section must not
    # contain another level-2 heading.
    body = readme_grand_section[len("## Tool: `grand`") :]
    assert not re.search(r"^## ", body, re.MULTILINE), (
        "README grand section extraction leaked into a following section."
    )
    assert len(readme_grand_section) > 500


# --- Requirement 12.3: docs page describes the grand tool --------------------


def test_docs_grand_section_is_non_trivial(docs_grand_section: str) -> None:
    """Guard: the extracted docs grand section is real and substantive.

    **Validates: Requirements 12.3**
    """
    assert docs_grand_section.startswith("## `grand`")
    body = docs_grand_section[len("## `grand`") :]
    assert not re.search(r"^## ", body, re.MULTILINE), (
        "Docs grand section extraction leaked into a following section."
    )
    assert len(docs_grand_section) > 500


@pytest.mark.parametrize(
    ("label", "needle"),
    [
        ("GCMC sampling stage", "gcmc sampling stage"),
        ("representative-selection stage", "representative-selection stage"),
        ("configuration options", "configuration options"),
        ("Slurm scratch execution", "slurm scratch execution"),
        ("log syncing", "log syncing"),
        ("outputs", "outputs"),
    ],
)
def test_docs_grand_section_covers_topic(
    docs_grand_section: str, label: str, needle: str
) -> None:
    """The docs grand section covers each required topic.

    **Validates: Requirements 12.3**
    """
    assert needle in docs_grand_section.lower(), (
        f"Docs grand section does not appear to cover {label!r}."
    )

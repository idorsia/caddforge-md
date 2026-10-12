"""Independent format and protein-state failures cannot mask a successful repair."""

import json

import pytest

from test_openbpmd_structure_validation import generated_workflow


@pytest.mark.parametrize(
    "duplicate,state_conflict", [(True, False), (False, True), (True, True)]
)
def test_original_preparation_failures_are_independent(
    tmp_path, monkeypatch, duplicate, state_conflict
):
    workflow = generated_workflow(tmp_path)
    source = workflow.config.complex_pdb_path
    original = source.read_text()
    chemical = original.replace("ASH", "ASP") if state_conflict else original
    lines = chemical.splitlines(keepends=True)
    if duplicate:
        first = next(line for line in lines if line.startswith(("ATOM", "HETATM")))
        lines.insert(lines.index(first), first)
    source.write_text("".join(lines))
    commands = []
    monkeypatch.setattr(workflow, "_run_command", lambda *a, **k: commands.append(a))
    expected = "Duplicate atom" if duplicate else "Protein state mismatch"
    with pytest.raises(ValueError, match=expected):
        workflow._preprocess_system(
            tmp_path / "prep", tmp_path, tmp_path / "stdout", tmp_path / "stderr"
        )
    assert commands == []
    summary = json.loads((tmp_path / "prep/preparation_summary.json").read_text())
    assert summary["status"] == "failed"
    if duplicate and state_conflict:
        source.write_text(chemical)
        with pytest.raises(ValueError, match="Protein state mismatch"):
            workflow._preprocess_system(
                tmp_path / "format_fixed",
                tmp_path,
                tmp_path / "stdout",
                tmp_path / "stderr",
            )
        assert commands == []

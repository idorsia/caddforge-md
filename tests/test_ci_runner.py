"""Regression coverage for installed-wheel test isolation and pytest markers."""

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys


def test_runner_preserves_markers_without_checkout_pythonpath(tmp_path: Path) -> None:
    project = tmp_path / "fixture-project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve().parents[1] / "scripts/run_ci_tests.py", scripts)
    (project / "pyproject.toml").write_text(
        '[project]\nname = "fixture-project"\n'
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n'
        'markers = ["external: external fixture", "slow: slow fixture"]\n',
        encoding="utf-8",
    )
    (scripts / "ci_tests.json").write_text(
        json.dumps({"tests": ["tests"], "options": ["--strict-markers"]}),
        encoding="utf-8",
    )
    source = project / "src"
    source.mkdir()
    (source / "checkout_only.py").write_text("FROM_CHECKOUT = True\n", encoding="utf-8")
    tests = project / "tests"
    tests.mkdir()
    (tests / "test_fixture.py").write_text(
        "from pathlib import Path\nimport importlib.util\nimport pytest\n"
        "@pytest.mark.external\n@pytest.mark.slow\n"
        "def test_sources_are_excluded():\n"
        "    assert not (Path(__file__).resolve().parents[1] / 'src').exists()\n"
        "    assert importlib.util.find_spec('checkout_only') is None\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(scripts / "run_ci_tests.py")],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(source)),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr

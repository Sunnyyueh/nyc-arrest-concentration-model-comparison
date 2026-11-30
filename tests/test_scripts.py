import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_NAMES = ["prepare_data.py", "fit_models.py", "make_figures.py"]


def test_analysis_is_split_into_three_scripts() -> None:
    for name in SCRIPT_NAMES:
        assert (PROJECT_ROOT / "scripts" / name).is_file()
    assert not (PROJECT_ROOT / "scripts" / "run_analysis.py").exists()


def test_each_script_has_command_line_help() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    for name in SCRIPT_NAMES:
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / name), "--help"],
            cwd=PROJECT_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "--config" in result.stdout

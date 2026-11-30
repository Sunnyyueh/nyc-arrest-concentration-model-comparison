from pathlib import Path

from nyc_arrest_project.config import load_config


def test_load_config_resolves_source_and_output_roots(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "project.yaml"
    config_path.write_text(
        "source_root: ../source\n"
        "output_root: ..\n"
        "analysis_year: 2025\n"
        "seed: 42\n"
        "paths:\n"
        "  arrests: arrests.csv\n"
        "  tracts: tracts.csv\n"
        "  acs: acs.csv\n"
        "  artifacts: artifacts\n",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.analysis_year == 2025
    assert config.seed == 42
    assert config.paths.arrests == (tmp_path / "source" / "arrests.csv").resolve()
    assert config.paths.artifacts == (tmp_path / "artifacts").resolve()

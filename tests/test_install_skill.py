"""Tests for bundled skill packaging, `md-exafs install-skill`, and skill helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from typer.testing import CliRunner

from md_exafs.cli import app

runner = CliRunner()


def test_install_skill_list() -> None:
    res = runner.invoke(app, ["install-skill", "--list"])
    assert res.exit_code == 0, res.output
    assert "md-exafs-exp-comparison" in res.output


def test_install_skill_target_and_force(tmp_path: Path) -> None:
    res = runner.invoke(app, ["install-skill", "--target", str(tmp_path)])
    assert res.exit_code == 0, res.output

    installed = tmp_path / "md-exafs-exp-comparison"
    assert (installed / "SKILL.md").is_file()
    assert (installed / "references" / "interpretation.md").is_file()
    assert (installed / "scripts" / "run_comparison.py").is_file()

    # Refuses to overwrite without --force
    res_dup = runner.invoke(app, ["install-skill", "--target", str(tmp_path)])
    assert res_dup.exit_code != 0
    assert "--force" in res_dup.output

    # Overwrites cleanly with --force
    res_force = runner.invoke(
        app, ["install-skill", "--target", str(tmp_path), "--force"]
    )
    assert res_force.exit_code == 0, res_force.output


def test_install_skill_unknown_name(tmp_path: Path) -> None:
    res = runner.invoke(
        app, ["install-skill", "does-not-exist", "--target", str(tmp_path)]
    )
    assert res.exit_code != 0
    assert "Unknown skill" in res.output


def test_run_comparison_s02_plausibility_warning() -> None:
    scripts_dir = (
        Path(__file__).resolve().parents[1]
        / "md_exafs"
        / "skills"
        / "md-exafs-exp-comparison"
        / "scripts"
    )
    sys.path.insert(0, str(scripts_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "run_comparison_under_test", scripts_dir / "run_comparison.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(scripts_dir))

    ok_fit: dict[str, object] = {"params": {"s02": {"value": 0.88}}, "warnings": []}
    mod._check_s02_plausibility(ok_fit, "MD-ensemble alignment")
    assert ok_fit["warnings"] == []

    high_fit: dict[str, object] = {"params": {"s02": {"value": 2.65}}, "warnings": []}
    mod._check_s02_plausibility(high_fit, "MD-ensemble alignment")
    assert len(high_fit["warnings"]) == 1  # type: ignore[arg-type]
    assert "2.650" in high_fit["warnings"][0]  # type: ignore[index]

    low_fit: dict[str, object] = {"params": {"s02": {"value": 0.25}}, "warnings": []}
    mod._check_s02_plausibility(low_fit, "Static + MD σ² fit")
    assert len(low_fit["warnings"]) == 1  # type: ignore[arg-type]
    assert "0.250" in low_fit["warnings"][0]  # type: ignore[index]

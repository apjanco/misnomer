from importlib.metadata import version

from typer.testing import CliRunner

from misnomer.cli import app
from misnomer.config import ScorerConfig


def test_version_reports_installed_package_and_default_scorer():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert f"misnomer package version {version('misnomer')}" in result.output
    assert f"default scorer version {ScorerConfig().scorer_version}" in result.output

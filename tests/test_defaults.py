"""The Python API's scorer version defaults to ScorerConfig's, as documented."""

import json

import pytest
from typer.testing import CliRunner

import misnomer
from misnomer import ScorerConfig
from misnomer.cli import app
from misnomer.scorer import Scorer, _resolve_config, score, score_batch, score_jsonl

DEFAULT = ScorerConfig().scorer_version


def test_config_default_is_1_2() -> None:
    assert DEFAULT == "1.2"


@pytest.mark.parametrize("version", ["1.1", "1.1.0"])
def test_scorer_1_1_is_retired(version: str) -> None:
    with pytest.raises(ValueError, match="0.1.3"):
        ScorerConfig(scorer_version=version)


def test_resolve_config_defaults() -> None:
    assert _resolve_config(None, None).scorer_version == DEFAULT
    assert _resolve_config(None, "1.0").scorer_version == "1.0"
    cfg = ScorerConfig(scorer_version="1.0")
    assert _resolve_config(cfg, None) is cfg
    assert _resolve_config(cfg, "1.0") is cfg


def test_resolve_config_rejects_contradiction() -> None:
    with pytest.raises(ValueError, match="contradicts"):
        _resolve_config(ScorerConfig(scorer_version="1.0"), "1.2")


def test_api_entry_points_default_to_config_version(tmp_path) -> None:
    misnomer.clear_model_cache()
    assert score("The horse stood", "The house stood").scorer_version == DEFAULT
    assert score_batch([("The horse stood", "The house stood")])[0].scorer_version == DEFAULT
    assert Scorer().config.scorer_version == DEFAULT

    src = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    src.write_text(json.dumps({"predicted": "The horse stood", "ground_truth": "The house stood"}) + "\n")
    score_jsonl(src, out)
    assert json.loads(out.read_text().splitlines()[0])["scorer_version"] == DEFAULT


def test_explicit_version_still_pins() -> None:
    assert score("a b", "a c", scorer_version="1.0").scorer_version == "1.0"
    assert Scorer(scorer_version="1.0").config.scorer_version == "1.0"


def test_cli_defaults_to_config_version(tmp_path) -> None:
    pred = tmp_path / "pred.txt"
    gt = tmp_path / "gt.txt"
    out = tmp_path / "report.json"
    pred.write_text("The horse stood")
    gt.write_text("The house stood")
    result = CliRunner().invoke(app, ["score", "--predicted", str(pred), "--ground-truth", str(gt), "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["scorer_version"] == DEFAULT

    pairs = tmp_path / "pairs.csv"
    batch_out = tmp_path / "reports.json"
    pairs.write_text('predicted,ground_truth\n"The horse stood","The house stood"\n')
    result = CliRunner().invoke(app, ["score-batch", "--input", str(pairs), "--output", str(batch_out)])
    assert result.exit_code == 0, result.output
    assert json.loads(batch_out.read_text())[0]["scorer_version"] == DEFAULT

    result = CliRunner().invoke(app, ["version"])
    assert f"default scorer version {DEFAULT}" in result.output

"""The settings of the embedding: the script's defaults and the JSON settings file (ADR 0002, D9)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import DEFAULT_SETTINGS

from qm_graph_embedder.errors import InputError
from qm_graph_embedder.settings import GatSettings, check_settings_fit, load_settings


def settings_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_are_the_script_values() -> None:
    settings = load_settings(None)
    assert settings == GatSettings()
    assert settings.to_dict() == DEFAULT_SETTINGS
    assert settings.embedding_size == 32


def test_to_json_is_sorted_and_round_trips() -> None:
    text = GatSettings().to_json()
    assert list(json.loads(text)) == sorted(DEFAULT_SETTINGS)
    assert json.loads(text) == DEFAULT_SETTINGS


def test_a_settings_file_changes_only_its_keys(tmp_path: Path) -> None:
    settings = load_settings(settings_file(tmp_path, '{"heads": 2, "dropout": 0, "pooling": "add"}'))
    expected = dict(DEFAULT_SETTINGS, heads=2, dropout=0.0, pooling="add")
    assert settings.to_dict() == expected
    assert settings.embedding_size == 16


@pytest.mark.parametrize(
    "text, message",
    [
        ('{"head": 2}', "unknown setting.*'head'"),
        ('{"heads": 2, "heads": 3}', "duplicate key.*'heads'"),
        ('{"heads": "4"}', "'heads' must be a whole number"),
        ('{"heads": 2.5}', "'heads' must be a whole number"),
        ('{"heads": 0}', "'heads' must be >= 1"),
        ('{"heads": true}', "'heads' must be a whole number"),
        ('{"bias": 1}', "'bias' must be true or false"),
        ('{"dropout": 1}', r"'dropout' must be in \[0, 1\)"),
        ('{"noise_std": -0.1}', "'noise_std' must be >= 0"),
        ('{"negative_slope": NaN}', "NaN is not a number"),
        ('{"feature_boosts": "3,1"}', "'feature_boosts' must be a list of numbers"),
        ('{"feature_boosts": [3, "x"]}', "'feature_boosts' must be a finite number"),
        ('{"pooling": "min"}', "'pooling' must be one of max, add, mean"),
        ("[1, 2]", "a JSON object"),
        ('{"heads": 2,}', r"not valid JSON \(line 1"),
    ],
)
def test_a_settings_file_is_checked(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(InputError, match=message):
        load_settings(settings_file(tmp_path, text))


def test_settings_must_fit_the_input() -> None:
    check_settings_fit(GatSettings(), edge_feature_count=6)
    with pytest.raises(InputError, match="'feature_boosts' has 6 values, the input has 7"):
        check_settings_fit(GatSettings(), edge_feature_count=7)
    with pytest.raises(InputError, match="at least 6 are needed"):
        check_settings_fit(GatSettings(feature_boosts=(1.0,) * 5), edge_feature_count=5)

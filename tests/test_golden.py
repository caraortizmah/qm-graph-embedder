"""Golden tests: the `gat` mode reproduces the script's reference outputs (ADR 0001).

Each run uses a committed 20-sample data set (tests/data/pi_pi, tests/data/pi_s), starts in
that folder with the file names the script used, and writes into a temporary folder. One run
per data set is shared by the tests of this module.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from conftest import (
    DEFAULT_SETTINGS,
    GOLDEN_SETS,
    PROVENANCE_KEYS,
    GoldenSet,
    assert_embeddings_close,
    folder_snapshot,
    read_embeddings_h5,
    read_file_attr,
)


@dataclass(frozen=True)
class GoldenRun:
    """One run of the `gat` mode on a golden data set."""

    golden: GoldenSet
    exit_code: int
    output: Path
    folder_unchanged: bool


def run_gat(golden: GoldenSet, output: Path) -> int:
    """Run `qm-graph-embedder gat` on a golden data set; returns the exit code."""
    from qm_graph_embedder.cli import main

    return main(["gat", "--features", golden.features, "--params", golden.params, "--output", str(output)])


@pytest.fixture(scope="module", params=sorted(GOLDEN_SETS))
def golden_run(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> GoldenRun:
    golden = GOLDEN_SETS[request.param]
    output = tmp_path_factory.mktemp(request.param) / "embeddings.h5"
    before = folder_snapshot(golden.folder)
    with contextlib.chdir(golden.folder):
        exit_code = run_gat(golden, output)
    return GoldenRun(golden, exit_code, output, folder_snapshot(golden.folder) == before)


@pytest.mark.golden
def test_gat_reproduces_reference(golden_run: GoldenRun) -> None:
    assert golden_run.exit_code == 0
    assert golden_run.folder_unchanged, "the run changed the data folder"
    actual = read_embeddings_h5(golden_run.output)
    expected = read_embeddings_h5(golden_run.golden.reference)
    assert_embeddings_close(actual, expected, skip_attrs=("group_name",))


@pytest.mark.golden
def test_gat_takes_group_name_from_input(golden_run: GoldenRun) -> None:
    golden = golden_run.golden
    assert golden_run.exit_code == 0
    expected = read_file_attr(golden.folder / golden.features, "group_name")
    assert read_file_attr(golden_run.output, "group_name") == expected
    # the reference carries the hand-typed value of the params file, which differs (ADR 0002)
    assert read_file_attr(golden.reference, "group_name") != expected


@pytest.mark.golden
def test_gat_records_provenance_and_settings(golden_run: GoldenRun) -> None:
    from qm_graph_embedder import __version__

    golden = golden_run.golden
    assert golden_run.exit_code == 0
    attrs = read_embeddings_h5(golden_run.output).attrs
    assert all(key in attrs for key in PROVENANCE_KEYS)
    assert attrs["program"] == "qm_graph_embedder"
    assert attrs["program_version"] == __version__
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", attrs["created_utc"])

    records = json.loads(attrs["input_files"])
    assert [record["path"] for record in records] == [golden.features, golden.params]
    for record in records:
        content = (golden.folder / record["path"]).read_bytes()
        assert record["sha256"] == hashlib.sha256(content).hexdigest(), record["path"]

    assert json.loads(attrs["gat_settings"]) == DEFAULT_SETTINGS


@pytest.mark.golden
@pytest.mark.parametrize("pooling", ["add", "mean"])
def test_gat_with_another_pooling_does_not_give_the_max_reference(
    pooling: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decision 22, through the command: the settings file reaches the computation and is recorded."""
    golden = GOLDEN_SETS["pi"]  # pi-S has one source node per graph: add and max coincide there (pending question 6)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"pooling": pooling}), encoding="utf-8")
    output = tmp_path / "embeddings.h5"
    monkeypatch.chdir(golden.folder)
    from qm_graph_embedder.cli import main

    args = ["gat", "--features", golden.features, "--params", golden.params, "--output", str(output)]
    assert main([*args, "--settings", str(settings)]) == 0

    actual = read_embeddings_h5(output)
    expected = read_embeddings_h5(golden.reference)
    with pytest.raises(AssertionError, match="mol_embeddings"):
        assert_embeddings_close(actual, expected, skip_attrs=("group_name",))
    assert json.loads(actual.attrs["gat_settings"])["pooling"] == pooling
    assert [r["path"] for r in json.loads(actual.attrs["input_files"])] == [golden.features, golden.params, str(settings)]

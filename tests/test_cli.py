"""The command: errors as one line, never overwriting, group_name, logging (ADR 0002, D4, D7, D8)."""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import pytest

from conftest import GOLDEN_SETS, read_file_attr

from qm_graph_embedder import __version__
from qm_graph_embedder.cli import main


def golden_copy(tmp_path: Path, interaction: str = "spi") -> tuple[Path, Path]:
    """The features and params files of a golden set, copied into a temporary folder."""
    golden = GOLDEN_SETS[interaction]
    features = Path(shutil.copy(golden.folder / golden.features, tmp_path))
    params = Path(shutil.copy(golden.folder / golden.params, tmp_path))
    return features, params


def gat(features: Path, params: Path, output: Path, *extra: str) -> int:
    return main(["gat", "--features", str(features), "--params", str(params), "--output", str(output), *extra])


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == f"qm-graph-embedder {__version__}"


def test_an_existing_output_is_never_overwritten(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    features, params = golden_copy(tmp_path)
    output = tmp_path / "out.h5"
    output.write_bytes(b"keep me")
    assert gat(features, params, output) == 1
    assert output.read_bytes() == b"keep me"
    err = capsys.readouterr().err.strip().splitlines()
    assert err == [f"qm-graph-embedder: error: output file {str(output)!r} already exists; it is never overwritten"]


def test_a_missing_input_is_one_line_and_leaves_no_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, params = golden_copy(tmp_path)
    output = tmp_path / "out.h5"
    assert gat(tmp_path / "missing.h5", params, output) == 1
    assert not output.exists()
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "input file not found" in err[0]


def test_a_bad_settings_file_is_one_line_and_leaves_no_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    features, params = golden_copy(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text('{"head": 2}', encoding="utf-8")
    output = tmp_path / "out.h5"
    assert gat(features, params, output, "--settings", str(settings)) == 1
    assert not output.exists()
    assert "unknown setting(s) 'head'" in capsys.readouterr().err


def test_a_failed_run_removes_the_incomplete_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    features, params = golden_copy(tmp_path)
    output = tmp_path / "out.h5"

    def broken_provenance(inputs: object) -> dict[str, str]:
        raise RuntimeError("disk full")

    monkeypatch.setattr("qm_graph_embedder.outputs.provenance", broken_provenance)
    with pytest.raises(RuntimeError, match="disk full"):
        gat(features, params, output)
    assert not output.exists()


def test_group_name_of_the_params_file_is_ignored_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    features, params = golden_copy(tmp_path)
    output = tmp_path / "out.h5"
    assert gat(features, params, output) == 0
    assert read_file_attr(output, "group_name") == read_file_attr(features, "group_name") == "batch1_929mol"
    assert "WARNING: group_name 'batchall_4981mol' of" in capsys.readouterr().err


def test_group_name_falls_back_to_the_params_file_when_the_input_has_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    features, params = golden_copy(tmp_path)
    with h5py.File(features, "r+") as f:
        del f.attrs["group_name"]
    output = tmp_path / "out.h5"
    assert gat(features, params, output) == 0
    assert read_file_attr(output, "group_name") == "batchall_4981mol"
    assert "has no group_name; the value 'batchall_4981mol'" in capsys.readouterr().err


def test_logging_summary_by_default_and_batches_with_verbose(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    features, params = golden_copy(tmp_path)
    assert gat(features, params, tmp_path / "a.h5") == 0
    quiet = capsys.readouterr().err
    assert "INFO: input: 20 graphs" in quiet and "INFO: written:" in quiet
    assert "INFO: model: one GATv2Conv layer of PyTorch Geometric" in quiet and "4 heads x 8 channels; max pooling" in quiet
    assert "batch 1/2" not in quiet
    assert gat(features, params, tmp_path / "b.h5", "-v") == 0
    assert "DEBUG: batch 1/2" in capsys.readouterr().err

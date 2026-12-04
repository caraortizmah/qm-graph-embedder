"""Shared test helpers: the golden data sets, a reader for embedding files and a value comparison.

Embedding files are compared by value with the tolerance of ADR 0003, never byte for byte:
the provenance attributes differ between runs (ADR 0002). Tests run on CPU (ADR 0003).
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, set before torch is imported anywhere

from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402

DATA_DIR = Path(__file__).parent / "data"

PROVENANCE_KEYS = ("program", "program_version", "created_utc", "input_files")

# Tolerance of the golden comparison (ADR 0003): about 8 times the largest measured difference.
ATOL = 1e-6

# The settings of the script, as the output must record them (ADR 0002, D9).
DEFAULT_SETTINGS = {
    "heads": 4,
    "out_channels": 8,
    "negative_slope": 0.05,
    "dropout": 0.2,
    "bias": True,
    "feature_boosts": [3.0, 1.0, 1.0, 1.0, 100.0, 50.0],
    "attention_temp_scale": 1.5,
    "interaction_scale": 5.0,
    "noise_std": 0.01,
    "seed": 42,
    "batch_size": 10,
    "pooling": "max",
}


@dataclass(frozen=True)
class GoldenSet:
    """One committed data set: its folder, the inputs of a run and the reference output."""

    folder: Path
    features: str
    params: str
    reference: Path


GOLDEN_SETS = {
    "pi": GoldenSet(
        folder=DATA_DIR / "pi_pi",
        features="data_etdac_features_pi.h5",
        params="gat_params_etdac.txt",
        reference=DATA_DIR / "pi_pi" / "reference" / "data_etdac_embeddings_pi.h5",
    ),
    "spi": GoldenSet(
        folder=DATA_DIR / "pi_s",
        features="data_etdac_features_spi.h5",
        params="gat_params_etdac.txt",
        reference=DATA_DIR / "pi_s" / "reference" / "data_etdac_embeddings_spi.h5",
    ),
}


@dataclass
class EmbeddingFile:
    """The content of an embedding file: file attributes and one entry per sample group."""

    attrs: dict[str, Any]
    samples: dict[str, dict[str, Any]]


def read_embeddings_h5(path: Path) -> EmbeddingFile:
    """Read every group `sample_<hash>` (the embedding and its attributes) and the file attributes."""
    with h5py.File(path, "r") as f:
        attrs = {key: f.attrs[key] for key in f.attrs}
        samples = {}
        for group_name in f:
            group = f[group_name]
            samples[group_name] = {
                "mol_embeddings": group["mol_embeddings"][()],
                "attrs": {key: group.attrs[key] for key in group.attrs},
            }
    return EmbeddingFile(attrs=attrs, samples=samples)


def read_file_attr(path: Path, key: str) -> Any:
    """One file attribute of an HDF5 file."""
    with h5py.File(path, "r") as f:
        return f.attrs[key]


def _same_attr(a: Any, b: Any) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def assert_embeddings_close(
    actual: EmbeddingFile, expected: EmbeddingFile, atol: float = ATOL, skip_attrs: tuple[str, ...] = ()
) -> None:
    """Same samples in the same order, same attributes (except `skip_attrs`), embeddings within `atol`."""
    assert list(actual.samples) == list(expected.samples), "sample groups differ (or their order)"
    for key, value in expected.attrs.items():
        if key in skip_attrs:
            continue
        assert key in actual.attrs, f"file attribute {key!r} missing"
        assert _same_attr(actual.attrs[key], value), f"file attribute {key!r} differs"
    for name, exp in expected.samples.items():
        act = actual.samples[name]
        for key, value in exp["attrs"].items():
            assert key in act["attrs"], f"{name}: attribute {key!r} missing"
            assert _same_attr(act["attrs"][key], value), f"{name}: attribute {key!r} differs"
        assert act["mol_embeddings"].shape == exp["mol_embeddings"].shape, f"{name}/mol_embeddings: shape"
        assert act["mol_embeddings"].dtype == exp["mol_embeddings"].dtype, f"{name}/mol_embeddings: dtype"
        np.testing.assert_allclose(
            act["mol_embeddings"], exp["mol_embeddings"], rtol=0, atol=atol, err_msg=f"{name}/mol_embeddings"
        )


def folder_snapshot(folder: Path) -> dict[str, float]:
    """Every file under `folder` with its modification time, to check a run leaves the data untouched."""
    return {str(p.relative_to(folder)): p.stat().st_mtime for p in sorted(folder.rglob("*")) if p.is_file()}

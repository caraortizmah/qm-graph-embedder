"""
Writing the embeddings of all graphs into one HDF5 file, with provenance and settings (ADR 0002).

Layout as written by the script: the params entries as file attributes; one group
`sample_<hash>` per graph with the dataset `mol_embeddings` (gzip) and the attributes `name`
and `hash`. Added: `group_name` from the input file, `gat_settings` (the settings used) and the
provenance attributes `program`, `program_version`, `created_utc` and `input_files`. An existing
file is never overwritten; an incomplete file is removed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from . import __version__
from .errors import OutputError
from .inputs import Graph, InputRecord
from .settings import GatSettings

PROGRAM = "qm_graph_embedder"


def provenance(inputs: Iterable[InputRecord]) -> dict[str, str]:
    """The provenance attributes for a result made from `inputs` (the workflow's names)."""
    return {
        "program": PROGRAM,
        "program_version": __version__,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_files": json.dumps([{"path": r.path, "sha256": r.sha256} for r in inputs], ensure_ascii=True),
    }


def check_new_output(path: Path) -> None:
    """Fail before any computation if the output exists (it is never overwritten)."""
    if Path(path).exists():
        raise OutputError(f"output file {str(path)!r} already exists; it is never overwritten")


def write_embeddings_h5(
    path: Path,
    file_attrs: Mapping[str, Any],
    graphs: list[Graph],
    embeddings: np.ndarray,
    settings: GatSettings,
    inputs: Iterable[InputRecord],
) -> None:
    """
    Write one embedding per graph (same order) to a new file (script lines 99-129, save_embeddings).

    Raises:
        OutputError: `path` already exists.
    """
    try:
        file = h5py.File(path, "x")  # "x": fails if the file exists; never overwrites
    except FileExistsError:
        raise OutputError(f"output file {str(path)!r} already exists; it is never overwritten") from None
    try:
        with file as f:
            for key, value in file_attrs.items():
                f.attrs[key] = value
            for graph, embedding in zip(graphs, embeddings, strict=True):
                group = f.create_group(f"sample_{graph.hash}")
                group.create_dataset("mol_embeddings", data=embedding, compression="gzip")
                group.attrs["name"] = graph.name
                group.attrs["hash"] = graph.hash
            f.attrs["gat_settings"] = settings.to_json()
            f.attrs.update(provenance(inputs))
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise

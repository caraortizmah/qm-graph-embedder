"""
Reading the inputs of a run: the graphs of qm-graph-featurizer and the parameter file.

Every file read is recorded with its SHA-256 for the provenance of the output (ADR 0002).
The graphs are checked against the input contract before any computation (ADR 0002); the
readers keep the behaviour of the script (ADR 0001), including the temporary params parser.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .errors import InputError

GRAPH_DATASETS = ("Node_features", "Edge_list", "Edge_features")
GRAPH_ATTRS = ("name", "hash")


@dataclass
class InputRecord:
    """One file read by the run: its path as given and the SHA-256 of its bytes."""

    path: str
    sha256: str


@dataclass
class InputLog:
    """The files read by a run, in read order (ADR 0002)."""

    records: list[InputRecord] = field(default_factory=list)

    def add(self, path: str | Path) -> Path:
        """Check that `path` is a file, record its SHA-256 and return it as a Path."""
        file = Path(path)
        if not file.is_file():
            raise InputError(f"input file not found: {str(path)!r}")
        self.records.append(InputRecord(path=str(path), sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        return file


@dataclass(frozen=True)
class Graph:
    """One sample of the features file: its group, arrays and identity."""

    group: str
    node_features: np.ndarray  # N x F
    edge_list: np.ndarray  # 2 x E, source and target node of each edge
    edge_features: np.ndarray  # E x D, rows in the order of edge_list
    name: str
    hash: str


@dataclass(frozen=True)
class GraphSet:
    """All graphs of a features file, in file order, and the batch name if the file has one."""

    graphs: list[Graph]
    group_name: str | None

    @property
    def node_feature_count(self) -> int:
        return int(self.graphs[0].node_features.shape[1])

    @property
    def edge_feature_count(self) -> int:
        return int(self.graphs[0].edge_features.shape[1])


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def load_graphs(h5file: Path) -> GraphSet:
    """
    Read every group of a features file (all at once, as the script does) and check the contract.

    Groups are read in file order (h5py: sorted by name), the order of the output.
    """
    try:
        f = h5py.File(h5file, "r")
    except OSError as error:
        raise InputError(f"{h5file}: not a readable HDF5 file ({error})") from None
    with f:
        group_name = _text(f.attrs["group_name"]) if "group_name" in f.attrs else None
        graphs = []
        for key in f.keys():
            group = f[key]
            if not isinstance(group, h5py.Group):
                raise InputError(f"{h5file}: {key!r} is not a group (one group per graph expected)")
            for dataset in GRAPH_DATASETS:
                if dataset not in group:
                    raise InputError(f"{h5file}: group {key!r} has no dataset {dataset!r}")
            for attr in GRAPH_ATTRS:
                if attr not in group.attrs:
                    raise InputError(f"{h5file}: group {key!r} has no attribute {attr!r}")
            graphs.append(
                Graph(
                    group=key,
                    node_features=group["Node_features"][:],
                    edge_list=group["Edge_list"][:],
                    edge_features=group["Edge_features"][:],
                    name=_text(group.attrs["name"]),
                    hash=_text(group.attrs["hash"]),
                )
            )
    graph_set = GraphSet(graphs=graphs, group_name=group_name)
    check_graphs(graph_set, h5file)
    return graph_set


def check_graphs(graph_set: GraphSet, source: Path) -> None:
    """
    Check the input contract (ADR 0002) before any computation; raise InputError otherwise.

    In 0.1.0 the edge list of the first graph is used for every graph (pending question 3 of
    ADR 0001), so every graph must have as many edges as the first, and the first graph's
    node indices must exist in every graph.
    """
    if not graph_set.graphs:
        raise InputError(f"{source}: no graphs (one group per graph expected)")
    first = graph_set.graphs[0]
    for graph in graph_set.graphs:
        where = f"{source}: group {graph.group!r}"
        if graph.node_features.ndim != 2 or graph.node_features.shape[0] == 0:
            raise InputError(f"{where}: Node_features must be a non-empty table (nodes x features)")
        if graph.edge_features.ndim != 2:
            raise InputError(f"{where}: Edge_features must be a table (edges x features)")
        if graph.edge_list.ndim != 2 or graph.edge_list.shape[0] != 2:
            raise InputError(f"{where}: Edge_list must have 2 rows (source, target)")
        if not np.issubdtype(graph.edge_list.dtype, np.integer):
            raise InputError(f"{where}: Edge_list must hold integers")
        if graph.edge_list.shape[1] != graph.edge_features.shape[0]:
            raise InputError(
                f"{where}: {graph.edge_list.shape[1]} edges in Edge_list but "
                f"{graph.edge_features.shape[0]} rows in Edge_features"
            )
        if graph.node_features.shape[1] != graph_set.node_feature_count:
            raise InputError(
                f"{where}: {graph.node_features.shape[1]} node features, "
                f"the first graph has {graph_set.node_feature_count}"
            )
        if graph.edge_features.shape[1] != graph_set.edge_feature_count:
            raise InputError(
                f"{where}: {graph.edge_features.shape[1]} edge features, "
                f"the first graph has {graph_set.edge_feature_count}"
            )
        if graph.edge_features.shape[0] != first.edge_features.shape[0]:
            raise InputError(
                f"{where}: {graph.edge_features.shape[0]} edges, the first graph has "
                f"{first.edge_features.shape[0]} (one edge list for all graphs in 0.1.0)"
            )
        nodes = graph.node_features.shape[0]
        for edges, owner in ((graph.edge_list, "its own"), (first.edge_list, "the first graph's")):
            if edges.size and (edges.min() < 0 or edges.max() >= nodes):
                raise InputError(f"{where}: {owner} Edge_list points to nodes outside 0..{nodes - 1}")


def load_conditions(conditions_file: Path) -> dict[str, Any]:
    """
    Read the parameter file, one `key: value` per line, into a dictionary.

    Temporary params policy: the values are evaluated with eval(), as in the script
    (e.g. `['etdac', 'pairwise']`). Replaced by a strict parser in a later release
    (docs/project-state.md, Future, Hardening). Only use parameter files you trust.
    """
    parameters: dict[str, Any] = {}
    with open(conditions_file, encoding="utf-8") as params:
        for param in params:
            param = param.strip()
            parameters[param.split(":")[0].strip()] = eval(param.split(":")[1].strip())  # noqa: S307
    return parameters

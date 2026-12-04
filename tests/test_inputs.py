"""Reading the inputs: the golden features and params files, and the input contract (ADR 0002)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest

from conftest import GOLDEN_SETS

from qm_graph_embedder.errors import InputError
from qm_graph_embedder.inputs import InputLog, load_conditions, load_graphs


def write_graphs(path: Path, graphs: dict[str, dict], group_name: str | None = "batch_test") -> Path:
    """Write a small features file: one group per graph with the given datasets and attributes."""
    with h5py.File(path, "w") as f:
        if group_name is not None:
            f.attrs["group_name"] = group_name
        for key, content in graphs.items():
            group = f.create_group(key)
            for name, value in content.items():
                if name in ("name", "hash"):
                    group.attrs[name] = value
                else:
                    group.create_dataset(name, data=value)
    return path


def small_graph(nodes: int = 3, node_feats: int = 2, edge_feats: int = 6, hash_: str = "f0") -> dict:
    """A valid graph: every node 0 linked to every node."""
    edges = np.array([[0] * nodes, list(range(nodes))], dtype=np.int64)
    return {
        "Node_features": np.ones((nodes, node_feats), dtype=np.int64),
        "Edge_list": edges,
        "Edge_features": np.zeros((nodes, edge_feats)),
        "name": f"structure_{hash_}.pdb",
        "hash": hash_,
    }


@pytest.mark.parametrize("interaction, edges", [("pi", 810), ("spi", 45)])
def test_load_graphs_reads_golden_input(interaction: str, edges: int) -> None:
    golden = GOLDEN_SETS[interaction]
    graph_set = load_graphs(golden.folder / golden.features)
    assert [g.group for g in graph_set.graphs] == [f"sample_f{i:03d}" for i in range(20)]
    assert graph_set.node_feature_count == 9 and graph_set.edge_feature_count == 6
    first = graph_set.graphs[0]
    assert first.node_features.shape == (45, 9)
    assert first.edge_list.shape == (2, edges) and first.edge_features.shape == (edges, 6)
    assert first.hash == "f000" and first.name.endswith(".pdb")
    with h5py.File(golden.folder / golden.features, "r") as f:
        assert graph_set.group_name == f.attrs["group_name"]


def test_load_graphs_keeps_file_order_and_optional_group_name(tmp_path: Path) -> None:
    path = write_graphs(
        tmp_path / "g.h5", {"sample_b": small_graph(hash_="b"), "sample_a": small_graph(hash_="a")}, group_name=None
    )
    graph_set = load_graphs(path)
    assert [g.group for g in graph_set.graphs] == ["sample_a", "sample_b"]
    assert graph_set.group_name is None


def test_load_graphs_rejects_a_file_that_is_not_hdf5(tmp_path: Path) -> None:
    path = tmp_path / "not.h5"
    path.write_text("not an HDF5 file")
    with pytest.raises(InputError, match="not a readable HDF5 file"):
        load_graphs(path)


def test_load_graphs_rejects_an_empty_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="no graphs"):
        load_graphs(write_graphs(tmp_path / "g.h5", {}))


@pytest.mark.parametrize("missing", ["Node_features", "Edge_list", "Edge_features", "name", "hash"])
def test_load_graphs_rejects_a_missing_item(tmp_path: Path, missing: str) -> None:
    graph = small_graph()
    del graph[missing]
    with pytest.raises(InputError, match=f"group 'sample_f0' has no .*{missing}"):
        load_graphs(write_graphs(tmp_path / "g.h5", {"sample_f0": graph}))


def test_load_graphs_rejects_edges_without_feature_rows(tmp_path: Path) -> None:
    graph = small_graph()
    graph["Edge_features"] = graph["Edge_features"][:-1]
    with pytest.raises(InputError, match="3 edges in Edge_list but 2 rows in Edge_features"):
        load_graphs(write_graphs(tmp_path / "g.h5", {"sample_f0": graph}))


def test_load_graphs_rejects_an_index_outside_the_nodes(tmp_path: Path) -> None:
    graph = small_graph()
    graph["Edge_list"][1, 2] = 3
    with pytest.raises(InputError, match=r"outside 0\.\.2"):
        load_graphs(write_graphs(tmp_path / "g.h5", {"sample_f0": graph}))


def test_load_graphs_rejects_a_first_edge_list_that_does_not_fit_a_graph(tmp_path: Path) -> None:
    first = small_graph(nodes=4, hash_="f0")
    first["Edge_list"] = np.array([[0, 0, 0], [1, 2, 3]], dtype=np.int64)
    first["Edge_features"] = np.zeros((3, 6))
    second = small_graph(nodes=3, hash_="f1")
    with pytest.raises(InputError, match="first graph's Edge_list points to nodes outside 0..2"):
        load_graphs(write_graphs(tmp_path / "g.h5", {"sample_f0": first, "sample_f1": second}))


@pytest.mark.parametrize(
    "second, message",
    [
        (small_graph(node_feats=3, hash_="f1"), "3 node features, the first graph has 2"),
        (small_graph(edge_feats=5, hash_="f1"), "5 edge features, the first graph has 6"),
        (small_graph(nodes=4, hash_="f1"), "4 edges, the first graph has 3"),
    ],
)
def test_load_graphs_rejects_graphs_that_differ_from_the_first(tmp_path: Path, second: dict, message: str) -> None:
    graphs = {"sample_f0": small_graph(hash_="f0"), "sample_f1": second}
    with pytest.raises(InputError, match=message):
        load_graphs(write_graphs(tmp_path / "g.h5", graphs))


def test_load_conditions_reads_the_golden_params() -> None:
    golden = GOLDEN_SETS["pi"]
    params = load_conditions(golden.folder / golden.params)
    assert params["group_name"] == "batchall_4981mol"
    assert params["edge_feat"] == ["etdac", "pairwise", "aro_aro", "aro_sp2", "flag_aroaro", "flag_aro_sp2"]
    assert params["node_feat"][:5] == ["C", "N", "O", "H", "S"]
    assert params["heads"] == "1" and params["model"] == "GATv2Conv"


def test_input_log_records_sha256_and_rejects_a_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")
    log = InputLog()
    assert log.add(path) == path
    assert log.records[0].path == str(path)
    assert log.records[0].sha256 == hashlib.sha256(b"abc").hexdigest()
    with pytest.raises(InputError, match="input file not found"):
        log.add(tmp_path / "missing.txt")

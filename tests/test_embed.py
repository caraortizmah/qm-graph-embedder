"""The run of the embedding: the golden embeddings, the choices that reach it, and the diagnostics."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from conftest import ATOL, GOLDEN_SETS, read_embeddings_h5

from qm_graph_embedder.embed import embed, to_pyg_data
from qm_graph_embedder.errors import InputError
from qm_graph_embedder.inputs import Graph, GraphSet, load_conditions, load_graphs
from qm_graph_embedder.settings import GatSettings


def golden_inputs(interaction: str) -> tuple[GraphSet, list[str]]:
    golden = GOLDEN_SETS[interaction]
    params = load_conditions(golden.folder / golden.params)
    return load_graphs(golden.folder / golden.features), params["edge_feat"]


def reference_embeddings(interaction: str) -> np.ndarray:
    samples = read_embeddings_h5(GOLDEN_SETS[interaction].reference).samples
    return np.stack([sample["mol_embeddings"] for sample in samples.values()])


@pytest.mark.golden
@pytest.mark.parametrize("interaction", ["pi", "spi"])
def test_embed_reproduces_the_reference(interaction: str) -> None:
    graph_set, edge_names = golden_inputs(interaction)
    embeddings = embed(graph_set, GatSettings(), edge_names)
    assert embeddings.dtype == np.float32 and embeddings.shape == (20, 32)
    np.testing.assert_allclose(embeddings, reference_embeddings(interaction), rtol=0, atol=ATOL)


def test_embed_is_repeatable_in_one_process() -> None:
    graph_set, _ = golden_inputs("spi")
    assert np.array_equal(embed(graph_set, GatSettings()), embed(graph_set, GatSettings()))


@pytest.mark.golden
@pytest.mark.parametrize("pooling", ["add", "mean"])
def test_another_pooling_does_not_give_the_max_reference(pooling: str) -> None:
    """
    Decision 22: the pooling setting reaches the computation (not a test of the pooling maths).

    On pi-pi: only the source nodes of the edge list get a non-zero output (no self-loops, zero
    bias, ReLU); pi-S has one source node per graph, so add and max pooling coincide there.
    """
    graph_set, _ = golden_inputs("pi")
    embeddings = embed(graph_set, GatSettings(pooling=pooling))
    assert embeddings.shape == (20, 32)
    assert not np.allclose(embeddings, reference_embeddings("pi"), rtol=0, atol=ATOL)


def test_the_first_edge_list_is_used_for_every_graph() -> None:
    """Pending question 3 of ADR 0001, kept in 0.1.0 (decision 20)."""
    def graph(hash_: str, targets: list[int]) -> Graph:
        return Graph(
            group=f"sample_{hash_}",
            node_features=np.ones((3, 2)),
            edge_list=np.array([[0, 0], targets]),
            edge_features=np.zeros((2, 6)),
            name=f"{hash_}.pdb",
            hash=hash_,
        )

    data = to_pyg_data(GraphSet(graphs=[graph("a", [1, 2]), graph("b", [2, 1])], group_name=None))
    assert data[1].edge_index.tolist() == [[0, 0], [1, 2]]


def test_settings_that_do_not_fit_the_input_are_rejected() -> None:
    graph_set, _ = golden_inputs("spi")
    with pytest.raises(InputError, match="'feature_boosts' has 5 values, the input has 6"):
        embed(graph_set, GatSettings(feature_boosts=(1.0,) * 5))


def test_diagnostics_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    graph_set, edge_names = golden_inputs("spi")
    with caplog.at_level(logging.DEBUG, logger="qm_graph_embedder"):
        embed(graph_set, GatSettings(), edge_names)
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert info[0] == "input: 20 graphs; 45 nodes x 9 node features; 45 edges x 6 edge features"
    assert "flag_aroaro (column 4) 146" in info[3]
    assert info[4].startswith("embeddings: 20 x 32; min 0, max 1.0888")
    assert "non-zero dimensions (std > 1e-3): 18/32" in info
    assert info[-1].startswith("PCA: first component")
    assert [line[:9] for line in debug[:2]] == ["batch 1/2", "batch 2/2"]
    assert debug[-1].startswith("variance per dimension:")

"""
The run of the embedding: graphs to PyG data, seed, model, warm-up pass, batches and pooling.

The order of every random draw is the script's and part of the reference (ADR 0003): the seed,
then the model's weights, then the warm-up pass on random inputs, then the batches in file
order, where dropout and noise draw again (pending question 1 of ADR 0001, kept in 0.1.0).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from . import diagnostics
from .inputs import GraphSet
from .model import FLAG_COLUMNS, MyGAT
from .settings import GatSettings, check_settings_fit

log = logging.getLogger(__name__)

POOLING = {"max": global_max_pool, "add": global_add_pool, "mean": global_mean_pool}


def set_seed(seed: int) -> None:
    """Seed PyTorch and NumPy as the script did (script lines 246-256)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_pyg_data(graph_set: GraphSet) -> list[Data]:
    """
    One PyG Data per graph, float32 features (script lines 264-277).

    The edge list of the first graph is used for every graph (script line 164; pending
    question 3 of ADR 0001, decision 20); check_graphs has made sure it fits every graph.
    """
    edge_index = torch.tensor(graph_set.graphs[0].edge_list, dtype=torch.long)
    return [
        Data(
            x=torch.tensor(graph.node_features, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=torch.tensor(graph.edge_features, dtype=torch.float32),
        )
        for graph in graph_set.graphs
    ]


def embed(graph_set: GraphSet, settings: GatSettings, edge_names: Sequence[str] | None = None) -> np.ndarray:
    """The embedding of every graph, in file order: float32, one row per graph (script lines 385-443)."""
    check_settings_fit(settings, graph_set.edge_feature_count)
    for line in diagnostics.input_lines(graph_set, edge_names):
        log.info(line)

    data_list = to_pyg_data(graph_set)
    set_seed(settings.seed)
    loader = DataLoader(data_list, batch_size=settings.batch_size)
    model = MyGAT(settings, graph_set.node_feature_count, graph_set.edge_feature_count)

    # Warm-up pass on random inputs, as in the script: it draws random numbers (inputs, dropout,
    # noise), so it stays while the model runs in training mode.
    first = data_list[0]
    dummy_x = torch.randn(5, first.x.shape[1], dtype=torch.float32)
    dummy_edge_index = torch.randint(0, 5, tuple(first.edge_index.shape), dtype=torch.long)
    dummy_edge_attr = torch.randint(0, 5, tuple(first.edge_attr.shape), dtype=torch.float32)
    with torch.no_grad():
        model(dummy_x, dummy_edge_index, dummy_edge_attr)

    pool = POOLING[settings.pooling]
    batches = []
    count = len(loader)
    for index, batch in enumerate(loader, start=1):
        node_embeddings = model(batch.x, batch.edge_index, batch.edge_attr)
        graph_embeddings = pool(node_embeddings, batch.batch)
        batches.append(graph_embeddings)
        if log.isEnabledFor(logging.DEBUG):
            active = int((torch.std(graph_embeddings, dim=0) > 0.1).sum().item())
            flagged = batch.edge_attr[:, FLAG_COLUMNS[1]] > 0.0
            attention = model.att_weights[flagged, :].mean().item()
            log.debug(
                diagnostics.batch_line(
                    index, count, batch.num_graphs, active, graph_embeddings.shape[1], int(flagged.sum()), attention
                )
            )

    embeddings = torch.cat(batches, dim=0).detach().cpu().numpy()
    for line in diagnostics.embedding_lines(embeddings):
        log.info(line)
    log.debug(diagnostics.variance_line(embeddings))
    return embeddings

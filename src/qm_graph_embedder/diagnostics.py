"""
Diagnostics of a run as log lines: the input features, each batch and the embeddings.

The script printed these quantities to the console; here they are the same numbers in a
clearer layout (decision 12): a summary at INFO, the details at DEBUG. Nothing here changes
the embeddings or the output file.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .inputs import GraphSet
from .model import FLAG_COLUMNS


def _share(count: int, total: int, digits: int = 2) -> str:
    return f"{count} ({100 * count / total:.{digits}f} %)" if total else f"{count}"


def input_lines(graph_set: GraphSet, edge_names: Sequence[str] | None = None) -> list[str]:
    """Sizes and value counts of the node and edge features (script lines 203-238)."""
    graphs = graph_set.graphs
    first = graphs[0]
    nodes = np.stack([g.node_features for g in graphs])
    edges = np.stack([g.edge_features for g in graphs])
    lines = [
        f"input: {len(graphs)} graphs; {first.node_features.shape[0]} nodes x {graph_set.node_feature_count} "
        f"node features; {first.edge_features.shape[0]} edges x {graph_set.edge_feature_count} edge features",
        f"node feature values: {nodes.size} in total; ones {_share(int((nodes == 1).sum()), nodes.size)}, "
        f"zeros {_share(int((nodes == 0).sum()), nodes.size)}",
        f"edge feature values: {edges.size} in total; ones {_share(int((edges == 1).sum()), edges.size)}, "
        f"zeros {_share(int((edges == 0).sum()), edges.size)}, "
        f"other values {_share(int(((edges != 0) & (edges != 1)).sum()), edges.size)}",
    ]
    names = list(edge_names) if edge_names and len(edge_names) == graph_set.edge_feature_count else None
    flags = []
    for column in FLAG_COLUMNS:
        label = f"{names[column]} (column {column})" if names else f"column {column}"
        flags.append(f"{label} {_share(int((edges[:, :, column] == 1).sum()), edges.size, digits=5)}")
    lines.append("cross-feature flags set: " + ", ".join(flags))
    return lines


def batch_line(index: int, count: int, graphs: int, active: int, width: int, flagged: int, attention: float) -> str:
    """One batch: graphs, active dimensions (std > 0.1) and the mean attention on flagged edges (script lines 399-427)."""
    return (
        f"batch {index}/{count}: {graphs} graphs, active dimensions {active}/{width}, "
        f"mean attention on {flagged} edges with flag column {FLAG_COLUMNS[1]} set: {attention:.4f}"
    )


def embedding_lines(embeddings: np.ndarray) -> list[str]:
    """Range, spread and structure of the embeddings (script lines 456-485)."""
    total = embeddings.size
    width = embeddings.shape[1]
    inside = int(((embeddings > -2) & (embeddings < 2)).sum())
    outside = int(((embeddings < -3.5) | (embeddings > 4.5)).sum())
    nonzero = int((np.std(embeddings, axis=0) > 1e-3).sum())
    lines = [
        f"embeddings: {embeddings.shape[0]} x {width}; min {embeddings.min():.6g}, max {embeddings.max():.6g}, "
        f"mean {embeddings.mean():.6g}, std {embeddings.std():.6g}",
        f"fixed ranges: {_share(inside, total)} of {total} values in -2 < x < 2; "
        f"{_share(outside, total)} below -3.5 or above 4.5",
        f"non-zero dimensions (std > 1e-3): {nonzero}/{width}",
    ]
    if embeddings.shape[0] >= 2:
        from sklearn.decomposition import PCA

        ratios = PCA().fit(embeddings).explained_variance_ratio_
        lines.append(f"PCA: first component {ratios[0]:.2%}, first five {ratios[:5].sum():.2%} of the variance")
    return lines


def variance_line(embeddings: np.ndarray) -> str:
    """The variance of each dimension (script line 473)."""
    return "variance per dimension: " + " ".join(f"{v:.3g}" for v in np.var(embeddings, axis=0))

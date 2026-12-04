"""
Graph embedder for X-ray absorption charge-transfer data.

Turns the graphs of interacting amino-acid pairs written by qm-graph-featurizer (node
features, edge list and edge features per sample, in HDF5) into one embedding vector per
sample with an untrained GATv2 network (Brody, Alon and Yahav,
https://doi.org/10.48550/arXiv.2105.14491), for clustering and pattern analysis.

Upstream: qm-etdac-calculator computes the ETDAC matrices (https://doi.org/10.1039/D4CP04615C),
qm-graph-featurizer turns them into graphs, and this package embeds the graphs.
"""

__version__ = "0.1.0.dev0"
__author__ = "Carlos A. Ortiz-Mahecha"

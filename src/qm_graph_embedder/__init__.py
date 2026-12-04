"""
Graph embedder for X-ray absorption charge-transfer data.

Turns the graphs of interacting amino-acid pairs written by qm-graph-featurizer (node
features, edge list and edge features per sample, in HDF5) into one embedding vector per
sample with an untrained GATv2 network, for clustering and pattern analysis
(https://doi.org/10.1039/D4CP04615C).
"""

__version__ = "0.1.0.dev0"
__author__ = "Carlos A. Ortiz-Mahecha"

# Changelog

All notable changes to this project are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

First release: the embedding script `GAT_ETDAC_embeddings.py` as an installable package, reproducing its results.

### Added

- The command `qm-graph-embedder gat`: one embedding per graph of a qm-graph-featurizer file, from exactly one untrained GATv2Conv layer of PyTorch Geometric (GATv2, https://doi.org/10.48550/arXiv.2105.14491) and graph pooling, in one HDF5 file with the layout of the script.
- Settings of the network and of the run (heads, channels, dropout, edge-feature factors, seed, batch size, pooling `max`, `add` or `mean`), with the script's values as defaults; an optional JSON settings file changes them; the settings used are written into the output (`gat_settings`).
- Provenance in every output file: program, version, UTC time and the input files with their SHA-256; `group_name` taken from the input file.
- The input is checked before any computation (datasets, attributes, shapes, edge indices), with one-line error messages; an existing output file is never overwritten, and an incomplete one is removed when a run fails.
- Diagnostics of the input and of the embeddings as log lines (`-v`: each batch).
- Golden tests against the script's outputs on 20 pi-pi and 20 pi-S samples, a differential test against the script's own model class; CI on Python 3.11 and 3.14 and on the lowest supported versions (torch 2.7.0, torch_geometric 2.6.1).

### Changed (compared with the script)

- File names are command options instead of names written in the code.
- Node and edge feature counts are read from the input file (the script fixed 9 and 6).
- The edge list shared by all graphs is the first graph's in file order (the script named `sample_f000`; same results for qm-graph-featurizer files).
- `group_name` comes from the input file instead of the parameter file.

### Pending questions

Six behaviours of the script are kept unchanged and are planned for 0.2.0 ([ADR 0001](https://github.com/caraortizmah/qm-graph-embedder/blob/main/docs/adr/0001-script-is-the-reference.md)): only the core atoms contribute to an embedding (first priority); the network stays in training mode, so dropout and noise make an embedding depend on the seed, on the other graphs in the file and on the torch build (pip's torch 2.6 differs, hence torch 2.7 or newer); one edge list is used for all graphs; the purpose of the edge-feature transforms; the weights come from PyTorch's initialisation.

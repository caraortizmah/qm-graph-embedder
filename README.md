# qm-graph-embedder

[![CI](https://github.com/caraortizmah/qm-graph-embedder/actions/workflows/ci.yml/badge.svg)](https://github.com/caraortizmah/qm-graph-embedder/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qm-graph-embedder)](https://pypi.org/project/qm-graph-embedder/)
[![Python](https://img.shields.io/pypi/pyversions/qm-graph-embedder)](https://pypi.org/project/qm-graph-embedder/)

Graph embeddings of atom-level charge-transfer graphs: turns each graph written by [qm-graph-featurizer](https://pypi.org/project/qm-graph-featurizer/) (atoms as nodes, directed donor->acceptor edges, quantum-chemical edge attributes) into one embedding vector per sample, with a graph attention layer, GATv2 ([Brody, Alon and Yahav, https://doi.org/10.48550/arXiv.2105.14491](https://doi.org/10.48550/arXiv.2105.14491)), followed by graph pooling. The embeddings are meant for clustering and pattern analysis of excited-state charge transfer between amino acids.

**Status:** first release, 0.1.0. It reproduces the reference script it comes from; the interface may still change in 0.x versions (see the [CHANGELOG](https://github.com/caraortizmah/qm-graph-embedder/blob/main/CHANGELOG.md)).

```mermaid
flowchart LR
    subgraph UP["Upstream packages"]
        E["qm-etdac-calculator<br/>ETDAC matrices (.h5)<br/>excited-state charge transfer"] --> F["qm-graph-featurizer<br/>one graph per sample (.h5)"]
    end
    subgraph KG["Graph representation of one sample"]
        N["Nodes = atoms<br/>element, core, residue"]
        R["Directed edges<br/>core atom (donor) -> atom (acceptor)<br/>interaction categories: pi-pi, pi-sp2, S-pi, S-sp2"]
        A["Edge attributes<br/>ETDAC value, distance, flags"]
    end
    subgraph GE["<b>qm-graph-embedder</b> gat"]
        W["Edge-attribute weighting<br/>boosts, interaction term, temperature"] --> C["GATv2 attention layer<br/>PyG GATv2Conv, 4 heads x 8 channels<br/>untrained, seed 42"]
        C --> P["Graph pooling<br/>max (default), add or mean"]
    end
    F --> N
    F --> R
    F --> A
    N --> C
    R --> C
    A --> W
    P --> V["Graph embedding per sample<br/>32 values (.h5)<br/>with settings and provenance"]
    V -.-> D["Downstream: clustering,<br/>pattern analysis, similarity search"]
```


The `gat` mode runs exactly one [GATv2Conv layer of PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.nn.conv.GATv2Conv.html), untrained on purpose: its weights come from the seed. The ETDAC matrices come from the excited-state calculations of X-ray absorption described in [https://doi.org/10.1039/D4CP04615C](https://doi.org/10.1039/D4CP04615C).

## Install

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install qm-graph-embedder

The first line installs the CPU build of PyTorch (about 10 times smaller than the default CUDA build on Linux); skip it to keep a torch already installed, e.g. in a conda environment. Python 3.11 or newer; torch 2.7 or newer, torch_geometric 2.6 or newer, h5py, numpy and scikit-learn install with pip.

## Run

On the pi-pi example data set in this repository:

    cd tests/data/pi_pi
    qm-graph-embedder gat --features data_etdac_features_pi.h5 \
        --params gat_params_etdac.txt \
        --output /tmp/embeddings_pi.h5

The run logs a summary of the input and of the embeddings on stderr (`-v` adds each batch). An existing output file is never overwritten. `qm-graph-embedder --help` lists the options.

## Inputs

| Option | File | Content |
|--------|------|---------|
| `--features` | graphs | `.h5` written by qm-graph-featurizer, or any file with one group per graph holding `Node_features` (nodes x features), `Edge_list` (2 x edges, integers) and `Edge_features` (edges x features), and the attributes `name` and `hash`; the edge features need at least 6 columns (column 0: ETDAC value, columns 4 and 5: flags) |
| `--params` | parameter file | one `key: value` per line (feature names, batch name), stored in the output; the values are read with Python's `eval()`: use only files you trust |
| `--settings` | optional, advanced | JSON object changing the GAT settings, e.g. `{"heads": 2, "pooling": "mean"}`; unknown keys and wrong types are rejected |

## Output

One group `sample_<hash>` per graph with the dataset `mol_embeddings` (32 float32 values with the default settings) and the attributes `name` and `hash`. File attributes: the parameter-file entries, `group_name` (taken from the input), `gat_settings` (the settings used) and the provenance (program, version, UTC time, input files with SHA-256).

## From graph to embedding

Two examples from the test data (sample f000 of each set). Circles are atoms; the numbers next to them are the atom serial numbers of the structure file (PDB); the labels on the arrows are the ETDAC values of those edges; a loop is the edge of a core atom to itself.

S-pi: one core atom (S), so one row of the atom embeddings is non-zero and max pooling keeps it.

```mermaid
flowchart LR
    subgraph IN["Graph of sample f000: Met 17 - Trp 31 (pi-S)"]
        S7(("S")) -->|"0.23"| S7
        S7 -->|"0.17"| A6(("C"))
        S7 -->|"0.18"| A3(("C"))
        S7 -->|"0.14"| A22(("C"))
        S7 -->|"0.13"| A31(("C"))
        S7 -.-> AX(("..."))
        L7["7 core (Met)"]:::num ~~~ S7
        L6["6 (Met)"]:::num ~~~ A6
        L3["3 (Met)"]:::num ~~~ A3
        L22["22 (Trp)"]:::num ~~~ A22
        L31["31 (Trp)"]:::num ~~~ A31
        LX["45 atoms"]:::num ~~~ AX
    end
    subgraph GL["GATv2Conv: attention on the 45 edges"]
        X1(("x")) & X2(("x")) & X3(("x")) --> H1(("h")) & H2(("h")) & H3(("h"))
    end
    IN --> GL
    GL --> M["Atom embeddings: 45 x 32<br/>row of atom 7 (S): [ 0 0 0.57 0.57 0.31 ... 0.50 ]<br/>44 other rows: [ 0 0 0 0 0 ... 0 ]"]
    M -->|"max pooling"| V["Embedding of f000<br/>[ 0 | 0 | 0.57 | 0.57 | 0.31 | ... | 0.50 ]<br/>32 values"]
    classDef num fill:none,stroke:none
```

pi-pi: 18 core atoms (the carbons of both residues), 810 edges; max pooling takes the largest value of each column over the atoms.

```mermaid
flowchart LR
    subgraph IN["Graph of sample f000: Phe 103 - Tyr 161 (pi-pi)"]
        C3(("C")) -->|"2.50"| C3
        C3 -->|"1.46"| O4(("O"))
        C3 -->|"0.98"| C25(("C"))
        C25 -->|"1.92"| C25
        C32(("C")) -->|"1.77"| C25
        C32 -->|"1.03"| O26(("O"))
        C8(("C")) -->|"1.25"| C8
        C8 -.-> AX(("..."))
        L3["3 core (Phe)"]:::num ~~~ C3
        L4["4 (Phe)"]:::num ~~~ O4
        L25["25 core (Tyr)"]:::num ~~~ C25
        L32["32 core (Tyr)"]:::num ~~~ C32
        L26["26 (Tyr)"]:::num ~~~ O26
        L8["8 core (Phe)"]:::num ~~~ C8
        LX["18 core atoms x 45 atoms"]:::num ~~~ AX
    end
    subgraph GL["GATv2Conv: attention on the 810 edges"]
        X1(("x")) & X2(("x")) & X3(("x")) & X4(("x")) --> H1(("h")) & H2(("h")) & H3(("h")) & H4(("h"))
    end
    IN --> GL
    GL --> M["Atom embeddings: 45 x 32<br/>18 rows of core atoms: non-zero<br/>27 other rows: [ 0 0 0 0 0 ... 0 ]"]
    M -->|"max pooling<br/>per column"| V["Embedding of f000<br/>[ 0 | 0 | 0.75 | 0.65 | 0.43 | ... | 0.45 ]<br/>32 values"]
    classDef num fill:none,stroke:none
```

These are examples: the residues can come in either order (Met-Trp or Trp-Met, Phe-Tyr or Tyr-Phe). qm-graph-featurizer handles both, since it separates the two residues as fragments and writes each graph's own edge list. In 0.1.0 this package still uses the first graph's edge list for every graph, as the reference script did; reading each graph's own edge list is planned for 0.2.0 (pending question 3 of ADR 0001).

## Reproducibility and pending questions

The defaults reproduce the reference script (within 1e-6). The network stays in training mode, as in the script, so dropout and noise depend on the seed, on the other graphs in the file and on the torch build; pip's torch 2.6 gives other results, hence torch 2.7 or newer. These behaviours, and the fact that only the core atoms contribute to an embedding, are pending questions planned for 0.2.0 ([ADR 0001](https://github.com/caraortizmah/qm-graph-embedder/blob/main/docs/adr/0001-script-is-the-reference.md), [ADR 0003](https://github.com/caraortizmah/qm-graph-embedder/blob/main/docs/adr/0003-reproducibility.md)). On Python 3.14, PyTorch and torch_geometric print deprecation warnings at import and at each model call; they do not change the results.

## For developers

`python -m pip install -e ".[dev]"`, then `pytest` (golden tests against the committed reference outputs). Where the project stands, its decisions and plan: [docs/project-state.md](https://github.com/caraortizmah/qm-graph-embedder/blob/main/docs/project-state.md); decision records: [docs/adr/](https://github.com/caraortizmah/qm-graph-embedder/tree/main/docs/adr).

## Licence

AGPL-3.0-or-later ([LICENSE](https://github.com/caraortizmah/qm-graph-embedder/blob/main/LICENSE)).

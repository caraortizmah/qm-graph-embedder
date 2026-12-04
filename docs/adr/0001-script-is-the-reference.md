# ADR 0001: The GAT script is the numerical reference of 0.1.0

- Status: accepted
- Date: 2026-12-03

## Context

The science of this repository exists as one script, `GAT_ETDAC_embeddings.py`: it reads the graphs written by qm-graph-featurizer (node features, edge list, edge features per sample), passes them through an untrained GATv2 layer (4 heads x 8 channels, ReLU) and pools each graph into one vector of 32 values (max pooling). It was run on 20 pi-pi and 20 pi-S samples; the script, its parameter file `gat_params_etdac.txt`, the inputs and the outputs are committed in `tests/`. The inputs are byte-identical to the golden references of qm-graph-featurizer 0.1.0:

| Set | Input | SHA-256 |
|-----|-------|---------|
| pi-pi | `data_etdac_features_pi.h5` | `3d3046cba28499edd384f2dee10a8987e3684cfb25f07da92ad25604a8fc0031` |
| pi-S | `data_etdac_features_spi.h5` | `f75e24a76805b8ec2686784a7f62729c01b1930cd45736d422ebac3f4fc327f2` |

The first release must reproduce what the script computed, before any scientific change. Reading and running the script found five behaviours whose purpose is still to be explained and whose answers may change results.

## Decision

1. The script, as run on the committed 20-sample data, is the numerical reference: `data_etdac_embeddings_pi.h5` and `data_etdac_embeddings_spi.h5` are the golden references of the package's tests. A frozen copy of the script is kept in the tests.
2. The five behaviours below are pending questions, kept unchanged in 0.1.0. They are checked against their intended purpose after the first release; any change comes with a new golden reference and a new minor version (0.2.0).
3. Outside the science, 0.1.0 changes only what the command needs: file names as options, the input sizes read from the file (the same values for the reference), the settings as one object with the script's values as defaults, the provenance (ADR 0002) and the diagnostics as log lines.

Typical embedding values are 0.2-0.3, the largest about 1.2. The numbers below were measured on 2026-12-03 against the references.

### Pending question 1: training mode

The script never calls `eval()`. Attention dropout (0.2) and the edge noise (0.01, active only in training mode) change the result, which then depends on seed 42 and on the exact sequence of random draws, including the warm-up pass with random inputs. With `eval()`, all 20 rows change, by up to 0.24 (pi-pi) and 0.87 (pi-S).

### Pending question 2: an embedding depends on the other samples in the file

The dropout masks are drawn per batch of 10 graphs, in file order. Minimal example: the pi-S file reduced to 11 samples (`f000`, `f010` to `f019`): `sample_f000` is unchanged (same first draws), `sample_f014` changes by 0.99 and the others by 0.09 to 0.25.

### Pending question 3: one edge list for all graphs

The edge list of `sample_f000` is used for every graph, while the node indices of the core atoms depend on the residue order in the structure file.

    pi-S, 1446Z_M17.I_W31.I    (Met first): edges start at node 6  (sulfur)
    pi-S, 1446Z_W207.I_M264.I  (Trp first): edges start at node 32 (sulfur)
    used for both:                          edges start at node 6

In 16 of 20 pi-S samples the sulfur edges start from an atom of the other residue; in pi-pi, samples `f014` to `f019` (Tyr first) have the second ring at nodes 24-33 instead of 23-32. Each graph's own edge list changes 3 of 20 pi-pi rows (max 0.011) and 16 of 20 pi-S rows (max 0.074).

### Pending question 4: the edge-feature transforms

In the model's forward pass, the six edge columns are multiplied by fixed boosts (3, 1, 1, 1, 100, 50; a comment says "Position 0: 10x"); 5 x the ETDAC value is added to column 0 on flagged edges; then all six columns are multiplied by (1 + 1.5 x the boosted column 0). The boosts and the factor 1.5 are declared as trainable parameters, but nothing trains, so they act as fixed factors.

### Pending question 5: weights from PyTorch's initialisation

No weights are saved; they come from PyTorch's random initialisation with seed 42. A PyTorch release that changes the initialisation or the order of random draws changes every embedding. Torch 2.6.0 (references) and 2.15.0 agree within 1.2e-7.

## Alternatives considered

- Change the behaviour in 0.1.0: rejected; the first release reproduces the reference, and each change needs its intended purpose, explained later.
- Regenerate the references with the package: rejected; the script's own outputs are the reference.

## Consequences

- The golden tests compare values with a tolerance, never files byte for byte (ADR 0003).
- The README and the CHANGELOG of 0.1.0 state the pending questions.
- While pending question 1 stands, any extra random draw (a changed warm-up, batch size or file order) changes every embedding: the package keeps the script's order exactly.
- If the pending questions of qm-graph-featurizer change its outputs, the inputs and references here change too.

## Revision 2026-12-04: pending question 6

### Pending question 6: only the core atoms contribute

Found while porting the run. With `flow="target_to_source"`, no self-loops, a bias initialised to zero and ReLU, only the nodes that are sources in the edge list (the core atoms) get a non-zero output; every other node outputs exactly 0. An embedding therefore pools the core atoms only.

    pi-S, sample_f000, eval mode: nodes with a non-zero output [6]; source nodes [6]
    pi-S: add pooling == max pooling (bit for bit); mean pooling == add / 45
    pi-pi: 18 source nodes; add, max and mean pooling differ

Kept unchanged in 0.1.0, like pending questions 1-5. It is the first priority of 0.2.0 (decided 2026-12-04). The test of the pooling setting uses pi-pi for this reason.

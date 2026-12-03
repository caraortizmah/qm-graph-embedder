# Golden data set: pi-S (Met-Trp), 20 samples

Input and reference output of `GAT_ETDAC_embeddings.py` (frozen in `tests/reference/`), the numerical reference of 0.1.0 (ADR 0001).

| File | Content |
|------|---------|
| `data_etdac_features_spi.h5` | Graphs of 20 Met-Trp pairs (`sample_f000` to `sample_f019`): node features, edge list and edge features, written by qm-graph-featurizer |
| `gat_params_etdac.txt` | Parameter file read by the script (the same file as for pi-pi); its entries are copied into the output as file attributes |
| `reference/data_etdac_embeddings_spi.h5` | Output of the script run in this folder: one embedding of 32 values per sample (`mol_embeddings`) |

The input is the golden reference of qm-graph-featurizer 0.1.0 (`tests/data/pi_s/reference/data_etdac_features_spi.h5` there), byte-identical, SHA-256 `f75e24a76805b8ec2686784a7f62729c01b1930cd45736d422ebac3f4fc327f2`. Conditions recorded in its attributes: residues MET and TRP, core atom S, X-ray edge L.

Each sample has 45 nodes (9 node features), 45 edges (the sulfur atom x 45 atoms) and 6 edge features. The params file names the edge columns as for pi-pi (aro_aro, flag_aroaro, ...); for this set they are the sulfur-aromatic and sulfur-sp2 categories and their flags (a provenance item, ADR 0002). The node index of the sulfur atom depends on the residue order in each structure (pending question 3 of ADR 0001).

The reference was made with the frozen script as it is (input and output names `_spi`), in a conda environment with Python 3.11.18, torch 2.6.0, torch_geometric 2.6.1, h5py 3.16.0 and numpy 2.4.6, on CPU. Outputs are compared by value with the tolerance of ADR 0003, never byte for byte.

# Golden data set: pi-pi (Phe-Tyr), 20 samples

Input and reference output of `GAT_ETDAC_embeddings.py` (frozen in `tests/reference/`), the numerical reference of 0.1.0 (ADR 0001).

| File | Content |
|------|---------|
| `data_etdac_features_pi.h5` | Graphs of 20 Phe-Tyr pairs (`sample_f000` to `sample_f019`): node features, edge list and edge features, written by qm-graph-featurizer |
| `gat_params_etdac.txt` | Parameter file read by the script; its entries are copied into the output as file attributes |
| `reference/data_etdac_embeddings_pi.h5` | Output of the script run in this folder: one embedding of 32 values per sample (`mol_embeddings`) |

The input is the golden reference of qm-graph-featurizer 0.1.0 (`tests/data/pi_pi/reference/data_etdac_features_pi.h5` there), byte-identical, SHA-256 `3d3046cba28499edd384f2dee10a8987e3684cfb25f07da92ad25604a8fc0031`. Conditions recorded in its attributes: residues PHE and TYR, core atoms C, X-ray edge K.

Each sample has 45 nodes (9 node features: C, N, O, H, S, core, virtual, aminoacid_1, aminoacid_2), 810 edges (18 core atoms x 45 atoms) and 6 edge features (etdac, pairwise, aro_aro, aro_sp2, flag_aroaro, flag_aro_sp2).

The reference was made with the frozen script after editing its input and output names on lines 140 and 494 (`_spi` to `_pi`), in a conda environment with Python 3.11.18, torch 2.6.0, torch_geometric 2.6.1, h5py 3.16.0 and numpy 2.4.6, on CPU. Outputs are compared by value with the tolerance of ADR 0003, never byte for byte.

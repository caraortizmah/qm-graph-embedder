# ADR 0002: HDF5 input contract, output with provenance and settings

- Status: accepted
- Date: 2026-12-03

## Context

qm-graph-embedder sits at the end of a chain of independent packages: qm-etdac-calculator writes ETDAC matrices, qm-graph-featurizer turns them into graphs, and this package turns each graph into one embedding vector. The packages share files, not code, so that files from other sources can be used as long as they hold the needed information. The script reads the featurizer's HDF5 layout with the feature counts written into the model (9 node columns, 6 edge columns), copies the entries of `gat_params_etdac.txt` into the output as file attributes, overwrites an existing output, and records no program, version, time, inputs or the parameters actually used. Its `group_name` is typed by hand in the params file (`batchall_4981mol`) and does not match the inputs (`batchall_4891mol` for pi-pi, `batch1_929mol` for pi-S).

## Decision

### Input: what is read

1. One HDF5 file, one group per graph. The output of qm-graph-featurizer is the recommended input; any file with the content below can be used.

| Item | Where | Content | Required in 0.1.0 |
|------|-------|---------|-------------------|
| `Node_features` | dataset in each group | N x F numbers, one row per node; F the same in every group | yes |
| `Edge_list` | dataset in each group | 2 x E integers: source and target node of each edge, 0 <= index < N | yes (see pending question 3 of ADR 0001: the first group's list is used for all graphs in 0.1.0) |
| `Edge_features` | dataset in each group | E x D numbers, one row per edge, in the order of `Edge_list`; D the same in every group | yes |
| `name`, `hash` | attributes of each group | text: the sample's structure file and its short identifier; the output group is `sample_<hash>` | yes |
| `group_name` | file attribute | text naming the batch | no; copied to the output when present |
| provenance of the producer | file attributes | e.g. `program`, `program_version`, `input_files` of qm-graph-featurizer | no; not read in 0.1.0 |

2. F and D are read from the file. With the default settings, the model gives the six edge columns a meaning: column 0 is the ETDAC value, columns 4 and 5 are the cross-feature flags (pending question 4 of ADR 0001); `feature_boosts` holds one factor per edge column. A file with D other than 6 needs a settings file with D boosts and is outside the validated scope of 0.1.0.
3. The contract is checked on reading, before any computation: required datasets and attributes present, shapes consistent (2 x E edge list, E rows of edge features, indices below N, the same F and D in every group). A failed check is one line naming the file, the group and the problem (exit code 1).

### Params file

4. `gat_params_etdac.txt` is read as the script reads it (temporary params policy: `eval()` on each value, until the hardening after 0.1.0). Its entries are copied to the output as file attributes, as the script does, except `group_name`.
5. `group_name` comes from the input file: it names the batch actually featurized. A `group_name` in the params file is ignored, with a warning when it differs from the input's.

### Settings

6. The hyperparameters of the network and of the run form one settings object whose defaults are the script's values: heads 4, out_channels 8, negative_slope 0.05, dropout 0.2, bias on, feature_boosts (3, 1, 1, 1, 100, 50), attention temperature 1.5, interaction factor 5.0, noise 0.01, seed 42, batch size 10, max pooling. Without a settings file the result is the reference.
7. An optional JSON settings file (`--settings`) changes any of them (advanced use). It is read with the standard library and never evaluated; unknown keys and wrong types are rejected with one line naming the key.

### Output

8. The layout of the script is kept: one group `sample_<hash>` per graph with the dataset `mol_embeddings` (float32, heads x out_channels values; 32 by default) and the attributes `name` and `hash`, in input order; the params entries as file attributes.
9. Added file attributes: `group_name` (from the input), `gat_settings` (the complete settings used, JSON, sorted keys) and the provenance attributes of the workflow: `program` (`qm_graph_embedder`), `program_version`, `created_utc` (ISO 8601, UTC, to the second) and `input_files` (JSON list of `{"path", "sha256"}` for the features file, the params file and the settings file when given), written with `json.dumps(..., ensure_ascii=True)`.
10. An existing output is never overwritten (one line, exit code 1); an incomplete output is removed when a run fails.

## Alternatives considered

- Keep `group_name` from the params file: rejected; it is typed by hand and already disagrees with the inputs.
- Require the featurizer's provenance attributes on input: rejected; it would exclude files from other producers and the current test inputs.
- One command-line option per hyperparameter: rejected; a settings file is recorded whole and grows without changing the command.
- Read the settings with `eval()` or as Python: rejected; a settings file must not run code.

## Consequences

- Results are compared by value, never by checksum (`created_utc` differs between runs).
- The golden tests compare every output attribute with the reference except `group_name`, checked against the input file, and the added attributes.
- Until the params file and the settings are reconciled (0.2.0), the params entries `heads` and `pooling_type` may disagree with `gat_settings`; `gat_settings` describes what was computed.
- Planned later: `name` and `hash` optional, column names read from the input, inputs read in batches, a strict parser for the params file.

## Revision 2026-12-04: edge list, rejected inputs, group_name fallback

- The edge list used for every graph is the first graph's in file order (decision 20); for the files of qm-graph-featurizer it is `sample_f000`, as in the script, with the same results. A file whose groups have other names is accepted.
- Inputs rejected in 0.1.0 (decision 21): a graph whose edge count differs from the first graph's, or whose nodes do not fit the first graph's edge list. One line names the file, the group and the reason.
- When the input file has no `group_name` attribute, the params file's value is written, with a warning naming both files (decision 27). When both exist and differ, the input's value is written and the params value is ignored with a warning (item 5 above).

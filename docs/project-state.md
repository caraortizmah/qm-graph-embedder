# Project state: qm-graph-embedder

_Last updated: 2026-12-04 - Release 0.1.0 published on PyPI; plan of 0.1.0 archived_

## How to resume

This file is the public context for a new conversation on this repository. The private notes (`.notes/`, not in git) hold the working prompt and the collaboration rules; start a new conversation with "Read `.notes/restart.md` and follow it." The archive (`docs/archive/`) holds finished plans; read it only when a question needs the history.

## Where we are

- Release 0.1.0 is published on PyPI (`pip install qm-graph-embedder`) and on GitHub (tag `v0.1.0`, 2026-12-04). The command `qm-graph-embedder gat` reproduces the reference script (frozen in `tests/reference/`, golden references in `tests/data/<set>/reference/`) within 1e-6 and records the settings used and the provenance. `pytest` gives 69 passed; CI is green on three jobs (Python 3.11 and 3.14 with the latest CPU torch; Python 3.11 with torch 2.7.0 and torch_geometric 2.6.1). The finished plan of 0.1.0 (steps 0 to 8) is in [archive/project-state-0.1.md](archive/project-state-0.1.md).
- The release was checked before the PyPI upload: the TestPyPI package installed in a clean environment and reproduced the pi-S summary; the `pypi` job then waited for the approval (D23). The published wheel reproduces the pi-S reference within 1.2e-7.
- Next: a task from the Future list, chosen and sized; first for 0.2.0 is pending question 6 (only the core atoms contribute), then eval mode and each graph's own edge list, each with a new golden reference.

## Decisions

Decisions keep their IDs; they are grouped by topic, the science first.

### Science and reference

| ID | Decision | Record |
|----|----------|--------|
| D1 | The script `GAT_ETDAC_embeddings.py`, as run on the committed 20-sample pi-pi and pi-S data, is the numerical reference of 0.1.0; its two outputs are the golden references. | ADR 0001 |
| D2 | Behaviours of the script that change results are pending questions, kept unchanged in 0.1.0: training mode (dropout and noise active), embeddings that depend on the other samples in the file, one edge list for all graphs, edge-feature transforms whose purpose is to be explained, weights from PyTorch's initialisation. Their changes are decided after the first release, with a new golden reference. | ADR 0001 |
| D3 | The network is untrained on purpose: no training, no saved weights; the weights are drawn at start from seed 42. | ADR 0003 |

### Interface and data contract

| ID | Decision | Record |
|----|----------|--------|
| D4 | The command has modes; first mode: `qm-graph-embedder gat --features F --params F --output F [--settings F]`. | here |
| D5 | Input contract: an HDF5 file with one group per graph holding `Node_features`, `Edge_list` and `Edge_features`, and the attributes `name` and `hash`; feature counts are read from the file. The output of qm-graph-featurizer is the recommended input; the minimal input from other producers is documented. | ADR 0002 |
| D6 | Output: the layout of the script (one group `sample_<hash>` per graph with the dataset `mol_embeddings` and the attributes `name` and `hash`; the params file's entries as file attributes), plus the provenance attributes of the workflow (`program`, `program_version`, `created_utc`, `input_files` with SHA-256) and `gat_settings` (the settings used, JSON). | ADR 0002 |
| D7 | `group_name` is copied from the input file into the output (the batch actually featurized); a `group_name` in the params file is ignored, with a warning when it differs. | ADR 0002 |
| D8 | The command never overwrites an existing output (one line, exit code 1) and removes an incomplete output when a run fails. | ADR 0002 |
| D9 | The hyperparameters of the network and of the run are one settings object whose defaults are the script's values; an optional JSON settings file (`--settings`) changes them, with unknown keys and wrong types rejected and no evaluation of code. | ADR 0002 |
| D10 | The script's console diagnostics become log lines (summary at INFO, per batch at DEBUG), with the same quantities; the output file does not change. | here |
| D20 | The edge list of the first graph in file order is used for every graph (the script used `sample_f000`; same results for the featurizer's files); a graph whose edge count differs from the first's, or that the first edge list does not fit, is rejected. | ADR 0002 (revision) |
| D21 | Pooling `max` (default, the script's), `add` or `mean`, chosen before the run in the settings and recorded in `gat_settings`. | here |
| D22 | When the input has no `group_name`, the params file's value is written with a warning. | ADR 0002 (revision) |

### Reproducibility

| ID | Decision | Record |
|----|----------|--------|
| D11 | Golden tests compare embeddings with `rtol=0, atol=1e-6` (measured difference between environments: 1.2e-7); sample keys, `name` and `hash` exactly. | ADR 0003 |
| D12 | Tests run on CPU with seed 42 and the script's order of random draws; no deterministic-algorithms switch. Shown to reproduce with pip torch 2.7.0 to 2.15.0 and conda-forge torch 2.6.0; pip torch 2.6.0 draws other dropout masks (MKL) and does not. | ADR 0003 (revision) |

### Packaging and engineering

| ID | Decision | Record |
|----|----------|--------|
| D13 | Version 0.1.0 (semantic versioning, 0.x: the interface may still change). The first change of the embeddings is 0.2.0. | here |
| D14 | Distribution name `qm-graph-embedder`, import name `qm_graph_embedder`; `src/` layout; one `pyproject.toml` (setuptools); the version only in `__init__.py`. Same conventions as qm-graph-featurizer. | here |
| D15 | Licence AGPL-3.0-or-later, as qm-graph-featurizer. | here |
| D16 | Python >= 3.11; dependencies `torch>=2.7` (decision 29: pip's 2.6 builds give other dropout masks), `torch_geometric>=2.6`, `h5py>=3.10`, `numpy>=1.26`, `scikit-learn>=1.3` (PCA diagnostics); no upper bounds; pandas not needed. | here |
| D17 | Installation with pip, into a venv or a conda environment; the CPU build of torch is recommended (from the PyTorch CPU index) and used in CI. | here |
| D18 | Test data in `tests/data/pi_pi/` and `tests/data/pi_s/` (input, params file, README, `reference/` with the script's output); the frozen script in `tests/reference/`; moved with `git mv`. | here |
| D19 | Private notes in `.notes/`, excluded via `.git/info/exclude`; public notes: this file and `docs/adr/`. | here |
| D23 | Releases from a `v*` tag through `.github/workflows/release.yml` with trusted publishing: TestPyPI first, then PyPI after approval in the GitHub environment `pypi` (required reviewer, `v*` tag rule, no administrator bypass). Before each tag both rules are checked on the environment page, and the TestPyPI package is installed and run before approving. | here |

## Plan

Steps 0 to 8 (release 0.1.0) are done; their plan is in [archive/project-state-0.1.md](archive/project-state-0.1.md). The next plan starts when a task from the Future list is chosen and sized (patch, minor or major).

## Open questions

- The featurizer's `group_name` is typed by hand in its conditions file (an open question of qm-graph-featurizer); with D7 it is the one place to correct.

## Future

### First for the next release (0.2.0, changes the embeddings)

The pending questions of ADR 0001 are kept unchanged in 0.1.0 and planned here (decided 2026-12-04); they are not open questions of 0.1.0.

- First priority: only the source nodes of the edge list (the core atoms) get a non-zero output (no self-loops, zero bias, ReLU), so an embedding pools the core atoms only; for pi-S (one source node per graph) add and max pooling coincide (pending question 6, decided 2026-12-04).
- Eval mode: no dropout, no noise; the embedding of a graph no longer depends on the other graphs in the file or on the order of random draws (pending questions 1 and 2). New golden reference.
- Each graph's own edge list (pending question 3).
- One source for the parameters actually used: reconcile `gat_params_etdac.txt` with `gat_settings` (heads, pooling, edge-column names per interaction).
- A hand-computed case (a small graph whose embedding is checked independently).
- Revisit the torch floor (2.7, ADR 0003 revision): in eval mode dropout draws nothing, so the build's dropout generator no longer matters.
- Temporary install policy of the CI (plain `pip install` of the package and its dev extras): replaced by a hashed lock file (pip-tools), installed with `--require-hashes`, in 0.2.0.
- After the priority tasks above: optional shuffling of the batches (settings `shuffle`, default false, and `shuffle_seed`; a generator of its own passed to the DataLoader, so the model's weights do not change). Needed when the graphs come all at once or in batches from upstream (qm-etdac-calculator, then qm-graph-featurizer). Only after eval mode: while dropout is active, shuffling changes the embeddings (pending question 2); in eval mode it changes only the order, and the output keeps the input's order.

### Science

- The column roles of the model (ETDAC value in column 0, flags in columns 4 and 5) as settings, so the model applies to edge features other than ETDAC.

- The purpose of the edge-feature transforms (boosts, interaction term, temperature step) as documented settings or constants (pending question 4).
- Saved initial weights next to the reference, or the seed as the definition (pending question 5).
- More settings: `share_weights`, `flow`, `concat`, `add_self_loops`, more layers, the transforms as options.

### Hardening

- `load_conditions` uses `eval()` on the params file (temporary params policy): a strict parser.
- Input validation (sizes, index ranges, limits) and the project-folder policy, as the upstream packages plan.

### Engineering

- On Python 3.14, importing torch_geometric also gives a `DeprecationWarning` about `typing._eval_type` ("disallowed in Python 3.15"), repeated at each model call; harmless here. Python 3.15 support depends on torch_geometric.

- On Python 3.14, importing torch_geometric triggers a PyTorch `FutureWarning` (`torch.jit.script` not supported in Python 3.14+); harmless here (no TorchScript). Recheck when torch_geometric stops using `torch.jit.script`.

- Ruff with security rules, mypy, pre-commit hooks, CI gating on them.
- Inputs from other producers: `name` and `hash` optional, column names from the input file.
- A built-in self-check and a `check` mode.
- A developer guide (`docs/development.md`): venv and conda setups, CPU and CUDA builds of torch.
- A conda-forge recipe, if needed.

### Scale

- Read the graphs in batches instead of all at once (thousands of graphs).
- A `device` setting for GPUs (after eval mode).

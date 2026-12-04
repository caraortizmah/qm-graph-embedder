# ADR 0003: Reproducibility of an untrained network: seed, CPU and tolerance

- Status: accepted
- Date: 2026-12-03

## Context

The network is not trained and no weights are saved: the weights come from PyTorch's random initialisation after `torch.manual_seed(42)`. While the model stays in training mode (pending question 1 of ADR 0001), dropout and noise also draw random numbers. The result therefore depends on the seed, on the exact order of every random draw (model creation, warm-up pass, batches of 10 graphs in file order), on the PyTorch version and on the device.

Measured on 2026-12-03 (Python 3.11, CPU):

| Comparison | Maximum difference |
|------------|--------------------|
| Rerun vs rerun, torch 2.15.0 | 0 (bit-identical) |
| 1 thread vs 2 threads | 0 |
| torch 2.15.0 / torch_geometric 2.8.1 vs the references (torch 2.6.0 / torch_geometric 2.6.1) | 1.19e-7 (105 of 640 values for pi-pi, 60 of 640 for pi-S) |

## Decision

1. The package keeps the script's seed and order of random draws exactly: `torch.manual_seed(42)` and `numpy.random.seed(42)` before the model is created, the same warm-up pass, batches of 10 in file order.
2. Tests run on CPU (`CUDA_VISIBLE_DEVICES` empty in the tests). No `torch.use_deterministic_algorithms`: it adds nothing on CPU and could change the order of operations.
3. Golden tests compare the embeddings with `numpy.testing.assert_allclose(rtol=0, atol=1e-6)`, about 8 times the largest measured difference; sample keys, `name` and `hash` are compared exactly.
4. The supported range starts at torch 2.6 and torch_geometric 2.6, the versions of the references; no upper bound. A newer PyTorch that breaks the golden tests is a finding to report, not a reason to widen the tolerance.

## Alternatives considered

- Bit-for-bit comparison: rejected; the references differ from a fresh environment in the last bit of float32 values.
- A looser tolerance (1e-5): rejected; 1e-6 already covers the measured difference eight times, and a tighter test shows a change of draws or versions sooner.
- Save the initial weights instead of relying on the seed: left for after 0.1.0 (pending question 5 of ADR 0001).

## Consequences

- Any change to the order of random draws is a change of results while dropout is active; reviews check it.
- GPU runs are not covered: their random draws differ. A device setting waits for eval mode (0.2.0).
- In eval mode (0.2.0), only the initial weights depend on the seed; the tolerance is revisited with the new reference.

## Revision 2026-12-04: the torch build matters, floor raised to 2.7

The CI job on the lowest versions (pip torch 2.6.0 CPU build, torch_geometric 2.6.1, Python 3.11) failed the golden tests. From the same seed, pip's torch 2.6.0 draws the same weights (`randn`) but a different dropout mask: its CPU build takes dropout's random numbers from MKL. With dropout active (pending question 1 of ADR 0001), every embedding changes.

| torch build | dropout mask from seed 42 | golden tests |
|-------------|---------------------------|--------------|
| conda-forge 2.6.0 `cpu_generic` (made the references) | reference mask | pass (69) |
| pip 2.6.0 (CPU or CUDA wheel) | different | fail: up to 0.49 (pi-pi), 1.09 (pi-S) |
| pip 2.7.0, 2.8.0, 2.9.0, 2.15.0 | reference mask | pass (2.7.0 and 2.15.0 run in full) |

Decision 29(a): the supported range starts at torch 2.7 (item 4 above is revised); the CI floor job pins torch 2.7.0 with torch_geometric 2.6.1. The conda-forge 2.6.0 build also reproduces the references but is outside the declared range. In eval mode (0.2.0) dropout draws nothing, this dependence on the build ends and the floor is revisited.

Checked 2026-12-04: the conda-forge 2.6.0 build that made the references has no MKL (`torch.backends.mkl.is_available()` is False), so its dropout uses PyTorch's own generator, as pip's 2.7 and later do. With the floor at 2.7, the three CI jobs pass (Python 3.11 and 3.14 on the latest torch, Python 3.11 on torch 2.7.0 with torch_geometric 2.6.1).

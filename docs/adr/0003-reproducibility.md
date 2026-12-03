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

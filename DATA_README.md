# Dataset: FLUX.1 cross-attention query/key pairs (radiographic cases)

**File:** `dataset_v6_10c_0-1-2-3h.pt` (PyTorch pickle, load with `torch.load(..., weights_only=False)`)
**DOI:** `10.5281/zenodo.XXXXXXX` <!-- TODO: replace after publishing -->
**License:** CC BY 4.0 <!-- TODO: confirm with institutional/ethics policy -->
**Source images:** radiographs from the CYALAB laboratory, Universidad Politécnica de Pachuca (UPP), Mexico.

## What it contains

Query/key vectors extracted from the image-to-text cross-attention of FLUX.1, used to study
the sign blindness of the swap-test fidelity F = cos²θ and its recovery with variational
quantum kernels.

- **10 cases**: `RX1011_198`, `RX1011_199`, `RX1011_201`, `RX1011_202`, `RX1011_210`,
  `RX1011_240`, `RX1011_249`, `RX1011_250`, `RX1011_251`, `RX1011_253`
- **4 attention heads**: 0, 1, 2, 3 (128 dimensions per head)
- **Two sampling schemes** per (case, head):
  - `random`: 4,000 uniformly sampled (token, region) pairs, **main result**
  - `stratified`: from a uniform random pool of 20,000 pairs, the 2,000 with the highest and the
    2,000 with the lowest classical score (4,000 pairs; robustness analysis in the tails —
    selecting on the target inflates absolute correlations, see paper)

Q/K were captured from **FLUX.1-schnell** (bfloat16) at the first DoubleStreamBlock, after
QK-RMSNorm and RoPE, for one prompt per case (the case's diagnosis text), generation seed
`42 + 100·i` for the i-th case. Scores are `classical_scores = q·k / sqrt(128)`;
`fidelity = cos²θ` computed analytically on the raw 128-d vectors (identical to the ideal
swap test for pure states). Generated with `codigos/ablation_surrogate_v6.py`.

No images, reports, or patient identifiers are included; only model-internal attention vectors
and derived scores. Case IDs are internal laboratory codes.
<!-- TODO: add ethics approval / anonymization statement -->

## Structure

```python
d = torch.load("dataset_v6_10c_0-1-2-3h.pt", map_location="cpu", weights_only=False)

d["meta"]        # {"case_ids": [...10], "heads": [0,1,2,3], "n_random": 4000, "n_top_bottom": 2000}
d["random"]      # list of 40 blocks (10 cases x 4 heads)
d["stratified"]  # list of 40 blocks, same keys
```

Each block is a `dict`:

| Key | Type / shape | Description |
|---|---|---|
| `case_id` | `str` | Case identifier |
| `head` | `int` | Attention head (0–3) |
| `q_raw` | `float32 (n, 128)` | Query vectors |
| `k_raw` | `float32 (n, 128)` | Key vectors |
| `classical_scores` | `float32 (n,)` | Classical attention logit q·k/√128 (pre-softmax) |
| `fidelity` | `float32 (n,)` | Swap-test fidelity \|⟨q̂\|k̂⟩\|² |
| `q_norm`, `k_norm` | `float32 (n,)` | Vector norms |

## Minimal example

```python
import numpy as np, torch
d = torch.load("dataset_v6_10c_0-1-2-3h.pt", map_location="cpu", weights_only=False)
b = [x for x in d["random"] if x["case_id"] == "RX1011_199" and x["head"] == 1][0]
s, F = np.asarray(b["classical_scores"]), np.asarray(b["fidelity"])
print(f"% negative scores: {100*(s<0).mean():.1f}  |  Pearson(F, s): {np.corrcoef(F, s)[0,1]:.3f}")
```

## Citation

If you use this dataset, please cite the paper (see main `README.md`) and the dataset DOI.

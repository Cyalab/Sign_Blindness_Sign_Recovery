# Sign Blindness of Fidelity Kernels and Sign Recovery in Post-hoc Quantum Attention Substitution: A Case Study on FLUX.1

Code and small results for the exploratory study of replacing part of the FLUX.1-schnell
image→text attention with quantum kernels (classically simulated).

**Authors:** MA. Cosío-León, Anabel Martínez-Vargas (DIIP, Universidad Politécnica de Pachuca, Mexico),
Joel Silos-Sanchez (Independent Researcher)
**Data:** CYALAB, UPP. Dataset DOI: [10.5281/zenodo.24071860](https://doi.org/10.5281/zenodo.24071860) (restricted; available upon request)

## Summary

- The swap-test fidelity F = cos²θ is an **even** function of the classical score q·k. Because almost all
  sampled (image, text) pairs have slightly negative scores, F inverts the attention ranking
  (mean Pearson r = −0.871 ± 0.119, s.d. across 4 heads).
- A fidelity-augmented surrogate (classical MLP on PCA projections + F + norms) reaches r = 0.995, but only
  with F computed on the raw vectors, which together with the norms encodes |q·k| exactly. With a
  circuit-realistic F (shared PCA-16 basis) the gain over the same model without F is +0.018, and +0.007
  with 1,000 shots.
- A variational quantum kernel (VQK) pilot with ⟨Z₀Z₁⟩ uses an even R_Y encoding (⟨Z⟩ = cos a) and
  reproduces the sign blindness.
- The extended VQK (sign-preserving encoding, cross-register ⟨Z_i Z_j⟩ observables, supervised training)
  recovers the sign but is not significantly better than a classical bilinear model with the same inputs.
  It is evaluated per head with GroupKFold(5) by case, per-case metrics (n = 10), paired Wilcoxon tests and
  Holm correction.

## Repository layout

```
codigos/
  etapa_multihead_v2.py              # Q/K capture (block 0, after RMSNorm + RoPE), sign statistics (Table 2)
  annex_A_evaluation_pipeline_v3.py  # hybrid attention processor + KL decomposition (Table 1)
  train_qnn_real_v2.py               # imported by annex_A_evaluation_pipeline_v3.py (its model is not reported)
  ablation_surrogate_v6.py           # dataset v6 + fidelity-augmented surrogate, LOCO (Table 3)
  revision_checks.py                 # kernel controls, realistic-F ablation (Table 4), confidence intervals
  vqk_pilot.py                       # original VQK pilot (Table 5)
  vqk_pilot_extended.py              # extended VQK experiment (Table 6)
  plot_vqk_results.py                # figures of the extended VQK experiment
  sign_metrics.py                    # sign recovery, AUC(s > 0) (Table 7)
  heatmaps_attention.py              # attention heat maps
  verificar_columna_heatmap.py       # selection of the rows/columns shown in the heat maps
  check_padding.py                   # real vs padding text tokens
slurm/                               # the SLURM jobs that produced each result
resultados/                          # small CSV/JSON results (datasets are NOT stored in git)
DATA_README.md                       # dataset description
docs/supplementary_material.pdf      # Supplementary Material of the chapter (HPC setup, surrogate details)
requirements.txt
```

## Setup

```bash
git clone https://github.com/Cyalab/Sign_Blindness_Sign_Recovery.git
cd Sign_Blindness_Sign_Recovery
python -m venv env_flux && source env_flux/bin/activate
pip install -r requirements.txt     # torch 2.5.1+cu121, diffusers 0.39.0, pennylane 0.45.1, scikit-learn
```

**Paths.** The scripts and configuration files keep the absolute paths of the HPC cluster where they ran,
with the user name replaced by `hpc-user-k7q2`. Set `BASE_DIR` (or the `--data` / `--csv` arguments) to
your own copy of the project before running them.

Request access to the dataset on Zenodo (https://doi.org/10.5281/zenodo.24071860; the files are
restricted because they derive from donated radiological records) and place it at
`resultados/ablation/dataset_v6_10c_0-1-2-3h.pt`:

```bash
mkdir -p resultados/ablation
mv ~/Downloads/dataset_v6_10c_0-1-2-3h.pt resultados/ablation/
```

## Running the extended VQK experiment

```bash
# quick smoke test (~5 min, head 0)
python codigos/vqk_pilot_extended.py --data resultados/ablation/dataset_v6_10c_0-1-2-3h.pt \
    --heads 0 --epochs 2 --n-samples 400 --out resultados/vqk_extended/test

# full run on SLURM: one task per head (100 epochs, 4,000 pairs, ~5 h per head on CPU)
sbatch slurm/slurm_vqk_v2.sh
```

Main options: `--split random|stratified`, `--heads all|0|0,2`, `--n-folds 5`, `--epochs`, `--n-samples`.

### Outputs (per head)

| File | Content |
|---|---|
| `vqk_extended_summary_per_case.csv` | **Main table**: mean ± s.d. over the 10 test cases |
| `vqk_extended_wilcoxon.csv` | Paired Wilcoxon tests by case (two-sided) |
| `vqk_extended_per_case.csv` | One row per (model, case) |
| `vqk_extended_per_fold.csv` | Metrics over each fold's pooled test set (reference only) |
| `config.json`, `loss_history.json` | Full configuration, test cases per fold, training curves |

`resultados/vqk_extended/random/all_heads_*.csv` gather the four heads. The folders `head0_33650` and
`head0_33651` are earlier test runs; the reported Head 0 run is `head0_33652`.

## Citation

```bibtex
@incollection{cosioleon2026signblindness,
  title     = {Sign Blindness of Fidelity Kernels and Sign Recovery in Post-hoc
               Quantum Attention Substitution: A Case Study on FLUX.1},
  author    = {Cos{\'i}o-Le{\'o}n, M. A. and Mart{\'i}nez-Vargas, Anabel and Silos-Sanchez, Joel},
  publisher = {Springer},
  year      = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Data: restricted access upon request (see `DATA_README.md`).

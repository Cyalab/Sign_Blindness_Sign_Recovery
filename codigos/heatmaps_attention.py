# -*- coding: utf-8 -*-
"""
heatmaps_attention.py
Genera heatmaps de matrices de atención clásica vs. cuántica para un caso y cabeza.
Etiquetas actualizadas al inglés para presentación internacional.

Uso:
    python heatmaps_attention.py --case_id RX1011_199 --head 1
"""
import sys, logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "codigos"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("heatmaps")

try:
    from etapa_multihead_v2 import capture_real_qk_all_heads
except ImportError:
    log.error("No se pudo importar capture_real_qk_all_heads.")
    sys.exit(1)


def load_qk(case_id, head, csv_path, seed=42):
    """Carga Q, K para un caso y cabeza."""
    from diffusers import FluxPipeline

    df = pd.read_csv(csv_path)
    row = df[df["id"] == case_id].iloc[0]
    prompt = str(row.get("diagnostico", row.get("prompt", "radiografia")))

    log.info("Cargando FLUX...")
    model_path = BASE_DIR / "modelos" / "flux1-schnell"
    if model_path.exists():
        pipe = FluxPipeline.from_pretrained(str(model_path), torch_dtype=torch.bfloat16)
    else:
        pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()

    log.info("Capturando Q, K para caso %s, head %d...", case_id, head)
    Q, K, n_txt = capture_real_qk_all_heads(pipe, prompt, seed=seed)

    Q_img = Q[n_txt:, head, :]  # (n_img, 128)
    K_txt = K[:n_txt, head, :]  # (n_txt, 128)

    return Q_img.cpu().numpy(), K_txt.cpu().numpy(), n_txt


def compute_matrices(Q_img, K_txt, n_pairs=4000, seed=42):
    """
    Calcula:
    - S: matriz de scores clásicos (n_img, n_txt)
    - F: matriz de fidelidad (n_img, n_txt)
    - A_classic: atención clásica post-softmax (n_img, n_txt)
    - A_quantum: atención cuántica post-softmax (n_img, n_txt)
    """
    n_img, d = Q_img.shape
    n_txt = K_txt.shape[0]
    scale = d ** -0.5

    # Scores clásicos (matriz completa)
    S = Q_img @ K_txt.T * scale  # (n_img, n_txt)

    # Fidelidad (matriz completa)
    Q_norm = Q_img / (np.linalg.norm(Q_img, axis=1, keepdims=True) + 1e-8)
    K_norm = K_txt / (np.linalg.norm(K_txt, axis=1, keepdims=True) + 1e-8)
    cos_theta = Q_norm @ K_norm.T  # (n_img, n_txt)
    F = cos_theta ** 2

    # Atención clásica (softmax por fila)
    S_max = S.max(axis=1, keepdims=True)
    exp_S = np.exp(S - S_max)
    A_classic = exp_S / (exp_S.sum(axis=1, keepdims=True) + 1e-8)

    # Atención cuántica: usar F como logits (con escala alpha, beta)
    alpha = 2.0
    beta = -1.0
    logits_q = alpha * F + beta
    logits_q_max = logits_q.max(axis=1, keepdims=True)
    exp_q = np.exp(logits_q - logits_q_max)
    A_quantum = exp_q / (exp_q.sum(axis=1, keepdims=True) + 1e-8)

    return S, F, A_classic, A_quantum


def subsample_for_visualization(S, F, A_classic, A_quantum, n_rows=100, n_cols=100, seed=42):
    """
    Subsamplea las matrices para visualización.
    Selecciona las filas y columnas con mayor varianza en el score clásico.
    """
    np.random.seed(seed)

    # Seleccionar filas y columnas con mayor varianza
    row_var = S.var(axis=1)
    col_var = S.var(axis=0)
    top_rows = np.argsort(row_var)[-n_rows:]
    top_cols = np.argsort(col_var)[-n_cols:]

    return (
        S[np.ix_(top_rows, top_cols)],
        F[np.ix_(top_rows, top_cols)],
        A_classic[np.ix_(top_rows, top_cols)],
        A_quantum[np.ix_(top_rows, top_cols)],
    )


def plot_heatmaps(S_sub, F_sub, A_classic_sub, A_quantum_sub, output_path):
    """Genera 4 heatmaps: scores, fidelidad, atención clásica, atención cuántica."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # --- Heatmap 1: Classical Score ---
    ax = axes[0, 0]
    sns.heatmap(S_sub, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Score"})
    ax.set_title("(a) Classical Score $S = Q_{img} \\cdot K_{txt}^T / \\sqrt{d}$", fontweight='bold')
    ax.set_xlabel("Text Tokens")
    ax.set_ylabel("Image Tokens")

    # --- Heatmap 2: Quantum Fidelity ---
    ax = axes[0, 1]
    sns.heatmap(F_sub, cmap="viridis", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Fidelity"})
    ax.set_title("(b) Quantum Fidelity $F = \\cos^2\\theta$", fontweight='bold')
    ax.set_xlabel("Text Tokens")
    ax.set_ylabel("Image Tokens")

    # --- Heatmap 3: Classical Attention ---
    ax = axes[1, 0]
    sns.heatmap(A_classic_sub, cmap="magma", ax=ax, cbar_kws={"label": "Attention"})
    ax.set_title("(c) Classical Post-Softmax Attention", fontweight='bold')
    ax.set_xlabel("Text Tokens")
    ax.set_ylabel("Image Tokens")

    # --- Heatmap 4: Quantum Attention ---
    ax = axes[1, 1]
    sns.heatmap(A_quantum_sub, cmap="magma", ax=ax, cbar_kws={"label": "Attention"})
    ax.set_title("(d) Quantum Post-Softmax Attention", fontweight='bold')
    ax.set_xlabel("Text Tokens")
    ax.set_ylabel("Image Tokens")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight") # DPI aumentado a 300 para presentación
    log.info("Heatmaps guardados en: %s", output_path)
    plt.close()


def plot_difference(A_classic_sub, A_quantum_sub, output_path):
    """Heatmap de diferencia (clásico - cuántico)."""
    diff = A_classic_sub - A_quantum_sub

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(diff, cmap="RdBu_r", center=0, ax=ax,
                cbar_kws={"label": "Classical − Quantum"})
    ax.set_title("Attention Difference: Classical − Quantum", fontweight='bold')
    ax.set_xlabel("Text Tokens")
    ax.set_ylabel("Image Tokens")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight") # DPI aumentado a 300
    log.info("Heatmap de diferencia guardado en: %s", output_path)
    plt.close()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case_id", default="RX1011_199")
    ap.add_argument("--head", type=int, default=1)
    ap.add_argument("--csv", default=str(BASE_DIR / "datos" / "dataset_musculoesqueletico_valido.csv"))
    ap.add_argument("--output_dir", default=str(BASE_DIR / "resultados" / "heatmaps"))
    ap.add_argument("--n_rows", type=int, default=100)
    ap.add_argument("--n_cols", type=int, default=100)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cargar Q, K
    Q_img, K_txt, n_txt = load_qk(args.case_id, args.head, args.csv)

    # Calcular matrices
    log.info("Calculando matrices...")
    S, F, A_classic, A_quantum = compute_matrices(Q_img, K_txt)

    # Subsamplear para visualización
    log.info("Subsampleando para visualización (%d x %d)...", args.n_rows, args.n_cols)
    S_sub, F_sub, A_classic_sub, A_quantum_sub = subsample_for_visualization(
        S, F, A_classic, A_quantum,
        n_rows=args.n_rows, n_cols=args.n_cols
    )

    # Generar heatmaps
    plot_heatmaps(S_sub, F_sub, A_classic_sub, A_quantum_sub,
                  out_dir / f"heatmaps_{args.case_id}_head{args.head}.png")
    plot_difference(A_classic_sub, A_quantum_sub,
                    out_dir / f"heatmap_diff_{args.case_id}_head{args.head}.png")

    log.info("Listo. Imágenes generadas en inglés con alta resolución (300 DPI).")


if __name__ == "__main__":
    main()
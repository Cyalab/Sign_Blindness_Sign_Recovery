# verificar_columna_heatmap.py
"""
Verifica si la columna 99 del heatmap es atipica.
Requiere GPU (carga FLUX).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "codigos"))

from etapa_multihead_v2 import capture_real_qk_all_heads

CASE_ID = "RX1011_199"
HEAD = 1
N_ROWS = 100
N_COLS = 100
SEED = 42

def pearson_r(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    return np.corrcoef(x[m], y[m])[0, 1]

def load_qk(case_id, head, csv_path, seed=SEED):
    from diffusers import FluxPipeline
    df = pd.read_csv(csv_path)
    row = df[df["id"] == case_id].iloc[0]
    prompt = str(row.get("diagnostico", row.get("prompt", "radiografia")))

    print(f"[INFO] Cargando FLUX...")
    model_path = BASE_DIR / "modelos" / "flux1-schnell"
    if model_path.exists():
        pipe = FluxPipeline.from_pretrained(str(model_path), torch_dtype=torch.bfloat16)
    else:
        pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()

    print(f"[INFO] Capturando Q, K para {case_id}, head {head}...")
    Q, K, n_txt = capture_real_qk_all_heads(pipe, prompt, seed=seed)
    Q_img = Q[n_txt:, head, :]
    K_txt = K[:n_txt, head, :]
    return Q_img.cpu().numpy(), K_txt.cpu().numpy(), n_txt

def main():
    csv_path = BASE_DIR / "datos" / "dataset_musculoesqueletico_valido.csv"
    Q_img, K_txt, n_txt = load_qk(CASE_ID, HEAD, csv_path)

    n_img, d = Q_img.shape
    scale = d ** -0.5

    # Scores clasicos
    S = Q_img @ K_txt.T * scale  # (n_img, n_txt)
    # Fidelidad
    Q_norm = Q_img / (np.linalg.norm(Q_img, axis=1, keepdims=True) + 1e-8)
    K_norm = K_txt / (np.linalg.norm(K_txt, axis=1, keepdims=True) + 1e-8)
    cos_theta = Q_norm @ K_norm.T
    F = cos_theta ** 2

    print(f"\n[INFO] Matriz S: {S.shape}")
    print(f"[INFO] Matriz F: {F.shape}")

    # Subsamplear (igual que heatmaps_attention.py)
    row_var = S.var(axis=1)
    col_var = S.var(axis=0)
    top_rows = np.argsort(row_var)[-N_ROWS:]
    top_cols = np.argsort(col_var)[-N_COLS:]

    print(f"\n[INFO] top_cols[99] = token real {top_cols[99]}")
    print(f"[INFO] top_cols[0:5] = {top_cols[0:5]}")
    print(f"[INFO] top_cols[95:100] = {top_cols[95:100]}")

    # Analizar la columna 99 del heatmap
    col_99 = top_cols[99]
    S_col = S[:, col_99]
    F_col = F[:, col_99]

    print(f"\n=== Columna 99 del heatmap (token real {col_99}) ===")
    print(f"Score clasico (media): {S_col.mean():.4f}")
    print(f"Score clasico (min/max): {S_col.min():.4f} / {S_col.max():.4f}")
    print(f"Fidelidad (media): {F_col.mean():.4f}")
    print(f"Fidelidad (min/max): {F_col.min():.4f} / {F_col.max():.4f}")
    r_S_F = pearson_r(S_col, F_col)
    r_absS_F = pearson_r(np.abs(S_col), F_col)
    print(f"r(S,F) en columna 99: {r_S_F:.4f}")
    print(f"r(|S|,F) en columna 99: {r_absS_F:.4f}")

    # Analizar todas las columnas del heatmap
    print(f"\n=== Todas las columnas del heatmap ({N_COLS} columnas) ===")
    r_per_col = []
    for j in top_cols:
        r = pearson_r(S[:, j], F[:, j])
        r_per_col.append(r)
    r_per_col = np.array(r_per_col)

    print(f"r(S,F) media: {np.nanmean(r_per_col):.4f}")
    print(f"r(S,F) std: {np.nanstd(r_per_col):.4f}")
    print(f"r(S,F) min: {np.nanmin(r_per_col):.4f}")
    print(f"r(S,F) max: {np.nanmax(r_per_col):.4f}")
    print(f"Columnas con r(S,F) > 0: {(r_per_col > 0).sum()} de {N_COLS}")

    # Rank de la columna 99
    rank = np.argsort(r_per_col).tolist().index(np.argsort(r_per_col)[list(top_cols).index(col_99)]) + 1
    print(f"\nRank de la columna 99 (por r(S,F)): {rank} de {N_COLS}")

if __name__ == "__main__":
    main()
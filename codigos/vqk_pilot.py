# -*- coding: utf-8 -*-
"""
vqk_pilot.py (Fase 3.5 - Piloto minimo del VQK)
=================================================
Determina si un Kernel Cuantico Variacional (VQK) supera al surrogate clasico.

Configuracion:
- 1 caso, 1 cabeza (Head 1, la que tiene mayor Delta)
- 8 qubits (4 para q, 4 para k)
- 2 capas de ansatz hardware-efficient
- Observable: <Z_0 Z_1>
- Entrenamiento: 100 epocas, MSE contra score clasico
- Checkpoints cada 20 epocas
- Baseline: surrogate clasico

Criterio de exito:
- VQK Pearson > Surrogate Pearson + 0.058  -> VQK merece la pena
- VQK Pearson ~ Surrogate Pearson           -> Interesante pero no necesario
- VQK Pearson < Surrogate Pearson           -> No merece la pena

Uso:
    python vqk_pilot.py --case_id RX1011_199 --head 1
    python vqk_pilot.py --case_id RX1011_199 --head 1 --vqk_epochs 50
"""
import sys, json, logging, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.decomposition import PCA

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "codigos"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("vqk_pilot")

import pennylane as qml

# ---- Import de capture_real_qk_all_heads ----
try:
    from etapa_multihead_v2 import capture_real_qk_all_heads
except ImportError:
    log.error("No se pudo importar capture_real_qk_all_heads desde etapa_multihead_v2.")
    log.error("Verifica que etapa_multihead_v2.py este en codigos/")
    sys.exit(1)
# ---------------------------------------------


# ============================================================
# Configuracion global
# ============================================================

N_QUBITS = 8
N_LAYERS = 2
N_PCA = 4
SEED = 42
N_PAIRS = 4000
TRAIN_FRAC = 0.8
CHECKPOINT_EVERY = 20

SURROGATE_INPUT_DIM = N_PCA * 2 + 3  # 11


# ============================================================
# Ansatz VQK
# ============================================================

def vqk_circuit(params, q_pca, k_pca, n_qubits=N_QUBITS, n_layers=N_LAYERS):
    """
    Ansatz VQK hardware-efficient.
    Codificacion por angulo: q_pca -> qubits 0..3, k_pca -> qubits 4..7
    Observable: <Z_0 Z_1>
    """
    n_half = n_qubits // 2

    for i in range(n_half):
        qml.RY(q_pca[i], wires=i)
        qml.RY(k_pca[i], wires=n_half + i)

    for layer in range(n_layers):
        for i in range(n_qubits):
            qml.RY(params[layer, i, 0], wires=i)
            qml.RZ(params[layer, i, 1], wires=i)
            qml.RX(params[layer, i, 2], wires=i)
        for i in range(n_qubits):
            qml.CNOT(wires=[i, (i + 1) % n_qubits])

    return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))


# ============================================================
# Modelo VQK
# ============================================================

class VQKModel(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, n_layers=N_LAYERS):
        super(VQKModel, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.params = nn.Parameter(torch.randn(n_layers, n_qubits, 3) * 0.1)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.dev = qml.device("lightning.qubit", wires=n_qubits)
        self.circuit = qml.QNode(vqk_circuit, self.dev, interface="torch")

    def forward(self, q_pca, k_pca):
        batch_size = q_pca.shape[0]
        outputs = []
        for i in range(batch_size):
            out = self.circuit(self.params, q_pca[i], k_pca[i])
            outputs.append(out)
        outputs = torch.stack(outputs)
        return self.alpha * outputs + self.beta


# ============================================================
# Baseline: Surrogate clasico
# ============================================================

class SurrogateMLP(nn.Module):
    def __init__(self, input_dim=SURROGATE_INPUT_DIM):
        super(SurrogateMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ============================================================
# Carga de datos
# ============================================================

def load_case_data(case_id, head, csv_path, n_pairs=N_PAIRS, seed=SEED):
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

    Q_img = Q[n_txt:, head, :]
    K_txt = K[:n_txt, head, :]
    head_dim = Q_img.shape[-1]
    scale = head_dim ** -0.5

    n_img, n_txt_actual = Q_img.shape[0], K_txt.shape[0]
    n_total = n_img * n_txt_actual

    torch.manual_seed(seed)
    perm = torch.randperm(n_total)[:n_pairs]
    img_idxs = torch.div(perm, n_txt_actual, rounding_mode="floor")
    txt_idxs = perm % n_txt_actual

    q_sel = Q_img[img_idxs]
    k_sel = K_txt[txt_idxs]

    classical_scores = (q_sel * k_sel).sum(dim=-1) * scale
    q_norm = q_sel.norm(dim=-1)
    k_norm = k_sel.norm(dim=-1)
    q_norm_safe = q_sel / (q_norm.unsqueeze(-1) + 1e-8)
    k_norm_safe = k_sel / (k_norm.unsqueeze(-1) + 1e-8)
    cos_theta = (q_norm_safe * k_norm_safe).sum(dim=-1)
    fidelity = cos_theta ** 2

    return {
        "q_raw": q_sel.cpu().numpy(),
        "k_raw": k_sel.cpu().numpy(),
        "classical_scores": classical_scores.cpu().numpy(),
        "fidelity": fidelity.cpu().numpy(),
        "q_norm": q_norm.cpu().numpy(),
        "k_norm": k_norm.cpu().numpy(),
    }


# ============================================================
# Entrenamiento VQK (con checkpoints)
# ============================================================

def train_vqk(q_pca_train, k_pca_train, y_train,
              q_pca_test, k_pca_test, y_test,
              n_epochs=100, lr=0.01, seed=SEED,
              checkpoint_dir=None, checkpoint_every=CHECKPOINT_EVERY):
    """
    Entrena el VQK y evalua en test. Guarda checkpoints periodicos.
    Si checkpoint_dir es None, no guarda checkpoints.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = VQKModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    q_train_t = torch.tensor(q_pca_train, dtype=torch.float32)
    k_train_t = torch.tensor(k_pca_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    q_test_t = torch.tensor(q_pca_test, dtype=torch.float32)
    k_test_t = torch.tensor(k_pca_test, dtype=torch.float32)

    if checkpoint_dir is not None:
        log.info("Entrenando VQK (%d epocas, checkpoint cada %d)...", n_epochs, checkpoint_every)
    else:
        log.info("Entrenando VQK (%d epocas, sin checkpoints)...", n_epochs)

    t0 = time.time()
    losses = []

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(q_train_t, k_train_t)
        loss = criterion(preds, y_train_t)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 20 == 0:
            elapsed = time.time() - t0
            log.info("  Epoca %d/%d | loss = %.6f | tiempo = %.1f min",
                     epoch + 1, n_epochs, loss.item(), elapsed / 60.0)

        if checkpoint_dir is not None and (epoch + 1) % checkpoint_every == 0:
            ckpt_path = Path(checkpoint_dir) / f"vqk_epoch_{epoch+1}.pt"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "losses": losses,
            }, ckpt_path)
            log.info("  Checkpoint guardado: %s", ckpt_path)

    model.eval()
    with torch.no_grad():
        preds_test = model(q_test_t, k_test_t).numpy()

    pearson, _ = stats.pearsonr(preds_test, y_test)
    spearman, _ = stats.spearmanr(preds_test, y_test)

    return {
        "pearson": float(pearson),
        "spearman": float(spearman),
        "final_loss": float(losses[-1]),
        "initial_loss": float(losses[0]),
        "losses": losses,
        "n_epochs": n_epochs,
    }


# ============================================================
# Entrenamiento Surrogate
# ============================================================

def train_surrogate(X_train, y_train, X_test, y_test, n_epochs=100, lr=1e-3, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = X_train.shape[1]
    log.info("Surrogate input_dim detectado: %d", input_dim)
    model = SurrogateMLP(input_dim=input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    log.info("Entrenando surrogate (%d epocas)...", n_epochs)
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(X_train_t)
        loss = criterion(preds, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds_test = model(X_test_t).numpy()

    pearson, _ = stats.pearsonr(preds_test, y_test)
    spearman, _ = stats.spearmanr(preds_test, y_test)

    return {"pearson": float(pearson), "spearman": float(spearman)}


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case_id", default="RX1011_199")
    ap.add_argument("--head", type=int, default=1)
    ap.add_argument("--csv", default=str(BASE_DIR / "datos" / "dataset_musculoesqueletico_valido.csv"))
    ap.add_argument("--output", default=str(BASE_DIR / "resultados" / "vqk_pilot.json"))
    ap.add_argument("--vqk_epochs", type=int, default=100)
    ap.add_argument("--surrogate_epochs", type=int, default=100)
    ap.add_argument("--no_checkpoints", action="store_true",
                    help="Desactiva los checkpoints del VQK")
    args = ap.parse_args()

    log.info("=" * 60)
    log.info("PILOTO VQK: caso %s, head %d", args.case_id, args.head)
    log.info("=" * 60)

    # ---- Carga de datos ----
    data = load_case_data(args.case_id, args.head, args.csv)

    n = len(data["classical_scores"])
    n_train = int(TRAIN_FRAC * n)
    idx = np.random.RandomState(SEED).permutation(n)
    train_idx = idx[:n_train]
    test_idx = idx[n_train:]

    pca_q = PCA(n_components=N_PCA).fit(data["q_raw"])
    pca_k = PCA(n_components=N_PCA).fit(data["k_raw"])

    q_pca = pca_q.transform(data["q_raw"])
    k_pca = pca_k.transform(data["k_raw"])

    log.info("Varianza explicada Q (PCA %d): %.4f", N_PCA, pca_q.explained_variance_ratio_.sum())
    log.info("Varianza explicada K (PCA %d): %.4f", N_PCA, pca_k.explained_variance_ratio_.sum())

    X_full = np.column_stack([
        q_pca, k_pca,
        data["fidelity"],
        data["q_norm"],
        data["k_norm"]
    ])
    log.info("Surrogate features shape: %s (esperado: (N, %d))", X_full.shape, SURROGATE_INPUT_DIM)

    # ---- VQK ----
    log.info("-" * 60)
    log.info("ENTRENANDO VQK")
    log.info("-" * 60)

    checkpoint_dir = None
    if not args.no_checkpoints:
        checkpoint_dir = Path(args.output).parent / "vqk_checkpoints"

    t0 = time.time()
    vqk_results = train_vqk(
        q_pca[train_idx], k_pca[train_idx], data["classical_scores"][train_idx],
        q_pca[test_idx], k_pca[test_idx], data["classical_scores"][test_idx],
        n_epochs=args.vqk_epochs, lr=0.01,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=CHECKPOINT_EVERY,
    )
    vqk_time = time.time() - t0

    # ---- Checkpoint parcial del VQK ----
    log.info("=" * 60)
    log.info("RESULTADOS VQK (checkpoint parcial)")
    log.info("=" * 60)
    log.info("VQK Pearson:  %.4f", vqk_results['pearson'])
    log.info("VQK Spearman: %.4f", vqk_results['spearman'])
    log.info("VQK loss:     %.6f -> %.6f", vqk_results['initial_loss'], vqk_results['final_loss'])
    log.info("VQK tiempo:   %.1f min", vqk_time / 60.0)

    out_path_partial = Path(args.output).with_suffix(".vqk_only.json")
    out_path_partial.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path_partial, "w") as f:
        json.dump({
            "case_id": args.case_id,
            "head": args.head,
            "vqk": vqk_results,
            "vqk_time_sec": float(vqk_time),
        }, f, indent=2)
    log.info("Checkpoint VQK guardado en: %s", out_path_partial)

    # ---- Surrogate ----
    log.info("-" * 60)
    log.info("ENTRENANDO SURROGATE (BASELINE)")
    log.info("-" * 60)
    t0 = time.time()
    surrogate_results = train_surrogate(
        X_full[train_idx], data["classical_scores"][train_idx],
        X_full[test_idx], data["classical_scores"][test_idx],
        n_epochs=args.surrogate_epochs, lr=1e-3
    )
    surrogate_time = time.time() - t0

    # ---- Resultados finales ----
    print("\n" + "=" * 60)
    print("RESULTADOS PILOTO VQK")
    print("=" * 60)
    print(f"Caso: {args.case_id}, Head: {args.head}")
    print(f"Train: {n_train}, Test: {n - n_train}")
    print("-" * 60)
    print(f"{'Modelo':<20} | {'Pearson':<12} | {'Spearman':<12} | {'Tiempo (s)':<12}")
    print("-" * 60)
    print(f"{'VQK':<20} | {vqk_results['pearson']:.4f}       | {vqk_results['spearman']:.4f}       | {vqk_time:.1f}")
    print(f"{'Surrogate':<20} | {surrogate_results['pearson']:.4f}       | {surrogate_results['spearman']:.4f}       | {surrogate_time:.1f}")
    print("-" * 60)
    delta_pearson = vqk_results['pearson'] - surrogate_results['pearson']
    delta_spearman = vqk_results['spearman'] - surrogate_results['spearman']
    print(f"Delta Pearson:  {delta_pearson:+.4f}")
    print(f"Delta Spearman: {delta_spearman:+.4f}")
    print("=" * 60)

    if delta_pearson > 0.058:
        verdict = "VQK SUPERA al surrogate clasico. Merece la pena."
    elif delta_pearson > -0.01:
        verdict = "VQK IGUALA al surrogate clasico. Interesante pero no necesario."
    else:
        verdict = "VQK NO supera al surrogate clasico. No merece la pena."
    print(f"VEREDICTO: {verdict}")

    # ---- Guardar resultados completos ----
    out = {
        "case_id": args.case_id,
        "head": args.head,
        "n_train": int(n_train),
        "n_test": int(n - n_train),
        "pca_var_q": float(pca_q.explained_variance_ratio_.sum()),
        "pca_var_k": float(pca_k.explained_variance_ratio_.sum()),
        "vqk": vqk_results,
        "vqk_time_sec": float(vqk_time),
        "surrogate": surrogate_results,
        "surrogate_time_sec": float(surrogate_time),
        "delta_pearson": float(delta_pearson),
        "delta_spearman": float(delta_spearman),
        "verdict": verdict,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    log.info("Resultados completos guardados en: %s", out_path)


if __name__ == "__main__":
    main()
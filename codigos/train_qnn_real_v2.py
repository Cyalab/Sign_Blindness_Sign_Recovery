"""
train_qnn_real.py
===================

Entrena el QNN variacional hbrido sobre datos REALES exportados por
export_to_training_csv.py (que a su vez viene de los .npz capturados
por la versin instrumentada de annex_A_evaluation_pipeline.py).

Correcciones respecto a la versin anterior de este script:
  1. LOCO REAL: valida dejando fuera un 'case_id' completo por fold
     (rotando sobre todos los casos disponibles), no un split aleatorio
     80/20. Un split aleatorio filtrara informacin entre train/val
     porque los pares de un mismo caso comparten el mismo ajuste de
     PCA, la misma imagen generada y el mismo prompt.
  2. Sin panel de gradientes fabricado. La distribucin de gradientes
     que se grafica proviene de snapshots REALES capturados durante el
     entrenamiento (inicio/mitad/final de UN fold especfico, declarado
     explcitamente en el ttulo de la grfica) -- no de
     np.random.normal() simulando una forma "razonable".
  3. Sin conclusin adelantada en los ttulos. Antes:
     "Gradient Norm Evolution (No Barren Plateau)" -- decida el
     resultado antes de correr el experimento. Ahora el ttulo es
     neutral; la interpretacin se hace despus de ver los nmeros.
  4. Arquitectura declarada explcitamente como HBRIDA
     clsico-cuntico-clsico (Linear -> circuito variacional ->
     Linear), no como "kernel cuntico variacional puro".
  5. SIN FUGA DE ESCALADO: el StandardScaler se ajusta DENTRO de cada
     fold, solo con datos de entrenamiento. El caso de validacin
     nunca participa en el clculo de media/desviacin estndar.
  6. GUARDADO DE MODELOS: con --save_models, guarda state_dict y scalers
     de cada fold para poder usarlos despus en anlisis de KL.

Uso:
    python train_qnn_real.py \
        --csv /mnt/scratch_huawei/.../resultados/pares_muestreados.csv \
        --epochs 100 --seeds 42 123 456 \
        --output_dir ./resultados_qnn \
        --save_models
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pennylane as qml
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm


# ============================================================
# 1. CARGA DE DATOS REALES (formato fijo, generado por el exportador)
# ============================================================
def load_real_data(csv_path: str):
    """
    Carga el CSV generado por export_to_training_csv.py. A diferencia
    de la version anterior, NO adivina columnas por heuristica -- el
    formato es fijo y conocido porque lo genera nuestro propio
    exportador. Si falta una columna, falla con un mensaje claro en
    vez de caer en un fallback silencioso que podria inventar datos.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No encontre {path}. Corre primero export_to_training_csv.py "
            f"para generar este CSV a partir de los .npz de raw_pairs/."
        )

    df = pd.read_csv(path)
    print(f"CSV cargado: {len(df)} pares, {df['case_id'].nunique()} casos.")

    q_cols = [f"q{i}" for i in range(16)]
    k_cols = [f"k{i}" for i in range(16)]
    required = ["case_id"] + q_cols + k_cols + ["fidelity", "norm_q", "norm_k", "score"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Al CSV le faltan columnas: {missing}. Se gener con "
            f"export_to_training_csv.py? El formato esperado es fijo, "
            f"no se adivina por heurstica."
        )

    feature_cols = q_cols + k_cols + ["fidelity", "norm_q", "norm_k"]
    X = df[feature_cols].values.astype(np.float32)
    y = df[["score"]].values.astype(np.float32)
    case_ids = df["case_id"].values

    print(f"Features: {X.shape[1]} (esperado 16+16+1+1+1=35)")
    assert X.shape[1] == 35, f"Se esperaban 35 features, se obtuvieron {X.shape[1]}"

    return X, y, case_ids


# ============================================================
# 2. DEFINICIN DEL MODELO
#    Arquitectura HBRIDA: Linear(35,8) -> circuito cuntico
#    variacional (StronglyEntanglingLayers) -> Linear(1,1).
#    NO es un "kernel cuntico puro": las capas clsicas de entrada y
#    salida son necesarias para adaptar dimensionalidad y escala.
# ============================================================
n_qubits = 8
n_layers = 3


def build_quantum_circuit(diff_method: str, device_name: str = "default.qubit"):
    """
    Construye el dispositivo y el QNode con el diff_method indicado.
    Fbrica (no a nivel de mdulo) para poder elegir diff_method desde
    la lnea de comandos sin editar el archivo -- evita que cada
    prueba experimental (adjoint/parameter-shift/backprop) desincronice
    la copia fuente entre sesiones.
    """
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def quantum_circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    return quantum_circuit


quantum_circuit = None  # <<< se asigna en main() segn --diff_method / --device


class HybridQNN(nn.Module):
    """Clasico(35->8) -> Cuantico(8 qubits, 3 capas) -> Clasico(1->1)."""

    def __init__(self, n_input=35):
        super().__init__()
        self.fc1 = nn.Linear(n_input, n_qubits)
        weight_shape = (n_layers, n_qubits, 3)
        self.q_weights = nn.Parameter(torch.randn(*weight_shape) * 0.1)
        self.fc2 = nn.Linear(1, 1)
        self._logged_path = False  # <<< CORRECCIN (rendimiento): log de una sola vez

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        try:
            out = quantum_circuit(x, self.q_weights)  # (batch,) -- una sola llamada
            if not self._logged_path:
                print("[HybridQNN] usando broadcast rapido (una llamada por batch)")
                self._logged_path = True
        except Exception as e:
            if not self._logged_path:
                print(f"[HybridQNN] broadcast fallo ({e}), usando loop por muestra (lento)")
                self._logged_path = True
            out = torch.stack([quantum_circuit(xi, self.q_weights) for xi in x])
        out = out.float()
        return self.fc2(out.unsqueeze(1))


# ============================================================
# 3. CAPTURA DE GRADIENTES REALES (sin simulacin)
# ============================================================
def capture_gradient_snapshot(model) -> dict:
    """
    Devuelve norma, varianza, Y el arreglo plano completo del
    gradiente de q_weights en este instante. El arreglo plano se
    guarda solo en epochs seleccionados (no todas, por espacio) para
    poder graficar la distribucin REAL despues, sin inventar nada.
    """
    if model.q_weights.grad is None:
        return {"norm": 0.0, "var": 0.0, "flat": np.array([])}
    grad_flat = model.q_weights.grad.detach().flatten()
    return {
        "norm": torch.norm(grad_flat).item(),
        "var": torch.var(grad_flat).item(),
        "flat": grad_flat.cpu().numpy(),
    }


# ============================================================
# 4. ENTRENAMIENTO CON LEAVE-ONE-CASE-OUT REAL
# ============================================================
def run_loco_fold(X_train, y_train, X_val, y_val, seed, epochs, batch_size, lr,
                   capture_grad_snapshots: bool = False, save_model_path=None):
    """
    Entrena UN fold de LOCO: X_train/y_train son todos los casos menos
    uno, X_val/y_val es el caso dejado fuera.
    
    IMPORTANTE: El escalado se hace AQU, solo con datos de entrenamiento,
    para evitar fuga de informacin del caso de validacin.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ESCALADO DENTRO DEL FOLD (sin fuga de informacin)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train).astype(np.float32)
    y_train_scaled = scaler_y.fit_transform(y_train).astype(np.float32)
    X_val_scaled = scaler_X.transform(X_val).astype(np.float32)
    y_val_scaled = scaler_y.transform(y_val).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_scaled), torch.tensor(y_train_scaled)),
        batch_size=min(batch_size, len(X_train_scaled)), shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val_scaled), torch.tensor(y_val_scaled)),
        batch_size=min(batch_size, len(X_val_scaled)), shuffle=False,
    )

    model = HybridQNN(n_input=X_train_scaled.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    logs = {"epoch": [], "train_loss": [], "val_loss": [], "grad_norm": [], "grad_var": []}
    grad_snapshots = {}  # epoch -> flat gradient array (solo si capture_grad_snapshots)
    snapshot_epochs = {1, max(1, epochs // 2), epochs} if capture_grad_snapshots else set()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        last_grad_info = None
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            last_grad_info = capture_gradient_snapshot(model)  # ANTES de optimizer.step()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        train_loss /= len(train_loader.dataset)

        if last_grad_info is None:
            last_grad_info = {"norm": 0.0, "var": 0.0, "flat": np.array([])}

        if epoch in snapshot_epochs:
            grad_snapshots[epoch] = last_grad_info["flat"]

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                val_loss += criterion(model(bx), by).item() * bx.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        logs["epoch"].append(epoch)
        logs["train_loss"].append(train_loss)
        logs["val_loss"].append(val_loss)
        logs["grad_norm"].append(last_grad_info["norm"])
        logs["grad_var"].append(last_grad_info["var"])

    # NUEVO: Guardar modelo y scalers si se solicita
    if save_model_path is not None:
        save_model_path = Path(save_model_path)
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "scaler_X_mean": np.asarray(scaler_X.mean_, dtype=np.float64),
            "scaler_X_scale": np.asarray(scaler_X.scale_, dtype=np.float64),
            "scaler_y_mean": np.asarray(scaler_y.mean_, dtype=np.float64),
            "scaler_y_scale": np.asarray(scaler_y.scale_, dtype=np.float64),
        }, save_model_path)
        print(f"  Modelo y scalers guardados en {save_model_path}")

    return logs, grad_snapshots


def run_loco_all_folds(X, y, case_ids, seed, epochs, batch_size, lr, output_dir: Path,
                        checkpoint_path: Path = None, save_models: bool = False):
    """
    Rota sobre cada case_id unico dejandolo fuera como validacion
    (Leave-One-Case-Out real). Devuelve un resumen por fold y los
    snapshots de gradiente REALES del primer fold (para graficar).

    <<< CORRECCIN (checkpoint): cada fold se guarda en disco apenas
    termina (append a checkpoint_path), no solo al final de TODO el
    entrenamiento. Si el job se cae o choca con el limite de tiempo de
    Slurm, los folds ya completados NO se pierden. Al relanzar, los
    folds (seed, held_out_case) que ya aparecen en el checkpoint se
    saltan automaticamente.
    """
    unique_cases = sorted(np.unique(case_ids))
    
    if len(unique_cases) < 2:
        raise ValueError(f"Se necesitan al menos 2 casos para LOCO, se encontraron {len(unique_cases)}")
    
    fold_summaries = []
    grad_snapshots_first_fold = {}
    first_fold_case = None

    # <<< CORRECCIN (checkpoint): cargar folds ya completados, si existen
    already_done = set()
    if checkpoint_path is not None and checkpoint_path.exists():
        df_ckpt = pd.read_csv(checkpoint_path)
        already_done = set(zip(df_ckpt["seed"], df_ckpt["held_out_case"]))
        print(f"  Checkpoint encontrado: {len(already_done)} folds ya completados, se saltan.")

    for fold_idx, held_out_case in enumerate(tqdm(unique_cases, desc=f"LOCO (seed {seed})")):
        if (seed, held_out_case) in already_done:
            print(f"  [fold {fold_idx}] seed={seed} caso={held_out_case} ya en checkpoint, se salta.")
            continue

        train_mask = case_ids != held_out_case
        val_mask = case_ids == held_out_case

        X_train, y_train = X[train_mask], y[train_mask]
        X_val, y_val = X[val_mask], y[val_mask]

        # NUEVO: Construir ruta de guardado si save_models=True
        save_path = (output_dir / "modelos" / f"model_seed{seed}_case{held_out_case}.pt") if save_models else None

        is_first_fold = (fold_idx == 0)
        logs, grad_snapshots = run_loco_fold(
            X_train, y_train, X_val, y_val, seed, epochs, batch_size, lr,
            capture_grad_snapshots=is_first_fold,
            save_model_path=save_path,
        )

        if is_first_fold:
            grad_snapshots_first_fold = grad_snapshots
            first_fold_case = held_out_case

        fold_result = {
            "seed": seed,
            "held_out_case": held_out_case,
            "final_train_loss": logs["train_loss"][-1],
            "final_val_loss": logs["val_loss"][-1],
            "final_grad_norm": logs["grad_norm"][-1],
            "final_grad_var": logs["grad_var"][-1],
            "n_train_pairs": int(train_mask.sum()),
            "n_val_pairs": int(val_mask.sum()),
        }
        fold_summaries.append(fold_result)

        # <<< CORRECCIN (checkpoint): guardar ESTE fold de inmediato
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([fold_result]).to_csv(
                checkpoint_path, mode="a",
                header=not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0,
                index=False,
            )
            print(f"  [fold {fold_idx}] guardado en checkpoint: {checkpoint_path}")

    return fold_summaries, grad_snapshots_first_fold, first_fold_case


# ============================================================
# 5. GRFICAS (con datos reales, ttulos neutrales)
# ============================================================
def generate_plots(fold_summaries: list, grad_snapshots: dict, first_fold_case: str,
                    output_dir: Path):
    df_folds = pd.DataFrame(fold_summaries)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Prdida final por fold (train vs val), por semilla
    ax = axes[0, 0]
    for seed, group in df_folds.groupby("seed"):
        ax.plot(range(len(group)), group["final_train_loss"], "--", alpha=0.7, label=f"Train seed={seed}")
        ax.plot(range(len(group)), group["final_val_loss"], "-", label=f"Val (LOCO) seed={seed}")
    ax.set_xlabel("Fold (caso dejado fuera)")
    ax.set_ylabel("MSE final (normalizado)")
    ax.set_title("Prdida final por fold de LOCO")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Norma del gradiente final por fold
    ax = axes[0, 1]
    for seed, group in df_folds.groupby("seed"):
        ax.plot(range(len(group)), group["final_grad_norm"], label=f"Seed {seed}")
    ax.set_xlabel("Fold (caso dejado fuera)")
    ax.set_ylabel("Norma del gradiente (ltima poca)")
    ax.set_title("Norma del gradiente por fold")  # <-- ttulo neutral, sin conclusin adelantada
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    # 3. Varianza del gradiente final por fold
    ax = axes[1, 0]
    for seed, group in df_folds.groupby("seed"):
        ax.plot(range(len(group)), group["final_grad_var"], label=f"Seed {seed}")
    ax.set_xlabel("Fold (caso dejado fuera)")
    ax.set_ylabel("Varianza del gradiente (ltima poca)")
    ax.set_title("Varianza del gradiente por fold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    # 4. Distribucin REAL de gradientes (inicio/mitad/final), un solo
    #    fold, declarado explcitamente -- nada simulado.
    ax = axes[1, 1]
    colors = {"inicio": "tab:blue", "mitad": "tab:green", "final": "tab:red"}
    epochs_sorted = sorted(grad_snapshots.keys())
    labels = {}
    if len(epochs_sorted) >= 1:
        labels[epochs_sorted[0]] = "inicio"
    if len(epochs_sorted) >= 3:
        labels[epochs_sorted[1]] = "mitad"
    if len(epochs_sorted) >= 2:
        labels[epochs_sorted[-1]] = "final"

    any_data = False
    for ep, arr in grad_snapshots.items():
        if arr.size == 0:
            continue
        any_data = True
        label = labels.get(ep, f"epoch {ep}")
        ax.hist(arr, bins=30, alpha=0.5, label=f"{label} (poca {ep})",
                 color=colors.get(label, None))

    if not any_data:
        ax.text(0.5, 0.5, "Sin snapshots de gradiente capturados",
                 ha="center", va="center", transform=ax.transAxes)

    ax.set_xlabel("Valor del gradiente (elemento a elemento)")
    ax.set_ylabel("Frecuencia")
    ax.set_title(f"Distribucin REAL del gradiente\n(fold caso={first_fold_case}, datos reales, no simulados)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "fig_qnn_training.png", dpi=300)
    fig.savefig(output_dir / "fig_qnn_training.pdf")
    plt.close(fig)
    print(f"Grficas guardadas en {output_dir}/fig_qnn_training.png y .pdf")


# ============================================================
# 6. MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Entrenamiento del QNN con LOCO real")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--output_dir", type=str, default="./resultados_qnn")
    parser.add_argument("--diff_method", type=str, default="backprop",
                         choices=["adjoint", "parameter-shift", "backprop"])
    parser.add_argument("--device", type=str, default="default.qubit")
    parser.add_argument("--save_models", action="store_true",
                        help="Guarda state_dict y scalers de cada fold para el analisis de KL")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  ENTRENAMIENTO QNN HBRIDO CON LOCO REAL")
    print(f"  Arquitectura: Linear(35,8) -> circuito cuntico "
          f"({n_qubits} qubits, {n_layers} capas) -> Linear(1,1)")
    print(f"  diff_method={args.diff_method}  device={args.device}")
    print(f"  save_models={args.save_models}")
    print(f"  Leyendo: {args.csv}")
    print("=" * 60)

    global quantum_circuit
    quantum_circuit = build_quantum_circuit(args.diff_method, args.device)

    # CARGAR DATOS CRUDOS (sin escalar)
    X_raw, y_raw, case_ids = load_real_data(args.csv)

    all_fold_summaries = []
    grad_snapshots_to_plot = {}
    first_fold_case_to_plot = None

    for seed in args.seeds:
        print(f"\n--- LOCO con semilla {seed} ---")
        fold_summaries, grad_snapshots, first_fold_case = run_loco_all_folds(
            X_raw, y_raw, case_ids, seed, args.epochs, args.batch_size, args.lr, output_dir,
            checkpoint_path=output_dir / "resumen_loco_por_fold.csv",
            save_models=args.save_models,
        )
        all_fold_summaries.extend(fold_summaries)
        if seed == args.seeds[0]:
            grad_snapshots_to_plot = grad_snapshots
            first_fold_case_to_plot = first_fold_case

    # <<< CORRECCIN (checkpoint): el checkpoint en disco ya tiene TODOS
    # los folds acumulados (de esta corrida y de corridas previas que se
    # hayan cortado a medias) -- se usa como fuente de verdad final, en
    # vez de sobrescribir con solo los folds de esta ejecucin.
    checkpoint_path = output_dir / "resumen_loco_por_fold.csv"
    df_summary = pd.read_csv(checkpoint_path)

    print("\nResumen agregado (media  std sobre todos los folds y semillas, checkpoint completo):")
    print(f"  Folds completados: {len(df_summary)} / esperados: {len(args.seeds) * len(np.unique(case_ids))}")
    print(f"  final_val_loss:  {df_summary['final_val_loss'].mean():.4f}  {df_summary['final_val_loss'].std():.4f}")
    print(f"  final_grad_norm: {df_summary['final_grad_norm'].mean():.4e}  {df_summary['final_grad_norm'].std():.4e}")

    generate_plots(df_summary.to_dict("records"), grad_snapshots_to_plot, first_fold_case_to_plot, output_dir)

    with open(output_dir / "config_usada.json", "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print("\nPROCESO COMPLETADO.")
    print(f"  - resumen_loco_por_fold.csv: MSE train/val por cada fold real de LOCO")
    print(f"  - fig_qnn_training.png/pdf: grficas con datos 100% reales")
    print(f"  - config_usada.json: configuracin exacta de esta corrida")
    if args.save_models:
        print(f"  - modelos/: state_dict y scalers de cada fold (30 archivos .pt)")


if __name__ == "__main__":
    main()
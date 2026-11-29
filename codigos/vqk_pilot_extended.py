# -*- coding: utf-8 -*-
"""
vqk_pilot_extended.py  (v2)
Experimento VQK extendido: Escalar <Z0Z1>, Proyectado (Z + ZZ q<->k) e Hibrido,
contra baselines clasicos (lineal, productos cruzados q*k, MLP) y un control
cuantico sin ansatz.

Metricas: Pearson, Spearman, Sign Agreement (+ baseline trivial), AUC (y>0), tiempos.

Uso:
    python vqk_pilot_extended.py
    python vqk_pilot_extended.py --data ruta/dataset_random.pt --epochs 100 --n-samples 4000
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pennylane as qml
from pennylane import numpy as pnp          # numpy diferenciable (autograd)
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# ============================================================
# Configuracion
# ============================================================
BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
# Recomendado: dataset de muestreo ALEATORIO (resultado principal del paper).
# El estratificado infla las correlaciones; usarlo solo como robustez.
DATA_PATH = BASE_DIR / "resultados" / "ablation" / "dataset_v6_10c_0-1-2-3h.pt"
# Formato v6: {"random": [bloques], "stratified": [bloques], "meta": {...}}
# cada bloque = {case_id, head, q_raw (n,128), k_raw (n,128), classical_scores, fidelity, ...}
OUT_DIR = BASE_DIR / "resultados" / "vqk_extended"

# Claves posibles dentro del .pt (se usa la primera que exista)
X_KEYS = ["X_train", "features", "X"]
Y_KEYS = ["y_train", "scores", "y"]
GROUP_KEYS = ["case_id", "case_ids", "cases", "groups"]   # para split por caso

N_PCA = 4                    # componentes por vector (4 para q, 4 para k)
Q_COLS = None                # None = deteccion automatica (ver select_qk_columns)
K_COLS = None
N_QUBITS = 2 * N_PCA
Q_WIRES = list(range(N_PCA))
K_WIRES = list(range(N_PCA, N_QUBITS))

N_LAYERS = 2
N_SAMPLES = 4000             # 3200 train / 800 test, como el piloto del paper
# (TEST_FRAC ya no se usa: el tamano de test lo fija --n-folds)
N_EPOCHS = 100               # paper: 100 epocas Adam, lr=0.01
BATCH_SIZE = 64
LR = 0.01
N_FOLDS = 5                  # GroupKFold por caso: 10 casos -> 2 casos en test por pliegue
BASE_SEED = 42               # seed del pliegue f = BASE_SEED + f
RIDGE_ALPHA = 1.0
DATA_SUBSAMPLE_SEED = 0      # fija las filas usadas; las semillas varian split e init
SIGN_PRESERVING_ENCODING = True   # False = encoding original RY(a) (par, ciego al signo)

# ============================================================
# Dispositivo
# ============================================================
try:
    dev = qml.device("lightning.qubit", wires=N_QUBITS)
    DIFF_METHOD = "adjoint"          # mucho mas rapido que parameter-shift
except Exception:
    dev = qml.device("default.qubit", wires=N_QUBITS)
    DIFF_METHOD = "backprop"


# ============================================================
# Circuitos
# ============================================================
def ansatz(weights):
    """Hardware-efficient: capas de RY + anillo de CNOTs."""
    for layer in range(N_LAYERS):
        for j in range(N_QUBITS):
            qml.RY(weights[layer, j], wires=j)
        for j in range(N_QUBITS - 1):
            qml.CNOT(wires=[j, j + 1])
        qml.CNOT(wires=[N_QUBITS - 1, 0])


def observables(kind):
    if kind == "scalar":
        # Igual que el piloto del paper (ojo: Z0 y Z1 son ambos qubits de q)
        return [qml.PauliZ(0) @ qml.PauliZ(1)]
    singles = [qml.PauliZ(i) for i in range(N_QUBITS)]
    # Correladores cruzados q<->k: features bilineales con signo
    cross = [qml.PauliZ(i) @ qml.PauliZ(j) for i in Q_WIRES for j in K_WIRES]
    return singles + cross


def n_observables(kind):
    return 1 if kind == "scalar" else N_QUBITS + N_PCA * N_PCA


def make_circuit(kind, use_ansatz=True):
    @qml.qnode(dev, diff_method=DIFF_METHOD)
    def circuit(angles, weights):
        # angles: (B, N_QUBITS) -> parameter broadcasting sobre el batch.
        # OJO: RY(a)|0> da <Z> = cos(a), funcion PAR -> repite la ceguera al signo.
        # Con el desplazamiento pi/2: <Z> = -sin(a), IMPAR -> conserva el signo,
        # y <Z_i Z_j> = sin(a_i) sin(b_j) ~ q_i k_j (bilineal con signo).
        offset = np.pi / 2 if SIGN_PRESERVING_ENCODING else 0.0
        for i in range(N_QUBITS):
            qml.RY(angles[:, i] + offset, wires=i)
        if use_ansatz:
            ansatz(weights)
        return [qml.expval(o) for o in observables(kind)]
    return circuit


def q_features(circuit, angles, weights):
    """Devuelve (B, n_obs). Diferenciable si weights es pnp con requires_grad."""
    out = circuit(angles, weights)
    return pnp.stack(out, axis=1)


def extract_features(circuit, A, weights, chunk=512):
    """Features finales (sin gradiente) como numpy float."""
    w = pnp.array(weights, requires_grad=False)
    parts = []
    for s in range(0, len(A), chunk):
        a = pnp.array(A[s:s + chunk], requires_grad=False)
        parts.append(np.asarray(q_features(circuit, a, w), dtype=float))
    return np.vstack(parts)


# ============================================================
# Entrenamiento VQK (supervisado: MSE con readout lineal conjunto)
# ============================================================
def train_vqk(circuit, kind, A_tr, y_tr, rng):
    weights = pnp.array(rng.normal(0, 0.1, (N_LAYERS, N_QUBITS)), requires_grad=True)
    w_out = pnp.array(rng.normal(0, 0.1, n_observables(kind)), requires_grad=True)
    b_out = pnp.array(0.0, requires_grad=True)
    w_init = np.array(weights, dtype=float)

    opt = qml.AdamOptimizer(stepsize=LR)
    loss_hist = []
    for epoch in range(N_EPOCHS):
        idx = rng.permutation(len(A_tr))
        epoch_losses = []
        for s in range(0, len(idx), BATCH_SIZE):
            b = idx[s:s + BATCH_SIZE]
            A_b = pnp.array(A_tr[b], requires_grad=False)
            y_b = pnp.array(y_tr[b], requires_grad=False)

            def cost(w, wo, bo):
                f = q_features(circuit, A_b, w)
                pred = f @ wo + bo
                return pnp.mean((pred - y_b) ** 2)

            (weights, w_out, b_out), loss = opt.step_and_cost(cost, weights, w_out, b_out)
            epoch_losses.append(float(loss))
        loss_hist.append(float(np.mean(epoch_losses)))
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"      epoca {epoch + 1:3d}/{N_EPOCHS}  MSE={loss_hist[-1]:.4f}")

    delta = float(np.abs(np.array(weights, dtype=float) - w_init).max())
    if delta < 1e-8:
        warnings.warn("Los pesos del circuito NO cambiaron: el gradiente no esta fluyendo.")
    return weights, loss_hist, delta


# ============================================================
# Utilidades
# ============================================================
def pick(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def to_np(a):
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def select_qk_columns(n_cols):
    if Q_COLS is not None and K_COLS is not None:
        return list(Q_COLS), list(K_COLS)
    if n_cols == 2 * N_PCA:
        return list(range(N_PCA)), list(range(N_PCA, 2 * N_PCA))
    if n_cols >= 32:
        # Layout del dataset de ablacion (35 dims): [q_pca(16), k_pca(16), F, |q|, |k|]
        print(f"   [!] X tiene {n_cols} columnas; asumo layout [q_pca(16), k_pca(16), ...] "
              f"y tomo las primeras {N_PCA} de cada uno. Verificalo.")
        return list(range(N_PCA)), list(range(16, 16 + N_PCA))
    raise ValueError(f"No se reconoce el layout de X ({n_cols} columnas). Define Q_COLS y K_COLS.")


def load_v6(data, split, heads):
    """Concatena los bloques (caso, cabeza) del formato v6."""
    blocks = data[split]
    if heads is not None:
        blocks = [b for b in blocks if int(b["head"]) in heads]
    if not blocks:
        raise ValueError(f"No hay bloques para split={split}, heads={heads}")
    Q = np.concatenate([to_np(b["q_raw"]) for b in blocks]).astype(float)
    K = np.concatenate([to_np(b["k_raw"]) for b in blocks]).astype(float)
    y = np.concatenate([to_np(b["classical_scores"]) for b in blocks]).astype(float).ravel()
    fid = np.concatenate([to_np(b["fidelity"]) for b in blocks]).astype(float).ravel()
    groups = np.concatenate([[str(b["case_id"])] * len(to_np(b["classical_scores"]))
                             for b in blocks])
    head_arr = np.concatenate([[int(b["head"])] * len(to_np(b["classical_scores"]))
                               for b in blocks])
    return Q, K, y, fid, groups, head_arr


def pca_features(Q_tr, K_tr, Q_te, K_te, seed):
    """PCA separado para q y k, ajustado SOLO en train (sin fuga a test)."""
    pq = PCA(n_components=N_PCA, random_state=seed).fit(Q_tr)
    pk = PCA(n_components=N_PCA, random_state=seed).fit(K_tr)
    X_tr = np.hstack([pq.transform(Q_tr), pk.transform(K_tr)])
    X_te = np.hstack([pq.transform(Q_te), pk.transform(K_te)])
    ev = float(pq.explained_variance_ratio_.sum()), float(pk.explained_variance_ratio_.sum())
    return X_tr, X_te, ev


def to_angles(X_tr, X_te):
    """Escala ajustada en train -> angulos en (-pi/2, pi/2), sin ambiguedad periodica."""
    sc = StandardScaler().fit(X_tr)
    f = lambda X: (np.pi / 2) * np.tanh(sc.transform(X))
    return f(X_tr), f(X_te)


def cross_products(X):
    q, k = X[:, :N_PCA], X[:, N_PCA:]
    return np.einsum("ni,nj->nij", q, k).reshape(len(X), -1)


def ridge_predict(F_tr, y_tr, F_te):
    sc = StandardScaler().fit(F_tr)
    model = Ridge(alpha=RIDGE_ALPHA).fit(sc.transform(F_tr), y_tr)
    return model.predict(sc.transform(F_te))


def metrics(y, p):
    if np.std(p) < 1e-12:
        pear = spear = np.nan
    else:
        pear = pearsonr(y, p)[0]
        spear = spearmanr(y, p)[0]
    y_pos = (y > 0).astype(int)
    n_pos = int(y_pos.sum())
    auc = roc_auc_score(y_pos, p) if 0 < n_pos < len(y) else np.nan
    neg_rate = float(np.mean(y < 0))
    return {
        "pearson": pear,
        "spearman": spear,
        "sign_agreement": float(np.mean(np.sign(p) == np.sign(y))),
        "sign_baseline": max(neg_rate, 1 - neg_rate),   # "predecir siempre la clase mayoritaria"
        "auc_pos": auc,
        "n_pos_test": n_pos,
    }


# ============================================================
# Un pliegue completo
# ============================================================
def make_folds(n, groups, n_folds, seed):
    """GroupKFold por caso: cada caso queda en test exactamente una vez.
    Sin ids de caso: KFold aleatorio por par (con aviso en main)."""
    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups < n_folds:
            raise ValueError(f"Solo hay {n_groups} casos; usa --n-folds <= {n_groups}")
        return list(GroupKFold(n_splits=n_folds).split(np.zeros(n), groups=groups))
    return list(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(n)))


def run_fold(fold, seed, tr, te, Q, K, y, groups, fid=None):
    """Q, K: vectores crudos (o ya reducidos). El PCA se ajusta aqui, solo en train."""
    rng = np.random.default_rng(seed)
    test_cases = sorted(str(c) for c in set(groups[te])) if groups is not None else []
    if test_cases:
        print(f"   Casos en test: {test_cases}")

    if Q.shape[1] > N_PCA:
        X_tr, X_te, ev = pca_features(Q[tr], K[tr], Q[te], K[te], seed)
        print(f"   Varianza explicada PCA-{N_PCA}: q={ev[0]:.3f}  k={ev[1]:.3f}")
    else:
        X_tr, X_te = np.hstack([Q[tr], K[tr]]), np.hstack([Q[te], K[te]])
        ev = (np.nan, np.nan)
    # y estandarizado con estadisticas de train (MSE en escala estable)
    y_mu, y_sd = y[tr].mean(), y[tr].std() + 1e-12
    y_tr = (y[tr] - y_mu) / y_sd
    y_te_raw = y[te]
    unscale = lambda p: p * y_sd + y_mu    # para que el signo sea comparable

    A_tr, A_te = to_angles(X_tr, X_te)
    rows, case_rows = [], []
    g_te = groups[te] if groups is not None else None

    def record_raw(name, pred, t_train, extra=None, sign_na=False):
        # (a) metrica sobre todo el test del pliegue (2 casos mezclados)
        m = metrics(y_te_raw, pred)
        m.update({"modelo": name, "fold": fold, "seed": seed, "time_train_s": t_train,
                  "n_train": len(tr), "n_test": len(te), "test_cases": "|".join(test_cases),
                  "pca_var_q": ev[0], "pca_var_k": ev[1]})
        if sign_na:
            m["sign_agreement"] = np.nan    # la fidelidad es >= 0: el signo no aplica
        if extra:
            m.update(extra)
        rows.append(m)
        # (b) metrica DENTRO de cada caso de test (comparable con LOCO, n=10 para Wilcoxon)
        if g_te is not None:
            for c in test_cases:
                mask = g_te == c
                mc = metrics(y_te_raw[mask], pred[mask])
                if sign_na:
                    mc["sign_agreement"] = np.nan
                mc.update({"modelo": name, "case_id": c, "fold": fold, "seed": seed,
                           "n_test_case": int(mask.sum())})
                case_rows.append(mc)
            pc = [r["pearson"] for r in case_rows[-len(test_cases):]]
            extra_txt = "  por caso: " + " ".join(f"{p:.3f}" for p in pc)
        else:
            extra_txt = ""
        print(f"   {name:<42s} Pearson={m['pearson']:.4f}  Spearman={m['spearman']:.4f}{extra_txt}")

    def record(name, pred_std, t_train, extra=None):
        record_raw(name, unscale(pred_std), t_train, extra)

    # --- Referencia H1: fidelidad |<q|k>|^2 tal cual (sin entrenamiento, ciega al signo) ---
    if fid is not None:
        record_raw("Referencia: fidelidad |<q|k>|^2", fid[te], 0.0, sign_na=True)

    # --- Baselines clasicos ---
    t0 = time.time()
    record("Ridge PCA (lineal)", ridge_predict(X_tr, y_tr, X_te), time.time() - t0)

    t0 = time.time()
    F_tr = np.hstack([X_tr, cross_products(X_tr)])
    F_te = np.hstack([X_te, cross_products(X_te)])
    record("Ridge PCA + productos q_i*k_j", ridge_predict(F_tr, y_tr, F_te), time.time() - t0)

    t0 = time.time()
    sc = StandardScaler().fit(X_tr)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 128, 64), alpha=1e-4, learning_rate_init=1e-3,
                       max_iter=200, early_stopping=True, n_iter_no_change=15,
                       random_state=seed).fit(sc.transform(X_tr), y_tr)
    record("MLP PCA (~surrogate 4 PCA)", mlp.predict(sc.transform(X_te)), time.time() - t0)

    # --- Control cuantico: solo encoding + observables Z/ZZ (sin ansatz, sin entrenar) ---
    t0 = time.time()
    circ_ctrl = make_circuit("projected", use_ansatz=False)
    dummy_w = np.zeros((N_LAYERS, N_QUBITS))
    Q_tr = extract_features(circ_ctrl, A_tr, dummy_w)
    Q_te = extract_features(circ_ctrl, A_te, dummy_w)
    record("Control: encoding + ZZ q<->k (sin ansatz)", ridge_predict(Q_tr, y_tr, Q_te),
           time.time() - t0)

    # --- VQK escalar <Z0Z1> (configuracion del paper) ---
    print("   Entrenando VQK escalar...")
    t0 = time.time()
    circ_s = make_circuit("scalar")
    w_s, hist_s, d_s = train_vqk(circ_s, "scalar", A_tr, y_tr, rng)
    t_s = time.time() - t0
    S_tr = extract_features(circ_s, A_tr, w_s)
    S_te = extract_features(circ_s, A_te, w_s)
    record("VQK escalar <Z0Z1>", ridge_predict(S_tr, y_tr, S_te), t_s, {"max_dw": d_s})

    # --- VQK proyectado (Z_i + Z_i Z_j cruzados) ---
    print("   Entrenando VQK proyectado...")
    t0 = time.time()
    circ_p = make_circuit("projected")
    w_p, hist_p, d_p = train_vqk(circ_p, "projected", A_tr, y_tr, rng)
    t_p = time.time() - t0
    P_tr = extract_features(circ_p, A_tr, w_p)
    P_te = extract_features(circ_p, A_te, w_p)
    record("VQK proyectado (Z + ZZ q<->k)", ridge_predict(P_tr, y_tr, P_te), t_p, {"max_dw": d_p})

    # --- Hibrido: PCA + features del VQK proyectado ya entrenado ---
    t0 = time.time()
    H_tr, H_te = np.hstack([X_tr, P_tr]), np.hstack([X_te, P_te])
    record("Hibrido PCA + VQK proyectado", ridge_predict(H_tr, y_tr, H_te),
           t_p + time.time() - t0, {"max_dw": d_p})

    return rows, case_rows, {"scalar": hist_s, "projected": hist_p}


# ============================================================
# Wilcoxon pareado sobre metricas por caso (n = numero de casos)
# ============================================================
COMPARISONS = [
    # (modelo A, modelo B, pregunta)
    ("VQK proyectado (Z + ZZ q<->k)", "Control: encoding + ZZ q<->k (sin ansatz)",
     "El ansatz entrenado aporta sobre encoding+ZZ?"),
    ("VQK proyectado (Z + ZZ q<->k)", "VQK escalar <Z0Z1>",
     "Observables ZZ q<->k vs <Z0Z1> del paper"),
    ("Hibrido PCA + VQK proyectado", "MLP PCA (~surrogate 4 PCA)",
     "Hibrido vs surrogate clasico 4 PCA"),
    ("Hibrido PCA + VQK proyectado", "Ridge PCA (lineal)",
     "Features VQK sobre PCA lineal"),
    ("Hibrido PCA + VQK proyectado", "Ridge PCA + productos q_i*k_j",
     "Hibrido vs baseline bilineal clasico"),
    ("Control: encoding + ZZ q<->k (sin ansatz)", "Ridge PCA + productos q_i*k_j",
     "ZZ cuantico vs productos clasicos"),
]


def wilcoxon_table(case_df, metric_cols=("pearson", "spearman")):
    out = []
    piv = {m: case_df.pivot_table(index="case_id", columns="modelo", values=m)
           for m in metric_cols}
    for a, b, q in COMPARISONS:
        for m in metric_cols:
            P = piv[m]
            if a not in P or b not in P:
                continue
            d = (P[a] - P[b]).dropna()
            n = len(d)
            if n == 0:
                continue
            try:
                p = wilcoxon(d, alternative="two-sided").pvalue if n >= 2 and np.any(d != 0) else np.nan
            except ValueError:
                p = np.nan
            out.append({"A": a, "B": b, "pregunta": q, "metrica": m, "n_casos": n,
                        "media_A": P[a].mean(), "media_B": P[b].mean(),
                        "delta_medio": d.mean(), "delta_mediana": d.median(),
                        "A_gana": int((d > 0).sum()), "p_wilcoxon": p})
    return pd.DataFrame(out)


# ============================================================
# Main
# ============================================================
def main():
    global N_EPOCHS, N_SAMPLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--epochs", type=int, default=N_EPOCHS)
    ap.add_argument("--n-samples", type=int, default=N_SAMPLES)
    ap.add_argument("--n-folds", type=int, default=N_FOLDS)
    ap.add_argument("--split", choices=["random", "stratified"], default="random",
                    help="bloque de muestreo dentro del .pt v6")
    ap.add_argument("--heads", default="all", help="'all' o lista, p.ej. '0' o '0,2'")
    args = ap.parse_args()
    N_EPOCHS, N_SAMPLES = args.epochs, args.n_samples

    print(f"Dispositivo: {dev.name}  |  diff_method: {DIFF_METHOD}")
    if not args.data.exists():
        raise FileNotFoundError(f"No se encontro el dataset: {args.data}")
    if "stratified" in args.data.name:
        print("   [!] Dataset estratificado: las correlaciones salen infladas. "
              "Para el resultado principal usa el de muestreo aleatorio.")

    data = torch.load(args.data, map_location="cpu", weights_only=False)
    heads = None if args.heads == "all" else [int(h) for h in args.heads.split(",")]
    q_cols = k_cols = None
    head_arr = None

    if isinstance(data, dict) and args.split in data:
        # --- Formato v6: bloques por (caso, cabeza) con q/k crudos ---
        if args.split == "stratified":
            print("   [!] Split estratificado: las correlaciones salen infladas. "
                  "Para el resultado principal usa --split random.")
        Q_all, K_all, y_raw, fid_raw, groups_raw, head_raw = load_v6(data, args.split, heads)
    else:
        # --- Formato plano: X (N, d) con [q_pca, k_pca, ...] ---
        X_raw, y_raw = pick(data, X_KEYS), pick(data, Y_KEYS)
        if X_raw is None or y_raw is None:
            raise KeyError(f"No encontre X/y. Claves disponibles: {list(data.keys())}")
        X_raw, y_raw = to_np(X_raw).astype(float), to_np(y_raw).astype(float).ravel()
        groups_raw = pick(data, GROUP_KEYS)
        groups_raw = to_np(groups_raw).ravel() if groups_raw is not None else None
        q_cols, k_cols = select_qk_columns(X_raw.shape[1])
        Q_all, K_all = X_raw[:, q_cols], X_raw[:, k_cols]
        fid_raw, head_raw = None, None

    sub_rng = np.random.default_rng(DATA_SUBSAMPLE_SEED)
    n = min(N_SAMPLES, len(y_raw))
    sel = np.sort(sub_rng.choice(len(y_raw), size=n, replace=False))   # aleatorio, no [:n]
    Q, K, y = Q_all[sel], K_all[sel], y_raw[sel]
    fid = fid_raw[sel] if fid_raw is not None else None
    groups = groups_raw[sel] if groups_raw is not None else None
    if head_raw is not None:
        head_arr = head_raw[sel]

    print(f"Datos: {len(y)} pares (de {len(y_raw)}), q={Q.shape}, k={K.shape}, "
          f"% y<0 = {100 * np.mean(y < 0):.1f}%")
    if head_arr is not None:
        print(f"   Cabezas: {dict(zip(*np.unique(head_arr, return_counts=True)))}")
    if groups is None:
        print("   [!] No hay ids de caso en el .pt: split aleatorio por par "
              "(pares del mismo caso pueden quedar en train y test).")
    else:
        print(f"   GroupKFold por caso: {args.n_folds} pliegues, "
              f"{len(np.unique(groups))} casos (cada caso en test una vez).")

    args.out.mkdir(parents=True, exist_ok=True)
    folds = make_folds(len(y), groups, args.n_folds, BASE_SEED)
    all_rows, all_case_rows, histories = [], [], {}
    for fold, (tr, te) in enumerate(folds):
        seed = BASE_SEED + fold          # init del circuito/MLP distinta por pliegue
        print(f"\n=== Pliegue {fold + 1}/{len(folds)} (seed {seed}) | "
              f"train={len(tr)} test={len(te)} ===")
        rows, case_rows, hist = run_fold(fold, seed, tr, te, Q, K, y, groups, fid)
        all_rows.extend(rows)
        all_case_rows.extend(case_rows)
        histories[fold] = hist
        # guardado incremental: si el job se corta, no se pierden los pliegues terminados
        pd.DataFrame(all_rows).to_csv(args.out / "vqk_extended_per_fold.csv", index=False)
        if all_case_rows:
            pd.DataFrame(all_case_rows).to_csv(args.out / "vqk_extended_per_case.csv", index=False)
        (args.out / "loss_history.json").write_text(json.dumps(histories))

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out / "vqk_extended_per_fold.csv", index=False)

    cols = ["pearson", "spearman", "sign_agreement", "sign_baseline", "auc_pos", "time_train_s"]
    summary = df.groupby("modelo", sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(args.out / "vqk_extended_summary.csv")

    case_df = pd.DataFrame(all_case_rows)
    wil = None
    if len(case_df):
        case_df.to_csv(args.out / "vqk_extended_per_case.csv", index=False)
        ccols = ["pearson", "spearman", "sign_agreement", "auc_pos"]
        case_summary = case_df.groupby("modelo", sort=False)[ccols].agg(["mean", "std"])
        case_summary.to_csv(args.out / "vqk_extended_summary_per_case.csv")
        wil = wilcoxon_table(case_df)
        wil.to_csv(args.out / "vqk_extended_wilcoxon.csv", index=False)

    config = {
        "data": str(args.data), "split_sampling": args.split, "heads": args.heads,
        "n_samples": int(len(y)), "n_pca": N_PCA, "pca_fit": "train only, q y k por separado",
        "q_cols": q_cols, "k_cols": k_cols,
        "n_qubits": N_QUBITS, "n_layers": N_LAYERS, "epochs": N_EPOCHS, "batch_size": BATCH_SIZE,
        "lr": LR, "optimizer": "Adam", "ridge_alpha": RIDGE_ALPHA,
        "cv": f"GroupKFold({args.n_folds}) por case_id" if groups is not None
              else f"KFold({args.n_folds}) por par",
        "base_seed": BASE_SEED,
        "folds": [{"fold": f, "test_cases": sorted(str(c) for c in set(groups[te]))
                   if groups is not None else None, "n_train": int(len(tr)), "n_test": int(len(te))}
                  for f, (tr, te) in enumerate(folds)],
        "device": dev.name, "diff_method": DIFF_METHOD,
        "split": "group_by_case" if groups is not None else "random_pairs",
        "encoding": ("RY((pi/2)*tanh(z) + pi/2)" if SIGN_PRESERVING_ENCODING
                     else "RY((pi/2)*tanh(z))") + ", z estandarizado en train",
        "sign_preserving_encoding": SIGN_PRESERVING_ENCODING,
        "pennylane": qml.__version__,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    (args.out / "loss_history.json").write_text(json.dumps(histories))

    print("\n" + "=" * 70)
    print("RESUMEN (metrica sobre test del pliegue, media sobre pliegues)")
    print("=" * 70)
    print(df.groupby("modelo", sort=False)[cols].mean().round(4).to_string())
    if len(case_df):
        print("\n" + "=" * 70)
        print(f"RESUMEN POR CASO (metrica dentro de cada caso, n={case_df.case_id.nunique()}) "
              "<- reportar este")
        print("=" * 70)
        print(case_df.groupby("modelo", sort=False)[["pearson", "spearman"]]
              .agg(["mean", "std"]).round(4).to_string())
        print("\n" + "=" * 70)
        print("WILCOXON PAREADO POR CASO (bilateral)")
        print("=" * 70)
        if wil is not None and len(wil):
            show = wil[["pregunta", "metrica", "n_casos", "media_A", "media_B",
                        "delta_medio", "A_gana", "p_wilcoxon"]]
            print(show.round(4).to_string(index=False))
    print(f"\nResultados en: {args.out}")


if __name__ == "__main__":
    main()
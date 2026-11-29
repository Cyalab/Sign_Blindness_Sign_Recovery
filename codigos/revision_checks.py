# -*- coding: utf-8 -*-
"""
revision_checks.py
Controles pedidos en la revision del capitulo. Usa solo el dataset v6 (no necesita FLUX).

  Parte A  --kernels   (rapida, segundos)
      Kernels SIN entrenamiento como predictores del score s, por caso y cabeza:
        F_raw   = cos^2(theta) en vectores crudos 128-d   (fidelidad, par)
        cos_raw = cos(theta) con signo, 128-d             (control: misma normalizacion, CON signo)
        abs_raw = |cos(theta)|                            (control: magnitud sin signo)
        F_pca   = cos^2 en PCA-16 con UNA base compartida por q y k (lo que veria el circuito)
        cos_pca = cos con signo en la misma base PCA-16 compartida
      Reporta Pearson, Spearman y AUC(s>0) dentro de cada caso (media +- sd sobre 10 casos).
      Responde: la inversion se debe al SIGNO o a la NORMALIZACION?

  Parte B  --ablation  (lenta, conviene GPU)
      Ablacion del surrogate (misma arquitectura/protocolo que ablation_surrogate_v6.py, LOCO 10 casos)
      con cuatro versiones de la feature F:
        noF        : F = 0
        F_raw      : cos^2 en vectores crudos 128-d (lo reportado en la Tabla 3)
        F_pca      : cos^2 en PCA-16 con base compartida q/k ajustada en train (lo que veria el circuito)
        F_pca_shot : F_pca estimada con un swap test de N disparos (ruido binomial)
      Responde: la ganancia de F es informacion "cuantica" o es |s| filtrado
      (con F_raw y las normas, |s| = |q||k| sqrt(F) / sqrt(d) exactamente)?

  Parte C  --cis       (segundos)
      Intervalos de confianza al 95% (t de Student, n = casos) de los Delta clave del VQK extendido,
      a partir de los vqk_extended_per_case.csv. Sustituye "empata" por un IC.

Uso (desde la carpeta del proyecto):
    python codigos/revision_checks.py --kernels
    python codigos/revision_checks.py --cis
    python codigos/revision_checks.py --ablation --seeds 3      # en un nodo GPU (ver slurm_revision.sh)
Salidas en resultados/revision/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

BASE = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
DATA = BASE / "resultados" / "ablation" / "dataset_v6_10c_0-1-2-3h.pt"
OUT = BASE / "resultados" / "revision"
HEADS = [0, 1, 2, 3]
ALL_SEEDS = [42, 123, 456, 789, 1011]
D = 128


# ----------------------------------------------------------------------------- datos
def load_blocks(path, split="random"):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    blocks = []
    for b in d[split]:
        blocks.append({
            "case_id": str(b["case_id"]), "head": int(b["head"]),
            "q": np.asarray(b["q_raw"], dtype=np.float64),
            "k": np.asarray(b["k_raw"], dtype=np.float64),
            "s": np.asarray(b["classical_scores"], dtype=np.float64).ravel(),
            "F": np.asarray(b["fidelity"], dtype=np.float64).ravel(),
            "qn": np.asarray(b["q_norm"], dtype=np.float64).ravel(),
            "kn": np.asarray(b["k_norm"], dtype=np.float64).ravel(),
        })
    return blocks


def cos_rows(a, b):
    na = np.linalg.norm(a, axis=1) + 1e-12
    nb = np.linalg.norm(b, axis=1) + 1e-12
    return (a * b).sum(1) / (na * nb)


def safe_auc(y_pos, score):
    if 0 < y_pos.sum() < len(y_pos):
        return roc_auc_score(y_pos, score)
    return np.nan


# ----------------------------------------------------------------------------- Parte A
def part_kernels(blocks, out):
    rows = []
    for h in HEADS:
        hb = [b for b in blocks if b["head"] == h]
        for i, b in enumerate(hb):
            # PCA-16 global por cabeza ajustada SIN el caso (estilo LOCO) para F_pca / cos_pca
            tr = [x for j, x in enumerate(hb) if j != i]
            # UNA base PCA-16 compartida por q y k (como el circuito en annex_A_v3): el coseno solo
            # tiene sentido si ambos vectores se expresan en el mismo sistema de coordenadas
            pqk = PCA(16).fit(np.vstack([x["q"] for x in tr] + [x["k"] for x in tr]))
            cr = cos_rows(b["q"], b["k"])
            cp = cos_rows(pqk.transform(b["q"]), pqk.transform(b["k"]))
            kern = {"F_raw": cr ** 2, "cos_raw": cr, "abs_raw": np.abs(cr),
                    "F_pca": cp ** 2, "cos_pca": cp}
            s = b["s"]
            p_neg = float((s < 0).mean())
            for name, v in kern.items():
                r_abs = stats.pearsonr(v, np.abs(s))[0]
                rows.append({"head": h, "case_id": b["case_id"], "kernel": name,
                             "pearson": stats.pearsonr(v, s)[0],
                             "pearson_abs_s": r_abs,
                             "law_pred": (1 - 2 * p_neg) * r_abs,   # (2p+ - 1) r(F,|s|), p+ = 1 - p_neg
                             "p_neg": p_neg,
                             "spearman": stats.spearmanr(v, s)[0],
                             "auc_pos": safe_auc((s > 0).astype(int), v),
                             "n_pos": int((s > 0).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "kernels_per_case.csv", index=False)
    summ = df.groupby(["head", "kernel"], sort=False)[["pearson", "spearman", "auc_pos", "pearson_abs_s", "law_pred"]].agg(["mean", "std"])
    summ.to_csv(out / "kernels_summary.csv")
    pd.set_option("display.width", 160)
    print("\n=== PARTE A: kernels sin entrenamiento vs score s (media +- sd sobre casos) ===")
    print(summ.round(4).to_string())


# ----------------------------------------------------------------------------- Parte B
def part_ablation(blocks, out, seeds, shots, epochs_max):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dev}")

    class SurrogateMLP(nn.Module):           # identica a ablation_surrogate_v6.py
        def __init__(self, input_dim=35):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, x):
            return self.net(x).squeeze(-1)

    def train_eval(Xtr, ytr, Xte, yte, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        a, v, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, random_state=seed)
        T = lambda z: torch.tensor(z, dtype=torch.float32, device=dev)
        loader = DataLoader(TensorDataset(T(a), T(ya)), batch_size=256, shuffle=True)
        m = SurrogateMLP(Xtr.shape[1]).to(dev)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        lossf = nn.MSELoss()
        best, state, wait = np.inf, None, 0
        Xv, Yv = T(v), T(yv)
        for _ in range(epochs_max):
            m.train()
            for bx, by in loader:
                opt.zero_grad(); l = lossf(m(bx), by); l.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = lossf(m(Xv), Yv).item()
            if vl < best:
                best, wait = vl, 0
                state = {k_: t.clone() for k_, t in m.state_dict().items()}
            else:
                wait += 1
                if wait >= 15:
                    break
        m.load_state_dict(state); m.eval()
        with torch.no_grad():
            p = m(T(Xte)).cpu().numpy()
        return stats.pearsonr(p, yte)[0], stats.spearmanr(p, yte)[0]

    rng_shot = np.random.default_rng(2026)
    rows = []
    t0 = time.time()
    for h in HEADS:
        hb = [b for b in blocks if b["head"] == h]
        for i, te in enumerate(hb):
            tr = [x for j, x in enumerate(hb) if j != i]
            pq = PCA(16).fit(np.vstack([x["q"] for x in tr]))
            pk = PCA(16).fit(np.vstack([x["k"] for x in tr]))
            # base compartida SOLO para calcular F como lo haria el circuito
            pqk = PCA(16).fit(np.vstack([x["q"] for x in tr] + [x["k"] for x in tr]))

            def feats(bl, variant):
                qp, kp = pq.transform(bl["q"]), pk.transform(bl["k"])
                if variant == "noF":
                    F = np.zeros(len(bl["s"]))
                elif variant == "F_raw":
                    F = bl["F"]
                else:
                    F = cos_rows(pqk.transform(bl["q"]), pqk.transform(bl["k"])) ** 2
                    if variant == "F_pca_shot":
                        p0 = np.clip((1 + F) / 2, 0, 1)
                        F = 2 * rng_shot.binomial(shots, p0) / shots - 1
                return np.column_stack([qp, kp, F, bl["qn"], bl["kn"]])

            for variant in ["noF", "F_raw", "F_pca", "F_pca_shot"]:
                Xtr = np.vstack([feats(x, variant) for x in tr])
                ytr = np.concatenate([x["s"] for x in tr])
                Xte, yte = feats(te, variant), te["s"]
                sc = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
                res = [train_eval(Xtr_s, ytr, Xte_s, yte, sd) for sd in seeds]
                rows.append({"head": h, "case_id": te["case_id"], "variant": variant,
                             "pearson": float(np.mean([r[0] for r in res])),
                             "spearman": float(np.mean([r[1] for r in res]))})
            pd.DataFrame(rows).to_csv(out / "ablation_variants_per_case.csv", index=False)
            print(f"  head {h} caso {i + 1}/10 listo ({(time.time() - t0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    print("\n=== PARTE B: ablacion del surrogate (Pearson por caso, media sobre 10 casos) ===")
    print(df.groupby(["head", "variant"], sort=False)[["pearson", "spearman"]].mean().round(4).to_string())
    print("\nDelta vs noF (media, casos que gana, Wilcoxon p):")
    out_rows = []
    for h in HEADS:
        P = df[df["head"] == h].pivot_table(index="case_id", columns="variant", values="pearson")
        for v in ["F_raw", "F_pca", "F_pca_shot"]:
            dlt = (P[v] - P["noF"]).dropna()
            p = stats.wilcoxon(dlt).pvalue if np.any(dlt != 0) else np.nan
            out_rows.append({"head": h, "variant": v, "delta_pearson": dlt.mean(),
                             "wins": int((dlt > 0).sum()), "n": len(dlt), "p": p})
    W = pd.DataFrame(out_rows)
    W.to_csv(out / "ablation_variants_deltas.csv", index=False)
    print(W.round(4).to_string(index=False))


# ----------------------------------------------------------------------------- Parte C
def part_cis(out, root):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plot_vqk_results import load_heads
    comps = [("VQK proyectado (Z + ZZ q<->k)", "Control: encoding + ZZ q<->k (sin ansatz)", "VQK-P - CTRL"),
             ("VQK proyectado (Z + ZZ q<->k)", "VQK escalar <Z0Z1>", "VQK-P - VQK-S"),
             ("VQK proyectado (Z + ZZ q<->k)", "Ridge PCA + productos q_i*k_j", "VQK-P - RB"),
             ("Hibrido PCA + VQK proyectado", "MLP PCA (~surrogate 4 PCA)", "HYB - MLP")]
    rows = []
    for h, d in load_heads(root).items():
        pc = pd.read_csv(d / "vqk_extended_per_case.csv")
        for metric in ["pearson", "spearman", "auc_pos"]:
            if metric not in pc.columns:
                continue
            P = pc.pivot_table(index="case_id", columns="modelo", values=metric)
            for a, b, lab in comps:
                if a not in P or b not in P:
                    continue
                x = (P[a] - P[b]).dropna().values
                if len(x) < 2:
                    continue
                m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
                tq = stats.t.ppf(0.975, len(x) - 1)
                rows.append({"head": h, "metric": metric, "comparison": lab, "n": len(x),
                             "delta": m, "ci_low": m - tq * se, "ci_high": m + tq * se})
    df = pd.DataFrame(rows)
    df.to_csv(out / "vqk_delta_cis.csv", index=False)
    print("\n=== PARTE C: IC 95% de los Delta del VQK extendido ===")
    print(df.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--root", default=str(BASE / "resultados" / "vqk_extended" / "random"))
    ap.add_argument("--kernels", action="store_true")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--cis", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not (a.kernels or a.ablation or a.cis):
        ap.error("elige al menos una parte: --kernels, --ablation, --cis")
    blocks = load_blocks(a.data) if (a.kernels or a.ablation) else None
    if a.kernels:
        part_kernels(blocks, out)
    if a.cis:
        part_cis(out, a.root)
    if a.ablation:
        part_ablation(blocks, out, ALL_SEEDS[:a.seeds], a.shots, a.epochs)
    (out / "config_revision.json").write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    main()
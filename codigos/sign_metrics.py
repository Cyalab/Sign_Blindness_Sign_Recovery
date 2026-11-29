"""
sign_metrics.py
Recuperacion del signo en el experimento VQK extendido (cabezas con scores positivos).
 
Lee los vqk_extended_per_case.csv (misma seleccion de corridas que plot_vqk_results.py) y reporta,
por cabeza y modelo:
  - sign_acc  : acuerdo de signo medio por caso (sign(pred) == sign(s))
  - sign_base : acuerdo de signo de "predecir siempre la clase mayoritaria"
  - auc       : AUC para distinguir pares con s > 0 (media sobre casos con positivos y negativos)
  - n_cases   : casos con AUC valida;  n_pos : total de pares positivos en test
y Wilcoxon pareado sobre la AUC por caso para las comparaciones clave (Holm sobre todo).
 
Uso:
    python codigos/sign_metrics.py --root resultados/vqk_extended/random --out figuras
Salidas: figuras/sign_metrics_summary.csv y figuras/sign_metrics_wilcoxon.csv
"""
import argparse
import sys
from pathlib import Path
 
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
 
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_vqk_results import load_heads, holm  # noqa: E402
 
ABBR = {
    "MLP PCA (~surrogate 4 PCA)": "MLP",
    "Ridge PCA (lineal)": "RL",
    "Ridge PCA + productos q_i*k_j": "RB",
    "Hibrido PCA + VQK proyectado": "HYB",
    "VQK proyectado (Z + ZZ q<->k)": "VQK-P",
    "Control: encoding + ZZ q<->k (sin ansatz)": "CTRL",
    "VQK escalar <Z0Z1>": "VQK-S",
    "Referencia: fidelidad |<q|k>|^2": "F",
}
ORDER = ["MLP", "RL", "RB", "HYB", "VQK-P", "CTRL", "VQK-S", "F"]
COMP = [("VQK-P", "CTRL"), ("VQK-P", "VQK-S"), ("VQK-P", "RB"), ("HYB", "MLP"), ("VQK-P", "F")]
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="resultados/vqk_extended/random")
    ap.add_argument("--out", default="figuras")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
 
    heads = load_heads(a.root)
    summ, wil = [], []
    for h, d in heads.items():
        pc = pd.read_csv(d / "vqk_extended_per_case.csv")
        pc["m"] = pc["modelo"].map(ABBR)
        for m in ORDER:
            g = pc[pc.m == m]
            if g.empty:
                continue
            auc = g["auc_pos"].dropna()
            summ.append({
                "head": h, "model": m,
                "sign_acc": g["sign_agreement"].mean(),
                "sign_base": g["sign_baseline"].mean(),
                "auc_mean": auc.mean() if len(auc) else np.nan,
                "auc_sd": auc.std(ddof=1) if len(auc) > 1 else np.nan,
                "n_cases_auc": int(len(auc)),
                "n_pos_total": int(g["n_pos_test"].sum()),
            })
        P = pc.pivot_table(index="case_id", columns="m", values="auc_pos")
        for A, B in COMP:
            if A not in P or B not in P:
                continue
            diff = (P[A] - P[B]).dropna()
            p = wilcoxon(diff).pvalue if len(diff) >= 2 and np.any(diff != 0) else np.nan
            wil.append({"head": h, "A": A, "B": B, "n": len(diff), "delta_auc": diff.mean(),
                        "A_gana": int((diff > 0).sum()), "p": p})
 
    S = pd.DataFrame(summ)
    W = pd.DataFrame(wil)
    if len(W):
        W["p_holm"] = holm(W["p"].values)
    S.to_csv(out / "sign_metrics_summary.csv", index=False)
    W.to_csv(out / "sign_metrics_wilcoxon.csv", index=False)
 
    pd.set_option("display.width", 160)
    print("\n=== Acuerdo de signo y AUC(s>0) por cabeza (media sobre casos) ===")
    print(S.round(4).to_string(index=False))
    print("\n=== Wilcoxon pareado sobre AUC por caso (Holm sobre todas las filas) ===")
    print(W.round(4).to_string(index=False))
    print(f"\nCSV: {out / 'sign_metrics_summary.csv'} y {out / 'sign_metrics_wilcoxon.csv'}")
 
 
if __name__ == "__main__":
    main()
 
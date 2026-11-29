"""
plot_vqk_results.py
Figuras para la seccion 5.4 a partir de las carpetas que genera vqk_pilot_extended.py.
 
  Fig. A  curvas_aprendizaje   MSE de entrenamiento vs epoca (media +- banda sobre pliegues),
                               VQK escalar vs proyectado, un panel por cabeza.
  Fig. B  pearson_por_caso     Pearson por caso de cada modelo (puntos = casos, rombo = media),
                               un panel por cabeza.
  Fig. C  deltas_wilcoxon      Delta de Pearson por caso para las comparaciones clave,
                               con p de Wilcoxon corregido por Holm sobre todas las cabezas.
 
Uso:
    python plot_vqk_results.py --root resultados/vqk_extended/random --out figuras
Genera PDF (vectorial, para LaTeX) y PNG (vista rapida) de cada figura,
y holm_wilcoxon.csv con los p corregidos.
"""
import argparse
import glob
import json
import re
from pathlib import Path
 
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
 
# ------------------------------------------------------------------ estilo
# Paleta categorica validada (slots 1-3, seguros para daltonismo en todos los pares)
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
 
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300,
})
TEXTWIDTH_IN = 4.8   # ~12.2 cm, ancho de texto Springer LNCS/svmult
 
# Nombres cortos (en ingles, como el capitulo) y orden de presentacion
SHORT = {
    "MLP PCA (~surrogate 4 PCA)": "MLP (4 PCA)",
    "Ridge PCA + productos q_i*k_j": "Ridge + $q_ik_j$",
    "Ridge PCA (lineal)": "Ridge (linear)",
    "Hibrido PCA + VQK proyectado": "Hybrid PCA+VQK",
    "VQK proyectado (Z + ZZ q<->k)": "VQK projected",
    "Control: encoding + ZZ q<->k (sin ansatz)": "Control (no ansatz)",
    "VQK escalar <Z0Z1>": r"VQK scalar $\langle Z_0Z_1\rangle$",
    "Referencia: fidelidad |<q|k>|^2": "Fidelity $F$",
}
ORDER = list(SHORT.keys())
QUANTUM = {"Hibrido PCA + VQK proyectado", "VQK proyectado (Z + ZZ q<->k)",
           "Control: encoding + ZZ q<->k (sin ansatz)", "VQK escalar <Z0Z1>"}
 
COMPARISONS = [  # (A, B, etiqueta)
    ("VQK proyectado (Z + ZZ q<->k)", "Control: encoding + ZZ q<->k (sin ansatz)",
     "VQK proj. - control"),
    ("VQK proyectado (Z + ZZ q<->k)", "VQK escalar <Z0Z1>", "VQK proj. - VQK scalar"),
    ("VQK proyectado (Z + ZZ q<->k)", "Ridge PCA + productos q_i*k_j",
     "VQK proj. - Ridge+$q_ik_j$"),
    ("Hibrido PCA + VQK proyectado", "Ridge PCA (lineal)", "Hybrid - Ridge (linear)"),
    ("Hibrido PCA + VQK proyectado", "MLP PCA (~surrogate 4 PCA)", "Hybrid - MLP"),
]
 
 
def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out / name}.pdf / .png")
 
 
def _run_key(d):
    """Prioridad de una corrida: (epocas, n_samples, job_id). Gana la mayor.
    Asi una prueba de humo (p.ej. 2 epocas, 400 pares) nunca reemplaza a la corrida completa."""
    epochs = n_samples = -1
    cfg = d / "config.json"
    if cfg.exists():
        try:
            c = json.loads(cfg.read_text())
            epochs, n_samples = int(c.get("epochs", -1)), int(c.get("n_samples", -1))
        except Exception:
            pass
    m = re.search(r"_(\d+)$", d.name)
    return (epochs, n_samples, int(m.group(1)) if m else -1)
 
 
def load_heads(root):
    """Devuelve {head: carpeta}. Si hay varias corridas de una cabeza, usa la de mas epocas
    (y, a igualdad, mas pares y el job mas reciente) e imprime cuales se descartaron."""
    runs = {}
    for d in glob.glob(str(Path(root) / "head*_*")):
        d = Path(d)
        m = re.search(r"head(\d+)_", d.name)
        if m and (d / "vqk_extended_per_case.csv").exists():
            runs.setdefault(int(m.group(1)), []).append(d)
    if not runs:
        raise FileNotFoundError(f"No encontre carpetas head*_*/vqk_extended_per_case.csv en {root}")
    heads = {}
    for h in sorted(runs):
        cands = sorted(runs[h], key=_run_key, reverse=True)
        heads[h] = cands[0]
        ep, ns, _ = _run_key(cands[0])
        print(f"  Cabeza {h}: uso {cands[0].name} (epochs={ep}, n_samples={ns})")
        for d in cands[1:]:
            ep, ns, _ = _run_key(d)
            print(f"           descarto {d.name} (epochs={ep}, n_samples={ns})")
    return heads
 
 
def panel_grid(n, height_per_row=1.9):
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(TEXTWIDTH_IN, height_per_row * nrow + 0.3),
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat
 
 
# ------------------------------------------------------------------ Fig. A
def fig_learning_curves(heads, out):
    fig, axes = panel_grid(len(heads))
    for ax, (h, d) in zip(axes, heads.items()):
        hist = json.loads((d / "loss_history.json").read_text())
        for kind, color, label in [("scalar", C_ORANGE, r"VQK scalar $\langle Z_0Z_1\rangle$"),
                                   ("projected", C_BLUE, "VQK projected")]:
            curves = [np.asarray(v[kind]) for v in hist.values() if kind in v]
            if not curves:
                continue
            L = min(len(c) for c in curves)
            M = np.vstack([c[:L] for c in curves])
            ep = np.arange(1, L + 1)
            mu = M.mean(0)
            ax.fill_between(ep, M.min(0), M.max(0), color=color, alpha=0.15, lw=0)
            ax.plot(ep, mu, color=color, lw=1.6, label=label)
            ax.annotate(f"{mu[-1]:.2f}", (ep[-1], mu[-1]), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=6.5, color=INK2)
        ax.set_title(f"Head {h}", loc="left", color=INK)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training MSE (std. score)")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("VQK training curves (mean over 5 folds; band = min–max)",
                 x=0.01, ha="left", fontsize=8.5, color=INK)
    fig.tight_layout()
    save(fig, out, "figA_curvas_aprendizaje")
 
 
# ------------------------------------------------------------------ Fig. B
def fig_per_case(heads, out, metric="pearson"):
    fig, axes = panel_grid(len(heads), height_per_row=2.3)
    for i, (ax, (h, d)) in enumerate(zip(axes, heads.items())):
        pc = pd.read_csv(d / "vqk_extended_per_case.csv")
        # la fidelidad (r ~ -0.9) se omite: estira el eje y ya esta en la Tabla 2
        models = [m for m in ORDER if m in set(pc.modelo) and not m.startswith("Referencia")]
        for y, m in enumerate(models):
            v = pc.loc[pc.modelo == m, metric].dropna().values
            color = C_BLUE if m in QUANTUM else INK2
            ax.scatter(v, np.full(len(v), y) + np.random.default_rng(y).uniform(-0.12, 0.12, len(v)),
                       s=9, color=color, alpha=0.45, lw=0)
            ax.scatter([v.mean()], [y], marker="D", s=26, color=color,
                       edgecolor="white", linewidth=0.8, zorder=3)
            ax.text(1.04, y, f"{v.mean():.2f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=6.5, color=INK2)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([SHORT[m] for m in models] if i % 2 == 0 else [])
        ax.invert_yaxis()
        ax.axvline(0, color=MUTED, lw=0.6)
        lo = pc.loc[pc.modelo.isin(models), metric].min()
        ax.set_xlim(min(0.0, np.floor(lo * 10) / 10), 1.0)
        ax.set_xlabel(f"{metric.capitalize()} r (within case)")
        ax.set_title(f"Head {h}", loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Per-case score reconstruction (dots = 10 test cases; ? = mean; "
                 "blue = quantum, gray = classical)", x=0.01, ha="left", fontsize=8, color=INK)
    fig.tight_layout()
    save(fig, out, f"figB_{metric}_por_caso")
 
 
# ------------------------------------------------------------------ Fig. C
def holm(p):
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    m = len(pv)
    a = np.maximum.accumulate((m - np.arange(m)) * pv).clip(max=1)
    tmp = np.empty(m)
    tmp[idx] = a
    adj[ok] = tmp
    return adj
 
 
def wilcoxon_all(heads, metric="pearson"):
    rows = []
    for h, d in heads.items():
        pc = pd.read_csv(d / "vqk_extended_per_case.csv")
        P = pc.pivot_table(index="case_id", columns="modelo", values=metric)
        for a, b, lab in COMPARISONS:
            if a not in P or b not in P:
                continue
            diff = (P[a] - P[b]).dropna()
            p = wilcoxon(diff).pvalue if len(diff) >= 2 and np.any(diff != 0) else np.nan
            rows.append({"head": h, "comparacion": lab, "A": a, "B": b, "metrica": metric,
                         "n": len(diff), "delta_medio": diff.mean(), "A_gana": int((diff > 0).sum()),
                         "p": p, "diffs": diff.values})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].values)   # Holm sobre todas las cabezas y comparaciones
    return df
 
 
def fig_deltas(heads, out, metric="pearson"):
    df = wilcoxon_all(heads, metric)
    df.drop(columns="diffs").to_csv(out / f"holm_wilcoxon_{metric}.csv", index=False)
    labs = [lab for _, _, lab in COMPARISONS if lab in set(df.comparacion)]
    hs = list(heads)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH_IN, 0.28 * len(labs) * max(1, len(hs) / 1.5) + 1.0))
    offs = np.linspace(-0.27, 0.27, len(hs)) if len(hs) > 1 else [0.0]
    head_colors = [C_BLUE, C_ORANGE, C_AQUA, INK2]
    head_marks = ["o", "s", "^", "D"]
    for j, h in enumerate(hs):
        for i, lab in enumerate(labs):
            r = df[(df["head"] == h) & (df["comparacion"] == lab)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = i + offs[j]
            ax.scatter(r.diffs, np.full(len(r.diffs), y), s=6, color=head_colors[j % 4],
                       alpha=0.35, lw=0)
            sig = r.p_holm < 0.05
            ax.scatter([r.delta_medio], [y], marker=head_marks[j % 4], s=30,
                       facecolor=head_colors[j % 4] if sig else "white",
                       edgecolor=head_colors[j % 4], linewidth=1.2, zorder=3,
                       label=f"Head {h}" if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"? {metric.capitalize()} r per case (A - B)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker=head_marks[j % 4], ms=6, color=head_colors[j % 4],
                      label=f"Head {h}") for j, h in enumerate(hs)]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=len(hs), handletextpad=0.2, columnspacing=1.2)
    ax.set_title("Paired comparisons (small dots = cases; filled marker = Wilcoxon "
                 "p < 0.05 after Holm; hollow = n.s.)", loc="left", fontsize=7.5, color=INK)
    fig.tight_layout()
    save(fig, out, f"figC_deltas_{metric}")
    return df
 
 
# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="resultados/vqk_extended/random")
    ap.add_argument("--out", default="figuras")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    heads = load_heads(a.root)
    print(f"Cabezas encontradas: {list(heads)}")
    fig_learning_curves(heads, out)
    for metric in ("pearson", "spearman"):
        fig_per_case(heads, out, metric)
        df = fig_deltas(heads, out, metric)
    cols = ["head", "comparacion", "delta_medio", "A_gana", "n", "p", "p_holm"]
    print("\nWilcoxon (pearson) con correccion de Holm:")
    print(wilcoxon_all(heads, "pearson")[cols].round(4).to_string(index=False))
 
 
if __name__ == "__main__":
    main()
 
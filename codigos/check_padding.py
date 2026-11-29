# -*- coding: utf-8 -*-
"""
check_padding.py
Verifica cuanto del bloque img->txt corresponde a tokens de texto REALES vs RELLENO (padding)
del codificador T5 (512 posiciones), y si la ceguera al signo se mantiene solo con tokens reales.

Para cada caso y cabeza (0-3) calcula, sobre la matriz COMPLETA img x txt:
  - n_real: tokens de texto reales (incluye </s>) de los 512
  - % de scores negativos y Pearson/Spearman(F, s) en: todos | solo reales | solo padding

Uso (nodo con GPU, mismo entorno que ablation_surrogate_v6.py):
    python codigos/check_padding.py --max_cases 10
Salida: resultados/padding_check/padding_check.csv  (+ resumen en el log)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "codigos"))
from etapa_multihead_v2 import capture_real_qk_all_heads  # misma extraccion que Tablas 2-3

HEADS = [0, 1, 2, 3]
N_SUB = 200_000   # pares para Pearson/Spearman (Spearman sobre 2M pares es lento)


def stats_block(S, F, rng):
    s, f = S.ravel(), F.ravel()
    if len(s) == 0:
        return dict(n=0, pct_neg=np.nan, pearson=np.nan, spearman=np.nan, mean_s=np.nan)
    idx = rng.choice(len(s), size=min(N_SUB, len(s)), replace=False)
    return dict(n=int(len(s)), pct_neg=float(100 * (s < 0).mean()),
                pearson=float(stats.pearsonr(f[idx], s[idx])[0]),
                spearman=float(stats.spearmanr(f[idx], s[idx])[0]),
                mean_s=float(s.mean()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(BASE_DIR / "datos" / "dataset_musculoesqueletico_valido.csv"))
    ap.add_argument("--max_cases", type=int, default=10)
    ap.add_argument("--out", default=str(BASE_DIR / "resultados" / "padding_check"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.csv)
    case_ids = df["id"].tolist()[:a.max_cases]

    from diffusers import FluxPipeline
    mp = BASE_DIR / "modelos" / "flux1-schnell"
    pipe = FluxPipeline.from_pretrained(str(mp) if mp.exists() else "black-forest-labs/FLUX.1-schnell",
                                        torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()

    rows = []
    rng = np.random.default_rng(0)
    for ci, cid in enumerate(case_ids):
        row = df[df["id"] == cid].iloc[0]
        prompt = str(row.get("diagnostico", row.get("prompt", "radiografia")))
        seed = 42 + ci * 100                     # misma semilla que ablation_surrogate_v6
        Q, K, n_txt = capture_real_qk_all_heads(pipe, prompt, seed=seed)

        tok = pipe.tokenizer_2(prompt, padding="max_length", max_length=n_txt,
                               truncation=True, return_tensors="pt")
        mask = tok.attention_mask[0].bool().numpy()          # True = token real
        n_real = int(mask.sum())
        print(f"{cid}: {n_real}/{n_txt} tokens reales ({100 * n_real / n_txt:.1f}%)")

        d = Q.shape[-1]
        for h in HEADS:
            Qi = Q[n_txt:, h, :].numpy()
            Kt = K[:n_txt, h, :].numpy()
            S = Qi @ Kt.T / np.sqrt(d)
            cos = (Qi / np.linalg.norm(Qi, axis=1, keepdims=True)) @ \
                  (Kt / np.linalg.norm(Kt, axis=1, keepdims=True)).T
            F = cos ** 2
            for name, cols in [("all", np.ones(n_txt, bool)), ("real", mask), ("padding", ~mask)]:
                r = stats_block(S[:, cols], F[:, cols], rng)
                r.update(case_id=cid, head=h, subset=name, n_real=n_real, n_txt=n_txt)
                rows.append(r)
        pd.DataFrame(rows).to_csv(out / "padding_check.csv", index=False)

    res = pd.DataFrame(rows)
    print("\n=== Media sobre casos (por cabeza y subconjunto) ===")
    print(res.groupby(["head", "subset"])[["pct_neg", "pearson", "spearman", "mean_s"]]
          .mean().round(4).to_string())
    print(f"\nTokens reales: media {res.n_real.mean():.1f} de {res.n_txt.iloc[0]}")
    print(f"CSV: {out / 'padding_check.csv'}")


if __name__ == "__main__":
    main()
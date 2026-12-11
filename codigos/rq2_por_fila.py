# -*- coding: utf-8 -*-
"""
rq2_por_fila.py - correlacion F vs S DENTRO de cada fila (por query de imagen)
=============================================================================
Respuesta a la prerevision M3 (10 dic 2026). Solo ASCII.

La r(F,S) de la Tabla 3 y de signo_fp32.csv junta pares de filas distintas,
asi que incluye el desplazamiento por fila o_i, que el softmax ignora.
Aqui se mide lo que el softmax si usa: el orden DENTRO de cada fila.

Entrada: resultados/captura_revision/<dtype>/<grupo>/<id>.pt  (las mismas
         capturas densas que usa analisis_revision.py)
Salida : resultados/analisis_revision/rq2_por_fila_<dtype>.csv
         una fila por prompt / bloque / paso / cabeza, con:
  spearman_fila_F_S      media sobre queries de Spearman(F_i., S_i.)
  mediana_fila_F_S       mediana de lo mismo
  pct_filas_neg          % de queries con Spearman(F,S) < 0
  spearman_fila_cos_S    control: coseno con signo (deberia ser ~ +1)
  spearman_fila_Fc_S     F tras centrar la fila (k -> k - media(k));
                         el orden de S dentro de la fila no cambia al centrar
  pearson_global_F_S     el valor agrupado de antes, para comparar

Uso:  python codigos/rq2_por_fila.py --base $BASE --dtype fp32 \
          --groups casos,coco_en,coco_es
Todas las cabezas y todos los bloques/pasos capturados (0, 9, 18).
=============================================================================
"""
import argparse, math
from pathlib import Path

import pandas as pd
import torch

N_TXT = 512


def rowwise_spearman(x, y):
    """Spearman por fila (filas = queries de imagen). x, y: (L_img, n)."""
    rx = x.argsort(dim=1).argsort(dim=1).double()
    ry = y.argsort(dim=1).argsort(dim=1).double()
    rx = rx - rx.mean(1, keepdim=True)
    ry = ry - ry.mean(1, keepdim=True)
    return (rx * ry).sum(1) / (rx.norm(dim=1) * ry.norm(dim=1) + 1e-30)


def pearson(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def cos_and_F(Q, K):
    dot = Q @ K.T
    cos = dot / (Q.norm(dim=1, keepdim=True) * K.norm(dim=1, keepdim=True).T + 1e-30)
    return dot / math.sqrt(Q.shape[-1]), cos, cos ** 2


def analyze_prompt(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    meta, qk = d["meta"], d["qk"]
    n = int(meta["n_tokens_reales"])
    base = dict(grupo=meta["grupo"], prompt_id=meta["prompt_id"], dtype=meta["dtype"])
    rows = []
    for (b, step), t in sorted(qk.items()):
        Qall = t["q"].float()[:, N_TXT:, :]   # (H, L_img, d)
        Kall = t["k"].float()[:, :n, :]        # (H, n, d) solo tokens reales
        for h in range(Qall.shape[0]):
            Q, K = Qall[h], Kall[h]
            S, cos, F = cos_and_F(Q, K)
            sp_F = rowwise_spearman(F, S)
            sp_cos = rowwise_spearman(cos, S)
            Kc = K - K.mean(0, keepdim=True)
            _, _, Fc = cos_and_F(Q, Kc)
            sp_Fc = rowwise_spearman(Fc, S)
            rows.append(dict(base, bloque=b, paso=step, cabeza=h, n_texto=n,
                             spearman_fila_F_S=float(sp_F.mean()),
                             mediana_fila_F_S=float(sp_F.median()),
                             pct_filas_neg=float((sp_F < 0).double().mean() * 100),
                             spearman_fila_cos_S=float(sp_cos.mean()),
                             spearman_fila_Fc_S=float(sp_Fc.mean()),
                             pearson_global_F_S=pearson(F, S)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--groups", default="casos,coco_en,coco_es")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    cap = args.base / "resultados" / "captura_revision"
    out_dir = args.base / "resultados" / "analisis_revision"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in args.groups.split(","):
        for f in sorted((cap / args.dtype / g).glob("*.pt")):
            print("analizando", f.relative_to(cap), flush=True)
            rows += analyze_prompt(f)
    df = pd.DataFrame(rows)
    out = out_dir / f"rq2_por_fila_{args.dtype}.csv"
    df.to_csv(out, index=False)
    print("guardado", out, len(df), "filas", flush=True)
    # resumen en el log: grupo x bloque, promedio sobre pasos, cabezas y prompts
    cols = ["spearman_fila_F_S", "pct_filas_neg", "spearman_fila_cos_S",
            "spearman_fila_Fc_S", "pearson_global_F_S"]
    print(df.groupby(["grupo", "bloque"])[cols].mean().round(3).to_string())
    print(df[df.bloque == 0].groupby(["grupo", "cabeza"])[cols].mean()
          .round(3).head(8).to_string())


if __name__ == "__main__":
    main()

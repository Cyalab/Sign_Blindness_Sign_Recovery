# -*- coding: utf-8 -*-
"""
analisis_revision.py - analisis de las capturas de captura_revision.py
=============================================================================
BORRADOR para revision de la autora (4 dic 2026). Solo ASCII.

Entrada: resultados/captura_revision/<dtype>/<grupo>/<id>.pt
Salida : resultados/analisis_revision/*.csv  (una fila por prompt/bloque/paso/cabeza)

Logits imagen->texto (solo tokens de texto reales):
    S = Q_img K_txt^T / sqrt(d),  cos = <q,k>/(|q||k|),  F = cos^2

R6  signo.csv       : todas las cabezas, bloques y pasos: % de S<0 y r(F,S).
R2  centrado.csv    : k -> k - media(k) (equivale a centrar cada fila de S):
                      % negativos y r(F_c, S_c) antes/despues.
R5  bases.csv       : r(cos_base, S) y acuerdo de signo con 3 bases de 16 dims:
                      PCA de varianza (q y k compartida, como el capitulo),
                      base de covarianza cruzada (segundos momentos de q y k, ver crosscov_basis),
                      PCA ajustada ANTES de RoPE aplicada a los vectores con RoPE.
R3/R4 kernels.csv   : por variante de kernel f, softmax(alpha*f) vs softmax(S) por fila:
                      KL, Jensen-Shannon, variacion total, Spearman por fila,
                      solape top-k y masa de atencion recuperada; alpha ajustado
                      (beta no cambia el softmax de una fila: se omite).
                      Variantes: F crudo, F PCA-16, F PCA-16 + 1000 disparos,
                      solapamiento con signo (tipo Hadamard) PCA-16 + disparos x normas,
                      aumento con constante (PCA-16).
R11 sinks.csv       : masa de atencion del primer y del ultimo token real;
                      % negativos y r(F,S) sin esos dos tokens.
R11 precision.csv   : bf16 vs fp32 del mismo prompt: cambios de signo de S
                      (todos los pares y el 1% con |S| mas pequeno).
=============================================================================
"""
import argparse, math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

N_TXT = 512
PCA_K = 16
SHOTS = 1000
TOPK = 10
ALPHAS = np.concatenate([-np.logspace(-1, 3, 25)[::-1], np.logspace(-1, 3, 25)])


# ---------------------------------------------------------------------------
def pearson(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def rowwise_spearman(x, y):
    """Spearman por fila (filas = queries de imagen)."""
    rx = x.argsort(dim=1).argsort(dim=1).double()
    ry = y.argsort(dim=1).argsort(dim=1).double()
    rx = rx - rx.mean(1, keepdim=True); ry = ry - ry.mean(1, keepdim=True)
    return (rx * ry).sum(1) / (rx.norm(dim=1) * ry.norm(dim=1) + 1e-30)


def logits(Q, K):
    """Q (L_img, d), K (n, d) -> S, cos, F."""
    d = Q.shape[-1]
    dot = Q @ K.T
    nq = Q.norm(dim=1, keepdim=True); nk = K.norm(dim=1, keepdim=True)
    cos = dot / (nq * nk.T + 1e-30)
    return dot / math.sqrt(d), cos, cos ** 2


def pca_basis(X, k=PCA_K):
    mu = X.mean(0, keepdim=True)
    _, _, Vt = torch.linalg.svd(X - mu, full_matrices=False)
    return mu, Vt[:k].T                                   # proyeccion: (X-mu) @ U


def crosscov_basis(Q, K, k=PCA_K):
    """Base que conserva los productos q.k: las q y las k no vienen en pares, asi que
    se usa el producto simetrizado de sus segundos momentos, M = (Cq Ck + Ck Cq)/2,
    con Cq = Q^T Q / Nq y Ck = K^T K / Nk; se toman los 16 vectores propios con |lambda| mayor."""
    Cq = Q.T @ Q / Q.shape[0]
    Ck = K.T @ K / K.shape[0]
    M = 0.5 * (Cq @ Ck + Ck @ Cq)
    w, V = torch.linalg.eigh(M)
    idx = w.abs().argsort(descending=True)[:k]
    return torch.zeros(1, Q.shape[1], dtype=Q.dtype), V[:, idx]


def project(X, basis):
    mu, U = basis
    return (X - mu) @ U


def shots_estimate(p, rng, shots=SHOTS):
    """p = probabilidad de medir 0; devuelve 2*p_hat - 1."""
    p = np.clip(p, 0.0, 1.0)
    return torch.from_numpy(2.0 * rng.binomial(shots, p) / shots - 1.0)


def softmax_rows(z):
    return torch.softmax(z.double(), dim=1)


def row_metrics(P, f, S, alpha):
    Qd = softmax_rows(alpha * f)
    eps = 1e-30
    kl = (P * (torch.log(P + eps) - torch.log(Qd + eps))).sum(1)
    M = 0.5 * (P + Qd)
    js = 0.5 * (P * (torch.log(P + eps) - torch.log(M + eps))).sum(1) + \
         0.5 * (Qd * (torch.log(Qd + eps) - torch.log(M + eps))).sum(1)
    tv = 0.5 * (P - Qd).abs().sum(1)
    k = min(TOPK, S.shape[1])
    top_s = S.topk(k, dim=1).indices
    top_f = (alpha * f).topk(k, dim=1).indices
    overlap = torch.tensor([len(set(a.tolist()) & set(b.tolist())) / k
                            for a, b in zip(top_s, top_f)])
    mass_f = P.gather(1, top_f).sum(1); mass_s = P.gather(1, top_s).sum(1)
    sp = rowwise_spearman(alpha * f, S) if alpha != 0 else torch.zeros(S.shape[0])
    return dict(kl=float(kl.mean()), js=float(js.mean()), tv=float(tv.mean()),
                spearman_fila=float(sp.mean()), topk_solape=float(overlap.mean()),
                masa_recuperada=float((mass_f / mass_s).mean()))


def fit_alpha(P, f, rows):
    best, best_kl = 1.0, float("inf")
    Pr, fr = P[rows], f[rows]
    for a in ALPHAS:
        Qd = softmax_rows(a * fr)
        kl = float((Pr * (torch.log(Pr + 1e-30) - torch.log(Qd + 1e-30))).sum(1).mean())
        if kl < best_kl:
            best, best_kl = float(a), kl
    return best


# ---------------------------------------------------------------------------
def analyze_prompt(path, heads_detail, rng):
    d = torch.load(path, map_location="cpu", weights_only=False)
    meta, qk, pre = d["meta"], d["qk"], d["qk_pre_rope"]
    n = int(meta["n_tokens_reales"])
    base = dict(grupo=meta["grupo"], prompt_id=meta["prompt_id"], dtype=meta["dtype"])
    out = {k: [] for k in ("signo", "centrado", "bases", "kernels", "sinks")}

    for (b, step), t in sorted(qk.items()):
        Qall = t["q"].float()[:, N_TXT:, :]          # (H, L_img, d)
        Kall = t["k"].float()[:, :n, :]               # (H, n, d)
        H = Qall.shape[0]
        for h in range(H):
            S, cos, F = logits(Qall[h], Kall[h])
            out["signo"].append(dict(base, bloque=b, paso=step, cabeza=h,
                                     pct_neg=float((S < 0).float().mean() * 100),
                                     r_F_S=pearson(F, S), r_cos_S=pearson(cos, S)))
            if b != 0 or h not in heads_detail:
                continue
            row = dict(base, bloque=b, paso=step, cabeza=h)
            Q, K = Qall[h], Kall[h]

            # R2: centrado de las k (= centrar cada fila de S)
            Kc = K - K.mean(0, keepdim=True)
            Sc, _, Fc = logits(Q, Kc)
            out["centrado"].append(dict(row, pct_neg=float((S < 0).float().mean() * 100),
                                        pct_neg_centrado=float((Sc < 0).float().mean() * 100),
                                        r_F_S=pearson(F, S), r_Fc_Sc=pearson(Fc, Sc),
                                        r_Fc_S=pearson(Fc, S)))

            # R5: bases de 16 dimensiones
            X = torch.cat([Q, K], 0)
            bases = {"pca_varianza": pca_basis(X), "covarianza_cruzada": crosscov_basis(Q, K)}
            if (b, step) in pre:
                Xp = torch.cat([pre[(b, step)]["q"].float()[h, N_TXT:, :],
                                pre[(b, step)]["k"].float()[h, :n, :]], 0)
                bases["pca_antes_rope"] = pca_basis(Xp)
            for name, B in bases.items():
                _, cb, _ = logits(project(Q, B), project(K, B))
                out["bases"].append(dict(row, base=name, r_cos_S=pearson(cb, S),
                                         acuerdo_signo=float(((cb > 0) == (S > 0)).float().mean())))

            # R3/R4: kernels contra la atencion clasica, por fila
            P = softmax_rows(S)
            qp, kp = project(Q, bases["pca_varianza"]), project(K, bases["pca_varianza"])
            _, cos_p, F_p = logits(qp, kp)
            F_shots = shots_estimate(((1 + F_p) / 2).numpy(), rng)
            cos_shots = shots_estimate(((1 + cos_p) / 2).numpy(), rng)
            signed = cos_shots * (Q.norm(dim=1, keepdim=True) * K.norm(dim=1, keepdim=True).T) / math.sqrt(Q.shape[1])
            c2 = float((qp @ kp.T).abs().max()) * 1.01
            qa = torch.cat([qp, torch.full((qp.shape[0], 1), math.sqrt(c2))], 1)
            ka = torch.cat([kp, torch.full((kp.shape[0], 1), math.sqrt(c2))], 1)
            _, _, F_aug = logits(qa, ka)
            variants = {"F_crudo": F, "F_pca16": F_p, "F_pca16_disparos": F_shots,
                        "con_signo_pca16_disparos": signed, "aumento_constante_pca16": F_aug}
            rows = torch.from_numpy(rng.choice(S.shape[0], size=min(256, S.shape[0]), replace=False))
            for name, f in variants.items():
                f = f.double()
                a = fit_alpha(P, f, rows)
                out["kernels"].append(dict(row, kernel=name, alpha=a, **row_metrics(P, f, S, a)))

            # R11: tokens sumidero (primer y ultimo token real)
            colmass = P.mean(0)
            keep = torch.ones(n, dtype=torch.bool); keep[0] = False; keep[n - 1] = False
            out["sinks"].append(dict(row, masa_primero=float(colmass[0]), masa_ultimo=float(colmass[n - 1]),
                                     masa_uniforme=1.0 / n,
                                     pct_neg_sin_sinks=float((S[:, keep] < 0).float().mean() * 100),
                                     r_F_S_sin_sinks=pearson(F[:, keep], S[:, keep])))
    return out


def compare_precision(f32, f16, heads_detail):
    a = torch.load(f32, map_location="cpu", weights_only=False)
    b = torch.load(f16, map_location="cpu", weights_only=False)
    n = int(a["meta"]["n_tokens_reales"])
    rows = []
    for key in sorted(a["qk"]):
        if key[0] != 0 or key not in b["qk"]:
            continue
        for h in heads_detail:
            S32, _, _ = logits(a["qk"][key]["q"].float()[h, N_TXT:], a["qk"][key]["k"].float()[h, :n])
            S16, _, _ = logits(b["qk"][key]["q"].float()[h, N_TXT:], b["qk"][key]["k"].float()[h, :n])
            flip = (S32 > 0) != (S16 > 0)
            small = S32.abs() <= S32.abs().flatten().quantile(0.01) if S32.numel() < 2**24 else \
                    S32.abs() <= np.quantile(S32.abs().numpy().ravel(), 0.01)
            rows.append(dict(prompt_id=a["meta"]["prompt_id"], bloque=key[0], paso=key[1], cabeza=h,
                             pct_cambio_signo=float(flip.float().mean() * 100),
                             pct_cambio_signo_1pct_menor=float(flip[small].float().mean() * 100),
                             pct_neg_fp32=float((S32 < 0).float().mean() * 100),
                             pct_neg_bf16=float((S16 < 0).float().mean() * 100),
                             r_S32_S16=pearson(S32, S16)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--groups", default="casos,coco_en,coco_es")
    ap.add_argument("--heads-detail", default="0,1,2,3")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    heads = [int(h) for h in args.heads_detail.split(",")]
    cap = args.base / "resultados" / "captura_revision"
    out_dir = args.base / "resultados" / "analisis_revision"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    tables = {k: [] for k in ("signo", "centrado", "bases", "kernels", "sinks")}
    for g in args.groups.split(","):
        for f in sorted((cap / args.dtype / g).glob("*.pt")):
            print("analizando", f.relative_to(cap), flush=True)
            res = analyze_prompt(f, heads, rng)
            for k in tables:
                tables[k] += res[k]
    for k, rows in tables.items():
        pd.DataFrame(rows).to_csv(out_dir / f"{k}_{args.dtype}.csv", index=False)
        print("guardado", k, len(rows), "filas", flush=True)

    prec = []
    for f in sorted((cap / "bf16" / "casos").glob("*.pt")):
        g = cap / "fp32" / "casos" / f.name
        if g.exists():
            prec += compare_precision(g, f, heads)
    if prec:
        pd.DataFrame(prec).to_csv(out_dir / "precision_bf16_vs_fp32.csv", index=False)
        print("guardado precision", len(prec), "filas")


if __name__ == "__main__":
    main()

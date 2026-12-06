r"""
offset_check.py - common offset of the image->text logits per block (revision, R2/R6)

Decomposes each logit of a row into a row offset and a content term:
    s_ij = q_i . kbar / sqrt(d)  +  q_i . (k_j - kbar) / sqrt(d)
           \_____ o_i ________/     \________ c_ij __________/
(kbar = mean of the real text keys). The softmax ignores o_i.

Input : resultados/captura_revision/<dtype>/<grupo>/<id>.pt (captura_revision.py)
Output: resultados/analisis_revision/offset_<dtype>.csv, one row per prompt/block/step/head:
  pct_neg        % of logits < 0
  kbar_frac      ||kbar||^2 / mean ||k_j||^2  (weight of the common key direction)
  pct_q_contra   % of image queries with q_i . kbar < 0
  offset_share   E[o_i^2] / E[s_ij^2]  (share of the logit energy due to the row offset)
  z_offset       mean_i |o_i| / std_j(c_ij)  (row offset in units of the content spread)

Usage: python codigos/offset_check.py --base <project root> --dtype fp32 --groups casos
"""
import argparse, math
from pathlib import Path

import pandas as pd
import torch

N_TXT = 512


def metrics(Q, K):
    """Q (L_img, d), K (n, d) real text keys."""
    d = Q.shape[1]
    kbar = K.mean(0)
    S = Q @ K.T / math.sqrt(d)
    o = (Q @ kbar) / math.sqrt(d)                 # (L_img,)
    C = S - o[:, None]                            # content term
    return dict(
        pct_neg=float((S < 0).float().mean() * 100),
        kbar_frac=float(kbar.pow(2).sum() / K.pow(2).sum(1).mean()),
        pct_q_contra=float((o < 0).float().mean() * 100),
        offset_share=float(o.pow(2).mean() / S.pow(2).mean()),
        z_offset=float((o.abs() / (C.std(1) + 1e-30)).mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--groups", default="casos")
    args = ap.parse_args()
    cap = args.base / "resultados" / "captura_revision" / args.dtype
    rows = []
    for g in args.groups.split(","):
        for f in sorted((cap / g).glob("*.pt")):
            dd = torch.load(f, map_location="cpu", weights_only=False)
            meta, n = dd["meta"], int(dd["meta"]["n_tokens_reales"])
            for (b, step), t in sorted(dd["qk"].items()):
                Qall = t["q"].float()[:, N_TXT:, :]
                Kall = t["k"].float()[:, :n, :]
                for h in range(Qall.shape[0]):
                    rows.append(dict(grupo=meta["grupo"], prompt_id=meta["prompt_id"], bloque=b,
                                     paso=step, cabeza=h, **metrics(Qall[h], Kall[h])))
            print(f"{g}/{f.stem}: ok", flush=True)
    out = args.base / "resultados" / "analisis_revision" / f"offset_{args.dtype}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    cols = ["pct_neg", "kbar_frac", "pct_q_contra", "offset_share", "z_offset"]
    print(df.groupby(["grupo", "bloque"])[cols].mean().round(3).to_string())
    print(df.groupby(["grupo", "bloque", "paso"])[cols].mean().round(3).to_string())
    print("written:", out)


if __name__ == "__main__":
    main()

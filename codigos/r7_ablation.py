r"""
r7_ablation.py - revision R7 and held-out test of the reduced basis (R5).
Uses only the v6 dataset (no FLUX). Same surrogate and LOCO protocol as revision_checks.py.

  --kernels  (seconds)
      Held-out test of the 16-dim bases. For each head and each test case, the bases are fitted
      on the other 9 cases and evaluated on the test case:
        var   : variance PCA shared by q and k (what the circuit of the chapter sees)
        joint : 16 leading eigenvectors of M = (Cq Ck + Ck Cq)/2, Cq = Q^T Q / N, Ck = K^T K / N
                (second-moment matrices of q and k; targets the directions that carry q.k)
      For each basis: Pearson/Spearman with s of the signed cosine, of F = cos^2 and of the
      projected dot product q~.k~ (all within case).

  --surrogate  (slow; run one head per job)
      Surrogate ablation (R7): same MLP, inputs = PCA-16 of q, PCA-16 of k, norms, plus:
        noF        : nothing else (reference)
        F_var      : F in the variance basis (Table 4 of the chapter, F_pca)
        dot_var    : projected dot product q~.k~ in the variance basis      (R7)
        F_dot_var  : both
        F_joint    : F in the joint basis
        dot_joint  : projected dot product in the joint basis
      Reports Pearson/Spearman per case and Delta vs noF with paired Wilcoxon.

Usage (from the project root):
    python codigos/r7_ablation.py --kernels
    python codigos/r7_ablation.py --surrogate --heads 0 --seeds 3
Outputs in resultados/revision_r7/
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

BASE = Path(".")
D = 128
ALL_SEEDS = [42, 123, 456]


def load_blocks(path, split="random"):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    out = []
    for b in d[split]:
        out.append({"case_id": str(b["case_id"]), "head": int(b["head"]),
                    "q": np.asarray(b["q_raw"], dtype=np.float64),
                    "k": np.asarray(b["k_raw"], dtype=np.float64),
                    "s": np.asarray(b["classical_scores"], dtype=np.float64).ravel(),
                    "qn": np.asarray(b["q_norm"], dtype=np.float64).ravel(),
                    "kn": np.asarray(b["k_norm"], dtype=np.float64).ravel()})
    return out


def cos_rows(a, b):
    return (a * b).sum(1) / ((np.linalg.norm(a, axis=1) + 1e-12) * (np.linalg.norm(b, axis=1) + 1e-12))


class VarBasis:
    """Variance PCA shared by q and k (centred, as sklearn PCA)."""
    def __init__(self, Q, K, n=16):
        self.p = PCA(n).fit(np.vstack([Q, K]))

    def proj(self, X):
        return self.p.transform(X)


class JointBasis:
    """Eigenvectors of M = (Cq Ck + Ck Cq)/2 with the largest |eigenvalue| (uncentred)."""
    def __init__(self, Q, K, n=16):
        Cq = Q.T @ Q / len(Q)
        Ck = K.T @ K / len(K)
        w, V = np.linalg.eigh(0.5 * (Cq @ Ck + Ck @ Cq))
        self.V = V[:, np.argsort(-np.abs(w))[:n]]

    def proj(self, X):
        return X @ self.V


def kernels_of(basis, b):
    qp, kp = basis.proj(b["q"]), basis.proj(b["k"])
    c = cos_rows(qp, kp)
    return {"cos": c, "F": c ** 2, "dot": (qp * kp).sum(1) / np.sqrt(D)}


def part_kernels(blocks, out, heads):
    rows = []
    for h in heads:
        hb = [b for b in blocks if b["head"] == h]
        for i, te in enumerate(hb):
            tr = [x for j, x in enumerate(hb) if j != i]
            Q = np.vstack([x["q"] for x in tr]); K = np.vstack([x["k"] for x in tr])
            for bname, basis in (("var", VarBasis(Q, K)), ("joint", JointBasis(Q, K))):
                for kname, v in kernels_of(basis, te).items():
                    rows.append({"head": h, "case_id": te["case_id"], "basis": bname, "kernel": kname,
                                 "pearson": stats.pearsonr(v, te["s"])[0],
                                 "spearman": stats.spearmanr(v, te["s"])[0],
                                 "sign_agree": float((np.sign(v) == np.sign(te["s"])).mean())
                                 if kname != "F" else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "kernels_heldout_per_case.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n=== held-out bases (fitted on the other 9 cases), mean over 10 test cases ===")
    print(df.pivot_table(index=["kernel", "basis"], columns="head", values="pearson").round(3).to_string())
    print(df.groupby(["kernel", "basis"])[["pearson", "spearman", "sign_agree"]].mean().round(3).to_string())


def part_surrogate(blocks, out, heads, seeds, epochs_max, variants, cases=None):
    import os
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}", flush=True)

    class SurrogateMLP(nn.Module):           # identical to ablation_surrogate_v6.py
        def __init__(self, input_dim):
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

    rows, t0 = [], time.time()
    for h in heads:
        hb = [b for b in blocks if b["head"] == h]
        for i, te in enumerate(hb):
            if cases is not None and i not in cases:
                continue
            tr = [x for j, x in enumerate(hb) if j != i]
            Q = np.vstack([x["q"] for x in tr]); K = np.vstack([x["k"] for x in tr])
            pq, pk = PCA(16).fit(Q), PCA(16).fit(K)
            bv, bj = VarBasis(Q, K), JointBasis(Q, K)

            def feats(bl, variant):
                base = [pq.transform(bl["q"]), pk.transform(bl["k"]), bl["qn"][:, None], bl["kn"][:, None]]
                kv = kernels_of(bv, bl) if "var" in variant else None
                kj = kernels_of(bj, bl) if "joint" in variant else None
                extra = {"noF": [], "F_var": [kv and kv["F"]], "dot_var": [kv and kv["dot"]],
                         "F_dot_var": [kv and kv["F"], kv and kv["dot"]],
                         "F_joint": [kj and kj["F"]], "dot_joint": [kj and kj["dot"]]}[variant]
                return np.column_stack(base + [e[:, None] for e in extra])

            for variant in variants:
                Xtr = np.vstack([feats(x, variant) for x in tr])
                ytr = np.concatenate([x["s"] for x in tr])
                Xte, yte = feats(te, variant), te["s"]
                sc = StandardScaler().fit(Xtr)
                res = [train_eval(sc.transform(Xtr), ytr, sc.transform(Xte), yte, sd) for sd in seeds]
                rows.append({"head": h, "case_id": te["case_id"], "variant": variant,
                             "pearson": float(np.mean([r[0] for r in res])),
                             "spearman": float(np.mean([r[1] for r in res]))})
            tag = "_".join(map(str, heads)) + ("" if cases is None else "_c" + "_".join(map(str, cases)))
            pd.DataFrame(rows).to_csv(out / f"surrogate_per_case_h{tag}.csv", index=False)
            print(f"  head {h} case {i + 1}/10 ({(time.time() - t0) / 60:.1f} min)", flush=True)

    df = pd.DataFrame(rows)
    print("\n=== surrogate (Pearson / Spearman per case, mean over 10 cases) ===")
    print(df.groupby(["head", "variant"], sort=False)[["pearson", "spearman"]].mean().round(4).to_string())
    W = []
    for h in heads:
        P = df[df["head"] == h].pivot_table(index="case_id", columns="variant", values="pearson")
        for v in [c for c in variants if c != "noF"]:
            dl = (P[v] - P["noF"]).dropna()
            W.append({"head": h, "variant": v, "delta_pearson": dl.mean(), "wins": int((dl > 0).sum()),
                      "n": len(dl), "p": stats.wilcoxon(dl).pvalue if (len(dl) >= 5 and np.any(dl != 0)) else np.nan})
    W = pd.DataFrame(W)
    W.to_csv(out / f"surrogate_deltas_h{tag}.csv", index=False)
    print("\nDelta Pearson vs noF:")
    print(W.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="resultados/ablation/dataset_v6_10c_0-1-2-3h.pt")
    ap.add_argument("--out", default="resultados/revision_r7")
    ap.add_argument("--kernels", action="store_true")
    ap.add_argument("--surrogate", action="store_true")
    ap.add_argument("--heads", default="0,1,2,3")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--variants", default="noF,F_var,dot_var,F_dot_var,F_joint,dot_joint")
    ap.add_argument("--cases", default="", help="LOCO test cases to run, e.g. 0,1 (default all)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    heads = [int(x) for x in a.heads.split(",")]
    blocks = load_blocks(a.data)
    print(f"{len(blocks)} blocks loaded", flush=True)
    if a.kernels:
        part_kernels(blocks, out, heads)
    if a.surrogate:
        cases = [int(x) for x in a.cases.split(",")] if a.cases else None
        part_surrogate(blocks, out, heads, ALL_SEEDS[:a.seeds], a.epochs, a.variants.split(","), cases)


if __name__ == "__main__":
    main()

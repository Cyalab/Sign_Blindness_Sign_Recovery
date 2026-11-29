# -*- coding: utf-8 -*-
"""
ablation_surrogate_v6.py (Fase 3 - PCA por fold, sin leakage)
=============================================================================
Ablacion rigurosa del Surrogate en Head 0, 1, 2, 3 con PCA ajustado SOLO
sobre train.

CAMBIOS RESPECTO A v5:

1. CACHE VERSIONADO (bug de reproducibilidad)
   v5 guardaba siempre en "dataset_v5.pt" sin incluir en el nombre ni
   max_cases ni TARGET_HEADS. Si cambiabas cualquiera de los dos, cargaba
   silenciosamente el dataset viejo. Ahora el nombre incluye un tag
   <n_casos>c_<heads>h, y ademas se valida el contenido al cargar.
   Flag --force_recapture para ignorar el cache.

2. PCA CACHEADO POR FOLD (ahorro de tiempo)
   v5 reajustaba PCA(16) sobre q_train y k_train DOS veces por fold: una
   para include_F=True y otra para include_F=False, sobre exactamente los
   mismos datos. Ahora se ajusta una sola vez por fold y se reutiliza.

3. --seeds y --sampling  (palancas de tiempo)
   Permite bajar de 5 a 3 semillas y correr solo "random" primero.
   Numero de entrenamientos = folds x seeds x 2 configs x heads x samplings.
   Con 10 folds, 5 seeds, 4 heads, 2 samplings = 800 entrenamientos.
   Con 10 folds, 3 seeds, 4 heads, 1 sampling  = 240 entrenamientos.

4. CHECKPOINT INCREMENTAL
   Guarda resultados parciales tras cada (sampling, head). Si se cae la
   corrida a las 6 horas, no se pierde lo ya calculado.

5. Correcciones menores: out_dir sin usar eliminado de _run_one_head,
   torch.div con rounding_mode explicito, nota sobre F constante.

NOTA METODOLOGICA IMPORTANTE (leer antes de reportar en el paper):
   El sampling "stratified" selecciona top-N y bottom-N POR EL VALOR DE
   classical_score, que es la variable dependiente y. Seleccionar sobre y
   y luego reportar Pearson sobre esa seleccion INFLA la correlacion
   absoluta (ensancha el rango de y, elimina la masa central). Por eso:
     - "random" es el resultado PRINCIPAL, comparable con la poblacion.
     - "stratified" es analisis de ROBUSTEZ EN LAS COLAS, no un segundo
       numero al mismo nivel.
   El DELTA (con F - sin F) y el Wilcoxon SI son interpretables en ambos,
   porque el sesgo afecta por igual a las dos condiciones.

Uso:
    python ablation_surrogate_v6.py --max_cases 10
    python ablation_surrogate_v6.py --max_cases 10 --seeds 3 --sampling random
    python ablation_surrogate_v6.py --max_cases 10 --force_recapture

Autor: CYALAB
=============================================================================
"""
import sys, json, logging, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "codigos"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("ablation_surrogate_v6")

ALL_SEEDS = [42, 123, 456, 789, 1011]
N_TOP_BOTTOM = 2000
N_RANDOM = 4000
TARGET_HEADS = [0, 1, 2, 3]

try:
    from etapa_multihead_v2 import capture_real_qk_all_heads
except ImportError:
    log.error("No se pudo importar capture_real_qk_all_heads desde etapa_multihead_v2.")
    sys.exit(1)


class SurrogateMLP(nn.Module):
    """
    MLP clasico. input_dim=35 SIEMPRE, en ambas condiciones de la ablacion.

    Esto es deliberado: al mantener la dimension fija y poner F=0 cuando
    include_F=False, se aisla el CONTENIDO INFORMATIVO de F, no la
    capacidad del modelo. Si se cambiara a input_dim=34 en la condicion
    "sin F", el experimento mediria dos cosas a la vez.
    """
    def __init__(self, input_dim=35):
        super(SurrogateMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _capture_raw_pairs(pipe, prompt, seed):
    """Captura Q y K completos (todos los heads) para un prompt."""
    Q, K, n_txt = capture_real_qk_all_heads(pipe, prompt, seed=seed)
    return Q, K, n_txt


def _compute_features(q_sel, k_sel, scale):
    """
    Calcula features para un conjunto de pares (q, k).
    F = cos^2(theta) es matematicamente identica al Swap Test para estados puros.
    """
    classical_scores = (q_sel * k_sel).sum(dim=-1) * scale
    q_norm = q_sel.norm(dim=-1)
    k_norm = k_sel.norm(dim=-1)
    q_norm_safe = q_sel / (q_norm.unsqueeze(-1) + 1e-8)
    k_norm_safe = k_sel / (k_norm.unsqueeze(-1) + 1e-8)
    cos_theta = (q_norm_safe * k_norm_safe).sum(dim=-1)
    fidelity = cos_theta ** 2
    return classical_scores, fidelity, q_norm, k_norm


def _dataset_tag(case_ids, heads):
    """Tag que identifica univocamente el contenido del dataset cacheado."""
    return "%dc_%sh" % (len(case_ids), "-".join(str(h) for h in heads))


def prepare_datasets(df, case_ids, pipe, force_recapture=False):
    """
    Captura tensores para TODAS las cabezas en TARGET_HEADS.
    Genera DOS datasets (random, stratified) con campo 'head'.

    FIX v6: el archivo de cache lleva en el nombre el numero de casos y las
    cabezas, y ademas se valida al cargar. Asi no se puede reutilizar por
    accidente un dataset con otra configuracion.
    """
    tag = _dataset_tag(case_ids, TARGET_HEADS)
    cache_dir = BASE_DIR / "resultados" / "ablation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_file = cache_dir / ("dataset_v6_%s.pt" % tag)

    if data_file.exists() and not force_recapture:
        log.info("Cargando dataset cacheado: %s", data_file)
        cached = torch.load(data_file, weights_only=False)

        cached_meta = cached.get("meta", {})
        cached_cases = cached_meta.get("case_ids", [])
        cached_heads = cached_meta.get("heads", [])

        if list(cached_cases) == list(case_ids) and list(cached_heads) == list(TARGET_HEADS):
            log.info("  Cache validado: %d casos, cabezas %s", len(cached_cases), cached_heads)
            return cached
        else:
            log.warning(
                "  Cache NO coincide con la configuracion actual "
                "(cache: %d casos/%s heads | actual: %d casos/%s heads). Recapturando.",
                len(cached_cases), cached_heads, len(case_ids), TARGET_HEADS
            )

    log.info("Capturando tensores para %d casos x %d cabezas...", len(case_ids), len(TARGET_HEADS))

    data_random = []
    data_stratified = []

    for case_idx, case_id in enumerate(case_ids):
        row = df[df["id"] == case_id].iloc[0]
        prompt = str(row.get("diagnostico", row.get("prompt", "radiografia")))
        log.info("  Caso %d/%d: %s", case_idx + 1, len(case_ids), case_id)

        Q, K, n_txt = _capture_raw_pairs(pipe, prompt, seed=42 + case_idx * 100)
        head_dim = Q.shape[-1]
        scale = head_dim ** -0.5

        for head in TARGET_HEADS:
            Q_img = Q[n_txt:, head, :]
            K_txt = K[:n_txt, head, :]
            n_img = Q_img.shape[0]
            n_total = n_img * n_txt

            # --- Sampling aleatorio (RESULTADO PRINCIPAL) ---
            torch.manual_seed(42 + case_idx * 100 + head * 1000)
            perm = torch.randperm(n_total)[:N_RANDOM]
            img_idxs_r = torch.div(perm, n_txt, rounding_mode="floor")
            txt_idxs_r = perm % n_txt
            q_r = Q_img[img_idxs_r]
            k_r = K_txt[txt_idxs_r]
            s_r, f_r, qn_r, kn_r = _compute_features(q_r, k_r, scale)

            data_random.append({
                "case_id": case_id,
                "head": head,
                "q_raw": q_r.cpu().numpy(),
                "k_raw": k_r.cpu().numpy(),
                "classical_scores": s_r.cpu().numpy(),
                "fidelity": f_r.cpu().numpy(),
                "q_norm": qn_r.cpu().numpy(),
                "k_norm": kn_r.cpu().numpy(),
            })

            # --- Sampling estratificado (ANALISIS DE COLAS, ver nota arriba) ---
            n_pool = min(20000, n_total)
            perm_pool = torch.randperm(n_total)[:n_pool]
            img_pool = torch.div(perm_pool, n_txt, rounding_mode="floor")
            txt_pool = perm_pool % n_txt
            q_pool = Q_img[img_pool]
            k_pool = K_txt[txt_pool]
            s_pool, _, _, _ = _compute_features(q_pool, k_pool, scale)

            _, top_idx = torch.topk(s_pool, N_TOP_BOTTOM)
            _, bot_idx = torch.topk(-s_pool, N_TOP_BOTTOM)
            sel = torch.cat([top_idx, bot_idx])

            q_s = q_pool[sel]
            k_s = k_pool[sel]
            s_s, f_s, qn_s, kn_s = _compute_features(q_s, k_s, scale)

            data_stratified.append({
                "case_id": case_id,
                "head": head,
                "q_raw": q_s.cpu().numpy(),
                "k_raw": k_s.cpu().numpy(),
                "classical_scores": s_s.cpu().numpy(),
                "fidelity": f_s.cpu().numpy(),
                "q_norm": qn_s.cpu().numpy(),
                "k_norm": kn_s.cpu().numpy(),
            })

    out = {
        "random": data_random,
        "stratified": data_stratified,
        "meta": {
            "case_ids": list(case_ids),
            "heads": list(TARGET_HEADS),
            "n_random": N_RANDOM,
            "n_top_bottom": N_TOP_BOTTOM,
        },
    }
    torch.save(out, data_file)
    log.info("Dataset guardado en %s", data_file)
    return out


def _build_features(data_list, include_F, pca_q, pca_k):
    """
    Construye matrices X, y usando PCA ajustado EXTERNAMENTE (solo train).

    Cuando include_F=False, la columna de F queda constante en cero.
    StandardScaler asigna scale_=1 a columnas de varianza nula (no divide
    por cero), asi que la columna simplemente queda inerte y el modelo
    mantiene input_dim=35 en ambas condiciones.
    """
    q_pca = pca_q.transform(np.vstack([d["q_raw"] for d in data_list]))
    k_pca = pca_k.transform(np.vstack([d["k_raw"] for d in data_list]))
    q_norm = np.concatenate([d["q_norm"] for d in data_list])
    k_norm = np.concatenate([d["k_norm"] for d in data_list])
    y = np.concatenate([d["classical_scores"] for d in data_list])

    if include_F:
        F = np.concatenate([d["fidelity"] for d in data_list])
    else:
        F = np.zeros_like(q_norm)

    X = np.column_stack([q_pca, k_pca, F, q_norm, k_norm])
    return X, y


def _fit_pca_for_fold(train_data):
    """
    Ajusta PCA(16) sobre q_raw y k_raw de train.

    FIX v6: en v5 esto se ejecutaba dos veces por fold (una por cada
    condicion de la ablacion) sobre datos identicos. Ahora se llama una
    vez y el resultado se reutiliza.
    """
    q_train_raw = np.vstack([d["q_raw"] for d in train_data])
    k_train_raw = np.vstack([d["k_raw"] for d in train_data])
    pca_q = PCA(n_components=16).fit(q_train_raw)
    pca_k = PCA(n_components=16).fit(k_train_raw)
    return pca_q, pca_k


def _train_one_fold(X_train, y_train, X_test, y_test, seed):
    """Entrena un modelo con early stopping y evalua en test."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed
    )

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    dataset = TensorDataset(X_tr_t, y_tr_t)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = SurrogateMLP(input_dim=35)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_loss = float('inf')
    best_state = None
    patience = 15
    counter = 0
    epochs_effective = 0

    for epoch in range(200):
        epochs_effective = epoch + 1
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).numpy()

    pearson, _ = stats.pearsonr(preds, y_test)
    spearman, _ = stats.spearmanr(preds, y_test)
    return {"pearson": float(pearson), "spearman": float(spearman), "epochs": epochs_effective}


def run_ablation_loco(all_data, seeds):
    """
    Evaluacion LOCO con PCA ajustado SOLO sobre train en cada fold,
    corriendo AMBAS condiciones (con F / sin F) dentro del mismo fold
    para reutilizar el PCA.

    Devuelve (res_with_F, res_without_F).
    """
    results_with = []
    results_without = []
    var_q_list = []
    var_k_list = []

    n_folds = len(all_data)

    for test_idx in range(n_folds):
        test_data = all_data[test_idx]
        train_data = [d for i, d in enumerate(all_data) if i != test_idx]

        # --- PCA ajustado SOLO sobre train, UNA VEZ por fold ---
        pca_q, pca_k = _fit_pca_for_fold(train_data)
        var_q_list.append(float(pca_q.explained_variance_ratio_.sum()))
        var_k_list.append(float(pca_k.explained_variance_ratio_.sum()))

        for include_F, bucket in ((True, results_with), (False, results_without)):
            X_train, y_train = _build_features(train_data, include_F, pca_q, pca_k)
            X_test, y_test = _build_features([test_data], include_F, pca_q, pca_k)

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            seed_results = []
            for seed in seeds:
                r = _train_one_fold(X_train, y_train, X_test, y_test, seed)
                seed_results.append(r)

            bucket.append({
                "case_id": test_data["case_id"],
                "pearson_mean": float(np.mean([r["pearson"] for r in seed_results])),
                "pearson_std": float(np.std([r["pearson"] for r in seed_results])),
                "spearman_mean": float(np.mean([r["spearman"] for r in seed_results])),
                "spearman_std": float(np.std([r["spearman"] for r in seed_results])),
                "epochs_mean": float(np.mean([r["epochs"] for r in seed_results])),
                "seed_results": seed_results,
            })

        log.info("    fold %d/%d completado (con F: %.4f | sin F: %.4f)",
                 test_idx + 1, n_folds,
                 results_with[-1]["pearson_mean"], results_without[-1]["pearson_mean"])

    def _aggregate(results, name):
        return {
            "model": name,
            "input_dim": 35,
            "mean_pearson": float(np.mean([r["pearson_mean"] for r in results])),
            "std_pearson": float(np.std([r["pearson_mean"] for r in results])),
            "mean_spearman": float(np.mean([r["spearman_mean"] for r in results])),
            "std_spearman": float(np.std([r["spearman_mean"] for r in results])),
            "fold_results": results,
            "pca_var_q_mean": float(np.mean(var_q_list)),
            "pca_var_k_mean": float(np.mean(var_k_list)),
        }

    return _aggregate(results_with, "Con F"), _aggregate(results_without, "Sin F")


def _run_one_head(all_data, head, sampling_name, seeds):
    """Corre la ablacion completa para una cabeza con PCA por fold."""
    log.info("=" * 70)
    log.info("SAMPLING: %s | HEAD: %d | PCA: PER-FOLD | seeds: %d",
             sampling_name.upper(), head, len(seeds))
    log.info("=" * 70)

    t0 = time.time()
    res_with_F, res_without_F = run_ablation_loco(all_data, seeds)
    elapsed = time.time() - t0

    res_with_F["model"] = "Con F (head %d, %s)" % (head, sampling_name)
    res_without_F["model"] = "Sin F (head %d, %s)" % (head, sampling_name)

    p_with = [r["pearson_mean"] for r in res_with_F["fold_results"]]
    p_without = [r["pearson_mean"] for r in res_without_F["fold_results"]]

    # Wilcoxon falla si todas las diferencias son exactamente cero.
    try:
        stat, p_value = stats.wilcoxon(p_with, p_without)
        stat, p_value = float(stat), float(p_value)
    except ValueError as e:
        log.warning("  Wilcoxon no aplicable (%s). Probablemente diferencias nulas.", e)
        stat, p_value = float("nan"), float("nan")

    diff = res_with_F["mean_pearson"] - res_without_F["mean_pearson"]
    diff_spearman = res_with_F["mean_spearman"] - res_without_F["mean_spearman"]

    log.info("  Head %d (%s) listo en %.1f min | delta Pearson = %+.4f | p = %.4e",
             head, sampling_name, elapsed / 60.0, diff, p_value)

    return {
        "head": head,
        "sampling": sampling_name,
        "pca_mode": "per_fold",
        "n_seeds": len(seeds),
        "with_F": res_with_F,
        "without_F": res_without_F,
        "diff_pearson": float(diff),
        "diff_spearman": float(diff_spearman),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_value,
        "elapsed_sec": float(elapsed),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(BASE_DIR / "datos" / "dataset_musculoesqueletico_valido.csv"))
    ap.add_argument("--output_dir", default=str(BASE_DIR / "resultados" / "ablation"))
    ap.add_argument("--max_cases", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5,
                    help="Numero de semillas (1-5). Bajar a 3 reduce el tiempo ~40%%.")
    ap.add_argument("--sampling", default="both", choices=["random", "stratified", "both"],
                    help="'random' es el resultado principal; 'stratified' es analisis de colas.")
    ap.add_argument("--force_recapture", action="store_true",
                    help="Ignora el dataset cacheado y recaptura desde FLUX.")
    args = ap.parse_args()

    seeds = ALL_SEEDS[:max(1, min(args.seeds, len(ALL_SEEDS)))]
    samplings = ["random", "stratified"] if args.sampling == "both" else [args.sampling]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    case_ids = df["id"].tolist()[:args.max_cases]

    n_trainings = len(case_ids) * len(seeds) * 2 * len(TARGET_HEADS) * len(samplings)
    log.info("Configuracion: %d casos | %d seeds | heads %s | sampling %s",
             len(case_ids), len(seeds), TARGET_HEADS, samplings)
    log.info("Entrenamientos totales previstos: %d", n_trainings)

    log.info("Cargando pipeline FLUX...")
    from diffusers import FluxPipeline
    model_path = BASE_DIR / "modelos" / "flux1-schnell"
    if model_path.exists():
        pipe = FluxPipeline.from_pretrained(str(model_path), torch_dtype=torch.bfloat16)
    else:
        pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()

    datasets = prepare_datasets(df, case_ids, pipe, force_recapture=args.force_recapture)

    # Liberar FLUX: a partir de aqui solo se entrena el MLP.
    del pipe
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_results = {s: {} for s in samplings}
    out_json = out_dir / "resultados_ablation_surrogate_v6.json"

    t_start = time.time()
    for sampling_name in samplings:
        for head in TARGET_HEADS:
            head_data = [d for d in datasets[sampling_name] if d["head"] == head]
            res = _run_one_head(head_data, head, sampling_name, seeds)
            all_results[sampling_name][head] = res

            # Checkpoint incremental: si se cae la corrida, no se pierde nada.
            with open(out_json, "w") as f:
                json.dump(all_results, f, indent=2, default=str)
            log.info("  checkpoint guardado (%.1f min transcurridos)", (time.time() - t_start) / 60.0)

    log.info("Resultados finales en: %s", out_json)

    # ------------------------------------------------------------------
    # Tabla resumen final
    # ------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("RESUMEN FINAL: ABLACION CON F vs SIN F POR CABEZA (PCA PER-FOLD)")
    print("=" * 110)
    print("%-12s | %-6s | %-22s | %-22s | %-10s | %-12s" % (
        "Sampling", "Head", "Con F (Pearson)", "Sin F (Pearson)", "Delta P", "Wilcoxon p"))
    print("-" * 110)
    for sampling in samplings:
        for head in TARGET_HEADS:
            r = all_results[sampling][head]
            print("%-12s | %-6d | %.4f +- %.4f   | %.4f +- %.4f   | %+.4f   | %.4e" % (
                sampling, head,
                r['with_F']['mean_pearson'], r['with_F']['std_pearson'],
                r['without_F']['mean_pearson'], r['without_F']['std_pearson'],
                r['diff_pearson'], r['wilcoxon_p']
            ))
    print("=" * 110)

    if len(samplings) > 1:
        print("\n" + "=" * 110)
        print("AGREGADO POR CABEZA (promedio de random y stratified)")
        print("=" * 110)
        print("%-6s | %-22s | %-22s | %-10s | %-10s" % (
            "Head", "Con F (Pearson)", "Sin F (Pearson)", "Delta P", "Delta S"))
        print("-" * 110)
        for head in TARGET_HEADS:
            r_rand = all_results["random"][head]
            r_strat = all_results["stratified"][head]
            mean_with = (r_rand['with_F']['mean_pearson'] + r_strat['with_F']['mean_pearson']) / 2
            mean_without = (r_rand['without_F']['mean_pearson'] + r_strat['without_F']['mean_pearson']) / 2
            delta_p = (r_rand['diff_pearson'] + r_strat['diff_pearson']) / 2
            delta_s = (r_rand['diff_spearman'] + r_strat['diff_spearman']) / 2
            print("%-6d | %.4f                 | %.4f                 | %+.4f   | %+.4f" % (
                head, mean_with, mean_without, delta_p, delta_s
            ))
        print("=" * 110)

    # Varianza explicada del PCA (diagnostico)
    diag_sampling = samplings[0]
    print("\n" + "=" * 110)
    print("DIAGNOSTICO: Varianza explicada del PCA por fold (sampling=%s)" % diag_sampling)
    print("=" * 110)
    print("%-6s | %-20s | %-20s" % ("Head", "Var Q (mean)", "Var K (mean)"))
    print("-" * 110)
    for head in TARGET_HEADS:
        r = all_results[diag_sampling][head]
        print("%-6d | %.4f               | %.4f" % (
            head,
            r['with_F']['pca_var_q_mean'],
            r['with_F']['pca_var_k_mean']
        ))
    print("=" * 110)

    print("\nNOTA: 'random' es el resultado principal. 'stratified' selecciona")
    print("sobre la variable dependiente, por lo que sus Pearson absolutos estan")
    print("inflados; solo el delta y el Wilcoxon son comparables entre condiciones.")
    print("Tiempo total: %.1f min\n" % ((time.time() - t_start) / 60.0))


if __name__ == "__main__":
    main()

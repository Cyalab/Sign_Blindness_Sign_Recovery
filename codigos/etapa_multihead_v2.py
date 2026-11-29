# -*- coding: utf-8 -*-
"""
etapa_multihead_v2.py (CORREGIDO)
=============================================================================
Captura Q y K REALES de N cabezas de atencion en FLUX.1-schnell, usando la
MISMA extraccion validada que annex_A_evaluation_pipeline_v3.

FIX respecto a la version anterior:
  - ANTES: se hookeaba block.attn.to_q / block.attn.to_k directamente.
    Esos modulos SOLO proyectan el stream de IMAGEN (hidden_states).
  - AHORA: se captura, via forward_pre_hook sobre el modulo attn, los 
    argumentos reales (hidden_states, encoder_hidden_states, image_rotary_emb).
    Con eso se reconstruye Q y K exactamente como lo hace diffusers.
=============================================================================
"""
import sys, json, logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "codigos"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("multihead_v2")

HEADS = [0, 1, 2, 3]
N_CASES = 10
PAIRS_PER_CASE_PER_HEAD = 1000
SEED_BASE = 42
N_TXT = 512

from diffusers.models.transformers.transformer_flux import _get_qkv_projections
from diffusers.models.embeddings import apply_rotary_emb

def bootstrap_hierarchical(values, case_ids, n_bootstrap=1000, seed=42):
    rng = np.random.RandomState(seed)
    unique_cases = np.unique(case_ids)
    n_cases = len(unique_cases)
    boot_means = []
    for _ in range(n_bootstrap):
        sampled_cases = rng.choice(unique_cases, size=n_cases, replace=True)
        boot_vals = [values[case_ids == c].mean() for c in sampled_cases]
        boot_means.append(np.mean(boot_vals))
    boot_means = np.array(boot_means)
    return {
        "mean": float(np.mean(boot_means)),
        "ci_lower": float(np.percentile(boot_means, 2.5)),
        "ci_upper": float(np.percentile(boot_means, 97.5)),
        "std": float(np.std(boot_means))
    }

def capture_real_qk_all_heads(pipe, prompt, seed, n_txt=N_TXT):
    block_attn = pipe.transformer.transformer_blocks[0].attn
    captured = {}

    def pre_hook(module, args, kwargs):
        hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        captured["hidden_states"] = hidden_states
        captured["encoder_hidden_states"] = kwargs.get("encoder_hidden_states")
        captured["image_rotary_emb"] = kwargs.get("image_rotary_emb")

    handle = block_attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        _ = pipe(
            prompt=prompt,
            num_inference_steps=1,
            guidance_scale=0.0,
            output_type="latent",
            generator=gen
        )
    finally:
        handle.remove()

    hidden_states = captured.get("hidden_states")
    encoder_hidden_states = captured.get("encoder_hidden_states")
    image_rotary_emb = captured.get("image_rotary_emb")

    if hidden_states is None or encoder_hidden_states is None:
        raise RuntimeError("No se pudieron capturar hidden_states/encoder_hidden_states.")

    query, key, value, enc_q, enc_k, enc_v = _get_qkv_projections(
        block_attn, hidden_states, encoder_hidden_states
    )

    query = block_attn.norm_q(query.unflatten(-1, (block_attn.heads, -1)))
    key = block_attn.norm_k(key.unflatten(-1, (block_attn.heads, -1)))

    enc_q = block_attn.norm_added_q(enc_q.unflatten(-1, (block_attn.heads, -1)))
    enc_k = block_attn.norm_added_k(enc_k.unflatten(-1, (block_attn.heads, -1)))

    Q = torch.cat([enc_q, query], dim=1)
    K = torch.cat([enc_k, key], dim=1)

    if image_rotary_emb is not None:
        Q = apply_rotary_emb(Q, image_rotary_emb, sequence_dim=1)
        K = apply_rotary_emb(K, image_rotary_emb, sequence_dim=1)
    else:
        log.warning("image_rotary_emb no capturado (None); Q/K sin RoPE aplicado.")

    Q = Q[0].detach().float().cpu()
    K = K[0].detach().float().cpu()

    n_txt_actual = enc_q.shape[1]
    
    # DEBUG LOGGING AÑADIDO PARA TRAZABILIDAD
    log.info("  [DEBUG] Q shape: %s, K shape: %s, n_txt detectado: %d", Q.shape, K.shape, n_txt_actual)
    
    if n_txt_actual != n_txt:
        log.warning("n_txt esperado=%d pero encoder_hidden_states tiene %d tokens; usando %d", n_txt, n_txt_actual, n_txt_actual)
        n_txt = n_txt_actual

    return Q, K, n_txt

def sample_pairs_for_head(Q, K, target_head, n_txt, n_pairs, seed):
    head_dim = Q.shape[-1]
    n_img = Q.shape[0] - n_txt

    Q_img = Q[n_txt:, target_head, :]
    K_txt = K[:n_txt, target_head, :]

    g = torch.Generator().manual_seed(seed + target_head * 1000)
    img_idxs = torch.randint(0, n_img, (n_pairs,), generator=g)
    txt_idxs = torch.randint(0, n_txt, (n_pairs,), generator=g)

    q_sel = Q_img[img_idxs]
    k_sel = K_txt[txt_idxs]

    scale = head_dim ** -0.5
    classical_scores = (q_sel * k_sel).sum(dim=-1) * scale

    q_norm = q_sel / (q_sel.norm(dim=-1, keepdim=True) + 1e-8)
    k_norm = k_sel / (k_sel.norm(dim=-1, keepdim=True) + 1e-8)
    cos_theta = (q_norm * k_norm).sum(dim=-1)
    fidelities = cos_theta ** 2

    return {
        "classical_scores": classical_scores.numpy(),
        "fidelities": fidelities.numpy(),
        "n_pairs": n_pairs,
        "head_dim": head_dim,
        "n_img": n_img,
        "n_txt": n_txt
    }

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(BASE_DIR / "datos" / "dataset_musculoesqueletico_valido.csv"))
    ap.add_argument("--output_dir", default=str(BASE_DIR / "resultados" / "multihead_v2"))
    ap.add_argument("--max_cases", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    case_ids = df["id"].tolist()[:args.max_cases]

    log.info("Cargando pipeline FLUX...")
    from diffusers import FluxPipeline
    model_path = BASE_DIR / "modelos" / "flux1-schnell"
    if model_path.exists():
        pipe = FluxPipeline.from_pretrained(str(model_path), torch_dtype=torch.bfloat16)
    else:
        pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    log.info("Pipeline cargado. n_heads=%d", pipe.transformer.transformer_blocks[0].attn.heads)

    results = {
        "heads": {}, 
        "metadata": {
            "n_cases": len(case_ids), 
            "pairs_per_case": PAIRS_PER_CASE_PER_HEAD,
            "fix_aplicado": "add_q_proj/add_k_proj + RoPE, texto real (no imagen mal-etiquetada)"
        }
    }

    for head in HEADS:
        log.info("=" * 60)
        log.info("Procesando cabeza %d (DATOS REALES, extraccion corregida)", head)
        log.info("=" * 60)

        head_data = {"cases": []}

        for case_idx, case_id in enumerate(case_ids):
            row = df[df["id"] == case_id].iloc[0]
            prompt = str(row.get("diagnostico", row.get("prompt", "radiografia")))

            log.info("  Caso %d/%d: %s", case_idx + 1, len(case_ids), case_id)

            try:
                seed = SEED_BASE + case_idx * 100
                Q, K, n_txt = capture_real_qk_all_heads(pipe, prompt, seed=seed)
                pairs = sample_pairs_for_head(
                    Q, K, target_head=head, n_txt=n_txt,
                    n_pairs=PAIRS_PER_CASE_PER_HEAD, seed=seed
                )
            except Exception as e:
                log.exception("  Error en caso %s, cabeza %d: %s", case_id, head, e)
                continue

            classical = pairs["classical_scores"]
            fidelity = pairs["fidelities"]

            pearson_f_classic, _ = stats.pearsonr(fidelity, classical)
            spearman_f_classic, _ = stats.spearmanr(fidelity, classical)
            pearson_f_abs, _ = stats.pearsonr(fidelity, np.abs(classical))
            frac_negative = float((classical < 0).mean())

            head_data["cases"].append({
                "case_id": case_id,
                "n_pairs": len(classical),
                "pearson_f_classic": float(pearson_f_classic),
                "spearman_f_classic": float(spearman_f_classic),
                "pearson_f_abs": float(pearson_f_abs),
                "frac_negative": frac_negative,
                "mean_classical": float(classical.mean()),
                "std_classical": float(classical.std()),
                "mean_fidelity": float(fidelity.mean()),
                "std_fidelity": float(fidelity.std())
            })

            log.info("    Pearson=%.4f, Spearman=%.4f, %%Neg=%.1f%%", pearson_f_classic, spearman_f_classic, frac_negative * 100)

        if not head_data["cases"]:
            log.warning("Cabeza %d sin casos validos, se omite del agregado.", head)
            results["heads"][f"head_{head}"] = head_data
            continue

        case_ids_arr = np.array([c["case_id"] for c in head_data["cases"]])
        pearson_arr = np.array([c["pearson_f_classic"] for c in head_data["cases"]])
        spearman_arr = np.array([c["spearman_f_classic"] for c in head_data["cases"]])
        frac_neg_arr = np.array([c["frac_negative"] for c in head_data["cases"]])

        head_data["aggregated"] = {
            "pearson_f_classic_bootstrap": bootstrap_hierarchical(pearson_arr, case_ids_arr),
            "spearman_f_classic_bootstrap": bootstrap_hierarchical(spearman_arr, case_ids_arr),
            "frac_negative_mean": float(frac_neg_arr.mean()),
            "frac_negative_std": float(frac_neg_arr.std()),
            "ley_mecanismo_validada": bool(frac_neg_arr.mean() > 0.90)
        }

        results["heads"][f"head_{head}"] = head_data
        log.info("Cabeza %d completada. Pearson promedio: %.4f +/- %.4f | %%Neg promedio: %.1f%%",
                  head,
                  head_data["aggregated"]["pearson_f_classic_bootstrap"]["mean"],
                  head_data["aggregated"]["pearson_f_classic_bootstrap"]["std"],
                  head_data["aggregated"]["frac_negative_mean"] * 100)

    out_json = out_dir / "diagnostico_multihead_v2.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Resultados guardados en: %s", out_json)

if __name__ == "__main__":
    main()

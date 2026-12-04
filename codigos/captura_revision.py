# -*- coding: utf-8 -*-
"""
captura_revision.py - captura de Q/K para la revision (R2-R6, R11)
=============================================================================
BORRADOR para revision de la autora (3 dic 2026).

Base: etapa_multihead_v2.py (misma reconstruccion de Q/K que diffusers:
proyecciones -> RMSNorm -> concatenar [texto, imagen] -> RoPE).

Que cambia respecto a etapa_multihead_v2.py
  1. Bloques dobles 0, 9 y 18 (configurable con --blocks).
  2. 4 pasos de denoising; se guarda Q/K de CADA paso (el hook cuenta llamadas).
  3. Q/K antes de RoPE solo en el bloque 0 (--pre-rope-blocks), para R5.
  4. Tres grupos de prompts: casos (10), coco_en (20), coco_es (20).
  5. Dispositivo: --device auto|cuda|cpu. En CPU todo va en RAM (cluster: nodos de CPU).
  6. Precision: --dtype bf16 | fp32, en DOS FASES para que fp32 quepa en 64 GB:
       --phase text : carga solo los codificadores (CLIP + T5), guarda embeddings.
       --phase image: carga solo el transformer, usa los embeddings guardados.
     Correr las dos fases como procesos separados (libera la RAM entre fases).

Semillas: casos -> 42 + 100*i (igual que el capitulo); coco -> 42 + 100*i,
con la MISMA semilla para la frase i en ingles y en espanol (mismo ruido inicial).

Salida por prompt: <out>/<dtype>/<grupo>/<id>.pt con
  meta: prompt_id, grupo, semilla, dtype, pasos, n_txt, n_tokens_reales, versiones
  qk[(bloque, paso)]          = {"q": (24, 4608, 128), "k": (24, 4608, 128)}  tras RoPE
  qk_pre_rope[(bloque, paso)] = idem, antes de RoPE (solo bloques de --pre-rope-blocks)
  Orden de la secuencia: [512 tokens de texto | 4096 tokens de imagen].
Los tensores se guardan en el dtype de la corrida (bf16 se guarda en bf16: es exacto).
=============================================================================
"""
import argparse, csv, gc, json, logging, time
from pathlib import Path

import pandas as pd
import torch

from diffusers import FluxPipeline
from diffusers.models.transformers.transformer_flux import _get_qkv_projections
from diffusers.models.embeddings import apply_rotary_emb

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("captura_revision")

N_TXT = 512
SEED_BASE = 42
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def load_prompts(base, groups, max_prompts=None):
    """Devuelve lista de dicts {grupo, prompt_id, prompt, seed}."""
    out = []
    if "casos" in groups:
        df = pd.read_csv(base / "datos" / "dataset_musculoesqueletico_valido.csv")
        ids = df["id"].tolist()[:10]                       # misma regla que el capitulo
        for i, cid in enumerate(ids):
            row = df[df["id"] == cid].iloc[0]
            out.append(dict(grupo="casos", prompt_id=str(cid),
                            prompt=str(row["diagnostico"]), seed=SEED_BASE + 100 * i))
    for g, col in (("coco_en", "caption_en"), ("coco_es", "caption_es")):
        if g in groups:
            dc = pd.read_csv(base / "datos" / "coco" / "coco20_prompts.csv")
            for i, r in enumerate(dc.itertuples(index=False)):
                out.append(dict(grupo=g, prompt_id=f"coco{r.image_id}",
                                prompt=str(getattr(r, col)), seed=SEED_BASE + 100 * i))
    if max_prompts:
        out = out[:max_prompts]
    return out


def model_source(args):
    """Carpeta local del modelo, sin red (como check_head_dim.py):
    1) --model si se da; 2) modelos/flux1-schnell; 3) el snapshot de la cache
    modelos/.cache/hub/models--black-forest-labs--FLUX.1-schnell/snapshots/<hash>."""
    if args.model_override:
        return str(args.model_override)
    if (args.model / "model_index.json").exists():
        return str(args.model)
    snaps = sorted((args.base / "modelos" / ".cache" / "hub" /
                    "models--black-forest-labs--FLUX.1-schnell" / "snapshots").glob("*/model_index.json"))
    if not snaps:
        raise FileNotFoundError("No encontre FLUX.1-schnell en disco; use --model <carpeta>")
    return str(snaps[-1].parent)


def setup_device(pipe, args):
    """GPU: descarga secuencial a CPU (16 GB de VRAM). CPU: todo en RAM, un hilo por nucleo asignado."""
    if args.device == "cuda":
        pipe.enable_sequential_cpu_offload()
    else:
        import os
        n = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
        torch.set_num_threads(n)
        pipe.to("cpu")
        log.info("Modo CPU con %d hilos", n)
    return pipe


# ---------------------------------------------------------------------------
# Fase 1: texto
# ---------------------------------------------------------------------------
def phase_text(args, prompts, dtype):
    pipe = FluxPipeline.from_pretrained(model_source(args), local_files_only=True, transformer=None, vae=None,
                                        torch_dtype=dtype)
    setup_device(pipe, args)
    emb_dir = args.out / args.dtype / "embeds"
    emb_dir.mkdir(parents=True, exist_ok=True)
    for p in prompts:
        f = emb_dir / f"{p['grupo']}_{p['prompt_id']}.pt"
        if f.exists():
            log.info("  ya existe %s, se omite", f.name)
            continue
        tok = pipe.tokenizer_2(p["prompt"], padding="max_length", max_length=N_TXT,
                               truncation=True, return_tensors="pt")
        n_real = int(tok.attention_mask.sum())
        n_full = len(pipe.tokenizer_2(p["prompt"]).input_ids)
        with torch.no_grad():
            pe, ppe, _ = pipe.encode_prompt(prompt=p["prompt"], prompt_2=None,
                                            device=pipe._execution_device,
                                            num_images_per_prompt=1,
                                            max_sequence_length=N_TXT)
        torch.save(dict(prompt_embeds=pe.cpu(), pooled_prompt_embeds=ppe.cpu(),
                        n_tokens_reales=n_real, truncado=n_full > N_TXT), f)
        log.info("  %s/%s: %d tokens reales%s", p["grupo"], p["prompt_id"], n_real,
                 " (TRUNCADO)" if n_full > N_TXT else "")


# ---------------------------------------------------------------------------
# Fase 2: imagen (transformer) con hooks
# ---------------------------------------------------------------------------
def make_pre_hook(block_idx, store, store_pre, counters, save_dtype, pre_rope_blocks):
    def pre_hook(module, args, kwargs):
        hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        ehs = kwargs.get("encoder_hidden_states")
        rope = kwargs.get("image_rotary_emb")
        if hs is None or ehs is None or rope is None:
            raise RuntimeError(f"Bloque {block_idx}: entradas incompletas en el hook")
        step = counters[block_idx]
        counters[block_idx] += 1
        with torch.no_grad():
            q, k, _, eq, ek, _ = _get_qkv_projections(module, hs, ehs)
            q = module.norm_q(q.unflatten(-1, (module.heads, -1)))
            k = module.norm_k(k.unflatten(-1, (module.heads, -1)))
            eq = module.norm_added_q(eq.unflatten(-1, (module.heads, -1)))
            ek = module.norm_added_k(ek.unflatten(-1, (module.heads, -1)))
            Q = torch.cat([eq, q], dim=1)          # (1, 512+4096, H, D)
            K = torch.cat([ek, k], dim=1)
            to_store = lambda X: X[0].permute(1, 0, 2).to(save_dtype).cpu().contiguous()
            if block_idx in pre_rope_blocks:
                store_pre[(block_idx, step)] = {"q": to_store(Q), "k": to_store(K)}
            Q = apply_rotary_emb(Q, rope, sequence_dim=1)
            K = apply_rotary_emb(K, rope, sequence_dim=1)
            store[(block_idx, step)] = {"q": to_store(Q), "k": to_store(K)}
    return pre_hook


def sanity_log(qk, n_real, heads=(0, 1, 2, 3)):
    """Fraccion de logits imagen->texto negativos (bloque 0, paso 0, tokens reales)."""
    x = qk[(0, 0)]
    fr = []
    for h in heads:
        Qi = x["q"][h, N_TXT:, :].float()           # imagen
        Kt = x["k"][h, :n_real, :].float()          # texto real
        s = Qi @ Kt.T
        fr.append(float((s < 0).float().mean()))
    return " ".join(f"h{h}={f*100:.1f}%" for h, f in zip(heads, fr))


def phase_image(args, prompts, dtype):
    pipe = FluxPipeline.from_pretrained(model_source(args), local_files_only=True, text_encoder=None,
                                        text_encoder_2=None, torch_dtype=dtype)
    setup_device(pipe, args)
    blocks = pipe.transformer.transformer_blocks
    assert len(blocks) == 19, f"Se esperaban 19 bloques dobles, hay {len(blocks)}"
    assert all(0 <= b < len(blocks) for b in args.blocks)

    manifest = args.out / args.dtype / "manifest.csv"
    new_manifest = not manifest.exists()
    mf = open(manifest, "a", newline="", encoding="utf-8")
    mw = csv.writer(mf)
    if new_manifest:
        mw.writerow(["grupo", "prompt_id", "seed", "n_tokens_reales", "truncado",
                     "segundos", "archivo"])

    for p in prompts:
        out_f = args.out / args.dtype / p["grupo"] / f"{p['prompt_id']}.pt"
        if out_f.exists():
            log.info("  ya existe %s, se omite", out_f)
            continue
        out_f.parent.mkdir(parents=True, exist_ok=True)
        emb = torch.load(args.out / args.dtype / "embeds" / f"{p['grupo']}_{p['prompt_id']}.pt")

        store, store_pre = {}, {}
        counters = {b: 0 for b in args.blocks}
        handles = [blocks[b].attn.register_forward_pre_hook(
                       make_pre_hook(b, store, store_pre, counters, dtype, set(args.pre_rope_blocks)),
                       with_kwargs=True)
                   for b in args.blocks]
        t0 = time.time()
        try:
            gen = torch.Generator().manual_seed(p["seed"])
            with torch.no_grad():
                _ = pipe(prompt_embeds=emb["prompt_embeds"].to(dtype),
                         pooled_prompt_embeds=emb["pooled_prompt_embeds"].to(dtype),
                         num_inference_steps=args.steps, guidance_scale=0.0,
                         max_sequence_length=N_TXT, output_type="latent", generator=gen)
        finally:
            for h in handles:
                h.remove()
        secs = time.time() - t0
        assert all(c == args.steps for c in counters.values()), f"Pasos capturados: {counters}"

        meta = dict(prompt_id=p["prompt_id"], grupo=p["grupo"], seed=p["seed"],
                    dtype=args.dtype, pasos=args.steps, bloques=args.blocks,
                    pre_rope_bloques=args.pre_rope_blocks, n_txt=N_TXT,
                    n_tokens_reales=emb["n_tokens_reales"], truncado=emb["truncado"],
                    torch=torch.__version__, diffusers=__import__("diffusers").__version__,
                    gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
                    hilos_cpu=torch.get_num_threads())
        torch.save(dict(meta=meta, qk=store, qk_pre_rope=store_pre), out_f)
        mw.writerow([p["grupo"], p["prompt_id"], p["seed"], emb["n_tokens_reales"],
                     emb["truncado"], f"{secs:.0f}", str(out_f)])
        mf.flush()
        log.info("  %s/%s: %.0f s | %%neg bloque0 paso0: %s", p["grupo"], p["prompt_id"],
                 secs, sanity_log(store, emb["n_tokens_reales"]))
        del store, store_pre
        gc.collect()
    mf.close()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path.home() / "proyecto_flux_cuantico")
    ap.add_argument("--phase", choices=["text", "image"], required=True)
    ap.add_argument("--dtype", choices=list(DTYPES), required=True)
    ap.add_argument("--groups", default="casos,coco_en,coco_es")
    ap.add_argument("--blocks", default="0,9,18")
    ap.add_argument("--pre-rope-blocks", default="0")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-prompts", type=int, default=None, help="prueba: p.ej. 1")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--model", dest="model_override", type=Path, default=None)
    ap.add_argument("--slice", default=None, help="subconjunto de prompts del grupo, p.ej. 0:5")
    args = ap.parse_args()
    args.blocks = [int(b) for b in args.blocks.split(",")]
    args.pre_rope_blocks = [int(b) for b in args.pre_rope_blocks.split(",") if b != ""]
    args.model = args.base / "modelos" / "flux1-schnell"
    args.out = args.base / "resultados" / "captura_revision"
    dtype = DTYPES[args.dtype]
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    prompts = load_prompts(args.base, args.groups.split(","), args.max_prompts)
    if args.slice:
        a, b = (int(x) for x in args.slice.split(":"))
        prompts = prompts[a:b]
    log.info("Modelo: %s", model_source(args))
    log.info("Fase %s | %s | %s | %d prompts | bloques %s | pasos %d",
             args.phase, args.dtype, args.device, len(prompts), args.blocks, args.steps)
    (args.out / args.dtype).mkdir(parents=True, exist_ok=True)
    with open(args.out / args.dtype / f"config_{args.phase}.json", "w") as f:
        json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                  f, indent=2)

    if args.phase == "text":
        phase_text(args, prompts, dtype)
    else:
        phase_image(args, prompts, dtype)
    log.info("Fase %s terminada.", args.phase)


if __name__ == "__main__":
    main()

"""
=============================================================================
ANEXO A (v3): Pipeline de Evaluacion con Kernel QNN entrenado
=============================================================================
Version 3: extiende v2 agregando una cuarta configuracion:

  1. Clasico denso
  2. Clasico submuestreado
  3. Cuantico submuestreado
  4. QNN submuestreado

La configuracion QNN usa los modelos LOCO entrenados en:

    resultados_qnn_final/modelos/model_seed<seed>_case<ID>.pt

y sustituye el sub-bloque img->txt de la atencion con scores predichos
por el HybridQNN entrenado, usando las mismas features del entrenamiento:

    q_pca(16) + k_pca(16) + fidelity + norm_q_full + norm_k_full = 35

Puntos metodologicos importantes:

  - El patron de submuestreo es identico al de v2:
        torch.manual_seed(42)
        img_idxs = torch.randint(...)
        txt_idxs = torch.randint(...)

  - El PCA se ajusta igual que en v2 mediante SwapTestQuantumKernel.fit_pca.

  - El QNN se evalua en el mismo punto de inyeccion que el kernel cuantico:
        attn_scores[:, target_head, n_txt:, :n_txt] = quantum_block

  - Para el QNN, quantum_block contiene directamente el score clasico
    predicho por el modelo entrenado. NO se multiplica por sqrt(D),
    porque el objetivo de entrenamiento del QNN fue classical_raw_score,
    que ya esta en escala de logit de atencion clasica.

  - Se calcula KL por fila normalizando cada fila del bloque img->txt.
    Esto reproduce el ancla validada:
        KL(classic_subsampled || quantum_subsampled) ~= 0.5415

Salidas principales:

    resultados/recaptura_v3_qnn/imagenes/<id>_attn_matrices.pt
    resultados/recaptura_v3_qnn/resultados_finales_ablation_qnn.csv
    resultados/recaptura_v3_qnn/resultados_checkpoint.csv
    resultados/recaptura_v3_qnn/raw_pairs/<id>_raw_pairs.npz
    resultados/recaptura_v3_qnn/raw_pairs_qnn/<id>_qnn_pairs.npz

Autor: CYALAB
Fecha: Agosto 2026
=============================================================================
"""

import os
import gc
import sys
import time
import argparse
import logging
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path("/mnt/scratch/EXTERNOS/upp/hpc-user-k7q2/proyecto_flux_cuantico")
sys.path.insert(0, str(BASE_DIR))

from diffusers import FluxPipeline
from diffusers.models.transformers.transformer_flux import _get_qkv_projections
from diffusers.models.embeddings import apply_rotary_emb

import pennylane as qml
from sklearn.decomposition import PCA

import train_qnn_real_v2 as T
T.quantum_circuit = T.build_quantum_circuit("backprop", "default.qubit")
from train_qnn_real_v2 import HybridQNN


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(BASE_DIR / "evaluacion_quantum_ablation_v3_qnn.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURACION REPRODUCIBLE
# =============================================================================
def set_seeds(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# CARGA DEL DATASET
# =============================================================================
def load_clinical_dataset(csv_path: str) -> list:
    if not os.path.isabs(csv_path):
        csv_path = BASE_DIR / "datos" / csv_path

    logger.info(f"Cargando dataset desde: {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encontro: {csv_path}")

    df = pd.read_csv(csv_path)
    prompts_data = []
    for _, row in df.iterrows():
        prompts_data.append({
            "id": str(row["id"]).strip(),
            "prompt": str(row["diagnostico"]).strip(),
            "region": str(row.get("region", "Desconocida")).strip()
        })

    logger.info(f"Dataset cargado: {len(prompts_data)} casos validos.")
    return prompts_data


# =============================================================================
# KERNEL CUANTICO CON PCA
# =============================================================================
class SwapTestQuantumKernel:
    def __init__(self, n_qubits_per_vector: int = 4):
        self.n = n_qubits_per_vector
        self.total_qubits = 2 * self.n + 1
        self.dev = qml.device("default.qubit", wires=self.total_qubits)
        self.pca = PCA(n_components=2 ** n_qubits_per_vector)
        self.pca_fitted = False
        self._build_qnode()

    def _build_qnode(self):
        n = self.n

        @qml.qnode(self.dev, interface="torch")
        def circuit(q_vec, k_vec):
            q_vec = torch.clamp(q_vec.float(), -1e3, 1e3)
            k_vec = torch.clamp(k_vec.float(), -1e3, 1e3)

            reg_a = list(range(1, n + 1))
            reg_b = list(range(n + 1, 2 * n + 1))

            qml.AmplitudeEmbedding(features=q_vec, wires=reg_a, normalize=True, pad_with=0.0)
            qml.AmplitudeEmbedding(features=k_vec, wires=reg_b, normalize=True, pad_with=0.0)

            qml.Hadamard(wires=0)
            for a, b in zip(reg_a, reg_b):
                qml.CSWAP(wires=[0, a, b])
            qml.Hadamard(wires=0)

            return qml.probs(wires=0)

        self.circuit = circuit

    def fit_pca(self, q_img_block: torch.Tensor, k_txt_block: torch.Tensor):
        all_vectors = torch.cat([
            q_img_block.reshape(-1, q_img_block.shape[-1]),
            k_txt_block.reshape(-1, k_txt_block.shape[-1])
        ], dim=0).float().cpu().numpy()

        self.pca.fit(all_vectors)
        self.pca_fitted = True
        logger.info(
            f"PCA ajustado: varianza explicada = "
            f"{self.pca.explained_variance_ratio_.sum():.4f}"
        )

    def __call__(self, q_vec: np.ndarray, k_vec: np.ndarray) -> float:
        q_pca = self.pca.transform(q_vec.reshape(1, -1))[0]
        k_pca = self.pca.transform(k_vec.reshape(1, -1))[0]

        self.last_q_pca = q_pca
        self.last_k_pca = k_pca

        q_tensor = torch.tensor(q_pca, dtype=torch.float32)
        k_tensor = torch.tensor(k_pca, dtype=torch.float32)

        probs = self.circuit(q_tensor, k_tensor)
        return float(2.0 * probs[0].item() - 1.0)


# =============================================================================
# PROCESADOR DE ATENCION HIBRIDO
# =============================================================================
class QuantumHybridAttnProcessor:
    def __init__(self, quantum_kernel_fn, n_txt_tokens=512, target_head=0, scale=1.0, bias=0.0):
        self.quantum_kernel_fn = quantum_kernel_fn
        self.n_txt = n_txt_tokens
        self.target_head = target_head
        self.scale = torch.nn.Parameter(torch.tensor(scale))
        self.bias = torch.nn.Parameter(torch.tensor(bias))
        self.captured_attn_weights = None

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None
    ):
        query, key, value, enc_q, enc_k, enc_v = _get_qkv_projections(
            attn,
            hidden_states,
            encoder_hidden_states
        )

        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        enc_q = attn.norm_added_q(enc_q.unflatten(-1, (attn.heads, -1)))
        enc_k = attn.norm_added_k(enc_k.unflatten(-1, (attn.heads, -1)))
        enc_v = enc_v.unflatten(-1, (attn.heads, -1))

        Q = torch.cat([enc_q, query], dim=1)
        K = torch.cat([enc_k, key], dim=1)
        V = torch.cat([enc_v, value], dim=1)

        Q = apply_rotary_emb(Q, image_rotary_emb, sequence_dim=1)
        K = apply_rotary_emb(K, image_rotary_emb, sequence_dim=1)

        scale = Q.shape[-1] ** -0.5
        attn_scores = torch.einsum("bqhd,bkhd->bhqk", Q, K) * scale

        n_txt = self.n_txt
        q_img_block = Q[:, n_txt:, self.target_head, :]
        k_txt_block = K[:, :n_txt, self.target_head, :]

        quantum_block = self.quantum_kernel_fn(q_img_block, k_txt_block)
        attn_scores[:, self.target_head, n_txt:, :n_txt] = (
            self.scale * quantum_block + self.bias
        )

        attn_weights = torch.softmax(attn_scores, dim=-1)
        self.captured_attn_weights = attn_weights.detach().cpu().clone()

        out = torch.einsum("bhqk,bkhd->bqhd", attn_weights, V).flatten(2, 3)
        encoder_out, hidden_out = out.split_with_sizes(
            [n_txt, out.shape[1] - n_txt],
            dim=1
        )

        hidden_out = attn.to_out[1](attn.to_out[0](hidden_out.contiguous()))
        encoder_out = attn.to_add_out(encoder_out.contiguous())

        return hidden_out, encoder_out


# =============================================================================
# CARGA Y USO DEL QNN ENTRENADO
# =============================================================================
def load_qnn_model_for_case(case_id: str, qnn_seed: int):
    model_path = (
        BASE_DIR
        / "resultados_qnn_final"
        / "modelos"
        / f"model_seed{qnn_seed}_case{case_id}.pt"
    )

    if not model_path.exists():
        raise FileNotFoundError(f"No existe modelo QNN para caso {case_id}: {model_path}")

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)

    model = HybridQNN(n_input=35)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    bundle = {
        "model": model,
        "scaler_X_mean": torch.tensor(ckpt["scaler_X_mean"], dtype=torch.float32),
        "scaler_X_scale": torch.tensor(ckpt["scaler_X_scale"], dtype=torch.float32),
        "scaler_y_mean": float(ckpt["scaler_y_mean"][0]),
        "scaler_y_scale": float(ckpt["scaler_y_scale"][0]),
        "path": str(model_path),
    }

    logger.info(f"[{case_id}] Modelo QNN cargado: {model_path}")
    return bundle


def qnn_predict_scores(qnn_bundle: dict, X_np: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model = qnn_bundle["model"]
    mean = qnn_bundle["scaler_X_mean"]
    scale = qnn_bundle["scaler_X_scale"]

    X = torch.tensor(X_np, dtype=torch.float32)
    Xs = (X - mean) / scale

    outs = []
    with torch.no_grad():
        for i in range(0, len(Xs), batch_size):
            outs.append(model(Xs[i:i + batch_size]).squeeze(1))

    y_std = torch.cat(outs).cpu().numpy()
    y = y_std * qnn_bundle["scaler_y_scale"] + qnn_bundle["scaler_y_mean"]
    return y.astype(np.float32)


# =============================================================================
# KERNELS PARA ABLATION
# =============================================================================
def quantum_kernel_fn(q_img_block, k_txt_block, sample_size=2000, q_kernel=None, capture_state=None):
    """Kernel cuantico con submuestreo + captura de posiciones y paso."""
    B, n_img, D = q_img_block.shape
    _, n_txt, _ = k_txt_block.shape

    if not q_kernel.pca_fitted:
        q_kernel.fit_pca(q_img_block, k_txt_block)

    torch.manual_seed(42)

    capture_state["current_step"] += 1
    step_idx = capture_state["current_step"]

    img_idxs = torch.randint(0, n_img, (sample_size // 2,))
    txt_idxs = torch.randint(0, n_txt, (sample_size // 2,))

    sampled_out = torch.zeros(B, n_img, n_txt, device=q_img_block.device)

    for i, j in zip(img_idxs, txt_idxs):
        i_int = int(i.item())
        j_int = int(j.item())

        capture_state["img_idx"].append(i_int)
        capture_state["txt_idx"].append(j_int)
        capture_state["step"].append(step_idx)

        q_t = q_img_block[0, i, :].float().cpu().numpy()
        k_t = k_txt_block[0, j, :].float().cpu().numpy()

        raw_fidelity = q_kernel(q_t, k_t)
        sampled_out[0, i, j] = raw_fidelity

        if capture_state is not None:
            capture_state["quantum_raw_fidelity"].append(float(raw_fidelity))
            capture_state["quantum_i"].append(i_int)
            capture_state["quantum_j"].append(j_int)
            capture_state["q_pca"].append(q_kernel.last_q_pca.copy())
            capture_state["k_pca"].append(q_kernel.last_k_pca.copy())
            capture_state["norm_q_full"].append(float(np.linalg.norm(q_t)))
            capture_state["norm_k_full"].append(float(np.linalg.norm(k_t)))

    return sampled_out * (D ** 0.5)


def classic_dense_kernel(q_img_block, k_txt_block, sample_size=None, q_kernel=None):
    """Kernel clasico denso."""
    D = q_img_block.shape[-1]
    q = q_img_block.float()
    k = k_txt_block.float()
    scores = torch.bmm(q, k.transpose(1, 2)) * (D ** -0.5)
    return scores


def classic_subsampled_kernel(q_img_block, k_txt_block, sample_size=2000, q_kernel=None, capture_state=None):
    """Kernel clasico submuestreado con el mismo patron del cuantico."""
    B, n_img, D = q_img_block.shape
    _, n_txt, _ = k_txt_block.shape

    sampled_out = torch.zeros(B, n_img, n_txt, device=q_img_block.device)

    torch.manual_seed(42)
    img_idxs = torch.randint(0, n_img, (sample_size // 2,))
    txt_idxs = torch.randint(0, n_txt, (sample_size // 2,))

    D_scale = D ** -0.5

    for i, j in zip(img_idxs, txt_idxs):
        i_int = int(i.item())
        j_int = int(j.item())

        q_vec = q_img_block[0, i, :].float()
        k_vec = k_txt_block[0, j, :].float()

        score = torch.dot(q_vec, k_vec) * D_scale
        sampled_out[0, i, j] = score

        if capture_state is not None:
            capture_state["classical_raw_score"].append(float(score.item()))
            capture_state["classical_i"].append(i_int)
            capture_state["classical_j"].append(j_int)

    return sampled_out


def qnn_subsampled_kernel(
    q_img_block,
    k_txt_block,
    sample_size=2000,
    q_kernel=None,
    qnn_bundle=None,
    capture_state=None,
    prompt_id=None,
    strict_pca_check=True
):
    """
    Kernel QNN submuestreado.

    Usa el mismo patron de posiciones que quantum_kernel_fn:
        torch.manual_seed(42)
        randint sobre n_img y n_txt

    Para cada par (i,j) construye la feature:
        q_pca(16) + k_pca(16) + fidelity + norm_q + norm_k

    y predice el score clasico con el HybridQNN entrenado.

    IMPORTANTE:
    Retorna scores en escala clasica directamente.
    NO multiplica por sqrt(D), porque el QNN fue entrenado contra
    classical_raw_score.
    """
    B, n_img, D = q_img_block.shape
    _, n_txt, _ = k_txt_block.shape

    if not q_kernel.pca_fitted:
        raise RuntimeError(
            "q_kernel.pca_fitted=False en qnn_subsampled_kernel. "
            "El PCA debe haberse ajustado antes, igual que en v2."
        )

    torch.manual_seed(42)

    capture_state["qnn_current_step"] += 1
    step_idx = capture_state["qnn_current_step"]

    img_idxs = torch.randint(0, n_img, (sample_size // 2,))
    txt_idxs = torch.randint(0, n_txt, (sample_size // 2,))

    sampled_out = torch.zeros(B, n_img, n_txt, device=q_img_block.device)

    q_pcas = []
    k_pcas = []
    fidelities = []
    norm_qs = []
    norm_ks = []
    img_list = []
    txt_list = []

    for i, j in zip(img_idxs, txt_idxs):
        i_int = int(i.item())
        j_int = int(j.item())

        q_t = q_img_block[0, i, :].float().cpu().numpy()
        k_t = k_txt_block[0, j, :].float().cpu().numpy()

        raw_fidelity = q_kernel(q_t, k_t)

        q_pcas.append(q_kernel.last_q_pca.copy())
        k_pcas.append(q_kernel.last_k_pca.copy())
        fidelities.append(float(raw_fidelity))
        norm_qs.append(float(np.linalg.norm(q_t)))
        norm_ks.append(float(np.linalg.norm(k_t)))
        img_list.append(i_int)
        txt_list.append(j_int)

    q_pcas_np = np.array(q_pcas, dtype=np.float32)
    k_pcas_np = np.array(k_pcas, dtype=np.float32)
    fidelities_np = np.array(fidelities, dtype=np.float32)
    norm_qs_np = np.array(norm_qs, dtype=np.float32)
    norm_ks_np = np.array(norm_ks, dtype=np.float32)

    X = np.concatenate([
        q_pcas_np,
        k_pcas_np,
        fidelities_np[:, None],
        norm_qs_np[:, None],
        norm_ks_np[:, None],
    ], axis=1).astype(np.float32)

    qnn_scores = qnn_predict_scores(qnn_bundle, X, batch_size=512)

    # Asercion PCA contra recaptura_v2 en el primer paso del caso.
    # Esta verificacion valida que el PCA y el patron de muestreo siguen
    # siendo compatibles con los datos usados para entrenar el QNN.
    if strict_pca_check and step_idx == 0 and not capture_state["qnn_pca_check_done"]:
        ref_path = (
            BASE_DIR
            / "resultados"
            / "recaptura_v2"
            / "raw_pairs"
            / f"{prompt_id}_raw_pairs.npz"
        )

        if ref_path.exists():
            ref = np.load(ref_path)
            m = ref["step"] == 0
            ref_q = ref["q_pca"][m][:len(q_pcas_np)].astype(np.float32)
            ref_k = ref["k_pca"][m][:len(k_pcas_np)].astype(np.float32)

            if len(ref_q) == len(q_pcas_np):
                max_dq = float(np.max(np.abs(ref_q - q_pcas_np)))
                max_dk = float(np.max(np.abs(ref_k - k_pcas_np)))

                logger.info(
                    f"[{prompt_id}] PCA check step 0: "
                    f"max|dq|={max_dq:.3e}, max|dk|={max_dk:.3e}"
                )

                if max_dq > 1e-4 or max_dk > 1e-4:
                    raise AssertionError(
                        f"[{prompt_id}] PCA check fallo: "
                        f"max|dq|={max_dq:.3e}, max|dk|={max_dk:.3e}"
                    )
            else:
                logger.warning(
                    f"[{prompt_id}] PCA check omitido: longitud ref={len(ref_q)} "
                    f"vs actual={len(q_pcas_np)}"
                )
        else:
            logger.warning(f"[{prompt_id}] No existe referencia PCA: {ref_path}")

        capture_state["qnn_pca_check_done"] = True

    for idx, (i_int, j_int) in enumerate(zip(img_list, txt_list)):
        sampled_out[0, i_int, j_int] = float(qnn_scores[idx])

        capture_state["qnn_score"].append(float(qnn_scores[idx]))
        capture_state["qnn_fidelity_feature"].append(float(fidelities_np[idx]))
        capture_state["qnn_i"].append(i_int)
        capture_state["qnn_j"].append(j_int)
        capture_state["qnn_step"].append(step_idx)
        capture_state["qnn_q_pca"].append(q_pcas_np[idx].copy())
        capture_state["qnn_k_pca"].append(k_pcas_np[idx].copy())
        capture_state["qnn_norm_q_full"].append(float(norm_qs_np[idx]))
        capture_state["qnn_norm_k_full"].append(float(norm_ks_np[idx]))

    return sampled_out


# =============================================================================
# GUARDADO DE PARES CRUDOS
# =============================================================================
def save_raw_pairs(capture_state: dict, output_path: Path, prompt_id: str):
    """
    Guarda los pares crudos de la parte v2:
        classical_scores, fidelity, q_pca, k_pca,
        norm_q_full, norm_k_full, img_idx, txt_idx, step
    """
    n_classical = len(capture_state["classical_raw_score"])
    n_quantum = len(capture_state["quantum_raw_fidelity"])

    if n_classical == 0 or n_quantum == 0:
        logger.warning(
            f"[{prompt_id}] captura vacia "
            f"(classical={n_classical}, quantum={n_quantum}), no se guarda raw_pairs."
        )
        return

    if n_classical != n_quantum:
        logger.warning(
            f"[{prompt_id}] longitudes distintas: classical={n_classical} "
            f"vs quantum={n_quantum}. Truncando al minimo comun."
        )

    n = min(n_classical, n_quantum)

    idx_match = (
        capture_state["classical_i"][:n] == capture_state["quantum_i"][:n]
        and capture_state["classical_j"][:n] == capture_state["quantum_j"][:n]
    )

    if not idx_match:
        logger.warning(
            f"[{prompt_id}] indices (i,j) de classic_subsampled y quantum "
            f"NO coinciden exactamente."
        )

    raw_dir = output_path / "raw_pairs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    npz_path = raw_dir / f"{prompt_id}_raw_pairs.npz"

    np.savez(
        npz_path,
        classical_scores=np.array(capture_state["classical_raw_score"][:n]),
        fidelity=np.array(capture_state["quantum_raw_fidelity"][:n]),
        q_pca=np.array(capture_state["q_pca"][:n]),
        k_pca=np.array(capture_state["k_pca"][:n]),
        norm_q_full=np.array(capture_state["norm_q_full"][:n]),
        norm_k_full=np.array(capture_state["norm_k_full"][:n]),
        img_idx=np.array(capture_state["img_idx"][:n]),
        txt_idx=np.array(capture_state["txt_idx"][:n]),
        step=np.array(capture_state["step"][:n]),
    )

    pd.DataFrame({
        "classical_i": capture_state["classical_i"][:n],
        "classical_j": capture_state["classical_j"][:n],
        "quantum_i": capture_state["quantum_i"][:n],
        "quantum_j": capture_state["quantum_j"][:n],
    }).to_csv(raw_dir / f"{prompt_id}_raw_pairs_indices.csv", index=False)

    logger.info(
        f"[{prompt_id}] raw_pairs guardado: {npz_path} "
        f"(n={n}, indices_ok={idx_match})"
    )


def save_qnn_pairs(capture_state: dict, output_path: Path, prompt_id: str):
    """Guarda los pares evaluados por el QNN."""
    n = len(capture_state["qnn_score"])

    if n == 0:
        logger.warning(f"[{prompt_id}] captura QNN vacia, no se guarda qnn_pairs.")
        return

    raw_dir = output_path / "raw_pairs_qnn"
    raw_dir.mkdir(parents=True, exist_ok=True)

    npz_path = raw_dir / f"{prompt_id}_qnn_pairs.npz"

    np.savez(
        npz_path,
        qnn_score=np.array(capture_state["qnn_score"]),
        fidelity_feature=np.array(capture_state["qnn_fidelity_feature"]),
        q_pca=np.array(capture_state["qnn_q_pca"]),
        k_pca=np.array(capture_state["qnn_k_pca"]),
        norm_q_full=np.array(capture_state["qnn_norm_q_full"]),
        norm_k_full=np.array(capture_state["qnn_norm_k_full"]),
        img_idx=np.array(capture_state["qnn_i"]),
        txt_idx=np.array(capture_state["qnn_j"]),
        step=np.array(capture_state["qnn_step"]),
    )

    logger.info(f"[{prompt_id}] qnn_pairs guardado: {npz_path} (n={n})")


# =============================================================================
# METRICAS
# =============================================================================
def rowwise_kl(P: torch.Tensor, Q: torch.Tensor, eps: float = 1e-8) -> float:
    """
    KL promedio por fila.

    Cada fila del bloque img->txt se interpreta como distribucion condicional
    sobre los tokens de texto. Se normaliza fila a fila.
    """
    P = P.float() + eps
    Q = Q.float() + eps

    P = P / P.sum(dim=1, keepdim=True)
    Q = Q / Q.sum(dim=1, keepdim=True)

    kl = torch.sum(P * torch.log(P / Q), dim=1)
    return float(kl.mean().item())


def row_mass(M: torch.Tensor) -> float:
    """Masa promedio del bloque img->txt antes de renormalizar filas."""
    return float(M.float().sum(dim=1).mean().item())


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================
def run_evaluation(
    csv_path: str,
    max_cases: int = 10,
    output_dir: str = None,
    qnn_seed: int = 42,
    strict_pca_check: bool = True
):
    set_seeds(42)

    if output_dir is None:
        output_dir = BASE_DIR / "resultados" / "recaptura_v3_qnn"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "imagenes").mkdir(exist_ok=True)

    all_prompts = load_clinical_dataset(csv_path)

    if max_cases > 0:
        all_prompts = all_prompts[:max_cases]
        logger.info(f"Ejecutando experimento v3 con {max_cases} casos.")

    logger.info("Cargando FLUX.1-schnell...")
    model_path = BASE_DIR / "modelos" / "flux1-schnell"

    if model_path.exists():
        pipe = FluxPipeline.from_pretrained(str(model_path), torch_dtype=torch.bfloat16)
    else:
        pipe = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell",
            torch_dtype=torch.bfloat16
        )

    pipe.enable_sequential_cpu_offload()
    logger.info("Modelo FLUX cargado.")

    original_processor = pipe.transformer.transformer_blocks[0].attn.processor

    q_kernel = SwapTestQuantumKernel(n_qubits_per_vector=4)

    capture_state = {
        "classical_raw_score": [],
        "classical_i": [],
        "classical_j": [],

        "quantum_raw_fidelity": [],
        "quantum_i": [],
        "quantum_j": [],

        "q_pca": [],
        "k_pca": [],
        "norm_q_full": [],
        "norm_k_full": [],

        "img_idx": [],
        "txt_idx": [],
        "step": [],
        "current_step": -1,

        "qnn_score": [],
        "qnn_fidelity_feature": [],
        "qnn_i": [],
        "qnn_j": [],
        "qnn_step": [],
        "qnn_q_pca": [],
        "qnn_k_pca": [],
        "qnn_norm_q_full": [],
        "qnn_norm_k_full": [],
        "qnn_current_step": -1,
        "qnn_pca_check_done": False,
    }

    def reset_capture_state():
        for key in capture_state:
            if key in ["current_step", "qnn_current_step"]:
                capture_state[key] = -1
            elif key == "qnn_pca_check_done":
                capture_state[key] = False
            else:
                capture_state[key].clear()

    def q_kernel_fn_wrapper(q_img, k_txt):
        return quantum_kernel_fn(
            q_img,
            k_txt,
            sample_size=2000,
            q_kernel=q_kernel,
            capture_state=capture_state
        )

    classic_dense_processor = QuantumHybridAttnProcessor(
        quantum_kernel_fn=lambda q, k: classic_dense_kernel(q, k),
        n_txt_tokens=512,
        target_head=0,
        scale=1.0,
        bias=0.0
    )

    classic_subsampled_processor = QuantumHybridAttnProcessor(
        quantum_kernel_fn=lambda q, k: classic_subsampled_kernel(
            q,
            k,
            sample_size=2000,
            capture_state=capture_state
        ),
        n_txt_tokens=512,
        target_head=0,
        scale=1.0,
        bias=0.0
    )

    quantum_subsampled_processor = QuantumHybridAttnProcessor(
        quantum_kernel_fn=q_kernel_fn_wrapper,
        n_txt_tokens=512,
        target_head=0,
        scale=1.0,
        bias=0.0
    )

    results = []
    n_txt = 512

    for prompt_data in tqdm(all_prompts, desc="Evaluando casos v3"):
        prompt_id = prompt_data["id"]
        prompt_text = prompt_data["prompt"]

        reset_capture_state()

        res = {
            "id": prompt_id,
            "region": prompt_data["region"],
            "prompt": prompt_text,
            "status": "error",
            "qnn_seed": qnn_seed,

            "kl_dense_vs_quantum": "N/A",
            "kl_sub_vs_quantum": "N/A",
            "kl_dense_vs_sub": "N/A",

            "kl_dense_vs_qnn": "N/A",
            "kl_sub_vs_qnn": "N/A",
            "kl_quantum_vs_qnn": "N/A",

            "mass_dense": "N/A",
            "mass_sub": "N/A",
            "mass_quantum": "N/A",
            "mass_qnn": "N/A",
        }

        try:
            qnn_bundle = load_qnn_model_for_case(prompt_id, qnn_seed)

            # -----------------------------------------------------------------
            # Config 1: CLASICO DENSO
            # -----------------------------------------------------------------
            logger.info(f"[{prompt_id}] Configuracion 1: Clasico denso")
            pipe.transformer.transformer_blocks[0].attn.processor = classic_dense_processor
            set_seeds(42)

            start_time = time.time()
            img_classic_dense = pipe(
                prompt_text,
                num_inference_steps=4,
                generator=torch.Generator().manual_seed(42)
            ).images[0]
            time_classic_dense = time.time() - start_time

            img_classic_dense.save(output_path / "imagenes" / f"{prompt_id}_classic_dense.png")
            classic_dense_attn = classic_dense_processor.captured_attn_weights
            torch.cuda.empty_cache()

            # -----------------------------------------------------------------
            # Config 2: CLASICO SUBMUESTREADO
            # -----------------------------------------------------------------
            logger.info(f"[{prompt_id}] Configuracion 2: Clasico submuestreado")
            pipe.transformer.transformer_blocks[0].attn.processor = classic_subsampled_processor
            set_seeds(42)

            img_classic_sub = pipe(
                prompt_text,
                num_inference_steps=4,
                generator=torch.Generator().manual_seed(42)
            ).images[0]

            img_classic_sub.save(output_path / "imagenes" / f"{prompt_id}_classic_subsampled.png")
            classic_sub_attn = classic_subsampled_processor.captured_attn_weights
            torch.cuda.empty_cache()

            # -----------------------------------------------------------------
            # Config 3: CUANTICO SUBMUESTREADO
            # -----------------------------------------------------------------
            logger.info(f"[{prompt_id}] Configuracion 3: Cuantico submuestreado")
            pipe.transformer.transformer_blocks[0].attn.processor = quantum_subsampled_processor
            set_seeds(42)

            start_time = time.time()
            img_quantum = pipe(
                prompt_text,
                num_inference_steps=4,
                generator=torch.Generator().manual_seed(42)
            ).images[0]
            time_quantum = time.time() - start_time

            img_quantum.save(output_path / "imagenes" / f"{prompt_id}_quantum.png")
            quantum_attn = quantum_subsampled_processor.captured_attn_weights

            save_raw_pairs(capture_state, output_path, prompt_id)
            torch.cuda.empty_cache()

            # -----------------------------------------------------------------
            # Config 4: QNN SUBMUESTREADO
            # -----------------------------------------------------------------
            logger.info(f"[{prompt_id}] Configuracion 4: QNN submuestreado")

            def qnn_kernel_wrapper(q_img, k_txt):
                return qnn_subsampled_kernel(
                    q_img,
                    k_txt,
                    sample_size=2000,
                    q_kernel=q_kernel,
                    qnn_bundle=qnn_bundle,
                    capture_state=capture_state,
                    prompt_id=prompt_id,
                    strict_pca_check=strict_pca_check
                )

            qnn_subsampled_processor = QuantumHybridAttnProcessor(
                quantum_kernel_fn=qnn_kernel_wrapper,
                n_txt_tokens=512,
                target_head=0,
                scale=1.0,
                bias=0.0
            )

            pipe.transformer.transformer_blocks[0].attn.processor = qnn_subsampled_processor
            set_seeds(42)

            start_time = time.time()
            img_qnn = pipe(
                prompt_text,
                num_inference_steps=4,
                generator=torch.Generator().manual_seed(42)
            ).images[0]
            time_qnn = time.time() - start_time

            img_qnn.save(output_path / "imagenes" / f"{prompt_id}_qnn.png")
            qnn_attn = qnn_subsampled_processor.captured_attn_weights

            save_qnn_pairs(capture_state, output_path, prompt_id)
            torch.cuda.empty_cache()

            # -----------------------------------------------------------------
            # KLs y guardado de matrices
            # -----------------------------------------------------------------
            if (
                classic_dense_attn is not None
                and classic_sub_attn is not None
                and quantum_attn is not None
                and qnn_attn is not None
            ):
                c_dense_block = classic_dense_attn[0, 0, n_txt:, :n_txt].clone().float()
                c_sub_block = classic_sub_attn[0, 0, n_txt:, :n_txt].clone().float()
                q_sub_block = quantum_attn[0, 0, n_txt:, :n_txt].clone().float()
                qnn_sub_block = qnn_attn[0, 0, n_txt:, :n_txt].clone().float()

                torch.save({
                    "classic_dense": c_dense_block,
                    "classic_subsampled": c_sub_block,
                    "quantum_subsampled": q_sub_block,
                    "qnn_subsampled": qnn_sub_block,
                    "prompt_id": prompt_id,
                    "qnn_seed": qnn_seed,
                    "qnn_model": qnn_bundle["path"],
                }, output_path / "imagenes" / f"{prompt_id}_attn_matrices.pt")

                kl_dense_vs_quantum = rowwise_kl(c_dense_block, q_sub_block)
                kl_sub_vs_quantum = rowwise_kl(c_sub_block, q_sub_block)
                kl_dense_vs_sub = rowwise_kl(c_dense_block, c_sub_block)

                kl_dense_vs_qnn = rowwise_kl(c_dense_block, qnn_sub_block)
                kl_sub_vs_qnn = rowwise_kl(c_sub_block, qnn_sub_block)
                kl_quantum_vs_qnn = rowwise_kl(q_sub_block, qnn_sub_block)

                res["kl_dense_vs_quantum"] = round(kl_dense_vs_quantum, 6)
                res["kl_sub_vs_quantum"] = round(kl_sub_vs_quantum, 6)
                res["kl_dense_vs_sub"] = round(kl_dense_vs_sub, 6)

                res["kl_dense_vs_qnn"] = round(kl_dense_vs_qnn, 6)
                res["kl_sub_vs_qnn"] = round(kl_sub_vs_qnn, 6)
                res["kl_quantum_vs_qnn"] = round(kl_quantum_vs_qnn, 6)

                res["mass_dense"] = round(row_mass(c_dense_block), 6)
                res["mass_sub"] = round(row_mass(c_sub_block), 6)
                res["mass_quantum"] = round(row_mass(q_sub_block), 6)
                res["mass_qnn"] = round(row_mass(qnn_sub_block), 6)

                logger.info(
                    f"[{prompt_id}] KL sub||quantum={kl_sub_vs_quantum:.6f} | "
                    f"sub||qnn={kl_sub_vs_qnn:.6f} | "
                    f"dense||sub={kl_dense_vs_sub:.6f}"
                )

            res["status"] = "success"
            res["time_classic_dense_s"] = round(time_classic_dense, 3)
            res["time_quantum_s"] = round(time_quantum, 3)
            res["time_qnn_s"] = round(time_qnn, 3)
            res["n_raw_pairs_capturados"] = len(capture_state["classical_raw_score"])
            res["n_qnn_pairs_capturados"] = len(capture_state["qnn_score"])

        except Exception as e:
            logger.exception(f"Error en {prompt_id}: {e}")
            res["error"] = str(e)

        results.append(res)
        pd.DataFrame(results).to_csv(output_path / "resultados_checkpoint.csv", index=False)

        torch.cuda.empty_cache()
        gc.collect()

    pipe.transformer.transformer_blocks[0].attn.processor = original_processor

    df_results = pd.DataFrame(results)
    out_csv = output_path / "resultados_finales_ablation_qnn.csv"
    df_results.to_csv(out_csv, index=False)

    logger.info(f"Experimento v3 completado. Resultados en: {output_path}")
    logger.info(f"CSV final: {out_csv}")

    # Resumen agregado rapido en log
    ok = df_results[df_results["status"] == "success"].copy()
    if len(ok) > 0:
        logger.info("=" * 70)
        logger.info("RESUMEN AGREGADO v3")
        logger.info("=" * 70)

        metric_cols = [
            "kl_dense_vs_quantum",
            "kl_sub_vs_quantum",
            "kl_dense_vs_sub",
            "kl_dense_vs_qnn",
            "kl_sub_vs_qnn",
            "kl_quantum_vs_qnn",
            "mass_dense",
            "mass_sub",
            "mass_quantum",
            "mass_qnn",
        ]

        for col in metric_cols:
            vals = pd.to_numeric(ok[col], errors="coerce")
            logger.info(f"{col}: {vals.mean():.6f} +/- {vals.std():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Experimento de Ablation v3 - kernel QNN entrenado"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="dataset_musculoesqueletico_valido.csv"
    )
    parser.add_argument(
        "--max_cases",
        type=int,
        default=10,
        help="10 casos, los mismos del entrenamiento"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None
    )
    parser.add_argument(
        "--qnn_seed",
        type=int,
        default=42,
        help="Semilla del modelo LOCO QNN a usar"
    )
    parser.add_argument(
        "--no_strict_pca_check",
        action="store_true",
        help="Desactiva la asercion estricta de PCA contra recaptura_v2"
    )

    args = parser.parse_args()

    run_evaluation(
        csv_path=args.csv,
        max_cases=args.max_cases,
        output_dir=args.output_dir,
        qnn_seed=args.qnn_seed,
        strict_pca_check=not args.no_strict_pca_check
    )
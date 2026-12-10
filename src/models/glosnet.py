from __future__ import annotations
import zipfile
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from peft import TaskType, get_peft_model
from torch import nn

from src.configs import ModelConfigs
from src.models.base_model import BaseModel
from src.models.balm import get_peft_config
import io


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def protein_sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.strip().encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Distance-matrix store  (unchanged)
# ---------------------------------------------------------------------------

class StructuralDistanceMatrixStore:
    """
    Resolve precomputed protein distance matrices by stable sequence hash.
    """

    def __init__(self, matrix_dir: str):
        self.matrix_dir = Path(matrix_dir)
        self.sequence_to_path = self._load_indices(self.matrix_dir)
        self._cache: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _resolve_index_path(raw_path: str, index_file: Path) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        if candidate.exists():
            return candidate
        by_name = index_file.parent / candidate.name
        if by_name.exists():
            return by_name
        return candidate

    @classmethod
    def _load_indices(cls, matrix_dir: Path) -> Dict[str, Path]:
        sequence_to_path: Dict[str, Path] = {}
        if not matrix_dir.exists():
            return sequence_to_path

        for index_file in matrix_dir.rglob("protein_index.json"):
            with open(index_file) as handle:
                index = json.load(handle)

            for protein_id, info in index.items():
                sequence = info.get("sequence")
                if not sequence:
                    continue
                sequence_key = info.get("sequence_hash") or protein_sequence_hash(sequence)
                raw_npz_path = info.get("npz_file") or f"{protein_id}.npz"
                sequence_to_path.setdefault(
                    sequence_key,
                    cls._resolve_index_path(raw_npz_path, index_file),
                )

        return sequence_to_path

    def _path_for_sequence(self, sequence: str) -> Tuple[str, Path]:
        sequence_key = protein_sequence_hash(sequence)
        path = self.sequence_to_path.get(sequence_key)
        if path is None:
            direct_path = self.matrix_dir / f"{sequence_key}.npz"
            if direct_path.exists():
                path = direct_path

        if path is None or not path.exists():
            raise FileNotFoundError(
                "Missing precomputed protein distance matrix for "
                f"sequence_hash={sequence_key} in {self.matrix_dir}. "
                "Run the matching preprocessing/precompute_kiba_matrices.py or precompute_davis_matrices.py script first."
            )
        return sequence_key, path

    def load(self, sequence: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        sequence_key, path = self._path_for_sequence(sequence)
        if sequence_key not in self._cache:
            # Try loading as .npy or .npz
            try:
                data = np.load(path, allow_pickle=True)
                if isinstance(data, np.lib.npyio.NpzFile):
                    # It's an npz archive – extract the matrix
                    matrix = data['matrix'] if 'matrix' in data else data[data.files[0]]
                else:
                    # It's a plain .npy file
                    matrix = data
            except Exception as e:
                raise RuntimeError(f"Failed to load matrix from {path}: {e}")
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError(f"Distance matrix must be square: {path} has shape {matrix.shape}")
            self._cache[sequence_key] = torch.from_numpy(matrix.astype(np.float32))
        return self._cache[sequence_key].to(device=device, dtype=dtype)

    def has_matrix(self, sequence: str) -> bool:
        try:
            _, path = self._path_for_sequence(sequence)
            if not path.exists():
                return False
            with zipfile.ZipFile(path) as zf:
                return any(
                    name in ['matrix.npy', 'matrix'] or name.endswith('.npy')
                    for name in zf.namelist()
                )
        except (FileNotFoundError, zipfile.BadZipFile, OSError):
            return False


# ---------------------------------------------------------------------------
# GCPStructNet sub-modules  (unchanged)
# ---------------------------------------------------------------------------

_FILM_TAU = 1.0
_GLOBAL_CONTEXT_DIM = 32


class StructuralPatchBuilder(nn.Module):
    """
    Global-Conditioned Structural Patch Builder (Step 3 of GCPStructNet).
    """

    def __init__(self, base_radius: float, interaction_dim: int, fixed_radius: bool = False, film_tau: float = 1.0):
        super().__init__()
        self.base_radius = base_radius
        self.fixed_radius = fixed_radius
        self.film_tau = film_tau
        self.radius_net = nn.Linear(_GLOBAL_CONTEXT_DIM, 1, bias=True)
        nn.init.zeros_(self.radius_net.weight)
        nn.init.zeros_(self.radius_net.bias)

    def forward(
            self,
            modulated_residues: List[torch.Tensor],
            distance_matrices: List[torch.Tensor],
            g: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(modulated_residues)
        max_residues = max(emb.size(0) for emb in modulated_residues)
        embedding_dim = modulated_residues[0].size(-1)
        device = modulated_residues[0].device
        dtype = modulated_residues[0].dtype

        if self.fixed_radius:
            dynamic_radius = torch.full(
                (batch_size, 1),
                float(self.base_radius),
                device=device, dtype=dtype,
            )
        else:
            dynamic_radius = self.base_radius * 2.0 * torch.sigmoid(self.radius_net(g))
            dynamic_radius = torch.clamp(dynamic_radius, min=2.0,
                                         max=self.base_radius * 1.5)

        patch_embeddings_list: List[torch.Tensor] = []
        patch_masks_list: List[torch.Tensor] = []

        for b in range(batch_size):
            residues = modulated_residues[b]
            distances = distance_matrices[b]
            residue_count = residues.size(0)

            if distances.size(0) != residue_count:
                raise ValueError(
                    "Distance matrix length does not match tokenized protein residues: "
                    f"matrix={distances.size(0)}, residues={residue_count}"
                )

            r_dyn = dynamic_radius[b]
            soft_mask = torch.sigmoid(self.film_tau * (r_dyn - distances))
            weights = soft_mask / (soft_mask.sum(dim=-1, keepdim=True) + 1e-6)
            patches = torch.matmul(weights, residues)

            padded_patches = torch.zeros(max_residues, embedding_dim, device=device, dtype=dtype)
            padded_mask = torch.zeros(max_residues, device=device, dtype=torch.bool)
            padded_patches[:residue_count] = patches
            padded_mask[:residue_count] = True
            patch_embeddings_list.append(padded_patches)
            patch_masks_list.append(padded_mask)

        return (
            torch.stack(patch_embeddings_list, dim=0),
            torch.stack(patch_masks_list, dim=0),
        )


class PatchLigandAttentionPooler(nn.Module):
    def __init__(self, interaction_dim: int, dropout: float, top_k: int = 32,  no_topk: bool = False):
        super().__init__()
        self.top_k = top_k
        self.no_topk = no_topk
        pair_dim = interaction_dim * 2
        self.scoring_mlp = nn.Sequential(
            nn.Linear(pair_dim, pair_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim // 2, 1),
        )

    def forward(self, patch_embeddings, patch_mask, ligand_embedding):
        L_max = patch_embeddings.size(1)
        expanded_ligand = ligand_embedding.unsqueeze(1).expand(-1, L_max, -1)
        pair_features = torch.cat([patch_embeddings, expanded_ligand], dim=-1)
        raw_scores = self.scoring_mlp(pair_features).squeeze(-1)
        masked_scores = raw_scores.masked_fill(~patch_mask, -1e9)

        # --- CHANGED BLOCK ---
        if not self.no_topk:
            k = min(self.top_k, L_max)
            topk_scores, topk_indices = torch.topk(masked_scores, k, dim=-1)
            topk_mask = torch.zeros_like(masked_scores).scatter(
                -1, topk_indices, 1.0).bool()
            masked_scores = masked_scores.masked_fill(~topk_mask, -1e9)
        # ----------------------

        patch_attention = torch.softmax(masked_scores, dim=-1)
        unified_embedding = torch.sum(pair_features * patch_attention.unsqueeze(-1), dim=1)
        return unified_embedding, patch_attention, raw_scores


class DistanceMatrixEncoder(nn.Module):
    """
    Encode a batch of distance matrices (variable size LxL) into a fixed-size vector.
    """

    def __init__(self, output_dim: int = 16):
        super().__init__()
        self.output_dim = output_dim
        self.stat_projection = nn.Linear(5, output_dim)

    def forward(self, distance_matrices: List[torch.Tensor]) -> torch.Tensor:
        batch_stats = []
        for mat in distance_matrices:
            L = mat.size(0)
            triu_indices = torch.triu_indices(L, L, offset=1, device=mat.device)
            triu_vals = mat[triu_indices[0], triu_indices[1]]
            if triu_vals.numel() == 0:
                stats = torch.zeros(5, device=mat.device, dtype=mat.dtype)
            else:
                mean = triu_vals.mean()
                std = triu_vals.std()
                min_val = triu_vals.min()
                max_val = triu_vals.max()
                median = triu_vals.quantile(0.5)
                stats = torch.stack([mean, std, min_val, max_val, median])
            batch_stats.append(stats)
        stats_tensor = torch.stack(batch_stats, dim=0)
        return self.stat_projection(stats_tensor)


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class GLoSNeTModel(BaseModel):
    """
    GLoSNeT — Global-Conditioned Structural Patch Allocation with Softmax Attention.
    Now supports pre‑computed protein token embeddings to skip the ESM2 encoder
    when the batch already provides them.
    """

    def __init__(
            self,
            model_configs: ModelConfigs,
            protein_embedding_size: Optional[int] = None,
            drug_embedding_size: Optional[int] = None,
            protein_model: Optional[nn.Module] = None,
            drug_model: Optional[nn.Module] = None,
    ):
        super().__init__(
            model_configs,
            protein_embedding_size,
            drug_embedding_size,
            protein_model=protein_model,
            drug_model=drug_model,
        )

        # ------------------------------------------------------------------ #
        # PEFT wrapping (unchanged)
        # ------------------------------------------------------------------ #
        if model_configs.protein_peft_hyperparameters:
            self.protein_peft_config = get_peft_config(
                model_configs.protein_fine_tuning_type
            )(
                **model_configs.protein_peft_hyperparameters,
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.protein_model = get_peft_model(
                self.protein_model,
                self.protein_peft_config,
            )
            self.protein_model.print_trainable_parameters()

        if model_configs.drug_peft_hyperparameters:
            self.drug_peft_config = get_peft_config(
                model_configs.drug_fine_tuning_type
            )(
                **model_configs.drug_peft_hyperparameters,
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.drug_model = get_peft_model(self.drug_model, self.drug_peft_config)
            self.drug_model.print_trainable_parameters()

        # Cache whether each backbone has ANY trainable parameter.
        # This is used to run the encoder under `torch.no_grad()` when fully frozen.
        self._protein_backbone_frozen = not any(p.requires_grad for p in self.protein_model.parameters())
        self._drug_backbone_frozen = not any(p.requires_grad for p in self.drug_model.parameters())

        # ------------------------------------------------------------------ #
        # Hyperparameters
        # ------------------------------------------------------------------ #
        hyper = model_configs.model_hyperparameters
        self.model_variant = model_configs.architecture_variant
        self.interaction_dim = hyper.interaction_dim
        self.patch_radius = hyper.patch_radius
        self.local_hidden_size = hyper.local_hidden_size
        self.fusion_hidden_size = hyper.fusion_hidden_size
        self.dropout_rate = hyper.dropout

        # --- Ablation flags ---
        self.ablation_fixed_matrix         = bool(getattr(hyper, "ablation_fixed_matrix", False))
        self.ablation_fixed_matrix_pattern = str(getattr(hyper, "ablation_fixed_matrix_pattern", "sequential"))
        self.ablation_no_topk              = bool(getattr(hyper, "ablation_no_topk", False))
        self.ablation_fixed_radius         = bool(getattr(hyper, "ablation_fixed_radius", False))

        # ------------------------------------------------------------------ #
        # Distance-matrix store
        # ------------------------------------------------------------------ #
        self.matrix_store = StructuralDistanceMatrixStore(hyper.structural_matrix_dir)
        self.distance_encoder = DistanceMatrixEncoder(output_dim=16)

        # ------------------------------------------------------------------ #
        # Step 1: Global context generation
        # ------------------------------------------------------------------ #
        self.protein_global_projection = nn.Linear(
            self.protein_embedding_size, self.interaction_dim
        )
        self.ligand_global_projection = nn.Linear(
            self.drug_embedding_size, self.interaction_dim
        )
        self.global_context_mlp = nn.Sequential(
            nn.Linear(self.interaction_dim * 2 + 16, self.fusion_hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.fusion_hidden_size, _GLOBAL_CONTEXT_DIM),
        )

        # ------------------------------------------------------------------ #
        # Step 2: FiLM modulation
        # ------------------------------------------------------------------ #
        self.film_gamma = nn.Linear(_GLOBAL_CONTEXT_DIM, self.interaction_dim)
        self.film_beta = nn.Linear(_GLOBAL_CONTEXT_DIM, self.interaction_dim)

        self.protein_residue_projection = nn.Sequential(
            nn.Linear(self.protein_embedding_size, self.interaction_dim),
            nn.GELU(),
            nn.LayerNorm(self.interaction_dim),
        )
        self.ligand_projection = nn.Sequential(
            nn.Linear(self.drug_embedding_size, self.interaction_dim),
            nn.GELU(),
            nn.LayerNorm(self.interaction_dim),
        )

        # ------------------------------------------------------------------ #
        # Step 3: Global-conditioned structural patch builder
        # ------------------------------------------------------------------ #
        self.structural_patch_builder = StructuralPatchBuilder(
            base_radius=self.patch_radius,
            interaction_dim=self.interaction_dim,
            fixed_radius=self.ablation_fixed_radius,  # NEW
            film_tau=float(getattr(hyper, "film_tau", 1.0)),
        )

        self.patch_ligand_pooler = PatchLigandAttentionPooler(
            interaction_dim=self.interaction_dim,
            dropout=self.dropout_rate,
            top_k=hyper.top_k,
            no_topk=self.ablation_no_topk,  # NEW
        )

        # ------------------------------------------------------------------ #
        # Step 6: Final prediction head
        # ------------------------------------------------------------------ #
        self.fusion_head = nn.Sequential(
            nn.Linear(self.interaction_dim * 2, self.fusion_hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.fusion_hidden_size, self.fusion_hidden_size),
            nn.GELU(),
            nn.Linear(self.fusion_hidden_size, 1),
        )

        self.loss_fn = (
            nn.HuberLoss()
            if "huber" in model_configs.loss_function
            else nn.MSELoss()
        )

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _encode_tokens(
            self,
            model: nn.Module,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            is_frozen: bool,
    ) -> Dict[str, torch.Tensor]:
        """
        Run the encoder, optionally under `torch.no_grad()` if the backbone
        has no trainable parameters. This avoids building an autograd graph
        through a large frozen transformer.
        """
        if is_frozen:
            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        token_hidden = outputs["last_hidden_state"]
        pooled_hidden = BaseModel.select_pooler_or_mean(outputs, attention_mask)
        return {"token_hidden": token_hidden, "pooled_hidden": pooled_hidden}

    @staticmethod
    def _extract_residue_embeddings(
            projected_tokens: torch.Tensor,
            attention_mask: torch.Tensor,
            sequences: List[str],
    ) -> List[torch.Tensor]:
        """
        Unpack non-padded, non-special-token residue embeddings from a
        batch of projected protein token tensors.
        """
        residue_embeddings: List[torch.Tensor] = []
        for batch_idx, sequence in enumerate(sequences):
            sequence_length = len(sequence.strip())
            valid_indices = attention_mask[batch_idx].nonzero(as_tuple=False).squeeze(-1)
            if valid_indices.numel() < sequence_length:
                raise ValueError(
                    "Tokenized protein has fewer valid tokens than sequence residues: "
                    f"tokens={valid_indices.numel()}, residues={sequence_length}"
                )

            special_token_offset = 1 if valid_indices.numel() - sequence_length >= 2 else 0
            residue_indices = valid_indices[
                special_token_offset: special_token_offset + sequence_length
            ]
            if residue_indices.numel() != sequence_length:
                raise ValueError(
                    "Could not align tokenized protein residues with original sequence "
                    f"of length {sequence_length}."
                )
            residue_embeddings.append(projected_tokens[batch_idx, residue_indices])
        return residue_embeddings
    def _build_fixed_matrix(self, L: int, device, dtype) -> torch.Tensor:
        """Fixed distance matrix for the `ablation_fixed_matrix` variant."""
        pattern = self.ablation_fixed_matrix_pattern
        if pattern == "uniform":
            # All residues equidistant → patch weights become uniform
            return torch.zeros((L, L), device=device, dtype=dtype)
        if pattern == "identity":
            # Only self-contact; every other pair is "far"
            return torch.eye(L, device=device, dtype=dtype) * 0.0 + 999.0 * (1 - torch.eye(L, device=device, dtype=dtype))
        # default: "sequential" — distance 1 to neighbours, 999 elsewhere
        mat = torch.full((L, L), 999.0, device=device, dtype=dtype)
        if L > 1:
            idx = torch.arange(L - 1, device=device)
            mat[idx, idx + 1] = 1.0
            mat[idx + 1, idx] = 1.0
        mat.fill_diagonal_(0.0)
        return mat
    # ---------------------------------------------------------------------- #
    # Forward pass
    # ---------------------------------------------------------------------- #

    def forward(self, batch_input: Dict, **kwargs) -> Dict[str, torch.Tensor]:
        forward_output: Dict[str, torch.Tensor] = {}

        if "protein_ori_sequences" not in batch_input:
            raise KeyError(
                "GLoSNeT requires 'protein_ori_sequences' "
                "in each batch to load precomputed distance matrices."
            )

        model_device = self.fusion_head[-1].weight.device

        # ------------------------------------------------------------------ #
        # Protein encoder (either pre‑computed or on‑the‑fly)
        # ------------------------------------------------------------------ #
        use_precomputed = "protein_token_embeddings" in batch_input or "protein_embeddings" in batch_input
        if use_precomputed:
            # Dynamically select the correct token embedding dictionary key
            token_key = "protein_token_embeddings" if "protein_token_embeddings" in batch_input else "protein_embeddings"
            protein_token_hidden = batch_input[token_key].to(model_device)
            protein_attention_mask = batch_input["protein_attention_mask"].to(model_device)

            # Handle variations where independent pooled tensors are or aren't explicitly cached
            if "protein_pooled_embeddings" in batch_input:
                protein_pooled = batch_input["protein_pooled_embeddings"].to(model_device)
            else:
                mask_expanded = protein_attention_mask.unsqueeze(-1).expand(protein_token_hidden.size()).float()
                sum_embeddings = torch.sum(protein_token_hidden * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                protein_pooled = sum_embeddings / sum_mask
        else:
            # Run the protein encoder normally
            protein_outputs = self._encode_tokens(
                self.protein_model,
                batch_input["protein_input_ids"],
                batch_input["protein_attention_mask"],
                self._protein_backbone_frozen,
            )
            protein_token_hidden = protein_outputs["token_hidden"].to(model_device)
            protein_pooled = protein_outputs["pooled_hidden"].to(model_device)
            protein_attention_mask = batch_input["protein_attention_mask"].to(model_device)

        # ------------------------------------------------------------------ #
        # Ligand encoder (always on‑the‑fly, but can also be extended)
        # ------------------------------------------------------------------ #
        ligand_outputs = self._encode_tokens(
            self.drug_model,
            batch_input["drug_input_ids"],
            batch_input["drug_attention_mask"],
            self._drug_backbone_frozen,
        )
        ligand_pooled = ligand_outputs["pooled_hidden"].to(model_device)
        # (ligand_token_hidden is not used in this variant, but we keep it for consistency)
        _ = ligand_outputs["token_hidden"].to(model_device)

        # ------------------------------------------------------------------ #
        # Load distance matrices (or a fixed matrix for ablation)
        # ------------------------------------------------------------------ #
        if self.ablation_fixed_matrix:
            distance_matrices = [
                self._build_fixed_matrix(
                    len(seq.strip()), model_device, protein_token_hidden.dtype
                )
                for seq in batch_input["protein_ori_sequences"]
            ]
        else:
            distance_matrices = [
                self.matrix_store.load(seq, model_device, protein_token_hidden.dtype)
                for seq in batch_input["protein_ori_sequences"]
            ]
        # ------------------------------------------------------------------ #
        # Step 1: Global context generation
        # ------------------------------------------------------------------ #
        proj_protein_global = self.protein_global_projection(protein_pooled)
        proj_ligand_global = self.ligand_global_projection(ligand_pooled)
        dist_emb = self.distance_encoder(distance_matrices)
        g_input = torch.cat([proj_protein_global, proj_ligand_global, dist_emb], dim=-1)
        g = self.global_context_mlp(g_input)

        # ------------------------------------------------------------------ #
        # Step 2: FiLM modulation of per-residue token embeddings
        # ------------------------------------------------------------------ #
        projected_protein_tokens = self.protein_residue_projection(protein_token_hidden)
        gamma = self.film_gamma(g).unsqueeze(1)
        beta = self.film_beta(g).unsqueeze(1)
        modulated_tokens = projected_protein_tokens * gamma + beta

        modulated_residues = self._extract_residue_embeddings(
            modulated_tokens,
            protein_attention_mask,
            batch_input["protein_ori_sequences"],
        )

        # ------------------------------------------------------------------ #
        # Step 3: Global-conditioned soft structural patch construction
        # ------------------------------------------------------------------ #
        patch_embeddings, patch_mask = self.structural_patch_builder(
            modulated_residues=modulated_residues,
            distance_matrices=distance_matrices,
            g=g,
        )

        # ------------------------------------------------------------------ #
        # Steps 4-5: Patch-ligand softmax attention pooling
        # ------------------------------------------------------------------ #
        ligand_embedding = self.ligand_projection(ligand_pooled)
        unified_embedding, patch_attention, raw_scores = self.patch_ligand_pooler(
            patch_embeddings=patch_embeddings,
            patch_mask=patch_mask,
            ligand_embedding=ligand_embedding,
        )

        # ------------------------------------------------------------------ #
        # Step 6: Final prediction
        # ------------------------------------------------------------------ #
        final_score = self.fusion_head(unified_embedding).squeeze(-1)

        # ------------------------------------------------------------------ #
        # Loss
        # ------------------------------------------------------------------ #
        if "labels" in batch_input and batch_input["labels"] is not None:
            labels = batch_input["labels"].float().to(model_device).view_as(final_score)
            forward_output["loss"] = self.loss_fn(final_score, labels)

        # ------------------------------------------------------------------ #
        # Output dictionary
        # ------------------------------------------------------------------ #
        forward_output["prediction"] = final_score
        forward_output["final_score"] = final_score
        forward_output["cosine_similarity"] = final_score
        forward_output["logits"] = final_score
        forward_output["global_context"] = g
        forward_output["unified_embedding"] = unified_embedding
        forward_output["patch_attention_weights"] = patch_attention
        forward_output["raw_scores"] = raw_scores
        forward_output["patch_embeddings"] = patch_embeddings
        forward_output["protein_embedding"] = proj_protein_global
        forward_output["drug_embedding"] = ligand_embedding

        return forward_output

    # ---------------------------------------------------------------------- #
    # Metadata
    # ---------------------------------------------------------------------- #

    def describe_architecture(self) -> Dict[str, object]:
        return {
            "architecture_variant": self.model_variant.value,
            "method": "GLoSNeT — Global-Conditioned Structural Patch Allocation",
            "global_context_dim": _GLOBAL_CONTEXT_DIM,
            "film_modulation": True,
            "patch_type": "soft_sigmoid_distance_mask",
            "base_radius": self.patch_radius,
            "dynamic_radius": "base_radius * 2 * sigmoid(radius_net(g))",
            "pooling": "softmax_attention_over_patches",
            "interaction_dim": self.interaction_dim,
            "fusion_hidden_size": self.fusion_hidden_size,
            "dropout": self.dropout_rate,
            "film_tau": self.structural_patch_builder.film_tau,
            "matrix_dir": str(self.matrix_store.matrix_dir),
            "ablation_fixed_matrix": self.ablation_fixed_matrix,
            "ablation_fixed_matrix_pattern": self.ablation_fixed_matrix_pattern,
            "ablation_no_topk": self.ablation_no_topk,
            "ablation_fixed_radius": self.ablation_fixed_radius,
        }

    def get_trainable_parameter_keywords(self):
        return [
            "global_context_mlp",
            "protein_global_projection",
            "ligand_global_projection",
            "film_gamma",
            "film_beta",
            "protein_residue_projection",
            "ligand_projection",
            "structural_patch_builder",
            "patch_ligand_pooler",
            "fusion_head",
            "distance_encoder",
        ]
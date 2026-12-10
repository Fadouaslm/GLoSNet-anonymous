"""
Protein graph + ESM per-residue store for PMHGT.

Reads the two artifacts produced by the precompute scripts:

  * matrices/<dataset>/{hash}.npz  — Cα distance matrix from ESMFold
                                     (precompute_kiba_matrices.py)
  * precomputed_embeddings/protein/{hash}.pt
                                     — ESM-2 per-residue hidden states
                                     (precompute_protein_embeddings.py)

Both artifacts use the same sequence hash:
    sha256(sequence.strip().encode("utf-8")).hexdigest()[:16]

The store exposes a single method, ``build_batch``, that returns everything
the GIN protein branch needs for a batch of sequences: a concatenated node
feature tensor, a batched ``edge_index`` with per-graph offsets, and a
``batch`` vector compatible with ``torch_geometric`` pooling helpers.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def protein_sequence_hash(sequence: str) -> str:
    """Must match ``precompute_kiba_matrices.protein_sequence_hash``."""
    return hashlib.sha256(sequence.strip().encode("utf-8")).hexdigest()[:16]


class PMHGTProteinStore:
    """
    Loads and caches (protein graph, ESM per-residue) pairs.

    Parameters
    ----------
    distance_matrix_dir:
        Directory containing ``{hash}.npz`` distance matrices, e.g.
        ``matrices/amirhallaji_kiba``.
    embedding_dir:
        Directory containing ``{hash}.pt`` ESM hidden states, e.g.
        ``precomputed_embeddings/protein``.
    contact_threshold:
        Residues closer than this (Å) are connected by an edge. 8.0 Å is the
        standard Cα-Cα contact definition and matches the reference.
    add_sequential_edges:
        Always connect i ↔ i+1 regardless of distance. Prevents isolated
        residues and stabilises GIN message passing. Default: True.
    """

    def __init__(
        self,
        distance_matrix_dir: str,
        embedding_dir: str,
        contact_threshold: float = 8.0,
        add_sequential_edges: bool = True,
    ):
        self.distance_dir = Path(distance_matrix_dir)
        self.embedding_dir = Path(embedding_dir)
        self.contact_threshold = contact_threshold
        self.add_sequential_edges = add_sequential_edges

        if not self.distance_dir.exists():
            raise FileNotFoundError(f"Distance matrix directory not found: {self.distance_dir}")
        if not self.embedding_dir.exists():
            raise FileNotFoundError(f"Embedding directory not found: {self.embedding_dir}")

        self._cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray]]] = {}
        self.missing: set = set()

    def _load(self, sequence: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return (edge_index [2,E], esm_residues [L,D]) or None if either file is missing."""
        key = protein_sequence_hash(sequence)
        if key in self._cache:
            return self._cache[key]

        npz_path = self.distance_dir / f"{key}.npz"
        pt_path = self.embedding_dir / f"{key}.pt"

        if not npz_path.exists() or not pt_path.exists():
            self.missing.add(key)
            self._cache[key] = None
            return None

        # ---- distance matrix -> edge_index ----
        dist = np.load(npz_path)["matrix"].astype(np.float32)
        L = dist.shape[0]

        contact = dist < self.contact_threshold
        np.fill_diagonal(contact, False)

        if self.add_sequential_edges and L > 1:
            for i in range(L - 1):
                contact[i, i + 1] = True
                contact[i + 1, i] = True

        edge_index = np.stack(np.where(contact), axis=0).astype(np.int64)  # (2, E)

        # ---- ESM embeddings: strip BOS/EOS to align with residues ----
        data = torch.load(pt_path, map_location="cpu")
        token_embeds = data["token_embeddings"]  # (L+2, 640) with BOS/EOS
        # Slice out the residue positions (index 1 .. L). If a length mismatch
        # exists because the ESM tokenizer merged rare residues, truncate to
        # the shorter of the two so graph and features stay aligned.
        esm_residues = token_embeds[1:1 + L].numpy()
        if esm_residues.shape[0] != L:
            usable = min(esm_residues.shape[0], L)
            esm_residues = esm_residues[:usable]
            edge_index = edge_index[:, (edge_index[0] < usable) & (edge_index[1] < usable)]

        result = (edge_index, esm_residues)
        self._cache[key] = result
        return result

    def build_batch(
        self,
        sequences: List[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Concatenate per-protein graphs into one batched graph.

        Returns
        -------
        edge_index:   (2, sum_E) long tensor with per-graph node offsets applied
        batch:        (sum_L,)   long tensor mapping each node to its graph id
        node_features:(sum_L, D) float tensor of ESM hidden states
        num_graphs:   batch size B (so the GIN pool returns exactly B rows)
        """
        all_edges: List[torch.Tensor] = []
        all_batch: List[torch.Tensor] = []
        all_feats: List[torch.Tensor] = []
        offset = 0

        for b, seq in enumerate(sequences):
            loaded = self._load(seq)
            if loaded is None:
                # Missing structure: emit a single isolated node so the batch
                # length stays aligned with the label tensor.
                dummy = torch.zeros(1, self.protein_embedding_dim, dtype=torch.float32)
                all_feats.append(dummy)
                all_batch.append(torch.tensor([b], dtype=torch.long))
                offset += 1
                continue

            edge_index_np, esm_np = loaded
            L = esm_np.shape[0]
            if L == 0:
                dummy = torch.zeros(1, self.protein_embedding_dim, dtype=torch.float32)
                all_feats.append(dummy)
                all_batch.append(torch.tensor([b], dtype=torch.long))
                offset += 1
                continue

            all_feats.append(torch.from_numpy(esm_np).float())
            all_batch.append(torch.full((L,), b, dtype=torch.long))
            if edge_index_np.shape[1] > 0:
                all_edges.append(torch.from_numpy(edge_index_np).long() + offset)
            offset += L

        if not all_feats:
            return (torch.zeros((2, 0), dtype=torch.long, device=device),
                    torch.zeros((0,), dtype=torch.long, device=device),
                    torch.zeros((0, 1), dtype=torch.float32, device=device),
                    0)

        batch_tensor = torch.cat(all_batch, dim=0).to(device)
        feats = torch.cat(all_feats, dim=0).to(device)

        if all_edges:
            edge_index = torch.cat(all_edges, dim=1).to(device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

        return edge_index, batch_tensor, feats, len(sequences)

    @property
    def protein_embedding_dim(self) -> int:
        """ESM hidden size — inferred once from any cached file."""
        if self._cache:
            for v in self._cache.values():
                if v is not None:
                    return v[1].shape[1]
        # Fallback: probe one file
        for pt in self.embedding_dir.glob("*.pt"):
            return torch.load(pt, map_location="cpu")["token_embeddings"].shape[-1]
        return 640
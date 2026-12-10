"""
GraphDTA (GAT_GCN) — port of the classic GraphDTA baseline to the BALM
framework.

Reference architecture:
    Nguyen et al., "GraphDTA: Predicting drug-target binding affinity with
    graph neural networks", Bioinformatics 2021.

Speed note:
    The reference builds PyG ``Data`` objects from SMILES with RDKit on
    every forward pass. That is 30–80 ms per batch and dominates wall
    time. This port reads precomputed graphs from disk (one ``.pt`` per
    unique SMILES, written by ``scripts/precompute_drug_graphs.py``) and
    keeps them in an in-memory dict, so RDKit runs at most once per
    unique molecule for the entire training run.

    To populate the cache, run:
        python scripts/precompute_drug_graphs.py \
            --config_filepath configs/benchmarks/KIBA/GraphDTA.yaml \
            --output_dir precomputed_embeddings/drug_graphs
    and set in the YAML:
        model_hyperparameters:
          graphdta_drug_graph_dir: precomputed_embeddings/drug_graphs
"""

from __future__ import annotations
from typing import Dict, List, Optional

import hashlib
import pickle
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _HAS_RDKIT = True
except ImportError:  # pragma: no cover
    Chem = None  # type: ignore
    _HAS_RDKIT = False

warnings.filterwarnings("ignore", message=".*GetValence.*")

try:
    from torch_geometric.nn import GATConv, GCNConv
    from torch_geometric.nn import (
        global_add_pool, global_mean_pool, global_max_pool,
    )
    from torch_geometric.data import Data, Batch
    _HAS_PYG = True
except ImportError:  # pragma: no cover
    _HAS_PYG = False

from src.configs import ModelConfigs
from src.models.base_model import BaseModel


# ----------------------------------------------------------------------
# Atom / bond featurization (standard GraphDTA preprocessing)
# ----------------------------------------------------------------------

def _one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise ValueError(f"input {x} not in allowable set {allowable_set}")
    return [x == s for s in allowable_set]


def _one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def _get_implicit_valence(atom) -> int:
    """Return the implicit valence, using the modern RDKit API if available."""
    if hasattr(Chem, "ValenceType"):
        return atom.GetValence(Chem.ValenceType.IMPLICIT)
    return atom.GetImplicitValence()


def atom_features(atom) -> List[float]:
    """78-dim feature vector per heavy atom, identical to GraphDTA."""
    return (
        _one_of_k_encoding_unk(
            atom.GetSymbol(),
            [
                "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg",
                "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl",
                "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn",
                "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn",
                "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown",
            ],
        )
        + _one_of_k_encoding(atom.GetDegree(),
                             [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + _one_of_k_encoding_unk(atom.GetTotalNumHs(),
                                 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + _one_of_k_encoding_unk(_get_implicit_valence(atom),
                                 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + [atom.GetIsAromatic()]
    )


def smiles_to_pyg_data(smiles: str) -> "Data":
    """Build a PyG Data object from a SMILES string (RDKit required)."""
    if not _HAS_RDKIT:
        raise ImportError(
            "smiles_to_pyg_data requires RDKit. Install with `pip install rdkit`."
        )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Fallback: single dummy atom with no edges — keeps shapes valid.
        x = torch.zeros((1, 78), dtype=torch.float)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        return Data(x=x, edge_index=edge_index)

    xs = [atom_features(atom) for atom in mol.GetAtoms()]
    edge_indices = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices += [[i, j], [j, i]]

    x = torch.tensor(xs, dtype=torch.float)
    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index)


def _smiles_hash(smiles: str) -> str:
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------

class GraphDTAGAT_GCNModel(BaseModel):
    """
    GraphDTA baseline (GAT + GCN drug encoder, 1D-CNN protein encoder).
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

        if not _HAS_PYG:
            raise ImportError(
                "GraphDTAGAT_GCNModel requires torch_geometric. "
                "Install it with `pip install torch_geometric`."
            )

        hyper = model_configs.model_hyperparameters
        self.model_variant = model_configs.architecture_variant

        # ---- hyperparameters ------------------------------------------ #
        self.num_features_xd = getattr(hyper, "graphdta_num_atom_features", 78)
        self.embed_dim        = getattr(hyper, "graphdta_embed_dim", 128)
        self.n_filters        = getattr(hyper, "graphdta_n_filters", 32)
        self.dropout_rate     = getattr(hyper, "graphdta_dropout", 0.2)
        self.pool_len         = getattr(hyper, "graphdta_pool_len", 121)
        self.n_output         = 1

        protein_vocab = getattr(hyper, "graphdta_protein_vocab", None)
        if protein_vocab is None and self.protein_model is not None:
            protein_vocab = getattr(self.protein_model.config, "vocab_size", None)
        self.protein_vocab = int(protein_vocab or 33)

        # ---- drug graph cache (disk + memory) ------------------------- #
        drug_graph_dir = getattr(hyper, "graphdta_drug_graph_dir", None)
        self.drug_graph_dir: Optional[Path] = (
            Path(drug_graph_dir) if drug_graph_dir else None
        )
        self._graph_cache: Dict[str, "Data"] = {}
        self._graph_cache_max = int(
            getattr(hyper, "graphdta_graph_cache_size", 50_000)
        )
        # Guard: only require RDKit eagerly if we'll actually need it.
        if self.drug_graph_dir is None and not _HAS_RDKIT:
            raise ImportError(
                "GraphDTAGAT_GCNModel needs RDKit for on-the-fly graph "
                "construction (no graphdta_drug_graph_dir configured). "
                "Install with `pip install rdkit`, or set "
                "graphdta_drug_graph_dir in model_hyperparameters."
            )

        # ---- drug graph encoder (GAT + GCN) ---------------------------- #
        self.conv1 = GATConv(self.num_features_xd, self.num_features_xd, heads=10)
        self.conv2 = GCNConv(self.num_features_xd * 10, self.num_features_xd * 10)
        self.fc_g1 = nn.Linear(self.num_features_xd * 10 * 2, 1500)
        self.fc_g2 = nn.Linear(1500, self.embed_dim)

        # ---- protein sequence encoder ---------------------------------- #
        # ---- protein sequence encoder (faithful to original GraphDTA) ---- #
        self.protein_len = int(getattr(hyper, "protein_max_seq_len", 1000))
        self.protein_pad_id = int(getattr(hyper, "protein_pad_id", 1))  # ESM <pad> = 1
        self.embedding_xt = nn.Embedding(self.protein_vocab + 1, self.embed_dim)
        self.conv_xt_1 = nn.Conv1d(
            in_channels=self.protein_len,  # positions act as channels
            out_channels=self.n_filters,
            kernel_size=8,
        )
        self.fc1_xt = nn.Linear(self.n_filters * (self.embed_dim - 7), self.embed_dim)

        # ---- fusion head ----------------------------------------------- #
        self.fc1 = nn.Linear(2 * self.embed_dim, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, self.n_output)

        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(self.dropout_rate)

        self.loss_fn = (
            nn.HuberLoss()
            if "huber" in getattr(model_configs, "loss_function", "mse")
            else nn.MSELoss()
        )

    # ------------------------------------------------------------------ #
    # graph loading
    # ------------------------------------------------------------------ #

    def _load_graph_from_disk(self, smiles: str) -> "Data":
        """Load a precomputed graph. Raises FileNotFoundError if missing."""
        assert self.drug_graph_dir is not None
        h = _smiles_hash(smiles)
        path = self.drug_graph_dir / f"{h}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"No precomputed drug graph for SMILES={smiles[:30]}... "
                f"(looked at {path}). Run scripts/precompute_drug_graphs.py "
                f"or unset graphdta_drug_graph_dir to build on the fly."
            )
        d = torch.load(path, map_location="cpu")
        x = d["x"]
        x = x / x.sum(dim=1, keepdim=True).clamp_min(1.0)
        return Data(x=x, edge_index=d["edge_index"])


    def _get_graph(self, smiles: str) -> "Data":
        """Memory-cached graph, from disk if configured, else RDKit on the fly."""
        if smiles in self._graph_cache:
            return self._graph_cache[smiles]

        if self.drug_graph_dir is not None:
            data = self._load_graph_from_disk(smiles)
        else:
            data = smiles_to_pyg_data(smiles)

        if self.drug_graph_dir is not None:
            data = self._load_graph_from_disk(smiles)
        else:
            data = smiles_to_pyg_data(smiles)
        data.x = data.x / data.x.sum(dim=1, keepdim=True).clamp_min(1.0)

        if len(self._graph_cache) >= self._graph_cache_max:
            # Drop oldest (dict preserves insertion order in CPython 3.7+).
            self._graph_cache.pop(next(iter(self._graph_cache)))
        self._graph_cache[smiles] = data
        return data

    def _build_drug_batch(self, smiles_list: List[str], device: torch.device):
        datas = [self._get_graph(s) for s in smiles_list]
        return Batch.from_data_list(datas).to(device)

    # ------------------------------------------------------------------ #
    # key lookup helpers
    # ------------------------------------------------------------------ #

    def _get_smiles_list(self, batch_input: Dict) -> List[str]:
        for key in ("drug_smiles", "drug_ori_sequences", "smiles", "drug_sequences"):
            if key in batch_input and batch_input[key] is not None:
                val = batch_input[key]
                if isinstance(val, (list, tuple)):
                    return [str(v) for v in val]
        raise KeyError(
            "GraphDTAGAT_GCNModel needs raw SMILES. Add one of "
            "'drug_smiles', 'drug_ori_sequences', 'smiles', or "
            "'drug_sequences' to batch_input. Available keys: "
            f"{sorted(batch_input.keys())}"
        )

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def forward(self, batch_input: Dict, **kwargs) -> Dict[str, torch.Tensor]:
        forward_output: Dict[str, torch.Tensor] = {}
        model_device = self.out.weight.device

        # ---------------- Drug side: GAT + GCN on the molecular graph --- #
        smiles_list = self._get_smiles_list(batch_input)
        graph = self._build_drug_batch(smiles_list, model_device)

        x, edge_index, graph_batch = graph.x, graph.edge_index, graph.batch
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.conv2(x, edge_index)
        x = self.relu(x)
        x = torch.cat(
            [global_max_pool(x, graph_batch),
             global_mean_pool(x, graph_batch)],
            dim=1,
        )
        x = self.relu(self.fc_g1(x))
        x = self.dropout(x)
        drug_vec = self.fc_g2(x)                                # [B, embed_dim]

        # ---------------- Protein side: 1D CNN over ESM token ids ------ #
        prot_ids = batch_input["protein_input_ids"].to(model_device)  # [B, L']

        # Original requires a fixed length: pad/truncate to protein_len
        L = self.protein_len
        if prot_ids.size(1) < L:
            prot_ids = F.pad(prot_ids, (0, L - prot_ids.size(1)), value=self.protein_pad_id)
        else:
            prot_ids = prot_ids[:, :L]

        embedded_xt = self.embedding_xt(prot_ids)  # [B, L, E]  (no transpose)
        conv_xt = self.conv_xt_1(embedded_xt)  # [B, F, E-7] = [B, 32, 121]
        xt = conv_xt.flatten(1)  # no ReLU, no pool, no mask
        protein_vec = self.fc1_xt(xt)                        # [B, embed_dim]

        # ---------------- Fusion --------------------------------------- #
        xc = torch.cat([drug_vec, protein_vec], dim=1)                  # [B, 2*E]
        xc = self.relu(self.fc1(xc))
        xc = self.dropout(xc)
        xc = self.relu(self.fc2(xc))
        xc = self.dropout(xc)
        final_score = self.out(xc).squeeze(-1)

        if "labels" in batch_input and batch_input["labels"] is not None:
            labels = batch_input["labels"].float().to(model_device).view_as(final_score)
            forward_output["loss"] = self.loss_fn(final_score, labels)

        forward_output["prediction"] = final_score
        forward_output["final_score"] = final_score
        forward_output["logits"] = final_score
        forward_output["cosine_similarity"] = final_score
        forward_output["drug_embedding"] = drug_vec
        forward_output["protein_embedding"] = protein_vec
        return forward_output

    # ------------------------------------------------------------------ #
    # metadata
    # ------------------------------------------------------------------ #

    def describe_architecture(self) -> Dict[str, object]:
        return {
            "architecture_variant": (
                self.model_variant.value
                if hasattr(self.model_variant, "value")
                else str(self.model_variant)
            ),
            "method": "GraphDTA (GAT_GCN) — graph drug encoder + 1D-CNN protein encoder",
            "num_atom_features": self.num_features_xd,
            "embed_dim": self.embed_dim,
            "n_filters": self.n_filters,
            "pool_len": self.pool_len,
            "dropout": self.dropout_rate,
            "protein_vocab": self.protein_vocab,
            "drug_graph_dir": str(self.drug_graph_dir) if self.drug_graph_dir else None,
        }

    def get_trainable_parameter_keywords(self) -> List[str]:
        return [
            "conv1",
            "conv2",
            "fc_g1",
            "fc_g2",
            "embedding_xt",
            "conv_xt_1",
            "fc1_xt",
            "fc1",
            "fc2",
            "out",
        ]
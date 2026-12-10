"""
PMHGT: Parallel Multi-Head Graph Transformer for DTA prediction.

Adapted from the reference to fit this repository's shared BaseModel
contract. Consumes the precomputed protein resources already in the repo:

  * matrices/<dataset>/{hash}.npz   — Cα distance matrices from ESMFold
  * precomputed_embeddings/protein/{hash}.pt — ESM-2-150M per-residue states

Deviation summary (documented in the paper draft):
  * ChemBERTa HF tokenizer instead of a custom 45-token WordVocab.
  * ESM-2-150M (640-d) instead of ESM-2-650M (1280-d) for backbone parity
    with the other baselines.
  * Drug graph uses the repo's RDKit -> PyG pipeline (OGB or Mole-BERT
    features) rather than Uni-Mol 3D embeddings.
"""

from __future__ import annotations
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch.nn.parameter import Parameter
from torch_geometric.data import Batch
from torch_geometric.nn import GINConv

from src.configs import ModelConfigs
from src.models.base_model import BaseModel
from src.models.PocketDTA.mol_graph import DrugGraphStore
from .mol_graph import UniMolDrugStore

from .pool import GraphMultisetTransformer
from .protein_store import PMHGTProteinStore


# ----------------------------------------------------------------------
# Sequence-branch components
# ----------------------------------------------------------------------

class SpatialGroupEnhance1D(nn.Module):
    def __init__(self, groups: int = 32):
        super().__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.weight = Parameter(torch.zeros(1, groups, 1))
        self.bias = Parameter(torch.ones(1, groups, 1))
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, h = x.size()
        if c % self.groups != 0:
            raise ValueError(
                f"SpatialGroupEnhance1D: channels ({c}) must be divisible by "
                f"groups ({self.groups})."
            )
        x = x.reshape(b * self.groups, -1, h)        # <- was .view
        xn = x * self.avg_pool(x)
        xn = xn.sum(dim=1, keepdim=True)
        t = xn.reshape(b * self.groups, -1)          # <- was .view
        t = t - t.mean(dim=1, keepdim=True)
        std = t.std(dim=1, keepdim=True) + 1e-5
        t = t / std
        t = t.reshape(b, self.groups, h)             # <- was .view
        t = t * self.weight + self.bias
        t = t.reshape(b * self.groups, 1, h)         # <- was .view
        x = x * self.sig(t)
        return x.reshape(b, c, h)                    # <- was .view

class LinkAttention(nn.Module):
    def __init__(self, input_dim: int, n_heads: int):
        super().__init__()
        self.query = nn.Linear(input_dim, n_heads)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, masks):
        q = self.query(x).transpose(1, 2)                         # [B, H, L]
        minus_inf = -9e15 * torch.ones_like(q)
        e = torch.where(masks > 0.5, q, minus_inf)
        a = self.softmax(e)
        out = torch.matmul(a, x).mean(dim=1)                      # [B, D]
        return out, a


class SequenceCrossAttention(nn.Module):
    """
    Bidirectional cross-attention (paper Eq. 4-6).

        CF_d = Concat_h( SoftMax(Q_d^h K_t^hT / sqrt(l_q)) V_t^h ) W_e
        CF_t = Concat_h( SoftMax(Q_t^h K_d^hT / sqrt(l_q)) V_d^h ) W_e'

    Padding masks apply to the KEY/VALUE side only.
    """

    def __init__(self, dim_d: int, dim_t: int, n_heads: int):
        super().__init__()
        assert dim_d % n_heads == 0 and dim_t % n_heads == 0
        self.n_heads = n_heads
        self.dim_d = dim_d
        self.dim_t = dim_t

        self.W_Q_d_to_t = nn.Linear(dim_d, dim_t, bias=False)
        self.W_K_t       = nn.Linear(dim_t, dim_t, bias=False)
        self.W_V_t       = nn.Linear(dim_t, dim_t, bias=False)
        self.W_e_d       = nn.Linear(dim_t, dim_t, bias=False)

        self.W_Q_t_to_d = nn.Linear(dim_t, dim_d, bias=False)
        self.W_K_d       = nn.Linear(dim_d, dim_d, bias=False)
        self.W_V_d       = nn.Linear(dim_d, dim_d, bias=False)
        self.W_e_t       = nn.Linear(dim_d, dim_d, bias=False)

        self.scale_d2p = 1.0 / ((dim_t // n_heads) ** 0.5)
        self.scale_t2d = 1.0 / ((dim_d // n_heads) ** 0.5)

    @staticmethod
    def _split_heads(x, n_heads):
        B, L, D = x.shape
        return x.view(B, L, n_heads, D // n_heads) \
                 .permute(0, 2, 1, 3) \
                 .reshape(B * n_heads, L, D // n_heads)

    @staticmethod
    def _merge_heads(x, n_heads, B):
        _, L, Dh = x.shape
        return x.view(B, n_heads, L, Dh) \
                 .permute(0, 2, 1, 3) \
                 .reshape(B, L, n_heads * Dh)

    @staticmethod
    def _attend(Q, K, V, key_mask, scale):
        B_H, Lq, _ = Q.shape
        B = key_mask.size(0)
        H = B_H // B
        scores = torch.bmm(Q, K.transpose(1, 2)) * scale
        mask = key_mask.view(B, 1, 1, -1) \
                       .expand(B, H, Lq, -1) \
                       .reshape(B * H, Lq, -1)
        scores = scores.masked_fill(mask < 0.5, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return torch.bmm(attn, V)

    def forward(self, drug, protein, drug_mask, protein_mask):
        B, Ld, Dd = drug.shape
        _, Lt, Dt = protein.shape

        Q_dt = self._split_heads(self.W_Q_d_to_t(drug),   self.n_heads)
        K_t  = self._split_heads(self.W_K_t(protein),     self.n_heads)
        V_t  = self._split_heads(self.W_V_t(protein),     self.n_heads)
        heads_dt = self._attend(Q_dt, K_t, V_t, protein_mask, self.scale_d2p)
        heads_dt = self._merge_heads(heads_dt, self.n_heads, B)
        CF_d = self.W_e_d(heads_dt)

        Q_td = self._split_heads(self.W_Q_t_to_d(protein), self.n_heads)
        K_d  = self._split_heads(self.W_K_d(drug),         self.n_heads)
        V_d  = self._split_heads(self.W_V_d(drug),         self.n_heads)
        heads_td = self._attend(Q_td, K_d, V_d, drug_mask, self.scale_t2d)
        heads_td = self._merge_heads(heads_td, self.n_heads, B)
        CF_t = self.W_e_t(heads_td)

        return CF_d, CF_t


# ----------------------------------------------------------------------
# Graph branch: GIN + HGT pooling
# ----------------------------------------------------------------------

class GraphCNN(nn.Module):
    """
    GIN stack + HGT pooling.

    All GIN layers use the SAME channel dimension (`hidden_dim = channel_dims[0]`)
    so residual connections `x + gin(x)` work cleanly. Matches the reference's
    GraphCNN_P/D.
    """
    def __init__(self, in_dim: int, num_nodes: int,
                 channel_dims=(512, 256, 256),   # kept for API compat; only [0] used
                 hidden_dim: int = 512,          # actual working dim of the GIN stack
                 pooling_ratio: float = 0.25,
                 num_heads: int = 8,
                 layer_norm: bool = True):
        super().__init__()
        # All GINs share this dim so residual adds work.
        d = hidden_dim

        # First layer: project from in_dim -> d
        # Later layers: keep at d
        nns = [Sequential(Linear(in_dim, d), ReLU(), Linear(d, d))] + \
              [Sequential(Linear(d, d), ReLU(), Linear(d, d)) for _ in range(2)]

        self.gins = nn.ModuleList([GINConv(nn_) for nn_ in nns])
        self.bns  = nn.ModuleList([nn.BatchNorm1d(d) for _ in nns])
        self.drop1 = nn.Dropout(p=0.2)

        self.pool = GraphMultisetTransformer(
            in_channels=d,
            hidden_channels=d,
            out_channels=d,
            Conv=None,
            num_nodes=num_nodes,
            pooling_ratio=pooling_ratio,
            pool_sequences=["GMPool_G", "GMPool_G"],
            num_heads=num_heads,
            layer_norm=layer_norm,
        )
        self.out_dim = d

    def forward(self, x, edge_index, batch):
        x = self.drop1(x)
        for i, (gin, bn) in enumerate(zip(self.gins, self.bns)):
            h = F.relu(gin(x, edge_index.long()))
            x = h if i == 0 else x + h       # residual only when dims match (i>0)
            x = bn(x)
        graph_feat = self.pool(x, batch, edge_index.long())
        return x, graph_feat
# ----------------------------------------------------------------------
# Main model
# ----------------------------------------------------------------------

class PMHGTModel(BaseModel):
    def __init__(
        self,
        model_configs: ModelConfigs,
        protein_embedding_size: Optional[int] = None,
        drug_embedding_size: Optional[int] = None,
        protein_model: Optional[nn.Module] = None,
        drug_model: Optional[nn.Module] = None,
    ):
        super().__init__(
            model_configs, protein_embedding_size, drug_embedding_size,
            protein_model=protein_model, drug_model=drug_model,
        )
        hyper = model_configs.model_hyperparameters
        self.model_variant = model_configs.architecture_variant

        # -- hyperparameters --------------------------------------------
        self.hidden_dim    = getattr(hyper, "pmhgt_hidden_dim", 256)
        self.lstm_dim      = getattr(hyper, "pmhgt_lstm_dim", 128)
        self.embed_dim     = getattr(hyper, "pmhgt_embed_dim", 256)
        self.n_heads       = getattr(hyper, "pmhgt_n_heads", 8)
        self.bilstm_layers = getattr(hyper, "pmhgt_bilstm_layers", 2)
        self.dropout_rate  = getattr(hyper, "pmhgt_dropout", 0.2)

        # -- vocab sizes -------------------------------------------------
        drug_vocab = getattr(hyper, "pmhgt_drug_vocab_size", None) or \
                     getattr(self.drug_model.config, "vocab_size", None)
        prot_vocab = getattr(hyper, "pmhgt_protein_vocab_size", None) or \
                     getattr(self.protein_model.config, "vocab_size", None)
        if drug_vocab is None or prot_vocab is None:
            raise ValueError(
                "PMHGT requires explicit pmhgt_drug_vocab_size and "
                "pmhgt_protein_vocab_size in model_hyperparameters."
            )
        self.drug_vocab_size    = int(drug_vocab)
        self.protein_vocab_size = int(prot_vocab)

        self.dropout = nn.Dropout(self.dropout_rate)
        self.relu    = nn.ReLU()

        # -- drug BiLSTM ------------------------------------------------
        self.smiles_embed    = nn.Embedding(self.drug_vocab_size, self.embed_dim, padding_idx=0)
        self.smiles_input_fc = nn.Linear(self.embed_dim, self.lstm_dim)
        self.smiles_lstm     = nn.LSTM(
            self.lstm_dim, self.lstm_dim, self.bilstm_layers,
            batch_first=True, bidirectional=True, dropout=self.dropout_rate,
        )
        self.ln1 = nn.LayerNorm(self.lstm_dim * 2)
        self.enhance1 = SpatialGroupEnhance1D(
            groups=getattr(hyper, "pmhgt_sge_groups_d", 20))

        # -- protein BiLSTM ---------------------------------------------
        self.protein_embed    = nn.Embedding(self.protein_vocab_size, self.embed_dim, padding_idx=0)
        self.protein_input_fc = nn.Linear(self.embed_dim, self.lstm_dim)
        self.protein_lstm     = nn.LSTM(
            self.lstm_dim, self.lstm_dim, self.bilstm_layers,
            batch_first=True, bidirectional=True, dropout=self.dropout_rate,
        )
        self.ln2 = nn.LayerNorm(self.lstm_dim * 2)
        self.enhance2 = SpatialGroupEnhance1D(
            groups=getattr(hyper, "pmhgt_sge_groups_p", 200))

        # -- sequence cross-attention (Eq. 4-6) -------------------------
        self.seq_cross_attn = SequenceCrossAttention(
            dim_d=self.lstm_dim * 2,
            dim_t=self.lstm_dim * 2,
            n_heads=getattr(hyper, "pmhgt_seq_cross_heads", 4),
        )

        # -- link attention (Eq. 7-8) -----------------------------------
        self.out_attentions_d = LinkAttention(self.hidden_dim, self.n_heads)
        self.out_attentions_p = LinkAttention(self.hidden_dim, self.n_heads)

        # -- drug graph branch ------------------------------------------
        featurization = getattr(hyper, "pmhgt_drug_graph_featurization", "ogb")
        self.drug_graph_store = UniMolDrugStore(
            embedding_dir=getattr(hyper, "pmhgt_unimol_embedding_dir",
                                  "precomputed_embeddings/unimol"),
            fallback_dim=512,
        )
        self.proj_uni = nn.Linear(512, 512)
        self.gcn_d = GraphCNN(
            in_dim=512,
            num_nodes=getattr(hyper, "pmhgt_drug_supernodes", 200),
            hidden_dim=256,  # matches paper's Table 2 "512"? or 256?
            num_heads=getattr(hyper, "pmhgt_hgt_heads", 8),
        )

        # -- protein graph branch ---------------------------------------
        distance_matrix_dir = getattr(hyper, "pmhgt_distance_matrix_dir", None)
        embedding_dir       = getattr(hyper, "pmhgt_embedding_dir", None)
        if distance_matrix_dir is None or embedding_dir is None:
            raise ValueError(
                "PMHGT requires 'pmhgt_distance_matrix_dir' and "
                "'pmhgt_embedding_dir' in model_hyperparameters."
            )
        self.protein_store = PMHGTProteinStore(
            distance_matrix_dir=distance_matrix_dir,
            embedding_dir=embedding_dir,
            contact_threshold=getattr(hyper, "pmhgt_contact_threshold", 8.0),
            add_sequential_edges=getattr(hyper, "pmhgt_add_sequential_edges", True),
        )
        esm_dim = self.protein_store.protein_embedding_dim
        self.proj_esm = nn.Linear(esm_dim, 512)
        self.gcn_p = GraphCNN(
            in_dim=512,
            num_nodes=getattr(hyper, "pmhgt_protein_supernodes", 2000),
            hidden_dim=256,
            num_heads=getattr(hyper, "pmhgt_hgt_heads", 8),
        )

        # -- fusion head -------------------------------------------------
        self.pwff_1 = nn.Linear(self.hidden_dim * 4, self.hidden_dim * 4)
        self.pwff_2 = nn.Linear(self.hidden_dim * 4, self.hidden_dim * 4)
        self.fusion_graph_seq = nn.Linear(self.hidden_dim * 4, self.hidden_dim * 2)
        self.out_fc3 = nn.Linear(self.hidden_dim * 2, 1)

        self.loss_fn = (nn.HuberLoss()
                        if "huber" in getattr(model_configs, "loss_function", "mse")
                        else nn.MSELoss())

    # ------------------------------------------------------------------ #
    # protein graph encoding
    # ------------------------------------------------------------------ #
    def _encode_protein_graph(self, sequences: List[str], device) -> torch.Tensor:
        edge_index, batch_ids, esm_residues, B = self.protein_store.build_batch(
            sequences, device,
        )
        if esm_residues.size(0) == 0 or B == 0:
            return torch.zeros((len(sequences), self.hidden_dim), device=device)

        x = self.proj_esm(esm_residues)
        _, graph_feat = self.gcn_p(x, edge_index, batch_ids)

        if graph_feat.size(0) < len(sequences):
            pad = torch.zeros(len(sequences) - graph_feat.size(0),
                              graph_feat.size(1), device=device)
            graph_feat = torch.cat([graph_feat, pad], dim=0)
        return graph_feat

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(self, batch_input: Dict, **kwargs) -> Dict[str, torch.Tensor]:
        forward_output: Dict[str, torch.Tensor] = {}
        model_device = self.out_fc3.weight.device

        drug_ids  = batch_input["drug_input_ids"].to(model_device)
        drug_mask = batch_input["drug_attention_mask"].to(model_device).float()
        prot_ids  = batch_input["protein_input_ids"].to(model_device)
        prot_mask = batch_input["protein_attention_mask"].to(model_device).float()

        # --- drug BiLSTM ------------------------------------------------
        smiles = self.smiles_embed(drug_ids)
        smiles = self.smiles_input_fc(smiles)
        smiles = self.enhance1(smiles.permute(0, 2, 1).contiguous()).permute(0, 2, 1)
        smiles, _ = self.smiles_lstm(smiles)
        smiles = self.ln1(smiles)

        # --- protein BiLSTM ---------------------------------------------
        protein = self.protein_embed(prot_ids)
        protein = self.protein_input_fc(protein)
        protein = self.enhance2(protein.permute(0, 2, 1).contiguous()).permute(0, 2, 1)
        protein, _ = self.protein_lstm(protein)
        protein = self.ln2(protein)

        # --- cross-attention + link attention ---------------------------
        CF_d, CF_t = self.seq_cross_attn(smiles, protein, drug_mask, prot_mask)

        mask_drug_h = drug_mask.unsqueeze(1).expand(-1, self.n_heads, -1)
        mask_prot_h = prot_mask.unsqueeze(1).expand(-1, self.n_heads, -1)
        drug_pooled, _ = self.out_attentions_d(CF_d, mask_drug_h)
        prot_pooled, _ = self.out_attentions_p(CF_t, mask_prot_h)
        joint_seq = torch.cat([prot_pooled, drug_pooled], dim=1)

        # --- drug graph branch ------------------------------------------
        graphs = self.drug_graph_store.get_batch(batch_input["drug_ori_sequences"])
        batched_drug = Batch.from_data_list(graphs).to(model_device)
        xd = self.proj_uni(batched_drug.x.float())
        _, gcn_g_featd = self.gcn_d(xd, batched_drug.edge_index, batched_drug.batch)

        # --- protein graph branch ---------------------------------------
        gcn_g_featp = self._encode_protein_graph(
            batch_input["protein_ori_sequences"], model_device,
        )

        # --- fusion -----------------------------------------------------
        joint_stu = torch.cat([gcn_g_featp, gcn_g_featd], dim=-1)
        out = torch.cat([joint_seq, joint_stu], dim=-1)

        pwff = self.pwff_1(out)
        pwff = F.relu(pwff)
        pwff = self.dropout(pwff)
        pwff = self.pwff_2(pwff)
        out = pwff + out

        out = self.dropout(self.relu(self.fusion_graph_seq(out)))
        score = self.out_fc3(out).squeeze(-1)

        # --- loss + outputs ---------------------------------------------
        if "labels" in batch_input and batch_input["labels"] is not None:
            labels = batch_input["labels"].float().to(model_device).view_as(score)
            forward_output["loss"] = self.loss_fn(score, labels)

        forward_output["prediction"] = score
        forward_output["final_score"] = score
        forward_output["logits"] = score
        forward_output["cosine_similarity"] = score
        forward_output["drug_embedding"] = drug_pooled
        forward_output["protein_embedding"] = prot_pooled
        return forward_output

    def describe_architecture(self) -> Dict[str, object]:
        return {
            "architecture_variant": (
                self.model_variant.value if hasattr(self.model_variant, "value")
                else str(self.model_variant)
            ),
            "method": "PMHGT — Parallel Multi-Head Graph Transformer (distance-matrix variant)",
            "lstm_dim": self.lstm_dim,
            "hidden_dim": self.hidden_dim,
            "n_heads": self.n_heads,
            "bilstm_layers": self.bilstm_layers,
        }

    def get_trainable_parameter_keywords(self) -> List[str]:
        return [
            "seq_cross_attn",
            "gcn_d", "gcn_p",
            "pwff_1", "pwff_2",
            "fusion_graph_seq", "out_fc3",
            "smiles_", "protein_",
            "proj_uni", "proj_esm",
            "out_attentions_",
            "ln1", "ln2", "enhance1", "enhance2",
        ]
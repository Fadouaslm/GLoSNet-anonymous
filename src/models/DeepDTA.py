from __future__ import annotations
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.configs import ModelConfigs
from src.models.base_model import BaseModel


class DeepDTAModel(BaseModel):
    """
    PyTorch implementation of DeepDTA (Öztürk et al., 2018).

    Uses 1D Convolutional Neural Networks over categorical character sequences
    for SMILES and protein targets, combined with Global Max Pooling and
    a multi-layer fully-connected regression head.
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

        hyper = model_configs.model_hyperparameters
        self.model_variant = model_configs.architecture_variant

        # Vocabulary sizes & Embedding dimensions
        self.charsmiset_size = getattr(hyper, "charsmiset_size", 64)
        self.charseqset_size = getattr(hyper, "charseqset_size", 25)
        self.embedding_dim = getattr(hyper, "embedding_dim", 128)

        # Convolution hyper-parameters
        self.num_filters = getattr(hyper, "num_filters", 32)
        self.smi_window_length = getattr(hyper, "smi_window_lengths", 4)
        self.seq_window_length = getattr(hyper, "seq_window_lengths", 8)
        self.dropout_rate = getattr(hyper, "dropout", 0.1)

        # ------------------------------------------------------------------ #
        # SMILES / Drug 1D-CNN Branch
        # ------------------------------------------------------------------ #
        self.drug_embedding = nn.Embedding(
            num_embeddings=self.charsmiset_size + 1,
            embedding_dim=self.embedding_dim,
        )
        self.drug_conv1 = nn.Conv1d(
            in_channels=self.embedding_dim,
            out_channels=self.num_filters,
            kernel_size=self.smi_window_length,
            padding="same",
        )
        self.drug_conv2 = nn.Conv1d(
            in_channels=self.num_filters,
            out_channels=self.num_filters * 2,
            kernel_size=self.smi_window_length,
            padding="same",
        )
        self.drug_conv3 = nn.Conv1d(
            in_channels=self.num_filters * 2,
            out_channels=self.num_filters * 3,
            kernel_size=self.smi_window_length,
            padding="same",
        )

        # ------------------------------------------------------------------ #
        # Protein / Target 1D-CNN Branch
        # ------------------------------------------------------------------ #
        self.protein_embedding = nn.Embedding(
            num_embeddings=self.charseqset_size + 1,
            embedding_dim=self.embedding_dim,
        )
        self.protein_conv1 = nn.Conv1d(
            in_channels=self.embedding_dim,
            out_channels=self.num_filters,
            kernel_size=self.seq_window_length,
            padding="same",
        )
        self.protein_conv2 = nn.Conv1d(
            in_channels=self.num_filters,
            out_channels=self.num_filters * 2,
            kernel_size=self.seq_window_length,
            padding="same",
        )
        self.protein_conv3 = nn.Conv1d(
            in_channels=self.num_filters * 2,
            out_channels=self.num_filters * 3,
            kernel_size=self.seq_window_length,
            padding="same",
        )

        # ------------------------------------------------------------------ #
        # Fully-Connected MLP Prediction Head
        # ------------------------------------------------------------------ #
        concat_dim = (self.num_filters * 3) + (self.num_filters * 3)
        self.fc1 = nn.Linear(concat_dim, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc3 = nn.Linear(1024, 512)
        self.out_proj = nn.Linear(512, 1)

        self.dropout = nn.Dropout(self.dropout_rate)
        self.loss_fn = (
            nn.HuberLoss()
            if "huber" in getattr(model_configs, "loss_function", "mse")
            else nn.MSELoss()
        )

    def _forward_drug(self, drug_seqs: torch.Tensor) -> torch.Tensor:
        # [Batch, SMI_Len] -> [Batch, SMI_Len, Embedding_Dim]
        x = self.drug_embedding(drug_seqs)
        # Transpose for PyTorch Conv1d: [Batch, Embedding_Dim, SMI_Len]
        x = x.transpose(1, 2)
        x = F.relu(self.drug_conv1(x))
        x = F.relu(self.drug_conv2(x))
        x = F.relu(self.drug_conv3(x))
        # Global Max Pooling -> [Batch, Num_Filters * 3]
        x = torch.max(x, dim=-1)[0]
        return x

    def _forward_protein(self, protein_seqs: torch.Tensor) -> torch.Tensor:
        # [Batch, Seq_Len] -> [Batch, Seq_Len, Embedding_Dim]
        x = self.protein_embedding(protein_seqs)
        # Transpose for PyTorch Conv1d: [Batch, Embedding_Dim, Seq_Len]
        x = x.transpose(1, 2)
        x = F.relu(self.protein_conv1(x))
        x = F.relu(self.protein_conv2(x))
        x = F.relu(self.protein_conv3(x))
        # Global Max Pooling -> [Batch, Num_Filters * 3]
        x = torch.max(x, dim=-1)[0]
        return x

    def forward(self, batch_input: Dict, **kwargs) -> Dict[str, torch.Tensor]:
        forward_output: Dict[str, torch.Tensor] = {}
        model_device = self.out_proj.weight.device

        drug_tokens = batch_input["drug_input_ids"].to(model_device)
        protein_tokens = batch_input["protein_input_ids"].to(model_device)

        # 1. Feature extraction through 1D CNNs
        drug_feat = self._forward_drug(drug_tokens)
        protein_feat = self._forward_protein(protein_tokens)

        # 2. Concatenation of pooling features
        interaction_feat = torch.cat([drug_feat, protein_feat], dim=-1)

        # 3. Fully-Connected Regression Head
        x = F.relu(self.fc1(interaction_feat))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))

        final_score = self.out_proj(x).squeeze(-1)

        # Loss calculation
        if "labels" in batch_input and batch_input["labels"] is not None:
            labels = batch_input["labels"].float().to(model_device).view_as(final_score)
            forward_output["loss"] = self.loss_fn(final_score, labels)

        # Output payload consistent with repository standards
        forward_output["prediction"] = final_score
        forward_output["final_score"] = final_score
        forward_output["logits"] = final_score
        forward_output["cosine_similarity"] = final_score
        forward_output["drug_embedding"] = drug_feat
        forward_output["protein_embedding"] = protein_feat

        return forward_output

    def describe_architecture(self) -> Dict[str, object]:
        return {
            "architecture_variant": (
                self.model_variant.value
                if hasattr(self.model_variant, "value")
                else str(self.model_variant)
            ),
            "method": "DeepDTA — 1D CNNs with Global Max Pooling (Öztürk et al., 2018)",
            "num_filters": self.num_filters,
            "smi_window_length": self.smi_window_length,
            "seq_window_length": self.seq_window_length,
            "embedding_dim": self.embedding_dim,
            "fc_layers": [1024, 1024, 512, 1],
        }

    def get_trainable_parameter_keywords(self):
        return [
            "drug_embedding",
            "drug_conv",
            "protein_embedding",
            "protein_conv",
            "fc1",
            "fc2",
            "fc3",
            "out_proj",
        ]
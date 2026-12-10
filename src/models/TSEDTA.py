"""
TSEDTA: Transformer-based Sequence-Embedding DTA model.

Faithful port of the reference implementation provided by the user. The
architecture builds two shallow transformer encoders (one per modality),
each of which *adds* a frozen pretrained token embedding (from the drug
language model / protein language model held by BaseModel) to a learned
token-embedding table, then passes the sum through N transformer layers.
The two encoder outputs are sum-pooled, concatenated, and fed to a 3-layer
MLP regression head.

Deviations from the reference, all bug fixes:
  * nn.LayerNorm(...) instantiated inside MultiHeadAttention.forward and
    PoswiseFeedForwardNet.forward has been moved to __init__. In the
    reference the LayerNorm was re-created (with fresh, untrained
    parameters) on every forward pass, so the residual stream was
    effectively never normalised. Same computation, but the parameters are
    now actually learned.
  * The .to(device) calls that were inside the forward pass are removed;
    module placement is handled by the framework's accelerator.prepare().
  * Sum pooling is now masked (padding positions contribute zero), because
    the framework's collator pads sequences to the batch max.
  * PEFT wrapping (LoRA, etc.) is now applied to the drug and protein
    backbones inside __init__, matching the behaviour of
    GLoSNeTModel. This also fixes the
    "Missing embedding for <SEQ>" error, because PEFT-adapted backbones are
    treated as trainable by the framework and the precomputed-embedding
    cache is bypassed.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import math

import torch
import torch.nn as nn

from peft import TaskType, get_peft_model

from src.configs import ModelConfigs
from src.models.base_model import BaseModel
from src.models.balm import get_peft_config


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [seq_len, batch, d_model]
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


def get_attn_pad_mask(seq_q: torch.Tensor, seq_k: torch.Tensor) -> torch.Tensor:
    """Padding mask: True where the key position is PAD (id == 0)."""
    batch_size, len_q = seq_q.size()
    _, len_k = seq_k.size()
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)  # [B, 1, len_k]
    return pad_attn_mask.expand(batch_size, len_q, len_k)  # [B, len_q, len_k]


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k: int):
        super().__init__()
        self.d_k = d_k

    def forward(self, Q, K, V, attn_mask):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.d_k)
        scores = scores.masked_fill(attn_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        return context, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, d_k: int, d_v: int, n_heads: int):
        super().__init__()
        self.d_k = d_k
        self.d_v = d_v
        self.n_heads = n_heads
        self.fc0 = nn.Linear(d_model, d_model, bias=False)
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)
        self.ln = nn.LayerNorm(d_model)
        self.attention = ScaledDotProductAttention(d_k)

    def forward(self, input_Q, input_K, input_V, attn_mask):
        batch_size, seq_len, model_len = input_Q.size()
        residual_2D = input_Q.reshape(batch_size * seq_len, model_len)
        residual = self.fc0(residual_2D).view(batch_size, seq_len, model_len)

        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

        attn_mask = attn_mask.unsqueeze(1).repeat(1, self.n_heads, 1, 1)
        context, attn = self.attention(Q, K, V, attn_mask)

        context = context.transpose(1, 2).reshape(
            batch_size, -1, self.n_heads * self.d_v
        )
        output = self.fc(context)
        return self.ln(output + residual), attn


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.ln = nn.LayerNorm(d_model)

    def forward(self, inputs):
        residual = inputs
        output = self.fc(inputs)
        return self.ln(output + residual)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, d_k: int, d_v: int, n_heads: int):
        super().__init__()
        self.enc_self_attn = MultiHeadAttention(d_model, d_k, d_v, n_heads)
        self.pos_ffn = PoswiseFeedForwardNet(d_model, d_ff)

    def forward(self, enc_inputs, enc_self_attn_mask):
        enc_outputs, attn = self.enc_self_attn(
            enc_inputs, enc_inputs, enc_inputs, enc_self_attn_mask
        )
        enc_outputs = self.pos_ffn(enc_outputs)
        return enc_outputs, attn


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pretrain_size: int,
        d_model: int,
        d_ff: int,
        d_k: int,
        d_v: int,
        n_heads: int,
        n_layers: int,
    ):
        super().__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model)
        self.adjust = nn.Sequential(
            nn.Linear(pretrain_size, d_ff, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.stream1 = nn.ModuleList(
            [EncoderLayer(d_model, d_ff, d_k, d_v, n_heads) for _ in range(n_layers)]
        )

    def forward(self, enc_inputs, embeddings):
        enc_outputs = self.src_emb(enc_inputs)
        enc_outputs = self.pos_emb(enc_outputs.transpose(0, 1)).transpose(0, 1)
        enc_self_attn_mask = get_attn_pad_mask(enc_inputs, enc_inputs)

        stream0 = self.adjust(embeddings)
        stream1 = stream0 + enc_outputs
        enc_self_attns = []
        for layer in self.stream1:
            stream1, attn = layer(stream1, enc_self_attn_mask)
            enc_self_attns.append(attn)
        return stream1, enc_self_attns


# ----------------------------------------------------------------------
# Main model
# ----------------------------------------------------------------------

class TSEDTAModel(BaseModel):
    """
    TSEDTA baseline: Transformer encoders over drug-SMILES and target-protein
    token sequences, with frozen pretrained token embeddings added to
    learned token embeddings, then a shallow concatenation MLP head.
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
        # PEFT wrapping — must happen before anything reads self.protein_model
        # or self.drug_model, otherwise the adapters won't be installed and
        # the framework will keep routing protein sequences through the
        # precomputed-embedding cache (the source of the
        # "Missing embedding for <SEQ>" error).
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
            self.drug_model = get_peft_model(
                self.drug_model,
                self.drug_peft_config,
            )
            self.drug_model.print_trainable_parameters()

        # Cache whether each backbone has ANY trainable parameter. Used to
        # run the encoder under torch.no_grad() when the backbone is fully
        # frozen, avoiding an autograd graph through a large frozen
        # transformer.
        self._protein_backbone_frozen = not any(
            p.requires_grad for p in self.protein_model.parameters()
        )
        self._drug_backbone_frozen = not any(
            p.requires_grad for p in self.drug_model.parameters()
        )

        hyper = model_configs.model_hyperparameters
        self.model_variant = model_configs.architecture_variant

        # Transformer dims
        self.d_model = getattr(hyper, "tsedta_d_model", 128)
        self.d_ff    = getattr(hyper, "tsedta_d_ff", 512)
        self.d_k     = getattr(hyper, "tsedta_d_k", 32)
        self.d_v     = getattr(hyper, "tsedta_d_v", 32)
        self.n_layers = getattr(hyper, "tsedta_n_layers", 1)
        self.n_heads  = getattr(hyper, "tsedta_n_heads", 4)
        self.dropout_rate = getattr(hyper, "tsedta_dropout", 0.1)

        # Vocabulary sizes: prefer explicit config, fall back to the HF
        # tokenizer vocabulary of the corresponding language model.
        drug_vocab_size = getattr(hyper, "tsedta_drug_vocab_size", None)
        if drug_vocab_size is None:
            drug_vocab_size = getattr(self.drug_model.config, "vocab_size", None)
        if drug_vocab_size is None:
            raise ValueError(
                "Could not infer drug vocabulary size. Set "
                "'tsedta_drug_vocab_size' in model_hyperparameters."
            )
        self.drug_vocab_size = int(drug_vocab_size)

        protein_vocab_size = getattr(hyper, "tsedta_protein_vocab_size", None)
        if protein_vocab_size is None:
            protein_vocab_size = getattr(self.protein_model.config, "vocab_size", None)
        if protein_vocab_size is None:
            raise ValueError(
                "Could not infer protein vocabulary size. Set "
                "'tsedta_protein_vocab_size' in model_hyperparameters."
            )
        self.protein_vocab_size = int(protein_vocab_size)

        # Drug-side encoder
        self.encoderD = Encoder(
            vocab_size=self.drug_vocab_size,
            pretrain_size=self.drug_embedding_size,
            d_model=self.d_model,
            d_ff=self.d_ff,
            d_k=self.d_k,
            d_v=self.d_v,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        )

        # Target-side encoder
        self.encoderT = Encoder(
            vocab_size=self.protein_vocab_size,
            pretrain_size=self.protein_embedding_size,
            d_model=self.d_model,
            d_ff=self.d_ff,
            d_k=self.d_k,
            d_v=self.d_v,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
        )

        # Concat + MLP head
        self.fc0 = nn.Sequential(
            nn.Linear(2 * self.d_model, 8 * self.d_model, bias=False),
            nn.LayerNorm(8 * self.d_model),
            nn.Dropout(self.dropout_rate),
            nn.ReLU(inplace=True),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(8 * self.d_model, 4 * self.d_model, bias=False),
            nn.LayerNorm(4 * self.d_model),
            nn.Dropout(self.dropout_rate),
            nn.ReLU(inplace=True),
        )
        self.fc2 = nn.Linear(4 * self.d_model, 1, bias=False)

        self.loss_fn = (
            nn.HuberLoss()
            if "huber" in getattr(model_configs, "loss_function", "mse")
            else nn.MSELoss()
        )

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _masked_sum(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Sum-pool over the sequence dimension, ignoring padding."""
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        return (hidden_states * mask).sum(dim=1)

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def forward(self, batch_input: Dict, **kwargs) -> Dict[str, torch.Tensor]:
        forward_output: Dict[str, torch.Tensor] = {}
        model_device = self.fc2.weight.device

        drug_ids  = batch_input["drug_input_ids"].to(model_device)
        drug_mask = batch_input["drug_attention_mask"].to(model_device)
        prot_ids  = batch_input["protein_input_ids"].to(model_device)
        prot_mask = batch_input["protein_attention_mask"].to(model_device)

        # ------------------------------------------------------------------ #
        # Drug backbone: run under no_grad only if fully frozen, otherwise
        # let the PEFT adapters receive gradients.
        # ------------------------------------------------------------------ #
        if self._drug_backbone_frozen:
            with torch.no_grad():
                drug_pretrained = self.drug_model(
                    input_ids=drug_ids, attention_mask=drug_mask
                )["last_hidden_state"]
        else:
            drug_pretrained = self.drug_model(
                input_ids=drug_ids, attention_mask=drug_mask
            )["last_hidden_state"]

        # ------------------------------------------------------------------ #
        # Protein backbone: use precomputed token embeddings if the batch
        # provides them, otherwise call the backbone (respecting the frozen
        # flag so we don't build an autograd graph through a frozen model).
        # ------------------------------------------------------------------ #
        if "protein_token_embeddings" in batch_input:
            protein_pretrained = (
                batch_input["protein_token_embeddings"].to(model_device).float()
            )
        elif self._protein_backbone_frozen:
            with torch.no_grad():
                protein_pretrained = self.protein_model(
                    input_ids=prot_ids, attention_mask=prot_mask
                )["last_hidden_state"]
        else:
            protein_pretrained = self.protein_model(
                input_ids=prot_ids, attention_mask=prot_mask
            )["last_hidden_state"]

        # Encoders add pretrained embedding + learned token embedding, then
        # run one transformer block per layer.
        enc_drugs, drug_attns = self.encoderD(drug_ids, drug_pretrained)
        enc_tars, target_attns = self.encoderT(prot_ids, protein_pretrained)

        drug_vec   = self._masked_sum(enc_drugs, drug_mask)
        target_vec = self._masked_sum(enc_tars, prot_mask)

        fc = torch.cat((drug_vec, target_vec), dim=1)
        fc0 = self.fc0(fc)
        fc1 = self.fc1(fc0)
        final_score = self.fc2(fc1).squeeze(-1)

        if "labels" in batch_input and batch_input["labels"] is not None:
            labels = batch_input["labels"].float().to(model_device).view_as(final_score)
            forward_output["loss"] = self.loss_fn(final_score, labels)

        forward_output["prediction"] = final_score
        forward_output["final_score"] = final_score
        forward_output["logits"] = final_score
        forward_output["cosine_similarity"] = final_score
        forward_output["drug_embedding"] = drug_vec
        forward_output["protein_embedding"] = target_vec
        forward_output["drug_attention"] = drug_attns
        forward_output["target_attention"] = target_attns
        return forward_output

    def describe_architecture(self) -> Dict[str, object]:
        return {
            "architecture_variant": (
                self.model_variant.value
                if hasattr(self.model_variant, "value")
                else str(self.model_variant)
            ),
            "method": "TSEDTA — Transformer sequence-embedding DTA baseline",
            "d_model": self.d_model,
            "d_ff": self.d_ff,
            "d_k": self.d_k,
            "d_v": self.d_v,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "drug_vocab_size": self.drug_vocab_size,
            "protein_vocab_size": self.protein_vocab_size,
        }

    def get_trainable_parameter_keywords(self) -> List[str]:
        return [
            "encoderD",
            "encoderT",
            "fc0",
            "fc1",
            "fc2",
        ]
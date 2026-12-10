from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from peft import (
    IA3Config,
    LoHaConfig,
    LoKrConfig,
    LoraConfig,
    TaskType,
    get_peft_model,
)

from src.configs import ModelConfigs

PEFT_TYPE_TO_CONFIG_MAPPING = {
    "lora": LoraConfig,
    "loha": LoHaConfig,
    "lokr": LoKrConfig,
    "ia3": IA3Config,
}


def get_peft_config(peft_type):
    return PEFT_TYPE_TO_CONFIG_MAPPING[peft_type]


class BALM(nn.Module):
    """
    BALM model using protein and ligand language models, projecting them into a shared space 
    using a cosine similarity metric for compatibility.
    """

    def __init__(
        self,
        model_configs: ModelConfigs,
        protein_embedding_size: Optional[int] = None,
        drug_embedding_size: Optional[int] = None,
        protein_model: Optional[nn.Module] = None,
        drug_model: Optional[nn.Module] = None,
    ):
        super(BALM, self).__init__()
        self.model_configs = model_configs

        # Load base backbone models
        self.protein_model = protein_model or AutoModel.from_pretrained(
            model_configs.protein_model_name_or_path
        )
        self.drug_model = drug_model or AutoModel.from_pretrained(
            model_configs.drug_model_name_or_path
        )

        # Freeze backbones by default
        for param in self.protein_model.parameters():
            param.requires_grad = False

        for param in self.drug_model.parameters():
            param.requires_grad = False

        # Apply PEFT adapters if specified
        if model_configs.protein_peft_hyperparameters:
            self.protein_peft_config = get_peft_config(
                model_configs.protein_fine_tuning_type
            )(
                **model_configs.protein_peft_hyperparameters,
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.protein_model = get_peft_model(
                self.protein_model, self.protein_peft_config
            )

        if model_configs.drug_peft_hyperparameters:
            self.drug_peft_config = get_peft_config(
                model_configs.drug_fine_tuning_type
            )(
                **model_configs.drug_peft_hyperparameters,
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.drug_model = get_peft_model(self.drug_model, self.drug_peft_config)

        # Make pooler layers trainable
        self._set_pooler_layer_to_trainable()

        # Resolve embedding hidden sizes
        self.protein_embedding_size = self._resolve_hidden_size(
            self.protein_model, protein_embedding_size, "protein"
        )
        self.drug_embedding_size = self._resolve_hidden_size(
            self.drug_model, drug_embedding_size, "drug"
        )

        # Linear projection layers
        self.protein_projection = nn.Linear(
            self.protein_embedding_size,
            model_configs.model_hyperparameters.projected_size,
        )
        self.drug_projection = nn.Linear(
            self.drug_embedding_size,
            model_configs.model_hyperparameters.projected_size,
        )

        self.relu_before_cosine = (
            self.model_configs.model_hyperparameters.relu_before_cosine
        )
        self.dropout = nn.Dropout(model_configs.model_hyperparameters.projected_dropout)

        self.loss_fn_type = model_configs.loss_function
        self.loss_fn = nn.MSELoss()

    @staticmethod
    def _resolve_hidden_size(
        model: nn.Module, explicit_size: Optional[int], model_name: str
    ) -> int:
        if explicit_size is not None:
            return explicit_size

        config = getattr(model, "config", None)
        for attribute in ["hidden_size", "d_model", "dim"]:
            hidden_size = getattr(config, attribute, None)
            if hidden_size is not None:
                return int(hidden_size)

        raise ValueError(
            f"Could not infer {model_name} hidden size from model config. "
            "Pass the embedding size explicitly when constructing the model."
        )

    @staticmethod
    def masked_mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        summed = torch.sum(hidden_states * mask, dim=1)
        denom = torch.clamp(mask.sum(dim=1), min=1.0)
        return summed / denom

    @staticmethod
    def select_pooler_or_mean(
        model_output: dict, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        pooler_output = model_output.get("pooler_output")
        if pooler_output is not None:
            return pooler_output
        return BALM.masked_mean_pool(model_output["last_hidden_state"], attention_mask)

    def _set_pooler_layer_to_trainable(self):
        for name, param in self.protein_model.named_parameters():
            if "pooler.dense" in name:
                param.requires_grad = True
        for name, param in self.drug_model.named_parameters():
            if "pooler.dense" in name:
                param.requires_grad = True

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0
        for name, param in self.named_parameters():
            num_params = param.numel()
            if num_params == 0 and hasattr(param, "ds_numel"):
                num_params = param.ds_numel

            if param.__class__.__name__ == "Params4bit":
                num_params = num_params * 2

            all_param += num_params
            if param.requires_grad:
                print(name)
                trainable_params += num_params

        print(
            f"trainable params: {trainable_params:,d} || all params: {all_param:,d} || trainable%: {100 * trainable_params / all_param:.2f}%"
        )

    @staticmethod
    def cosine_similarity_to_pkd(cosine_similarity, pkd_upper_bound, pkd_lower_bound):
        pkd_range = pkd_upper_bound - pkd_lower_bound
        return (cosine_similarity + 1) / 2 * pkd_range + pkd_lower_bound

    def forward(self, batch_input, **kwargs):
        forward_output = {}

        use_precomputed = "protein_token_embeddings" in batch_input or "protein_embeddings" in batch_input

        if use_precomputed:
            token_key = "protein_token_embeddings" if "protein_token_embeddings" in batch_input else "protein_embeddings"
            protein_embedding = batch_input[token_key]
            if protein_embedding.ndim == 3:
                protein_embedding = self.select_pooler_or_mean(
                    {"last_hidden_state": protein_embedding}, batch_input["protein_attention_mask"]
                )
        else:
            # Standard tokenized forward pass
            protein_outputs = self.protein_model(
                input_ids=batch_input["protein_input_ids"],
                attention_mask=batch_input["protein_attention_mask"],
            )
            protein_embedding = self.select_pooler_or_mean(
                protein_outputs, batch_input["protein_attention_mask"]
            )

        protein_embedding = self.dropout(protein_embedding)
        protein_embedding = self.protein_projection(protein_embedding)


        # Drug encoding pass
        drug_outputs = self.drug_model(
            input_ids=batch_input["drug_input_ids"],
            attention_mask=batch_input["drug_attention_mask"],
        )
        drug_embedding = self.select_pooler_or_mean(
            drug_outputs, batch_input["drug_attention_mask"]
        )
        drug_embedding = self.dropout(drug_embedding)
        drug_embedding = self.drug_projection(drug_embedding)

        if self.relu_before_cosine:
            protein_embedding = F.relu(protein_embedding)
            drug_embedding = F.relu(drug_embedding)

        # Cosine similarity calculation
        cosine_similarity = F.cosine_similarity(protein_embedding, drug_embedding)

        if "labels" in batch_input and batch_input["labels"] is not None:
            forward_output["loss"] = self.loss_fn(
                cosine_similarity, batch_input["labels"].float().view_as(cosine_similarity)
            )

        forward_output["prediction"] = cosine_similarity
        forward_output["final_score"] = cosine_similarity
        forward_output["global_score"] = cosine_similarity
        forward_output["local_score"] = torch.zeros_like(cosine_similarity)
        forward_output["logits"] = cosine_similarity
        forward_output["cosine_similarity"] = cosine_similarity
        forward_output["protein_embedding"] = protein_embedding
        forward_output["drug_embedding"] = drug_embedding

        return forward_output
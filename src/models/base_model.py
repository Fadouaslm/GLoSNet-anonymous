from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel
from src.configs import ModelConfigs


class BaseModel(nn.Module):
    """
    BaseModel integrates both protein and ligand laguage models.

    Attributes:
        model_configs (ModelConfigs): The configuration object for the model.
        protein_model (AutoModel): The pre-trained protein model.
        drug_model (AutoModel): The pre-trained ligand model.
        protein_embedding_size (int): The size of the protein model embeddings.
        drug_embedding_size (int): The size of the drug model embeddings.
    """

    def __init__(
        self,
        model_configs,
        protein_embedding_size: Optional[int],
        drug_embedding_size: Optional[int],
        protein_model: Optional[nn.Module] = None,
        drug_model: Optional[nn.Module] = None,
    ):
        """
        Initializes the BaseModel with the given configuration.

        Args:
            model_configs (ModelConfigs): The configuration object for the model.
        """
        super(BaseModel, self).__init__()
        self.model_configs = model_configs

        self.protein_model = protein_model or AutoModel.from_pretrained(
            model_configs.protein_model_name_or_path
        )
        self.drug_model = drug_model or AutoModel.from_pretrained(
            model_configs.drug_model_name_or_path
        )

        for name, param in self.protein_model.named_parameters():
            param.requires_grad = False

        for name, param in self.drug_model.named_parameters():
            param.requires_grad = False

        self._set_pooler_layer_to_trainable()

        self.protein_embedding_size = self._resolve_hidden_size(
            self.protein_model, protein_embedding_size, "protein"
        )
        self.drug_embedding_size = self._resolve_hidden_size(
            self.drug_model, drug_embedding_size, "drug"
        )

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
        """
        Mean-pool token embeddings while ignoring padding tokens.

        Args:
            hidden_states: [batch, tokens, hidden]
            attention_mask: [batch, tokens]

        Returns:
            [batch, hidden]
        """
        mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
        summed = torch.sum(hidden_states * mask, dim=1)
        denom = torch.clamp(mask.sum(dim=1), min=1.0)
        return summed / denom

    @staticmethod
    def select_pooler_or_mean(
        model_output: dict, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Prefer the model pooler output when present; otherwise fall back to masked mean pooling.
        """
        pooler_output = model_output.get("pooler_output")
        if pooler_output is not None:
            return pooler_output
        return BaseModel.masked_mean_pool(model_output["last_hidden_state"], attention_mask)

    def get_trainable_parameter_keywords(self):
        """
        Parameter-name fragments that should stay trainable after loading a checkpoint.

        The base BALM behavior keeps projection layers trainable.
        """
        return ["projection"]

    def _set_pooler_layer_to_trainable(self):
        """
        Manually sets the pooler layer to be trainable for both protein and drug models.
        """
        for name, param in self.protein_model.named_parameters():
            if "pooler.dense" in name:
                param.requires_grad = True
        for name, param in self.drug_model.named_parameters():
            if "pooler.dense" in name:
                param.requires_grad = True

    def print_trainable_params(self):
        """
        Prints the number of trainable parameters in the model.
        """
        trainable_params = 0
        all_param = 0
        for name, param in self.named_parameters():
            num_params = param.numel()
            # if using DS Zero 3 and the weights are initialized empty
            if num_params == 0 and hasattr(param, "ds_numel"):
                num_params = param.ds_numel

            # Due to the design of 4bit linear layers from bitsandbytes
            # one needs to multiply the number of parameters by 2 to get
            # the correct number of parameters
            if param.__class__.__name__ == "Params4bit":
                num_params = num_params * 2

            all_param += num_params
            if param.requires_grad:
                print(name)
                trainable_params += num_params

        print(
            f"trainable params: {trainable_params:,d} || all params: {all_param:,d} || trainable%: {100 * trainable_params / all_param}"
        )

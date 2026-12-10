import json
from pathlib import Path
from typing import Tuple
import os
import re
import torch
from huggingface_hub import hf_hub_download

from src.configs import ModelConfigs
from src.models.base_model import BaseModel

def load_trained_model(model: BaseModel, model_configs: ModelConfigs, is_training: bool) -> BaseModel:
    print(f"Loading checkpoint from {model_configs.checkpoint_path}")

    # Determine the checkpoint file path
    # Determine the checkpoint file path
    if os.path.isdir(model_configs.checkpoint_path):
        bin_path = os.path.join(model_configs.checkpoint_path, "pytorch_model.bin")
        safetensors_path = os.path.join(model_configs.checkpoint_path, "model.safetensors")
        if os.path.exists(bin_path):
            checkpoint_file = bin_path
        elif os.path.exists(safetensors_path):
            checkpoint_file = safetensors_path
        else:
            raise FileNotFoundError(
                f"No checkpoint file (pytorch_model.bin or model.safetensors) found in {model_configs.checkpoint_path}")
    else:
        # Treat as Hugging Face Hub repo ID (downloads pytorch_model.bin by default)
        checkpoint_file = hf_hub_download(
            repo_id=model_configs.checkpoint_path,
            filename="pytorch_model.bin",
            token=os.getenv("HF_TOKEN"),
        )

    # Load checkpoint

    model_device = next(model.parameters()).device
    if checkpoint_file.endswith(".safetensors"):
        from safetensors.torch import load_file
        checkpoint = load_file(checkpoint_file)  # loads to CPU
        # Move each tensor to the model's device
        checkpoint = {k: v.to(model_device) for k, v in checkpoint.items()}
    else:
        checkpoint = torch.load(checkpoint_file, map_location=model_device)

    # (Rest of your existing name mapping, filtering, and loading code follows...)
    model_state_dict = model.state_dict()

    name_mapping = {}
    for name, param in checkpoint.items():
        if (
            "protein_model.base_model.model.encoder.layer" in name
            or "drug_model.base_model.model.encoder.layer" in name
        ) and (
            "attention.self.query.weight" in name
            or "attention.self.query.bias" in name
            or "attention.self.key.weight" in name
            or "attention.self.key.bias" in name
            or "attention.self.value.weight" in name
            or "attention.self.value.bias" in name
        ):
            new_name = name.replace(
                "attention.self.query.weight",
                "attention.self.query.base_layer.weight",
            )
            new_name = new_name.replace(
                "attention.self.query.bias", "attention.self.query.base_layer.bias"
            )
            new_name = new_name.replace(
                "attention.self.key.weight", "attention.self.key.base_layer.weight"
            )
            new_name = new_name.replace(
                "attention.self.key.bias", "attention.self.key.base_layer.bias"
            )
            new_name = new_name.replace(
                "attention.self.value.weight",
                "attention.self.value.base_layer.weight",
            )
            new_name = new_name.replace(
                "attention.self.value.bias", "attention.self.value.base_layer.bias"
            )
            name_mapping[name] = new_name

    for old, new in name_mapping.items():
        checkpoint[new] = checkpoint[old]

    filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_state_dict}
    missing_keys = [k for k in model_state_dict if k not in checkpoint]

    model_state_dict.update(filtered_checkpoint)
    model.load_state_dict(model_state_dict)

    if missing_keys:
        print(f"Missing keys in checkpoint: {missing_keys}")

    # Merge adapters if needed
    if model_configs.protein_fine_tuning_type in ["lora", "lokr", "loha", "ia3"]:
        print("Merging protein model with its adapter")
        model.protein_model.merge_and_unload()
    if model_configs.drug_fine_tuning_type in ["lora", "lokr", "loha", "ia3"]:
        print("Merging drug model with its adapter")
        model.drug_model.merge_and_unload()

    # Set trainable parameters
    if is_training:
        trainable_keywords = ["projection"]
        if hasattr(model, "get_trainable_parameter_keywords"):
            trainable_keywords = model.get_trainable_parameter_keywords()
        for name, params in model.named_parameters():
            if not any(keyword in name for keyword in trainable_keywords):
                params.requires_grad = False
        model.print_trainable_params()
    else:
        for name, params in model.named_parameters():
            params.requires_grad = False
        model.eval()

    return model

def load_pretrained_pkd_bounds(checkpoint_path: str) -> Tuple[float, float]:
    """
    Load pre-defined pKd bounds based on the specific checkpoint.

    Args:
        checkpoint_path (str): Path to the model checkpoint.

    Returns:
        Tuple[float, float]: The lower and upper bounds of pKd values for the given dataset.

    Raises:
        ValueError: If the checkpoint path does not match any known pKd scale.
    """
    known_bounds = {
    }

    checkpoint_path_lower = checkpoint_path.lower()
    for key, bounds in known_bounds.items():
        if key in checkpoint_path_lower:
            return bounds

    checkpoint_dir = Path(checkpoint_path)
    if checkpoint_dir.is_file():
        checkpoint_dir = checkpoint_dir.parent
    for parent in [checkpoint_dir, *checkpoint_dir.parents]:
        state_path = parent / "training_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(errors="replace"))
            lower_bound = state.get("pkd_lower_bound")
            upper_bound = state.get("pkd_upper_bound")
            if lower_bound is not None and upper_bound is not None:
                return float(lower_bound), float(upper_bound)

        config_path = parent / "configs.yaml"
        if not config_path.exists():
            continue
        text = config_path.read_text(errors="replace").lower()
        for key, bounds in known_bounds.items():
            if re.search(rf"dataset_name:\s*{re.escape(key)}\b", text):
                return bounds
            if re.search(rf"checkpoint_path:\s*.*{re.escape(key)}", text):
                return bounds

    if "davis" in checkpoint_path.lower():
        pkd_lower_bound, pkd_upper_bound = 0.0, 12.0
    elif "kiba" in checkpoint_path.lower():
        pkd_lower_bound, pkd_upper_bound = 0.0, 20.0
    else:
        # Raise an error if an unknown affinity scale is encountered
        raise ValueError(
            f"Unknown pKd scale, for {checkpoint_path}"
        )
    
    return pkd_lower_bound, pkd_upper_bound

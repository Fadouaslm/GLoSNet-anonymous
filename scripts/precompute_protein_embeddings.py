import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import hashlib
import pickle
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer, EsmModel
from accelerate import Accelerator

from src import factories
from src.configs import Configs


def protein_hash(seq):
    return hashlib.sha256(seq.strip().encode()).hexdigest()[:16]


def precompute_embeddings(dataset_df, model_name="facebook/esm2_t30_150M_UR50D",
                          batch_size=32, max_length=1200, output_dir="precomputed_embeddings"):
    output_dir = Path(output_dir) / "protein"
    output_dir.mkdir(parents=True, exist_ok=True)

    unique_proteins = dataset_df["Target"].unique().tolist()
    print(f"Unique proteins: {len(unique_proteins)}")

    accelerator = Accelerator()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).to(accelerator.device)
    model = accelerator.prepare(model)
    model.eval()

    existing = {f.stem for f in output_dir.glob("*.pt")}
    to_compute = [p for p in unique_proteins if protein_hash(p) not in existing]
    if not to_compute:
        print("All embeddings already exist.")
        return

    for i in range(0, len(to_compute), batch_size):
        batch = to_compute[i:i + batch_size]
        tokens = tokenizer(batch, padding=True, truncation=True,
                           max_length=max_length, return_tensors="pt")
        tokens = {k: v.to(accelerator.device) for k, v in tokens.items()}
        with torch.no_grad():
            outputs = model(**tokens)
            token_embeds = outputs.last_hidden_state
            mask = tokens["attention_mask"]
            pooled = (token_embeds * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        for j, seq in enumerate(batch):
            ph = protein_hash(seq)
            torch.save({
                "token_embeddings": token_embeds[j].cpu(),
                "pooled_embedding": pooled[j].cpu(),
                "attention_mask": mask[j].cpu(),
            }, output_dir / f"{ph}.pt")

    with open(output_dir / "hash_map.pkl", "wb") as f:
        pickle.dump({p: protein_hash(p) for p in unique_proteins}, f)
    print(f"Embeddings saved in {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_filepath", type=str, required=True,
                        help="Path to your training config YAML")
    parser.add_argument("--output_dir", type=str, default="precomputed_embeddings")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    # Load config from YAML
    with open(args.config_filepath, 'r') as f:
        config_dict = yaml.safe_load(f)

    # Try to instantiate Configs - Pydantic v2 uses model_validate, v1 uses parse_obj
    try:
        configs = Configs.model_validate(config_dict)
    except AttributeError:
        # Fallback for Pydantic v1
        configs = Configs(**config_dict)

    # Get dataset
    dataset = factories.get_dataset(
        configs.dataset_configs.dataset_name,
        configs.dataset_configs.harmonize_affinities_mode,
    )
    df = dataset.data
    print(f"Total pairs: {len(df)}, unique proteins: {df['Target'].nunique()}")

    precompute_embeddings(
        dataset_df=df,
        model_name=configs.model_configs.protein_model_name_or_path,
        batch_size=args.batch_size,
        max_length=configs.model_configs.model_hyperparameters.protein_max_seq_len,
        output_dir=args.output_dir,
    )
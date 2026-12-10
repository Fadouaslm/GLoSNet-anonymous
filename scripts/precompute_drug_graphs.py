"""
Precompute molecular graphs for GraphDTA-style models.

Reads the same dataset the trainer will use (via the shared `factories`
module), converts every unique SMILES to a PyG ``Data`` object with
RDKit, and saves each one as a ``.pt`` file named by a 16-char SHA-256
prefix of the SMILES. Also writes a ``hash_map.pkl`` mapping SMILES →
hash, mirroring the layout used by ``precomputed_embeddings/protein/``.

After this runs, set ``graphdta_drug_graph_dir`` in the model config to
point at the output directory. GraphDTAGAT_GCNModel will then load
graphs from disk instead of running RDKit on every forward pass, which
is 5–15× faster per training step.

Usage:
    python scripts/precompute_drug_graphs.py \
        --config_filepath configs/benchmarks/KIBA/GraphDTA.yaml \
        --output_dir precomputed_embeddings/drug_graphs
"""

import sys
import hashlib
import pickle
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from tqdm import tqdm

from src import factories
from src.configs import Configs


def smiles_hash(smiles: str) -> str:
    return hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:16]


def precompute_drug_graphs(smiles_list, output_dir, overwrite: bool = False):
    """
    Convert every unique SMILES to a PyG Data object and save it to disk.

    Each file is a dict ``{"x": Tensor[N, 78], "edge_index": Tensor[2, E]}``
    which is all GraphDTA needs. Saved with torch.save so loading is just
    a memory-mapped tensor read — no RDKit, no Python loops.
    """
    from src.models.graphdta_gat_gcn import smiles_to_pyg_data

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hash_map = {}
    failed = []
    skipped = 0
    written = 0

    print(f"Unique SMILES to process: {len(smiles_list)}")
    for smiles in tqdm(smiles_list, desc="Building graphs"):
        h = smiles_hash(smiles)
        hash_map[smiles] = h
        path = output_dir / f"{h}.pt"

        if path.exists() and not overwrite:
            skipped += 1
            continue

        try:
            data = smiles_to_pyg_data(smiles)
            torch.save({"x": data.x, "edge_index": data.edge_index}, path)
            written += 1
        except Exception as exc:
            # Keep training resilient: log bad SMILES and continue.
            failed.append((smiles, str(exc)))

    # Always (re)write the hash map so downstream code has a single source
    # of truth for "which SMILES are in the cache".
    with open(output_dir / "hash_map.pkl", "wb") as f:
        pickle.dump(hash_map, f)

    print(f"\nDone.")
    print(f"  written : {written}")
    print(f"  skipped : {skipped}  (already existed)")
    print(f"  failed  : {len(failed)}")
    print(f"  output  : {output_dir.resolve()}")

    if failed:
        fail_path = output_dir / "failed_smiles.txt"
        with open(fail_path, "w") as f:
            for s, err in failed:
                f.write(f"{s}\t{err}\n")
        print(f"  failures logged to {fail_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_filepath", type=str, required=True,
                        help="Path to the training YAML config (same one you "
                             "will use for training).")
    parser.add_argument("--output_dir", type=str,
                        default="precomputed_embeddings/drug_graphs")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-build even if the .pt file already exists.")
    args = parser.parse_args()

    with open(args.config_filepath) as f:
        config_dict = yaml.safe_load(f)

    try:
        configs = Configs.model_validate(config_dict)
    except AttributeError:
        configs = Configs(**config_dict)

    dataset = factories.get_dataset(
        configs.dataset_configs.dataset_name,
        configs.dataset_configs.harmonize_affinities_mode,
    )
    df = dataset.data
    print(f"Total pairs: {len(df)}, unique SMILES: {df['Drug'].nunique()}")

    precompute_drug_graphs(
        smiles_list=df["Drug"].astype(str).unique().tolist(),
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
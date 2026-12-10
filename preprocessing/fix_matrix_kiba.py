#!/usr/bin/env python3
"""
Recompute a single distance matrix for a specific protein hash in the KIBA dataset.
Usage: python fix_matrix_kiba.py --hash cbbfcc670c8d3cfe
"""
import argparse
import hashlib
import json
import numpy as np
import torch
from pathlib import Path
from datasets import load_dataset
from scipy.spatial import distance_matrix
from transformers import AutoTokenizer, EsmForProteinFolding

def protein_sequence_hash(sequence):
    """Generate a 16‑character hash matching the preprocessing script."""
    return hashlib.sha256(sequence.strip().encode("utf-8")).hexdigest()[:16]

def find_sequence_for_hash(target_hash, dataset_name="amirhallaji/kiba"):
    """Search the entire KIBA dataset for a sequence matching the given hash."""
    dataset = load_dataset(dataset_name)
    # The dataset usually has a 'train' split; if not, use the whole dataset.
    if "train" in dataset:
        split_dataset = dataset["train"]
    else:
        split_dataset = dataset

    # Iterate over all examples (the dataset is not huge)
    for example in split_dataset:
        # The column names in the original dataset are "Molecule Sequence" and "Protein Sequence"
        # We'll use the raw column names as in the HF dataset.
        seq = example.get("Protein Sequence")
        if seq is None:
            # fallback: maybe the column is named 'Target'
            seq = example.get("Target")
        if seq is not None and protein_sequence_hash(seq) == target_hash:
            return seq
    return None

def main():
    parser = argparse.ArgumentParser(description="Recompute a missing distance matrix for KIBA.")
    parser.add_argument("--hash", required=True, help="16‑character sequence hash (e.g., cbbfcc670c8d3cfe)")
    parser.add_argument("--output-dir", default="matrices/amirhallaji_kiba", help="Root directory for matrices")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-length", type=int, default=1000, help="Maximum allowed sequence length (ESMFold limit)")
    args = parser.parse_args()

    target_hash = args.hash
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Locate the sequence
    print(f"Searching for hash {target_hash} in KIBA dataset...")
    seq = find_sequence_for_hash(target_hash, "amirhallaji/kiba")
    if seq is None:
        print(f"ERROR: No sequence found for hash {target_hash}")
        return
    seq_len = len(seq)
    print(f"Found sequence: {seq[:60]}... (length {seq_len})")

    if seq_len > args.max_length:
        print(f"Sequence length {seq_len} exceeds --max-length {args.max_length}. Skipping.")
        print("If you need this matrix, rerun without --max-length or increase the limit.")
        return

    # 2. Load ESMFold model
    print("Loading ESMFold model...")
    model_name = "facebook/esmfold_v1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.clean_up_tokenization_spaces = True
    model = EsmForProteinFolding.from_pretrained(model_name).to(args.device)
    model.eval()

    # 3. Compute Cα distance matrix
    print("Computing Cα distance matrix...")
    inputs = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(args.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    positions = outputs["positions"].cpu().numpy()
    # positions shape: (batch, num_residues, 3, 3) where the third dimension is atom index (Cα = 1)
    ca_positions = positions[-1, 0, :, 1, :]   # shape (L, 3)
    dist_matrix = distance_matrix(ca_positions, ca_positions).astype(np.float32)

    # 4. Save the matrix files (match the naming used in the original precompute script)
    npz_path = output_dir / f"{target_hash}.npz"
    json_path = output_dir / f"{target_hash}.json"

    np.savez_compressed(npz_path, matrix=dist_matrix)
    with open(json_path, "w") as f:
        json.dump(dist_matrix.tolist(), f)

    print(f"Saved matrix to {npz_path}")
    print(f"Saved JSON to {json_path}")

    # 5. Update the protein index (if it exists)
    index_path = output_dir / "protein_index.json"
    if index_path.exists():
        with open(index_path, "r") as f:
            index = json.load(f)
        # If the hash is missing, add an entry
        if target_hash not in index:
            index[target_hash] = {
                "sequence": seq,
                "sequence_hash": target_hash,
                "npz_file": f"{target_hash}.npz",
                "json_file": f"{target_hash}.json",
                "length": seq_len
            }
            with open(index_path, "w") as f:
                json.dump(index, f, indent=2)
            print(f"Added entry to {index_path}")
        else:
            print(f"Entry already exists in index (no changes).")
    else:
        print("Index file not found; skipping update.")

if __name__ == "__main__":
    main()
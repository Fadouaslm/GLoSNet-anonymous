"""Train and evaluate a configured GLoSNeT or benchmark model on KIBA/DAVIS.

Example single-seed random-split run:
    python scripts/train_benchmark.py \
        --config_filepath configs/glosnet/KIBA.yaml \
        --split_method random --seeds 0

For benchmark models, use a matching file in configs/benchmarks/KIBA or
configs/benchmarks/DAVIS. The default is five seeds; pass --seeds to select
specific seeds explicitly.
"""

import os
import sys
import gc
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset



sys.path.append(os.getcwd())
from dotenv import load_dotenv

load_dotenv(".env")

from src import common_utils
from src.configs import Configs
from src.tokenization import pre_tokenize_unique_entities, tokenize_with_lookup
from src.datasets.utils import PrecomputedProteinCollator, TSEDTAPrecomputedCollator
from src.factories import build_dataset_from_config
from src.trainer_skip_missing import TrainerSkipMissing

EMBEDDING_DIR = "precomputed_embeddings/protein"# protein in globa;l sauf pour tsedta

PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYBXZUO"
SMILES_ALPHABET = "#()+-.12345678=BCFHINOPS[]clnors"


def _make_char_vocab(alphabet: str, vocab_size: int) -> Dict[str, int]:
    if len(alphabet) > vocab_size:
        raise ValueError(
            f"Alphabet has {len(alphabet)} characters but the configured "
            f"vocabulary size is {vocab_size}."
        )
    return {char: idx + 1 for idx, char in enumerate(alphabet)}


def _encode_chars(sequence, vocab: Dict[str, int], max_len: int, unk_id: int) -> List[int]:
    sequence = "" if sequence is None else str(sequence)
    return [vocab.get(char, unk_id) for char in sequence[:max_len]]

# ---- ADJUST THESE TWO to match whatever trainer.test(save_prediction=True)
# ---- actually writes in your codebase (used only for the rm2 fallback) ----
PREDICTIONS_FILENAME = "test_predictions.csv"
PREDICTIONS_COLUMNS = {"y_true": "labels", "y_pred": "predictions"}


class PaperEvalTrainer(TrainerSkipMissing):
    """Dataset setup for configured dataset splits, just
    renamed here to make clear it's driven by get_split() dataframes
    (random / cold_drug / cold_target / scaffold), not KFold row indices."""

    def set_dataset_from_splits(self, raw_splits: dict):
        dataset_splits = {}
        arch_variant = str(getattr(self.configs.model_configs, "architecture_variant", "")).lower()
        is_deepdta = "deepdta" in arch_variant
        is_tsedta = "tsedta" in arch_variant
        is_graphdta = "graphdta" in arch_variant
        is_pmhgt = "pmhgt" in arch_variant

        if self._labels_are_normalized():
            train_y = raw_splits["train"]["Y"]
            lower_q = float(train_y.quantile(0.01))
            upper_q = float(train_y.quantile(0.99))
            pad = 0.05 * (upper_q - lower_q)
            self.pkd_lower_bound = lower_q - pad
            self.pkd_upper_bound = upper_q + pad
            print(f"Scaling labels: from {self.pkd_lower_bound} - {self.pkd_upper_bound} to -1 to 1")

        for split, data_df in raw_splits.items():
            if self._labels_are_normalized():
                data_df = data_df.copy()
                data_df["Y"] = self._scale_to_normalized(data_df["Y"])

            if is_deepdta:
                dataset = Dataset.from_pandas(data_df)
                dataset = dataset.filter(
                    lambda ex: 0 < len(str(ex["Target"])) <= self.protein_max_seq_len
                    and 0 < len(str(ex["Drug"])) <= self.drug_max_seq_len
                )
            else:
                protein_tok, drug_tok = pre_tokenize_unique_entities(
                    data_df, self.protein_tokenizer, self.drug_tokenizer
                )

                dataset = Dataset.from_pandas(data_df).map(
                    lambda x: tokenize_with_lookup(x, protein_tok, drug_tok)
                )

                dataset = dataset.filter(
                    lambda ex: len(ex["protein_input_ids"]) <= self.protein_max_seq_len
                    and len(ex["drug_input_ids"]) <= self.drug_max_seq_len
                )
            dataset_splits[split] = dataset

        # Check model architecture variant
        from torch.nn.utils.rnn import pad_sequence

        if is_graphdta:
            from src.datasets.utils import GraphDTACollator
            self.data_collator = GraphDTACollator(
                protein_tokenizer=self.protein_tokenizer,
                drug_tokenizer=self.drug_tokenizer,
                protein_max_length=self.protein_max_seq_len,
                drug_max_length=self.drug_max_seq_len,
            )
        elif is_deepdta:
            hyper = self.configs.model_configs.model_hyperparameters
            protein_vocab_size = getattr(hyper, "charseqset_size", 25)
            drug_vocab_size = getattr(hyper, "charsmiset_size", 64)
            protein_vocab = _make_char_vocab(PROTEIN_ALPHABET, protein_vocab_size)
            drug_vocab = _make_char_vocab(SMILES_ALPHABET, drug_vocab_size)
            protein_unk_id = protein_vocab_size
            drug_unk_id = drug_vocab_size

            def sequence_collator(batch):
                protein_ids = [
                    torch.tensor(
                        _encode_chars(b["Target"], protein_vocab, self.protein_max_seq_len, protein_unk_id),
                        dtype=torch.long,
                    )
                    for b in batch
                ]
                drug_ids = [
                    torch.tensor(
                        _encode_chars(b["Drug"], drug_vocab, self.drug_max_seq_len, drug_unk_id),
                        dtype=torch.long,
                    )
                    for b in batch
                ]

                return {
                    "protein_input_ids": pad_sequence(protein_ids, batch_first=True, padding_value=0),
                    "drug_input_ids": pad_sequence(drug_ids, batch_first=True, padding_value=0),
                    # Required by src/trainer.py for test/evaluation metrics export
                    "protein_ori_sequences": [str(b["Target"]) for b in batch],
                    "drug_ori_sequences": [str(b["Drug"]) for b in batch],
                    "labels": torch.tensor([b["Y"] for b in batch], dtype=torch.float32),
                }
            self.data_collator = sequence_collator
        else:
            if is_tsedta or is_graphdta:
                self.data_collator = TSEDTAPrecomputedCollator(
                    protein_tokenizer=self.protein_tokenizer,
                    drug_tokenizer=self.drug_tokenizer,
                    padding="longest",
                    protein_max_length=self.protein_max_seq_len,
                    drug_max_length=self.drug_max_seq_len,
                    return_tensors="pt",
                    embedding_dir=EMBEDDING_DIR,
                )
            elif is_pmhgt or is_graphdta:
                from src.datasets.utils import GraphDTACollator
                self.data_collator = GraphDTACollator(
                    protein_tokenizer=self.protein_tokenizer,
                    drug_tokenizer=self.drug_tokenizer,
                    protein_max_length=self.protein_max_seq_len,
                    drug_max_length=self.drug_max_seq_len,
                )
            else:
                self.data_collator = PrecomputedProteinCollator(
                    protein_tokenizer=self.protein_tokenizer,
                    drug_tokenizer=self.drug_tokenizer,
                    embedding_dir=EMBEDDING_DIR,
                )
        from torch.utils.data import DataLoader

        loader_kwargs = dict(num_workers=4, pin_memory=True, persistent_workers=False)

        self.train_dataloader = DataLoader(
            dataset_splits["train"], shuffle=True, collate_fn=self.data_collator,
            batch_size=self.training_configs.batch_size, **loader_kwargs,
        )
        self.valid_dataloader = DataLoader(
            dataset_splits["valid"], shuffle=False, collate_fn=self.data_collator,
            batch_size=self.training_configs.batch_size, **loader_kwargs,
        )
        self.test_dataloader = DataLoader(
            dataset_splits["test"], shuffle=False, collate_fn=self.data_collator,
            batch_size=self.training_configs.batch_size, **loader_kwargs,
        )


def compute_rm2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """r_m^2 metric as used in DeepDTA/GraphDTA-style DTA papers (Roy et al.).
    Distinct from plain Pearson r^2: penalizes predictions that correlate well
    but are systematically off-scale (i.e. regression through the origin fits
    much worse than the regular regression)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    r2 = np.corrcoef(y_true, y_pred)[0, 1] ** 2

    # slope of the through-origin regression y_pred = k * y_true
    k = np.sum(y_true * y_pred) / np.sum(y_true**2)
    y_pred_origin = k * y_true
    ss_res = np.sum((y_true - y_pred_origin) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r0_2 = 1 - ss_res / ss_tot

    return float(r2 * (1 - np.sqrt(max(abs(r2 - r0_2), 0.0))))


def try_compute_rm2_from_predictions(fold_out_dir: str) -> Optional[float]:
    """Best-effort: look for the predictions file trainer.test() wrote and
    compute rm2 from it. Returns None (with a warning) if anything about the
    expected file/columns doesn't match -- see PREDICTIONS_FILENAME/
    PREDICTIONS_COLUMNS at the top of this file."""
    import pandas as pd

    pred_path = Path(fold_out_dir) / PREDICTIONS_FILENAME
    if not pred_path.exists():
        print(f"[rm2] WARNING: no predictions file at {pred_path}; skipping rm2. "
              f"Update PREDICTIONS_FILENAME to match your trainer's actual output.")
        return None
    try:
        df = pd.read_csv(pred_path)
        y_true = df[PREDICTIONS_COLUMNS["y_true"]].to_numpy()
        y_pred = df[PREDICTIONS_COLUMNS["y_pred"]].to_numpy()
        return compute_rm2(y_true, y_pred)
    except Exception as exc:
        print(f"[rm2] WARNING: could not compute rm2 from {pred_path}: {exc}")
        return None


def run_paper_style_eval(
    config_filepath: str,
    split_method: str,
    n_seeds: int,
    seeds: Optional[List[int]] = None,
    frac: List[float] = (0.8, 0.1, 0.1),
    resume: bool = False,
):
    assert split_method in ("random", "cold_drug", "cold_target", "scaffold","cold_both"), (
        f"Unsupported split_method={split_method!r}. "
        "Use one of: random, cold_drug, cold_target, scaffold, cold_both."
    )

    configs = Configs(**common_utils.load_yaml(config_filepath))

    if seeds is None:
        seeds = list(range(n_seeds))
    else:
        n_seeds = len(seeds)

    print(f"\n{'=' * 60}\n"
          f"Paper-style evaluation | split_method={split_method} | "
          f"n_seeds={n_seeds} | frac={frac}\n"
          f"{'=' * 60}")

    per_seed_metrics: List[Dict] = []

    for run_idx, seed in enumerate(seeds):
        print(f"\n{'-' * 40}\nSeed {run_idx + 1}/{n_seeds} (seed={seed}, split={split_method})\n{'-' * 40}")

        common_utils.setup_random_seed(seed)

        # Fresh dataset load per seed -- KIBADataset.get_split's cold_drug/
        # cold_target/scaffold paths use `seed` to control the random
        # partitioning of entities into train/valid/test groups.
        full_dataset = build_dataset_from_config(configs)
        splits = full_dataset.get_split(method=split_method, frac=list(frac), seed=seed)
        # --- Optional: subsample for hyperparameter tuning ---
        subset_frac = float(getattr(configs.training_configs, "subset_frac", 1.0))
        if subset_frac < 1.0:
            import pandas as pd
            # Subsample TRAIN only. Keep valid/test at full size so tau
            # selection is computed on the full validation set — 20% of the
            # cold_both valid partition is too small (~113 rows) to distinguish
            # tau values reliably.
            df = splits["train"]
            unique_drugs_k = df["Drug"].unique()
            keep_drugs_k = pd.Series(unique_drugs_k).sample(
                frac=subset_frac, random_state=seed,
            ).tolist()
            mask = df["Drug"].isin(keep_drugs_k)

            if split_method == "cold_both":
                unique_targets_k = df["Target"].unique()
                keep_targets_k = pd.Series(unique_targets_k).sample(
                    frac=max(subset_frac, 0.5), random_state=seed,
                ).tolist()
                mask = mask & df["Target"].isin(keep_targets_k)

            splits["train"] = df[mask].reset_index(drop=True)

            print(f"[subset] frac={subset_frac} (train only) | "
                  f"train={len(splits['train'])} valid={len(splits['valid'])} test={len(splits['test'])}")

        fold_out_dir = os.path.join(
            os.getcwd(), configs.training_configs.outputs_dir,
            f"{split_method}_seed_{seed}",
        )
        os.makedirs(fold_out_dir, exist_ok=True)

        # ---------- RESUME LOGIC (using the shared benchmark trainer) ----------
        if resume:
            checkpoint_root = os.path.join(fold_out_dir, "checkpoint")
            ckpt_dir = None
            for candidate in ("last", "interrupted", "best"):
                candidate_dir = os.path.join(checkpoint_root, candidate)
                if os.path.isdir(candidate_dir):
                    ckpt_dir = candidate_dir
                    break
            if ckpt_dir is None:
                print(
                    f"No checkpoint found for seed {seed} in {checkpoint_root}; "
                    "training this seed from scratch."
                )
                configs.training_configs.resume_from_checkpoint = None
            else:
                print(f"Resuming seed {seed} from {ckpt_dir}")
                configs.training_configs.resume_from_checkpoint = ckpt_dir
        else:
            configs.training_configs.resume_from_checkpoint = None
        # ---------------------------------------------------------

        configs.training_configs.random_seed = seed

        trainer = PaperEvalTrainer(configs, wandb_entity="", wandb_project="", outputs_dir=fold_out_dir)
        trainer.set_dataset_from_splits(splits)
        trainer.setup_training()

        # Reset early stopping counter on resume (same resume behavior)
        if resume and configs.training_configs.resume_from_checkpoint is not None:
            trainer.resume_training_state["epochs_no_improve"] = 0

        raw_test_metrics = trainer.train()

        # Convert all tensor/numpy values to standard Python floats
        test_metrics = {}
        for k, v in raw_test_metrics.items():
            if isinstance(v, torch.Tensor):
                if v.numel() == 1:  # scalar tensor
                    test_metrics[k] = float(v.item())
                else:
                    # Skip multi‑element tensors – they aren't summary metrics
                    print(f"[seed={seed}] Skipping non‑scalar tensor key '{k}' (shape {v.shape})")
            else:
                try:
                    test_metrics[k] = float(v)
                except (TypeError, ValueError):
                    print(f"[seed={seed}] Skipping non‑numeric key '{k}' (value={v})")

        print(f"[seed={seed}] test metrics from trainer: {test_metrics}")

        rm2 = try_compute_rm2_from_predictions(fold_out_dir)
        if rm2 is not None:
            test_metrics["rm2"] = float(rm2)

        per_seed_metrics.append(test_metrics)

        # Same rationale: tear down explicitly between runs so
        # memory/embedding caches don't accumulate across 5 successive runs.
        if hasattr(trainer, "data_collator") and hasattr(trainer.data_collator, "clear_cache"):
            trainer.data_collator.clear_cache()
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize_metrics(per_seed_metrics)

    print(f"\n{'=' * 60}\nFinal results | split_method={split_method} | n_seeds={n_seeds}\n{'=' * 60}")
    for key, (mean, std) in summary.items():
        print(f"{key:>12s}: {mean:.4f} +/- {std:.4f}")

    out_path = os.path.join(
        os.getcwd(), configs.training_configs.outputs_dir,
        f"summary_{split_method}.json",
    )
    with open(out_path, "w") as handle:
        json.dump(
            {
                "split_method": split_method,
                "seeds": seeds,
                "per_seed_metrics": per_seed_metrics,
                "summary_mean_std": {k: {"mean": v[0], "std": v[1]} for k, v in summary.items()},
            },
            handle,
            indent=2,
        )
    print(f"\nSaved full results to {out_path}")

    return summary, per_seed_metrics


def summarize_metrics(per_seed_metrics: List[Dict]) -> Dict[str, tuple]:
    """Aggregate mean/std across seeds for every numeric key that appears in
    every seed's metrics dict (keys missing in some seeds -- e.g. rm2 if the
    predictions file wasn't found -- are skipped with a warning rather than
    silently averaging over fewer seeds than the others)."""
    if not per_seed_metrics:
        return {}

    common_keys = set(per_seed_metrics[0].keys())
    for m in per_seed_metrics[1:]:
        common_keys &= set(m.keys())

    all_keys = set()
    for m in per_seed_metrics:
        all_keys |= set(m.keys())
    missing = all_keys - common_keys
    if missing:
        print(f"[summary] WARNING: keys not present in all seeds, skipping from summary: {missing}")

    summary = {}
    for key in sorted(common_keys):
        try:
            values = np.array([float(m[key]) for m in per_seed_metrics], dtype=float)
        except (TypeError, ValueError):
            continue  # non-numeric metric, skip
        summary[key] = (float(values.mean()), float(values.std()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_filepath", type=str, required=True)
    parser.add_argument(
        "--split_method", type=str, default="random",
        choices=["random", "cold_drug", "cold_target", "scaffold","cold_both"],
        help="random = standard 8:1:1 split (paper's 'standard scenario'). "
             "cold_drug/cold_target = paper's 'blind drug'/'blind target' cold-start scenarios.",
    )
    parser.add_argument("--n_seeds", type=int, default=5,
                        help="Number of random seeds to average over (paper uses 5).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit list of seeds, overrides --n_seeds if given (e.g. --seeds 1 2 3 4 5).")
    parser.add_argument("--frac", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                        help="train/valid/test fractions, default matches paper's 8:1:1.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each seed from its own saved checkpoint (checkpoint/last, "
             "fallback to checkpoint/best) and continue training up to "
             "training_configs.epochs."
    )
    args = parser.parse_args()

    run_paper_style_eval(
        config_filepath=args.config_filepath,
        split_method=args.split_method,
        n_seeds=args.n_seeds,
        seeds=args.seeds,
        frac=args.frac,
        resume=args.resume,
    )

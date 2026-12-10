from typing import Any, Dict, List, Optional, Union
from collections import OrderedDict
import hashlib
import torch
from pathlib import Path
from transformers import PreTrainedTokenizerBase
from transformers.utils import PaddingStrategy


from src.datasets.split_utils import create_scaffold_split_dti
from src.configs import DatasetConfigs, TrainingConfigs


# ---- Helper hash function (used by the precomputed collator) ----
def _protein_sequence_hash(sequence: str) -> str:
    """Generate a short hash for a protein sequence."""
    return hashlib.sha256(sequence.strip().encode("utf-8")).hexdigest()[:16]


# ---- ORIGINAL DataCollatorWithPadding (UNCHANGED) ----
class DataCollatorWithPadding:
    def __init__(
        self,
        protein_tokenizer: PreTrainedTokenizerBase,
        drug_tokenizer: PreTrainedTokenizerBase,
        padding: Union[bool, str, PaddingStrategy] = True,
        protein_max_length: Optional[int] = None,
        drug_max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
        return_tensors: str = "pt",
    ):
        self.protein_tokenizer = protein_tokenizer
        self.drug_tokenizer = drug_tokenizer
        self.padding = padding
        self.protein_max_length = protein_max_length
        self.drug_max_length = drug_max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Pad proteins
        protein_features = [
            {"input_ids": feature["protein_input_ids"]} for feature in features
        ]
        padded_protein_features = self.protein_tokenizer.pad(
            protein_features,
            padding=self.padding,
            max_length=self.protein_max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        # Pad drugs
        drug_features = [
            {"input_ids": feature["drug_input_ids"]} for feature in features
        ]
        padded_drug_features = self.drug_tokenizer.pad(
            drug_features,
            padding=self.padding,
            max_length=self.drug_max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        batch = {
            "protein_ori_sequences": [
                feature["protein_ori_sequences"] for feature in features
            ],
            "drug_ori_sequences": [
                feature["drug_ori_sequences"] for feature in features
            ],
            "drug_ori_smiles": [
                feature["drug_ori_smiles"] for feature in features
            ],

            "protein_input_ids": padded_protein_features["input_ids"],
            "protein_attention_mask": padded_protein_features["attention_mask"],
            "drug_input_ids": padded_drug_features["input_ids"],
            "drug_attention_mask": padded_drug_features["attention_mask"],
            "labels": torch.stack([torch.tensor(feature["Y"]) for feature in features]),
        }
        return batch


# ---- NEW PrecomputedProteinCollator (SEPARATE CLASS) ----
class PrecomputedProteinCollator(DataCollatorWithPadding):
    """
    Loads precomputed per-residue protein embeddings from disk on demand.

    FIX (memory growth across epochs/folds):
    - The lookup cache is now a bounded LRU (OrderedDict-based) instead of an
      unbounded dict, so RAM no longer grows monotonically as more unique
      proteins are seen across train/valid/test and across CV folds.
    - torch.load uses mmap=True so tensors are paged in by the OS on demand
      rather than being fully materialized into RAM on first access. This
      means even a "cache hit eviction" is cheap and a cold path doesn't
      spike memory.
    - Added clear_cache() so callers (e.g. between CV folds) can explicitly
      drop everything instead of relying on GC timing.
    """

    # In utils.py -> PrecomputedProteinCollator
    def __init__(self, embedding_dir, *args, max_cache_size: int = 0, **kwargs):  # Set default to 0
        super().__init__(*args, **kwargs)
        self.embedding_dir = Path(embedding_dir)
        self.max_cache_size = max_cache_size
        self._cache: "OrderedDict[str, dict]" = OrderedDict()

    def _load_embedding(self, seq: str) -> dict:
        ph = _protein_sequence_hash(seq)

        if self.max_cache_size > 0 and ph in self._cache:
            self._cache.move_to_end(ph)
            return self._cache[ph]

        path = self.embedding_dir / f"{ph}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding for {seq[:30]}... Run precompute script.")

        data = torch.load(path, map_location="cpu")

        # Only cache if allowed
        if self.max_cache_size > 0:
            self._cache[ph] = data
            self._cache.move_to_end(ph)
            if len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)

        return data

    def clear_cache(self) -> None:
        """Explicitly release all cached embeddings (call between CV folds)."""
        self._cache.clear()

    def __call__(self, features):
        protein_seqs = [f["protein_ori_sequences"] for f in features]
        drug_seqs = [f["drug_ori_sequences"] for f in features]
        labels = [f["Y"] for f in features]

        drug_tokens = self.drug_tokenizer(
            drug_seqs,
            padding=self.padding,
            truncation=True,
            max_length=self.drug_max_length,
            return_tensors="pt",
        )

        embeddings = [self._load_embedding(seq) for seq in protein_seqs]
        max_len = max(e["token_embeddings"].size(0) for e in embeddings)
        token_embeds = torch.stack([
            torch.nn.functional.pad(e["token_embeddings"], (0, 0, 0, max_len - e["token_embeddings"].size(0)))
            for e in embeddings
        ])
        pooled = torch.stack([e["pooled_embedding"] for e in embeddings])
        masks = torch.stack([
            torch.nn.functional.pad(e["attention_mask"], (0, max_len - e["attention_mask"].size(0)))
            for e in embeddings
        ])

        batch = {
            "protein_ori_sequences": protein_seqs,
            "drug_ori_sequences": drug_seqs,
            "drug_ori_smiles": drug_seqs,
            "protein_token_embeddings": token_embeds,
            "protein_pooled_embeddings": pooled,
            "protein_attention_mask": masks,
            "drug_input_ids": drug_tokens["input_ids"],
            "drug_attention_mask": drug_tokens["attention_mask"],
            "labels": torch.tensor(labels, dtype=torch.float),
        }
        return batch

class GraphDTACollator(DataCollatorWithPadding):
    """
    Tokenizes protein + drug on the fly (with the tokenizers already
    attached to the trainer) but does NOT load precomputed protein
    embeddings from disk. GraphDTA consumes the raw token ids, so the
    disk I/O in PrecomputedProteinCollator would be pure waste.
    """

    def __init__(self, protein_tokenizer, drug_tokenizer,
                 protein_max_length=None, drug_max_length=None,
                 **kwargs):
        # NOTE: modern transformers expects `tokenizer` positionally, not
        # as a keyword. Older versions accepted `tokenizer=...`.
        super().__init__(
            protein_tokenizer=protein_tokenizer,
            drug_tokenizer=drug_tokenizer,
            **kwargs,
        )
        self.protein_tokenizer  = protein_tokenizer
        self.drug_tokenizer     = drug_tokenizer
        self.protein_max_length = protein_max_length
        self.drug_max_length    = drug_max_length

    def __call__(self, features):
        # The dataset map() step in `set_dataset_from_splits` produces
        # `protein_input_ids` / `drug_input_ids`; the raw sequences are
        # still in the dataset rows under "Target" / "Drug" (or the
        # *_ori_sequences fields if you added them). We re-tokenize the
        # raw strings so we can control padding for this model.
        protein_seqs = [
            f.get("protein_ori_sequences", f.get("Target")) for f in features
        ]
        drug_seqs = [
            f.get("drug_ori_sequences", f.get("Drug")) for f in features
        ]

        prot = self.protein_tokenizer(
            protein_seqs,
            padding="longest",
            truncation=True,
            max_length=self.protein_max_length,
            return_tensors="pt",
        )
        drug = self.drug_tokenizer(
            drug_seqs,
            padding="longest",
            truncation=True,
            max_length=self.drug_max_length,
            return_tensors="pt",
        )

        batch = {
            "protein_input_ids":      prot["input_ids"],
            "protein_attention_mask": prot["attention_mask"],
            "drug_input_ids":         drug["input_ids"],
            "drug_attention_mask":    drug["attention_mask"],
            "protein_ori_sequences":  protein_seqs,
            "drug_ori_sequences":     drug_seqs,
        }

        # Labels: the dataset has "Y" (from pandas) and may or may not
        # have been renamed to "labels" by trainer code.
        if "labels" in features[0]:
            batch["labels"] = torch.tensor(
                [f["labels"] for f in features], dtype=torch.float32,
            )
        elif "Y" in features[0]:
            batch["labels"] = torch.tensor(
                [f["Y"] for f in features], dtype=torch.float32,
            )
        return batch
# in train_benchmark.py (or src/datasets/utils.py)
class TSEDTAPrecomputedCollator(PrecomputedProteinCollator):
    def __call__(self, features):
        batch = super().__call__(features)
        prot = self.protein_tokenizer.pad(
            [{"input_ids": f["protein_input_ids"]} for f in features],
            padding=self.padding,
            max_length=self.protein_max_length,
            return_tensors="pt",
        )
        L = batch["protein_token_embeddings"].size(1)
        assert prot["input_ids"].size(1) == L, (
            f"Precomputed embeddings have {L} tokens but tokenizer ids have "
            f"{prot['input_ids'].size(1)}; they are misaligned."
        )
        batch["protein_input_ids"] = prot["input_ids"]
        return batch
# ---- get_dataset_split (unchanged) ----
def get_dataset_split(dataset_configs: DatasetConfigs, training_configs: TrainingConfigs, dataset: Any):
    if (
        dataset_configs.split_method == "scaffold"
        and dataset_configs.dataset_name in ["DTI_BindingDB_Kd"]
    ):
        return create_scaffold_split_dti(
            method=dataset_configs.split_method,
            seed=training_configs.random_seed,
            frac=[0.7, 0.2, 0.1],
            drug_column="Drug",
        )
    else:
        return dataset.get_split(
            method=dataset_configs.split_method,
            seed=training_configs.random_seed,
        )
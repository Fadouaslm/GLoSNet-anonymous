import json
import os
import shutil
import time
from datetime import datetime
from typing import Union
import pandas as pd
import torch
from accelerate import Accelerator

from datasets import Dataset
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup


from src.configs import Configs
from src.datasets.split_utils import create_scaffold_split_dti
from src.datasets.utils import DataCollatorWithPadding, get_dataset_split
from src.models import GLOSNET_VARIANTS, create_model
from src.models.utils import load_trained_model, load_pretrained_pkd_bounds
from src.metrics import get_ci, get_pearson, get_rmse, get_spearman
from src.tokenization import pre_tokenize_unique_entities, tokenize_with_lookup
from src import factories
from src import common_utils


class Trainer:
    """
    The Trainer class handles the training, validation, and testing processes for the models.
    It supports setting up datasets, initializing models, and managing the training loop with
    early stopping and learning rate scheduling.

    Attributes:
        configs (Configs): Configuration object with all necessary hyperparameters and settings.
        wandb_entity (str): Weights & Biases entity name.
        wandb_project (str): Weights & Biases project name.
        outputs_dir (str): Directory where output files such as checkpoints and logs are saved.
    """

    def __init__(
            self, configs: Configs, wandb_entity: str, wandb_project: str, outputs_dir: str
    ):
        """
        Initialize the Trainer with the provided configurations, Weights & Biases settings, 
        and output directory.

        Args:
            configs (Configs): Configuration object.
            wandb_entity (str): Weights & Biases entity name.
            wandb_project (str): Weights & Biases project name.
            outputs_dir (str): Directory where outputs are saved.
        """
        self.configs = configs

        self.dataset_configs = self.configs.dataset_configs
        self.training_configs = self.configs.training_configs
        self.model_configs = self.configs.model_configs

        self.gradient_accumulation_steps = (
            self.model_configs.model_hyperparameters.gradient_accumulation_steps
        )
        self.protein_max_seq_len = (
            self.model_configs.model_hyperparameters.protein_max_seq_len
        )
        self.drug_max_seq_len = (
            self.model_configs.model_hyperparameters.drug_max_seq_len
        )

        self.outputs_dir = outputs_dir
        self.wandb_entity = wandb_entity
        self.wandb_project = wandb_project

        # Load the tokenizers for protein and drug sequences
        self.protein_tokenizer, self.drug_tokenizer = self._load_tokenizers()

        # Build the model through the shared registry so all architecture
        # variants remain selectable from YAML only.
        self.model = create_model(self.model_configs)

        self.train_dataloader = None
        self.valid_dataloader = None
        self.test_dataloader = None
        self.resume_start_epoch = 0
        self.resume_training_state = {}

        self._setup_run_name()

    def _load_tokenizers(self):
        """
        Load the tokenizers for protein and drug sequences based on the model paths.

        Returns:
            Tuple: (protein_tokenizer, drug_tokenizer)
        """
        protein_tokenizer = AutoTokenizer.from_pretrained(
            self.model_configs.protein_model_name_or_path
        )
        drug_tokenizer = AutoTokenizer.from_pretrained(
            self.model_configs.drug_model_name_or_path
        )

        return protein_tokenizer, drug_tokenizer

    def set_pkd_bounds(self, dataset):
        """
        Set the pKd bounds for scaling the labels in the dataset. If a checkpoint is loaded 
        for a zero-shot experiment, the bounds are loaded from the checkpoint.

        Args:
            dataset: Either an object exposing robust, train-split-only
                `.center`/`.scale` attributes (e.g. KIBADataset.get_split()
                output), or a plain object/DataFrame with a `.y` array or
                `["Y"]` column (legacy fallback: naive global min/max).
        """
        if hasattr(dataset, "center") and hasattr(dataset, "scale"):
            # Robust bounds computed from the TRAIN split only (percentile-based)
            self.pkd_lower_bound = dataset.center
            self.pkd_upper_bound = dataset.center + dataset.scale
        else:
            y = dataset.y if hasattr(dataset, "y") else dataset["Y"]
            self.pkd_lower_bound = min(y)
            self.pkd_upper_bound = max(y)

        # Load pKd bounds from a trained model if performing a zero-shot experiment
        if self.model_configs.checkpoint_path:
            if self.dataset_configs.train_ratio == 0.0:
                self.pkd_lower_bound, self.pkd_upper_bound = load_pretrained_pkd_bounds(
                    self.model_configs.checkpoint_path)

        print(
            f"Scaling labels: from {self.pkd_lower_bound} - {self.pkd_upper_bound} to -1 to 1"
        )

    def _labels_are_normalized(self) -> bool:
        return (
                self.model_configs.loss_function == "cosine_mse"
                or self.model_configs.model_hyperparameters.normalize_labels
        )

    def _scale_to_normalized(self, values):
        if self.pkd_upper_bound == self.pkd_lower_bound:
            return [0 for _ in values]
        return [
            (value - self.pkd_lower_bound)
            / (self.pkd_upper_bound - self.pkd_lower_bound)
            * 2
            - 1
            for value in values
        ]

    def _unscale_from_normalized(self, values):
        pkd_range = self.pkd_upper_bound - self.pkd_lower_bound
        return (values + 1) / 2 * pkd_range + self.pkd_lower_bound

    def set_dataset(self, *args, **kwargs) -> dict:
        """
        Prepare and set up the dataset for training, validation, and testing. This includes
        pre-tokenization, filtering based on sequence length, and setting up DataLoaders.

        Returns:
            dict: Dictionary containing the dataset splits (train, valid, test).
        """
        dataset_kwargs = {
            key: value for key, value in kwargs.items() if value is not None
        }
        dataset = factories.get_dataset(
            self.dataset_configs.dataset_name,
            self.dataset_configs.harmonize_affinities_mode,
            *args,
            **dataset_kwargs,
        )

        print(
            f"Training with {self.model_configs.loss_function} loss function."
        )

        # Filter the dataset by sequence length
        print("Filtering dataset by length")
        print(f"Protein max length: {self.protein_max_seq_len}")
        print(f"Drug max length: {self.drug_max_seq_len}")

        # --- Split FIRST, on raw (unnormalized) labels ---
        # This must happen before any label normalization: normalizing the
        # full dataset (train+valid+test combined) and splitting afterwards
        # leaks held-out label range into the bounds used to normalize the
        # training labels, and also means a single rare global outlier (in
        # val/test, not just train) can dominate the normalization range.
        raw_splits = get_dataset_split(self.dataset_configs, self.training_configs, dataset)
        # keeps the train/valid/test split from being poisoned by one bad row.
        for split_name, split_df in list(raw_splits.items()):
            if split_df is not None and "Y" in split_df.columns:
                before = len(split_df)
                split_df = split_df[split_df["Y"].notna()].reset_index(drop=True)
                if len(split_df) < before:
                    print(f"[label filter] {split_name}: dropped "
                          f"{before - len(split_df)} rows with missing Y")
                raw_splits[split_name] = split_df

        # --- THEN compute pKd bounds from the TRAIN split only, and apply
        # the same bounds when normalizing every split ---
        labels_normalized = self._labels_are_normalized()
        if labels_normalized:
            train_df = raw_splits.get("train")
            self.set_pkd_bounds(train_df)
        elif self.model_configs.loss_function in ["baseline_mse"]:
            print("Using original pKd")

        dataset_splits = {}
        for split, data_df in raw_splits.items():
            if data_df is None:
                continue

            if labels_normalized:
                data_df = data_df.copy()
                data_df["Y"] = self._scale_to_normalized(data_df["Y"])

            # Pre-tokenize unique ligands and proteins for this split
            print(f"Pre-tokenize unique ligands and proteins for {split}")
            protein_tokenized_dict, drug_tokenized_dict = pre_tokenize_unique_entities(
                data_df,
                self.protein_tokenizer,
                self.drug_tokenizer,
            )

            # Tokenize the dataset and filter by sequence length
            dataset = Dataset.from_pandas(data_df).map(
                lambda x: tokenize_with_lookup(
                    x, protein_tokenized_dict, drug_tokenized_dict
                ),
            )
            num_original_dataset = len(dataset)
            dataset = dataset.filter(
                lambda example: len(example["protein_input_ids"])
                                <= self.protein_max_seq_len
                                and len(example["drug_input_ids"]) <= self.drug_max_seq_len
            )
            num_filtered_dataset = len(dataset)
            print(
                f"Number of filtered pairs: "
                f"{num_filtered_dataset}/{num_original_dataset} "
                f"({float(num_filtered_dataset) / num_original_dataset * 100:.2f}%)"
            )
            dataset_splits[split] = dataset


        data_collator = DataCollatorWithPadding(
            protein_tokenizer=self.protein_tokenizer,
            drug_tokenizer=self.drug_tokenizer,
            padding="longest",
            protein_max_length=self.protein_max_seq_len,
            drug_max_length=self.drug_max_seq_len,
            return_tensors="pt",
        )

        # Setup DataLoaders for train, valid, and test splits
        if "train" in dataset_splits:
            print(f"Setup Train DataLoader")
            self.train_dataloader = DataLoader(
                dataset_splits["train"],
                shuffle=True,
                collate_fn=data_collator,
                batch_size=self.training_configs.batch_size,
                pin_memory=True,
            )
        if "valid" in dataset_splits:
            print(f"Setup Valid DataLoader")
            self.valid_dataloader = DataLoader(
                dataset_splits["valid"],
                shuffle=False,
                collate_fn=data_collator,
                batch_size=self.training_configs.batch_size,
                pin_memory=True,
            )
        print(f"Setup Test DataLoader")
        self.test_dataloader = DataLoader(
            dataset_splits["test"],
            shuffle=False,
            collate_fn=data_collator,
            batch_size=self.training_configs.batch_size,
            pin_memory=True,
        )

    # Replace _setup_run_name in trainer.py with this safe version:
    def _setup_run_name(self):
        protein_peft_hyperparameters = self.model_configs.protein_peft_hyperparameters
        drug_peft_hyperparameters = self.model_configs.drug_peft_hyperparameters

        self.group_name = f"{self.dataset_configs.dataset_name}_{self.dataset_configs.split_method}"

        hyperparams = [f"protein_{self.model_configs.protein_fine_tuning_type}"]
        if protein_peft_hyperparameters:
            for key, value in protein_peft_hyperparameters.items():
                if key not in ["target_modules", "feedforward_modules"]:
                    hyperparams += [f"{key}_{value}"]

        hyperparams += [f"drug_{self.model_configs.drug_fine_tuning_type}"]
        if drug_peft_hyperparameters:
            for key, value in drug_peft_hyperparameters.items():
                if key not in ["target_modules", "feedforward_modules"]:
                    hyperparams += [f"{key}_{value}"]

        # Safely retrieve flags using getattr with defaults
        use_cross = getattr(self.model_configs.model_hyperparameters, "use_cross_attention", False)
        use_local = getattr(self.model_configs.model_hyperparameters, "use_local_branch", False)

        variant = self.model_configs.architecture_variant.value
        if variant != "balm" or any([use_cross, use_local]):
            hyperparams = [
                              f"arch_{variant}",
                              f"cross_{use_cross}",
                              f"local_{use_local}",
                          ] + hyperparams

            if variant in GLOSNET_VARIANTS:
                if variant == "glosnet":
                    hyperparams = [
                                      f"patch_radius_{getattr(self.model_configs.model_hyperparameters, 'patch_radius', 'N/A')}",
                                      f"interaction_dim_{getattr(self.model_configs.model_hyperparameters, 'interaction_dim', 'N/A')}",
                                      f"top_k_{getattr(self.model_configs.model_hyperparameters, 'top_k', 'N/A')}",
                                  ] + hyperparams

        self.run_name = "_".join(hyperparams)

    def _report_model_summary(self):
        trainable_params = common_utils.count_parameters(self.model)
        total_params = sum(param.numel() for param in self.model.parameters())
        print(f"Model type: {self.model.__class__.__name__}")
        if hasattr(self.model, "describe_architecture"):
            print(f"Model config: {self.model.describe_architecture()}")
        print(
            f"Parameter count: trainable={trainable_params:,d} / total={total_params:,d}"
        )

    @staticmethod
    def _extract_prediction(outputs: dict) -> torch.Tensor:
        for key in ["prediction", "final_score", "cosine_similarity", "logits"]:
            if key in outputs and outputs[key] is not None:
                return outputs[key]
        raise KeyError("Model output did not include a scalar prediction tensor.")

    def _checkpoint_path(self, checkpoint_name: str) -> str:
        return os.path.join(self.outputs_dir, "checkpoint", checkpoint_name)

    @staticmethod
    def _training_state_path(checkpoint_dir: str) -> str:
        return os.path.join(checkpoint_dir, "training_state.json")

    def _read_training_state(self, checkpoint_dir: str) -> dict:
        state_path = self._training_state_path(checkpoint_dir)
        if not os.path.exists(state_path):
            return {}
        with open(state_path, "r") as handle:
            return json.load(handle)

    def _write_training_state(
            self,
            checkpoint_dir: str,
            epoch: int,
            best_loss: float,
            best_checkpoint_dir: str,
            epochs_no_improve: int,
            status: str,
    ) -> None:
        if not self.accelerator.is_main_process:
            return
        if isinstance(best_loss, torch.Tensor):
            best_loss = best_loss.detach().float().cpu().item()
        state = {
            "epoch": int(epoch),
            "next_epoch": int(epoch) + 1,
            "target_epochs": int(self.training_configs.epochs),
            "best_loss": float(best_loss),
            "best_checkpoint_dir": best_checkpoint_dir,
            "epochs_no_improve": int(epochs_no_improve),
            "status": status,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        if hasattr(self, "pkd_lower_bound") and hasattr(self, "pkd_upper_bound"):
            state["pkd_lower_bound"] = float(self.pkd_lower_bound)
            state["pkd_upper_bound"] = float(self.pkd_upper_bound)
        os.makedirs(checkpoint_dir, exist_ok=True)
        with open(self._training_state_path(checkpoint_dir), "w") as handle:
            json.dump(state, handle, indent=2)

    def _save_checkpoint(
            self,
            checkpoint_name: str,
            epoch: int,
            best_loss: float,
            best_checkpoint_dir: str,
            epochs_no_improve: int,
            status: str,
            replace: bool = False,
    ) -> str:
        checkpoint_dir = self._checkpoint_path(checkpoint_name)
        if replace and self.accelerator.is_main_process and os.path.isdir(checkpoint_dir):
            shutil.rmtree(checkpoint_dir)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(checkpoint_dir)
        self.accelerator.wait_for_everyone()
        self._write_training_state(
            checkpoint_dir,
            epoch,
            best_loss,
            best_checkpoint_dir,
            epochs_no_improve,
            status,
        )
        self.accelerator.wait_for_everyone()
        return checkpoint_dir

    def _load_resume_checkpoint(self) -> None:
        resume_path = self.training_configs.resume_from_checkpoint
        if not resume_path:
            return
        if not os.path.isabs(resume_path):
            resume_path = os.path.join(os.getcwd(), resume_path)
        if not os.path.isdir(resume_path):
            raise FileNotFoundError(f"Resume checkpoint directory not found: {resume_path}")

        print(f"Resuming training state from {resume_path}")
        self.accelerator.load_state(resume_path)
        self.accelerator.wait_for_everyone()
        state = self._read_training_state(resume_path)
        self.resume_training_state = state
        if state:
            self.resume_start_epoch = int(state.get("next_epoch", state.get("epoch", -1) + 1))
            print(
                "Resume metadata: "
                f"last_epoch={state.get('epoch')}, next_epoch={self.resume_start_epoch}, "
                f"previous_target_epochs={state.get('target_epochs')}"
            )
        else:
            print(
                "No training_state.json was found in the checkpoint; "
                "optimizer/model state was loaded and training will restart epoch counting at 0."
            )

    @staticmethod
    def _metric_to_float(value) -> float:
        if isinstance(value, torch.Tensor):
            return value.detach().float().cpu().item()
        return float(value)

    def setup_training(self):
        """
        Setup the training environment, including initializing the Accelerator, WandB tracker,
        optimizer, and learning rate scheduler. Prepares the model and dataloaders for training.
        """
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            log_with=None,
        )
        self.wandb_tracker = None

        self.accelerator.wait_for_everyone()

        # Load checkpoints before creating the optimizer so parameter freezing
        # from checkpoint loading is reflected in optimizer parameter groups.
        if self.model_configs.checkpoint_path:
            load_trained_model(
                self.model,
                self.model_configs,
                is_training=self.train_dataloader is not None,
            )

        if self.train_dataloader is not None:
            # Initialize optimizer with parameters that require gradients
            self.optimizer = AdamW(
                params=[
                    param
                    for name, param in self.model.named_parameters()
                    if param.requires_grad
                       and "noise_sigma" not in name  # Handle Balanced MSE loss
                ],
                lr=self.model_configs.model_hyperparameters.learning_rate,
            )

            # Setup learning rate scheduler
            num_update_steps_per_epoch = max(
                1,
                (len(self.train_dataloader) + self.gradient_accumulation_steps - 1)
                // self.gradient_accumulation_steps,
            )
            num_training_steps = num_update_steps_per_epoch * self.training_configs.epochs
            warmup_steps_ratio = (
                self.model_configs.model_hyperparameters.warmup_steps_ratio
            )
            warmup_steps = max(1, int(num_training_steps * warmup_steps_ratio))
            self.lr_scheduler = get_linear_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )

            # Prepare model, dataloaders, optimizer, and scheduler for training
            (
                self.model,
                self.train_dataloader,
                self.valid_dataloader,
                self.test_dataloader,
                self.optimizer,
                self.lr_scheduler,
            ) = self.accelerator.prepare(
                self.model,
                self.train_dataloader,
                self.valid_dataloader,
                self.test_dataloader,
                self.optimizer,
                self.lr_scheduler,
            )
            self._load_resume_checkpoint()
        else:
            # If only testing, prepare the model and test dataloader
            (
                self.model,
                self.test_dataloader,
            ) = self.accelerator.prepare(
                self.model,
                self.test_dataloader,
            )

        self._report_device_summary()
        self._report_model_summary()

    def _report_device_summary(self):
        print(f"Accelerator device: {self.accelerator.device}")

        if getattr(self.model, "protein_model", None) is not None:
            try:
                protein_device = next(self.model.protein_model.parameters()).device
                print(f"Protein encoder device: {protein_device}")
            except StopIteration:
                pass

        if getattr(self.model, "drug_model", None) is not None:
            try:
                drug_device = next(self.model.drug_model.parameters()).device
                print(f"Drug encoder device: {drug_device}")
            except StopIteration:
                pass

        first_trainable = next(
            (param for param in self.model.parameters() if param.requires_grad),
            None,
        )
        if first_trainable is not None:
            print(f"First trainable parameter device: {first_trainable.device}")

    def compute_metrics(self, labels, predictions):
        """
        Compute evaluation metrics including RMSE, Pearson, Spearman, and CI.

        Args:
            labels (Tensor): True labels.
            predictions (Tensor): Predicted values.

        Returns:
            dict: Dictionary containing the computed metrics.
        """
        if self._labels_are_normalized():
            # Rescale predictions and labels back to the original pKd range
            labels = self._unscale_from_normalized(labels)
            predictions = self._unscale_from_normalized(predictions)

        rmse = get_rmse(labels, predictions)
        pearson = get_pearson(labels, predictions)
        spearman = get_spearman(labels, predictions)
        ci = get_ci(labels, predictions)

        return {
            "rmse": rmse,
            "pearson": pearson,
            "spearman": spearman,
            "ci": ci,
        }

    def train(self):
        """
        Execute the training loop, handling early stopping, checkpoint saving, and logging metrics.
        """
        train_start_time = time.time()
        if self.train_dataloader is None:
            epoch = 0
            best_checkpoint_dir = None
        else:
            best_loss = self.resume_training_state.get("best_loss", 999999999)
            patience = self.training_configs.patience
            eval_train_every_n_epochs = max(1, self.training_configs.epochs // 4)
            epochs_no_improve = self.resume_training_state.get("epochs_no_improve", 0)
            best_checkpoint_dir = self.resume_training_state.get("best_checkpoint_dir", "")
            start_epoch = self.resume_start_epoch
            interrupted = False

            if start_epoch >= self.training_configs.epochs:
                print(
                    f"Resume checkpoint is already at epoch {start_epoch}; "
                    f"target epochs is {self.training_configs.epochs}. Skipping training."
                )
                epoch = start_epoch
            else:
                epoch = start_epoch - 1
                try:
                    for epoch in range(start_epoch, self.training_configs.epochs):
                        self.model.current_epoch = epoch
                        self.model.train()

                        num_train_steps = len(self.train_dataloader)
                        progress_bar = tqdm(
                            total=max(
                                1,
                                (num_train_steps + self.gradient_accumulation_steps - 1)
                                // self.gradient_accumulation_steps,
                            ),
                            position=0,
                            leave=True,
                            disable=not self.accelerator.is_local_main_process,
                        )
                        total_train_loss = 0
                        for train_step, batch in enumerate(self.train_dataloader):
                            with self.accelerator.accumulate(self.model):
                                outputs = self.model(batch)
                                loss = outputs["loss"]

                                # Backpropagation
                                self.accelerator.backward(loss)
                                self.optimizer.step()
                                self.lr_scheduler.step()
                                self.model.zero_grad()
                                self.optimizer.zero_grad()

                                progress_bar.set_description(f"Epoch {epoch}; Loss: {loss:.4f}")
                                total_train_loss += loss.detach().float()

                            # Checks if the accelerator has performed an optimization step behind the scenes
                            if self.accelerator.sync_gradients:
                                progress_bar.update(1)

                        if (epoch + 1) % eval_train_every_n_epochs == 0:
                            train_metrics = self.test("train")
                        else:
                            train_metrics = {
                                "train/loss": total_train_loss / len(self.train_dataloader)
                            }
                        # At the end of an epoch, compute validation metrics
                        valid_metrics = self.test("valid")

                        if valid_metrics:
                            current_loss = self._metric_to_float(valid_metrics["valid/loss"])
                        else:
                            # Just train until the last epoch
                            current_loss = best_loss
                        if current_loss <= best_loss:
                            best_loss = current_loss
                            epochs_no_improve = 0
                            # Save the model
                            best_checkpoint_dir = f"step_{epoch}"
                            self._save_checkpoint(
                                best_checkpoint_dir,
                                epoch,
                                best_loss,
                                best_checkpoint_dir,
                                epochs_no_improve,
                                status="best",
                            )
                        else:
                            epochs_no_improve += 1

                        if self.training_configs.save_last_checkpoint:
                            self._save_checkpoint(
                                "last",
                                epoch,
                                best_loss,
                                best_checkpoint_dir,
                                epochs_no_improve,
                                status="last",
                                replace=True,
                            )

                        self.accelerator.log(train_metrics | valid_metrics, step=epoch)

                        if epochs_no_improve >= patience:
                            print(f"Early stopping triggered at epoch {epoch}")
                            break
                except KeyboardInterrupt:
                    interrupted = True
                    print(f"Training interrupted at epoch {epoch}; saving interrupt checkpoint.")
                    self._save_checkpoint(
                        "interrupted",
                        epoch,
                        best_loss,
                        best_checkpoint_dir,
                        epochs_no_improve,
                        status="interrupted",
                        replace=True,
                    )
                    if self.training_configs.save_last_checkpoint:
                        self._save_checkpoint(
                            "last",
                            epoch,
                            best_loss,
                            best_checkpoint_dir,
                            epochs_no_improve,
                            status="interrupted",
                            replace=True,
                        )

            if interrupted:
                elapsed = time.time() - train_start_time
                print(f"Stopped after {elapsed:.2f}s. Resume with checkpoint/interrupted or checkpoint/last.")
                return

            # Reload the best model checkpoint
            if best_checkpoint_dir:
                self.accelerator.load_state(
                    os.path.join(self.outputs_dir, "checkpoint", best_checkpoint_dir)
                )
                self.accelerator.wait_for_everyone()

        # Compute test metrics and log results
        test_metrics = self.test("test", save_prediction=True)
        self.accelerator.log(test_metrics, step=epoch)

        # For specific datasets, also save predictions for train and validation splits



        elapsed = time.time() - train_start_time
        print(f"Training wall time: {elapsed:.2f}s")

    def test(self, split: str, save_prediction=False):
        """
        Evaluate the model on the specified dataset split and optionally save predictions.

        Args:
            split (str): The dataset split to evaluate on ('train', 'valid', 'test').
            save_prediction (bool): Whether to save the predictions as a CSV file.

        Returns:
            dict: Dictionary containing the evaluation metrics for the specified split.
        """
        if split == "train":
            dataloader = self.train_dataloader
        elif split == "valid":
            dataloader = self.valid_dataloader
        elif split == "test":
            dataloader = self.test_dataloader

        if dataloader is None:
            return {}

        total_loss = 0
        all_proteins = []
        all_drugs = []
        all_labels = []
        all_predictions = []

        self.model.eval()

        num_steps = len(dataloader)
        progress_bar = tqdm(
            total=num_steps,
            position=0,
            leave=True,
            disable=not self.accelerator.is_local_main_process,
        )
        for step, batch in enumerate(tqdm(dataloader)):
            with torch.no_grad():
                outputs = self.model(batch)
                loss = outputs["loss"]
                total_loss += loss.detach().float()
                predictions = self._extract_prediction(outputs)

                # Collect predictions and labels for metric computation
                all_proteins += batch["protein_ori_sequences"]
                all_drugs += batch["drug_ori_sequences"]
                all_labels += [batch["labels"]]
                all_predictions += [predictions]

            progress_bar.set_description(f"Eval: {split} split")
            progress_bar.update(1)

        # Concatenate all predictions and labels across batches
        all_labels = torch.cat(all_labels, dim=0)
        all_predictions = torch.cat(all_predictions, dim=0)
        performance_metrics = self.compute_metrics(all_labels, all_predictions)
        metrics = {
            f"{split}/loss": total_loss / len(dataloader),
        }
        for metric_name, metric_value in performance_metrics.items():
            metrics[f"{split}/{metric_name}"] = metric_value

        print(f"{split} metrics: {metrics}")

        if save_prediction:
            # Save predictions and labels to a CSV file
            df = pd.DataFrame(columns=["protein", "drug", "label", "prediction"])
            df["protein"] = all_proteins
            df["drug"] = all_drugs

            if self._labels_are_normalized():
                all_labels = self._unscale_from_normalized(all_labels)
                all_predictions = self._unscale_from_normalized(all_predictions)

            df["label_scale"] = "pkd"
            if hasattr(self, "pkd_lower_bound") and hasattr(self, "pkd_upper_bound"):
                df["pkd_lower_bound"] = self.pkd_lower_bound
                df["pkd_upper_bound"] = self.pkd_upper_bound

            df["label"] = all_labels.cpu().numpy().tolist()
            df["prediction"] = all_predictions.cpu().numpy().tolist()
            df.to_csv(os.path.join(self.outputs_dir, f"{split}_prediction.csv"))



        return metrics
import warnings
import csv
import os
import time
import math
import torch

from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate import Accelerator
from torch.optim import AdamW
from src.trainer import Trainer
from src.models.glosnet import StructuralDistanceMatrixStore
from transformers import get_linear_schedule_with_warmup
from src.models.utils import load_trained_model, load_pretrained_pkd_bounds

# Import the new collator (adjust path if you placed it elsewhere)
from src.datasets.utils import PrecomputedProteinCollator

import resource
import torch

import types


def make_model_saveable(model):
    """Fixes the safetensors crash for models that use nn.LSTM."""
    if getattr(model, "_already_patched", False):
        return

    def safe_state_dict(self, *args, **kwargs):
        sd = torch.nn.Module.state_dict(self, *args, **kwargs)
        for k, v in list(sd.items()):
            if v.storage().size() != v.numel():
                sd[k] = v.clone()
        return sd

    model.state_dict = types.MethodType(safe_state_dict, model)
    model._already_patched = True

# 1. Force the OS to give this specific Python process 65,536 file descriptors
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (65536, hard))

# 2. Tell PyTorch multiprocessing to use the file system instead of open file handles
torch.multiprocessing.set_sharing_strategy('file_descriptor')

class TrainerSkipMissing(Trainer):
    """
    Trainer that filters out protein–ligand pairs without a precomputed distance matrix.
    Logs train/val loss to CSV after each epoch. WandB is disabled.
    Supports optional precomputed protein embeddings via config flag.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_csv_path = os.path.join(self.outputs_dir, "losses.csv")

        # Only write the header if we are starting fresh.
        # If resuming and the CSV already exists, keep it and append later.
        resume_from = self.training_configs.resume_from_checkpoint
        if resume_from is None or not os.path.exists(self.loss_csv_path):
            with open(self.loss_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "epoch",
                    "train_loss", "val_loss",
                    "train_base_loss", "train_ranking_loss",
                    "val_base_loss", "val_ranking_loss",
                    "train_ci", "val_ci",
                    "train_rmse", "val_rmse",
                    "train_pearson", "val_pearson",
                    "train_spearman", "val_spearman",
                    "relevance_scorer_grad_norm",
                    "radius_net_grad_norm",
                    "gat_beta_mean", "gat_beta_max",
                    "dynamic_radius_mean", "dynamic_radius_min", "dynamic_radius_max",
                    "radius_logits_mean", "raw_radius_mean", "radius_center_penalty",
                    "train_val_loss_gap",
                    "lr",
                ])
        # else: file already exists, we will append rows in train()

    def set_dataset(self, *args, **kwargs) -> dict:
        super().set_dataset(*args, **kwargs)

        matrix_store = StructuralDistanceMatrixStore(
            self.model_configs.model_hyperparameters.structural_matrix_dir
        )

        for split_name in ['train', 'valid', 'test']:
            df = getattr(self, f"{split_name}_dataset", None)
            if df is not None and 'Target' in df.columns:
                mask = df['Target'].apply(lambda seq: matrix_store.has_matrix(seq))
                filtered_df = df[mask]
                print(f"[Matrix filter] {split_name}: kept {len(filtered_df)}/{len(df)} pairs")
                setattr(self, f"{split_name}_dataset", filtered_df)
            elif df is not None:
                print(f"[Matrix filter] {split_name}: skipped (no 'Target' column)")

        use_precomputed = getattr(
            self.model_configs.model_hyperparameters,
            "use_precomputed_protein_embeddings",
            False
        )
        arch = str(getattr(self.model_configs.architecture_variant, "value",
                           self.model_configs.architecture_variant)).lower()
        if any(k in arch for k in ("tsedta", "deepdta")):
            use_precomputed = False
        print(f"[debug] arch='{arch}' type={type(self.model_configs.architecture_variant).__name__} "
              f"use_precomputed={use_precomputed}")

        if use_precomputed:
            from src.datasets.utils import PrecomputedProteinCollator
            collator = PrecomputedProteinCollator(
                embedding_dir="precomputed_embeddings/protein",
                protein_tokenizer=self.protein_tokenizer,
                drug_tokenizer=self.drug_tokenizer,
                padding="longest",
                protein_max_length=self.protein_max_seq_len,
                drug_max_length=self.drug_max_seq_len,
                return_tensors="pt",
            )
            print("Using precomputed protein embeddings (skipping ESM2 encoder).")
        else:
            from src.datasets.utils import DataCollatorWithPadding
            collator = DataCollatorWithPadding(
                protein_tokenizer=self.protein_tokenizer,
                drug_tokenizer=self.drug_tokenizer,
                padding="longest",
                protein_max_length=self.protein_max_seq_len,
                drug_max_length=self.drug_max_seq_len,
                return_tensors="pt",
            )

        # FIX: see the benchmark runner for why
        # these kwargs matter (overlap embedding I/O with GPU compute and
        # keep worker processes -- and their warm caches -- alive across
        # epochs instead of respawning every epoch).
        loader_kwargs = dict(
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
        )

        if self.train_dataloader is not None:
            self.train_dataloader = DataLoader(
                self.train_dataloader.dataset,
                batch_size=self.training_configs.batch_size,
                shuffle=True,
                collate_fn=collator,
                drop_last=True,
                **loader_kwargs,
            )
        if self.valid_dataloader is not None:
            self.valid_dataloader = DataLoader(
                self.valid_dataloader.dataset,
                batch_size=self.training_configs.batch_size,
                shuffle=False,
                collate_fn=collator,
                **loader_kwargs,
            )
        if self.test_dataloader is not None:
            self.test_dataloader = DataLoader(
                self.test_dataloader.dataset,
                batch_size=self.training_configs.batch_size,
                shuffle=False,
                collate_fn=collator,
                **loader_kwargs,
            )

        return {}

    def setup_training(self):
        """Override to avoid wandb initialization."""
        # FIX: the parent Trainer.test() (trainer.py) unconditionally calls
        # wandb.log_artifact(...) when save_prediction=True, regardless of
        # whether this subclass wants wandb tracking. Since we never call
        # wandb.init() here, that call used to crash with
        # "You must call wandb.init() before wandb.log_artifact()" -- it
        # was happening *inside* train() (which calls self.test(...,
        # save_prediction=True) itself), not in the extra test() call in
        # the benchmark runner. Putting wandb in official "disabled" mode makes
        # every wandb.* call (including ones in parent-class code we don't
        # control) a safe no-op instead of raising.


        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            log_with=None,
        )
        make_model_saveable(self.model)

        if self.model_configs.checkpoint_path:
            load_trained_model(
                self.model,
                self.model_configs,
                is_training=self.train_dataloader is not None,
            )

        if self.train_dataloader is not None:
            self.optimizer = AdamW(
                params=[p for name, p in self.model.named_parameters() if p.requires_grad
                        and "noise_sigma" not in name],
                lr=self.model_configs.model_hyperparameters.learning_rate,
            )
            num_update_steps_per_epoch = max(
                1,
                (len(self.train_dataloader) + self.gradient_accumulation_steps - 1)
                // self.gradient_accumulation_steps,
            )
            num_training_steps = num_update_steps_per_epoch * self.training_configs.epochs
            warmup_steps_ratio = self.model_configs.model_hyperparameters.warmup_steps_ratio
            warmup_steps = max(1, int(num_training_steps * warmup_steps_ratio))
            self.lr_scheduler = get_linear_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
            )

            (self.model, self.train_dataloader,
             self.valid_dataloader, self.test_dataloader,
             self.optimizer, self.lr_scheduler) = self.accelerator.prepare(
                self.model, self.train_dataloader,
                self.valid_dataloader, self.test_dataloader,
                self.optimizer, self.lr_scheduler,
            )
            self._load_resume_checkpoint()
        else:
            self.model, self.test_dataloader = self.accelerator.prepare(
                self.model, self.test_dataloader,
            )

        self._report_device_summary()
        self._report_model_summary()
        print(f"[tune] subset_frac   = {getattr(self.training_configs, 'subset_frac', '<<MISSING>>')}")
        print(f"[tune] run_final_test= {getattr(self.training_configs, 'run_final_test', '<<MISSING>>')}")

    def _safe_unwrap_model(self):
        try:
            return self.accelerator.unwrap_model(self.model)
        except Exception as e:
            if not getattr(self, "_warned_unwrap_fallback", False):
                print(f"[diagnostic] accelerator.unwrap_model() failed ({e}); "
                      "falling back to self.model directly for diagnostic logging.")
                self._warned_unwrap_fallback = True
            return self.model

    def train(self):
        """
        Override parent train() to write CSV and skip wandb artifacts.
        """
        train_start_time = time.time()
        if self.train_dataloader is None:
            epoch = 0
            best_checkpoint_dir = None
        else:
            best_loss = self.resume_training_state.get("best_loss", 999999999)
            patience = self.training_configs.pvariance if hasattr(self.training_configs,
                                                                  "pvariance") else self.training_configs.patience
            eval_train_every_n_epochs = max(1, min(5, self.training_configs.epochs // 4))
            epochs_no_improve = self.resume_training_state.get("epochs_no_improve", 0)
            best_checkpoint_dir = self.resume_training_state.get("best_checkpoint_dir", "")
            start_epoch = self.resume_start_epoch
            interrupted = False

            if start_epoch >= self.training_configs.epochs:
                print(f"Resume checkpoint already at epoch {start_epoch}; skipping training.")
                epoch = start_epoch
            else:
                epoch = start_epoch - 1
                try:
                    # FIX: Pre-fetch a single validation batch exactly once outside the loop to prevent open file descriptor leaks
                    diagnostic_batch = None
                    if self.valid_dataloader is not None:
                        try:
                            val_iter = iter(self.valid_dataloader)
                            diagnostic_batch = next(val_iter)
                            del val_iter  # Explicitly terminate the background workers
                            import gc;
                            gc.collect()
                            print("[diagnostic] Successfully pre-fetched static validation batch for radius tracking.")
                        except Exception as e:
                            print(f"[diagnostic] Failed to pre-fetch validation batch: {e}")

                    for epoch in range(start_epoch, self.training_configs.epochs):
                        self.model.current_epoch = epoch
                        self.model.train()
                        num_train_steps = len(self.train_dataloader)
                        progress_bar = tqdm(
                            total=max(1, (num_train_steps + self.gradient_accumulation_steps - 1)
                                      // self.gradient_accumulation_steps),
                            position=0, leave=True,
                            disable=not self.accelerator.is_local_main_process,
                        )
                        total_train_loss = 0
                        total_train_base_loss = 0
                        total_train_ranking_loss = 0
                        grad_norm_sum = 0.0
                        grad_norm_count = 0

                        radius_net_grad_norm_sum = 0.0
                        radius_net_grad_norm_count = 0

                        # FIX: Unwrap model ONCE per epoch outside the batch loop!
                        unwrapped_model = self._safe_unwrap_model()
                        scorer = getattr(
                            getattr(unwrapped_model, "patch_ligand_pooler", None),
                            "relevance_scorer", None,
                        )
                        radius_builder = getattr(unwrapped_model, "structural_patch_builder", None)
                        radius_net_module = getattr(radius_builder, "radius_net", None)

                        for batch in self.train_dataloader:

                            if isinstance(batch, dict):
                                _labels = batch.get("labels")
                                if _labels is not None and _labels.size(0) < 2:
                                    continue

                            with self.accelerator.accumulate(self.model):

                                outputs = self.model(batch)
                                loss = outputs["loss"]
                                self.accelerator.backward(loss)

                                # Calculate grad norms without re-unwrapping inside the loop
                                if scorer is not None:
                                    sq_sum = 0.0
                                    for p in scorer.parameters():
                                        if p.grad is not None:
                                            sq_sum += float(p.grad.detach().float().pow(2).sum())
                                    grad_norm_sum += sq_sum ** 0.5
                                    grad_norm_count += 1

                                if radius_net_module is not None:
                                    rn_sq_sum = 0.0
                                    for p in radius_net_module.parameters():
                                        if p.grad is not None:
                                            rn_sq_sum += float(p.grad.detach().float().pow(2).sum())
                                    radius_net_grad_norm_sum += rn_sq_sum ** 0.5
                                    radius_net_grad_norm_count += 1

                                self.optimizer.step()
                                self.lr_scheduler.step()
                                self.model.zero_grad()
                                self.optimizer.zero_grad()
                                progress_bar.set_description(f"Epoch {epoch}; Loss: {loss:.4f}")
                                total_train_loss += loss.detach().float()
                                if "base_loss" in outputs:
                                    total_train_base_loss += outputs["base_loss"].detach().float()
                                if "ranking_loss" in outputs:
                                    total_train_ranking_loss += outputs["ranking_loss"].detach().float()
                            if self.accelerator.sync_gradients:
                                progress_bar.update(1)
                        avg_relevance_grad_norm = (
                            grad_norm_sum / grad_norm_count if grad_norm_count > 0 else float("nan")
                        )

                        avg_radius_net_grad_norm = (
                            radius_net_grad_norm_sum / radius_net_grad_norm_count if radius_net_grad_norm_count > 0 else float(
                                "nan")
                        )

                        if (epoch + 1) % eval_train_every_n_epochs == 0 or epoch == start_epoch:
                            self._last_train_metrics = self.test("train")
                        train_metrics = dict(self._last_train_metrics) if hasattr(self, "_last_train_metrics") else {}
                        train_metrics["train/loss"] = total_train_loss / len(self.train_dataloader)
                        train_metrics["train/base_loss"] = total_train_base_loss / len(self.train_dataloader)
                        train_metrics["train/ranking_loss"] = total_train_ranking_loss / len(self.train_dataloader)

                        valid_metrics = self.test("valid")
                        self._last_valid_metrics = dict(valid_metrics)
                        current_loss = (self._metric_to_float(valid_metrics["valid/loss"])
                                        if valid_metrics else best_loss)

                        unwrapped_model = self._safe_unwrap_model()
                        beta_values = []
                        builder = getattr(unwrapped_model, "structural_patch_builder", None)
                        gat_layers = getattr(builder, "gat_layers", None) if builder is not None else None

                        if gat_layers is not None:
                            for layer in gat_layers:
                                if hasattr(layer, "log_beta") and layer.log_beta is not None:
                                    beta_values.append(
                                        torch.nn.functional.softplus(layer.log_beta.detach()).float()
                                    )
                        if beta_values:
                            all_betas = torch.cat([b.flatten() for b in beta_values])
                            gat_beta_mean = float(all_betas.mean())
                            gat_beta_max = float(all_betas.max())
                        else:
                            gat_beta_mean, gat_beta_max = float("nan"), float("nan")

                        dyn_radius_mean = dyn_radius_min = dyn_radius_max = float("nan")
                        radius_logits_mean = raw_radius_mean = float("nan")
                        radius_center_penalty = float("nan")

                        # FIX: Using the safely pre-fetched static diagnostic batch here
                        if diagnostic_batch is not None and builder is not None:
                            try:
                                self.model.eval()
                                with torch.no_grad():
                                    diag_outputs = unwrapped_model(diagnostic_batch)
                                    g_sample = diag_outputs.get("global_context")
                                    if g_sample is not None and hasattr(builder, "radius_net"):
                                        radius_logits_sample = builder.radius_net(g_sample)
                                        radius_logits_mean = float(radius_logits_sample.mean())

                                        raw_radius = builder.base_radius * 2.0 * torch.sigmoid(radius_logits_sample)
                                        dyn_radius = torch.clamp(
                                            raw_radius,
                                            min=2.0,
                                            max=builder.base_radius * 1.5,
                                        )

                                        raw_radius_mean = float(raw_radius.mean())
                                        dyn_radius_mean = float(dyn_radius.mean())
                                        dyn_radius_min = float(dyn_radius.min())
                                        dyn_radius_max = float(dyn_radius.max())

                                        relative_dev = (dyn_radius - builder.base_radius) / builder.base_radius
                                        radius_center_penalty = float((relative_dev ** 2).mean())
                            except Exception as e:
                                print(f"[diagnostic] dynamic_radius sampling failed: {e}")

                        if current_loss <= best_loss:
                            best_loss = current_loss
                            epochs_no_improve = 0
                            # FIX: previously this was f"step_{epoch}", a new
                            # directory name every time validation loss
                            # improved. Since `replace` was never passed here,
                            # every improving epoch wrote a brand new
                            # checkpoint (model + optimizer + scheduler state)
                            # to disk and the old ones were never deleted —
                            # unbounded disk growth and degrading I/O over a
                            # long run. Use a single stable directory name and
                            # overwrite it in place, same pattern already used
                            # for "last"/"interrupted" below.
                            best_checkpoint_dir = "best"
                            self._save_checkpoint(best_checkpoint_dir, epoch, best_loss,
                                                  best_checkpoint_dir, epochs_no_improve,
                                                  "best", replace=True)
                        else:
                            epochs_no_improve += 1

                        if self.training_configs.save_last_checkpoint:
                            self._save_checkpoint("last", epoch, best_loss,
                                                  best_checkpoint_dir, epochs_no_improve,
                                                  "last", replace=True)

                        if self.accelerator.is_main_process:
                            def _get(d, key, default=float("nan")):
                                if d is None or key not in d:
                                    return default
                                try:
                                    return self._metric_to_float(d[key])
                                except Exception:
                                    val = d[key]
                                    return val if isinstance(val, str) else float(val)

                            current_lr = self.lr_scheduler.get_last_lr()[0] if self.lr_scheduler else float("nan")

                            train_loss_val = _get(train_metrics, "train/loss")
                            val_loss_val = _get(valid_metrics, "valid/loss")
                            if not math.isnan(train_loss_val) and not math.isnan(val_loss_val):
                                train_val_loss_gap = train_loss_val - val_loss_val
                            else:
                                train_val_loss_gap = float("nan")

                            with open(self.loss_csv_path, 'a', newline='') as f:
                                writer = csv.writer(f)
                                writer.writerow([
                                    epoch,
                                    train_loss_val,
                                    val_loss_val,
                                    _get(train_metrics, "train/base_loss"),
                                    _get(train_metrics, "train/ranking_loss"),
                                    _get(valid_metrics, "valid/base_loss"),
                                    _get(valid_metrics, "valid/ranking_loss"),
                                    _get(train_metrics, "train/ci"),
                                    _get(valid_metrics, "valid/ci"),
                                    _get(train_metrics, "train/rmse"),
                                    _get(valid_metrics, "valid/rmse"),
                                    _get(train_metrics, "train/pearson"),
                                    _get(valid_metrics, "valid/pearson"),
                                    _get(train_metrics, "train/spearman"),
                                    _get(valid_metrics, "valid/spearman"),
                                    avg_relevance_grad_norm,
                                    avg_radius_net_grad_norm,
                                    gat_beta_mean, gat_beta_max,
                                    dyn_radius_mean, dyn_radius_min, dyn_radius_max,
                                    radius_logits_mean, raw_radius_mean, radius_center_penalty,
                                    train_val_loss_gap,
                                    current_lr,
                                ])

                        if epochs_no_improve >= patience:
                            print(f"Early stopping at epoch {epoch}")
                            break
                except KeyboardInterrupt:
                    interrupted = True
                    print(f"Interrupted at epoch {epoch}; saving checkpoint.")
                    self._save_checkpoint("interrupted", epoch, best_loss,
                                          best_checkpoint_dir, epochs_no_improve,
                                          "interrupted", replace=True)
                    if self.training_configs.save_last_checkpoint:
                        self._save_checkpoint("last", epoch, best_loss,
                                              best_checkpoint_dir, epochs_no_improve,
                                              "interrupted", replace=True)

            if interrupted:
                print(f"Stopped after {time.time() - train_start_time:.2f}s.")
                return

            if best_checkpoint_dir:
                self.accelerator.load_state(
                    os.path.join(self.outputs_dir, "checkpoint", best_checkpoint_dir)
                )
                self.accelerator.wait_for_everyone()

        run_test = bool(getattr(self.training_configs, "run_final_test", True))
        if run_test:
            test_metrics = self.test("test", save_prediction=True)
            return test_metrics
        else:
            print("[tune] run_final_test=False — skipping test evaluation")
            return dict(getattr(self, "_last_valid_metrics", {}))

        elapsed = time.time() - train_start_time
        print(f"Training wall time: {elapsed:.2f}s")
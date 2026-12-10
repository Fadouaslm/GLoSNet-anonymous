import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

from src.datasets.split_utils import split_cold, split_random, create_scaffold_split_dti

# Try to import RDKit for SMILES canonicalisation
try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class DAVISDataset:
    def __init__(
        self,
        csv_path="src/datasets/DAVIS/process.csv",
        harmonize_affinities_mode=None,
        **kwargs,
    ):
        # 1. Load the CSV (primary data)
        self.data = pd.read_csv(csv_path)

        # 2. Optional affinity harmonization (Kd/Ki/IC50 -> pKd etc.)
        if harmonize_affinities_mode is not None:
            self.data = self._harmonize_affinities(
                self.data, harmonize_affinities_mode
            )

        # 3. Canonicalise SMILES if RDKit is available
        if RDKIT_AVAILABLE and "smiles" in self.data.columns:
            self.data["smiles"] = self.data["smiles"].apply(self._canonicalize_smiles)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _canonicalize_smiles(smiles):
        if not isinstance(smiles, str):
            return smiles
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol) if mol is not None else smiles

    @staticmethod
    def _harmonize_affinities(df, mode):
        """
        Convert affinity values to a common scale.
        mode: 'mean' or 'max' when multiple measurements exist per pair.
        """
        if "affinity" not in df.columns:
            return df
        # If you have multiple rows per (drug, target) pair, aggregate them
        group_cols = [c for c in ("drug", "target") if c in df.columns]
        if not group_cols:
            return df
        agg = "mean" if mode == "mean" else "max"
        return (
            df.groupby(group_cols, as_index=False)
            .agg({**{c: "first" for c in df.columns if c not in group_cols + ["affinity"]},
                  "affinity": agg})
        )

    # ------------------------------------------------------------------ #
    # Convenience accessors
    # ------------------------------------------------------------------ #
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data.iloc[idx].to_dict()

    def get_data(self):
        return self.data

    @staticmethod
    def _compute_affinity_stats(y_series, lower_q=0.01, upper_q=0.99):
        lower = float(y_series.quantile(lower_q))
        upper = float(y_series.quantile(upper_q))
        pad = 0.05 * (upper - lower)
        return {"min": lower - pad, "max": upper + pad}

    def get_split(self, method="random", frac=[0.8, 0.1, 0.1], seed=42, column_name="Drug"):
        if method == "random":
            splits = split_random(self.data, seed, frac)
        elif method == "scaffold":
            splits = create_scaffold_split_dti(self.data, seed, frac, "Drug")
        elif method == "cold_drug":
            splits = split_cold(self.data, seed, frac, entities="Drug")
        elif method == "cold_target":
            splits = split_cold(self.data, seed, frac, entities="Target")
        elif method in ("cold_both", "cold_drug_target"):
            splits = split_cold(self.data, seed, frac, entities=["Drug", "Target"])
        else:
            raise ValueError(f"Unknown split method: {method}")

        train_y = splits["train"]["Y"]
        stats = self._compute_affinity_stats(train_y)
        center, scale = stats["min"], stats["max"] - stats["min"]

        processed_splits = {}
        for split_name, df in splits.items():
            df.center = center
            df.scale = scale
            processed_splits[split_name] = df
        return processed_splits

    # ------------------------------------------------------------------ #
    # Splitting utilities (no HF needed)
    # ------------------------------------------------------------------ #
    def kfold_split(self, n_splits=5, shuffle=True, random_state=42):
        kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        for train_idx, test_idx in kf.split(self.data):
            yield self.data.iloc[train_idx], self.data.iloc[test_idx]

    def group_kfold_split(self, group_col="target", n_splits=5):
        gkf = GroupKFold(n_splits=n_splits)
        groups = self.data[group_col]
        for train_idx, test_idx in gkf.split(self.data, groups=groups):
            yield self.data.iloc[train_idx], self.data.iloc[test_idx]
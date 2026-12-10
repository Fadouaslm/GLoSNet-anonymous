import pandas as pd
from datasets import load_dataset
from datasets.arrow_dataset import Column
from .split_utils import split_cold, split_random, create_scaffold_split_dti
from sklearn.model_selection import KFold, GroupKFold

# Try to import RDKit for SMILES canonicalisation
try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# Patch for Hugging Face Column .unique()
if not hasattr(Column, "unique"):
    Column.unique = lambda self: pd.Series(self).unique()


class KIBADataset:
    def __init__(self, csv_path="src/datasets/KIBA/process.csv", harmonize_affinities_mode=None, **kwargs):
        # 1. Load the CSV (primary data)
        self.data = pd.read_csv(csv_path)
        if "Unnamed: 0" in self.data.columns:
            self.data = self.data.drop(columns=["Unnamed: 0"])
        self.data = self.data.rename(columns={
            "Drug": "Drug",
            "Target": "Target",
            "Y": "Y"
        })
        self.data = self.data.dropna(subset=["Drug", "Target", "Y"])
        self.data = self.data.reset_index(drop=True)

        # 2. Load Hugging Face dataset
        hf_dataset = load_dataset("amirhallaji/kiba")
        hf_df = hf_dataset["train"].to_pandas()
        hf_df = hf_df.rename(columns={
            "Molecule Sequence": "Drug",
            "Protein Sequence": "Target",
            "Binding Affinity": "Y"
        })

        # --- Helper functions for cleaning ---
        def canonicalize_smiles(smiles):
            if not isinstance(smiles, str):
                return None
            if RDKIT_AVAILABLE:
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    return Chem.MolToSmiles(mol, isomericSmiles=True)
            return smiles.strip()

        def clean_protein(seq):
            if not isinstance(seq, str):
                return None
            return ''.join(seq.split())

        # Apply cleaning to both sides
        self.data['Drug_clean'] = self.data['Drug'].apply(canonicalize_smiles)
        self.data['Target_clean'] = self.data['Target'].apply(clean_protein)
        hf_df['Drug_clean'] = hf_df['Drug'].apply(canonicalize_smiles)
        hf_df['Target_clean'] = hf_df['Target'].apply(clean_protein)

        # Drop rows where cleaning failed
        self.data = self.data.dropna(subset=['Drug_clean', 'Target_clean'])
        hf_df = hf_df.dropna(subset=['Drug_clean', 'Target_clean'])

        # 3. Build lookup: (Drug_clean, Target_clean) → (Drug_ID, Target_ID)
        # Identify ID columns in HF (heuristically)
        id_cols = [col for col in hf_df.columns if "id" in col.lower() or "ID" in col]
        if not id_cols:
            hf_df["Drug_ID"] = hf_df["Drug"]
            hf_df["Target_ID"] = hf_df["Target"]
            id_cols = ["Drug_ID", "Target_ID"]

        # Pick the most likely drug and target ID columns
        drug_id_col = None
        target_id_col = None
        for col in id_cols:
            if "drug" in col.lower() or "mol" in col.lower():
                drug_id_col = col
            elif "target" in col.lower() or "prot" in col.lower():
                target_id_col = col
        if drug_id_col is None and len(id_cols) >= 1:
            drug_id_col = id_cols[0]
        if target_id_col is None and len(id_cols) >= 2:
            target_id_col = id_cols[1]
        if drug_id_col is None or target_id_col is None:
            # Fallback: use the strings themselves
            hf_df["Drug_ID"] = hf_df["Drug"]
            hf_df["Target_ID"] = hf_df["Target"]
            drug_id_col = "Drug_ID"
            target_id_col = "Target_ID"

        lookup_dict = {}
        for _, row in hf_df.iterrows():
            key = (row['Drug_clean'], row['Target_clean'])
            lookup_dict[key] = (row[drug_id_col], row[target_id_col])

        # 4. Map IDs to CSV rows
        drug_ids = []
        target_ids = []
        matched = 0
        for idx, row in self.data.iterrows():
            key = (row['Drug_clean'], row['Target_clean'])
            if key in lookup_dict:
                d_id, t_id = lookup_dict[key]
                matched += 1
            else:
                d_id = f"drug_{idx}"
                t_id = f"target_{idx}"
            drug_ids.append(d_id)
            target_ids.append(t_id)

        self.data["Drug_ID"] = drug_ids
        self.data["Target_ID"] = target_ids
        self.data = self.data.drop(columns=['Drug_clean', 'Target_clean'])

        print(f"Matched {matched} out of {len(self.data)} rows with Hugging Face IDs.")
        if matched < len(self.data):
            print(f"Warning: {len(self.data) - matched} rows have placeholder IDs.")

        # 5. Additional required columns for downstream code
        self.data["protein_ori_sequences"] = self.data["Target"]
        self.data["ligand_smiles"] = self.data["Drug"]
        self.y = self.data["Y"].values

    # ---------- All other methods remain unchanged ----------
    def __getitem__(self, key):
        return self.data[key]

    def __len__(self):
        return len(self.data)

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

    @staticmethod
    def get_nested_cv_splits(dataframe, test_fold_idx=0, val_fold_idx=0, seed=42, method="random"):
        if method == "random":
            kf_outer = KFold(n_splits=6, shuffle=True, random_state=seed)
            outer_folds = list(kf_outer.split(dataframe))
        elif method in ("cold_drug", "cold_target"):
            group_col = "Drug_ID" if method == "cold_drug" else "Target_ID"
            kf_outer = GroupKFold(n_splits=6)
            outer_folds = list(kf_outer.split(dataframe, groups=dataframe[group_col]))
        else:
            raise ValueError(f"Unknown method: {method}")

        train_val_idx, test_idx = outer_folds[test_fold_idx]
        test_df = dataframe.iloc[test_idx].copy()
        train_val_df = dataframe.iloc[train_val_idx].copy().reset_index(drop=True)

        if method == "random":
            kf_inner = KFold(n_splits=5, shuffle=True, random_state=seed)
            inner_folds = list(kf_inner.split(train_val_df))
        else:
            group_col = "Drug_ID" if method == "cold_drug" else "Target_ID"
            kf_inner = GroupKFold(n_splits=5)
            inner_folds = list(kf_inner.split(train_val_df, groups=train_val_df[group_col]))

        train_idx, val_idx = inner_folds[val_fold_idx]
        train_df = train_val_df.iloc[train_idx].copy()
        val_df = train_val_df.iloc[val_idx].copy()

        return {"train": train_df, "valid": val_df, "test": test_df}
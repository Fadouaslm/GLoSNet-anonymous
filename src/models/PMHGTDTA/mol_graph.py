# In src/models/PMHGTDTA/mol_graph.py (or pocketdta/mol_graph.py)

import json, hashlib
from pathlib import Path
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data


def _smiles_hash(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:16]


class UniMolDrugStore:
    """
    Builds PyG graphs where x = Uni-Mol per-atom embeddings (512-dim).

    Uni-Mol prepends a [CLS] summary token at index 0 of `atomic_reprs`, so
    the tensor is one row longer than the atom count. We slice it off here so
    that node i in the PyG graph aligns with RDKit atom i and with row i of
    the sliced embeddings. Consistent across KIBA (30/30 in verification).

    Do NOT use the pre-sliced tensor. `atom_reprs[0]` is a whole-molecule
    summary, not an atom.
    """

    def __init__(self, embedding_dir: str, fallback_dim: int = 512):
        self.dir = Path(embedding_dir)
        with open(self.dir / "index.json") as f:
            self.index = json.load(f)
        self.fallback_dim = fallback_dim
        self._cache = {}
        self.missing = set()
        self.mismatched = set()

    def _load_embeddings(self, smiles: str, n_atoms_rdkit: int):
        h = _smiles_hash(smiles)
        path = self.dir / f"{h}.pt"
        if not path.exists():
            self.missing.add(smiles)
            return None
        atoms = torch.load(path, map_location="cpu")["atomic_reprs"]

        # Uni-Mol prepends a [CLS] at index 0 → nH+1 rows.
        if atoms.shape[0] == n_atoms_rdkit + 1:
            atoms = atoms[1:]
        elif atoms.shape[0] != n_atoms_rdkit:
            # Unexpected mismatch — track and fall back to zeros.
            self.mismatched.add(smiles)
            return None
        return atoms

    def get(self, smiles: str) -> Data:
        if smiles in self._cache:
            return self._cache[smiles]

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            mol = Chem.MolFromSmiles("C")
        mol = AllChem.AddHs(mol)
        n_atoms = mol.GetNumAtoms()

        emb = self._load_embeddings(smiles, n_atoms)
        if emb is None:
            x = torch.zeros((n_atoms, self.fallback_dim), dtype=torch.float32)
        else:
            x = emb.float()

        edges = []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edges.append((i, j))
            edges.append((j, i))

        edge_index = (torch.tensor(edges, dtype=torch.long).T
                      if edges else torch.empty((2, 0), dtype=torch.long))

        data = Data(x=x, edge_index=edge_index)
        self._cache[smiles] = data
        return data

    def get_batch(self, smiles_list):
        return [self.get(s) for s in smiles_list]
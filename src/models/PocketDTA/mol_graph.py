"""
SMILES -> PyTorch Geometric graph conversion for the PocketDTA drug branch.

The upstream PocketDTA repository imports these helpers from
``src/molecule_datasets.py``. That file was not vendored here, so the two
converters are reimplemented against their canonical definitions:

* ``mol_to_graph_data_obj_simple_molebert`` follows the 2-dimensional atom /
  2-dimensional bond featurisation used by pretrain-gnns (Hu et al., ICLR 2020)
  and inherited by Mole-BERT. This is what ``molebert_gnn.GNN`` expects, since
  its ``x_embedding1``/``x_embedding2`` index atom type and chirality, and its
  ``edge_embedding1``/``edge_embedding2`` index bond type and bond direction.

* ``mol_to_graph_data_obj_simple`` produces full OGB-style features, because
  ``compound_gnn_model.GNNComplete`` encodes atoms and bonds with OGB's
  ``AtomEncoder``/``BondEncoder``.

IMPORTANT: verify these against the ``src/molecule_datasets.py`` in your copy of
the PocketDTA repo before reporting benchmark numbers. A mismatch in feature
index ordering will silently degrade the pretrained checkpoints rather than
raise an error, because the indices remain in valid embedding range.
"""

from __future__ import annotations

import torch
from rdkit import Chem
from torch_geometric.data import Data

# ---------------------------------------------------------------------------
# pretrain-gnns / Mole-BERT feature vocabulary
# ---------------------------------------------------------------------------
ALLOWABLE_FEATURES = {
    "possible_atomic_num_list": list(range(1, 119)),
    "possible_chirality_list": [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER,
    ],
    "possible_bonds": [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ],
    "possible_bond_dirs": [
        Chem.rdchem.BondDir.NONE,
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT,
    ],
}


def _safe_index(sequence, value) -> int:
    """Index lookup that falls back to the last slot for unseen values."""
    try:
        return sequence.index(value)
    except ValueError:
        return len(sequence) - 1


def mol_to_graph_data_obj_simple_molebert(mol) -> Data:
    """
    Convert an RDKit mol into the 2-feature graph consumed by ``molebert_gnn.GNN``.

    Returns a ``Data`` with:
        x          [num_atoms, 2]  -> (atom type index, chirality index)
        edge_index [2, num_edges]  -> bidirectional
        edge_attr  [num_edges, 2]  -> (bond type index, bond direction index)
    """
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_features_list.append(
            [
                _safe_index(
                    ALLOWABLE_FEATURES["possible_atomic_num_list"], atom.GetAtomicNum()
                ),
                _safe_index(
                    ALLOWABLE_FEATURES["possible_chirality_list"], atom.GetChiralTag()
                ),
            ]
        )
    x = torch.tensor(atom_features_list, dtype=torch.long)

    if len(mol.GetBonds()) > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = [
                _safe_index(ALLOWABLE_FEATURES["possible_bonds"], bond.GetBondType()),
                _safe_index(
                    ALLOWABLE_FEATURES["possible_bond_dirs"], bond.GetBondDir()
                ),
            ]
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        edge_index = torch.tensor(edges_list, dtype=torch.long).T
        edge_attr = torch.tensor(edge_features_list, dtype=torch.long)
    else:
        # Molecules with no bonds (single heavy atom / ions) still need valid
        # empty tensors, otherwise PyG batching raises on concatenation.
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 2), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def mol_to_graph_data_obj_simple(mol) -> Data:
    """
    Convert an RDKit mol into an OGB-featurised graph for ``GNNComplete``.

    ``GNNComplete`` uses ``ogb.graphproppred.mol_encoder.AtomEncoder`` /
    ``BondEncoder``, which expect OGB's 9-dimensional atom and 3-dimensional
    bond feature vectors.
    """
    from ogb.utils.mol import atom_to_feature_vector, bond_to_feature_vector

    atom_features_list = [atom_to_feature_vector(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atom_features_list, dtype=torch.long)

    if len(mol.GetBonds()) > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = bond_to_feature_vector(bond)
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        edge_index = torch.tensor(edges_list, dtype=torch.long).T
        edge_attr = torch.tensor(edge_features_list, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


class DrugGraphStore:
    """
    Caches SMILES -> PyG ``Data`` conversions.

    RDKit parsing is a non-trivial fraction of epoch time when it is redone for
    every batch, and the graph for a given SMILES never changes, so it is built
    once and reused. Invalid SMILES fall back to a single-carbon placeholder
    graph so one bad row cannot abort a benchmark run; the count is tracked and
    can be inspected via ``num_failures``.
    """

    def __init__(self, featurization: str = "molebert"):
        if featurization not in {"molebert", "ogb"}:
            raise ValueError(
                f"Unknown drug featurization '{featurization}'. "
                "Expected 'molebert' (Mole-BERT GNN) or 'ogb' (GraphMVP GNNComplete)."
            )
        self.featurization = featurization
        self._cache: dict[str, Data] = {}
        self.num_failures = 0
        self.failed_smiles: set[str] = set()

    def _convert(self, smiles: str) -> Data:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            self.num_failures += 1
            self.failed_smiles.add(smiles)
            mol = Chem.MolFromSmiles("C")
        if self.featurization == "molebert":
            return mol_to_graph_data_obj_simple_molebert(mol)
        return mol_to_graph_data_obj_simple(mol)

    def get(self, smiles: str) -> Data:
        if smiles not in self._cache:
            self._cache[smiles] = self._convert(smiles)
        return self._cache[smiles]

    def get_batch(self, smiles_list):
        return [self.get(smiles) for smiles in smiles_list]

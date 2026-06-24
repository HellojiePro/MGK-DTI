from pathlib import Path

import numpy as np
import torch


DATASET_ALIASES = {
    "Human": "Human",
    "human": "Human",
    "H_to_H": "Human",
    "C.elegans": "C.elegans",
    "celegans": "C.elegans",
    "C_to_C": "C.elegans",
    "DrugBank": "DrugBank",
    "Drugbank": "DrugBank",
    "drugbank": "DrugBank",
    "D_to_D": "DrugBank",
    "BindingDB": "BindingDB",
    "bindingdb": "BindingDB",
    "B_to_B": "BindingDB",
}


def canonical_dataset(name):
    if name not in DATASET_ALIASES:
        allowed = ", ".join(sorted(set(DATASET_ALIASES.values())))
        raise ValueError(f"Unknown dataset '{name}'. Choose one of: {allowed}")
    return DATASET_ALIASES[name]


def load_array(path):
    return list(np.load(path, allow_pickle=True))


def load_split(data_root, dataset, split):
    base = Path(data_root) / canonical_dataset(dataset) / split
    arrays = [
        load_array(base / "drug_tokens.npy"),
        load_array(base / "atom_features.npy"),
        load_array(base / "adjacency.npy"),
        load_array(base / "protein_tokens.npy"),
        load_array(base / "labels.npy"),
    ]
    return list(zip(*arrays))


def load_dataset(data_root, dataset):
    return load_split(data_root, dataset, "train"), load_split(data_root, dataset, "test")


def pack_batch(samples, device):
    drug_tokens, atom_features, adjacency, protein_tokens, labels = zip(*samples)

    drug_tokens = torch.tensor(np.array(drug_tokens).astype(np.int64), dtype=torch.long, device=device)
    protein_tokens = torch.tensor(
        np.array(protein_tokens).astype(np.int64), dtype=torch.long, device=device
    )

    batch_size = len(atom_features)
    max_atoms = max(atom.shape[0] for atom in atom_features)
    atom_tensor = torch.zeros((batch_size, max_atoms, 75), device=device)
    adjacency_tensor = torch.zeros((batch_size, max_atoms, max_atoms), device=device)

    for i, atom_matrix in enumerate(atom_features):
        atom_count = atom_matrix.shape[0]
        atom_tensor[i, :atom_count, :] = torch.tensor(
            atom_matrix, dtype=torch.float32, device=device
        )
        adjacency_with_loop = adjacency[i] + np.eye(atom_count)
        adjacency_tensor[i, :atom_count, :atom_count] = torch.tensor(
            adjacency_with_loop, dtype=torch.float32, device=device
        )

    labels = torch.tensor(np.array(labels).astype(np.int64), dtype=torch.long, device=device)
    return drug_tokens, atom_tensor, adjacency_tensor, protein_tokens, labels

from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from mgkdti.featurizer import encode_protein, encode_smiles, smiles_to_graph


RAW_SPECS = {
    "Human": {
        "zip": "human.zip",
        "root": "human",
        "format": "triple",
        "has_split": False,
    },
    "C.elegans": {
        "zip": "celegans.zip",
        "root": "celegans",
        "format": "triple",
        "has_split": False,
    },
    "DrugBank": {
        "zip": "Drugbank.zip",
        "root": "Drugbank",
        "format": "drugbank",
        "has_split": False,
    },
    "BindingDB": {
        "zip": "BindingDB.zip",
        "root": "BindingDB",
        "format": "triple",
        "has_split": True,
    },
}


def parse_line(line, fmt):
    parts = line.strip().split()
    if fmt == "drugbank":
        if len(parts) != 5:
            raise ValueError(f"DrugBank row should have 5 columns, got {len(parts)}")
        _, _, smiles, protein, label = parts
    else:
        if len(parts) != 3:
            raise ValueError(f"Dataset row should have 3 columns, got {len(parts)}")
        smiles, protein, label = parts
    return smiles, protein, int(float(label))


def read_rows(zip_path, entry_name, fmt):
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(entry_name) as handle:
            for raw in handle:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                smiles, protein, label = parse_line(line, fmt)
                if "." in smiles:
                    continue
                rows.append((smiles, protein, label))
    return rows


def featurize_rows(rows):
    drug_tokens = []
    atom_features = []
    adjacency = []
    protein_tokens = []
    labels = []

    for idx, (smiles, protein, label) in enumerate(rows, start=1):
        if idx % 1000 == 0 or idx == len(rows):
            print(f"  {idx}/{len(rows)}")
        atoms, adj = smiles_to_graph(smiles)
        drug_tokens.append(encode_smiles(smiles, max_len=100))
        atom_features.append(atoms)
        adjacency.append(adj)
        protein_tokens.append(encode_protein(protein, max_len=1000))
        labels.append(np.array([label]))

    return {
        "drug_tokens": np.asarray(drug_tokens, dtype=object),
        "atom_features": np.asarray(atom_features, dtype=object),
        "adjacency": np.asarray(adjacency, dtype=object),
        "protein_tokens": np.asarray(protein_tokens, dtype=object),
        "labels": np.asarray(labels, dtype=object),
    }


def save_split(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = featurize_rows(rows)
    for name, values in arrays.items():
        np.save(output_dir / name, values)


def split_rows(rows, seed=1234, ratio=0.8):
    rows = list(rows)
    np.random.seed(seed)
    np.random.shuffle(rows)
    pivot = int(len(rows) * ratio)
    return rows[:pivot], rows[pivot:]


def preprocess_dataset(name, spec, raw_dir, output_root):
    zip_path = raw_dir / spec["zip"]
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing {zip_path}")

    print(f"\n{name}")
    if spec["has_split"]:
        train_rows = read_rows(
            zip_path,
            f"{spec['root']}/original/train.txt",
            spec["format"],
        )
        test_rows = read_rows(
            zip_path,
            f"{spec['root']}/original/test.txt",
            spec["format"],
        )
    else:
        rows = read_rows(zip_path, f"{spec['root']}/original/data.txt", spec["format"])
        train_rows, test_rows = split_rows(rows)

    print(f" train: {len(train_rows)}")
    save_split(train_rows, output_root / name / "train")
    print(f" test: {len(test_rows)}")
    save_split(test_rows, output_root / name / "test")


def main():
    raw_dir = ROOT.parent / "Datasets"
    output_root = ROOT / "data" / "processed"

    for name, spec in RAW_SPECS.items():
        preprocess_dataset(name, spec, raw_dir, output_root)


if __name__ == "__main__":
    main()

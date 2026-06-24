import numpy as np
from rdkit import Chem


PROTEIN_VOCAB = {
    "A": 1,
    "C": 2,
    "B": 3,
    "E": 4,
    "D": 5,
    "G": 6,
    "F": 7,
    "I": 8,
    "H": 9,
    "K": 10,
    "M": 11,
    "L": 12,
    "O": 13,
    "N": 14,
    "Q": 15,
    "P": 16,
    "S": 17,
    "R": 18,
    "U": 19,
    "T": 20,
    "W": 21,
    "V": 22,
    "Y": 23,
    "X": 24,
    "Z": 25,
}

SMILES_VOCAB = {
    "(": 1,
    ".": 2,
    "0": 3,
    "2": 4,
    "4": 5,
    "6": 6,
    "8": 7,
    "@": 8,
    "B": 9,
    "D": 10,
    "F": 11,
    "H": 12,
    "L": 13,
    "N": 14,
    "P": 15,
    "R": 16,
    "T": 17,
    "V": 18,
    "Z": 19,
    "\\": 20,
    "b": 21,
    "d": 22,
    "f": 23,
    "h": 24,
    "l": 25,
    "n": 26,
    "r": 27,
    "t": 28,
    "#": 29,
    "%": 30,
    ")": 31,
    "+": 32,
    "-": 33,
    "/": 34,
    "1": 35,
    "3": 36,
    "5": 37,
    "7": 38,
    "9": 39,
    "=": 40,
    "A": 41,
    "C": 42,
    "E": 43,
    "G": 44,
    "I": 45,
    "K": 46,
    "M": 47,
    "O": 48,
    "S": 49,
    "U": 50,
    "W": 51,
    "Y": 52,
    "[": 53,
    "]": 54,
    "a": 55,
    "c": 56,
    "e": 57,
    "g": 58,
    "i": 59,
    "m": 60,
    "o": 61,
    "s": 62,
    "u": 63,
    "y": 64,
}

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise ValueError(f"input {x} not in allowable set {allowable_set}")
    return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def atom_features(atom):
    results = (
        one_of_k_encoding_unk(
            atom.GetSymbol(),
            [
                "C",
                "N",
                "O",
                "S",
                "F",
                "Si",
                "P",
                "Cl",
                "Br",
                "Mg",
                "Na",
                "Ca",
                "Fe",
                "As",
                "Al",
                "I",
                "B",
                "V",
                "K",
                "Tl",
                "Yb",
                "Sb",
                "Sn",
                "Ag",
                "Pd",
                "Co",
                "Se",
                "Ti",
                "Zn",
                "H",
                "Li",
                "Ge",
                "Cu",
                "Au",
                "Ni",
                "Cd",
                "In",
                "Mn",
                "Zr",
                "Cr",
                "Pt",
                "Hg",
                "Pb",
                "Unknown",
            ],
        )
        + one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        + one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6])
        + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
        + one_of_k_encoding_unk(
            atom.GetHybridization(),
            [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
            ],
        )
        + [atom.GetIsAromatic()]
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    )
    return np.array(results)


def smiles_to_graph(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    atom_count = molecule.GetNumAtoms()
    atoms = [molecule.GetAtomWithIdx(i) for i in range(atom_count)]
    adjacency = Chem.rdmolops.GetAdjacencyMatrix(molecule)
    node_features = np.array([atom_features(atom) for atom in atoms])

    return node_features, adjacency


def encode_protein(sequence, max_len=1000):
    encoded = np.zeros(max_len, dtype=int)
    for i, char in enumerate(sequence[:max_len]):
        encoded[i] = PROTEIN_VOCAB.get(char, 0)
    return encoded


def encode_smiles(smiles, max_len=100):
    encoded = np.zeros(max_len, dtype=int)
    for i, char in enumerate(smiles[:max_len]):
        encoded[i] = SMILES_VOCAB.get(char, 0)
    return encoded

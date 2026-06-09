"""Feature extraction shared by model training and API inference."""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd


VALID_AMINO_ACIDS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
HYDROPHOBIC = set("AILMFWVY")
# These groupings intentionally match the formulas used to create the workbook.
CHARGED = set("DEKRH")
AROMATIC = set("FWY")
POLAR = set("STNQCY")
TINY = set("ACGST")
ALIPHATIC = set("ILV")

SEQUENCE_FEATURES = [
    "protein_length",
    "hydrophobic_ratio",
    "charged_ratio",
    "aromatic_ratio",
    "polar_ratio",
    "tiny_ratio",
    "aliphatic_ratio",
    "sequence_entropy",
    "charge_balance",
]

DRUG_FEATURES = [
    "MolWt",
    "LogP",
    "NumHDonors",
    "NumHAcceptors",
    "TPSA",
    "NumRotatableBonds",
    "NumAtoms",
    "NumRings",
]

INTERACTION_FEATURES = [
    "MolWt_x_protein_length",
    "LogP_x_hydrophobic_ratio",
    "TPSA_x_polar_ratio",
    "HDonors_x_charged_ratio",
    "HAcceptors_x_charged_ratio",
    "RotBonds_x_entropy",
    "NumAtoms_x_aromatic_ratio",
    "NumRings_x_aromatic_ratio",
    "LogP_x_charge_balance",
    "TPSA_x_sequence_entropy",
]

CATEGORICAL_FEATURES = [
    "antibiotic_id",
    "antibiotic_class",
    "mechanism",
    "spectrum",
]

MODEL_FEATURES = (
    SEQUENCE_FEATURES + DRUG_FEATURES + INTERACTION_FEATURES + CATEGORICAL_FEATURES
)


def normalize_sequence(sequence: str) -> str:
    sequence = "".join(str(sequence).upper().split())
    invalid = sorted(set(sequence) - VALID_AMINO_ACIDS)
    if invalid:
        raise ValueError(
            "Sequence contains unsupported characters: " + ", ".join(invalid)
        )
    if len(sequence) < 10:
        raise ValueError("Protein sequence must contain at least 10 amino acids.")
    return sequence


def sequence_features(sequence: str) -> dict[str, float]:
    sequence = normalize_sequence(sequence)
    length = len(sequence)
    counts = Counter(sequence)

    def ratio(group: set[str]) -> float:
        return sum(counts[aa] for aa in group) / length

    probabilities = [count / length for count in counts.values()]
    entropy = -sum(p * math.log2(p) for p in probabilities)
    charge_balance = (
        counts["K"] + counts["R"] + counts["H"] - counts["D"] - counts["E"]
    ) / length

    return {
        "protein_length": float(length),
        "hydrophobic_ratio": ratio(HYDROPHOBIC),
        "charged_ratio": ratio(CHARGED),
        "aromatic_ratio": ratio(AROMATIC),
        "polar_ratio": ratio(POLAR),
        "tiny_ratio": ratio(TINY),
        "aliphatic_ratio": ratio(ALIPHATIC),
        "sequence_entropy": entropy,
        "charge_balance": charge_balance,
    }


def add_interaction_features(row: dict) -> dict:
    row = dict(row)
    row.update(
        {
            "MolWt_x_protein_length": row["MolWt"] * row["protein_length"],
            "LogP_x_hydrophobic_ratio": row["LogP"] * row["hydrophobic_ratio"],
            "TPSA_x_polar_ratio": row["TPSA"] * row["polar_ratio"],
            "HDonors_x_charged_ratio": row["NumHDonors"]
            * row["charged_ratio"],
            "HAcceptors_x_charged_ratio": row["NumHAcceptors"]
            * row["charged_ratio"],
            "RotBonds_x_entropy": row["NumRotatableBonds"]
            * row["sequence_entropy"],
            "NumAtoms_x_aromatic_ratio": row["NumAtoms"] * row["aromatic_ratio"],
            "NumRings_x_aromatic_ratio": row["NumRings"] * row["aromatic_ratio"],
            "LogP_x_charge_balance": row["LogP"] * row["charge_balance"],
            "TPSA_x_sequence_entropy": row["TPSA"] * row["sequence_entropy"],
        }
    )
    return row


def build_inference_row(sequence: str, antibiotic: dict) -> pd.DataFrame:
    row = sequence_features(sequence)
    for feature in DRUG_FEATURES + CATEGORICAL_FEATURES:
        row[feature] = antibiotic[feature]
    row = add_interaction_features(row)
    return pd.DataFrame([{feature: row[feature] for feature in MODEL_FEATURES}])

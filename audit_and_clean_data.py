"""Create reversible cleaned-data candidates and a data-quality audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
if VENV_PACKAGES.exists():
    sys.path.insert(0, str(VENV_PACKAGES))

import pandas as pd


SOURCE_FILE = ROOT / "data" / "balanced_dataset.xlsx"
AUDIT_DIR = ROOT / "data" / "audit"
RARE_THRESHOLD = 10

ALIASES = {
    "amipicillin_sulbactam": "ampicillin/sulbactam",
    "ampicillin_sulbactam": "ampicillin/sulbactam",
    "ampicillin_clavulanic_acid": "ampicillin/clavulanic acid",
    "cefalothin": "cephalothin",
    "cefalotin": "cephalothin",
    "cefuroxime_sodium": "cefuroxime",
    "ceftazidime_avibactam": "ceftazidime/avibactam",
    "co_trimoxazole": "trimethoprim/sulfamethoxazole",
    "tazobactam_piperacillin": "piperacillin/tazobactam",
    "ticarcillin_clavulanate": "ticarcillin/clavulanate",
    "trimotheprim": "trimethoprim",
}

BROAD_CATEGORY_LABELS = {
    "aminogycosides",
    "beta-lactam",
    "carbapenem",
    "fluoroquinolones",
}

SUSPICIOUS_LABELS = {
    "geamycin",
    "trimethoprim_sulfobactam",
}


def normalize_antibiotic(value: object) -> str:
    name = str(value).strip().lower()
    name = " ".join(name.split())
    return ALIASES.get(name, name)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    source = pd.read_excel(SOURCE_FILE)
    working = source.copy()
    working.insert(
        working.columns.get_loc("antibiotic_id") + 1,
        "antibiotic_id_original",
        working["antibiotic_id"].astype(str),
    )
    working["antibiotic_id"] = working["antibiotic_id"].map(normalize_antibiotic)

    pair_columns = ["bacteria_seq", "antibiotic_id"]
    duplicate_columns = pair_columns + ["label"]
    duplicate_mask = working.duplicated(duplicate_columns, keep="first")
    deduplicated = working.loc[~duplicate_mask].copy()

    conflict_counts = deduplicated.groupby(pair_columns)["label"].nunique()
    conflict_pairs = conflict_counts[conflict_counts > 1].reset_index()[pair_columns]
    conflict_index = pd.MultiIndex.from_frame(conflict_pairs)
    row_pair_index = pd.MultiIndex.from_frame(deduplicated[pair_columns])
    conflict_mask = row_pair_index.isin(conflict_index)

    antibiotic_counts = (
        deduplicated.loc[~conflict_mask]
        .groupby("antibiotic_id")
        .size()
        .sort_values(ascending=False)
    )
    rare_names = set(antibiotic_counts[antibiotic_counts < RARE_THRESHOLD].index)

    deduplicated["quality_status"] = "accepted"
    deduplicated.loc[conflict_mask, "quality_status"] = "quarantined_conflicting_label"
    deduplicated["rare_antibiotic"] = deduplicated["antibiotic_id"].isin(rare_names)
    deduplicated["broad_category_label"] = deduplicated["antibiotic_id"].isin(
        BROAD_CATEGORY_LABELS
    )
    deduplicated["suspicious_antibiotic_name"] = deduplicated["antibiotic_id"].isin(
        SUSPICIOUS_LABELS
    )
    deduplicated["alias_normalized"] = (
        deduplicated["antibiotic_id_original"].str.lower()
        != deduplicated["antibiotic_id"]
    )

    accepted = deduplicated.loc[
        deduplicated["quality_status"] == "accepted"
    ].copy()
    review_rows = deduplicated.loc[
        (deduplicated["quality_status"] != "accepted")
        | deduplicated["rare_antibiotic"]
        | deduplicated["broad_category_label"]
        | deduplicated["suspicious_antibiotic_name"]
        | deduplicated["alias_normalized"]
    ].copy()

    antibiotic_summary = (
        accepted.groupby("antibiotic_id")
        .agg(
            rows=("label", "size"),
            susceptible=("label", lambda values: int((values == 0).sum())),
            resistant=("label", lambda values: int((values == 1).sum())),
        )
        .reset_index()
    )
    antibiotic_summary["resistant_rate"] = (
        antibiotic_summary["resistant"] / antibiotic_summary["rows"]
    )
    antibiotic_summary["rare_under_10"] = antibiotic_summary["rows"] < RARE_THRESHOLD
    antibiotic_summary["broad_category_label"] = antibiotic_summary[
        "antibiotic_id"
    ].isin(BROAD_CATEGORY_LABELS)
    antibiotic_summary["suspicious_name"] = antibiotic_summary[
        "antibiotic_id"
    ].isin(SUSPICIOUS_LABELS)
    antibiotic_summary = antibiotic_summary.sort_values(
        ["rows", "antibiotic_id"], ascending=[False, True]
    )

    alias_summary = pd.DataFrame(
        [
            {
                "original_name": original,
                "canonical_name": canonical,
                "source_rows": int(
                    (
                        source["antibiotic_id"].astype(str).str.lower() == original
                    ).sum()
                ),
            }
            for original, canonical in ALIASES.items()
            if (
                source["antibiotic_id"].astype(str).str.lower() == original
            ).any()
        ]
    )

    quality_summary = {
        "source_rows": int(len(source)),
        "source_columns": int(len(source.columns)),
        "missing_cells": int(source.isna().sum().sum()),
        "exact_duplicates_removed_after_normalization": int(duplicate_mask.sum()),
        "rows_after_deduplication": int(len(deduplicated)),
        "conflicting_pairs_after_normalization": int(len(conflict_pairs)),
        "conflicting_rows_quarantined": int(conflict_mask.sum()),
        "accepted_candidate_rows": int(len(accepted)),
        "accepted_susceptible": int((accepted["label"] == 0).sum()),
        "accepted_resistant": int((accepted["label"] == 1).sum()),
        "canonical_antibiotics": int(accepted["antibiotic_id"].nunique()),
        "rare_antibiotics_under_10": int(len(rare_names)),
        "rows_with_rare_antibiotics": int(accepted["rare_antibiotic"].sum()),
        "broad_category_rows_flagged": int(accepted["broad_category_label"].sum()),
        "suspicious_name_rows_flagged": int(
            accepted["suspicious_antibiotic_name"].sum()
        ),
        "alias_rows_normalized": int(deduplicated["alias_normalized"].sum()),
        "rare_threshold": RARE_THRESHOLD,
        "label_imputation_performed": False,
        "feature_imputation_required": False,
    }

    accepted.to_csv(AUDIT_DIR / "cleaned_candidate.csv", index=False)
    review_rows.to_csv(AUDIT_DIR / "review_rows.csv", index=False)
    antibiotic_summary.to_csv(AUDIT_DIR / "antibiotic_summary.csv", index=False)
    alias_summary.to_csv(AUDIT_DIR / "alias_summary.csv", index=False)
    conflict_pairs.to_csv(AUDIT_DIR / "conflicting_pairs.csv", index=False)
    accepted.to_json(
        AUDIT_DIR / "cleaned_candidate.json", orient="records", indent=2
    )
    review_rows.to_json(AUDIT_DIR / "review_rows.json", orient="records", indent=2)
    antibiotic_summary.to_json(
        AUDIT_DIR / "antibiotic_summary.json", orient="records", indent=2
    )
    alias_summary.to_json(AUDIT_DIR / "alias_summary.json", orient="records", indent=2)
    conflict_pairs.to_json(
        AUDIT_DIR / "conflicting_pairs.json", orient="records", indent=2
    )
    (AUDIT_DIR / "quality_summary.json").write_text(
        json.dumps(quality_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(quality_summary, indent=2))


if __name__ == "__main__":
    main()

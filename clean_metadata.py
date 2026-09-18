from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set
import argparse
import sys

import pandas as pd


REQUIRED_METADATA_COLUMNS = {
    "image_name",
    "subject_id",
    "gender",
    "age",
    "age_group",
    "ethnicity",
}

REQUIRED_MANIFEST_COLUMNS = {
    "image_name",
    "keep_image",
}

VALID_GENDERS: Set[str] = {
    "male",
    "female",
}

VALID_AGE_GROUPS: Set[str] = {
    "0-17",
    "18-25",
    "26-35",
    "36-45",
    "46-55",
    "56+",
}


def normalize_string_column(
    series: pd.Series,
    lowercase: bool = False,
) -> pd.Series:
    """
    Normalize a pandas string column while preserving missing values.
    """

    result = (
        series
        .astype("string")
        .str.strip()
    )

    if lowercase:
        result = result.str.lower()

    return result.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "none": pd.NA,
            "null": pd.NA,
            "<na>": pd.NA,
        }
    )


def normalize_boolean_column(
    series: pd.Series,
) -> pd.Series:
    """
    Convert common boolean representations into True or False.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")

    normalized = (
        series
        .astype("string")
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "y": True,
        "keep": True,
        "false": False,
        "0": False,
        "no": False,
        "n": False,
        "remove": False,
    }

    converted = normalized.map(mapping)

    if converted.isna().any():
        invalid_values = sorted(
            normalized[
                converted.isna()
            ]
            .dropna()
            .unique()
            .tolist()
        )

        raise ValueError(
            "Manifest contains invalid keep_image values: "
            f"{invalid_values}"
        )

    return converted.astype("boolean")


def infer_age_group(
    age: float,
) -> str:
    """
    Convert numerical age into the configured age-group classes.
    """

    age = int(age)

    if age <= 17:
        return "0-17"
    if age <= 25:
        return "18-25"
    if age <= 35:
        return "26-35"
    if age <= 45:
        return "36-45"
    if age <= 55:
        return "46-55"

    return "56+"


def load_metadata(
    metadata_path: Path,
) -> pd.DataFrame:
    """
    Load and normalize validated metadata.
    """

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Validated metadata not found: {metadata_path}"
        )

    dataframe = pd.read_csv(
        metadata_path
    )

    missing_columns = (
        REQUIRED_METADATA_COLUMNS
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Validated metadata is missing columns: "
            f"{sorted(missing_columns)}"
        )

    dataframe["image_name"] = (
        normalize_string_column(
            dataframe["image_name"]
        )
    )

    dataframe["subject_id"] = (
        normalize_string_column(
            dataframe["subject_id"]
        )
    )

    dataframe["gender"] = (
        normalize_string_column(
            dataframe["gender"],
            lowercase=True,
        )
    )

    dataframe["age_group"] = (
        normalize_string_column(
            dataframe["age_group"],
            lowercase=True,
        )
    )

    dataframe["ethnicity"] = (
        normalize_string_column(
            dataframe["ethnicity"],
            lowercase=True,
        )
    )

    dataframe["age"] = pd.to_numeric(
        dataframe["age"],
        errors="coerce",
    ).astype("Float64")

    return dataframe


def load_manifest(
    manifest_path: Path,
) -> pd.DataFrame:
    """
    Load the duplicate-analysis manifest.
    """

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Deduplicated manifest not found: {manifest_path}"
        )

    dataframe = pd.read_csv(
        manifest_path
    )

    missing_columns = (
        REQUIRED_MANIFEST_COLUMNS
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Deduplicated manifest is missing columns: "
            f"{sorted(missing_columns)}"
        )

    dataframe["image_name"] = (
        normalize_string_column(
            dataframe["image_name"]
        )
    )

    dataframe["keep_image"] = (
        normalize_boolean_column(
            dataframe["keep_image"]
        )
    )

    dataframe = dataframe.drop_duplicates(
        subset=["image_name"],
        keep="first",
    ).reset_index(drop=True)

    return dataframe


def create_subject_conflict_report(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Detect subjects associated with conflicting gender or age labels.

    A subject is conflicting when:
        - it has more than one gender label; or
        - it has more than one exact numerical age.
    """

    usable = dataframe.dropna(
        subset=[
            "subject_id",
            "gender",
            "age",
        ]
    ).copy()

    if usable.empty:
        return pd.DataFrame(
            columns=[
                "subject_id",
                "gender_count",
                "genders",
                "age_count",
                "ages",
                "age_group_count",
                "age_groups",
                "image_count",
                "has_gender_conflict",
                "has_age_conflict",
                "has_age_group_conflict",
            ]
        )

    summary = (
        usable.groupby(
            "subject_id",
            dropna=False,
        )
        .agg(
            gender_count=(
                "gender",
                "nunique",
            ),
            genders=(
                "gender",
                lambda values: "|".join(
                    sorted(
                        set(
                            str(value)
                            for value in values
                            if pd.notna(value)
                        )
                    )
                ),
            ),
            age_count=(
                "age",
                "nunique",
            ),
            ages=(
                "age",
                lambda values: "|".join(
                    str(int(float(value)))
                    for value in sorted(
                        set(
                            float(value)
                            for value in values
                            if pd.notna(value)
                        )
                    )
                ),
            ),
            age_group_count=(
                "age_group",
                "nunique",
            ),
            age_groups=(
                "age_group",
                lambda values: "|".join(
                    sorted(
                        set(
                            str(value)
                            for value in values
                            if pd.notna(value)
                        )
                    )
                ),
            ),
            image_count=(
                "image_name",
                "count",
            ),
        )
        .reset_index()
    )

    summary["has_gender_conflict"] = (
        summary["gender_count"] > 1
    )

    summary["has_age_conflict"] = (
        summary["age_count"] > 1
    )

    summary["has_age_group_conflict"] = (
        summary["age_group_count"] > 1
    )

    conflicts = summary[
        summary[
            [
                "has_gender_conflict",
                "has_age_conflict",
                "has_age_group_conflict",
            ]
        ].any(axis=1)
    ].copy()

    return conflicts.reset_index(drop=True)


def append_excluded_rows(
    excluded_parts: List[pd.DataFrame],
    dataframe: pd.DataFrame,
    mask: pd.Series,
    reason: str,
) -> None:
    """
    Append selected rows to the excluded-row report.
    """

    if not mask.any():
        return

    excluded = dataframe.loc[
        mask
    ].copy()

    excluded["exclusion_reason"] = reason

    excluded_parts.append(
        excluded
    )


def validate_final_metadata(
    dataframe: pd.DataFrame,
) -> None:
    """
    Validate the final cleaned metadata before saving it.
    """

    if dataframe.empty:
        raise RuntimeError(
            "Final metadata is empty after cleaning."
        )

    required_non_null = [
        "image_name",
        "subject_id",
        "gender",
        "age",
        "age_group",
    ]

    missing_counts = dataframe[
        required_non_null
    ].isna().sum()

    if missing_counts.any():
        raise ValueError(
            "Final metadata still contains missing required labels:\n"
            f"{missing_counts[missing_counts > 0]}"
        )

    invalid_genders = sorted(
        set(
            dataframe["gender"]
            .dropna()
            .unique()
        )
        - VALID_GENDERS
    )

    if invalid_genders:
        raise ValueError(
            "Final metadata contains unsupported genders: "
            f"{invalid_genders}"
        )

    invalid_age_groups = sorted(
        set(
            dataframe["age_group"]
            .dropna()
            .unique()
        )
        - VALID_AGE_GROUPS
    )

    if invalid_age_groups:
        raise ValueError(
            "Final metadata contains unsupported age groups: "
            f"{invalid_age_groups}"
        )

    duplicated_names = dataframe[
        "image_name"
    ].duplicated(
        keep=False
    )

    if duplicated_names.any():
        examples = (
            dataframe.loc[
                duplicated_names,
                "image_name",
            ]
            .head(20)
            .tolist()
        )

        raise ValueError(
            "Final metadata contains duplicate image_name rows. "
            f"Examples: {examples}"
        )

    recalculated_age_groups = (
        dataframe["age"]
        .astype(float)
        .map(infer_age_group)
    )

    mismatch_mask = (
        recalculated_age_groups
        != dataframe["age_group"]
    )

    if mismatch_mask.any():
        examples = dataframe.loc[
            mismatch_mask,
            [
                "image_name",
                "age",
                "age_group",
            ],
        ].head(20)

        raise ValueError(
            "Age and age_group values are inconsistent:\n"
            f"{examples.to_string(index=False)}"
        )


def build_cleaning_report(
    original_rows: int,
    merged_rows: int,
    duplicate_rows_removed: int,
    missing_required_removed: int,
    invalid_label_rows_removed: int,
    conflicting_subjects_removed: int,
    conflicting_subject_rows_removed: int,
    final_rows: int,
    final_subjects: int,
    ethnicity_available: int,
    ethnicity_missing: int,
) -> pd.DataFrame:
    """
    Build a machine-readable cleaning report.
    """

    records: List[Dict[str, object]] = [
        {
            "metric": "original_metadata_rows",
            "value": original_rows,
        },
        {
            "metric": "metadata_rows_matched_to_manifest",
            "value": merged_rows,
        },
        {
            "metric": "exact_duplicate_rows_removed",
            "value": duplicate_rows_removed,
        },
        {
            "metric": "rows_missing_required_labels_removed",
            "value": missing_required_removed,
        },
        {
            "metric": "rows_with_invalid_labels_removed",
            "value": invalid_label_rows_removed,
        },
        {
            "metric": "conflicting_subjects_removed",
            "value": conflicting_subjects_removed,
        },
        {
            "metric": "rows_from_conflicting_subjects_removed",
            "value": conflicting_subject_rows_removed,
        },
        {
            "metric": "final_clean_rows",
            "value": final_rows,
        },
        {
            "metric": "final_unique_subjects",
            "value": final_subjects,
        },
        {
            "metric": "final_rows_with_ethnicity",
            "value": ethnicity_available,
        },
        {
            "metric": "final_rows_missing_ethnicity",
            "value": ethnicity_missing,
        },
        {
            "metric": "ethnicity_training_enabled",
            "value": False,
        },
    ]

    return pd.DataFrame(records)


def print_distribution_report(
    dataframe: pd.DataFrame,
) -> None:
    """
    Print class and subject statistics for the final dataset.
    """

    print("\nGender distribution:")
    print(
        dataframe[
            "gender"
        ].value_counts(
            dropna=False
        ).to_string()
    )

    print("\nAge-group distribution:")
    print(
        dataframe[
            "age_group"
        ].value_counts(
            dropna=False
        ).to_string()
    )

    print("\nAge statistics:")
    print(
        dataframe[
            "age"
        ].describe().to_string()
    )

    print("\nImages per subject:")
    subject_counts = (
        dataframe[
            "subject_id"
        ].value_counts()
    )

    print(
        subject_counts.describe().to_string()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2B: clean validated metadata using the "
            "deduplication manifest."
        )
    )

    parser.add_argument(
        "--metadata",
        default=(
            "data/processed/"
            "metadata_validated.csv"
        ),
        help="Validated metadata CSV.",
    )

    parser.add_argument(
        "--manifest",
        default=(
            "data/processed/"
            "duplicate_analysis/"
            "deduplicated_image_manifest.csv"
        ),
        help="Deduplicated image manifest from Phase 2A.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/cleaned",
        help="Directory for Phase 2B outputs.",
    )

    parser.add_argument(
        "--keep-conflicting-subjects",
        action="store_true",
        help=(
            "Keep subjects with conflicting age or gender labels. "
            "Not recommended for research training."
        ),
    )

    parser.add_argument(
        "--keep-missing-labels",
        action="store_true",
        help=(
            "Keep rows missing gender, age or age_group. "
            "These rows will not be trainable."
        ),
    )

    args = parser.parse_args()

    metadata_path = Path(
        args.metadata
    )

    manifest_path = Path(
        args.manifest
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 74)
    print("PHASE 2B — CLEAN METADATA")
    print("=" * 74)
    print(f"Validated metadata : {metadata_path}")
    print(f"Duplicate manifest : {manifest_path}")
    print(f"Output directory   : {output_dir}")
    print("=" * 74)

    metadata = load_metadata(
        metadata_path
    )

    manifest = load_manifest(
        manifest_path
    )

    original_rows = len(
        metadata
    )

    metadata_names = set(
        metadata[
            "image_name"
        ].dropna()
    )

    manifest_names = set(
        manifest[
            "image_name"
        ].dropna()
    )

    metadata_missing_from_manifest = sorted(
        metadata_names
        - manifest_names
    )

    manifest_missing_from_metadata = sorted(
        manifest_names
        - metadata_names
    )

    path_mismatch_report = pd.DataFrame(
        [
            *[
                {
                    "image_name": name,
                    "location": (
                        "metadata_only"
                    ),
                }
                for name in metadata_missing_from_manifest
            ],
            *[
                {
                    "image_name": name,
                    "location": (
                        "manifest_only"
                    ),
                }
                for name in manifest_missing_from_metadata
            ],
        ]
    )

    path_mismatch_path = (
        output_dir
        / "path_mismatch_report.csv"
    )

    path_mismatch_report.to_csv(
        path_mismatch_path,
        index=False,
    )

    manifest_columns = [
        "image_name",
        "keep_image",
    ]

    optional_manifest_columns = [
        "duplicate_group",
        "is_exact_duplicate",
        "sha256",
        "size_bytes",
    ]

    for column in optional_manifest_columns:
        if column in manifest.columns:
            manifest_columns.append(
                column
            )

    merged = metadata.merge(
        manifest[
            manifest_columns
        ],
        on="image_name",
        how="inner",
        validate="one_to_one",
    )

    merged_rows = len(
        merged
    )

    excluded_parts: List[
        pd.DataFrame
    ] = []

    duplicate_mask = (
        merged[
            "keep_image"
        ]
        == False
    )

    append_excluded_rows(
        excluded_parts=excluded_parts,
        dataframe=merged,
        mask=duplicate_mask,
        reason="exact_duplicate",
    )

    working = merged.loc[
        ~duplicate_mask
    ].copy()

    duplicate_rows_removed = int(
        duplicate_mask.sum()
    )

    # Recalculate all age-group labels from numerical ages.
    age_available_mask = working[
        "age"
    ].notna()

    working.loc[
        age_available_mask,
        "age_group",
    ] = (
        working.loc[
            age_available_mask,
            "age",
        ]
        .astype(float)
        .map(infer_age_group)
        .astype("string")
    )

    required_label_columns = [
        "subject_id",
        "gender",
        "age",
        "age_group",
    ]

    missing_required_mask = (
        working[
            required_label_columns
        ]
        .isna()
        .any(axis=1)
    )

    missing_required_count = int(
        missing_required_mask.sum()
    )

    if not args.keep_missing_labels:
        append_excluded_rows(
            excluded_parts=excluded_parts,
            dataframe=working,
            mask=missing_required_mask,
            reason="missing_required_label",
        )

        working = working.loc[
            ~missing_required_mask
        ].copy()

    invalid_gender_mask = (
        working[
            "gender"
        ].notna()
        & ~working[
            "gender"
        ].isin(
            VALID_GENDERS
        )
    )

    invalid_age_group_mask = (
        working[
            "age_group"
        ].notna()
        & ~working[
            "age_group"
        ].isin(
            VALID_AGE_GROUPS
        )
    )

    invalid_age_mask = (
        working[
            "age"
        ].notna()
        & (
            (
                working[
                    "age"
                ] < 0
            )
            | (
                working[
                    "age"
                ] > 120
            )
        )
    )

    invalid_label_mask = (
        invalid_gender_mask
        | invalid_age_group_mask
        | invalid_age_mask
    )

    invalid_label_rows_removed = int(
        invalid_label_mask.sum()
    )

    append_excluded_rows(
        excluded_parts=excluded_parts,
        dataframe=working,
        mask=invalid_label_mask,
        reason="invalid_label",
    )

    working = working.loc[
        ~invalid_label_mask
    ].copy()

    conflict_report = (
        create_subject_conflict_report(
            working
        )
    )

    conflict_report_path = (
        output_dir
        / "subject_label_conflicts.csv"
    )

    conflict_report.to_csv(
        conflict_report_path,
        index=False,
    )

    conflicting_subject_ids = set(
        conflict_report[
            "subject_id"
        ].dropna()
    )

    conflicting_subject_mask = (
        working[
            "subject_id"
        ].isin(
            conflicting_subject_ids
        )
    )

    conflicting_subject_rows_removed = 0

    if (
        conflicting_subject_ids
        and not args.keep_conflicting_subjects
    ):
        conflicting_subject_rows_removed = int(
            conflicting_subject_mask.sum()
        )

        append_excluded_rows(
            excluded_parts=excluded_parts,
            dataframe=working,
            mask=conflicting_subject_mask,
            reason="subject_label_conflict",
        )

        working = working.loc[
            ~conflicting_subject_mask
        ].copy()

    conflicting_subjects_removed = (
        len(conflicting_subject_ids)
        if not args.keep_conflicting_subjects
        else 0
    )

    # Ethnicity remains in metadata but is not a training target.
    working[
        "ethnicity_available"
    ] = working[
        "ethnicity"
    ].notna()

    working[
        "use_for_gender"
    ] = True

    working[
        "use_for_age_regression"
    ] = True

    working[
        "use_for_age_group"
    ] = True

    working[
        "use_for_ethnicity"
    ] = False

    working[
        "training_ready"
    ] = True

    preferred_column_order = [
        "image_name",
        "subject_id",
        "gender",
        "age",
        "age_group",
        "ethnicity",
        "ethnicity_available",
        "use_for_gender",
        "use_for_age_regression",
        "use_for_age_group",
        "use_for_ethnicity",
        "training_ready",
    ]

    remaining_columns = [
        column
        for column in working.columns
        if column not in preferred_column_order
    ]

    working = working[
        preferred_column_order
        + remaining_columns
    ]

    working = working.sort_values(
        [
            "subject_id",
            "image_name",
        ]
    ).reset_index(drop=True)

    validate_final_metadata(
        working
    )

    if excluded_parts:
        excluded_rows = pd.concat(
            excluded_parts,
            ignore_index=True,
            sort=False,
        )
    else:
        excluded_rows = pd.DataFrame(
            columns=list(
                merged.columns
            ) + [
                "exclusion_reason"
            ]
        )

    final_metadata_path = (
        output_dir
        / "metadata_final.csv"
    )

    excluded_rows_path = (
        output_dir
        / "excluded_rows.csv"
    )

    cleaning_report_path = (
        output_dir
        / "cleaning_report.csv"
    )

    final_subject_summary_path = (
        output_dir
        / "final_subject_summary.csv"
    )

    working.to_csv(
        final_metadata_path,
        index=False,
    )

    excluded_rows.to_csv(
        excluded_rows_path,
        index=False,
    )

    final_subject_summary = (
        working.groupby(
            "subject_id"
        )
        .agg(
            gender=(
                "gender",
                "first",
            ),
            age=(
                "age",
                "first",
            ),
            age_group=(
                "age_group",
                "first",
            ),
            image_count=(
                "image_name",
                "count",
            ),
            ethnicity_available=(
                "ethnicity_available",
                "any",
            ),
        )
        .reset_index()
        .sort_values(
            "subject_id"
        )
    )

    final_subject_summary.to_csv(
        final_subject_summary_path,
        index=False,
    )

    ethnicity_available_count = int(
        working[
            "ethnicity"
        ].notna()
        .sum()
    )

    ethnicity_missing_count = int(
        working[
            "ethnicity"
        ].isna()
        .sum()
    )

    cleaning_report = (
        build_cleaning_report(
            original_rows=original_rows,
            merged_rows=merged_rows,
            duplicate_rows_removed=(
                duplicate_rows_removed
            ),
            missing_required_removed=(
                0
                if args.keep_missing_labels
                else missing_required_count
            ),
            invalid_label_rows_removed=(
                invalid_label_rows_removed
            ),
            conflicting_subjects_removed=(
                conflicting_subjects_removed
            ),
            conflicting_subject_rows_removed=(
                conflicting_subject_rows_removed
            ),
            final_rows=len(
                working
            ),
            final_subjects=working[
                "subject_id"
            ].nunique(),
            ethnicity_available=(
                ethnicity_available_count
            ),
            ethnicity_missing=(
                ethnicity_missing_count
            ),
        )
    )

    cleaning_report.to_csv(
        cleaning_report_path,
        index=False,
    )

    print("\n" + "=" * 74)
    print("PHASE 2B CLEANING REPORT")
    print("=" * 74)

    print(
        f"Original metadata rows             : {original_rows}"
    )

    print(
        f"Rows matched to manifest           : {merged_rows}"
    )

    print(
        f"Metadata-only image paths          : "
        f"{len(metadata_missing_from_manifest)}"
    )

    print(
        f"Manifest-only image paths          : "
        f"{len(manifest_missing_from_metadata)}"
    )

    print(
        f"Exact duplicate rows removed       : "
        f"{duplicate_rows_removed}"
    )

    print(
        f"Missing required-label rows found  : "
        f"{missing_required_count}"
    )

    print(
        f"Invalid-label rows removed         : "
        f"{invalid_label_rows_removed}"
    )

    print(
        f"Conflicting subjects detected      : "
        f"{len(conflicting_subject_ids)}"
    )

    print(
        f"Rows from conflicts removed        : "
        f"{conflicting_subject_rows_removed}"
    )

    print(
        f"Final clean rows                   : "
        f"{len(working)}"
    )

    print(
        f"Final unique subjects              : "
        f"{working['subject_id'].nunique()}"
    )

    print(
        f"Rows with ethnicity                : "
        f"{ethnicity_available_count}"
    )

    print(
        f"Rows without ethnicity             : "
        f"{ethnicity_missing_count}"
    )

    print(
        "Ethnicity training enabled         : False"
    )

    print_distribution_report(
        working
    )

    print("\nGenerated files:")

    print(
        f"Final metadata:\n  {final_metadata_path}"
    )

    print(
        f"Excluded rows:\n  {excluded_rows_path}"
    )

    print(
        f"Subject conflicts:\n  {conflict_report_path}"
    )

    print(
        f"Subject summary:\n  {final_subject_summary_path}"
    )

    print(
        f"Cleaning report:\n  {cleaning_report_path}"
    )

    print(
        f"Path mismatch report:\n  {path_mismatch_path}"
    )

    print("=" * 74)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print(
            "\nMetadata cleaning interrupted.",
            file=sys.stderr,
        )

        raise SystemExit(130)

    except Exception as error:
        print(
            f"\nMetadata cleaning failed: {error}",
            file=sys.stderr,
        )

        raise
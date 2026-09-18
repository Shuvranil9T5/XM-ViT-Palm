from __future__ import annotations

from pathlib import Path
import shutil
import pandas as pd

"===================================================="
# FILE PATHS
# ============================================================

# Change this if your CSV file has a different name.
CSV_PATH = Path("data/metadata_ethnicity_fixed.csv")

# Validated output file.
OUTPUT_PATH = Path("data/metadata_validated.csv")

# Backup of the original CSV.
BACKUP_PATH = Path("data/metadata_before_validation.csv")

# Reports generated when problems are found.
INVALID_LABELS_REPORT = Path("data/invalid_ethnicity_labels.csv")
CONFLICT_REPORT = Path("data/ethnicity_subject_conflicts.csv")


# ============================================================
# ETHNICITY LABEL MAPPING
# ============================================================

ETHNICITY_MAP = {
    "asian": 0,
    "black": 1,
    "white": 2,
    "hispanic": 3,
    "middle_eastern": 4,
    "other": 5,
}


# ============================================================
# LABEL NORMALIZATION
# ============================================================

SPELLING_FIXES = {
    # Asian
    "asians": "asian",

    # Black
    "african": "black",
    "africans": "black",
    "african_american": "black",
    "african_americans": "black",
    "blacks": "black",

    # White
    "caucasian": "white",
    "caucasians": "white",
    "whites": "white",

    # Hispanic
    "latino": "hispanic",
    "latina": "hispanic",
    "latinos": "hispanic",
    "latinas": "hispanic",
    "hispanics": "hispanic",

    # Middle Eastern
    "middleeastern": "middle_eastern",
    "middle_east": "middle_eastern",
    "middle_easterns": "middle_eastern",
    "middle-east": "middle_eastern",
    "middle eastern": "middle_eastern",

    # Other
    "others": "other",
    "unknown": "other",
    "mixed": "other",
    "miscellaneous": "other",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def to_bool(series: pd.Series) -> pd.Series:
    """
    Convert common CSV boolean values into proper boolean values.

    Accepted true values:
        True, true, 1, yes, y

    Accepted false values:
        False, false, 0, no, n, empty, NaN
    """

    return (
        series.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "1": True,
                "yes": True,
                "y": True,

                "false": False,
                "0": False,
                "no": False,
                "n": False,
                "nan": False,
                "none": False,
                "": False,
            }
        )
        .fillna(False)
        .astype(bool)
    )


def normalize_ethnicity(value) -> str:
    """
    Normalize one ethnicity value.

    Example conversions:
        Asian           -> asian
        middle eastern  -> middle_eastern
        others          -> other
        Caucasian       -> white
    """

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    if value in {"", "nan", "none", "null"}:
        return ""

    value = value.replace("-", "_")
    value = value.replace(" ", "_")

    while "__" in value:
        value = value.replace("__", "_")

    value = value.strip("_")

    return SPELLING_FIXES.get(value, value)


def normalize_subject_id(value) -> str:
    """
    Normalize participant or subject identifiers.
    """

    if pd.isna(value):
        return ""

    return str(value).strip()


def create_missing_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ethnicity-related columns when they are absent.
    """

    df = df.copy()

    columns_with_defaults = {
        "ethnicity_available": False,
        "use_for_ethnicity": False,
        "ethnicity_label": pd.NA,
    }

    for column, default_value in columns_with_defaults.items():
        if column not in df.columns:
            df[column] = default_value
            print(f"Created missing column: {column}")

    return df


def validate_required_columns(df: pd.DataFrame) -> None:
    """
    Check columns that must already exist in the CSV.
    """

    required_columns = {
        "subject_id",
        "ethnicity",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            "The CSV is missing essential columns:\n"
            f"{sorted(missing_columns)}"
        )


def find_invalid_labels(df: pd.DataFrame) -> list[str]:
    """
    Return ethnicity labels that are not supported by ETHNICITY_MAP.
    """

    non_empty_mask = df["ethnicity"].ne("")

    existing_labels = set(
        df.loc[non_empty_mask, "ethnicity"].unique()
    )

    valid_labels = set(ETHNICITY_MAP.keys())

    return sorted(existing_labels - valid_labels)


def save_invalid_labels_report(
    df: pd.DataFrame,
    invalid_labels: list[str],
) -> None:
    """
    Save unsupported ethnicity labels and their row information.
    """

    report_columns = [
        column
        for column in [
            "image_name",
            "subject_id",
            "ethnicity",
        ]
        if column in df.columns
    ]

    invalid_rows = df[
        df["ethnicity"].isin(invalid_labels)
    ][report_columns].copy()

    invalid_rows.to_csv(
        INVALID_LABELS_REPORT,
        index=False,
    )


def find_subject_conflicts(df: pd.DataFrame) -> list[str]:
    """
    Find subjects assigned more than one ethnicity.
    """

    labeled_rows = df[df["ethnicity_available"]].copy()

    if labeled_rows.empty:
        return []

    subject_counts = (
        labeled_rows.groupby("subject_id")["ethnicity"]
        .nunique()
    )

    conflicting_subjects = subject_counts[
        subject_counts > 1
    ]

    return conflicting_subjects.index.tolist()


def save_conflict_report(
    df: pd.DataFrame,
    conflicting_subjects: list[str],
) -> None:
    """
    Save rows for subjects that have conflicting ethnicity values.
    """

    report_columns = [
        column
        for column in [
            "image_name",
            "subject_id",
            "ethnicity",
            "ethnicity_label",
        ]
        if column in df.columns
    ]

    conflict_rows = (
        df[df["subject_id"].isin(conflicting_subjects)]
        [report_columns]
        .sort_values(["subject_id", "ethnicity"])
    )

    conflict_rows.to_csv(
        CONFLICT_REPORT,
        index=False,
    )


def create_backup() -> None:
    """
    Create a backup of the original CSV.
    """

    BACKUP_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not BACKUP_PATH.exists():
        shutil.copy2(CSV_PATH, BACKUP_PATH)
        print(f"Backup created: {BACKUP_PATH}")
    else:
        print(f"Backup already exists: {BACKUP_PATH}")


# ============================================================
# MAIN FUNCTION
# ============================================================

def main() -> None:
    print("=" * 70)
    print("XM-ViT ETHNICITY DATASET VALIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Check input CSV
    # --------------------------------------------------------

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            "CSV file not found:\n"
            f"{CSV_PATH.resolve()}\n\n"
            "Update CSV_PATH at the top of validate_ethnicity.py."
        )

    print(f"Input CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    print(f"Total rows loaded: {len(df)}")
    print(f"Total columns loaded: {len(df.columns)}")

    validate_required_columns(df)

    df = create_missing_columns(df)

    # --------------------------------------------------------
    # Normalize subject IDs
    # --------------------------------------------------------

    df["subject_id"] = df["subject_id"].apply(
        normalize_subject_id
    )

    missing_subject_mask = df["subject_id"].eq("")

    if missing_subject_mask.any():
        print(
            f"Warning: {int(missing_subject_mask.sum())} rows "
            "have an empty subject_id."
        )

    # --------------------------------------------------------
    # Normalize ethnicity values
    # --------------------------------------------------------

    original_ethnicity = (
        df["ethnicity"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["ethnicity"] = df["ethnicity"].apply(
        normalize_ethnicity
    )

    changed_mask = (
        original_ethnicity.str.lower()
        != df["ethnicity"]
    ) & df["ethnicity"].ne("")

    changed_count = int(changed_mask.sum())

    if changed_count > 0:
        print(
            f"Normalized or corrected ethnicity labels "
            f"in {changed_count} rows."
        )

    # --------------------------------------------------------
    # Validate labels
    # --------------------------------------------------------

    invalid_labels = find_invalid_labels(df)

    if invalid_labels:
        INVALID_LABELS_REPORT.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_invalid_labels_report(
            df,
            invalid_labels,
        )

        print("\nUnsupported ethnicity labels found:")

        for label in invalid_labels:
            count = int(
                (df["ethnicity"] == label).sum()
            )
            print(f"  {label}: {count} rows")

        raise ValueError(
            "\nCorrect the unsupported labels listed in:\n"
            f"{INVALID_LABELS_REPORT}"
        )

    print("All ethnicity labels are valid.")

    # --------------------------------------------------------
    # Set ethnicity availability
    # --------------------------------------------------------

    valid_ethnicity_mask = df["ethnicity"].isin(
        ETHNICITY_MAP.keys()
    )

    df["ethnicity_available"] = valid_ethnicity_mask

    # --------------------------------------------------------
    # Determine rows usable for ethnicity training
    # --------------------------------------------------------

    use_for_ethnicity_mask = valid_ethnicity_mask.copy()

    if "keep_image" in df.columns:
        df["keep_image"] = to_bool(
            df["keep_image"]
        )

        use_for_ethnicity_mask &= df["keep_image"]

    if "is_exact_duplicate" in df.columns:
        df["is_exact_duplicate"] = to_bool(
            df["is_exact_duplicate"]
        )

        use_for_ethnicity_mask &= (
            ~df["is_exact_duplicate"]
        )

    if "status" in df.columns:
        normalized_status = (
            df["status"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        blocked_statuses = {
            "failed",
            "invalid",
            "missing",
            "corrupt",
            "rejected",
            "deleted",
        }

        use_for_ethnicity_mask &= (
            ~normalized_status.isin(blocked_statuses)
        )

    if "image_exists" in df.columns:
        df["image_exists"] = to_bool(
            df["image_exists"]
        )

        use_for_ethnicity_mask &= df["image_exists"]

    df["use_for_ethnicity"] = (
        use_for_ethnicity_mask
    )

    # --------------------------------------------------------
    # Create numeric ethnicity labels
    # --------------------------------------------------------

    df["ethnicity_label"] = (
        df["ethnicity"]
        .map(ETHNICITY_MAP)
        .astype("Int64")
    )

    # --------------------------------------------------------
    # Validate subject consistency
    # --------------------------------------------------------

    conflicting_subjects = find_subject_conflicts(df)

    if conflicting_subjects:
        CONFLICT_REPORT.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_conflict_report(
            df,
            conflicting_subjects,
        )

        print(
            "\nSubjects with multiple ethnicity values:"
        )

        for subject_id in conflicting_subjects[:20]:
            values = sorted(
                df.loc[
                    df["subject_id"] == subject_id,
                    "ethnicity",
                ]
                .dropna()
                .unique()
                .tolist()
            )

            print(
                f"  {subject_id}: {values}"
            )

        if len(conflicting_subjects) > 20:
            print(
                f"  ... and "
                f"{len(conflicting_subjects) - 20} more"
            )

        raise ValueError(
            "\nThe same subject has multiple ethnicity labels.\n"
            f"Review: {CONFLICT_REPORT}"
        )

    print("All subjects have consistent ethnicity labels.")

    # --------------------------------------------------------
    # Create backup
    # --------------------------------------------------------

    create_backup()

    # --------------------------------------------------------
    # Save validated CSV
    # --------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    total_rows = len(df)

    labeled_rows = int(
        df["ethnicity_available"].sum()
    )

    training_rows = int(
        df["use_for_ethnicity"].sum()
    )

    missing_rows = int(
        (~df["ethnicity_available"]).sum()
    )

    unique_subjects = df["subject_id"].nunique()

    usable_subjects = (
        df.loc[df["use_for_ethnicity"]]
        ["subject_id"]
        .nunique()
    )

    image_distribution = (
        df.loc[
            df["use_for_ethnicity"],
            "ethnicity",
        ]
        .value_counts()
        .reindex(
            ETHNICITY_MAP.keys(),
            fill_value=0,
        )
    )

    subject_distribution = (
        df.loc[df["use_for_ethnicity"]]
        .drop_duplicates("subject_id")
        ["ethnicity"]
        .value_counts()
        .reindex(
            ETHNICITY_MAP.keys(),
            fill_value=0,
        )
    )

    print("\n" + "-" * 70)
    print("VALIDATION RESULTS")
    print("-" * 70)

    print(f"Total rows                    : {total_rows}")
    print(f"Rows with ethnicity           : {labeled_rows}")
    print(f"Rows usable for training      : {training_rows}")
    print(f"Rows missing ethnicity        : {missing_rows}")
    print(f"Unique subjects               : {unique_subjects}")
    print(f"Usable ethnicity subjects     : {usable_subjects}")

    print("\nEthnicity image distribution:")
    print(image_distribution)

    print("\nEthnicity subject distribution:")
    print(subject_distribution)

    # --------------------------------------------------------
    # Class coverage warnings
    # --------------------------------------------------------

    zero_image_classes = (
        image_distribution[
            image_distribution == 0
        ]
        .index
        .tolist()
    )

    zero_subject_classes = (
        subject_distribution[
            subject_distribution == 0
        ]
        .index
        .tolist()
    )

    low_subject_classes = {
        label: int(count)
        for label, count in subject_distribution.items()
        if 0 < count < 5
    }

    if zero_image_classes:
        print(
            "\nWarning: these ethnicity classes have "
            "zero usable images:"
        )
        print(zero_image_classes)

    if zero_subject_classes:
        print(
            "\nWarning: these ethnicity classes have "
            "zero usable subjects:"
        )
        print(zero_subject_classes)

    if low_subject_classes:
        print(
            "\nWarning: these classes have fewer than "
            "5 unique subjects:"
        )
        print(low_subject_classes)

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print(f"Validated CSV saved to: {OUTPUT_PATH}")
    print(f"Original CSV backup: {BACKUP_PATH}")
    print("-" * 70)

    if zero_subject_classes:
        print(
            "Validation completed, but ethnicity training "
            "is not recommended because some classes have "
            "no subjects."
        )
    else:
        print(
            "Validation completed successfully. "
            "The CSV can now be used to regenerate splits."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()
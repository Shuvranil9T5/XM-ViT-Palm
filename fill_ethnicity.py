from pathlib import Path
import shutil
import pandas as pd


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

# Change this if your main metadata CSV has a different name.
METADATA_CSV = Path("data/metadata.csv")

# Manual participant-level ethnicity mapping.
ETHNICITY_MAPPING_CSV = Path("data/participant_ethnicity.csv")

# Updated output file.
OUTPUT_CSV = Path("data/metadata_with_ethnicity.csv")

# Backup of the original metadata file.
BACKUP_CSV = Path("data/metadata_before_ethnicity.csv")


# ---------------------------------------------------------
# ALLOWED ETHNICITY LABELS
# ---------------------------------------------------------

ALLOWED_ETHNICITIES = {
    "asian",
    "black",
    "white",
    "hispanic",
}


def normalize_subject_id(value) -> str:
    """
    Convert subject IDs into a clean, consistent string.
    """
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_ethnicity(value) -> str:
    """
    Normalize ethnicity labels to lowercase.
    """
    if pd.isna(value):
        return ""

    return str(value).strip().lower()


def convert_to_boolean(series: pd.Series) -> pd.Series:
    """
    Convert mixed CSV boolean values to proper Python booleans.
    """
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
                "yes": True,
                "no": False,
            }
        )
        .fillna(False)
        .astype(bool)
    )


def validate_files() -> None:
    """
    Confirm that the required input files exist.
    """
    if not METADATA_CSV.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{METADATA_CSV.resolve()}\n\n"
            "Update METADATA_CSV in fill_ethnicity.py."
        )

    if not ETHNICITY_MAPPING_CSV.exists():
        raise FileNotFoundError(
            f"Ethnicity mapping file not found:\n"
            f"{ETHNICITY_MAPPING_CSV.resolve()}\n\n"
            "Create participant_ethnicity.csv first."
        )


def validate_metadata_columns(metadata: pd.DataFrame) -> None:
    """
    Confirm that the metadata contains the required columns.
    """
    required_columns = {
        "subject_id",
        "ethnicity",
        "ethnicity_available",
        "use_for_ethnicity",
    }

    missing_columns = required_columns - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            "The metadata CSV is missing these required columns:\n"
            f"{sorted(missing_columns)}"
        )


def validate_mapping_columns(mapping: pd.DataFrame) -> None:
    """
    Confirm that the mapping file contains required columns.
    """
    required_columns = {"subject_id", "ethnicity"}

    missing_columns = required_columns - set(mapping.columns)

    if missing_columns:
        raise ValueError(
            "participant_ethnicity.csv is missing these columns:\n"
            f"{sorted(missing_columns)}"
        )


def validate_mapping(mapping: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate the participant-to-ethnicity mapping.
    """
    mapping = mapping.copy()

    mapping["subject_id"] = mapping["subject_id"].apply(
        normalize_subject_id
    )

    mapping["ethnicity"] = mapping["ethnicity"].apply(
        normalize_ethnicity
    )

    # Remove completely empty rows.
    mapping = mapping[
        (mapping["subject_id"] != "") &
        (mapping["ethnicity"] != "")
    ].copy()

    # Check unsupported ethnicity labels.
    invalid_labels = sorted(
        set(mapping["ethnicity"]) - ALLOWED_ETHNICITIES
    )

    if invalid_labels:
        raise ValueError(
            "Invalid ethnicity labels found:\n"
            f"{invalid_labels}\n\n"
            "Allowed labels are:\n"
            f"{sorted(ALLOWED_ETHNICITIES)}"
        )

    # Check whether one participant has multiple ethnicity labels.
    conflicting_subjects = (
        mapping.groupby("subject_id")["ethnicity"]
        .nunique()
    )

    conflicting_subjects = conflicting_subjects[
        conflicting_subjects > 1
    ]

    if not conflicting_subjects.empty:
        raise ValueError(
            "Some participants have more than one ethnicity label:\n"
            f"{conflicting_subjects.index.tolist()}"
        )

    # Keep one mapping per participant.
    mapping = mapping.drop_duplicates(
        subset=["subject_id"],
        keep="last",
    )

    return mapping


def main() -> None:
    print("=" * 65)
    print("ETHNICITY METADATA POPULATION")
    print("=" * 65)

    validate_files()

    metadata = pd.read_csv(METADATA_CSV)
    mapping = pd.read_csv(ETHNICITY_MAPPING_CSV)

    validate_metadata_columns(metadata)
    validate_mapping_columns(mapping)

    mapping = validate_mapping(mapping)

    # Normalize participant IDs in main metadata.
    metadata["subject_id"] = metadata["subject_id"].apply(
        normalize_subject_id
    )

    # Preserve existing ethnicity values where present.
    metadata["ethnicity"] = metadata["ethnicity"].apply(
        normalize_ethnicity
    )

    metadata["ethnicity_available"] = convert_to_boolean(
        metadata["ethnicity_available"]
    )

    metadata["use_for_ethnicity"] = convert_to_boolean(
        metadata["use_for_ethnicity"]
    )

    # Create participant -> ethnicity dictionary.
    ethnicity_lookup = dict(
        zip(mapping["subject_id"], mapping["ethnicity"])
    )

    # Find matching rows.
    matched_mask = metadata["subject_id"].isin(
        ethnicity_lookup.keys()
    )

    # Populate ethnicity from subject-level mapping.
    metadata.loc[matched_mask, "ethnicity"] = (
        metadata.loc[matched_mask, "subject_id"]
        .map(ethnicity_lookup)
    )

    # Ethnicity is available only when the value is non-empty.
    ethnicity_present = (
        metadata["ethnicity"].notna() &
        metadata["ethnicity"].astype(str).str.strip().ne("")
    )

    metadata["ethnicity_available"] = ethnicity_present

    # Use rows for ethnicity training only when:
    # 1. ethnicity exists,
    # 2. the image is kept, if keep_image exists,
    # 3. the row is not an exact duplicate, if that column exists.
    use_for_ethnicity = ethnicity_present.copy()

    if "keep_image" in metadata.columns:
        metadata["keep_image"] = convert_to_boolean(
            metadata["keep_image"]
        )
        use_for_ethnicity &= metadata["keep_image"]

    if "is_exact_duplicate" in metadata.columns:
        metadata["is_exact_duplicate"] = convert_to_boolean(
            metadata["is_exact_duplicate"]
        )
        use_for_ethnicity &= ~metadata["is_exact_duplicate"]

    metadata["use_for_ethnicity"] = use_for_ethnicity

    # Save backup before writing output.
    if not BACKUP_CSV.exists():
        shutil.copy2(METADATA_CSV, BACKUP_CSV)
        print(f"Backup created: {BACKUP_CSV}")
    else:
        print(f"Backup already exists: {BACKUP_CSV}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(OUTPUT_CSV, index=False)

    total_rows = len(metadata)
    total_subjects = metadata["subject_id"].nunique()
    mapped_subjects = metadata.loc[
        ethnicity_present, "subject_id"
    ].nunique()
    mapped_rows = int(ethnicity_present.sum())
    training_rows = int(metadata["use_for_ethnicity"].sum())
    missing_rows = int((~ethnicity_present).sum())

    print()
    print("-" * 65)
    print("RESULTS")
    print("-" * 65)
    print(f"Total rows                 : {total_rows}")
    print(f"Total unique subjects      : {total_subjects}")
    print(f"Subjects with ethnicity    : {mapped_subjects}")
    print(f"Rows with ethnicity        : {mapped_rows}")
    print(f"Rows usable for ethnicity  : {training_rows}")
    print(f"Rows still missing         : {missing_rows}")
    print()
    print("Ethnicity distribution:")
    print(
        metadata.loc[
            metadata["ethnicity_available"],
            "ethnicity",
        ].value_counts(dropna=False)
    )
    print()
    print(f"Updated CSV saved to: {OUTPUT_CSV}")
    print("=" * 65)


if __name__ == "__main__":
    main()
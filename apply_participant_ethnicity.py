from pathlib import Path
import shutil
import pandas as pd


INPUT_CSV = Path("data/metadata.csv")
MAPPING_CSV = Path("data/participant_ethnicity.csv")

OUTPUT_CSV = Path("data/metadata_ethnicity_fixed.csv")
BACKUP_CSV = Path("data/metadata_before_subject_ethnicity_fix.csv")


ETHNICITY_MAP = {
    "asian": 0,
    "black": 1,
    "white": 2,
    "hispanic": 3,
    "middle_eastern": 4,
    "other": 5,
}


def normalize_ethnicity(value) -> str:
    if pd.isna(value):
        return ""

    value = (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    fixes = {
        "others": "other",
        "asians": "asian",
        "blacks": "black",
        "whites": "white",
        "hispanics": "hispanic",
        "middleeastern": "middle_eastern",
        "middle_east": "middle_eastern",
        "caucasian": "white",
        "african": "black",
        "latino": "hispanic",
        "latina": "hispanic",
    }

    return fixes.get(value, value)


def to_bool(series: pd.Series) -> pd.Series:
    return (
        series.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


def main() -> None:
    print("=" * 70)
    print("APPLY PARTICIPANT-LEVEL ETHNICITY MAPPING")
    print("=" * 70)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Metadata not found: {INPUT_CSV.resolve()}"
        )

    if not MAPPING_CSV.exists():
        raise FileNotFoundError(
            f"Mapping file not found: {MAPPING_CSV.resolve()}"
        )

    df = pd.read_csv(INPUT_CSV)
    mapping = pd.read_csv(MAPPING_CSV)

    required_metadata = {"subject_id", "ethnicity"}
    required_mapping = {"subject_id", "ethnicity"}

    missing_metadata = required_metadata - set(df.columns)
    missing_mapping = required_mapping - set(mapping.columns)

    if missing_metadata:
        raise ValueError(
            f"Metadata missing columns: {sorted(missing_metadata)}"
        )

    if missing_mapping:
        raise ValueError(
            f"Mapping missing columns: {sorted(missing_mapping)}"
        )

    df["subject_id"] = (
        df["subject_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    mapping["subject_id"] = (
        mapping["subject_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    mapping["ethnicity"] = mapping["ethnicity"].apply(
        normalize_ethnicity
    )

    # Do not allow empty participant labels.
    empty_mapping = mapping[
        mapping["ethnicity"].eq("")
    ]

    if not empty_mapping.empty:
        print("\nSubjects still missing ethnicity:")

        columns = [
            column
            for column in [
                "subject_id",
                "labels_found",
                "status",
            ]
            if column in empty_mapping.columns
        ]

        print(
            empty_mapping[columns]
            .head(30)
            .to_string(index=False)
        )

        raise ValueError(
            "Fill every empty ethnicity in "
            "data/participant_ethnicity.csv first."
        )

    invalid_mapping = mapping[
        ~mapping["ethnicity"].isin(ETHNICITY_MAP)
    ]

    if not invalid_mapping.empty:
        print("\nInvalid ethnicity values:")
        print(
            invalid_mapping[
                ["subject_id", "ethnicity"]
            ].to_string(index=False)
        )

        raise ValueError(
            f"Allowed labels: {list(ETHNICITY_MAP.keys())}"
        )

    duplicate_subjects = (
        mapping.groupby("subject_id")["ethnicity"]
        .nunique()
    )

    duplicate_subjects = duplicate_subjects[
        duplicate_subjects > 1
    ]

    if not duplicate_subjects.empty:
        raise ValueError(
            "Mapping contains duplicate conflicting subjects: "
            f"{duplicate_subjects.index.tolist()}"
        )

    mapping = mapping.drop_duplicates(
        subset="subject_id",
        keep="last",
    )

    mapping_dict = dict(
        zip(
            mapping["subject_id"],
            mapping["ethnicity"],
        )
    )

    metadata_subjects = set(df["subject_id"])
    mapping_subjects = set(mapping_dict)

    missing_subjects = sorted(
        metadata_subjects - mapping_subjects
    )

    missing_subjects = [
        subject
        for subject in missing_subjects
        if subject
    ]

    if missing_subjects:
        print(
            f"\nSubjects absent from mapping: "
            f"{len(missing_subjects)}"
        )

        print(missing_subjects[:30])

        raise ValueError(
            "The participant mapping does not cover "
            "every metadata subject."
        )

    # Replace all image-level ethnicity values.
    df["ethnicity"] = df["subject_id"].map(
        mapping_dict
    )

    df["ethnicity_available"] = df[
        "ethnicity"
    ].isin(ETHNICITY_MAP)

    use_for_ethnicity = df[
        "ethnicity_available"
    ].copy()

    if "keep_image" in df.columns:
        df["keep_image"] = to_bool(
            df["keep_image"]
        )
        use_for_ethnicity &= df["keep_image"]

    if "is_exact_duplicate" in df.columns:
        df["is_exact_duplicate"] = to_bool(
            df["is_exact_duplicate"]
        )
        use_for_ethnicity &= ~df["is_exact_duplicate"]

    if "status" in df.columns:
        status = (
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

        use_for_ethnicity &= ~status.isin(
            blocked_statuses
        )

    df["use_for_ethnicity"] = use_for_ethnicity

    df["ethnicity_label"] = (
        df["ethnicity"]
        .map(ETHNICITY_MAP)
        .astype("Int64")
    )

    # Final subject consistency check.
    remaining_conflicts = (
        df.groupby("subject_id")["ethnicity"]
        .nunique()
    )

    remaining_conflicts = remaining_conflicts[
        remaining_conflicts > 1
    ]

    if not remaining_conflicts.empty:
        raise RuntimeError(
            "Conflicts remain unexpectedly: "
            f"{remaining_conflicts.index.tolist()}"
        )

    if not BACKUP_CSV.exists():
        shutil.copy2(
            INPUT_CSV,
            BACKUP_CSV,
        )

        print(f"Backup created: {BACKUP_CSV}")

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\nEthnicity image distribution:")
    print(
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

    print("\nEthnicity subject distribution:")
    print(
        df.drop_duplicates("subject_id")
        ["ethnicity"]
        .value_counts()
        .reindex(
            ETHNICITY_MAP.keys(),
            fill_value=0,
        )
    )

    print(
        f"\nCorrected metadata saved to:\n{OUTPUT_CSV}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
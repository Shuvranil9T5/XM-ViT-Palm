from pathlib import Path
import pandas as pd


INPUT_CSV = Path("data/metadata.csv")
RESOLUTION_CSV = Path("data/ethnicity_conflict_resolutions.csv")
OUTPUT_CSV = Path("data/metadata_conflicts_fixed.csv")


ETHNICITY_MAP = {
    "asian": 0,
    "black": 1,
    "white": 2,
    "hispanic": 3,
    "middle_eastern": 4,
    "other": 5,
}


def to_bool(series: pd.Series) -> pd.Series:
    return (
        series.fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
    )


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


def main() -> None:
    print("=" * 70)
    print("APPLY MANUAL ETHNICITY CONFLICT RESOLUTIONS")
    print("=" * 70)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Main metadata file not found: {INPUT_CSV.resolve()}"
        )

    if not RESOLUTION_CSV.exists():
        raise FileNotFoundError(
            f"Resolution file not found: {RESOLUTION_CSV.resolve()}"
        )

    df = pd.read_csv(INPUT_CSV)
    resolutions = pd.read_csv(RESOLUTION_CSV)

    required_metadata = {"subject_id", "ethnicity"}
    missing_metadata = required_metadata - set(df.columns)

    if missing_metadata:
        raise ValueError(
            f"Metadata is missing columns: {sorted(missing_metadata)}"
        )

    required_resolution = {
        "subject_id",
        "selected_ethnicity",
    }

    missing_resolution = required_resolution - set(resolutions.columns)

    if missing_resolution:
        raise ValueError(
            "Resolution file is missing columns: "
            f"{sorted(missing_resolution)}"
        )

    df["subject_id"] = (
        df["subject_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["ethnicity"] = df["ethnicity"].apply(
        normalize_ethnicity
    )

    resolutions["subject_id"] = (
        resolutions["subject_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    resolutions["selected_ethnicity"] = (
        resolutions["selected_ethnicity"]
        .apply(normalize_ethnicity)
    )

    unresolved = resolutions[
        resolutions["selected_ethnicity"].eq("")
    ]

    if not unresolved.empty:
        print("\nThese subjects still have no selected ethnicity:")
        print(
            unresolved[
                ["subject_id", "labels_found"]
            ].to_string(index=False)
        )

        raise ValueError(
            "Fill selected_ethnicity for every conflicting subject."
        )

    invalid = resolutions[
        ~resolutions["selected_ethnicity"].isin(
            ETHNICITY_MAP
        )
    ]

    if not invalid.empty:
        print("\nInvalid manual ethnicity selections:")
        print(
            invalid[
                ["subject_id", "selected_ethnicity"]
            ].to_string(index=False)
        )

        raise ValueError(
            "Use only: "
            f"{list(ETHNICITY_MAP.keys())}"
        )

    duplicate_resolutions = (
        resolutions.groupby("subject_id")[
            "selected_ethnicity"
        ]
        .nunique()
    )

    duplicate_resolutions = duplicate_resolutions[
        duplicate_resolutions > 1
    ]

    if not duplicate_resolutions.empty:
        raise ValueError(
            "Some subjects have more than one manual resolution: "
            f"{duplicate_resolutions.index.tolist()}"
        )

    resolutions = resolutions.drop_duplicates(
        subset=["subject_id"],
        keep="last",
    )

    resolution_map = dict(
        zip(
            resolutions["subject_id"],
            resolutions["selected_ethnicity"],
        )
    )

    matched_rows = df["subject_id"].isin(
        resolution_map
    )

    df.loc[matched_rows, "ethnicity"] = (
        df.loc[matched_rows, "subject_id"]
        .map(resolution_map)
    )

    print(
        f"Resolved subjects: {len(resolution_map)}"
    )
    print(
        f"Updated image rows: {int(matched_rows.sum())}"
    )

    # Verify that conflicts are gone.
    labeled = df[df["ethnicity"].isin(ETHNICITY_MAP)]

    remaining_conflicts = (
        labeled.groupby("subject_id")["ethnicity"]
        .nunique()
    )

    remaining_conflicts = remaining_conflicts[
        remaining_conflicts > 1
    ]

    if not remaining_conflicts.empty:
        raise ValueError(
            "Conflicts still remain for subjects: "
            f"{remaining_conflicts.index.tolist()}"
        )

    valid_ethnicity = df["ethnicity"].isin(
        ETHNICITY_MAP
    )

    df["ethnicity_available"] = valid_ethnicity

    use_for_ethnicity = valid_ethnicity.copy()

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

        blocked = {
            "failed",
            "invalid",
            "missing",
            "corrupt",
            "rejected",
            "deleted",
        }

        use_for_ethnicity &= ~status.isin(blocked)

    df["use_for_ethnicity"] = use_for_ethnicity

    df["ethnicity_label"] = (
        df["ethnicity"]
        .map(ETHNICITY_MAP)
        .astype("Int64")
    )

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\nEthnicity distribution:")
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

    print(
        f"\nCorrected CSV saved to: {OUTPUT_CSV}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
    
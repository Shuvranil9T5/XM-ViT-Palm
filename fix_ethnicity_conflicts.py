from pathlib import Path
import pandas as pd


INPUT_CSV = Path("data/metadata.csv")
OUTPUT_CSV = Path("data/metadata_conflicts_fixed.csv")
CONFLICT_REPORT = Path("data/ethnicity_subject_conflicts.csv")
RESOLUTION_REPORT = Path("data/ethnicity_conflict_resolutions.csv")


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

    value = str(value).strip().lower()
    value = value.replace("-", "_").replace(" ", "_")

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
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_CSV.resolve()}"
        )

    df = pd.read_csv(INPUT_CSV)

    required = {"subject_id", "ethnicity"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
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

    invalid = sorted(
        set(df.loc[df["ethnicity"].ne(""), "ethnicity"])
        - set(ETHNICITY_MAP)
    )

    if invalid:
        raise ValueError(
            f"Invalid ethnicity labels remain: {invalid}"
        )

    labeled = df[df["ethnicity"].ne("")].copy()

    conflict_counts = (
        labeled.groupby("subject_id")["ethnicity"]
        .nunique()
    )

    conflict_ids = conflict_counts[
        conflict_counts > 1
    ].index.tolist()

    print(f"Conflicting subjects found: {len(conflict_ids)}")

    if not conflict_ids:
        print("No conflicts found.")
        df.to_csv(OUTPUT_CSV, index=False)
        print(f"Saved: {OUTPUT_CSV}")
        return

    conflict_rows = (
        df[df["subject_id"].isin(conflict_ids)]
        .sort_values(["subject_id", "ethnicity"])
    )

    conflict_rows.to_csv(
        CONFLICT_REPORT,
        index=False,
    )

    resolutions = []

    for subject_id in conflict_ids:
        subject_rows = df[
            (df["subject_id"] == subject_id)
            & df["ethnicity"].ne("")
        ]

        counts = subject_rows["ethnicity"].value_counts()

        selected_ethnicity = counts.index[0]
        selected_count = int(counts.iloc[0])

        tied_labels = counts[
            counts == selected_count
        ].index.tolist()

        if len(tied_labels) > 1:
            selected_ethnicity = ""
            resolution_method = "manual_review_required"
        else:
            resolution_method = "majority_label"

            df.loc[
                df["subject_id"] == subject_id,
                "ethnicity",
            ] = selected_ethnicity

        resolutions.append(
            {
                "subject_id": subject_id,
                "labels_found": " | ".join(
                    f"{label}:{int(count)}"
                    for label, count in counts.items()
                ),
                "selected_ethnicity": selected_ethnicity,
                "resolution_method": resolution_method,
            }
        )

    resolution_df = pd.DataFrame(resolutions)

    resolution_df.to_csv(
        RESOLUTION_REPORT,
        index=False,
    )

    unresolved = resolution_df[
        resolution_df["resolution_method"]
        == "manual_review_required"
    ]

    if not unresolved.empty:
        print(
            "\nSome subjects have tied ethnicity labels and "
            "require manual correction:"
        )

        print(
            unresolved[
                [
                    "subject_id",
                    "labels_found",
                ]
            ].to_string(index=False)
        )

        print(
            f"\nReview: {RESOLUTION_REPORT}"
        )

        raise ValueError(
            "Tied conflicts remain. Correct them manually "
            "before validation."
        )

    # Create or update ethnicity helper columns.
    df["ethnicity_available"] = df["ethnicity"].isin(
        ETHNICITY_MAP
    )

    df["use_for_ethnicity"] = df[
        "ethnicity_available"
    ]

    if "keep_image" in df.columns:
        keep_image = (
            df["keep_image"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes"})
        )

        df["use_for_ethnicity"] &= keep_image

    if "is_exact_duplicate" in df.columns:
        is_duplicate = (
            df["is_exact_duplicate"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "1", "yes"})
        )

        df["use_for_ethnicity"] &= ~is_duplicate

    df["ethnicity_label"] = (
        df["ethnicity"]
        .map(ETHNICITY_MAP)
        .astype("Int64")
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\nAll non-tied conflicts were resolved.")
    print(f"Resolution report: {RESOLUTION_REPORT}")
    print(f"Corrected CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
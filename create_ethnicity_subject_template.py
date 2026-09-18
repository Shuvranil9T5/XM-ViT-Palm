from pathlib import Path
import pandas as pd


INPUT_CSV = Path("data/metadata.csv")
OUTPUT_CSV = Path("data/participant_ethnicity.csv")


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

    rows = []

    for subject_id, group in df.groupby("subject_id"):
        labels = (
            group.loc[
                group["ethnicity"].isin(ETHNICITY_MAP),
                "ethnicity",
            ]
            .value_counts()
        )

        labels_found = " | ".join(
            f"{label}:{int(count)}"
            for label, count in labels.items()
        )

        if len(labels) == 1:
            selected = labels.index[0]
            status = "consistent"

        elif len(labels) == 0:
            selected = ""
            status = "missing"

        else:
            selected = ""
            status = "conflict_manual_review"

        rows.append(
            {
                "subject_id": subject_id,
                "ethnicity": selected,
                "labels_found": labels_found,
                "status": status,
            }
        )

    template = pd.DataFrame(rows)

    template = template.sort_values(
        "subject_id"
    ).reset_index(drop=True)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    template.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("=" * 70)
    print("PARTICIPANT ETHNICITY TEMPLATE CREATED")
    print("=" * 70)
    print(f"Total subjects : {len(template)}")

    print("\nStatus counts:")
    print(template["status"].value_counts())

    print(
        f"\nOpen and correct this file:\n{OUTPUT_CSV}"
    )

    print(
        "\nFor rows marked conflict_manual_review, "
        "enter one correct ethnicity in the ethnicity column."
    )


if __name__ == "__main__":
    main()
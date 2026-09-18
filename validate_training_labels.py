from __future__ import annotations

import pandas as pd

from utils.config import load_config


def inspect_column(
    dataframe: pd.DataFrame,
    column: str,
    expected_classes: int | None = None,
) -> None:
    print(f"\n{column}")
    print("-" * 60)

    if column not in dataframe.columns:
        print(f"❌ Missing column: {column}")
        return

    values = dataframe[column]

    print("Total rows       :", len(values))
    print("Missing values   :", int(values.isna().sum()))
    print("Unique values    :", sorted(values.dropna().unique().tolist()))
    print("Value counts:")
    print(values.value_counts(dropna=False).sort_index())

    if expected_classes is not None:
        numeric_values = pd.to_numeric(
            values,
            errors="coerce",
        ).dropna()

        invalid = numeric_values[
            (numeric_values < 0)
            | (numeric_values >= expected_classes)
        ]

        if len(invalid) > 0:
            print(
                f"❌ Found {len(invalid)} labels outside the valid range "
                f"0–{expected_classes - 1}"
            )
            print("Invalid values:", sorted(invalid.unique().tolist()))
        else:
            print(
                f"✅ All encoded labels are inside "
                f"0–{expected_classes - 1}"
            )


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    csv_path = data_cfg["train_csv"]
    dataframe = pd.read_csv(csv_path)

    print("=" * 70)
    print("TRAINING LABEL VALIDATION")
    print("=" * 70)
    print("CSV:", csv_path)
    print("Rows:", len(dataframe))

    inspect_column(
        dataframe,
        "gender",
        model_cfg["gender_classes"],
    )

    inspect_column(
        dataframe,
        "age_group",
        model_cfg["age_group_classes"],
    )

    inspect_column(
        dataframe,
        "ethnicity",
        model_cfg["ethnicity_classes"],
    )

    inspect_column(
        dataframe,
        "age",
    )

    print("\n" + "=" * 70)
    print("Model task dimensions")
    print("=" * 70)
    print("Gender classes    :", model_cfg["gender_classes"])
    print("Age-group classes :", model_cfg["age_group_classes"])
    print("Ethnicity classes :", model_cfg["ethnicity_classes"])


if __name__ == "__main__":
    main()
    
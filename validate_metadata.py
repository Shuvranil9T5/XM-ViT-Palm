from __future__ import annotations

from pathlib import Path
import argparse
import re

import pandas as pd


REQUIRED_COLUMNS = [
    "image_name",
    "subject_id",
    "gender",
    "age",
    "age_group",
    "ethnicity",
]

VALID_GENDERS = {
    "male",
    "female",
}

VALID_AGE_GROUPS = {
    "0-17",
    "18-25",
    "26-35",
    "36-45",
    "46-55",
    "56+",
}


def infer_age_group(age: float) -> str:
    """Convert numerical age into an age-group label."""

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


def normalize_text_column(series: pd.Series) -> pd.Series:
    """Normalize text columns while preserving missing values."""

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    return normalized.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "none": pd.NA,
            "null": pd.NA,
            "<na>": pd.NA,
        }
    )


def normalize_identifier_column(series: pd.Series) -> pd.Series:
    """
    Normalize identifier columns without converting their values
    to lowercase.
    """

    normalized = (
        series.astype("string")
        .str.strip()
    )

    return normalized.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "none": pd.NA,
            "null": pd.NA,
            "<NA>": pd.NA,
        }
    )


def normalize_gender(value: object) -> object:
    """Normalize gender labels."""

    if pd.isna(value):
        return pd.NA

    normalized = str(value).strip().lower()

    mappings = {
        "m": "male",
        "male": "male",
        "man": "male",
        "f": "female",
        "female": "female",
        "woman": "female",
    }

    return mappings.get(normalized, normalized)


def parse_primary_filename(image_name: str) -> dict:
    """
    Parse multiple filename formats used in the palm dataset.

    Supported examples:
        S3-P16-M-22-1.jpg
        S1-P101-M- 67-1.jpg
        S1-P101-M-67- 2 copy.jpg
        S1-P103-F-24- (1).jpg
        S1-P125-M-9 (1).jpg
        S2-P118F-6- (1).jpg
        S2-P145-MM-26- (1).jpg
        S2-P147-FF-12- (1).jpg
        S3-P60-M12-5.jpg
        S1-P66-M-13--2.jpg
        S1-P71-M-14-4-.jpg
        left_hand_back_cam_1(2).jpg
    """

    stem = Path(str(image_name)).stem.strip()

    # =========================================================
    # STEP 1: Normalize malformed filenames
    # =========================================================

    # Remove invisible Unicode direction marks.
    unicode_marks = [
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u200e",
        "\u200f",
    ]

    for mark in unicode_marks:
        stem = stem.replace(mark, "")

    stem = stem.strip()

    # Remove suffixes such as:
    # " copy"
    # " copy 2"
    stem = re.sub(
        r"\s+copy(?:\s+\d+)?$",
        "",
        stem,
        flags=re.IGNORECASE,
    )

    # Collapse repeated spaces.
    stem = re.sub(
        r"\s+",
        " ",
        stem,
    ).strip()

    # Normalize spaces around hyphens.
    stem = re.sub(
        r"\s*-\s*",
        "-",
        stem,
    )

    # Replace repeated hyphens:
    # 13--2 -> 13-2
    stem = re.sub(
        r"-{2,}",
        "-",
        stem,
    )

    # Remove an unnecessary final hyphen:
    # S1-P71-M-14-4- -> S1-P71-M-14-4
    stem = stem.rstrip("-").strip()

    # Normalize duplicate gender characters:
    # MM -> M
    # FF -> F
    stem = re.sub(
        r"-MM-",
        "-M-",
        stem,
        flags=re.IGNORECASE,
    )

    stem = re.sub(
        r"-FF-",
        "-F-",
        stem,
        flags=re.IGNORECASE,
    )

    # Fix missing dash between participant and gender:
    # P118F -> P118-F
    stem = re.sub(
        r"(P\d+)([MF])",
        r"\1-\2",
        stem,
        flags=re.IGNORECASE,
    )

    # Fix missing dash between gender and age:
    # M12 -> M-12
    # F24 -> F-24
    stem = re.sub(
        r"([MF])(\d+)",
        r"\1-\2",
        stem,
        flags=re.IGNORECASE,
    )

    # Remove an extra hyphen before the final sample:
    # S3-P129-F-9-(5)- -> handled after rstrip
    stem = stem.strip()

    # =========================================================
    # STEP 2: Parse the main S-P-Gender-Age-Sample format
    # =========================================================

    pattern = re.compile(
        r"^"
        r"S(?P<set_id>\d+)"
        r"-P(?P<participant_id>\d+)"
        r"-(?P<gender>[MF])"
        r"-(?P<age>\d+)"
        r"(?:-|\s+)"
        r"\(?\s*(?P<sample_id>\d+)\s*\)?"
        r"$",
        flags=re.IGNORECASE,
    )

    match = pattern.fullmatch(stem)

    if match:
        set_id = int(
            match.group("set_id")
        )

        participant_id = int(
            match.group("participant_id")
        )

        gender_code = (
            match.group("gender")
            .strip()
            .upper()
        )

        age = int(
            match.group("age")
        )

        sample_id = int(
            match.group("sample_id")
        )

        gender = (
            "male"
            if gender_code == "M"
            else "female"
        )

        return {
            "parsed": True,
            "subject_id": (
                f"S{set_id:02d}_P{participant_id:03d}"
            ),
            "set_id": set_id,
            "participant_id": participant_id,
            "gender": gender,
            "age": age,
            "age_group": infer_age_group(age),
            "sample_id": sample_id,
        }

    # =========================================================
    # STEP 3: Parse legacy camera filenames
    # =========================================================

    legacy_match = re.search(
        r"\((\d+)\)$",
        stem,
    )

    if legacy_match:
        participant_id = int(
            legacy_match.group(1)
        )

        return {
            "parsed": True,
            "subject_id": (
                f"legacy_subject_{participant_id:03d}"
            ),
            "set_id": 0,
            "participant_id": participant_id,
            "gender": pd.NA,
            "age": pd.NA,
            "age_group": pd.NA,
            "sample_id": pd.NA,
        }

    # Filename could not be parsed.
    return {
        "parsed": False,
        "subject_id": pd.NA,
        "set_id": pd.NA,
        "participant_id": pd.NA,
        "gender": pd.NA,
        "age": pd.NA,
        "age_group": pd.NA,
        "sample_id": pd.NA,
    }


def append_conflict(
    conflicts: list[dict],
    row_index: int,
    image_name: object,
    field: str,
    existing_value: object,
    parsed_value: object,
) -> None:
    """Append one metadata conflict record."""

    conflicts.append(
        {
            "row_index": row_index,
            "image_name": image_name,
            "field": field,
            "existing_value": existing_value,
            "parsed_value": parsed_value,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and repair XM-ViT metadata."
    )

    parser.add_argument(
        "--input",
        default="data/processed/processed_metadata.csv",
        help="Input processed metadata CSV.",
    )

    parser.add_argument(
        "--output",
        default="data/processed/metadata_validated.csv",
        help="Output validated metadata CSV.",
    )

    parser.add_argument(
        "--unknown-output",
        default="data/processed/unknown_filenames.csv",
        help="CSV containing filenames that could not be parsed.",
    )

    parser.add_argument(
        "--conflict-output",
        default="data/processed/metadata_conflicts.csv",
        help="CSV containing filename and metadata conflicts.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    unknown_output_path = Path(args.unknown_output)
    conflict_output_path = Path(args.conflict_output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # ---------------------------------------------------------
    # Normalize existing columns with explicit dtypes.
    # ---------------------------------------------------------

    df["image_name"] = normalize_identifier_column(
        df["image_name"]
    )

    df["subject_id"] = normalize_identifier_column(
        df["subject_id"]
    )

    df["gender"] = normalize_text_column(
        df["gender"]
    ).map(
        normalize_gender
    ).astype("string")

    df["age_group"] = normalize_text_column(
        df["age_group"]
    ).astype("string")

    df["ethnicity"] = normalize_text_column(
        df["ethnicity"]
    ).astype("string")

    df["age"] = pd.to_numeric(
        df["age"],
        errors="coerce",
    ).astype("Float64")

    # ---------------------------------------------------------
    # Parse filenames.
    # ---------------------------------------------------------

    parsed_records = [
        parse_primary_filename(image_name)
        for image_name in df["image_name"]
    ]

    parsed_df = pd.DataFrame(
        parsed_records,
        index=df.index,
    )

    parsed_df["parsed"] = (
        parsed_df["parsed"]
        .fillna(False)
        .astype(bool)
    )

    parsed_df["subject_id"] = (
        parsed_df["subject_id"]
        .astype("string")
    )

    parsed_df["gender"] = (
        parsed_df["gender"]
        .astype("string")
    )

    parsed_df["age_group"] = (
        parsed_df["age_group"]
        .astype("string")
    )

    parsed_df["age"] = pd.to_numeric(
        parsed_df["age"],
        errors="coerce",
    ).astype("Float64")

    for column in [
        "set_id",
        "participant_id",
        "sample_id",
    ]:
        parsed_df[column] = pd.to_numeric(
            parsed_df[column],
            errors="coerce",
        ).astype("Int64")

    parsed_mask = parsed_df["parsed"]

    # ---------------------------------------------------------
    # Detect conflicts before filling missing values.
    # ---------------------------------------------------------

    conflicts: list[dict] = []

    for index in df.index:
        if not parsed_mask.loc[index]:
            continue

        image_name = df.at[index, "image_name"]

        comparisons = [
            (
                "subject_id",
                df.at[index, "subject_id"],
                parsed_df.at[index, "subject_id"],
            ),
            (
                "gender",
                df.at[index, "gender"],
                parsed_df.at[index, "gender"],
            ),
            (
                "age",
                df.at[index, "age"],
                parsed_df.at[index, "age"],
            ),
            (
                "age_group",
                df.at[index, "age_group"],
                parsed_df.at[index, "age_group"],
            ),
        ]

        for field, existing_value, parsed_value in comparisons:
            if pd.isna(existing_value) or pd.isna(parsed_value):
                continue

            if field == "age":
                values_match = (
                    float(existing_value)
                    == float(parsed_value)
                )
            else:
                values_match = (
                    str(existing_value).strip()
                    == str(parsed_value).strip()
                )

            if not values_match:
                append_conflict(
                    conflicts=conflicts,
                    row_index=int(index),
                    image_name=image_name,
                    field=field,
                    existing_value=existing_value,
                    parsed_value=parsed_value,
                )

    # ---------------------------------------------------------
    # Fill string fields safely.
    # ---------------------------------------------------------

    for column in [
        "subject_id",
        "gender",
        "age_group",
    ]:
        parsed_values = parsed_df[column].astype("string")

        fill_mask = (
            df[column].isna()
            & parsed_mask
            & parsed_values.notna()
        )

        df.loc[
            fill_mask,
            column,
        ] = parsed_values.loc[
            fill_mask
        ]

    # ---------------------------------------------------------
    # Fill numerical age safely.
    # ---------------------------------------------------------

    parsed_age = parsed_df["age"].astype("Float64")

    age_fill_mask = (
        df["age"].isna()
        & parsed_mask
        & parsed_age.notna()
    )

    df.loc[
        age_fill_mask,
        "age",
    ] = parsed_age.loc[
        age_fill_mask
    ]

    # ---------------------------------------------------------
    # Create or normalize numeric identifier columns.
    # ---------------------------------------------------------

    for column in [
        "set_id",
        "participant_id",
        "sample_id",
    ]:
        if column not in df.columns:
            df[column] = pd.Series(
                pd.NA,
                index=df.index,
                dtype="Int64",
            )
        else:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            ).astype("Int64")

        parsed_numeric = parsed_df[column].astype(
            "Int64"
        )

        fill_mask = (
            df[column].isna()
            & parsed_mask
            & parsed_numeric.notna()
        )

        df.loc[
            fill_mask,
            column,
        ] = parsed_numeric.loc[
            fill_mask
        ]

    df["filename_parsed"] = parsed_mask.astype(bool)

    # ---------------------------------------------------------
    # Recalculate age groups from numerical age.
    # ---------------------------------------------------------

    age_available_mask = df["age"].notna()

    calculated_age_groups = (
        df.loc[
            age_available_mask,
            "age",
        ]
        .astype(float)
        .map(infer_age_group)
        .astype("string")
    )

    df.loc[
        age_available_mask,
        "age_group",
    ] = calculated_age_groups

    # Restore desired string dtypes after assignments.
    df["subject_id"] = df["subject_id"].astype(
        "string"
    )

    df["gender"] = df["gender"].astype(
        "string"
    )

    df["age_group"] = df["age_group"].astype(
        "string"
    )

    df["ethnicity"] = df["ethnicity"].astype(
        "string"
    )

    # ---------------------------------------------------------
    # Validate supported labels.
    # ---------------------------------------------------------

    unknown_gender_mask = (
        df["gender"].notna()
        & ~df["gender"].isin(VALID_GENDERS)
    )

    unknown_age_group_mask = (
        df["age_group"].notna()
        & ~df["age_group"].isin(
            VALID_AGE_GROUPS
        )
    )

    if unknown_gender_mask.any():
        print(
            "\nWarning: unsupported gender labels:"
        )
        print(
            df.loc[
                unknown_gender_mask,
                "gender",
            ].value_counts()
        )

    if unknown_age_group_mask.any():
        print(
            "\nWarning: unsupported age-group labels:"
        )
        print(
            df.loc[
                unknown_age_group_mask,
                "age_group",
            ].value_counts()
        )

    # ---------------------------------------------------------
    # Detect duplicate metadata image names.
    # ---------------------------------------------------------

    duplicated_paths = df[
        "image_name"
    ].duplicated(
        keep=False
    )

    if duplicated_paths.any():
        duplicate_path = (
            output_path.parent
            / "duplicate_image_names.csv"
        )

        (
            df.loc[duplicated_paths]
            .sort_values("image_name")
            .to_csv(
                duplicate_path,
                index=False,
            )
        )

        print(
            "\nDuplicate image rows saved to: "
            f"{duplicate_path}"
        )

    # ---------------------------------------------------------
    # Prepare output tables.
    # ---------------------------------------------------------

    unknown_df = df.loc[
        ~df["filename_parsed"]
    ].copy()

    conflict_columns = [
        "row_index",
        "image_name",
        "field",
        "existing_value",
        "parsed_value",
    ]

    conflicts_df = pd.DataFrame(
        conflicts,
        columns=conflict_columns,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    unknown_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conflict_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    unknown_df.to_csv(
        unknown_output_path,
        index=False,
    )

    conflicts_df.to_csv(
        conflict_output_path,
        index=False,
    )

    # ---------------------------------------------------------
    # Print validation report.
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("METADATA VALIDATION REPORT")
    print("=" * 70)

    print(f"Input rows             : {len(df)}")

    print(
        "Parsed filenames       : "
        f"{int(df['filename_parsed'].sum())}"
    )

    print(
        "Unknown filenames      : "
        f"{int((~df['filename_parsed']).sum())}"
    )

    print(
        "Unique subjects        : "
        f"{df['subject_id'].nunique(dropna=True)}"
    )

    print(
        "Duplicate image names  : "
        f"{int(duplicated_paths.sum())}"
    )

    print(
        "Metadata conflicts     : "
        f"{len(conflicts_df)}"
    )

    print("\nMissing values:")

    print(
        df[
            [
                "subject_id",
                "gender",
                "age",
                "age_group",
                "ethnicity",
            ]
        ]
        .isna()
        .sum()
        .to_string()
    )

    print("\nGender distribution:")

    print(
        df["gender"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nAge-group distribution:")

    print(
        df["age_group"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nEthnicity distribution:")

    print(
        df["ethnicity"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nSaved files:")

    print(
        f"Validated metadata : {output_path}"
    )

    print(
        f"Unknown filenames  : {unknown_output_path}"
    )

    print(
        f"Conflict report    : {conflict_output_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
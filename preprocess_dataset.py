from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2
import pandas as pd
from tqdm import tqdm

from datasets.preprocessing import PalmPreprocessor


SUPPORTED_EXTENSIONS: Set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def discover_images(image_root: Path) -> List[Path]:
    """
    Recursively discover all supported image files.

    Args:
        image_root: Root directory containing raw palm images.

    Returns:
        Sorted list of image paths.
    """

    return sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def clean_metadata_value(
    value: Any,
    default: Any = "",
) -> Any:
    """
    Convert missing pandas values into a safe default.

    Args:
        value: Metadata value.
        default: Value returned when the input is missing.

    Returns:
        Cleaned metadata value.
    """

    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        value = value.strip()

        if value.lower() in {
            "",
            "nan",
            "none",
            "null",
            "na",
            "n/a",
        }:
            return default

    return value


def first_valid_value(
    *values: Any,
    default: Any = "",
) -> Any:
    """
    Return the first non-empty, non-missing value.

    Args:
        *values: Candidate values.
        default: Fallback value.

    Returns:
        First valid value or the default.
    """

    for value in values:
        cleaned = clean_metadata_value(
            value,
            default=None,
        )

        if cleaned is not None:
            return cleaned

    return default


def load_existing_metadata(
    metadata_path: Path,
) -> Optional[pd.DataFrame]:
    """
    Load existing metadata when available.

    The metadata CSV may contain columns such as:
        image_name
        subject_id
        gender
        age
        age_group
        ethnicity
        hand
        camera
        quality_score

    Args:
        metadata_path: Path to the metadata CSV.

    Returns:
        Loaded DataFrame or None when the file does not exist.
    """

    if not metadata_path.exists():
        return None

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata path is not a file: {metadata_path}"
        )

    df = pd.read_csv(metadata_path)

    if "image_name" not in df.columns:
        raise ValueError(
            f"{metadata_path} must contain an "
            "'image_name' column."
        )

    df["image_name"] = (
        df["image_name"]
        .astype(str)
        .str.strip()
        .str.replace("\\", "/", regex=False)
    )

    return df


def create_metadata_lookup(
    df: Optional[pd.DataFrame],
) -> Dict[str, Dict[str, Any]]:
    """
    Create metadata lookup entries using both relative paths
    and filenames.

    Relative-path matching is preferred because duplicate filenames
    may exist in different subject folders.

    Args:
        df: Existing metadata DataFrame.

    Returns:
        Dictionary mapping image paths and filenames to metadata.
    """

    if df is None:
        return {}

    lookup: Dict[str, Dict[str, Any]] = {}

    for _, row in df.iterrows():
        record = row.to_dict()

        image_name = str(
            clean_metadata_value(
                record.get("image_name"),
                "",
            )
        ).strip()

        if not image_name:
            continue

        normalized_name = image_name.replace(
            "\\",
            "/",
        )

        lookup[normalized_name] = record

        filename = Path(normalized_name).name

        # Do not overwrite filename-only keys because duplicate
        # filenames may exist in separate folders.
        if filename not in lookup:
            lookup[filename] = record

    return lookup


def infer_age_group(age: int) -> str:
    """
    Convert numerical age into the model's age-group classes.

    Args:
        age: Numerical age.

    Returns:
        Age-group label.
    """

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


def parse_filename_metadata(
    relative_path: Path,
) -> Dict[str, Any]:
    """
    Parse demographic metadata from dataset filenames.

    Supported filename examples:
        S3-P16-M-22-1.jpg
        S2-P185-F-16-1.jpg
        S3-P158-M-16-1 copy.JPG
        S3-P158-M-16-1 copy 2.JPG

    Interpretation:
        S3  -> dataset group/session/source
        P16 -> participant number
        M/F -> gender
        22  -> age
        1   -> sample number

    Args:
        relative_path: Image path relative to the raw-data root.

    Returns:
        Parsed metadata dictionary.
    """

    filename = relative_path.stem.strip()

    # Remove suffixes commonly generated when files are duplicated.
    filename = re.sub(
        r"\s+copy(?:\s+\d+)?$",
        "",
        filename,
        flags=re.IGNORECASE,
    )

    filename = re.sub(
        r"\s*\(\d+\)$",
        "",
        filename,
    )

    pattern = re.compile(
        r"^S(?P<set_id>\d+)"
        r"-P(?P<participant_id>\d+)"
        r"-(?P<gender>[MF])"
        r"-(?P<age>\d+)"
        r"-(?P<sample_id>\d+)$",
        flags=re.IGNORECASE,
    )

    match = pattern.fullmatch(filename)

    if match is not None:
        set_number = int(
            match.group("set_id")
        )

        participant_number = int(
            match.group("participant_id")
        )

        gender_code = (
            match.group("gender")
            .upper()
        )

        age = int(
            match.group("age")
        )

        sample_number = int(
            match.group("sample_id")
        )

        gender = {
            "M": "male",
            "F": "female",
        }[gender_code]

        return {
            "subject_id": (
                f"S{set_number:02d}_"
                f"P{participant_number:03d}"
            ),
            "set_id": f"S{set_number}",
            "participant_id": participant_number,
            "gender": gender,
            "age": age,
            "age_group": infer_age_group(age),
            "sample_id": sample_number,
            "filename_parsed": True,
        }

    # Legacy example:
    # left_hand_back_cam_1(2).jpg
    old_match = re.search(
        r"\((\d+)\)$",
        relative_path.stem.strip(),
    )

    if old_match is not None:
        participant_number = int(
            old_match.group(1)
        )

        return {
            "subject_id": (
                f"legacy_subject_"
                f"{participant_number:03d}"
            ),
            "set_id": "legacy",
            "participant_id": participant_number,
            "gender": "",
            "age": "",
            "age_group": "",
            "sample_id": "",
            "filename_parsed": True,
        }

    return {
        "subject_id": "unknown_subject",
        "set_id": "",
        "participant_id": "",
        "gender": "",
        "age": "",
        "age_group": "",
        "sample_id": "",
        "filename_parsed": False,
    }


def ensure_parent_directory(
    output_path: Path,
) -> None:
    """
    Create the parent directory of an output file.

    Args:
        output_path: Destination file path.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


def convert_roi_for_opencv(
    roi,
):
    """
    Convert a preprocessor ROI into an OpenCV-compatible image.

    The PalmPreprocessor may return:
        grayscale
        RGB
        RGBA

    Args:
        roi: NumPy image array.

    Returns:
        Image array suitable for cv2.imwrite().
    """

    if roi is None:
        raise ValueError(
            "Preprocessor returned an empty ROI."
        )

    if not hasattr(roi, "ndim"):
        raise TypeError(
            "ROI is not a valid NumPy image array."
        )

    if roi.size == 0:
        raise ValueError(
            "Preprocessor returned a zero-sized ROI."
        )

    if roi.ndim == 2:
        return roi

    if roi.ndim == 3:
        channels = roi.shape[2]

        if channels == 1:
            return roi[:, :, 0]

        if channels == 3:
            # PalmPreprocessor is expected to return RGB.
            return cv2.cvtColor(
                roi,
                cv2.COLOR_RGB2BGR,
            )

        if channels == 4:
            return cv2.cvtColor(
                roi,
                cv2.COLOR_RGBA2BGRA,
            )

    raise ValueError(
        f"Unsupported ROI shape: {roi.shape}"
    )


def build_metadata_row(
    relative_path: Path,
    metadata_record: Dict[str, Any],
    parsed_record: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build a metadata row by combining CSV metadata with
    filename-derived metadata.

    Existing CSV metadata takes priority over filename parsing.

    Args:
        relative_path: Image path relative to raw-data root.
        metadata_record: Matching row from metadata.csv.
        parsed_record: Metadata parsed from the filename.

    Returns:
        Combined metadata row.
    """

    age = first_valid_value(
        metadata_record.get("age"),
        parsed_record.get("age"),
    )

    age_group = first_valid_value(
        metadata_record.get("age_group"),
        parsed_record.get("age_group"),
    )

    # Infer age group when age exists but age_group is missing.
    if (
        clean_metadata_value(
            age_group,
            "",
        )
        == ""
    ):
        try:
            if clean_metadata_value(
                age,
                "",
            ) != "":
                age_group = infer_age_group(
                    int(float(age))
                )
        except (TypeError, ValueError):
            age_group = ""

    return {
        "image_name": relative_path.as_posix(),

        "subject_id": first_valid_value(
            metadata_record.get("subject_id"),
            parsed_record.get("subject_id"),
            default="unknown_subject",
        ),

        "set_id": first_valid_value(
            metadata_record.get("set_id"),
            parsed_record.get("set_id"),
        ),

        "participant_id": first_valid_value(
            metadata_record.get("participant_id"),
            parsed_record.get("participant_id"),
        ),

        "hand": clean_metadata_value(
            metadata_record.get("hand"),
            "",
        ),

        "camera": clean_metadata_value(
            metadata_record.get("camera"),
            "",
        ),

        "gender": first_valid_value(
            metadata_record.get("gender"),
            parsed_record.get("gender"),
        ),

        "age": age,

        "age_group": age_group,

        # Ethnicity cannot be inferred from the filename.
        "ethnicity": clean_metadata_value(
            metadata_record.get("ethnicity"),
            "",
        ),

        "sample_id": first_valid_value(
            metadata_record.get("sample_id"),
            parsed_record.get("sample_id"),
        ),

        "filename_parsed": bool(
            parsed_record.get(
                "filename_parsed",
                False,
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively preprocess palm images and generate "
            "processed metadata."
        )
    )

    parser.add_argument(
        "--metadata",
        default="data/metadata.csv",
        help=(
            "Optional metadata CSV containing demographic "
            "labels."
        ),
    )

    parser.add_argument(
        "--image-root",
        default="data/raw",
        help=(
            "Root directory containing raw palm images."
        ),
    )

    parser.add_argument(
        "--output-root",
        default="data/processed",
        help=(
            "Directory where processed images and reports "
            "will be saved."
        ),
    )

    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help=(
            "Square output image size. Default: 224."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite processed image files that already exist."
        ),
    )

    args = parser.parse_args()

    if args.size <= 0:
        raise ValueError(
            "--size must be greater than zero."
        )

    metadata_path = Path(
        args.metadata
    ).expanduser()

    image_root = Path(
        args.image_root
    ).expanduser()

    output_root = Path(
        args.output_root
    ).expanduser()

    if not image_root.exists():
        raise FileNotFoundError(
            f"Raw image directory not found: "
            f"{image_root.resolve()}"
        )

    if not image_root.is_dir():
        raise NotADirectoryError(
            f"Image root is not a directory: "
            f"{image_root.resolve()}"
        )

    image_paths = discover_images(
        image_root
    )

    if not image_paths:
        raise RuntimeError(
            f"No supported images were found inside: "
            f"{image_root.resolve()}"
        )

    existing_metadata = load_existing_metadata(
        metadata_path
    )

    metadata_lookup = create_metadata_lookup(
        existing_metadata
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    preprocessor = PalmPreprocessor(
        image_size=args.size
    )

    processed_rows: List[Dict[str, Any]] = []
    failed_rows: List[Dict[str, Any]] = []

    processed_count = 0
    skipped_existing_count = 0

    print("=" * 72)
    print("PALM DATASET PREPROCESSING")
    print("=" * 72)
    print(
        f"Raw image root       : "
        f"{image_root.resolve()}"
    )
    print(
        f"Output root          : "
        f"{output_root.resolve()}"
    )
    print(
        f"Images discovered    : "
        f"{len(image_paths)}"
    )
    print(
        f"Existing metadata    : "
        f"{metadata_path.exists()}"
    )

    if metadata_path.exists():
        print(
            f"Metadata path        : "
            f"{metadata_path.resolve()}"
        )

    print(
        f"Output image size    : "
        f"{args.size} x {args.size}"
    )
    print(
        f"Overwrite enabled    : "
        f"{args.overwrite}"
    )
    print("=" * 72)

    for image_path in tqdm(
        image_paths,
        desc="Processing images",
        unit="image",
    ):
        relative_path = image_path.relative_to(
            image_root
        )

        relative_key = (
            relative_path
            .as_posix()
        )

        output_path = (
            output_root
            / relative_path
        )

        ensure_parent_directory(
            output_path
        )

        metadata_record = (
            metadata_lookup.get(
                relative_key
            )
            or metadata_lookup.get(
                image_path.name
            )
            or {}
        )

        parsed_record = parse_filename_metadata(
            relative_path
        )

        row = build_metadata_row(
            relative_path=relative_path,
            metadata_record=metadata_record,
            parsed_record=parsed_record,
        )

        try:
            if (
                output_path.exists()
                and not args.overwrite
            ):
                skipped_existing_count += 1

                row["quality_score"] = (
                    clean_metadata_value(
                        metadata_record.get(
                            "quality_score"
                        ),
                        "",
                    )
                )

                row["processed_path"] = (
                    output_path
                    .relative_to(output_root)
                    .as_posix()
                )

                row["status"] = "existing"

                processed_rows.append(
                    row
                )

                continue

            result = preprocessor.process(
                image_path
            )

            if result is None:
                raise ValueError(
                    "PalmPreprocessor.process() returned None."
                )

            roi = getattr(
                result,
                "roi",
                None,
            )

            roi_to_save = convert_roi_for_opencv(
                roi
            )

            # Ensure the preprocessor actually returned the requested size.
            if (
                roi_to_save.shape[0] != args.size
                or roi_to_save.shape[1] != args.size
            ):
                roi_to_save = cv2.resize(
                    roi_to_save,
                    (
                        args.size,
                        args.size,
                    ),
                    interpolation=cv2.INTER_AREA,
                )

            success = cv2.imwrite(
                str(output_path),
                roi_to_save,
            )

            if not success:
                raise IOError(
                    f"OpenCV failed to save: "
                    f"{output_path}"
                )

            quality_value = getattr(
                result,
                "quality_score",
                0.0,
            )

            try:
                quality_score = float(
                    quality_value
                )
            except (TypeError, ValueError):
                quality_score = 0.0

            row["quality_score"] = quality_score

            row["processed_path"] = (
                relative_path.as_posix()
            )

            row["status"] = "processed"

            processed_rows.append(
                row
            )

            processed_count += 1

        except Exception as error:
            failed_rows.append(
                {
                    "image_name": relative_path.as_posix(),
                    "source_path": str(
                        image_path.resolve()
                    ),
                    "output_path": str(
                        output_path.resolve()
                    ),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )

    processed_df = pd.DataFrame(
        processed_rows
    )

    failed_df = pd.DataFrame(
        failed_rows,
        columns=[
            "image_name",
            "source_path",
            "output_path",
            "error_type",
            "error",
        ],
    )

    processed_metadata_path = (
        output_root
        / "processed_metadata.csv"
    )

    failed_log_path = (
        output_root
        / "failed_images.csv"
    )

    processed_df.to_csv(
        processed_metadata_path,
        index=False,
    )

    failed_df.to_csv(
        failed_log_path,
        index=False,
    )

    print()
    print("=" * 72)
    print("PREPROCESSING COMPLETE")
    print("=" * 72)
    print(
        f"Images discovered     : "
        f"{len(image_paths)}"
    )
    print(
        f"Newly processed       : "
        f"{processed_count}"
    )
    print(
        f"Already existing      : "
        f"{skipped_existing_count}"
    )
    print(
        f"Successfully recorded : "
        f"{len(processed_rows)}"
    )
    print(
        f"Failed                : "
        f"{len(failed_rows)}"
    )
    print(
        f"Metadata saved to     : "
        f"{processed_metadata_path.resolve()}"
    )
    print(
        f"Failure log saved to  : "
        f"{failed_log_path.resolve()}"
    )

    if existing_metadata is not None:
        matched_count = sum(
            1
            for processed_row in processed_rows
            if (
                clean_metadata_value(
                    processed_row.get("gender"),
                    "",
                )
                != ""
                or clean_metadata_value(
                    processed_row.get("age"),
                    "",
                )
                != ""
                or clean_metadata_value(
                    processed_row.get("ethnicity"),
                    "",
                )
                != ""
            )
        )

        print(
            f"Rows matched with labels: "
            f"{matched_count}"
        )

    if failed_rows:
        print()
        print(
            "Some images failed. Inspect the log:"
        )
        print(
            failed_log_path.resolve()
        )

    print("=" * 72)


if __name__ == "__main__":
    main()
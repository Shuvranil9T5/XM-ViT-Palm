from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple
import argparse
import hashlib
import sys

import pandas as pd
from tqdm import tqdm


SUPPORTED_EXTENSIONS: Set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def discover_images(
    image_root: Path,
) -> List[Path]:
    """
    Recursively discover all supported image files.

    Parameters
    ----------
    image_root:
        Root directory containing the image dataset.

    Returns
    -------
    list[Path]
        Sorted list of image paths.
    """

    return sorted(
        path
        for path in image_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def calculate_sha256(
    image_path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate the SHA-256 hash of one image file.

    Exact byte-identical files receive the same hash.

    Parameters
    ----------
    image_path:
        Path to the image file.
    chunk_size:
        Number of bytes read at a time.

    Returns
    -------
    str
        SHA-256 hexadecimal digest.
    """

    hasher = hashlib.sha256()

    with image_path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def calculate_md5(
    image_path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate an MD5 hash as a secondary diagnostic hash.

    SHA-256 is used as the actual duplicate identifier.
    MD5 is recorded only for easier comparison and debugging.
    """

    hasher = hashlib.md5()

    with image_path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def normalize_filename(
    filename: str,
) -> str:
    """
    Normalize a filename for duplicate-name diagnostics.

    This does not modify files on disk.

    Examples
    --------
    S1-P101-M-22-1 copy.jpg
        -> s1-p101-m-22-1.jpg

    S1-P101-M-22-1 COPY 2.JPG
        -> s1-p101-m-22-1.jpg
    """

    path = Path(filename)

    stem = path.stem.strip().lower()
    suffix = path.suffix.lower()

    copy_suffixes = [
        " copy",
        " copy 2",
        " copy 3",
        " copy 4",
        " copy 5",
    ]

    for copy_suffix in copy_suffixes:
        if stem.endswith(copy_suffix):
            stem = stem[: -len(copy_suffix)].strip()
            break

    return f"{stem}{suffix}"


def build_image_records(
    image_paths: Iterable[Path],
    image_root: Path,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Hash all images and build metadata records.

    Returns
    -------
    records:
        Successful image hash records.

    failures:
        Images that could not be read or hashed.
    """

    records: List[Dict] = []
    failures: List[Dict] = []

    for image_path in tqdm(
        image_paths,
        desc="Hashing images",
        unit="image",
    ):
        try:
            relative_path = (
                image_path.relative_to(image_root)
                .as_posix()
            )

            file_size = image_path.stat().st_size

            sha256_hash = calculate_sha256(
                image_path
            )

            md5_hash = calculate_md5(
                image_path
            )

            records.append(
                {
                    "image_name": relative_path,
                    "absolute_path": str(
                        image_path.resolve()
                    ),
                    "filename": image_path.name,
                    "normalized_filename": (
                        normalize_filename(
                            image_path.name
                        )
                    ),
                    "extension": (
                        image_path.suffix.lower()
                    ),
                    "size_bytes": int(file_size),
                    "sha256": sha256_hash,
                    "md5": md5_hash,
                }
            )

        except Exception as error:
            failures.append(
                {
                    "image_name": (
                        image_path.name
                    ),
                    "absolute_path": str(
                        image_path.resolve()
                    ),
                    "error": str(error),
                }
            )

    return records, failures


def assign_duplicate_groups(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Assign stable duplicate-group IDs to exact duplicates.

    Images are considered exact duplicates when their SHA-256 hashes
    are identical.
    """

    duplicate_df = dataframe[
        dataframe.duplicated(
            subset=["sha256"],
            keep=False,
        )
    ].copy()

    if duplicate_df.empty:
        duplicate_df["duplicate_group"] = pd.Series(
            dtype="string"
        )

        duplicate_df["duplicate_group_size"] = pd.Series(
            dtype="Int64"
        )

        duplicate_df["recommended_action"] = pd.Series(
            dtype="string"
        )

        duplicate_df["keep_image"] = pd.Series(
            dtype="boolean"
        )

        return duplicate_df

    unique_hashes = sorted(
        duplicate_df["sha256"].unique()
    )

    group_mapping = {
        sha256_hash: (
            f"DUP_{group_index:05d}"
        )
        for group_index, sha256_hash
        in enumerate(
            unique_hashes,
            start=1,
        )
    }

    duplicate_df["duplicate_group"] = (
        duplicate_df["sha256"]
        .map(group_mapping)
        .astype("string")
    )

    duplicate_df["duplicate_group_size"] = (
        duplicate_df.groupby(
            "duplicate_group"
        )["image_name"]
        .transform("count")
        .astype("Int64")
    )

    duplicate_df = duplicate_df.sort_values(
        [
            "duplicate_group",
            "image_name",
        ]
    ).reset_index(drop=True)

    duplicate_df["keep_image"] = False
    duplicate_df["recommended_action"] = "remove_duplicate"

    first_indices = (
        duplicate_df.groupby(
            "duplicate_group",
            sort=False,
        )
        .head(1)
        .index
    )

    duplicate_df.loc[
        first_indices,
        "keep_image",
    ] = True

    duplicate_df.loc[
        first_indices,
        "recommended_action",
    ] = "keep"

    duplicate_df["keep_image"] = (
        duplicate_df["keep_image"]
        .astype("boolean")
    )

    duplicate_df["recommended_action"] = (
        duplicate_df["recommended_action"]
        .astype("string")
    )

    return duplicate_df


def find_normalized_name_duplicates(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Detect files whose normalized filenames match.

    These may be copies such as:

        image.jpg
        image copy.jpg

    They are not automatically considered exact duplicates unless their
    SHA-256 hashes also match.
    """

    name_duplicate_df = dataframe[
        dataframe.duplicated(
            subset=["normalized_filename"],
            keep=False,
        )
    ].copy()

    if name_duplicate_df.empty:
        return name_duplicate_df

    name_duplicate_df["same_content"] = (
        name_duplicate_df.groupby(
            "normalized_filename"
        )["sha256"]
        .transform("nunique")
        .eq(1)
    )

    return name_duplicate_df.sort_values(
        [
            "normalized_filename",
            "image_name",
        ]
    ).reset_index(drop=True)


def create_unique_image_table(
    all_images_df: pd.DataFrame,
    duplicates_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create a table containing one retained image per exact-duplicate group.

    Non-duplicate images are retained automatically.
    """

    if duplicates_df.empty:
        unique_df = all_images_df.copy()
        unique_df["duplicate_group"] = pd.NA
        unique_df["is_exact_duplicate"] = False
        unique_df["keep_image"] = True

        return unique_df

    duplicate_lookup = (
        duplicates_df[
            [
                "image_name",
                "duplicate_group",
                "keep_image",
            ]
        ]
        .drop_duplicates(
            subset=["image_name"]
        )
    )

    unique_df = all_images_df.merge(
        duplicate_lookup,
        on="image_name",
        how="left",
    )

    unique_df["is_exact_duplicate"] = (
        unique_df[
            "duplicate_group"
        ].notna()
    )

    unique_df["keep_image"] = (
        unique_df["keep_image"]
        .fillna(True)
        .astype("boolean")
    )

    return unique_df


def print_summary(
    total_images: int,
    duplicate_df: pd.DataFrame,
    name_duplicate_df: pd.DataFrame,
    failures_df: pd.DataFrame,
    unique_df: pd.DataFrame,
) -> None:
    """
    Print a concise duplicate-analysis report.
    """

    if duplicate_df.empty:
        duplicate_images = 0
        duplicate_groups = 0
        removable_exact_duplicates = 0
    else:
        duplicate_images = len(
            duplicate_df
        )

        duplicate_groups = (
            duplicate_df[
                "duplicate_group"
            ].nunique()
        )

        removable_exact_duplicates = int(
            (
                duplicate_df[
                    "keep_image"
                ]
                == False
            ).sum()
        )

    normalized_name_groups = 0

    if not name_duplicate_df.empty:
        normalized_name_groups = (
            name_duplicate_df[
                "normalized_filename"
            ].nunique()
        )

    retained_images = int(
        unique_df["keep_image"].sum()
    )

    print("\n" + "=" * 72)
    print("PHASE 2A — EXACT DUPLICATE ANALYSIS")
    print("=" * 72)

    print(
        f"Total supported images              : {total_images}"
    )

    print(
        f"Successfully hashed images          : "
        f"{total_images - len(failures_df)}"
    )

    print(
        f"Hashing failures                    : "
        f"{len(failures_df)}"
    )

    print(
        f"Images in exact-duplicate groups    : "
        f"{duplicate_images}"
    )

    print(
        f"Exact duplicate groups              : "
        f"{duplicate_groups}"
    )

    print(
        f"Removable exact duplicate images    : "
        f"{removable_exact_duplicates}"
    )

    print(
        f"Normalized filename groups          : "
        f"{normalized_name_groups}"
    )

    print(
        f"Images retained after deduplication : "
        f"{retained_images}"
    )

    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Detect exact duplicate palm images using SHA-256 hashes."
        )
    )

    parser.add_argument(
        "--image-root",
        default="data/raw",
        help=(
            "Root directory containing the raw palm images."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed/duplicate_analysis",
        help=(
            "Directory where duplicate-analysis reports are saved."
        ),
    )

    args = parser.parse_args()

    image_root = Path(
        args.image_root
    )

    output_dir = Path(
        args.output_dir
    )

    if not image_root.exists():
        raise FileNotFoundError(
            f"Image root does not exist: {image_root}"
        )

    if not image_root.is_dir():
        raise NotADirectoryError(
            f"Image root is not a directory: {image_root}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_paths = discover_images(
        image_root
    )

    if not image_paths:
        raise RuntimeError(
            f"No supported images found inside: {image_root}"
        )

    print("=" * 72)
    print("PHASE 2A — FIND DUPLICATE IMAGES")
    print("=" * 72)
    print(f"Image root       : {image_root}")
    print(f"Output directory : {output_dir}")
    print(f"Images discovered: {len(image_paths)}")
    print("=" * 72)

    records, failures = build_image_records(
        image_paths=image_paths,
        image_root=image_root,
    )

    all_images_df = pd.DataFrame(
        records
    )

    failures_df = pd.DataFrame(
        failures,
        columns=[
            "image_name",
            "absolute_path",
            "error",
        ],
    )

    if all_images_df.empty:
        raise RuntimeError(
            "No images were hashed successfully."
        )

    duplicates_df = assign_duplicate_groups(
        all_images_df
    )

    normalized_name_duplicates_df = (
        find_normalized_name_duplicates(
            all_images_df
        )
    )

    unique_images_df = create_unique_image_table(
        all_images_df=all_images_df,
        duplicates_df=duplicates_df,
    )

    all_images_path = (
        output_dir
        / "all_image_hashes.csv"
    )

    exact_duplicates_path = (
        output_dir
        / "exact_duplicate_images.csv"
    )

    normalized_names_path = (
        output_dir
        / "normalized_filename_duplicates.csv"
    )

    unique_images_path = (
        output_dir
        / "deduplicated_image_manifest.csv"
    )

    failures_path = (
        output_dir
        / "hashing_failures.csv"
    )

    removable_duplicates_path = (
        output_dir
        / "remove_exact_duplicates.csv"
    )

    all_images_df.to_csv(
        all_images_path,
        index=False,
    )

    duplicates_df.to_csv(
        exact_duplicates_path,
        index=False,
    )

    normalized_name_duplicates_df.to_csv(
        normalized_names_path,
        index=False,
    )

    unique_images_df.to_csv(
        unique_images_path,
        index=False,
    )

    failures_df.to_csv(
        failures_path,
        index=False,
    )

    if duplicates_df.empty:
        removable_duplicates_df = (
            duplicates_df.copy()
        )
    else:
        removable_duplicates_df = (
            duplicates_df.loc[
                duplicates_df[
                    "keep_image"
                ]
                == False
            ].copy()
        )

    removable_duplicates_df.to_csv(
        removable_duplicates_path,
        index=False,
    )

    print_summary(
        total_images=len(image_paths),
        duplicate_df=duplicates_df,
        name_duplicate_df=(
            normalized_name_duplicates_df
        ),
        failures_df=failures_df,
        unique_df=unique_images_df,
    )

    print("\nGenerated reports:")

    print(
        f"1. All image hashes:\n   {all_images_path}"
    )

    print(
        f"2. Exact duplicate groups:\n   "
        f"{exact_duplicates_path}"
    )

    print(
        f"3. Normalized filename duplicates:\n   "
        f"{normalized_names_path}"
    )

    print(
        f"4. Deduplicated image manifest:\n   "
        f"{unique_images_path}"
    )

    print(
        f"5. Removable exact duplicates:\n   "
        f"{removable_duplicates_path}"
    )

    print(
        f"6. Hashing failures:\n   "
        f"{failures_path}"
    )

    print(
        "\nNo source images were deleted."
    )

    print(
        "The next cleaning phase will use "
        "`deduplicated_image_manifest.csv`."
    )


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print(
            "\nDuplicate analysis interrupted by the user.",
            file=sys.stderr,
        )

        raise SystemExit(130)

    except Exception as error:
        print(
            f"\nDuplicate analysis failed: {error}",
            file=sys.stderr,
        )

        raise
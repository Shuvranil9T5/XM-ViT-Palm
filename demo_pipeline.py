from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image(image_path: Path) -> np.ndarray:
    """Load an image using OpenCV."""

    if not image_path.exists():
        raise FileNotFoundError(
            f"Palm image was not found: {image_path.resolve()}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"OpenCV could not read the image: {image_path.resolve()}"
        )

    return image


def automatic_palm_roi(image: np.ndarray) -> np.ndarray:
    """
    Extract a central square palm ROI.

    Your uploaded image is already a close-up palm ROI, so a central
    crop is appropriate for generating the demonstration figure.
    """

    height, width = image.shape[:2]

    crop_size = int(min(height, width) * 0.90)

    center_x = width // 2
    center_y = height // 2

    start_x = max(center_x - crop_size // 2, 0)
    start_y = max(center_y - crop_size // 2, 0)

    end_x = min(start_x + crop_size, width)
    end_y = min(start_y + crop_size, height)

    roi = image[
        start_y:end_y,
        start_x:end_x,
    ]

    if roi.size == 0:
        raise ValueError("Palm ROI extraction produced an empty image.")

    return roi


def apply_clahe(gray_image: np.ndarray) -> np.ndarray:
    """Apply CLAHE local contrast enhancement."""

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    return clahe.apply(gray_image)


def apply_gabor_enhancement(
    gray_image: np.ndarray,
    orientations: int = 8,
) -> np.ndarray:
    """
    Apply a multi-orientation Gabor filter bank.

    The maximum absolute response across all orientations is retained.
    """

    image_float = gray_image.astype(np.float32) / 255.0

    combined_response = np.zeros_like(
        image_float,
        dtype=np.float32,
    )

    angles = np.linspace(
        0,
        np.pi,
        orientations,
        endpoint=False,
    )

    for theta in angles:
        kernel = cv2.getGaborKernel(
            ksize=(21, 21),
            sigma=4.0,
            theta=float(theta),
            lambd=10.0,
            gamma=0.5,
            psi=0.0,
            ktype=cv2.CV_32F,
        )

        kernel = kernel - kernel.mean()

        response = cv2.filter2D(
            image_float,
            cv2.CV_32F,
            kernel,
        )

        response = np.abs(response)

        combined_response = np.maximum(
            combined_response,
            response,
        )

    enhanced = cv2.normalize(
        combined_response,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    )

    return enhanced.astype(np.uint8)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Standardize and rescale the image into the range 0–255."""

    image_float = image.astype(np.float32)

    mean = float(np.mean(image_float))
    standard_deviation = float(np.std(image_float))

    if standard_deviation < 1e-8:
        standard_deviation = 1.0

    standardized = (
        image_float - mean
    ) / standard_deviation

    normalized = cv2.normalize(
        standardized,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    )

    return normalized.astype(np.uint8)


def resize_square(
    image: np.ndarray,
    size: int,
) -> np.ndarray:
    """Resize an image to a square resolution."""

    return cv2.resize(
        image,
        (size, size),
        interpolation=cv2.INTER_AREA,
    )


def save_image(
    output_path: Path,
    image: np.ndarray,
) -> None:
    """Save an image and verify that saving succeeded."""

    success = cv2.imwrite(
        str(output_path),
        image,
    )

    if not success:
        raise IOError(
            f"Could not save image: {output_path.resolve()}"
        )


def prepare_display_image(
    image: np.ndarray,
) -> np.ndarray:
    """Convert OpenCV images for Matplotlib display."""

    if image.ndim == 2:
        return image

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )


def create_pipeline_figure(
    images: list[np.ndarray],
    labels: list[str],
    output_path: Path,
) -> None:
    """Create the final horizontal preprocessing figure."""

    figure, axes = plt.subplots(
        1,
        len(images),
        figsize=(24, 5.5),
    )

    for index, (
        axis,
        image,
        label,
    ) in enumerate(
        zip(
            axes,
            images,
            labels,
        )
    ):
        display_image = prepare_display_image(
            image
        )

        if image.ndim == 2:
            axis.imshow(
                display_image,
                cmap="gray",
            )
        else:
            axis.imshow(
                display_image
            )

        axis.set_title(
            label,
            fontsize=13,
            fontweight="bold",
            pad=14,
        )

        axis.axis("off")

        if index < len(images) - 1:
            axis.annotate(
                "",
                xy=(1.14, 0.5),
                xytext=(1.01, 0.5),
                xycoords="axes fraction",
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 2.2,
                },
                annotation_clip=False,
            )

    figure.suptitle(
        "Palmprint Image Preprocessing Pipeline",
        fontsize=19,
        fontweight="bold",
        y=1.03,
    )

    plt.tight_layout()

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate intermediate palmprint preprocessing "
            "images and a publication-ready pipeline figure."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=Path(
            "demo/input/my_palm.JPG"
        ),
        help="Path to your palm image.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "demo/output"
        ),
        help="Directory for generated outputs.",
    )

    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Final XM-ViT input resolution.",
    )

    args = parser.parse_args()

    if args.size <= 0:
        raise ValueError(
            "--size must be greater than zero."
        )

    output_dir: Path = args.output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("PALMPRINT IMAGE PREPROCESSING DEMO")
    print("=" * 70)
    print(
        f"Input image     : {args.image.resolve()}"
    )
    print(
        f"Output folder   : {output_dir.resolve()}"
    )

    # Stage 1: Raw palm image
    raw_image = load_image(
        args.image
    )

    print(
        f"Original size   : "
        f"{raw_image.shape[1]} × {raw_image.shape[0]}"
    )

    # Stage 2: Palm ROI
    roi_image = automatic_palm_roi(
        raw_image
    )

    # Convert ROI to grayscale for enhancement.
    roi_gray = cv2.cvtColor(
        roi_image,
        cv2.COLOR_BGR2GRAY,
    )

    # Stage 3: CLAHE
    clahe_image = apply_clahe(
        roi_gray
    )

    # Stage 4: Gabor enhancement
    gabor_image = apply_gabor_enhancement(
        clahe_image
    )

    # Stage 5: Normalization
    normalized_image = normalize_image(
        gabor_image
    )

    # Stage 6: Final 224 × 224 input
    input_224 = resize_square(
        normalized_image,
        args.size,
    )

    # Create equally sized previews for the final figure.
    preview_size = 512

    raw_preview = resize_square(
        raw_image,
        preview_size,
    )

    roi_preview = resize_square(
        roi_image,
        preview_size,
    )

    clahe_preview = resize_square(
        clahe_image,
        preview_size,
    )

    gabor_preview = resize_square(
        gabor_image,
        preview_size,
    )

    normalized_preview = resize_square(
        normalized_image,
        preview_size,
    )

    final_preview = resize_square(
        input_224,
        preview_size,
    )

    # Save each processing stage.
    save_image(
        output_dir / "01_raw_palm.png",
        raw_preview,
    )

    save_image(
        output_dir / "02_roi_detection.png",
        roi_preview,
    )

    save_image(
        output_dir / "03_clahe.png",
        clahe_preview,
    )

    save_image(
        output_dir / "04_gabor_enhancement.png",
        gabor_preview,
    )

    save_image(
        output_dir / "05_normalization.png",
        normalized_preview,
    )

    save_image(
        output_dir / "06_input_224x224.png",
        input_224,
    )

    images = [
        raw_preview,
        roi_preview,
        clahe_preview,
        gabor_preview,
        normalized_preview,
        final_preview,
    ]

    labels = [
        "Raw Palm\nImage",
        "ROI\nDetection",
        "CLAHE",
        "Gabor\nEnhancement",
        "Normalization",
        "224 × 224\nInput Image",
    ]

    pipeline_path = (
        output_dir
        / "palm_preprocessing_pipeline.png"
    )

    create_pipeline_figure(
        images=images,
        labels=labels,
        output_path=pipeline_path,
    )

    print("-" * 70)
    print("PROCESSING COMPLETED SUCCESSFULLY")
    print("-" * 70)
    print(
        f"ROI size        : "
        f"{roi_image.shape[1]} × {roi_image.shape[0]}"
    )
    print(
        f"Model input     : "
        f"{args.size} × {args.size}"
    )
    print(
        f"Pipeline figure : "
        f"{pipeline_path.resolve()}"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
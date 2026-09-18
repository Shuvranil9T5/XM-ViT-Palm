from pathlib import Path

from datasets.palm_dataset import PalmDataset
from datasets.augmentations import get_eval_transforms
from utils.config import load_config


def main() -> None:
    cfg = load_config()

    data_cfg = cfg["data"]

    csv_path = Path(data_cfg["train_csv"])
    image_root = Path(data_cfg["image_root"])
    image_size = int(data_cfg.get("image_size", 224))

    print("=" * 60)
    print("XM-ViT DATASET TEST")
    print("=" * 60)
    print(f"CSV path:   {csv_path.resolve()}")
    print(f"Image root: {image_root.resolve()}")
    print(f"Image size: {image_size}")

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training CSV was not found:\n{csv_path.resolve()}"
        )

    if not image_root.exists():
        raise FileNotFoundError(
            f"Image directory was not found:\n{image_root.resolve()}"
        )

    dataset = PalmDataset(
        csv_path=str(csv_path),
        image_root=str(image_root),
        transform=get_eval_transforms(image_size),
        image_size=image_size,
        preprocess_on_the_fly=data_cfg.get(
            "preprocess_on_the_fly",
            False,
        ),
    )

    if len(dataset) == 0:
        raise RuntimeError(
            "The dataset contains zero valid samples. "
            "Check the CSV and image paths."
        )

    sample = dataset[0]

    print("\nDataset loaded successfully.")
    print("Dataset length:", len(dataset))
    print("Sample keys:", list(sample.keys()))

    print("\nSample information")
    print("-" * 60)
    print("Image shape:", sample["image"].shape)
    print("Image dtype:", sample["image"].dtype)
    print("Gender:", sample["gender"])
    print("Age:", sample["age"])
    print("Age group:", sample["age_group"])
    print("Ethnicity:", sample["ethnicity"])

    if "valid_gender" in sample:
        print("Gender valid:", sample["valid_gender"])

    if "valid_age" in sample:
        print("Age valid:", sample["valid_age"])

    if "valid_age_group" in sample:
        print("Age-group valid:", sample["valid_age_group"])

    if "valid_ethnicity" in sample:
        print("Ethnicity valid:", sample["valid_ethnicity"])

    image = sample["image"]

    if image.ndim != 3:
        raise ValueError(
            f"Expected image shape [C, H, W], but received {image.shape}"
        )

    if image.shape[0] != 3:
        raise ValueError(
            f"Expected an RGB image with 3 channels, "
            f"but received {image.shape[0]} channel(s)."
        )

    if image.shape[1] != image_size or image.shape[2] != image_size:
        raise ValueError(
            f"Expected image size {image_size}×{image_size}, "
            f"but received {image.shape[1]}×{image.shape[2]}."
        )

    print("\n✅ Dataset validation passed.")
    print(
        f"✅ Image tensor has the correct RGB shape: "
        f"{tuple(image.shape)}"
    )


if __name__ == "__main__":
    main()
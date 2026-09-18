import torch
from torch.utils.data import DataLoader

from datasets.palm_dataset import PalmDataset
from datasets.augmentations import get_eval_transforms
from models.xmvit import XMViT
from utils.config import load_config


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    return torch.device(name)


def main() -> None:
    cfg = load_config()

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    device = resolve_device(cfg.get("device", "auto"))

    dataset = PalmDataset(
        data_cfg["train_csv"],
        data_cfg["image_root"],
        get_eval_transforms(data_cfg["image_size"]),
        data_cfg["image_size"],
        preprocess_on_the_fly=data_cfg.get(
            "preprocess_on_the_fly",
            False,
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))
    images = batch["image"].to(device)

    print("=" * 60)
    print("XM-ViT FORWARD-PASS TEST")
    print("=" * 60)
    print("Device:", device)
    print("Input shape:", images.shape)

    model = XMViT(
        backbone=model_cfg["backbone"],
        pretrained=model_cfg["pretrained"],
        gender_classes=model_cfg["gender_classes"],
        age_group_classes=model_cfg["age_group_classes"],
        ethnicity_classes=model_cfg["ethnicity_classes"],
        dropout=model_cfg["dropout"],
        age_regression=model_cfg["age_regression"],
    ).to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(images)

    print("\nOutput type:", type(outputs))

    if isinstance(outputs, dict):
        print("Output keys:", list(outputs.keys()))

        for name, value in outputs.items():
            if torch.is_tensor(value):
                print(f"{name:20s}: {tuple(value.shape)}")
            else:
                print(f"{name:20s}: {type(value)}")

    elif isinstance(outputs, (tuple, list)):
        for index, value in enumerate(outputs):
            if torch.is_tensor(value):
                print(f"Output {index}: {tuple(value.shape)}")
            else:
                print(f"Output {index}: {type(value)}")

    else:
        print("Output:", outputs)

    print("\n✅ XM-ViT forward pass completed successfully.")


if __name__ == "__main__":
    main()
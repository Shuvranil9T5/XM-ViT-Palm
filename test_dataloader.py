import torch
from torch.utils.data import DataLoader

from datasets.palm_dataset import PalmDataset
from datasets.augmentations import get_train_transforms
from utils.config import load_config


cfg = load_config()
dcfg = cfg["data"]

dataset = PalmDataset(
    dcfg["train_csv"],
    dcfg["image_root"],
    get_train_transforms(dcfg["image_size"]),
    dcfg["image_size"],
    preprocess_on_the_fly=dcfg.get("preprocess_on_the_fly", False),
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

batch = next(iter(loader))

print("=" * 60)
print("Batch image shape :", batch["image"].shape)
print("Gender shape      :", batch["gender"].shape)
print("Age shape         :", batch["age"].shape)
print("Age group shape   :", batch["age_group"].shape)
print("Ethnicity shape   :", batch["ethnicity"].shape)
print("=" * 60)
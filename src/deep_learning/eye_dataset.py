import torch
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_data_loaders():

    transform = transforms.Compose([

        transforms.Resize((64, 64)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )
    ])

    # ===== BASE PATH FIX =====
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))

    DATASET_DIR = os.path.join(BASE_DIR, "dataset")

    # ===== DATASETS =====
    train_dataset = datasets.ImageFolder(
        root=os.path.join(DATASET_DIR, "train"),
        transform=transform
    )

    val_dataset = datasets.ImageFolder(
        root=os.path.join(DATASET_DIR, "val"),
        transform=transform
    )

    test_dataset = datasets.ImageFolder(
        root=os.path.join(DATASET_DIR, "test"),
        transform=transform
    )

    # ===== LOADERS =====
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes
    )
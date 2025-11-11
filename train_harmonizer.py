#!/usr/bin/env python3
"""
Train the custom 3D UNet harmonizer on synthetic 1.5 T → real 3 T volume pairs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from harmonizer import HarmonizationDataset, HarmonizationUNet
from harmonizer.losses import harmonization_loss
from harmonizer.dataset import list_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic-root",
        type=Path,
        default=Path("/home/ai-user/mri_image_reconstructor/processed/synthetic_15t"),
        help="Directory containing generated synthetic 1.5 T volumes (.npy).",
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path("/home/ai-user/mri_image_reconstructor/processed/3t_volumes"),
        help="Directory containing reference 3 T volumes (.npy).",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.84, help="SSIM weighting for harmonization loss.")
    parser.add_argument("--patch-depth", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=192, help="In-plane patch size (height/width).")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("./harmonizer_runs"))
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def create_dataloaders(
    synthetic_root: Path,
    target_root: Path,
    batch_size: int,
    val_ratio: float,
    test_ratio: float,
    patch_depth: int,
    patch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, list]:
    samples = list_samples(synthetic_root, target_root)
    dataset = HarmonizationDataset(
        synthetic_root=synthetic_root,
        target_root=target_root,
        samples=samples,
        patch_size=(patch_depth, patch_size, patch_size),
        augment=True,
    )

    n_total = len(dataset)
    n_val = max(1, int(n_total * val_ratio))
    n_test = max(1, int(n_total * test_ratio))
    n_train = n_total - n_val - n_test
    if n_train <= 0:
        raise ValueError("Not enough samples for the requested split sizes.")

    train_set, val_set, test_set = random_split(dataset, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(42))
    # disable augmentation for val/test
    val_set.dataset.augment = False
    test_set.dataset.augment = False

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, samples


def evaluate(model: torch.nn.Module, data_loader: DataLoader, device: torch.device, alpha: float) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in data_loader:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            outputs = model(inputs)
            loss = harmonization_loss(outputs, targets, alpha=alpha)
            total_loss += loss.item() * inputs.size(0)
            count += inputs.size(0)
    return total_loss / max(count, 1)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    output_dir: Path,
    metrics: dict,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"checkpoint_epoch{epoch:03d}.pt"
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
        },
        ckpt_path,
    )


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, samples = create_dataloaders(
        synthetic_root=args.synthetic_root,
        target_root=args.target_root,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        patch_depth=args.patch_depth,
        patch_size=args.patch_size,
        num_workers=args.num_workers,
    )

    model = HarmonizationUNet()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    start_epoch = 1
    best_val = float("inf")
    history = []

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_val = checkpoint["metrics"].get("val_loss", best_val)
        print(f"Resumed from {args.resume}, starting epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        count = 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}", leave=False)
        for batch in train_bar:
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = harmonization_loss(outputs, targets, alpha=args.alpha)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            count += inputs.size(0)
            train_bar.set_postfix(loss=loss.item())

        train_loss = running_loss / max(count, 1)
        val_loss = evaluate(model, val_loader, device, alpha=args.alpha)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        print(f"Epoch {epoch:03d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                model,
                optimizer,
                epoch,
                args.output_dir,
                {"train_loss": train_loss, "val_loss": val_loss, "best": True},
            )
        elif epoch % args.checkpoint_every == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch,
                args.output_dir,
                {"train_loss": train_loss, "val_loss": val_loss},
            )

    # Final evaluation on the held-out test set
    test_loss = evaluate(model, test_loader, device, alpha=args.alpha)
    print(f"Test loss: {test_loss:.4f}")

    history_path = args.output_dir / "training_history.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with history_path.open("w") as fh:
        json.dump({"history": history, "test_loss": test_loss}, fh, indent=2)

    final_ckpt = args.output_dir / "final_model.pt"
    torch.save({"model_state": model.state_dict(), "test_loss": test_loss}, final_ckpt)
    print(f"Training complete. Model saved to {final_ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


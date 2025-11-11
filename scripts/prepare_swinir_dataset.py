#!/usr/bin/env python3
"""
Prepare paired 1.5 T (synthetic) and 3 T (reference) slices for SwinIR fine-tuning.

This script converts the volumetric `.npy` pairs generated earlier into TIFF
images laid out in the directory structure expected by SwinIR:

    <output_root>/
        train_HR/
        train_LR/
        val_HR/
        val_LR/

All images are saved as 16-bit TIFF files to preserve intensity detail.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import tifffile


DEFAULT_SYNTHETIC_ROOT = Path("/home/ai-user/mri_image_reconstructor/processed/synthetic_15t")
DEFAULT_TARGET_ROOT = Path("/home/ai-user/mri_image_reconstructor/processed/3t_volumes")
DEFAULT_OUTPUT_ROOT = Path("/home/ai-user/mri_image_reconstructor/datasets/swinir_mri")


@dataclass
class VolumePair:
    case_id: str
    variant_index: int
    synthetic_path: Path
    target_path: Path
    synthetic_meta: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    parser.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Fraction of slices reserved for validation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-variants", type=int, default=None, help="Optional limit on variants per case.")
    parser.add_argument("--slice-stride", type=int, default=1, help="Take every Nth slice to reduce dataset size.")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


def collect_pairs(args: argparse.Namespace) -> List[VolumePair]:
    pairs: List[VolumePair] = []
    for case_dir in sorted(args.synthetic_root.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name
        synthetic_files = sorted(case_dir.glob("*_synthetic_*.npy"))
        if args.max_variants is not None:
            synthetic_files = synthetic_files[: args.max_variants]
        for syn_path in synthetic_files:
            meta_path = syn_path.with_suffix(".json")
            if not meta_path.exists():
                continue
            meta = load_json(meta_path)
            target_series = meta.get("source_series")
            if not target_series:
                continue
            target_path = args.target_root / case_id / f"{target_series}.npy"
            if not target_path.exists():
                continue
            variant_index = meta.get("variant_index", 0)
            pairs.append(
                VolumePair(
                    case_id=case_id,
                    variant_index=variant_index,
                    synthetic_path=syn_path,
                    target_path=target_path,
                    synthetic_meta=meta,
                )
            )
    if not pairs:
        raise RuntimeError("No synthetic/target pairs found — check input directories.")
    return pairs


def normalize_volume(vol: np.ndarray) -> np.ndarray:
    vol = vol.astype(np.float32)
    vol -= vol.min()
    vmax = vol.max()
    if vmax > 0:
        vol /= vmax
    return vol


def ensure_3d(vol: np.ndarray) -> np.ndarray:
    if vol.ndim == 4 and vol.shape[0] == 1:
        vol = vol[0]
    elif vol.ndim == 3:
        pass
    elif vol.ndim == 2:
        vol = vol[np.newaxis, ...]
    else:
        raise ValueError(f"Unexpected volume shape {vol.shape}")
    return vol


def save_slice(image: np.ndarray, path: Path):
    image = normalize_volume(image)
    image_uint16 = (image * 65535).round().astype(np.uint16)
    tifffile.imwrite(path, image_uint16)


def export_pairs(
    pairs: Sequence[VolumePair],
    output_root: Path,
    val_ratio: float,
    slice_stride: int,
    seed: int,
):
    rng = random.Random(seed)
    output_root.mkdir(parents=True, exist_ok=True)
    for sub in ["train_HR", "train_LR", "val_HR", "val_LR"]:
        (output_root / sub).mkdir(exist_ok=True)

    entries: List[Tuple[np.ndarray, np.ndarray, str]] = []

    for pair in pairs:
        synthetic = ensure_3d(np.load(pair.synthetic_path))
        target = ensure_3d(np.load(pair.target_path))
        if synthetic.shape != target.shape:
            print(f"[skip] shape mismatch {pair.synthetic_path.name} vs {pair.target_path.name}")
            continue

        depth = synthetic.shape[0]
        for idx in range(0, depth, slice_stride):
            syn_slice = synthetic[idx]
            tar_slice = target[idx]

            base_name = f"{pair.case_id}_v{pair.variant_index:02d}_z{idx:03d}"
            entries.append((syn_slice, tar_slice, base_name))

    rng.shuffle(entries)
    val_count = int(len(entries) * val_ratio)
    val_entries = entries[:val_count]
    train_entries = entries[val_count:]

    for split, split_entries in (("val", val_entries), ("train", train_entries)):
        for syn_slice, tar_slice, base_name in split_entries:
            lr_path = output_root / f"{split}_LR" / f"{base_name}.tif"
            hr_path = output_root / f"{split}_HR" / f"{base_name}.tif"
            save_slice(syn_slice, lr_path)
            save_slice(tar_slice, hr_path)

    print(f"Exported {len(train_entries)} training slices and {len(val_entries)} validation slices to {output_root}")


def main():
    args = parse_args()
    pairs = collect_pairs(args)
    export_pairs(
        pairs=pairs,
        output_root=args.output_root,
        val_ratio=args.val_ratio,
        slice_stride=args.slice_stride,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Run inference with the fine-tuned SwinIR model on 1.5 T inputs.

You can supply either a preprocessed NumPy volume or a directory containing the
original DICOM series. Example:

```
python scripts/run_swinir_inference.py \
    --case-dir /home/ai-user/mri_image_reconstructor/1_5_tesla_cases/4294892 \
    --checkpoint runs/swinir_mri/swinir_best.pth \
    --output-dir outputs/swinir_predictions \
    --save-dicom
```

The script saves the harmonised volume (`.npy`), per-slice TIFF previews, and
(optionally) a regenerated DICOM series using the original metadata.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pydicom
import tifffile
import torch
from pydicom.uid import generate_uid
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parents[1]
SWINIR_DIR = SRC_DIR / "SwinIR"
if SWINIR_DIR.exists():
    sys.path.append(str(SWINIR_DIR))

from models.network_swinir import SwinIR  # type: ignore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npy", type=Path, help="Path to preprocessed 1.5 T volume (.npy).")
    parser.add_argument("--case-dir", type=Path, help="Directory containing a 1.5 T DICOM series.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to SwinIR checkpoint (.pth).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save outputs.")
    parser.add_argument("--tile-size", type=int, default=0, help="Optional tiling for large slices (0 disables).")
    parser.add_argument("--window-size", type=int, default=8, help="Must match training window size.")
    parser.add_argument("--save-dicom", action="store_true", help="Export enhanced slices as a DICOM series.")
    args = parser.parse_args()

    if bool(args.input_npy) == bool(args.case_dir):
        parser.error("Specify exactly one of --input-npy or --case-dir.")
    return args


def load_volume(path: Path) -> np.ndarray:
    vol = np.load(path).astype(np.float32)
    if vol.ndim == 4 and vol.shape[0] == 1:
        vol = vol[0]
    if vol.ndim == 2:
        vol = vol[np.newaxis, ...]
    return vol


def load_dicom_series(case_dir: Path) -> Tuple[np.ndarray, List[pydicom.dataset.FileDataset], List[np.dtype]]:
    dicom_paths: List[Path] = []
    for root, _, files in os.walk(case_dir):
        for name in files:
            if name.lower().endswith(".dcm"):
                dicom_paths.append(Path(root) / name)
    if not dicom_paths:
        raise RuntimeError(f"No DICOM files found under {case_dir}")

    grouped: dict[tuple[int, int], List[Tuple[pydicom.dataset.FileDataset, np.ndarray, np.dtype]]] = {}
    for path in dicom_paths:
        ds = pydicom.dcmread(path, force=True)
        raw = ds.pixel_array
        dtype = raw.dtype
        arr = raw.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        shape = arr.shape if arr.ndim == 2 else arr.squeeze().shape
        if len(shape) != 2:
            continue
        grouped.setdefault(shape, []).append((ds, arr.reshape(shape), dtype))

    if not grouped:
        raise RuntimeError(f"No 2D slices found under {case_dir}")

    # pick the shape with most slices
    target_shape, slices = max(grouped.items(), key=lambda item: len(item[1]))

    def sort_key(item):
        ds = item[0]
        if hasattr(ds, "InstanceNumber"):
            return int(ds.InstanceNumber)
        if hasattr(ds, "ImagePositionPatient"):
            return float(ds.ImagePositionPatient[2])
        return 0

    slices.sort(key=sort_key)
    volume = np.stack([item[1] for item in slices], axis=0).astype(np.float32)
    datasets = [item[0] for item in slices]
    dtypes = [item[2] for item in slices]
    return volume, datasets, dtypes


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    vol = volume.copy()
    vol -= vol.min()
    scale = np.percentile(vol, 99.0)
    if scale <= 0:
        scale = vol.max()
    if scale <= 0:
        scale = 1.0
    vol = np.clip(vol / scale, 0.0, 1.0)
    return vol.astype(np.float32)


def save_volume(volume: np.ndarray, output_dir: Path, base_name: str) -> None:
    npy_path = output_dir / f"{base_name}_swinir.npy"
    np.save(npy_path, volume)
    tiff_dir = output_dir / f"{base_name}_slices"
    tiff_dir.mkdir(parents=True, exist_ok=True)
    for idx, slice_img in enumerate(volume):
        img = slice_img - slice_img.min()
        vmax = img.max()
        if vmax > 0:
            img = img / vmax
        tifffile.imwrite(tiff_dir / f"slice_{idx:03d}.tif", (img * 65535).astype(np.uint16))


def save_dicom_series(
    volume: np.ndarray,
    datasets: List[pydicom.dataset.FileDataset],
    dtypes: List[np.dtype],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()

    for idx, (slice_img, ds, dtype) in enumerate(zip(volume, datasets, dtypes)):
        out_ds = ds.copy()
        img = slice_img - slice_img.min()
        vmax = img.max()
        if vmax > 0:
            img /= vmax
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            pixel = np.clip(img * info.max, 0, info.max).round().astype(dtype)
        else:
            pixel = img.astype(dtype)

        out_ds.PixelData = pixel.tobytes()
        out_ds.SeriesInstanceUID = series_uid
        desc = getattr(out_ds, "SeriesDescription", "SwinIR Enhanced")
        out_ds.SeriesDescription = f"{desc} SwinIR"
        out_ds.InstanceNumber = idx + 1
        out_ds.RescaleSlope = 1
        out_ds.RescaleIntercept = 0
        out_path = output_dir / f"slice_{idx:03d}.dcm"
        out_ds.save_as(out_path)


def build_model(checkpoint: Path, window_size: int) -> SwinIR:
    model = SwinIR(
        img_size=window_size,
        patch_size=1,
        in_chans=1,
        embed_dim=96,
        depths=[6, 6, 6, 6],
        num_heads=[6, 6, 6, 6],
        window_size=window_size,
        mlp_ratio=4.0,
        upscale=1,
        img_range=1.0,
        upsampler="",
        resi_connection="1conv",
    )
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=False)
    return model


@torch.no_grad()
def inference(model: SwinIR, volume: np.ndarray, tile_size: int) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    outputs = []
    for slice_img in tqdm(volume, desc="Inference"):
        tensor = torch.from_numpy(slice_img).unsqueeze(0).unsqueeze(0).to(device)
        if tile_size > 0:
            overlap = max(tile_size // 4, 8)
            tensor = tile_forward(model, tensor, tile_size, overlap)
        else:
            tensor = model(tensor)
        output = tensor.squeeze(0).squeeze(0).cpu().numpy()
        outputs.append(output)
    return np.stack(outputs, axis=0)


def tile_forward(model: SwinIR, x: torch.Tensor, tile: int, overlap: int) -> torch.Tensor:
    _, _, h, w = x.shape
    tile = min(tile, h, w)
    overlap = min(overlap, tile // 2)
    stride = tile - overlap
    if stride <= 0:
        stride = tile

    output = torch.zeros_like(x)
    weight = torch.zeros_like(x)

    for top in range(0, h, stride):
        top = min(top, h - tile)
        bottom = top + tile
        for left in range(0, w, stride):
            left = min(left, w - tile)
            right = left + tile
            tile_in = x[:, :, top:bottom, left:right]
            tile_out = model(tile_in)
            output[:, :, top:bottom, left:right] += tile_out
            weight[:, :, top:bottom, left:right] += 1

    return output / weight


def main() -> None:
    args = parse_args()
    if args.case_dir:
        volume_raw, datasets, dtypes = load_dicom_series(args.case_dir)
        base_name = args.case_dir.name
    else:
        volume_raw = load_volume(args.input_npy)
        datasets = None
        dtypes = None
        base_name = args.input_npy.stem

    volume = normalize_volume(volume_raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(args.checkpoint, args.window_size)
    output = inference(model, volume, args.tile_size)

    save_volume(output, args.output_dir, base_name)
    if args.save_dicom and datasets is not None:
        dicom_dir = args.output_dir / f"{base_name}_dicom"
        save_dicom_series(output, datasets, dtypes, dicom_dir)

    print(f"Inference finished. Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()


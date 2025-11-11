#!/usr/bin/env python3
"""
Fine-tune the pretrained PixelCNN prior from Guanxiong/MRI-Image-Priors on local 3 T slices.

This script expects to run inside the TensorFlow 2.14 virtual environment
(`/home/ai-user/mri_image_reconstructor/.venv_tf214`). It trains the PixelCNN
on 2D patches sampled from exported 3 T volumes and periodically saves
checkpoints / summaries.
"""

from __future__ import annotations

import argparse
import math
import os
import random
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import tensorflow.compat.v1 as tf
import yaml

from spreco.model import pixelcnn as pixelcnn_module

tf.disable_eager_execution()
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--volumes-root",
        type=Path,
        default=Path("/home/ai-user/mri_image_reconstructor/processed/3t_volumes"),
        help="Directory with per-case folders containing *.npy volumes.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the downloaded PixelCNN config.yaml (Guanxiong/MRI-Image-Priors).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional path to the pretrained PixelCNN checkpoint (pixelcnn.data-00000-of-00001, .index, .meta).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./pixelcnn_runs"),
        help="Directory to store fine-tuned checkpoints and logs.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128, help="Square crop size (pixels).")
    parser.add_argument("--min-slices", type=int, default=32, help="Ignore volumes with fewer slices.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def list_volume_paths(volumes_root: Path, min_slices: int) -> List[Path]:
    volumes: List[Path] = []
    for case_dir in sorted(volumes_root.iterdir()):
        if not case_dir.is_dir():
            continue
        for npy_path in case_dir.glob("*.npy"):
            arr = np.load(npy_path, mmap_mode="r")
            if arr.ndim != 3:
                continue
            if arr.shape[0] < min_slices:
                continue
            volumes.append(npy_path)
    if not volumes:
        raise RuntimeError(f"No volumes found in {volumes_root}")
    return volumes


def sample_patch(volume: np.ndarray, patch: int) -> np.ndarray:
    """Return a square crop (H=W=patch) from a random slice of the volume."""
    depth, height, width = volume.shape
    slice_idx = random.randrange(depth)
    img = volume[slice_idx]
    if img.max() > 0:
        img = img / img.max()
    if height < patch or width < patch:
        pad_h = max(patch - height, 0)
        pad_w = max(patch - width, 0)
        img = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
        height, width = img.shape
    y = random.randrange(0, height - patch + 1)
    x = random.randrange(0, width - patch + 1)
    crop = img[y : y + patch, x : x + patch]
    return crop


def batch_generator(
    volumes: Sequence[Path],
    batch_size: int,
    patch_size: int,
    seed: int,
) -> Iterable[np.ndarray]:
    rng = random.Random(seed)
    loaded = {path: np.load(path, mmap_mode="r") for path in volumes}
    while True:
        batch = np.zeros((batch_size, patch_size, patch_size, 1), dtype=np.float32)
        for i in range(batch_size):
            path = rng.choice(volumes)
            crop = sample_patch(loaded[path], patch_size)
            batch[i, ..., 0] = crop.astype(np.float32)
        yield batch


def update_config(base_cfg: dict, patch_size: int, batch_size: int) -> dict:
    cfg = dict(base_cfg)
    cfg["batch_size"] = batch_size
    cfg["input_shape"] = [patch_size, patch_size, 1]
    cfg["nr_gpu"] = 1
    cfg["conditional"] = False
    cfg["data_chns"] = 1
    return cfg


def build_model(config: dict):
    model = pixelcnn_module.pixelcnn(config)
    model.init(mode=0)
    saver = tf.train.Saver(max_to_keep=5)
    return model, saver


def load_yaml(path: Path) -> dict:
    with path.open() as fh:
        return yaml.safe_load(fh)


def maybe_restore(sess: tf.Session, saver: tf.train.Saver, checkpoint_path: Path):
    if checkpoint_path is None:
        return
    ckpt_dir = checkpoint_path.parent
    ckpt = tf.train.latest_checkpoint(str(ckpt_dir))
    if ckpt:
        saver.restore(sess, ckpt)
        print(f"Restored checkpoint: {ckpt}")
    else:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")


def train():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    volumes = list_volume_paths(args.volumes_root, args.min_slices)
    print(f"Found {len(volumes)} volumes for training.")

    base_cfg = load_yaml(args.config)
    config = update_config(base_cfg, args.patch_size, args.batch_size)

    model, saver = build_model(config)
    summary_writer = tf.summary.FileWriter(str(args.output_dir / "logs"))

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        if args.checkpoint:
            maybe_restore(sess, saver, args.checkpoint)

        lr = args.learning_rate
        gen = batch_generator(volumes, args.batch_size, args.patch_size, args.seed)

        loss_ph = tf.placeholder(tf.float32, shape=[], name="loss_summary")
        loss_summary = tf.summary.scalar("loss", loss_ph)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        global_step = 0

        for epoch in range(1, args.epochs + 1):
            epoch_loss = 0.0
            for step in range(1, args.steps_per_epoch + 1):
                batch = next(gen)
                feed = {
                    model.learning_rate: lr,
                    model.x[0]: batch,
                }
                _, loss_value = sess.run([model.train_op, model.loss_train], feed_dict=feed)
                epoch_loss += loss_value
                global_step += 1

            avg_loss = epoch_loss / args.steps_per_epoch
            summary = sess.run(loss_summary, feed_dict={loss_ph: avg_loss})
            summary_writer.add_summary(summary, global_step)
            summary_writer.flush()
            print(f"Epoch {epoch:03d}: train_loss={avg_loss:.6f}")

            if epoch % 5 == 0 or epoch == args.epochs:
                ckpt_path = saver.save(sess, str(args.output_dir / "pixelcnn_finetuned"), global_step=epoch)
                print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    train()


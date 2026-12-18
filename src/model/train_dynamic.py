"""Train the complementary temporal classifier on the original checkpoint's folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.model.static_expert import STATIC
from src.model.training import Config, run_training


def train_dynamic(dataset, checkpoint, output, *, static_labels=STATIC, add_full=True):
    base = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    folds = json.loads(Path(checkpoint).with_name("folds.json").read_text(encoding="utf-8"))
    with np.load(dataset) as data:
        if list(data["classes"]) != list(base["classes"]):
            raise ValueError("Classes do not match checkpoint")
        classes = [name for name in base["classes"] if name not in static_labels]
        if len(classes) < 2:
            raise ValueError("At least two dynamic labels are required")
        labels = data["classes"][data["y"]]
        keep = np.isin(labels, classes)
        targets = [classes.index(label) for label in labels[keep]]
        return run_training(data["X"][keep], targets, classes, data["groups"][keep],
                     out_dir=output, add_full=add_full, cfg=Config(**base["cfg"]),
                     validation_mask=~data["augmented"][keep], folds=folds["k"],
                     fixed_folds=folds["fold_by_group"], export_onnx_model=False, publish=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/cache/fewshot_dataset.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best/ensemble.pt"))
    args = parser.parse_args()
    train_dynamic(args.data, args.checkpoint, "runs/experiments/static/dynamic")


if __name__ == "__main__":
    main()

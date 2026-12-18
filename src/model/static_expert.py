"""Train and blend a single-hand alphabet classifier with the general VSL ensemble."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.features.extract import (FEATURE_DIM, FEATURE_VERSION, LEFT_MIRROR, PRESENCE_SLICE,
                                  SEQ_FEATURE_DIM, SIDE_COLUMNS, stroke_magnitude)

STATIC = frozenset("abceghiklmnortuvy") | {"dấu â,ô,ê", "dấu ơ,ư"}
RAW = SIDE_COLUMNS["left"] < FEATURE_DIM


def summarize(sequence):
    present = sequence[:, PRESENCE_SLICE] > 0.5
    side = int(present.sum(0).argmax())
    valid = present[:, side] & ~present[:, 1 - side]
    if valid.sum() < len(sequence) / 2:
        return None
    hand = sequence[valid][:, SIDE_COLUMNS[("left", "right")[side]]]
    if side == 0:
        perm, sign = LEFT_MIRROR
        hand = hand[:, perm] * sign
    return np.nan_to_num(np.median(hand[:, RAW], axis=0))


def partition_classes(sequences, labels, classes, originals, *, min_stroke=0.25, min_single=0.5, overrides=None):
    overrides = overrides or {}
    if set(overrides) - set(classes) or set(overrides.values()) - {"static", "dynamic"}:
        raise ValueError("Unknown class or invalid branch override")
    if not 0 <= min_single <= 1 or not np.isfinite(min_stroke) or min_stroke < 0:
        raise ValueError("Invalid partition thresholds")
    labels = np.asarray(labels)
    originals = np.asarray(originals, dtype=bool)
    if originals.shape != labels.shape or len(sequences) != len(labels):
        raise ValueError("Expected one label and original mask entry per sequence")
    report = {}
    for index, name in enumerate(classes):
        rows = sequences[originals & (labels == index)]
        if not len(rows):
            raise ValueError(f"No original clips for {name}")
        median = float(np.median([stroke_magnitude(row) for row in rows]))
        single = float(np.mean([summarize(row) is not None for row in rows]))
        automatic = "static" if median < min_stroke and single >= min_single else "dynamic"
        report[str(name)] = dict(originals=len(rows), median_stroke=median, single_hand_fraction=single,
                                 automatic=automatic, branch=overrides.get(name, automatic))
    return report


@dataclass
class StaticExpert:
    classes: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    static_labels: frozenset[str] | None = None

    def __post_init__(self):
        if self.static_labels is None:
            self.static_labels = STATIC.intersection(self.classes)
        if not self.static_labels.issubset(self.classes):
            raise ValueError("Unknown static labels")
        self.indices = np.array([i for i, name in enumerate(self.classes) if name in self.static_labels], dtype=int)
        shape = (len(self.indices) + 1, int(RAW.sum()))
        if (len(self.indices) < 2 or self.weights.shape != shape or self.bias.shape != shape[:1]
                or self.mean.shape != shape[1:] or self.scale.shape != shape[1:] or not (self.scale > 0).all()):
            raise ValueError("Invalid static expert dimensions or scale")

    def save(self, path):
        path = Path(path)
        if path.suffix != ".npz":
            raise ValueError("Static expert output must end in .npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, classes=self.classes, version=FEATURE_VERSION, mean=self.mean, scale=self.scale,
                 weights=self.weights, bias=self.bias, static_labels=np.asarray(self.classes)[self.indices])

    @classmethod
    def load(cls, path, classes, version):
        with np.load(path) as data:
            names = tuple(map(str, data["classes"]))
            if (len(set(names)) != len(names) or (classes is not None and names != tuple(classes))
                    or int(data["version"]) != version or version != FEATURE_VERSION):
                raise ValueError("Static expert does not match checkpoint classes or feature version")
            static = frozenset(map(str, data["static_labels"])) if "static_labels" in data else None
            return cls(names, data["mean"], data["scale"], data["weights"], data["bias"], static)

    def distribution(self, sequence):
        hand = summarize(sequence)
        if hand is None:
            return np.zeros(len(self.indices))
        logits = self.weights @ ((hand - self.mean) / self.scale) + self.bias
        probs = np.exp(logits - logits.max())
        return probs[:-1] / probs.sum()

    def fuse(self, sequences, probabilities):
        result = probabilities.copy()
        for sequence, row in zip(sequences, result, strict=True):
            scores = row[self.indices]
            if row.argmax() not in self.indices:
                continue
            static = self.distribution(sequence)
            gate = 0.5 / (1 + (stroke_magnitude(sequence) / 0.25) ** 2)
            row[self.indices] += gate * (static * scores.sum() - scores * static.sum())
        return result


class SplitExpert:
    def __init__(self, expert, temporal_classes, *, use_stroke=False):
        self.use_stroke = use_stroke
        self.expert = expert
        self.temporal = [i for i, name in enumerate(expert.classes) if name not in expert.static_labels]
        if tuple(temporal_classes) != tuple(expert.classes[i] for i in self.temporal):
            raise ValueError("Temporal classes must complement static classes in checkpoint order")

    def fuse(self, sequences, probabilities):
        result = np.zeros((len(probabilities), len(self.expert.classes)), dtype=probabilities.dtype)
        for sequence, dynamic, row in zip(sequences, probabilities, result, strict=True):
            static = self.expert.distribution(sequence)
            if self.use_stroke:
                static = static / (1 + (stroke_magnitude(sequence) / 0.4) ** 4)
            row[self.expert.indices] = static
            row[self.temporal] = dynamic * (1 - static.sum())
        return result


def train_experts(path, classes, folds=None, *, static_labels=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    with np.load(path) as data:
        sequences = data["X"]
        if tuple(data["classes"]) != tuple(classes) or sequences.ndim != 3 or sequences.shape[-1] != SEQ_FEATURE_DIM:
            raise ValueError("Dataset does not match checkpoint")
        labels, groups = data["y"], data["groups"]
        if labels.dtype.kind not in "iu" or not ((0 <= labels) & (labels < len(classes))).all():
            raise ValueError("Invalid dataset labels")
    static = STATIC.intersection(classes) if static_labels is None else frozenset(static_labels)
    if not static.issubset(classes) or not 2 <= len(static) < len(classes):
        raise ValueError("Expected at least two static labels and one other label")
    static_ids = [i for i, name in enumerate(classes) if name in static]
    targets = {index: pos for pos, index in enumerate(static_ids)}
    rows, y, fold_ids = [], [], []
    for sequence, label, group in zip(sequences, labels, groups, strict=True):
        fold = -1 if folds is None else folds[group]
        hand = summarize(sequence)
        if hand is not None:
            rows.append(hand)
            y.append(targets.get(label, len(static_ids)))
            fold_ids.append(fold)
    x, y, fold_ids = np.asarray(rows), np.asarray(y), np.asarray(fold_ids)
    experts = {}
    for fold in [-1] if folds is None else sorted(set(folds.values())):
        train = np.ones(len(y), dtype=bool) if folds is None else fold_ids != fold
        if len(np.unique(y[train])) != len(static_ids) + 1:
            raise ValueError(f"Missing static class or negative examples in fold {fold}")
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(max_iter=500, class_weight="balanced").fit(scaler.transform(x[train]), y[train])
        experts[fold] = StaticExpert(tuple(classes), scaler.mean_, scaler.scale_, model.coef_, model.intercept_, static)
    return experts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/cache/fewshot_dataset.npz"))
    parser.add_argument("--classes", type=Path, default=Path("runs/best/classes.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/experiments/static/static.npz"))
    args = parser.parse_args()
    classes = json.loads(args.classes.read_text(encoding="utf-8"))
    expert = train_experts(args.data, classes)[-1]
    expert.save(args.out)
    print(f"{len(expert.indices)} lớp tĩnh + lớp khác → {args.out}")


if __name__ == "__main__":
    main()

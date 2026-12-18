"""Split the hard simulated view into camera-only and signing-position-only parts: OOF top-1 and per-group nearest-centroid sensitivity."""

import json
import sys
import time
from dataclasses import replace

import numpy as np
import torch

from src.features.extract import FEATURE_SLICES, MOTION_SLICE, PATH_SLICE, STROKE_SLICE, process_sequence
from src.features.view import IDENTITY, features_from_landmarks, random_view, simulate_view
from src.model.benchmark import load_originals
from src.model.training import load_ensemble, normalize_features

HARD = dict(yaw=30.0, pitch=18.0, roll=8.0, distance=(0.6, 1.8), hand_size=(0.85, 1.15), shift=0.2, finger_sigma=12.0)
VIEWS = {
    "hard": lambda view: view,
    "hard_no_shift": lambda view: replace(view, shift_x=0.0, shift_y=0.0),
    "camera_only": lambda view: replace(view, shift_x=0.0, shift_y=0.0, hand_size=1.0, finger_offsets=()),
    "shift_only": lambda view: replace(IDENTITY, shift_x=view.shift_x, shift_y=view.shift_y),
}
COMPOSITE = {
    "ALL_location": ["hand_pos", "inter_hand_vec", "body_contact", "hand_contact", "face_vec", "hand_scale"],
    "ALL_handshape": ["handshape", "hand_local", "finger_curl", "hand_closure"],
    "ALL_movement": ["motion", "stroke", "path"],
}
REPORTED = ["ALL_location", "hand_pos", "body_contact", "face_vec", "ALL_handshape", "orientation", "ALL_movement"]


def main():
    torch.set_grad_enabled(False)
    ensemble, checkpoint = load_ensemble("runs/best/ensemble.pt")
    classes = [str(name) for name in checkpoint["classes"]]
    folds = json.load(open("runs/best/folds.json", encoding="utf-8"))["fold_by_group"]
    started = time.time()
    clips = [clip for clip in load_originals(with_landmarks=True) if clip.landmarks is not None]
    rng = np.random.default_rng(0)
    rows = []
    for clip in clips:
        key = f"{clip.cls}/{clip.sample_id}"
        row = dict(key=key, label=classes.index(clip.cls), fold=int(folds[key]), base=process_sequence(clip.features))
        drawn = random_view(rng, **HARD)
        for name, part in VIEWS.items():
            row[name] = process_sequence(features_from_landmarks(*simulate_view(*clip.landmarks, part(drawn))))
        rows.append(row)
    print(f"{len(rows)} clips, variants built in {time.time() - started:.1f}s", file=sys.stderr)

    width = ensemble.means.shape[-1]
    labels = np.array([row["label"] for row in rows])

    def top1(condition):
        hits = 0
        for fold in range(5):
            chosen = [row for row in rows if row["fold"] == fold]
            x = torch.as_tensor(np.stack([row[condition] for row in chosen]), dtype=torch.float32)[..., :width]
            normalized = normalize_features(x, ensemble.means[fold], ensemble.stds[fold], ensemble.presence_aware)
            predicted = ensemble.models[fold](normalized).argmax(-1).numpy()
            hits += int((predicted == np.array([row["label"] for row in chosen])).sum())
        return round(hits / len(rows), 3)

    groups = {name: np.arange(part.start, part.stop) for name, part in FEATURE_SLICES.items() if name != "presence"}
    groups["motion"] = np.arange(MOTION_SLICE.start, MOTION_SLICE.stop)
    groups["stroke"] = np.arange(STROKE_SLICE.start, STROKE_SLICE.stop)
    groups["path"] = np.arange(PATH_SLICE.start, PATH_SLICE.stop)
    for name, members in COMPOSITE.items():
        groups[name] = np.concatenate([groups[member] for member in members])

    originals = np.stack([row["base"].mean(0) for row in rows])
    center, spread = originals.mean(0), originals.std(0) + 1e-6
    originals_z = (originals - center) / spread
    present = sorted(set(labels.tolist()))
    index_of = {label: position for position, label in enumerate(present)}

    def sensitivity(condition, columns):
        original_group = originals_z[:, columns]
        shifted_group = ((np.stack([row[condition].mean(0) for row in rows]) - center) / spread)[:, columns]
        centroids = np.stack([original_group[labels == label].mean(0) for label in present])
        hits, ratios = 0, []
        for item in range(len(rows)):
            label, same = labels[item], labels == labels[item]
            loo = centroids.copy()
            if same.sum() > 1:
                loo[index_of[label]] = (original_group[same].sum(0) - original_group[item]) / (same.sum() - 1)
            distances = np.linalg.norm(loo - original_group[item], axis=1)
            hits += present[int(np.linalg.norm(loo - shifted_group[item], axis=1).argmin())] == label
            ratios.append(np.linalg.norm(shifted_group[item] - original_group[item]) / (np.delete(distances, index_of[label]).min() + 1e-9))
        return dict(nc=round(hits / len(rows), 3), shift_over_margin_median=round(float(np.median(ratios)), 3))

    report = dict(n=len(rows), hard_params=HARD, parts=list(VIEWS))
    for condition in VIEWS:
        report[condition] = dict(oof_top1=top1(condition),
                                 groups={name: sensitivity(condition, groups[name]) for name in REPORTED})
    print(json.dumps(report, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

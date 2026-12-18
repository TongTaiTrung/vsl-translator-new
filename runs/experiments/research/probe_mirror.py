"""Check mirror equivariance of the v8 feature contract: canonicalize mirrored (left-handed) clips via SIDE_COLUMNS/LEFT_MIRROR."""

import json

import numpy as np
import torch

from src.features.extract import (FEATURE_DIM, FEATURE_SLICES, LEFT_MIRROR, MOTION_SLICE, PATH_SLICE, SIDE_COLUMNS,
                                  STROKE_SLICE, _MOTION_COLS, process_sequence)
from src.features.view import features_from_landmarks
from src.model.benchmark import load_originals
from src.model.training import load_ensemble, normalize_features

POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
             (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def mirror(pose, hands, world):
    pose, hands, world = pose.copy(), hands.copy(), world.copy()
    order = np.arange(33)
    for left, right in POSE_SWAP:
        order[left], order[right] = right, left
    pose[..., 0] = 1.0 - pose[..., 0]
    pose = pose[:, order]
    hands[..., 0] = 1.0 - hands[..., 0]
    world[..., 0] = -world[..., 0]
    return pose, hands, world


def canonical(sequence):
    out = sequence.copy()
    left, right = SIDE_COLUMNS["left"], SIDE_COLUMNS["right"]
    perm, sign = LEFT_MIRROR
    out[:, right] = sequence[:, left[perm]] * sign[perm]
    out[:, left[perm]] = sequence[:, right] * sign[perm]
    inter = FEATURE_SLICES["inter_hand_vec"]
    columns = [inter.start + 1, inter.start + 2]
    columns += [FEATURE_DIM + int(np.flatnonzero(_MOTION_COLS == column)[0]) for column in columns]
    out[:, columns] *= -1.0
    return out


def main():
    torch.set_grad_enabled(False)
    ensemble, checkpoint = load_ensemble("runs/best/ensemble.pt")
    classes = [str(name) for name in checkpoint["classes"]]
    folds = json.load(open("runs/best/folds.json", encoding="utf-8"))["fold_by_group"]
    groups = {name: np.arange(part.start, part.stop) for name, part in FEATURE_SLICES.items()}
    groups["motion"] = np.arange(MOTION_SLICE.start, MOTION_SLICE.stop)
    groups["stroke"] = np.arange(STROKE_SLICE.start, STROKE_SLICE.stop)
    groups["path"] = np.arange(PATH_SLICE.start, PATH_SLICE.stop)

    identity, canon, labels, fold_of = [], [], [], []
    for clip in load_originals(with_landmarks=True):
        if clip.landmarks is None:
            continue
        identity.append(process_sequence(features_from_landmarks(*clip.landmarks)))
        canon.append(canonical(process_sequence(features_from_landmarks(*mirror(*clip.landmarks)))))
        labels.append(classes.index(clip.cls))
        fold_of.append(int(folds[f"{clip.cls}/{clip.sample_id}"]))
    identity, canon = np.stack(identity), np.stack(canon)
    labels, fold_of = np.array(labels), np.array(fold_of)

    scale = identity.reshape(-1, identity.shape[-1]).std(0) + 1e-6
    residual = {}
    for name, columns in groups.items():
        diff = np.abs(canon[..., columns] - identity[..., columns]) / scale[columns]
        per_clip = diff.reshape(len(diff), -1).max(1)
        worst = columns[int(np.argmax(diff.mean((0, 1))))]
        residual[name] = dict(dims=len(columns), mean_abs_in_std=round(float(diff.mean()), 4),
                              clips_with_max_over_0p5std=round(float((per_clip > 0.5).mean()), 3),
                              worst_column=int(worst), worst_column_mean_abs=round(float(diff.mean((0, 1)).max()), 4))

    width = ensemble.means.shape[-1]
    hits = {"identity": 0, "canonical_mirror": 0}
    for fold in range(5):
        chosen = fold_of == fold
        for name, data in (("identity", identity), ("canonical_mirror", canon)):
            x = torch.as_tensor(data[chosen], dtype=torch.float32)[..., :width]
            normalized = normalize_features(x, ensemble.means[fold], ensemble.stds[fold], ensemble.presence_aware)
            predicted = ensemble.models[fold](normalized).argmax(-1).numpy()
            hits[name] += int((predicted == labels[chosen]).sum())
    report = dict(n=int(len(labels)), oof_top1={name: round(count / len(labels), 3) for name, count in hits.items()},
                  residual_vs_identity=residual)
    print(json.dumps(report, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

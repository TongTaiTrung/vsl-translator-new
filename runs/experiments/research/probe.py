"""Inference-only probes on runs/best: left-handed mirror, simulated view shift, and feature-group reliance (OOF)."""

import json
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from src.features.extract import (FEATURE_SLICES, MOTION_SLICE, PATH_SLICE, STROKE_SLICE, process_sequence)
from src.features.view import features_from_landmarks, random_view, simulate_view
from src.model.benchmark import load_originals
from src.model.training import load_ensemble, normalize_features

HARD = dict(yaw=30.0, pitch=18.0, roll=8.0, distance=(0.6, 1.8), hand_size=(0.85, 1.15), shift=0.2, finger_sigma=12.0)
POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
             (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIN_CONF, MIN_GAP = 0.65, 0.08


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


def main():
    torch.set_grad_enabled(False)
    ensemble, checkpoint = load_ensemble("runs/best/ensemble.pt")
    classes = [str(name) for name in checkpoint["classes"]]
    folds = json.load(open("runs/best/folds.json", encoding="utf-8"))["fold_by_group"]
    started = time.time()
    clips = load_originals(with_landmarks=True)
    print(f"{len(clips)} clips loaded in {time.time() - started:.1f}s", file=sys.stderr)

    rng = np.random.default_rng(0)
    rows = []
    for clip in clips:
        key = f"{clip.cls}/{clip.sample_id}"
        row = dict(key=key, label=classes.index(clip.cls), fold=int(folds[key]),
                   base=process_sequence(clip.features))
        if clip.landmarks is not None:
            identity = features_from_landmarks(*clip.landmarks)
            row["identity_err"] = float(np.nanmax(np.abs(np.nan_to_num(identity) - np.nan_to_num(clip.features))))
            row["mirror"] = process_sequence(features_from_landmarks(*mirror(*clip.landmarks)))
            row["train_view"] = process_sequence(features_from_landmarks(*simulate_view(*clip.landmarks, random_view(rng))))
            row["hard"] = [process_sequence(features_from_landmarks(*simulate_view(*clip.landmarks, random_view(rng, **HARD))))
                           for _ in range(2)]
        rows.append(row)
    print(f"variants built in {time.time() - started:.1f}s", file=sys.stderr)

    width = ensemble.means.shape[-1]

    def probs(model_index, sequences, ablate=None):
        x = torch.as_tensor(np.stack(sequences), dtype=torch.float32)[..., :width]
        normalized = normalize_features(x, ensemble.means[model_index], ensemble.stds[model_index], ensemble.presence_aware)
        if ablate is not None:
            normalized[..., ablate] = 0.0
        return torch.softmax(ensemble.models[model_index](normalized) / ensemble.temperature, dim=-1).numpy()

    def oof(condition, ablate=None, subset=None):
        out = {}
        for fold in range(5):
            chosen = [row for row in rows if row["fold"] == fold and condition in row and (subset is None or subset(row))]
            if not chosen:
                continue
            sequences, owners = [], []
            for row in chosen:
                values = row[condition] if isinstance(row[condition], list) else [row[condition]]
                sequences += values
                owners += [row["key"]] * len(values)
            result = probs(fold, sequences, ablate)
            for owner, probability in zip(owners, result):
                out.setdefault(owner, []).append(probability)
        return out

    labels = {row["key"]: row["label"] for row in rows}

    def score(predictions):
        top1 = accepted_ok = false_accept = 0
        true_prob, count = 0.0, 0
        per_class = defaultdict(lambda: [0, 0])
        for key, probability_list in predictions.items():
            for probability in probability_list:
                ranked = np.sort(probability)[::-1]
                predicted = int(probability.argmax())
                correct = predicted == labels[key]
                accepted = ranked[0] >= MIN_CONF and ranked[0] - ranked[1] >= MIN_GAP
                top1 += correct
                accepted_ok += correct and accepted
                false_accept += (not correct) and accepted
                true_prob += probability[labels[key]]
                count += 1
                per_class[classes[labels[key]]][0] += correct
                per_class[classes[labels[key]]][1] += 1
        return dict(n=count, top1=round(top1 / count, 3), accepted_correct=round(accepted_ok / count, 3),
                    false_accept=round(false_accept / count, 3), mean_true_prob=round(true_prob / count, 3)), per_class

    report = {}
    with_landmarks = lambda row: "mirror" in row
    identity_errors = [row["identity_err"] for row in rows if "identity_err" in row]
    report["identity_max_abs_err_median"] = float(np.median(identity_errors))
    report["identity_max_abs_err_p95"] = float(np.percentile(identity_errors, 95))

    conditions = {}
    for name, condition, subset in [("base_all", "base", None), ("base_lm", "base", with_landmarks),
                                    ("train_view", "train_view", None), ("hard_view", "hard", None),
                                    ("mirror_left_handed", "mirror", None)]:
        predictions = oof(condition, subset=subset)
        conditions[name] = predictions
        summary, per_class = score(predictions)
        report[name] = summary
        if name in ("mirror_left_handed", "hard_view"):
            report[name + "_per_class"] = {cls: f"{ok}/{n}" for cls, (ok, n) in sorted(per_class.items(), key=lambda item: item[1][0] / item[1][1])}

    base, mirrored = conditions["base_lm"], conditions["mirror_left_handed"]
    tta = {}
    for key in mirrored:
        pair = [base[key][0], mirrored[key][0]]
        tta[key] = [max(pair, key=lambda probability: probability.max())]
    report["mirror_tta_max_conf"], _ = score(tta)

    mirror_predictions = Counter()
    for key, probability_list in mirrored.items():
        predicted = classes[int(probability_list[0].argmax())]
        if predicted != classes[labels[key]]:
            mirror_predictions[f"{classes[labels[key]]}->{predicted}"] += 1
    report["mirror_top_confusions"] = mirror_predictions.most_common(12)

    groups = {name: np.arange(part.start, part.stop) for name, part in FEATURE_SLICES.items() if name != "presence"}
    groups["motion"] = np.arange(MOTION_SLICE.start, MOTION_SLICE.stop)
    groups["stroke"] = np.arange(STROKE_SLICE.start, STROKE_SLICE.stop)
    groups["path"] = np.arange(PATH_SLICE.start, PATH_SLICE.stop)
    composite = {
        "ALL_location": ["hand_pos", "inter_hand_vec", "body_contact", "hand_contact", "face_vec", "hand_scale"],
        "ALL_handshape": ["handshape", "hand_local", "finger_curl", "hand_closure"],
        "ALL_movement": ["motion", "stroke", "path"],
    }
    for name, members in composite.items():
        groups[name] = np.concatenate([groups[member] for member in members])

    ablation = {}
    for name, columns in groups.items():
        base_summary, _ = score(oof("base", ablate=columns, subset=with_landmarks))
        hard_summary, _ = score(oof("hard", ablate=columns))
        ablation[name] = dict(dims=len(columns), base_top1=base_summary["top1"], base_true_prob=base_summary["mean_true_prob"],
                              hard_top1=hard_summary["top1"], hard_true_prob=hard_summary["mean_true_prob"])
    report["ablation"] = ablation

    originals = np.stack([row["base"].mean(0) for row in rows if "mirror" in row])
    hard_pooled = np.stack([row["hard"][0].mean(0) for row in rows if "mirror" in row])
    owner_labels = np.array([row["label"] for row in rows if "mirror" in row])
    owner_groups = np.array([row["key"] for row in rows if "mirror" in row])
    center, spread = originals.mean(0), originals.std(0) + 1e-6
    originals_z, hard_z = (originals - center) / spread, (hard_pooled - center) / spread
    sensitivity = {}
    for name, columns in groups.items():
        original_group, hard_group = originals_z[:, columns], hard_z[:, columns]
        centroids = np.stack([original_group[owner_labels == label].mean(0) for label in range(len(classes))
                              if (owner_labels == label).any()])
        present = [label for label in range(len(classes)) if (owner_labels == label).any()]
        index_of = {label: position for position, label in enumerate(present)}
        loo_hits = hard_hits = 0
        ratios = []
        for item in range(len(original_group)):
            label = owner_labels[item]
            same = owner_labels == label
            own_count = same.sum()
            loo_centroids = centroids.copy()
            if own_count > 1:
                loo_centroids[index_of[label]] = (original_group[same].sum(0) - original_group[item]) / (own_count - 1)
            distances = np.linalg.norm(loo_centroids - original_group[item], axis=1)
            loo_hits += present[int(distances.argmin())] == label
            hard_distances = np.linalg.norm(loo_centroids - hard_group[item], axis=1)
            hard_hits += present[int(hard_distances.argmin())] == label
            other = np.delete(distances, index_of[label])
            ratios.append(np.linalg.norm(hard_group[item] - original_group[item]) / (other.min() + 1e-9))
        sensitivity[name] = dict(dims=len(columns), nc_loo_orig=round(loo_hits / len(original_group), 3),
                                 nc_hard=round(hard_hits / len(original_group), 3),
                                 shift_over_margin_median=round(float(np.median(ratios)), 3))
    report["group_sensitivity_nearest_centroid"] = sensitivity
    print(json.dumps(report, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()

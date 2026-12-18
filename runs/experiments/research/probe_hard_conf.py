"""Top OOF confusions of runs/best fold models on simulated hard-view variants."""
import json
from collections import Counter
import numpy as np
import torch
from src.features.extract import process_sequence
from src.features.view import features_from_landmarks, random_view, simulate_view
from src.model.benchmark import load_originals
from src.model.training import load_ensemble, normalize_features

HARD = dict(yaw=30.0, pitch=18.0, roll=8.0, distance=(0.6, 1.8), hand_size=(0.85, 1.15), shift=0.2, finger_sigma=12.0)
torch.set_grad_enabled(False)
ensemble, checkpoint = load_ensemble("runs/best/ensemble.pt")
classes = [str(name) for name in checkpoint["classes"]]
folds = json.load(open("runs/best/folds.json", encoding="utf-8"))["fold_by_group"]
rng = np.random.default_rng(1)
by_fold = {fold: ([], []) for fold in range(5)}
for clip in load_originals(with_landmarks=True):
    if clip.landmarks is None:
        continue
    fold = int(folds[f"{clip.cls}/{clip.sample_id}"])
    for _ in range(3):
        by_fold[fold][0].append(process_sequence(features_from_landmarks(*simulate_view(*clip.landmarks, random_view(rng, **HARD)))))
        by_fold[fold][1].append(classes.index(clip.cls))
confusions, total, correct = Counter(), 0, 0
width = ensemble.means.shape[-1]
for fold, (sequences, labels) in by_fold.items():
    x = torch.as_tensor(np.stack(sequences), dtype=torch.float32)[..., :width]
    normalized = normalize_features(x, ensemble.means[fold], ensemble.stds[fold], ensemble.presence_aware)
    predicted = ensemble.models[fold](normalized).argmax(-1).numpy()
    for truth, guess in zip(labels, predicted):
        total += 1
        correct += truth == guess
        if truth != guess:
            confusions[f"{classes[truth]}->{classes[guess]}"] += 1
print(json.dumps(dict(n=total, top1=round(correct / total, 3), top_confusions=confusions.most_common(15)), ensure_ascii=False))

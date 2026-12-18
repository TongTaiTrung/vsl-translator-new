"""Compare held-out clips, synthetic letter pairs and saved stream replays."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from src.app.fast import make_fast_ensemble
from src.app.live_sim import PRESETS, replay
from src.features.extract import FEATURE_DIM
from src.model.predict import VSLPredictor
from src.model.static_expert import STATIC, SplitExpert, train_experts

ROOT = Path(__file__).parent
DATA = Path("data/cache/fewshot_dataset.npz")
BASE = Path("runs/best")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay_summary(path, dynamic):
    stats = read(path)
    if path.name.startswith("still_"):
        rows = [row for name, row in stats.items() if name in dynamic]
        return {"false_accept": sum(row["n"] - row.get("none", 0) for row in rows), "n": sum(row["n"] for row in rows)}
    result = {}
    for group, selected in [("static", STATIC), ("motion", dynamic), ("other", {"đ", "toi"})]:
        counts = Counter()
        for name, row in stats.items():
            if name in selected:
                counts.update(row)
        result[group] = dict(counts)
    return result


def main():
    torch.set_num_threads(1)
    predictor = VSLPredictor(BASE / "ensemble.pt", device="cpu")
    temporal = VSLPredictor(ROOT / "dynamic/ensemble.pt", device="cpu")
    folds = read(BASE / "folds.json")["fold_by_group"]
    dynamic = read(BASE / "metrics.json")["dynamic_classes"]
    expected = {key: fold for key, fold in folds.items() if key.split("/")[0] in temporal.classes}
    if read(ROOT / "dynamic/folds.json")["fold_by_group"] != expected:
        raise ValueError("Temporal folds do not match base checkpoint")
    experts = train_experts(DATA, predictor.classes, folds)
    with np.load(DATA) as data:
        mask = ~data["augmented"]
        sequences = data["X"][mask]
        labels = data["classes"][data["y"][mask]]
        fold_ids = np.array([folds[group] for group in data["groups"][mask]])
    report = {}
    for mode in ("base", "fusion", "split", "learned"):
        counts = Counter()
        for fold, expert in experts.items():
            model = make_fast_ensemble(temporal if mode in ("split", "learned") else predictor, fold)
            if mode in ("split", "learned"):
                predictor.static_expert = SplitExpert(expert, temporal.classes, use_stroke=mode == "split")
            else:
                predictor.static_expert = expert if mode == "fusion" else None
            letters = {}
            for idx in np.flatnonzero(fold_ids == fold):
                label = labels[idx]
                result = predictor.predict_processed(sequences[idx], ensemble=model)
                counts["clips"] += 1
                counts["correct"] += int(result["label"] == label)
                counts["rejected"] += int(not result["accepted"])
                group = "static" if label in STATIC else "motion" if label in dynamic else "other"
                counts[group + "_total"] += 1
                counts[group + "_correct"] += int(result["label"] == label)
                if label in STATIC:
                    letters.setdefault(label, sequences[idx, :, :FEATURE_DIM])
            names = sorted(letters)
            for a, b in zip(names, names[1:] + names[:1]):
                bridge = np.linspace(letters[a][-1], letters[b][0], 6)[1:-1]
                features = np.concatenate([letters[a], bridge, letters[b]])
                words = replay(predictor, model, features, PRESETS["fast"])
                counts["pairs"] += 1
                counts["exact_pairs"] += int(words == [a, b])
                counts["pairs_with_unexpected_label"] += int(any(word not in (a, b) for word in words))
        report[mode] = dict(counts)
        for scenario in ("clean", "hard", "fast", "still"):
            report[mode][scenario] = replay_summary(ROOT / f"{scenario}_{mode}.json", dynamic)
        print(mode, counts)
    (ROOT / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

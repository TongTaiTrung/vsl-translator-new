"""Compare continuous decoders on paired, fold-held-out synthetic sign streams."""

import argparse
import json
from collections import Counter
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.app.fast import make_fast_ensemble
from src.data.data_reader import DataHandler
from src.features.extract import active_presence
from src.model.continuous import ContinuousConfig, ContinuousDecoder
from src.model.predict import StreamConfig, VSLPredictor
from src.model.static_expert import SplitExpert, train_experts

FPS = 30


def chains(keys, rng):
    pool = sorted(keys)
    rng.shuffle(pool)
    while pool:
        chain = []
        while pool and len(chain) < 5:
            index = next((i for i, key in enumerate(pool)
                          if not chain or key.split("/")[0] != chain[-1].split("/")[0]), None)
            if index is None:
                break
            chain.append(pool.pop(index))
        yield chain


def load_clip(root, key):
    path = root / key
    files, error = DataHandler._frame_paths(path)
    if error or "augmentation" in DataHandler._read_meta(path):
        raise ValueError(f"Invalid original {key}: {error}")
    raw = np.stack([DataHandler._load_feature(file) for file in files])
    active = np.flatnonzero([active_presence(frame).any() for frame in raw])
    if not len(active):
        raise ValueError(f"No active hand in {key}")
    return raw[active[0]:active[-1] + 1]


def stream(clips, length):
    frames, starts = [], []
    lengths = [length] * len(clips) if isinstance(length, int) else length
    for raw, duration in zip(clips, lengths, strict=True):
        if frames:
            frames.extend(np.linspace(frames[-1], raw[0], round(duration / 8) + 2)[1:-1])
        starts.append(len(frames))
        frames.extend(raw[np.linspace(0, len(raw) - 1, duration).round().astype(int)])
    return frames, starts


def replay(predictor, frames, config=ContinuousConfig()):
    decoder = ContinuousDecoder(predictor, config)
    events, times = [], []
    last = None
    timeout = round(FPS * StreamConfig().no_hand_timeout)
    for i, frame in enumerate(frames):
        start = perf_counter()
        if last is not None and i - last >= timeout:
            events.extend((item.label, i) for item in decoder.flush())
            last = None
        if active_presence(frame).any():
            events.extend((item.label, i) for item in decoder.push(frame))
            last = i
        elif last is not None:
            events.extend((item.label, i) for item in decoder.pause((i - last) / FPS))
        times.append((perf_counter() - start) * 1000)
    if last is not None:
        start = perf_counter()
        for i in range(len(frames), last + timeout):
            events.extend((item.label, i) for item in decoder.pause((i - last) / FPS))
        events.extend((item.label, last + timeout) for item in decoder.flush())
        times[-1] += (perf_counter() - start) * 1000
    return events, times


def align(ref, hyp):
    costs = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    costs[:, 0] = np.arange(len(ref) + 1)
    costs[0] = np.arange(len(hyp) + 1)
    for i, a in enumerate(ref, 1):
        for j, b in enumerate(hyp, 1):
            costs[i, j] = min(costs[i-1, j-1] + (a != b), costs[i-1, j] + 1, costs[i, j-1] + 1)
    i, j = len(ref), len(hyp)
    pairs, errors = [], Counter()
    while i or j:
        if i and j and ref[i-1] == hyp[j-1]:
            pairs.append((i-1, j-1))
            i, j = i-1, j-1
        elif j and costs[i, j] == costs[i, j-1] + 1:
            errors["insertions"] += 1
            j -= 1
        elif i and costs[i, j] == costs[i-1, j] + 1:
            errors["deletions"] += 1
            i -= 1
        else:
            errors["substitutions"] += 1
            i, j = i-1, j-1
    return pairs, errors


def edits(row):
    return sum(align(row["reference"], [word for word, _ in row["events"]])[1].values())


def summarize(rows):
    errors, delays, lags, times, missed = Counter(), [], [], [], Counter()
    exact = n = 0
    for row in rows:
        pairs, edit = align(row["reference"], [word for word, _ in row["events"]])
        errors.update(edit)
        n += len(row["reference"])
        exact += not edit
        delays.extend((row["events"][j][1] - row["starts"][i]) * 1000 / FPS for i, j in pairs)
        durations = row.get("durations", [row["length"]] * len(row["reference"]))
        lags.extend((row["events"][j][1] - row["starts"][i] - durations[i]) * 1000 / FPS for i, j in pairs)
        found = {i for i, _ in pairs}
        missed.update(word for i, word in enumerate(row["reference"]) if i not in found)
        times.extend(row.get("times", ()))
    quantile = lambda values, q: float(np.percentile(values, q)) if values else None
    return dict(streams=len(rows), signs=n, exact=exact, matched=len(delays), **errors,
                wer=sum(errors.values()) / n, median_ms=quantile(delays, 50), p90_ms=quantile(delays, 90),
                median_after_end_ms=quantile(lags, 50), p90_after_end_ms=quantile(lags, 90),
                mean_compute_ms=float(np.mean(times)) if times else None, p95_compute_ms=quantile(times, 95),
                missed=dict(missed.most_common(5)))


def paired(rows, mode, reference):
    scores = {}
    for row in rows:
        scores.setdefault((row["fold"], tuple(row["keys"]), row["length"]), {})[row["mode"]] = edits(row)
    better = sum(s[mode] < s[reference] for s in scores.values())
    worse = sum(s[mode] > s[reference] for s in scores.values())
    return dict(better=better, worse=worse, same=len(scores) - better - worse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/experiments/continuous"))
    parser.add_argument("--lengths", nargs="+", type=int, default=[60, 45, 30, 20, 12, 8])
    parser.add_argument("--auto", type=Path, default=Path("runs/experiments/continuous/auto"))
    parser.add_argument("--manual", type=Path, default=Path("runs/experiments/static"))
    parser.add_argument("--data", type=Path, default=Path("data/cache/fewshot_dataset.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--adaptive", action="store_true", help="Dùng decoder thích nghi thay cho mốc so sánh cố định")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = ContinuousConfig(adaptive=args.adaptive, fast_switch=False, transition_guard=False)
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    base = VSLPredictor("runs/best/ensemble.pt", device="cpu")
    folds = json.loads(base.checkpoint_path.with_name("folds.json").read_text())["fold_by_group"]
    branches = {}
    for suffix, directory in (("", args.manual), ("_auto", args.auto)):
        dynamic = VSLPredictor(directory / "dynamic/ensemble.pt", device="cpu")
        expected = {key: f for key, f in folds.items() if key.split("/")[0] in dynamic.classes}
        if expected != json.loads(dynamic.checkpoint_path.with_name("folds.json").read_text())["fold_by_group"]:
            print(f"Bỏ qua {directory}: fold khác {base.checkpoint_path}")
            continue
        if args.full:
            from src.model.static_expert import StaticExpert
            expert = StaticExpert.load(directory / "static.npz", base.classes, base.feature_version)
            experts = {fold: expert for fold in set(folds.values())}
        else:
            static = [name for name in base.classes if name not in dynamic.classes]
            experts = train_experts(args.data, base.classes, folds, static_labels=static)
        branches[suffix] = dynamic, experts
    modes = ["base", *(mode + suffix for suffix in branches for mode in ("blend", "split"))]
    rng = np.random.default_rng(args.seed)
    rows = []
    for fold in sorted(set(folds.values())):
        models = {mode: copy(base) for mode in modes}
        for suffix, (dynamic, experts) in branches.items():
            models["blend" + suffix].static_expert = experts[fold]
            models["split" + suffix].static_expert = SplitExpert(experts[fold], dynamic.classes)
            models["split" + suffix].threshold = dynamic.threshold
        for mode, predictor in models.items():
            source = branches["_auto" if mode.endswith("_auto") else ""][0] if mode.startswith("split") else base
            predictor.ensemble = source.ensemble if args.full else make_fast_ensemble(source, fold)
        samples = list(chains([k for k, f in folds.items() if f == fold], rng))[:args.limit]
        for number, keys in enumerate(samples):
            clips = [load_clip(Path("data/processed"), key) for key in keys]
            for length in args.lengths:
                frames, starts = stream(clips, length)
                for offset in range(len(modes)):
                    mode = modes[(number + offset + fold) % len(modes)]
                    events, times = replay(models[mode], frames, config)
                    rows.append(dict(mode=mode, fold=fold, keys=keys, length=length, starts=starts,
                                     reference=[key.split("/")[0] for key in keys], events=events, times=times))
        print("fold", fold, len(rows), flush=True)
    summary = {}
    for length in [*args.lengths, "all"]:
        summary[length] = {}
        for mode in modes:
            group = [r for r in rows if r["mode"] == mode and length in ("all", r["length"])]
            summary[length][mode] = summarize(group)
            if mode != "base":
                summary[length][mode]["vs_base"] = paired([r for r in rows if length in ("all", r["length"])],
                                                          mode, "base")
            print(length, mode, summary[length][mode])
    name = "full" if args.full else "oof"
    if args.adaptive:
        name += "_adaptive"
    (args.out / f"{name}.json").write_text(json.dumps(dict(seed=args.seed, fps=FPS, summary=summary,
        rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

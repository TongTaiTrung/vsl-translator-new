"""Measure false inserts and deliberate short signs in paired held-out replays."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.app.continuous_benchmark import FPS, align, chains, load_clip, replay, stream, summarize
from src.app.decoder_benchmark import LENGTHS, MIXED, fast_in_mixed
from src.app.fast import make_fast_ensemble
from src.model.continuous import ContinuousConfig
from src.model.predict import VSLPredictor
from src.model.static_expert import STATIC


def cases(keys, rng):
    pool = defaultdict(list)
    for key in sorted(keys):
        pool[key.split("/")[0]].append(key)
    centers = sorted(pool)
    rng.shuffle(centers)
    for i, middle in enumerate(centers):
        other = [label for label in sorted(pool) if label != middle]
        first, last = rng.choice(other, 2, replace=False)
        triple = [str(rng.choice(pool[name])) for name in (first, middle, last)]
        size = (8, 12, 24)[i % 3]
        for duration in (2, 3, 4, 6, 8, 12):
            yield "bridge" if duration <= 4 else "intentional", triple, [size, duration, size]


def ordinary(fold, samples):
    for i, keys in enumerate(samples):
        shift = (i + fold) % len(MIXED)
        mixed = MIXED[shift:] + MIXED[:shift]
        interior = (45, 12, 60, 8, 12) if (i + fold) % 2 else (45, 8, 60, 12, 8)
        for length in LENGTHS:
            yield length, keys, [length] * len(keys)
        yield "mixed", keys, mixed[:len(keys)]
        yield "interior", keys, interior[:len(keys)]


def sample(root, key, cache):
    if key not in cache:
        cache[key] = load_clip(root, key)
    return cache[key]


def make_jobs(checkpoint, seed):
    group = json.loads(checkpoint.with_name("folds.json").read_text())["fold_by_group"]
    rng = np.random.default_rng(seed)
    for fold in sorted(set(group.values())):
        keys = [k for k, f in group.items() if f == fold]
        extra = list(cases(keys, np.random.default_rng([seed, fold])))
        yield fold, extra, list(ordinary(fold, chains(keys, rng)))


def run_fold(job):
    checkpoint, fold, tests, baseline, recovery = job
    torch.set_num_threads(1)
    predictor = VSLPredictor(checkpoint, device="cpu")
    predictor.ensemble = make_fast_ensemble(predictor, fold)
    rows = []
    clips = {}
    for index, (kind, keys, durations) in enumerate(tests):
        frames, starts = stream([sample(Path("data/processed"), k, clips) for k in keys], durations)
        labels = [key.split("/")[0] for key in keys]
        keep = [0, 2] if kind == "bridge" else range(len(labels))
        row = dict(fold=fold, keys=keys, length=kind, lengths=list(durations), reference=[labels[i] for i in keep],
                   starts=[starts[i] for i in keep], durations=[durations[i] for i in keep])
        if baseline is None:
            previous, _ = replay(predictor, frames, ContinuousConfig(transition_guard=recovery, recover_short_hold=False))
        else:
            old = baseline[index]
            if any(old[k] != v for k, v in row.items()):
                raise ValueError(f"Mismatched baseline at fold {fold}, row {index}")
            previous = old["current" if recovery else "previous"]
        current, _ = replay(predictor, frames, ContinuousConfig(recover_short_hold=recovery))
        rows.append(dict(row, previous=previous, current=current))
        if index % 50 == 0:
            print(f"Fold {fold}, {index}/{len(tests)}", flush=True)
    return rows


def score(rows, mode):
    selected = [dict(row, events=row[mode]) for row in rows]
    metrics = summarize(selected)
    for k in ("mean_compute_ms", "p95_compute_ms"):
        del metrics[k]
    if rows[0]["length"] == "intentional":
        delays = []
        for row in rows:
            matched, _ = align(row["reference"], [label for label, _ in row[mode]])
            delays.extend((row[mode][j][1] - row["starts"][i]) * 1000 / FPS for i, j in matched if i == 1)
        metrics["middle_matched"] = len(delays)
        metrics["middle_p90_ms"] = float(np.percentile(delays, 90)) if delays else None
    if rows[0]["length"] in ("mixed", "interior"):
        metrics["after_slow"] = fast_in_mixed(selected, after_slow=True)
    return metrics


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        kind = row["length"]
        groups[str(kind)].append(row)
        if kind in ("bridge", "intentional"):
            center = row["keys"][1].split("/")[0]
            groups[f"{kind}_{row['lengths'][1]}"].append(row)
            groups[f"{kind}_{'static' if center in STATIC else 'dynamic'}"].append(row)
        if kind in LENGTHS:
            groups["constant"].append(row)
    return {name: {mode: score(group, mode) for mode in ("previous", "current")}
            for name, group in groups.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best/ensemble.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--recovery", action="store_true", help="Compare short holds against the original transition guard")
    parser.add_argument("--transitions-only", action="store_true", help="Replay only the paired three-sign cases")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        name = "recovery.json" if args.recovery else "guard.json"
        args.out = Path("runs/experiments/continuous/transitions") / name
    if args.workers < 1:
        parser.error("workers must be positive")
    metadata = dict(seed=args.seed, fps=FPS, checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    baseline = defaultdict(list)
    if args.baseline:
        data = json.loads(args.baseline.read_text())
        if any(data.get(k) != v for k, v in metadata.items()):
            parser.error("Checkpoint, FPS or seed mismatch")
        for row in data["rows"]:
            if args.recovery and "current" not in row:
                parser.error("Use guard.json as the baseline for --recovery")
            baseline[row["fold"]].append(row)
    jobs = []
    for fold, extra, ordinary_cases in make_jobs(args.checkpoint, args.seed):
        cases_for_fold = extra if args.transitions_only else extra + ordinary_cases
        if args.baseline and len(baseline[fold]) != len(cases_for_fold):
            parser.error(f"Wrong number of baseline rows in fold {fold}")
        jobs.append((args.checkpoint, fold, cases_for_fold, baseline.get(fold), args.recovery))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(run_fold, jobs) for row in batch]
    control = "guard" if args.recovery else "guard_off"
    report = dict(**metadata, recovery=args.recovery, baseline=str(args.baseline) if args.baseline else control,
                  summary=summary(rows), held_out=summary([row for row in rows if row["fold"] >= 2]), rows=rows)
    for group, scores in report["summary"].items():
        print(group, *(f"{name} WER {stats['wer']:.2%}" for name, stats in scores.items()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()

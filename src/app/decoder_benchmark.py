"""Compare fixed and adaptive online decoding on paired constant and changing tempos."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.app.continuous_benchmark import FPS, align, chains, load_clip, paired, replay, stream, summarize
from src.app.fast import make_fast_ensemble
from src.model.continuous import ContinuousConfig
from src.model.predict import VSLPredictor

MODES = ("fixed", "adaptive")
SWITCH_MODES = ("adaptive", "fast_switch")
LENGTHS = (60, 45, 30, 20, 12, 8)
MIXED = (60, 8, 12, 45, 8)


def run_fold(job):
    fold, samples, checkpoint, full, modes, lengths = job
    torch.set_num_threads(1)
    predictor = VSLPredictor(checkpoint, device="cpu")
    if not full:
        predictor.ensemble = make_fast_ensemble(predictor, fold)
    rows = []
    for i, keys in enumerate(samples):
        clips = [load_clip(Path("data/processed"), key) for key in keys]
        shift = (i + fold) % len(MIXED)
        mixed = (MIXED[shift:] + MIXED[:shift])[:len(keys)]
        interior = (45, 12, 60, 8, 12) if (i + fold) % 2 else (45, 8, 60, 12, 8)
        profiles = {"mixed": mixed, "interior": interior[:len(keys)]}
        for j, length in enumerate(lengths):
            durations = profiles.get(length, [length] * len(keys))
            frames, starts = stream(clips, durations)
            for mode in modes if (fold + i + j) % 2 else reversed(modes):
                config = ContinuousConfig(adaptive=mode != "fixed", fast_switch=mode == "fast_switch",
                                          transition_guard=False)
                events, times = replay(predictor, frames, config)
                rows.append(dict(mode=mode, fold=fold, keys=keys, length=length, durations=durations,
                                 starts=starts, reference=[key.split("/")[0] for key in keys],
                                 events=events, times=times))
        print(f"fold {fold} {i + 1}/{len(samples)}", flush=True)
    return rows


def fast_in_mixed(rows, *, after_slow=False, interior=False):
    delays = []
    total = 0
    for row in rows:
        matched, _ = align(row["reference"], [name for name, _ in row["events"]])
        durations = row["durations"]
        quick = {i for i, duration in enumerate(durations) if duration <= 12
                 and (not after_slow or (i > 0 and durations[i-1] >= 30))
                 and (not interior or i + 1 < len(durations))}
        total += len(quick)
        delays.extend((row["events"][j][1] - row["starts"][i]) * 1000 / FPS for i, j in matched if i in quick)
    return dict(signs=total, matched=len(delays), median_ms=float(np.median(delays)) if delays else None,
                p90_ms=float(np.percentile(delays, 90)) if delays else None)


def compare(rows, modes=MODES):
    summary = {}
    groups = {length: [length] for length in (*LENGTHS, "mixed", "interior")}
    groups.update(slow=[60, 45, 30], fast=[12, 8], constant=LENGTHS)
    for name, lengths in groups.items():
        group = [row for row in rows if row["length"] in lengths]
        if not group:
            continue
        scores = {}
        for mode in modes:
            selected = [r for r in group if r["mode"] == mode]
            scores[mode] = summarize(selected)
            if name in ("mixed", "interior"):
                scores[mode]["fast_signs"] = fast_in_mixed(selected)
                scores[mode]["after_slow"] = fast_in_mixed(selected, after_slow=True)
                scores[mode]["after_slow_interior"] = fast_in_mixed(selected, after_slow=True, interior=True)
        scores["paired"] = paired(group, modes[1], modes[0])
        summary[name] = scores
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/best/ensemble.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/experiments/continuous/decoder"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--switch", action="store_true", help="So sánh chuyển nhịp nhanh với decoder thích nghi cũ")
    parser.add_argument("--transitions-only", action="store_true", help="Chỉ chạy chuỗi đổi nhịp")
    args = parser.parse_args()
    if args.workers < 1 or (args.full and args.workers != 1) or (args.limit is not None and args.limit < 1):
        parser.error("Use positive workers and limit, and one worker for full ensemble timings")
    folds = json.loads(args.checkpoint.with_name("folds.json").read_text())["fold_by_group"]
    rng = np.random.default_rng(args.seed)
    modes = SWITCH_MODES if args.switch else MODES
    lengths = ("mixed", "interior") if args.switch else ("mixed",)
    if not args.transitions_only:
        lengths = (*LENGTHS, *lengths)
    jobs = []
    for fold in sorted(set(folds.values())):
        samples = list(chains([k for k, f in folds.items() if f == fold], rng))[:args.limit]
        jobs.append((fold, samples, args.checkpoint, args.full, modes, lengths))
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [row for batch in pool.map(run_fold, jobs) for row in batch]
    else:
        rows = [row for job in jobs for row in run_fold(job)]
    report = dict(seed=args.seed, fps=FPS, checkpoint=str(args.checkpoint), full=args.full, workers=args.workers,
                  config=asdict(ContinuousConfig(fast_switch=args.switch, transition_guard=False)), summary=compare(rows, modes))
    if not args.full:
        held_out = [r for r in rows if r["fold"] not in (0, 1)]
        if held_out:
            report["held_out"] = compare(held_out, modes)
    for name, scores in report["summary"].items():
        print(name, *(f"{mode} WER {scores[mode]['wer']:.2%}" for mode in modes), scores["paired"])
    for row in rows:
        del row["times"]
    report["rows"] = rows
    args.out.mkdir(exist_ok=True, parents=True)
    name = "full" if args.full else "oof"
    if args.switch:
        name += "_switch"
    if args.transitions_only:
        name += "_transitions"
    (args.out / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

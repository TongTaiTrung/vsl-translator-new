"""Few-shot benchmark: train an encoder on base classes, register K originals of unseen classes, and score recognition and open-set rejection on the remaining originals.

Usage: python -m src.model.fewshot_eval --data data/cache/fewshot_dataset.npz --out runs/experiments/fewshot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.model.registry import SignRegistry, embed


def split_classes(classes: list[str], novel_count: int, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    if not 0 < novel_count < len(classes) - 1:
        raise ValueError("novel_count phải để lại ít nhất 2 lớp base")
    novel = sorted(rng.choice(classes, novel_count, replace=False).tolist())
    return [name for name in classes if name not in novel], novel


def hold_out_base(origins: np.ndarray, labels: np.ndarray, classes: np.ndarray, base: list[str], fraction: float,
                  rng: np.random.Generator) -> set[str]:
    held = set()
    for name in base:
        groups = sorted(set(origins[labels == list(classes).index(name)]))
        count = min(len(groups) - 1, max(1, int(round(fraction * len(groups)))))
        held.update(rng.choice(groups, count, replace=False).tolist())
    return held


def _accuracy(registry: SignRegistry, embeddings: np.ndarray, names: list[str]) -> float | None:
    if not len(names):
        return None
    predicted = [result["label"] for result in registry.predict(embeddings, top_k=1)]
    return round(float(np.mean(np.asarray(predicted) == np.asarray(names))), 4)


def evaluate_split(embeddings: np.ndarray, labels: np.ndarray, origins: np.ndarray, classes: np.ndarray, novel: list[str],
                   base_query: np.ndarray, shots: int, rng: np.random.Generator) -> dict:
    names = np.asarray(classes)[labels]
    registry_all, registry_novel, registry_base = SignRegistry(), SignRegistry(), SignRegistry()
    novel_queries, base_queries = [], np.flatnonzero(base_query)
    for name in classes:
        members = np.flatnonzero(names == name)
        if name in novel:
            if len(members) <= shots:
                continue
            support = rng.choice(members, shots, replace=False)
            novel_queries.extend(sorted(set(members) - set(support)))
            registry_novel.register(name, embeddings[support])
        else:
            pool = members[~base_query[members]]
            support = rng.choice(pool, min(shots, len(pool)), replace=False)
            registry_base.register(name, embeddings[support])
        registry_all.register(name, embeddings[support])
    novel_queries = np.asarray(novel_queries, dtype=int)
    report = {"shots": shots, "novel_queries": int(len(novel_queries)), "base_queries": int(len(base_queries)),
              "novel_way_accuracy": _accuracy(registry_novel, embeddings[novel_queries], names[novel_queries].tolist()),
              "all_way_novel_accuracy": _accuracy(registry_all, embeddings[novel_queries], names[novel_queries].tolist()),
              "all_way_base_accuracy": _accuracy(registry_all, embeddings[base_queries], names[base_queries].tolist())}
    unknown = embeddings[np.isin(names, novel)]
    if len(base_queries) and len(unknown):
        known_best = registry_base.similarities(embeddings[base_queries]).max(axis=1)
        unknown_best = registry_base.similarities(unknown).max(axis=1)
        report["open_set_auroc"] = round(float(roc_auc_score(np.r_[np.ones(len(known_best)), np.zeros(len(unknown_best))],
                                                             np.r_[known_best, unknown_best])), 4)
        threshold = np.quantile(unknown_best, 0.9)
        report["known_accept_at_90pct_unknown_reject"] = round(float((known_best >= threshold).mean()), 4)
    return report


def summary_embeddings(sequences: np.ndarray, reference: np.ndarray) -> np.ndarray:
    def summarize(values):
        return np.nan_to_num(np.concatenate([values.mean(axis=1), values.std(axis=1)], axis=1))
    reference_summary = summarize(reference)
    mean, std = reference_summary.mean(axis=0), reference_summary.std(axis=0) + 1e-3
    return ((summarize(sequences) - mean) / std).astype(np.float32)


def hybrid_embeddings(encoder: np.ndarray, summary: np.ndarray, encoder_weight: float = 0.5) -> np.ndarray:
    unit = lambda rows: rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)
    return np.concatenate([np.sqrt(encoder_weight) * unit(encoder), np.sqrt(1 - encoder_weight) * unit(summary)], axis=1).astype(np.float32)


def _mean_reports(reports: list[dict]) -> dict:
    keys = [key for key in reports[0] if isinstance(reports[0][key], float)]
    return {key: round(float(np.mean([report[key] for report in reports if report.get(key) is not None])), 4) for key in keys}


def run(args) -> dict:
    from src.model import training

    data = np.load(args.data, allow_pickle=False)
    sequences, labels, classes = data["X"], data["y"], data["classes"]
    origins, augmented = data["groups"], data["augmented"]
    original = ~augmented
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"config": vars(args), "splits": []}
    for split_index in range(args.splits):
        rng = np.random.default_rng(args.seed + split_index)
        base, novel = split_classes(list(classes), args.novel, rng)
        held = hold_out_base(origins[original], labels[original], classes, base, args.base_holdout, rng)
        base_index = {name: index for index, name in enumerate(base)}
        train = np.isin(classes[labels], base) & ~np.isin(origins, list(held))
        split_dir = out / f"split{split_index}"
        if not (split_dir / "ensemble.pt").is_file() or args.retrain:
            cfg = training.Config(head="cosine", select_after_warmup=5, seed=args.seed + split_index,
                                  **({"max_epochs": args.epochs} if args.epochs else {}))
            training.run_training(sequences[train], np.asarray([base_index[name] for name in classes[labels[train]]]), base,
                                  origins[train], out_dir=split_dir, cfg=cfg, folds=args.folds, folds_to_run=1, add_full=True,
                                  export_onnx_model=False, validation_mask=original[train], publish=False)
        ensemble, _ = training.load_ensemble(split_dir / "ensemble.pt")
        query_sequences, query_labels, query_origins = sequences[original], labels[original], origins[original]
        base_query = np.isin(query_origins, list(held))
        with torch.no_grad():
            probabilities = ensemble(torch.as_tensor(query_sequences[base_query])).numpy()
        classifier_names = np.asarray(base)[probabilities.argmax(axis=1)]
        classifier_accuracy = round(float(np.mean(classifier_names == classes[query_labels[base_query]])), 4)
        spaces = {"encoder": embed(ensemble, query_sequences),
                  "feature_summary": summary_embeddings(query_sequences, sequences[train & original])}
        spaces["hybrid"] = hybrid_embeddings(spaces["encoder"], spaces["feature_summary"])
        split_report = {"novel": novel, "held_base_groups": len(held), "base_queries": int(base_query.sum()),
                        "classifier_base_accuracy": classifier_accuracy, "results": {}}
        for space, embeddings in spaces.items():
            split_report["results"][space] = [evaluate_split(embeddings, query_labels, query_origins, classes, novel,
                                                             base_query, shots, np.random.default_rng(args.seed + shots))
                                              for shots in args.shots]
        results["splits"].append(split_report)
        print(json.dumps(split_report, ensure_ascii=False))
    results["mean"] = {"classifier_base_accuracy": round(float(np.mean([split["classifier_base_accuracy"] for split in results["splits"]])), 4)}
    results["mean"].update({space: {str(shots): _mean_reports([split["results"][space][shot_index] for split in results["splits"]])
                               for shot_index, shots in enumerate(args.shots)} for space in ("encoder", "feature_summary", "hybrid")})
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá nhận dạng ký hiệu mới bằng embedding + đăng ký vài mẫu")
    parser.add_argument("--data", required=True, help=".npz từ DataHandler.save_npz")
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", type=int, default=3)
    parser.add_argument("--novel", type=int, default=8)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--base-holdout", type=float, default=0.3)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retrain", action="store_true")
    print(json.dumps(run(parser.parse_args())["mean"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

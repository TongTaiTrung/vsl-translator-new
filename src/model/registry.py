"""Sign registry: embed clips with a trained encoder (optionally joined with a feature summary), recognise signs by cosine similarity to a few registered examples per class, and let users add new signs on top of the classifier.

Build a checkpoint's base registry: python -m src.model.registry --checkpoint runs/best/ensemble.pt --data data/cache/fewshot_dataset.npz
"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def embed(ensemble, sequences: np.ndarray, batch_size: int = 256) -> np.ndarray:
    sequences = np.asarray(sequences, dtype=np.float32)
    if sequences.ndim == 2:
        sequences = sequences[None]
    device = next(ensemble.buffers()).device
    chunks = []
    for start in range(0, len(sequences), batch_size):
        batch = torch.as_tensor(sequences[start:start + batch_size], device=device)
        _, embeddings = ensemble.logits_and_embeddings(batch)
        members = F.normalize(embeddings, dim=-1).permute(1, 0, 2).reshape(embeddings.shape[1], -1)
        chunks.append(F.normalize(members, dim=-1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def _unit(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


def sequence_summary(sequences: np.ndarray) -> np.ndarray:
    sequences = np.asarray(sequences, dtype=np.float32)
    return np.nan_to_num(np.concatenate([sequences.mean(axis=1), sequences.std(axis=1)], axis=1))


def hybrid_embeddings(encoder: np.ndarray, summary: np.ndarray, encoder_weight: float = 0.5) -> np.ndarray:
    return np.concatenate([np.sqrt(encoder_weight) * _unit(encoder), np.sqrt(1 - encoder_weight) * _unit(summary)],
                          axis=1).astype(np.float32)


class RegistryEncoder:
    def __init__(self, ensemble, summary_mean: np.ndarray | None = None, summary_std: np.ndarray | None = None,
                 encoder_weight: float = 0.5):
        if not 0 < encoder_weight <= 1:
            raise ValueError("encoder_weight phải trong (0, 1]")
        if encoder_weight < 1 and (summary_mean is None or summary_std is None):
            raise ValueError("Cần summary_mean/summary_std khi ghép feature summary")
        self.ensemble = ensemble
        self.summary_mean = None if summary_mean is None else np.asarray(summary_mean, dtype=np.float32)
        self.summary_std = None if summary_std is None else np.asarray(summary_std, dtype=np.float32)
        self.encoder_weight = float(encoder_weight)

    @classmethod
    def fit(cls, ensemble, sequences: np.ndarray, encoder_weight: float = 0.5) -> "RegistryEncoder":
        summary = sequence_summary(sequences)
        return cls(ensemble, summary.mean(axis=0), summary.std(axis=0) + 1e-3, encoder_weight)

    def encode(self, sequences: np.ndarray) -> np.ndarray:
        sequences = np.asarray(sequences, dtype=np.float32)
        if sequences.ndim == 2:
            sequences = sequences[None]
        encoded = embed(self.ensemble, sequences)
        if self.encoder_weight == 1:
            return encoded
        summary = (sequence_summary(sequences[..., :self.summary_mean.size // 2]) - self.summary_mean) / self.summary_std
        return hybrid_embeddings(encoded, summary, self.encoder_weight)


class SignRegistry:
    def __init__(self, min_similarity: float = 0.0, min_gap: float = 0.0):
        self.examples: dict[str, np.ndarray] = {}
        self.min_similarity = float(min_similarity)
        self.min_gap = float(min_gap)
        self._cache: tuple[list[str], np.ndarray] | None = None
        self.encoder: RegistryEncoder | None = None

    @property
    def classes(self) -> list[str]:
        return sorted(self.examples)

    @property
    def dim(self) -> int | None:
        return next(iter(self.examples.values())).shape[1] if self.examples else None

    def register(self, name: str, embeddings: np.ndarray) -> int:
        name = unicodedata.normalize("NFC", str(name)).strip()
        if not name:
            raise ValueError("Tên ký hiệu rỗng")
        rows = np.asarray(embeddings, dtype=np.float32)
        if rows.ndim == 1:
            rows = rows[None]
        if rows.ndim != 2 or len(rows) == 0 or not np.isfinite(rows).all():
            raise ValueError("embeddings phải là mảng (N, D) hữu hạn, N >= 1")
        if self.dim is not None and rows.shape[1] != self.dim:
            raise ValueError(f"Embedding có {rows.shape[1]} chiều, registry dùng {self.dim}")
        rows = _unit(rows)
        self.examples[name] = np.concatenate([self.examples[name], rows]) if name in self.examples else rows
        self._cache = None
        return len(self.examples[name])

    def remove(self, name: str) -> None:
        del self.examples[unicodedata.normalize("NFC", name)]
        self._cache = None

    def prototypes(self) -> tuple[list[str], np.ndarray]:
        if not self.examples:
            raise ValueError("Registry chưa có ký hiệu nào")
        if self._cache is None:
            classes = self.classes
            self._cache = (classes, _unit(np.stack([self.examples[name].mean(axis=0) for name in classes])))
        return self._cache

    def similarities(self, embeddings: np.ndarray) -> np.ndarray:
        _, prototypes = self.prototypes()
        return _unit(np.atleast_2d(embeddings)) @ prototypes.T

    def predict(self, embeddings: np.ndarray, top_k: int = 3) -> list[dict]:
        classes, _ = self.prototypes()
        results = []
        for row in self.similarities(embeddings):
            order = np.argsort(-row)[:top_k]
            best = float(row[order[0]])
            gap = best - float(row[order[1]]) if len(order) > 1 else 1.0
            reason = "unknown" if best < self.min_similarity else "ambiguous" if gap < self.min_gap else None
            results.append({"label": classes[order[0]], "similarity": round(best, 4), "similarity_gap": round(gap, 4),
                            "accepted": reason is None, "rejection_reason": reason,
                            "top": [{"label": classes[index], "similarity": round(float(row[index]), 4)} for index in order]})
        return results

    def calibrate(self, known: np.ndarray, labels: list[str], unknown: np.ndarray | None = None,
                  unknown_reject: float = 0.9, known_keep: float = 0.95) -> dict:
        classes, _ = self.prototypes()
        similarity = self.similarities(known)
        best = similarity.max(axis=1)
        correct = np.asarray([classes[index] for index in similarity.argmax(axis=1)]) == np.asarray(labels)
        if unknown is not None and len(unknown):
            unknown_best = self.similarities(unknown).max(axis=1)
            self.min_similarity = float(np.quantile(unknown_best, unknown_reject))
        else:
            unknown_best = None
            self.min_similarity = float(np.quantile(best[correct], 1.0 - known_keep)) if correct.any() else 0.0
        accepted = best >= self.min_similarity
        return {"min_similarity": round(self.min_similarity, 4),
                "known_accept": round(float(accepted.mean()), 3),
                "known_accept_correct": round(float((accepted & correct).mean()), 3),
                "unknown_accept": None if unknown_best is None else round(float((unknown_best >= self.min_similarity).mean()), 3)}

    def save(self, path: str | Path, encoder: RegistryEncoder | None = None) -> Path:
        path = Path(path)
        classes = self.classes
        space = {} if encoder is None else {"encoder_weight": np.asarray(encoder.encoder_weight),
                                            **({} if encoder.summary_mean is None else
                                               {"summary_mean": encoder.summary_mean, "summary_std": encoder.summary_std})}
        np.savez_compressed(path, names=np.asarray(classes), counts=np.asarray([len(self.examples[name]) for name in classes]),
                            embeddings=np.concatenate([self.examples[name] for name in classes]) if classes else np.zeros((0, 0)),
                            thresholds=np.asarray([self.min_similarity, self.min_gap]), **space)
        return path

    @classmethod
    def load(cls, path: str | Path, ensemble=None) -> "SignRegistry":
        with np.load(path, allow_pickle=False) as data:
            registry = cls(*data["thresholds"].tolist())
            start = 0
            for name, count in zip(data["names"].tolist(), data["counts"].tolist()):
                registry.examples[name] = data["embeddings"][start:start + count].astype(np.float32)
                start += count
            registry.encoder = None
            if ensemble is not None and "encoder_weight" in data.files:
                registry.encoder = RegistryEncoder(ensemble, data["summary_mean"] if "summary_mean" in data.files else None,
                                                   data["summary_std"] if "summary_std" in data.files else None,
                                                   float(data["encoder_weight"]))
        return registry


def leave_class_out_similarity(registry: SignRegistry, embeddings: np.ndarray, labels: list[str]) -> np.ndarray:
    classes, _ = registry.prototypes()
    similarity = registry.similarities(embeddings)
    own = np.asarray([classes.index(label) for label in labels])
    similarity[np.arange(len(own)), own] = -np.inf
    return similarity.max(axis=1)


def build_base_registry(ensemble, classes: list[str], sequences: np.ndarray, labels: list[str],
                        encoder_weight: float = 0.5, unknown_reject: float = 0.9, min_gap: float = 0.0
                        ) -> tuple[SignRegistry, RegistryEncoder]:
    labels = [unicodedata.normalize("NFC", label) for label in labels]
    missing = sorted(set(classes) - set(labels))
    if missing:
        raise ValueError(f"Thiếu mẫu gốc cho lớp: {missing}")
    keep = np.isin(labels, list(classes))
    sequences, labels = np.asarray(sequences, dtype=np.float32)[keep], list(np.asarray(labels)[keep])
    encoder = RegistryEncoder.fit(ensemble, sequences, encoder_weight)
    embeddings = encoder.encode(sequences)
    registry = SignRegistry(min_gap=min_gap)
    for name in classes:
        registry.register(name, embeddings[np.asarray(labels) == name])
    registry.min_similarity = float(np.quantile(leave_class_out_similarity(registry, embeddings, labels), unknown_reject))
    return registry, encoder


class OpenVocabulary:
    def __init__(self, base: SignRegistry, encoder: RegistryEncoder, examples: dict[str, np.ndarray], margin: float = 0.0):
        clash = sorted(set(examples) & set(base.classes))
        if clash:
            raise ValueError(f"Từ mới trùng lớp có sẵn: {clash}")
        self.base, self.encoder, self.margin = base, encoder, float(margin)
        self.user = SignRegistry()
        for name, sequences in examples.items():
            self.user.register(name, encoder.encode(sequences))

    @property
    def labels(self) -> list[str]:
        return self.user.classes

    def summary(self) -> dict:
        return {"labels": {name: len(self.user.examples[name]) for name in self.labels}}

    def apply(self, sequence: np.ndarray, result: dict, top_k: int = 3) -> dict:
        return self.apply_batch(sequence[None], [result], top_k)[0]

    def apply_batch(self, sequences: np.ndarray, results: list[dict], top_k: int = 3) -> list[dict]:
        if not self.user.examples:
            return results
        embeddings = self.encoder.encode(sequences)
        base = self.base.similarities(embeddings).max(axis=1)
        user = self.user.similarities(embeddings)
        return [self._select(result, float(best), row, top_k)
                for result, best, row in zip(results, base, user, strict=True)]

    def _select(self, result, base_best, user_row, top_k):
        order = np.argsort(-user_row)
        label, similarity = self.labels[order[0]], float(user_row[order[0]])
        runner_up = max(base_best, float(user_row[order[1]]) if len(order) > 1 else -1.0)
        match = {"label": label, "similarity": round(similarity, 4), "base_similarity": round(base_best, 4)}
        if similarity < self.base.min_similarity or similarity - runner_up <= self.margin:
            return {**result, "registry": match}
        top = [{"label": label, "confidence": similarity}] + [item for item in result["top"] if item["label"] != label]
        return {**result, "label": label, "confidence": similarity, "probability_gap": similarity - runner_up,
                "accepted": True, "rejection_reason": None, "top": top[:top_k], "registry": {**match, "selected": True}}


def main(argv=None) -> None:
    from src.model import training

    parser = argparse.ArgumentParser(description="Dựng registry gốc (prototype mỗi lớp) cho một checkpoint")
    parser.add_argument("--checkpoint", default="runs/best/ensemble.pt")
    parser.add_argument("--data", required=True, help=".npz từ DataHandler.save_npz (dùng mẫu gốc)")
    parser.add_argument("--encoder-weight", type=float, default=0.5)
    parser.add_argument("--unknown-reject", type=float, default=0.9)
    parser.add_argument("--out", default=None, help="mặc định: registry.npz cạnh checkpoint")
    args = parser.parse_args(argv)
    ensemble, checkpoint = training.load_ensemble(args.checkpoint)
    with np.load(args.data, allow_pickle=False) as data:
        original = ~data["augmented"]
        sequences = data["X"][original]
        labels = data["classes"][data["y"][original]].tolist()
    registry, encoder = build_base_registry(ensemble, list(checkpoint["classes"]), sequences, labels,
                                            args.encoder_weight, args.unknown_reject)
    out = Path(args.out) if args.out else Path(args.checkpoint).with_name("registry.npz")
    registry.save(out, encoder)
    print(f"{out}: {len(registry.classes)} lớp, min_similarity={registry.min_similarity:.3f}")


if __name__ == "__main__":
    main()

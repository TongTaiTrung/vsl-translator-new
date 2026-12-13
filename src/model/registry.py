"""Sign registry: embed clips with a trained encoder and recognise signs by cosine similarity to a few registered examples per class, with rejection of unknown and ambiguous clips."""

from __future__ import annotations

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


class SignRegistry:
    def __init__(self, min_similarity: float = 0.0, min_gap: float = 0.0):
        self.examples: dict[str, np.ndarray] = {}
        self.min_similarity = float(min_similarity)
        self.min_gap = float(min_gap)
        self._cache: tuple[list[str], np.ndarray] | None = None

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

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        classes = self.classes
        np.savez_compressed(path, names=np.asarray(classes), counts=np.asarray([len(self.examples[name]) for name in classes]),
                            embeddings=np.concatenate([self.examples[name] for name in classes]) if classes else np.zeros((0, 0)),
                            thresholds=np.asarray([self.min_similarity, self.min_gap]))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SignRegistry":
        with np.load(path, allow_pickle=False) as data:
            registry = cls(*data["thresholds"].tolist())
            start = 0
            for name, count in zip(data["names"].tolist(), data["counts"].tolist()):
                registry.examples[name] = data["embeddings"][start:start + count].astype(np.float32)
                start += count
        return registry

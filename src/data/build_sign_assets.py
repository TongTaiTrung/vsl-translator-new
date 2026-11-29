"""Export one representative landmark clip per word sign to JSON for the web text-to-sign page."""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np

WORD_SIGNS = ("xin chào", "cảm ơn", "gặp", "địa chỉ", "toi", "ten_la")
POSE_KEEP = (0, 7, 8, 11, 12, 13, 14, 15, 16)
MAX_GAP = 3
SCALE = 100


def _fill(hand: np.ndarray) -> np.ndarray:
    present = ~np.isnan(hand[:, 0, 0])
    idx = np.flatnonzero(present)
    out = hand.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= MAX_GAP + 1:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                out[t] = hand[a] * (1 - w) + hand[b] * w
    return out


def _clip_score(landmarks) -> int:
    return int((~np.isnan(landmarks["hands"][:, :, 0, 0])).sum())


def _best_clip(class_dir: Path) -> Path | None:
    best, best_score = None, -1
    for sample in sorted(class_dir.iterdir(), key=lambda p: (len(p.name), p.name)):
        path = sample / "landmarks.npz"
        if not path.is_file():
            continue
        score = _clip_score(np.load(path))
        if score > best_score:
            best, best_score = path, score
    return best


def _export(path: Path) -> dict:
    data = np.load(path)
    pose, hands = data["pose"][:, :, :2], data["hands"][:, :, :, :2]
    shoulders = pose[:, 11:13]
    origin = np.median(shoulders.mean(axis=1), axis=0)
    scale = float(np.median(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)))
    hands = np.stack([_fill(hands[:, h]) for h in range(2)], axis=1)

    def norm(a):
        return np.round(np.nan_to_num((a - origin) / scale * SCALE)).astype(int)

    pose_n = norm(pose[:, POSE_KEEP])
    hands_n = norm(hands)
    present = ~np.isnan(hands[:, :, 0, 0])
    moving = np.flatnonzero(present.any(axis=1))
    first, last = (int(moving[0]), int(moving[-1])) if len(moving) else (0, len(pose) - 1)
    frames = []
    for t in range(len(pose)):
        frames.append({
            "p": pose_n[t].tolist(),
            "h": [hands_n[t, h].tolist() if present[t, h] else None for h in range(2)],
        })
    return {"frames": frames, "span": [first, last], "key": (first + last) // 2}


def build(processed: Path, out: Path) -> None:
    signs = {}
    for class_dir in sorted(processed.iterdir()):
        name = unicodedata.normalize("NFC", class_dir.name)
        if not class_dir.is_dir() or name not in WORD_SIGNS:
            continue
        clip = _best_clip(class_dir)
        if clip is None:
            print("bỏ qua (không có landmarks.npz):", class_dir.name)
            continue
        signs[name] = _export(clip)
        print(name, clip.parent.name, len(signs[name]["frames"]), "frame")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(signs, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("đã ghi", out, f"{out.stat().st_size / 1024:.0f} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("external/vsl-web/public/signs/words.json"))
    args = parser.parse_args()
    build(args.processed, args.out)


if __name__ == "__main__":
    main()

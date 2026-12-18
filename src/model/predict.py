"""VSL prediction from feature sequences, BGR clips or live frame streams, optionally extended with user-registered signs."""

from __future__ import annotations

import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.builtin.mediapipe_builtin import LandmarkerLoader, VisionRunningMode
from src.features.extract import (FEATURE_DIM, FEATURE_VERSION, LEGACY_SEQ_FEATURE_DIM, SEQ_FEATURE_DIM, active_presence, extract,
                                  process_sequence)
from src.features.frame import frame_padding
from src.model import training
from src.model.checkpoints import latest_checkpoint

REGISTRY_FILE = "registry.npz"


@dataclass(frozen=True)
class StreamConfig:
    window_seconds: float = 2.0
    min_window_seconds: float = 1.5
    min_frames: int = 8
    predict_every: int = 3
    stability_frames: int = 3
    no_hand_timeout: float = 0.6
    mirror_data: bool = False
    top_k: int = 3
    target_fps: float | None = 15.0

    def __post_init__(self) -> None:
        if self.window_seconds <= 0 or not 0 < self.min_window_seconds <= self.window_seconds:
            raise ValueError("Window durations must be positive and min_window_seconds <= window_seconds")
        if self.min_frames < 1 or self.predict_every < 1 or self.stability_frames < 1 or self.top_k < 1:
            raise ValueError("Frame counts and top_k must be positive")
        if self.no_hand_timeout <= 0:
            raise ValueError("no_hand_timeout must be positive")
        if self.target_fps is not None and self.target_fps <= 0:
            raise ValueError("target_fps must be positive or None")


class VSLPredictor:
    static_expert = None

    def __init__(self, checkpoint_path: str | Path | None = None, *, device=None,
                 min_confidence: float = 0.65, min_probability_gap: float = 0.08,
                 allow_feature_version_mismatch: bool = False, static_expert: str | Path | None = None,
                 split_expert: bool = False, stroke_gate: bool = False) -> None:
        if split_expert and static_expert is None:
            raise ValueError("Split inference requires a static expert")
        if stroke_gate and not split_expert:
            raise ValueError("Stroke gate requires split inference")
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be in [0, 1]")
        if not 0 <= min_probability_gap <= 1:
            raise ValueError("min_probability_gap must be in [0, 1]")
        if checkpoint_path is None:
            checkpoint_path = latest_checkpoint()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)

        self.device = device or training.get_device()
        self.ensemble, self.checkpoint = training.load_ensemble(self.checkpoint_path, device=self.device)
        self.classes = tuple(self.checkpoint["classes"])
        self.target_len, self.model_dim = map(int, self.checkpoint["in_shape"])
        if self.model_dim not in (SEQ_FEATURE_DIM, LEGACY_SEQ_FEATURE_DIM):
            raise ValueError(
                f"Checkpoint expects {self.model_dim} features; current extractor outputs {SEQ_FEATURE_DIM}"
            )
        self.feature_dim = SEQ_FEATURE_DIM
        self.feature_version = int(self.checkpoint.get("feature_version", 1))
        if self.feature_version != FEATURE_VERSION and not allow_feature_version_mismatch:
            raise ValueError(
                f"Checkpoint có feature_version={self.feature_version}, "
                f"nhưng extractor hiện tại là FEATURE_VERSION={FEATURE_VERSION}. "
                "Hãy chạy lại reextract_features rồi train lại checkpoint, hoặc "
                "truyền allow_feature_version_mismatch=True nếu chắc chắn muốn bỏ qua."
            )
        self.threshold = max(float(self.checkpoint["reject_threshold"]), min_confidence)
        self.min_probability_gap = min_probability_gap
        self.split_expert = split_expert
        if split_expert:
            from src.model.static_expert import SplitExpert, StaticExpert
            expert = StaticExpert.load(static_expert, None, self.feature_version)
            self.static_expert = SplitExpert(expert, self.classes, use_stroke=stroke_gate)
            self.classes = expert.classes
            self.registry = None
            return
        if static_expert is not None:
            from src.model.static_expert import StaticExpert
            self.static_expert = StaticExpert.load(static_expert, self.classes, self.feature_version)
        self.registry = self._load_registry(self.checkpoint_path.with_name(REGISTRY_FILE))

    def _load_registry(self, path: Path):
        if not path.is_file():
            return None
        from src.model.registry import SignRegistry
        registry = SignRegistry.load(path, ensemble=self.ensemble)
        if registry.encoder is None or registry.classes != sorted(self.classes):
            warnings.warn(f"Bỏ qua {path}: không khớp lớp của checkpoint hoặc thiếu thông tin encoder", stacklevel=3)
            return None
        return registry

    def build_vocabulary(self, exemplars, *, max_per_label: int = 5):
        if self.registry is None:
            return None
        from src.model.memory import check_exemplar_features
        from src.model.registry import OpenVocabulary
        grouped: dict[str, list[np.ndarray]] = {}
        for exemplar in exemplars:
            if exemplar.label in self.classes:
                continue
            grouped.setdefault(exemplar.label, []).append(
                process_sequence(check_exemplar_features(exemplar.features), target_len=self.target_len))
        if not grouped:
            return None
        return OpenVocabulary(self.registry, self.registry.encoder,
                              {label: np.stack(items[-max_per_label:]) for label, items in grouped.items()})

    def predict_processed(self, sequence: np.ndarray, *, top_k: int = 3,
                          ensemble: training.VSLEnsemble | None = None, vocabulary=None) -> dict:
        features = np.asarray(sequence, dtype=np.float32)
        if features.shape != (self.target_len, self.feature_dim):
            raise ValueError(f"Expected processed features {(self.target_len, self.feature_dim)}, got {features.shape}")
        if np.isinf(features).any():
            raise ValueError("Features cannot contain infinity")
        if top_k < 1:
            raise ValueError("top_k must be positive")

        model = self.ensemble if ensemble is None else ensemble
        ranked = training.predict_topk(
            model, features, self.classes,
            k=min(max(top_k, 2), len(self.classes)), reject_threshold=self.threshold, static_expert=self.static_expert,
        )[0]
        result = self._format_prediction(ranked, top_k)
        match = getattr(model, "last_match", None)
        if match is not None:
            result["memory"] = dict(match)
        return result if vocabulary is None else vocabulary.apply(features, result, top_k)

    def predict_windows(self, windows: list[np.ndarray], *, top_k: int = 3, ensemble=None, vocabulary=None) -> list[dict]:
        if not windows:
            return []
        if top_k < 1:
            raise ValueError("top_k must be positive")
        batch = np.stack([process_sequence(raw, target_len=self.target_len) for raw in windows])
        model = self.ensemble if ensemble is None else ensemble
        ranked = training.predict_topk(model, batch, self.classes,
                                       k=min(max(top_k, 2), len(self.classes)), reject_threshold=self.threshold,
                                       static_expert=self.static_expert)
        results = [self._format_prediction(row, top_k) for row in ranked]
        for result, match in zip(results, getattr(ensemble, "last_matches", ())):
            result["memory"] = match
        return results if vocabulary is None else vocabulary.apply_batch(batch, results, top_k)

    def _format_prediction(self, ranked, top_k: int) -> dict:
        confident = ranked[0][0] != "unknown"
        candidates = ranked if confident else ranked[1:]
        confidence = float(candidates[0][1])
        gap = confidence - float(candidates[1][1]) if len(candidates) > 1 else 1.0
        accepted = confident and gap >= self.min_probability_gap
        return {
            "label": str(candidates[0][0]) if accepted else None,
            "confidence": confidence,
            "probability_gap": gap,
            "accepted": accepted,
            "rejection_reason": None if accepted else "ambiguous" if confident else "low_confidence",
            "top": [{"label": str(label), "confidence": float(score)} for label, score in candidates[:top_k]],
        }

    def predict_raw(self, raw_features: np.ndarray, *, top_k: int = 3, ensemble=None, vocabulary=None) -> dict:
        features = np.asarray(raw_features, dtype=np.float32)
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != FEATURE_DIM:
            raise ValueError(f"Expected nonempty raw features (frames, {FEATURE_DIM}), got {features.shape}")
        if np.isinf(features).any():
            raise ValueError("Features cannot contain infinity")
        sequence = process_sequence(features, target_len=self.target_len)
        return self.predict_processed(sequence, top_k=top_k, ensemble=ensemble, vocabulary=vocabulary)

    def predict_frames(self, frames_bgr: Iterable[np.ndarray], *, mirror_data: bool = False,
                       top_k: int = 3, fps: float | None = None) -> dict:
        features = []
        landmarkers = LandmarkerLoader(running_mode=VisionRunningMode.VIDEO)
        try:
            for frame_index, frame in enumerate(frames_bgr):
                if mirror_data:
                    frame = cv2.flip(frame, 1)
                frame = frame_padding(frame)
                timestamp = None if fps is None else round(frame_index * 1000 / fps)
                pose_result, hand_result, _ = landmarkers.detect(frame, timestamp_ms=timestamp)
                features.append(extract(pose_result, hand_result))
        finally:
            landmarkers.close()
        if not features:
            raise ValueError("At least one BGR frame is required")
        return self.predict_raw(np.stack(features), top_k=top_k)

    def open_stream(self, config: StreamConfig | None = None, *, memory=None, vocabulary=None) -> VSLStreamSession:
        session = VSLStreamSession(self, config=config)
        session.memory = memory
        session.vocabulary = vocabulary
        return session

    def build_memory(self, exemplars, *, strength: float = 0.5, **kwargs):
        if self.split_expert:
            raise ValueError("Class memory requires a full-vocabulary checkpoint")
        from src.model.memory import MemoryEnsemble
        return MemoryEnsemble(self.ensemble, self.classes, list(exemplars), target_len=self.target_len,
                              strength=strength, **kwargs)


class VSLStreamSession:

    def __init__(self, predictor: VSLPredictor, config: StreamConfig | None = None,
                 landmarkers=None) -> None:
        self.predictor = predictor
        self.config = config or StreamConfig()
        checkpoint_mirror = getattr(predictor, "checkpoint", {}).get("mirror_data")
        if checkpoint_mirror is not None and bool(checkpoint_mirror) != self.config.mirror_data:
            warnings.warn(
                f"StreamConfig.mirror_data={self.config.mirror_data} khác với "
                f"mirror_data={checkpoint_mirror} lúc thu thập dữ liệu huấn luyện; "
                "có thể khiến tay trái/phải bị đảo.",
                stacklevel=2,
            )
        self.landmarkers = landmarkers if landmarkers is not None else LandmarkerLoader(
            running_mode=VisionRunningMode.VIDEO
        )
        self.memory = None
        self.vocabulary = None
        self._closed = False
        self.reset()

    def reset(self) -> None:
        self.history: deque[tuple[float, np.ndarray]] = deque()
        self.recent_labels: deque[str | None] = deque(maxlen=self.config.stability_frames)
        self.prediction: dict | None = None
        self.stable_label: str | None = None
        self.last_hand_time: float | None = None
        self.frame_count = 0
        self.last_frame: np.ndarray | None = None
        self.last_pose_result = None
        self.last_hand_result = None
        self.last_processed: float | None = None
        self.last_state: dict | None = None

    def update_frame(self, frame_bgr: np.ndarray, *, now: float | None = None) -> dict:
        if self._closed:
            raise RuntimeError("Stream session is closed")
        now = time.monotonic() if now is None else float(now)
        fps = self.config.target_fps
        if fps and self.last_state is not None and now - self.last_processed < 1.0 / fps - 1e-3:
            return self.last_state
        self.last_processed = now
        frame = cv2.flip(frame_bgr, 1) if self.config.mirror_data else frame_bgr
        frame = frame_padding(frame)
        pose_result, hand_result, _ = self.landmarkers.detect(frame)
        feature = extract(pose_result, hand_result)

        self.last_frame = frame
        self.last_pose_result = pose_result
        self.last_hand_result = hand_result
        return self.update_features(feature, now=now)

    def update_features(self, feature: np.ndarray, *, now: float) -> dict:
        if self._closed:
            raise RuntimeError("Stream session is closed")
        now = float(now)
        hand_present = bool(active_presence(feature).any())
        if hand_present:
            self.last_hand_time = now
        if self.last_hand_time is None or now - self.last_hand_time > self.config.no_hand_timeout:
            self.history.clear()
            self.recent_labels.clear()
            self.prediction = None
            self.stable_label = None
            self.last_hand_time = None
        else:
            self.history.append((now, feature))
            while self.history and now - self.history[0][0] > self.config.window_seconds:
                self.history.popleft()
            if not hand_present:
                self.stable_label = None
                self.recent_labels.clear()

        duration = now - self.history[0][0] if self.history else 0.0
        ready = hand_present and len(self.history) >= self.config.min_frames \
            and duration >= self._min_ready_seconds()
        self.frame_count += 1
        if ready and self.frame_count % self.config.predict_every == 0:
            raw = np.stack([item[1] for item in self.history])
            self.prediction = self._predict(raw, duration)
            label = self.prediction["label"]
            self.recent_labels.append(label)
            self.stable_label = label if label and len(self.recent_labels) == self.config.stability_frames \
                and all(candidate == label for candidate in self.recent_labels) else None

        status = "idle" if self.last_hand_time is None else "collecting" if not ready \
            else "ready" if self.stable_label else "predicting"
        self.last_state = {
            "status": status,
            "prediction": self.prediction,
            "stable_label": self.stable_label,
            "hand_present": hand_present,
            "frames": len(self.history),
            "duration": float(duration),
        }
        return self.last_state

    def _min_ready_seconds(self) -> float:
        return self.config.min_window_seconds

    def _predict(self, raw: np.ndarray, duration: float) -> dict:
        extra = {key: value for key, value in (("ensemble", self.memory), ("vocabulary", self.vocabulary)) if value is not None}
        return self.predictor.predict_raw(raw, top_k=self.config.top_k, **extra)

    def close(self) -> None:
        if not self._closed:
            self.landmarkers.close()
            self._closed = True

    def __enter__(self) -> VSLStreamSession:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

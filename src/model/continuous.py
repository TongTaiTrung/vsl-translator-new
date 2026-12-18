"""Online multi-scale sign recognition with fixed-lag weighted interval scheduling."""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.builtin.mediapipe_builtin import LandmarkerLoader, VisionRunningMode
from src.features.extract import FEATURE_SLICES, REST_Y, active_presence
from src.model.predict import VSLPredictor, VSLStreamSession
from src.model.static_expert import STATIC, SplitExpert, StaticExpert

POSE_WINDOW = 6
SHORT_WINDOW = 8
SWITCH_WINDOW = 12


@dataclass(frozen=True)
class ContinuousConfig:
    windows: tuple[int, ...] = (6, 8, 12, 16, 22, 30, 38)
    stride: int = 2
    lookahead: int = 4
    early_confidence: float = 0.80
    penalty: float = 3.0
    adaptive: bool = True
    slow_after: int = 24
    slow_confidence: float = 0.84
    slow_lookahead: int = 16
    fast_switch: bool = True
    pause_seconds: float = 0.1
    transition_guard: bool = True
    recover_short_hold: bool = True

    def __post_init__(self):
        if not 0 <= self.early_confidence <= 1:
            raise ValueError("Invalid early confidence")
        if self.slow_after < 1 or self.slow_lookahead < 0 or not 0 <= self.slow_confidence <= 1:
            raise ValueError("Invalid adaptive timing or confidence")
        if not np.isfinite(self.pause_seconds) or self.pause_seconds <= 0:
            raise ValueError("Invalid pause duration")
        if not self.windows or min(self.windows) < 2 or self.stride < 1 or self.lookahead < 0 or self.penalty < 0:
            raise ValueError("Invalid window lengths, stride, lookahead or penalty")


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    label: str
    confidence: float
    gap: float
    memory: dict | None = None

    def score(self, penalty: float) -> float:
        return (self.end - self.start) * (self.confidence + self.gap) / 2 - penalty


def best_path(candidates: list[Segment], penalty: float) -> list[Segment]:
    ordered = sorted(candidates, key=lambda item: item.end)
    ends = [item.end for item in ordered]
    scores = [0.0]
    parents = []
    for i, item in enumerate(ordered):
        previous = bisect_right(ends, item.start, hi=i)
        take = scores[previous] + item.score(penalty)
        parents.append(previous if take > scores[i] else None)
        scores.append(max(take, scores[i]))

    path = []
    index = len(ordered)
    while index:
        index -= 1
        if parents[index] is not None:
            path.append(ordered[index])
            index = parents[index]
    return path[::-1]


def _pose_change(raw: np.ndarray) -> tuple[float, float, float]:
    local = raw[:, FEATURE_SLICES["hand_local"]].reshape(len(raw), 2, 5, 4, 3)
    orientation = raw[:, FEATURE_SLICES["orientation"]].reshape(len(raw), 2, 3, 3)
    position = raw[:, FEATURE_SLICES["hand_pos"]].reshape(len(raw), 2, -1, 3)

    def step(points):
        delta = np.concatenate((points[2:] - points[:-2], points[-2:] - points[:2], points[-1:] - points[:1]))
        return np.linalg.norm(delta, axis=-1).max(axis=-1)

    tips = step(local[:, :, :, -1])
    turn = step(orientation[:, :, :2])
    shift = step(position[:, :, :1, :2])
    motion = (tips + turn + 2.5 * shift) / 3
    active = position[:, :, 0, 1] <= REST_Y
    present = np.vstack((active[:-2] & active[1:-1] & active[2:], active[:-1].all(axis=0),
                         active[1:].all(axis=0), active.all(axis=0)))
    steps = np.where(present & np.isfinite(motion), motion, 0.0).max(axis=1)
    jumps = steps[:-3]
    change = min(jumps[:-1].max(), jumps[1:].max())
    spans = (max(jumps[:-1].max(), steps[-3]), max(jumps[1:].max(), steps[-2]))
    valid = active & np.isfinite(local).all(axis=(2, 3, 4)) & np.isfinite(orientation[:, :, :2]).all(axis=(2, 3))
    observed = [valid[:-1].all(axis=0).any(), valid[1:].all(axis=0).any()]
    core = np.where(observed, spans, np.inf).min()
    return float(change), float(steps[-1]), float(core)


class ContinuousDecoder:
    def __init__(self, predictor: VSLPredictor, config: ContinuousConfig = ContinuousConfig()):
        self.predictor = predictor
        self.config = config
        self.predict_options = {}
        self.frames = deque(maxlen=max(config.windows))
        self.candidates: list[Segment] = []
        self.end = self.boundary = self.scanned = 0
        self.last_change = 0
        self.last_label = None
        self.short_label = None
        self.announced = None
        self.pause_checked = False
        self.preview = None
        self.leading = None
        self.streak = 0
        self.pending = None

    def _transition_mask(self, raw, sizes, predictions) -> set[int]:
        previous = self.announced.label if self.announced else self.last_label
        if not self.config.transition_guard or previous is None or len(raw) < POSE_WINDOW:
            return set()
        expert = getattr(self.predictor, "static_expert", None)
        if isinstance(expert, SplitExpert):
            expert = expert.expert
        static = expert.static_labels if isinstance(expert, StaticExpert) else STATIC
        limits = {}
        strong_pose = False
        for size, prediction in zip(sizes, predictions, strict=True):
            label = prediction["label"]
            if not prediction["accepted"] or label == previous or not POSE_WINDOW <= size < SWITCH_WINDOW:
                continue
            strong = prediction["confidence"] >= .90
            if label in static:
                if size == POSE_WINDOW and strong:
                    strong_pose = True
                if size < SHORT_WINDOW or not strong:
                    limits[size] = (.36, size == POSE_WINDOW or prediction["confidence"] < self.config.early_confidence)
            elif size < SHORT_WINDOW and prediction["confidence"] < self.config.early_confidence:
                limits[size] = (.75, True)
        if not limits:
            return set()
        change, drift, core = _pose_change(raw[-POSE_WINDOW:])
        if self.config.recover_short_hold and strong_pose and core <= .23:
            limits.pop(POSE_WINDOW, None)
        return {size for size, (limit, check_drift) in limits.items()
                if change > limit or (check_drift and drift > 1.25 * limit)}

    def _scan(self):
        self.pending = None
        self.scanned = self.end
        raw = np.stack(self.frames)
        sizes = sorted(size for size in self.config.windows if size <= len(raw) and self.end - size >= self.boundary)
        if not sizes:
            return
        predictions = self.predictor.predict_windows([raw[-size:] for size in sizes], **self.predict_options)
        shortest = predictions[0]
        blocked = self._transition_mask(raw, sizes, predictions)
        if sizes[0] in blocked:
            self.pending = shortest["label"]
        visible = [p for size, p in zip(sizes, predictions, strict=True) if size not in blocked]
        self.preview = visible[0] if visible and visible[0]["accepted"] else max(
            visible, key=lambda p: p["confidence"], default=None)
        expert = getattr(self.predictor, "static_expert", None)
        static = expert.expert.static_labels if isinstance(expert, SplitExpert) else ()
        static_anchor = sizes[0] not in blocked and shortest["label"] in static and shortest["confidence"] >= 0.95
        for size, prediction in zip(sizes, predictions, strict=True):
            if size in blocked:
                continue
            if (static_anchor and prediction["label"] not in static
                    and shortest["confidence"] - prediction["confidence"] >= 0.1):
                continue
            if prediction["accepted"]:
                self.candidates.append(Segment(self.end - size, self.end, prediction["label"],
                                               prediction["confidence"], prediction["probability_gap"],
                                               prediction.get("memory")))

    def _wait_for_confirmation(self, final: bool) -> bool:
        if not self.config.adaptive or not self.candidates or self.end - self.last_change < self.config.slow_after:
            return False
        anchors = [s for s in self.candidates if s.label == self.last_label or s.confidence >= self.config.slow_confidence]
        if not anchors:
            return not final and self.end - self.candidates[0].end < self.config.slow_lookahead
        self.candidates = [
            s for s in self.candidates
            if s.label == self.last_label or s.confidence >= self.config.slow_confidence
            or not any(s.start < a.end and a.start < s.end for a in anchors)
        ]
        return False

    def _after_hold(self) -> bool:
        return (self.config.adaptive and self.config.fast_switch and self.last_label is not None
                and self.end - self.last_change >= self.config.slow_after)

    def _short_confirmation(self) -> str | None:
        previous = self.short_label
        self.short_label = None
        if not self._after_hold():
            return None
        short = max((s for s in self.candidates if s.end == self.end and s.end - s.start <= SHORT_WINDOW),
                    key=lambda s: s.confidence, default=None)
        if short is None or short.label == self.last_label or short.confidence < self.config.early_confidence:
            return None
        self.short_label = short.label
        if previous == short.label and short.confidence >= self.config.slow_confidence:
            return short.label
        return None

    def _decode(self, final: bool, *, pause: bool = False) -> list[Segment]:
        if self.announced is not None:
            prefix = self.announced
            self.candidates = [s for s in self.candidates if s.start >= prefix.end
                               or (s.label == prefix.label and s.end >= prefix.end)]
        confirmed = None if final else self._short_confirmation()
        if self._wait_for_confirmation(final):
            self.leading = None
            self.streak = 0
            return []
        emitted = []
        path = best_path(self.candidates, self.config.penalty)
        if pause:
            if len(path) != 1:
                return []
            item = path[0]
            if (item.label == self.last_label or item.end - item.start > SWITCH_WINDOW
                    or self.end - item.end > self.config.lookahead or item.confidence < self.config.slow_confidence):
                return []
        label = path[0].label if path and path[0].end == self.end else None
        self.streak = 0 if label is None else self.streak + 1 if label == self.leading else 1
        if not final and self.pending is not None and not path:
            self.leading = self.pending
            self.streak = 1
        else:
            self.leading = label
        for item in path:
            required = 2 if item.confidence >= self.config.early_confidence else 3
            if not final and item.end > self.end - self.config.lookahead and self.streak < required:
                if (self.announced is None and item.label == confirmed and item.confidence >= self.config.slow_confidence
                        and item.end >= self.end - self.config.stride and item.end - item.start <= SWITCH_WINDOW):
                    self.announced = item
                    emitted.append(item)
                break
            self.leading = None
            self.streak = 0
            self.boundary = item.end
            if item.label != self.last_label:
                if self.announced is None or item.label != self.announced.label:
                    emitted.append(item)
                self.announced = None
                confirmed = self.short_label = None
                self.last_label = item.label
                self.last_change = item.end
        cutoff = self.end - max(self.config.windows) - self.config.lookahead
        self.candidates = [item for item in self.candidates if item.start >= max(self.boundary, cutoff)]
        return emitted

    def push(self, feature: np.ndarray) -> list[Segment]:
        self.pause_checked = False
        self.frames.append(feature)
        self.end += 1
        if len(self.frames) < min(self.config.windows) or self.end % self.config.stride:
            return []
        self._scan()
        return self._decode(False)

    def pause(self, elapsed: float) -> list[Segment]:
        if self.pause_checked or elapsed < self.config.pause_seconds or not self._after_hold():
            return []
        self.pause_checked = True
        if self.end > self.scanned and len(self.frames) >= min(self.config.windows):
            self._scan()
        return self._decode(True, pause=True)

    def flush(self) -> list[Segment]:
        if self.end > self.scanned and len(self.frames) >= min(self.config.windows):
            self._scan()
        emitted = self._decode(True)
        self.frames.clear()
        self.pending = None
        self.candidates.clear()
        self.boundary = self.scanned = self.last_change = self.end
        self.preview = self.last_label = self.leading = self.short_label = self.announced = None
        self.pause_checked = False
        self.streak = 0
        return emitted


class ContinuousSession(VSLStreamSession):
    def __init__(self, predictor, config=None, landmarkers=None, *, decoding=ContinuousConfig()):
        self.decoding = decoding
        if landmarkers is None:
            landmarkers = LandmarkerLoader(running_mode=VisionRunningMode.VIDEO, parallel=True)
        super().__init__(predictor, config, landmarkers)

    def reset(self):
        super().reset()
        self.decoder = ContinuousDecoder(self.predictor, self.decoding)

    def update_features(self, feature: np.ndarray, *, now: float) -> dict:
        if self._closed:
            raise RuntimeError("Stream session is closed")
        present = bool(active_presence(feature).any())
        released = self.last_hand_time is not None and now - self.last_hand_time >= self.config.no_hand_timeout
        segments = []
        if released:
            segments = self.decoder.flush()
            self.last_hand_time = None
            self.history.clear()
        if present:
            self.last_hand_time = now
            self.history.append((now, feature))
            if len(self.history) > max(self.decoding.windows):
                self.history.popleft()
            segments.extend(self.decoder.push(feature))
        elif self.last_hand_time is not None:
            segments.extend(self.decoder.pause(now - self.last_hand_time))
        self.prediction = self.decoder.preview if present else None
        self.last_state = {
            "status": "idle" if self.last_hand_time is None else "predicting" if self.prediction else "collecting",
            "prediction": self.prediction,
            "stable_label": segments[-1].label if segments else None,
            "hand_present": present,
            "frames": len(self.history),
            "duration": now - self.history[0][0] if self.history else 0.0,
            "decoded": [item.label for item in segments],
            "released": released,
        }
        return self.last_state

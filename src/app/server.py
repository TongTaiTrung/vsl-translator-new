"""Flask HTTP API for VSL prediction (single clip, streaming sessions, personal memory, user-registered new signs).

Usage: python -m src.app.server --port 8000
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import secrets
import threading
import time
import unicodedata
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.serving import WSGIRequestHandler

from src.builtin.mediapipe_builtin import LandmarkerLoader, VisionRunningMode
from src.features.extract import FEATURE_DIM, active_presence, extract
from src.features.frame import frame_padding
from src.features.landmarks import dict_to_results
from src.features.schema import EXPECTED_FRAMES
from src.model.continuous import ContinuousDecoder
from src.model.memory import MAX_EXEMPLARS, MAX_FRAMES, Exemplar, check_exemplar_features
from src.model.predict import StreamConfig, VSLPredictor

DEFAULT_FPS = 15.0
MAX_TOP_K = 10
MAX_STREAM_FRAMES = 60
MIN_SAMPLE_HAND_FRAMES = 8
RELEASE_MS = round(StreamConfig().no_hand_timeout * 1000)
MAX_LABEL_LENGTH = 40
STATIC_DIR = Path(__file__).resolve().parent / "static"


class BadRequest(ValueError):
    pass


def decode_frame(data: str) -> np.ndarray:
    if not isinstance(data, str) or not data:
        raise BadRequest("Mỗi frame phải là chuỗi base64 không rỗng")
    if data.startswith("data:"):
        data = data.partition(",")[2]
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadRequest(f"Frame không phải base64 hợp lệ: {exc}") from None
    return decode_image(raw)


def decode_image(raw: bytes) -> np.ndarray:
    buffer = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if frame is None:
        raise BadRequest("Không giải mã được ảnh (cần JPEG hoặc PNG)")
    return frame


def _close_later(closable) -> None:
    threading.Thread(target=closable.close, name="landmarker-close", daemon=True).start()


class FrameFeatureExtractor:

    def __init__(self) -> None:
        self._landmarkers = LandmarkerLoader(running_mode=VisionRunningMode.VIDEO, parallel=True)

    def extract(self, frame_bgr: np.ndarray, *, timestamp_ms: int, mirror_data: bool) -> np.ndarray:
        if mirror_data:
            frame_bgr = cv2.flip(frame_bgr, 1)
        pose_result, hand_result, _ = self._landmarkers.detect(frame_padding(frame_bgr), timestamp_ms=timestamp_ms)
        return extract(pose_result, hand_result) # return the features from pose_result and hand_result

    def close(self) -> None:
        self._landmarkers.close()


def extract_features(frames_bgr: list[np.ndarray], *, fps: float, mirror_data: bool) -> np.ndarray:
    extractor = FrameFeatureExtractor()
    try:
        return np.stack([extractor.extract(frame, timestamp_ms=round(frame_index * 1000 / fps), mirror_data=mirror_data)
                         for frame_index, frame in enumerate(frames_bgr)])
    finally:
        _close_later(extractor)


def landmarks_to_features(frames) -> np.ndarray:
    try:
        return np.stack([extract(*dict_to_results(frame)) for frame in frames])
    except ValueError as exc:
        raise BadRequest(f"Landmark không hợp lệ: {exc}") from None


class StreamSession:

    def __init__(self, factory, window: int, decoder=None) -> None:
        self._factory = factory
        self._extractor = None
        self.window = window
        self.features: deque[np.ndarray] = deque(maxlen=4 * window)
        self.times: deque[int] = deque(maxlen=4 * window)
        self.last_timestamp = -1
        self.lock = threading.Lock()
        self.touched = time.monotonic()
        self.memory = None
        self.vocabulary = None
        self.decoder = decoder
        self.last_active_ms = None

    @property
    def extractor(self):
        if self._extractor is None:
            self._extractor = self._factory()
        return self._extractor

    def close(self) -> None:
        if self._extractor is not None:
            _close_later(self._extractor)
            self._extractor = None

    def next_timestamps(self, timestamps, count: int, fps: float) -> list[int]:
        if timestamps is None:
            step = 1000 / fps
            start = 0.0 if self.last_timestamp < 0 else self.last_timestamp + step
            raw = [start + step * offset for offset in range(count)]
        else:
            raw = timestamps
        result = []
        for raw_time in raw:
            self.last_timestamp = max(self.last_timestamp + 1, round(raw_time))
            result.append(self.last_timestamp)
        return result

    def clear(self) -> None:
        self.features.clear()
        self.times.clear()
        if self.decoder is not None:
            self.decoder = ContinuousDecoder(self.decoder.predictor, self.decoder.config)
            self.last_active_ms = None

    def continuous_step(self, feature, timestamp: int, top_k: int) -> dict:
        decoder = self.decoder
        decoder.predict_options = dict(top_k=top_k, ensemble=self.memory, vocabulary=self.vocabulary)
        present = feature is not None and bool(active_presence(feature).any())
        released = feature is None or (self.last_active_ms is not None and timestamp - self.last_active_ms >= RELEASE_MS)
        segments = []
        if released:
            segments.extend(decoder.flush())
            self.last_active_ms = None
        if present:
            segments.extend(decoder.push(feature))
            self.last_active_ms = timestamp
        elif self.last_active_ms is not None:
            segments.extend(decoder.pause((timestamp - self.last_active_ms) / 1000))
        commits = [dict(label=s.label, confidence=s.confidence, memory=s.memory,
                        frames=s.end - s.start, back=decoder.end - s.end) for s in segments]
        return dict(present=present, released=released, timestamp=timestamp, commits=commits)

    def _interval(self, step: float) -> float:
        return float(np.median(np.diff(self.times))) if len(self.times) > 1 else step

    def append(self, features, times, fps: float) -> None:
        self.features.extend(features)
        self.times.extend(times)
        step = 1000 / fps
        limit = self.window * step - self._interval(step) / 2
        while len(self.times) > 1 and self.times[-1] - self.times[0] > limit:
            self.times.popleft()
            self.features.popleft()

    def recent(self, window: int, fps: float) -> tuple[np.ndarray, int, int]:
        step = 1000 / fps
        interval = self._interval(step)
        times = np.asarray(self.times, dtype=np.float64)
        first = int(np.searchsorted(times, times[-1] - (window * step - interval / 2)))
        frames = lambda span: int((span + interval) / step + 0.5)
        covered = min(window, frames(times[-1] - times[first]))
        buffered = min(self.window, frames(times[-1] - times[0]))
        return np.stack(list(self.features)[first:]), covered, buffered


class StreamStore:

    def __init__(self, factory, *, window: int, max_sessions: int, idle_s: float) -> None:
        self.factory, self.window, self.max_sessions, self.idle_s = factory, window, max_sessions, idle_s
        self._sessions: dict[str, StreamSession] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    def _sweep(self) -> None:
        now = time.monotonic()
        for sid, session in list(self._sessions.items()):
            if now - session.touched > self.idle_s and not session.lock.locked():
                self._sessions.pop(sid).close()

    def open(self, memory=None, vocabulary=None, decoder=None) -> str | None:
        with self._lock:
            self._sweep()
            if len(self._sessions) >= self.max_sessions:
                return None
            sid = secrets.token_urlsafe(12)
            self._sessions[sid] = StreamSession(self.factory, self.window, decoder)
            self._sessions[sid].memory = memory
            self._sessions[sid].vocabulary = vocabulary
            return sid

    def get(self, sid: str) -> StreamSession | None:
        with self._lock:
            self._sweep()
            session = self._sessions.get(sid)
            if session is not None:
                session.touched = time.monotonic()
            return session

    def close(self, sid: str) -> bool:
        with self._lock:
            session = self._sessions.pop(sid, None)
        if session is not None:
            session.close()
        return session is not None


def _parse_options(body: dict, default_mirror_data: bool) -> tuple[float, bool, int]:
    fps = body.get("fps", DEFAULT_FPS)
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps <= 240:
        raise BadRequest("fps phải là số trong (0, 240]")
    mirror_data = body.get("mirror_data", default_mirror_data)
    if not isinstance(mirror_data, bool):
        raise BadRequest("mirror_data phải là true/false")
    top_k = body.get("top_k", 3)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise BadRequest(f"top_k phải là số nguyên trong [1, {MAX_TOP_K}]")
    return float(fps), mirror_data, top_k


def encode_features(features: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(features, dtype="<f4").tobytes()).decode("ascii")


def decode_features(data, frames) -> np.ndarray:
    if not isinstance(data, str) or isinstance(frames, bool) or not isinstance(frames, int):
        raise BadRequest("Mỗi mẫu cần 'features' (chuỗi base64) và 'frames' (số nguyên)")
    if not 1 <= frames <= MAX_FRAMES:
        raise BadRequest(f"'frames' của mẫu phải trong [1, {MAX_FRAMES}]")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("'features' của mẫu không phải base64 hợp lệ") from None
    if len(raw) != frames * FEATURE_DIM * 4:
        raise BadRequest(f"'features' của mẫu phải có {frames} x {FEATURE_DIM} số float32")
    try:
        return check_exemplar_features(np.frombuffer(raw, dtype="<f4").reshape(frames, FEATURE_DIM))
    except ValueError as exc:
        raise BadRequest(str(exc)) from None


def parse_memory(body) -> tuple[list[Exemplar], float] | None:
    if body is None:
        return None
    if not isinstance(body, dict):
        raise BadRequest("'memory' phải là JSON object")
    strength = body.get("strength", 0.5)
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 <= strength <= 1:
        raise BadRequest("'memory.strength' phải là số trong [0, 1]")
    items = body.get("exemplars", [])
    if not isinstance(items, list) or len(items) > MAX_EXEMPLARS:
        raise BadRequest(f"'memory.exemplars' phải là mảng tối đa {MAX_EXEMPLARS} mẫu")
    exemplars = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("label"), str):
            raise BadRequest("Mỗi mẫu cần 'label' là chuỗi")
        exemplars.append(Exemplar(item["label"], decode_features(item.get("features"), item.get("frames"))))
    return exemplars, float(strength)


def normalize_label(label) -> str:
    if not isinstance(label, str):
        raise BadRequest("'label' phải là chuỗi")
    label = unicodedata.normalize("NFC", " ".join(label.split()))
    if not 1 <= len(label) <= MAX_LABEL_LENGTH:
        raise BadRequest(f"'label' phải có 1–{MAX_LABEL_LENGTH} ký tự")
    return label


def memory_summary(memory, vocabulary) -> dict | None:
    if memory is None and vocabulary is None:
        return None
    summary = memory.summary() if memory is not None else {"exemplars": 0, "classes": {}, "ignored": []}
    new_labels = vocabulary.summary()["labels"] if vocabulary is not None else {}
    return {**summary, "exemplars": summary["exemplars"] + sum(new_labels.values()), "new_labels": new_labels,
            "ignored": [label for label in summary.get("ignored", []) if label not in new_labels]}


FILL_MODES = ("interp", "repeat")


def repeat_frames(features: np.ndarray, target_len: int) -> np.ndarray:
    frame_count = len(features)
    if frame_count == 0 or frame_count >= target_len:
        return features
    return features[(np.arange(target_len) * frame_count) // target_len]


def _int_option(body: dict, key: str, default: int, low: int, high: int) -> int:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise BadRequest(f"{key} phải là số nguyên trong [{low}, {high}]")
    return value


def create_app(predictor: VSLPredictor, *, expected_frames: int = EXPECTED_FRAMES,
               default_mirror_data: bool = False, feature_extractor=extract_features,
               stream_extractor_factory=FrameFeatureExtractor, max_streams: int = 8,
               stream_idle_s: float = 60.0) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
    model_lock = threading.Lock()
    streams = StreamStore(stream_extractor_factory, window=expected_frames or EXPECTED_FRAMES,
                          max_sessions=max_streams, idle_s=stream_idle_s)

    def run_model(features: np.ndarray, top_k: int, memory=None, vocabulary=None) -> dict:
        try:
            with model_lock, torch.inference_mode():
                return predictor.predict_raw(features, top_k=top_k, ensemble=memory, vocabulary=vocabulary)
        except ValueError as exc:
            raise BadRequest(str(exc)) from None

    def build_memory(parsed):
        if parsed is None or not parsed[0]:
            return None, None
        exemplars = [Exemplar(unicodedata.normalize("NFC", item.label), item.features) for item in parsed[0]]
        known = [item for item in exemplars if item.label in predictor.classes]
        try:
            with model_lock, torch.inference_mode():
                memory = predictor.build_memory(known if open_vocabulary() else exemplars, strength=parsed[1]) \
                    if known or not open_vocabulary() else None
                vocabulary = predictor.build_vocabulary(exemplars) if open_vocabulary() else None
        except ValueError as exc:
            raise BadRequest(str(exc)) from None
        return memory, vocabulary

    def open_vocabulary() -> bool:
        return getattr(predictor, "registry", None) is not None

    def count_hand_frames(features) -> int:
        return int(sum(bool(active_presence(frame).any()) for frame in features))

    def json_body() -> dict:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise BadRequest("Body phải là JSON object")
        return body

    def check_count(item_count: int, name: str) -> None:
        if item_count == 0:
            raise BadRequest(f"'{name}' không được rỗng")
        if expected_frames is not None and item_count != expected_frames:
            raise BadRequest(f"Cần đúng {expected_frames} frame, nhận {item_count}")

    def stream_body() -> tuple[dict, list[np.ndarray] | None, np.ndarray | None]:
        if request.mimetype == "multipart/form-data":
            try:
                body = json.loads(request.form.get("meta") or "{}")
            except ValueError:
                raise BadRequest("'meta' phải là chuỗi JSON") from None
            if not isinstance(body, dict):
                raise BadRequest("'meta' phải là JSON object")
            files = request.files.getlist("frames")
            if not 1 <= len(files) <= MAX_STREAM_FRAMES:
                raise BadRequest(f"'frames' phải là mảng 1–{MAX_STREAM_FRAMES} ảnh")
            return body, [decode_image(item.read()) for item in files], None
        body = json_body()
        if "landmarks" in body:
            landmarks = body["landmarks"]
            if not isinstance(landmarks, list) or not 1 <= len(landmarks) <= MAX_STREAM_FRAMES:
                raise BadRequest(f"'landmarks' phải là mảng 1–{MAX_STREAM_FRAMES} frame")
            return body, None, landmarks_to_features(landmarks)
        frames = body.get("frames")
        if not isinstance(frames, list) or not 1 <= len(frames) <= MAX_STREAM_FRAMES:
            raise BadRequest(f"'frames' phải là mảng 1–{MAX_STREAM_FRAMES} ảnh base64")
        return body, [decode_frame(item) for item in frames], None

    @app.after_request
    def allow_cors(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        response.headers["Access-Control-Max-Age"] = "86400"
        return response

    @app.errorhandler(BadRequest)
    def bad_request(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify(error="Request quá lớn (tối đa 64 MB)"), 413

    @app.get("/")
    def test_client():
        return send_from_directory(STATIC_DIR, "test_client.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", checkpoint=str(predictor.checkpoint_path), classes=list(predictor.classes),
                       expected_frames=expected_frames, feature_dim=FEATURE_DIM, open_vocabulary=open_vocabulary(),
                       stream={"window": streams.window, "active": len(streams), "max": streams.max_sessions})

    @app.route("/api/predict", methods=["POST", "OPTIONS"])
    def predict():
        if request.method == "OPTIONS":
            return "", 204
        started = time.perf_counter()
        body = json_body()
        fps, mirror_data, top_k = _parse_options(body, default_mirror_data)

        if "frames" in body:
            frames = body["frames"]
            if not isinstance(frames, list):
                raise BadRequest("'frames' phải là mảng ảnh base64")
            check_count(len(frames), "frames")
            features = feature_extractor([decode_frame(encoded_frame) for encoded_frame in frames], fps=fps, mirror_data=mirror_data)
        elif "landmarks" in body:
            landmarks = body["landmarks"]
            if not isinstance(landmarks, list):
                raise BadRequest("'landmarks' phải là mảng frame landmark")
            check_count(len(landmarks), "landmarks")
            features = landmarks_to_features(landmarks)
        elif "features" in body:
            try:
                features = np.asarray(body["features"], dtype=np.float32)
            except (TypeError, ValueError):
                raise BadRequest("'features' phải là mảng số 2 chiều") from None
            if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
                raise BadRequest(f"'features' phải có shape (frames, {FEATURE_DIM}), nhận {features.shape}")
            check_count(features.shape[0], "features")
        else:
            raise BadRequest("Thiếu 'frames' (hoặc 'landmarks' / 'features')")

        result = run_model(features, top_k)
        result.update(frames=int(features.shape[0]), hand_frames=count_hand_frames(features),
                      elapsed_ms=round((time.perf_counter() - started) * 1000, 1))
        return jsonify(result)

    @app.route("/api/stream", methods=["POST", "OPTIONS"])
    def stream_open():
        if request.method == "OPTIONS":
            return "", 204
        body = request.get_json(silent=True) if request.content_length else None
        continuous = body.get("continuous", False) if isinstance(body, dict) else False
        if not isinstance(continuous, bool):
            raise BadRequest("continuous phải là true/false")
        memory, vocabulary = build_memory(parse_memory(body.get("memory")) if isinstance(body, dict) else None)
        decoder = ContinuousDecoder(predictor) if continuous else None
        sid = streams.open(memory, vocabulary, decoder)
        if sid is None:
            return jsonify(error=f"Server đã đủ {streams.max_sessions} phiên, thử lại sau"), 503
        return jsonify(session_id=sid, window=streams.window, binary=True, landmarks=True, continuous=continuous,
                       memory=memory_summary(memory, vocabulary)), 201

    @app.route("/api/stream/<sid>/memory", methods=["POST", "OPTIONS"])
    def stream_memory(sid: str):
        if request.method == "OPTIONS":
            return "", 204
        body = json_body()
        parsed = parse_memory(body.get("memory"))
        memory, vocabulary = build_memory(parsed)
        session = streams.get(sid)
        if session is None:
            return jsonify(error="Phiên không tồn tại hoặc đã hết hạn"), 404
        with session.lock:
            session.memory, session.vocabulary = memory, vocabulary
        return jsonify(memory=memory_summary(memory, vocabulary))

    @app.route("/api/memory/sample", methods=["POST", "OPTIONS"])
    def memory_sample():
        if request.method == "OPTIONS":
            return "", 204
        body = json_body()
        label = normalize_label(body.get("label"))
        label = next((name for name in predictor.classes if name.casefold() == label.casefold()), label)
        is_new = label not in predictor.classes
        if is_new and not open_vocabulary():
            raise BadRequest("'label' phải là một lớp của checkpoint (xem /api/health); server chưa có registry để thêm từ mới")
        if "landmarks" in body:
            landmarks = body["landmarks"]
            if not isinstance(landmarks, list) or not 1 <= len(landmarks) <= MAX_FRAMES:
                raise BadRequest(f"'landmarks' phải là mảng 1–{MAX_FRAMES} frame")
            features = landmarks_to_features(landmarks)
        else:
            features = decode_features(body.get("features"), body.get("frames"))
        try:
            features = check_exemplar_features(features)
        except ValueError as exc:
            raise BadRequest(str(exc)) from None
        hand_frames = count_hand_frames(features)
        accepted = hand_frames >= max(MIN_SAMPLE_HAND_FRAMES, len(features) // 2)
        result = run_model(features, 3) if accepted else None
        warning = None
        if result is not None and result["top"][0]["label"] != label and result["top"][0]["confidence"] >= 0.9:
            warning = "model_disagrees"
        return jsonify(ok=accepted, reason=None if accepted else "few_hands", warning=warning, label=label, new_label=is_new,
                       features=encode_features(features), frames=int(len(features)), hand_frames=hand_frames,
                       prediction=result)

    @app.post("/api/stream/<sid>/flush")
    def stream_flush(sid: str):
        session = streams.get(sid)
        if session is None:
            return jsonify(error="Phiên không tồn tại hoặc đã hết hạn"), 404
        with session.lock:
            if session.decoder is None:
                raise BadRequest("Chỉ phiên liên tục mới hỗ trợ flush")
            with model_lock, torch.inference_mode():
                step = session.continuous_step(None, session.last_timestamp, 3)
            return jsonify(steps=[step], buffered=0, preview=None)

    @app.route("/api/stream/<sid>", methods=["POST", "DELETE", "OPTIONS"])
    def stream_frames(sid: str):
        if request.method == "OPTIONS":
            return "", 204
        if request.method == "DELETE":
            streams.close(sid)
            return "", 204
        started = time.perf_counter()
        body, decoded, given = stream_body()
        count = len(decoded) if decoded is not None else len(given)
        fps, mirror_data, top_k = _parse_options(body, default_mirror_data)
        timestamps = body.get("timestamps")
        if timestamps is not None and (
            not isinstance(timestamps, list) or len(timestamps) != count
            or not all(isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool) and np.isfinite(timestamp) for timestamp in timestamps)
        ):
            raise BadRequest("'timestamps' phải là mảng số, cùng độ dài với 'frames'/'landmarks'")
        reset, predict_now = body.get("reset", False), body.get("predict", True)
        if not isinstance(reset, bool) or not isinstance(predict_now, bool):
            raise BadRequest("reset/predict phải là true/false")
        window_size = _int_option(body, "window", streams.window, 1, streams.window)
        min_frames = _int_option(body, "min_frames", window_size, 1, window_size)
        fill = body.get("fill", "interp")
        if fill not in FILL_MODES:
            raise BadRequest(f"fill phải là một trong {list(FILL_MODES)}")

        session = streams.get(sid)
        if session is None:
            return jsonify(error="Phiên không tồn tại hoặc đã hết hạn"), 404
        with session.lock:
            if reset:
                session.clear()
            times = session.next_timestamps(timestamps, count, fps)
            if given is None:
                given = [session.extractor.extract(frame, timestamp_ms=timestamp_ms, mirror_data=mirror_data)
                         for frame, timestamp_ms in zip(decoded, times)]
            if session.decoder is not None:
                steps = []
                with torch.inference_mode():
                    for feature, timestamp in zip(given, times, strict=True):
                        with model_lock:
                            steps.append(session.continuous_step(feature, timestamp, top_k))
                session.touched = time.monotonic()
                return jsonify(steps=steps, buffered=len(session.decoder.frames),
                               preview=session.decoder.preview if steps[-1]["present"] else None,
                               elapsed_ms=round((time.perf_counter() - started) * 1000, 1))
            session.append(given, times, fps)
            session.touched = time.monotonic()
            recent, covered, buffered = session.recent(window_size, fps)

        ready = buffered >= min_frames
        predicted = ready and predict_now
        model_input = repeat_frames(recent, expected_frames) if fill == "repeat" else recent
        result = run_model(model_input, top_k, session.memory, session.vocabulary) if predicted else {}
        hand_frames = round(count_hand_frames(recent) * covered / len(recent))
        capture_fps = round(1000 / session._interval(1000 / fps), 1)
        result.update(ready=ready, predicted=predicted, buffered=buffered, window=window_size,
                      frames=int(recent.shape[0]), hand_frames=hand_frames, capture_fps=capture_fps,
                      elapsed_ms=round((time.perf_counter() - started) * 1000, 1))
        return jsonify(result)

    return app


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="API server dự đoán VSL từ 30 frame")
    parser.add_argument("--static-expert", type=Path, help="model chữ cái tĩnh (.npz)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="mặc định: runs/best/ensemble.pt (run mới nhất)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--frames", type=int, default=EXPECTED_FRAMES, help="số frame mỗi request; 0 = không giới hạn")
    parser.add_argument("--mirror-data", action="store_true", help="mặc định cho request không gửi mirror_data")
    parser.add_argument("--min-confidence", type=float, default=0.65)
    parser.add_argument("--min-gap", type=float, default=0.08)
    parser.add_argument("--max-streams", type=int, default=8, help="số phiên /api/stream mở cùng lúc")
    parser.add_argument("--device", default="cpu", help="thiết bị chạy model (cpu, mps, cuda); mặc định cpu")
    parser.add_argument("--torch-threads", type=int, default=1, help="số luồng torch cho model; mặc định 1")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    predictor = VSLPredictor(args.checkpoint, device=args.device, min_confidence=args.min_confidence,
                             min_probability_gap=args.min_gap, static_expert=args.static_expert)
    print(f"Model: {predictor.checkpoint_path} ({predictor.device}, {torch.get_num_threads()} luồng) | "
          f"{len(predictor.classes)} lớp: {', '.join(predictor.classes)}")
    if predictor.registry is None:
        print(f"Chưa có registry.npz khớp checkpoint nên tắt 'Thêm từ mới'. Dựng bằng: python -m src.model.registry "
              f"--checkpoint {predictor.checkpoint_path} --data data/cache/fewshot_dataset.npz")
    app = create_app(predictor, expected_frames=args.frames or None, default_mirror_data=args.mirror_data,
                     max_streams=args.max_streams)
    WSGIRequestHandler.protocol_version = "HTTP/1.1"
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()

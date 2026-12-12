"""Serve the neuron simulation page and trace webcam clips recorded in the browser through the real VSLNet."""

from __future__ import annotations

import argparse
import time

from flask import Flask, Response, jsonify, request

from src.app.server import BadRequest, decode_frame, extract_features
from src.features.extract import active_presence, process_sequence
from tools.nn_sim.export import DEFAULT_CLASSES, ROOT, Simulation

MAX_FRAMES = 120
MIN_HAND_FRAMES = 4


def create_app(simulation: Simulation, samples: list[dict]) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
    page = {"html": simulation.html(samples)}

    @app.errorhandler(BadRequest)
    def bad_request(exc):
        return jsonify(error=str(exc)), 400

    @app.get("/")
    def index():
        return Response(page["html"], mimetype="text/html")

    @app.get("/api/nn-sim/health")
    def health():
        return jsonify(ok=True)

    @app.post("/api/nn-sim/trace")
    def trace_clip():
        started = time.perf_counter()
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("frames"), list):
            raise BadRequest("Cần JSON có 'frames' là mảng ảnh base64")
        frames = body["frames"]
        if not 2 <= len(frames) <= MAX_FRAMES:
            raise BadRequest(f"Số frame phải từ 2 đến {MAX_FRAMES}, nhận {len(frames)}")
        fps = float(body.get("fps") or 15.0)
        if not 1.0 <= fps <= 60.0:
            raise BadRequest("fps phải trong khoảng 1–60")
        mirror_data = bool(body.get("mirror_data", False))
        raw = extract_features([decode_frame(frame) for frame in frames], fps=fps, mirror_data=mirror_data)
        hand_frames = int(sum(bool(active_presence(frame).any()) for frame in raw))
        if hand_frames < MIN_HAND_FRAMES:
            raise BadRequest(f"Chỉ thấy tay giơ lên ở {hand_frames}/{len(frames)} frame. Hãy giơ tay rõ trong khung hình.")
        sequence = process_sequence(raw, target_len=simulation.predictor.target_len)
        payload = simulation.sample(sequence, label=None, id=str(body.get("name") or "quay"), session="webcam")
        payload.update(frames=len(frames), hand_frames=hand_frames, elapsed_ms=round((time.perf_counter() - started) * 1000))
        return jsonify(payload)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "runs/best/ensemble.pt"))
    parser.add_argument("--model-index", type=int, default=-1)
    parser.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    simulation = Simulation(args.checkpoint, args.model_index)
    samples = simulation.dataset_samples(args.classes)
    print(f"Mở http://{args.host}:{args.port}/")
    create_app(simulation, samples).run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()

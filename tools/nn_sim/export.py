"""Export real VSLNet weights and per-neuron activations from runs/best into the interactive neuron simulation HTML."""

from __future__ import annotations

import argparse
import base64
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.data_reader import DataHandler
from src.features.extract import FEATURE_DIM, FEATURE_SLICES, MOTION_SLICE, SIDE_COLUMNS, STROKE_SLICE, _MOTION_COLS, process_sequence
from src.model import training
from src.model.predict import VSLPredictor

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("template.html")
DEFAULT_CLASSES = ["a", "b", "c", "o", "u", "dấu sắc", "dấu huyền", "xin chào", "cảm ơn", "gặp", "bạn", "toi"]
VEC3 = {"hand_pos", "inter_hand_vec", "face_vec", "hand_local", "orientation"}


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def f32(array) -> str:
    return b64(np.asarray(array, dtype=np.float32))


def q8(array) -> dict:
    values = np.asarray(array, dtype=np.float32)
    scale = float(np.abs(values).max()) / 127.0 or 1.0
    return {"s": scale, "d": b64(np.clip(np.round(values / scale), -127, 127).astype(np.int8)), "shape": list(values.shape)}


def q8_rows(matrix) -> dict:
    values = np.asarray(matrix, dtype=np.float32)
    scales = np.abs(values).max(1) / 127.0
    scales[scales == 0] = 1.0
    data = np.clip(np.round(values / scales[:, None]), -127, 127).astype(np.int8)
    return {"rs": f32(scales), "d": b64(data), "shape": list(values.shape)}


def column_names() -> list[dict]:
    side_of = {}
    for side, cols in SIDE_COLUMNS.items():
        for column in cols:
            side_of[int(column)] = side
    names = []
    for group, part in FEATURE_SLICES.items():
        size = part.stop - part.start
        for offset in range(size):
            column = part.start + offset
            side = side_of.get(column, "shared")
            local = offset - size // 2 if side == "right" and group not in ("inter_hand_vec", "hand_contact") else offset
            axis = "xyz"[local % 3] if group in VEC3 else ""
            names.append({"g": group, "side": side, "i": int(local), "axis": axis})
    for offset, source in enumerate(_MOTION_COLS):
        base = names[int(source)]
        names.append({"g": "velocity", "src": base["g"], "side": side_of.get(MOTION_SLICE.start + offset, base["side"]),
                      "i": base["i"], "axis": base["axis"]})
    for offset in range(STROKE_SLICE.stop - STROKE_SLICE.start):
        side = "left" if offset < 6 else "right"
        local = offset % 6
        names.append({"g": "stroke", "side": side, "i": local, "axis": "xyz"[local % 3],
                      "part": "index_tip" if local < 3 else "palm"})
    assert len(names) == STROKE_SLICE.stop
    return names


def export_weights(model) -> dict:
    sd = {key: value.detach().float().numpy() for key, value in model.state_dict().items()}
    stem = []
    for index in range(len(model.stem.groups)):
        stem.append({"W": q8_rows(sd[f"stem.enc.{index}.0.weight"]), "b": f32(sd[f"stem.enc.{index}.0.bias"]),
                     "g": f32(sd[f"stem.enc.{index}.1.weight"]), "be": f32(sd[f"stem.enc.{index}.1.bias"])})
    blocks = []
    for index in range(len(model.blocks)):
        prefix = f"blocks.{index}."
        blocks.append({
            "dw": [{"W": f32(sd[f"{prefix}dw.{k}.weight"][:, 0, :]), "b": f32(sd[f"{prefix}dw.{k}.bias"]),
                    "k": int(sd[f"{prefix}dw.{k}.weight"].shape[-1])} for k in range(len(model.blocks[index].dw))],
            "pw": q8_rows(sd[f"{prefix}pw.weight"][:, :, 0]), "pwb": f32(sd[f"{prefix}pw.bias"]),
            "bng": f32(sd[f"{prefix}bn.weight"]), "bnb": f32(sd[f"{prefix}bn.bias"]),
            "bnm": f32(sd[f"{prefix}bn.running_mean"]), "bnv": f32(sd[f"{prefix}bn.running_var"])})
    gru = []
    for suffix in ("", "_reverse"):
        gru.append({"Wih": q8_rows(sd[f"gru.weight_ih_l0{suffix}"]), "Whh": q8_rows(sd[f"gru.weight_hh_l0{suffix}"]),
                    "bih": f32(sd[f"gru.bias_ih_l0{suffix}"]), "bhh": f32(sd[f"gru.bias_hh_l0{suffix}"])})
    return {"stem": stem, "proj": {"W": q8_rows(sd["stem.proj.0.weight"]), "b": f32(sd["stem.proj.0.bias"]),
                                   "g": f32(sd["stem.proj.1.weight"]), "be": f32(sd["stem.proj.1.bias"])},
            "blocks": blocks, "gru": gru, "attn": {"W": f32(sd["attn.weight"][0]), "b": float(sd["attn.bias"][0])},
            "norm": {"g": f32(sd["norm.weight"]), "be": f32(sd["norm.bias"])},
            "head": {"W": q8_rows(sd["head.weight"]), "b": f32(sd["head.bias"])}}


def gru_direction(x: torch.Tensor, gru: torch.nn.GRU, reverse: bool):
    suffix = "_reverse" if reverse else ""
    w_ih, w_hh = getattr(gru, f"weight_ih_l0{suffix}"), getattr(gru, f"weight_hh_l0{suffix}")
    b_ih, b_hh = getattr(gru, f"bias_ih_l0{suffix}"), getattr(gru, f"bias_hh_l0{suffix}")
    hidden_size = gru.hidden_size
    steps = range(x.shape[0] - 1, -1, -1) if reverse else range(x.shape[0])
    h = torch.zeros(hidden_size)
    pre = torch.zeros(x.shape[0], 3 * hidden_size)
    out = torch.zeros(x.shape[0], hidden_size)
    for t in steps:
        gi = w_ih @ x[t] + b_ih
        gh = w_hh @ h + b_hh
        r_pre = gi[:hidden_size] + gh[:hidden_size]
        z_pre = gi[hidden_size:2 * hidden_size] + gh[hidden_size:2 * hidden_size]
        r, z = torch.sigmoid(r_pre), torch.sigmoid(z_pre)
        n_pre = gi[2 * hidden_size:] + r * gh[2 * hidden_size:]
        n = torch.tanh(n_pre)
        h = (1 - z) * n + z * h
        pre[t] = torch.cat([r_pre, z_pre, n_pre])
        out[t] = h
    return pre, out


@torch.no_grad()
def trace(model, normalized: np.ndarray) -> dict:
    x = torch.from_numpy(normalized).float()
    stem = model.stem
    enc_pre, enc_post = [], []
    for (start, stop), encoder in zip(stem.groups, stem.enc):
        pre = encoder[1](encoder[0](x[:, start:stop]))
        post = encoder[2](pre)
        if (start, stop) == (FEATURE_SLICES["presence"].start, FEATURE_SLICES["presence"].stop):
            post = post * stem.presence_scale
        enc_pre.append(pre)
        enc_post.append(post)
    enc_pre, enc_post = torch.cat(enc_pre, -1), torch.cat(enc_post, -1)
    proj_pre = stem.proj[1](stem.proj[0](enc_post))
    hidden = stem.proj[2](proj_pre)
    blocks = []
    current = hidden.t().unsqueeze(0)
    for block in model.blocks:
        dw = torch.cat([conv(current) for conv in block.dw], 1)
        bn = block.bn(block.pw(dw))
        current = current + block.act(bn)
        blocks.append({"dw": dw[0].t(), "bn": bn[0].t(), "out": current[0].t()})
    seq = current[0].t()
    fwd_pre, fwd = gru_direction(seq, model.gru, False)
    bwd_pre, bwd = gru_direction(seq, model.gru, True)
    h = torch.cat([fwd, bwd], -1)
    reference, _ = model.gru(seq.unsqueeze(0))
    assert torch.allclose(reference[0], h, atol=1e-4), "manual GRU mismatch"
    scores = model.attn(h)[:, 0]
    weights = torch.softmax(scores, 0)
    pool = torch.cat([(weights[:, None] * h).sum(0), h.mean(0), h.amax(0)])
    ln = model.norm(pool)
    logits = model.head(ln)
    reference_logits = model(x.unsqueeze(0))[0]
    assert torch.allclose(reference_logits, logits, atol=1e-3), "manual forward mismatch"
    return {"input": normalized, "enc": enc_pre.numpy(), "proj": proj_pre.numpy(),
            "b0dw": blocks[0]["dw"].numpy(), "b0bn": blocks[0]["bn"].numpy(), "b0out": blocks[0]["out"].numpy(),
            "b1dw": blocks[1]["dw"].numpy(), "b1bn": blocks[1]["bn"].numpy(), "b1out": blocks[1]["out"].numpy(),
            "gpre": torch.cat([fwd_pre, bwd_pre], -1).numpy(), "h": h.numpy(),
            "scores": scores.numpy(), "pool": pool.numpy(), "ln": ln.numpy(), "logits": logits.numpy(),
            "probs": torch.softmax(logits, 0).numpy()}


def pick_samples(handler: DataHandler, wanted: list[str]) -> list[int]:
    by_class: dict[str, list[int]] = {}
    for index in range(len(handler)):
        info = handler.describe(index)
        if not info["augmented"]:
            by_class.setdefault(info["class"], []).append(index)
    chosen = []
    for name in wanted:
        name = unicodedata.normalize("NFC", name)
        if by_class.get(name):
            candidates = by_class[name]
            chosen.append(candidates[len(candidates) // 2])
    return chosen


class Simulation:

    def __init__(self, checkpoint: str | Path = ROOT / "runs/best/ensemble.pt", model_index: int = -1):
        self.checkpoint_path = str(checkpoint)
        self.ensemble, self.checkpoint = training.load_ensemble(self.checkpoint_path)
        self.model_index = model_index % len(self.ensemble.models)
        self.model = self.ensemble.models[self.model_index]
        if not isinstance(self.model, training.VSLNet):
            raise SystemExit("Mô phỏng chỉ hỗ trợ arch='vslnet'")
        self.predictor = VSLPredictor(self.checkpoint_path)
        self.mean, self.std = self.ensemble.means[self.model_index], self.ensemble.stds[self.model_index]

    def sample(self, sequence: np.ndarray, **info) -> dict:
        sequence = np.asarray(sequence, dtype=np.float32)
        normalized = training.normalize_features(torch.from_numpy(sequence), self.mean, self.std,
                                                 self.ensemble.presence_aware).numpy()
        traced = trace(self.model, normalized)
        result = self.predictor.predict_processed(sequence, top_k=5)
        with torch.no_grad():
            ensemble_probs = self.ensemble(torch.from_numpy(sequence)[None])[0].numpy()
        return {
            **info, "raw": q8(sequence),
            "per_t": {key: q8(traced[key]) for key in ("input", "enc", "proj", "b0dw", "b0bn", "b0out",
                                                         "b1dw", "b1bn", "b1out", "gpre", "h")},
            "scores": f32(traced["scores"]), "pool": f32(traced["pool"]), "ln": f32(traced["ln"]),
            "logits": f32(traced["logits"]), "probs": f32(traced["probs"]), "ens": f32(ensemble_probs),
            "model_label": self.checkpoint["classes"][int(traced["logits"].argmax())],
            "result": {key: result.get(key) for key in ("label", "confidence", "accepted", "probability_gap", "rejection_reason")},
        }

    def dataset_samples(self, classes: list[str]) -> list[dict]:
        handler = DataHandler(processor=process_sequence)
        samples = []
        for index in pick_samples(handler, classes):
            sequence, _ = handler[index]
            info = handler.describe(index)
            payload = self.sample(sequence, label=info["class"], id=info["sample_id"], session=info["session"])
            samples.append(payload)
            print(f"{info['class']:>12} #{info['sample_id']}: model={payload['model_label']}"
                  f" ensemble={payload['result']['label']} ({payload['result']['confidence']:.2f})")
        return samples

    def data(self, samples: list[dict]) -> dict:
        cfg = self.checkpoint["cfg"]
        metrics_path = Path(self.checkpoint_path).with_name("metrics.json")
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        return {
            "classes": self.checkpoint["classes"], "groups": [list(map(int, g)) for g in self.checkpoint["groups"]],
            "feature_slices": {name: [part.start, part.stop] for name, part in FEATURE_SLICES.items()},
            "motion": [MOTION_SLICE.start, MOTION_SLICE.stop], "stroke": [STROKE_SLICE.start, STROKE_SLICE.stop],
            "raw_dim": FEATURE_DIM, "columns": column_names(),
            "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "model_index": self.model_index, "n_models": len(self.ensemble.models),
            "temperature": float(self.checkpoint["temperature"]),
            "reject_threshold": float(self.checkpoint["reject_threshold"]), "threshold": float(self.predictor.threshold),
            "min_gap": float(self.predictor.min_probability_gap),
            "presence_scale": float(self.model.stem.presence_scale),
            "feature_version": int(self.checkpoint.get("feature_version", 0)),
            "params": int(sum(p.numel() for p in self.model.parameters())),
            "cv_acc": metrics.get("cv_acc_mean"), "n_samples": metrics.get("n_samples"),
            "mean": f32(self.mean.numpy()), "std": f32(self.std.numpy()),
            "weights": export_weights(self.model), "samples": samples,
        }

    def html(self, samples: list[dict]) -> str:
        return TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(self.data(samples), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "runs/best/ensemble.pt"))
    parser.add_argument("--model-index", type=int, default=-1)
    parser.add_argument("--out", default=str(ROOT / "nn_simulation.html"))
    parser.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    args = parser.parse_args()
    simulation = Simulation(args.checkpoint, args.model_index)
    Path(args.out).write_text(simulation.html(simulation.dataset_samples(args.classes)), encoding="utf-8")
    print(f"Đã ghi {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

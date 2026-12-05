"""Tests that the exported ONNX model matches the PyTorch ensemble."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.features.extract import SEQ_FEATURE_DIM
from src.model.training import Config, VSLEnsemble, build_model, default_groups, export_onnx


class OnnxExportTests(unittest.TestCase):
    def test_presence_aware_ensemble_matches_pytorch(self):
        torch.manual_seed(0)
        cfg = Config(presence_norm=True)
        models = [build_model(SEQ_FEATURE_DIM, 3, default_groups(SEQ_FEATURE_DIM), cfg).eval() for _ in range(2)]
        ensemble = VSLEnsemble(models, np.zeros((2, SEQ_FEATURE_DIM)), np.ones((2, SEQ_FEATURE_DIM)),
                               presence_aware=True).eval()
        features = torch.randn(2, 30, SEQ_FEATURE_DIM)
        features[1, :, :200] = 0.0
        features[0, 0, 0] = float("nan")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "model.onnx")
            export_onnx(ensemble, path, (30, SEQ_FEATURE_DIM))
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            exported = session.run(None, {"features": features.numpy()})[0]
        with torch.inference_mode():
            expected = ensemble(features).numpy()
        np.testing.assert_allclose(exported, expected, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

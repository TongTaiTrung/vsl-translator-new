"""Tests for adding user-registered signs on top of the classifier (base registry, predictor and API)."""

import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from src.app.server import create_app
from src.features.extract import process_sequence
from src.model.memory import Exemplar
from src.model.predict import REGISTRY_FILE, VSLPredictor
from src.model.registry import OpenVocabulary, RegistryEncoder, SignRegistry, build_base_registry
from tests import test_memory
from tests.test_memory import CLASSES, clip
from tests.test_server import fake_landmarks


def _sequences(seeds):
    return np.stack([process_sequence(clip(seed), target_len=30) for seed in seeds])


class OpenVocabularyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_memory.MemoryTests.setUpClass()
        cls.directory = test_memory.MemoryTests.directory
        cls.checkpoint = Path(cls.directory.name) / "ensemble.pt"
        base = test_memory.MemoryTests.predictor
        sequences = _sequences(range(9))
        labels = [CLASSES[index % 3] for index in range(9)]
        cls.registry, cls.encoder = build_base_registry(base.ensemble, list(CLASSES), sequences, labels)
        cls.registry.save(cls.checkpoint.with_name(REGISTRY_FILE), cls.encoder)
        cls.predictor = VSLPredictor(cls.checkpoint, device="cpu", min_confidence=0.0, min_probability_gap=0.0)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_base_registry_covers_every_class_and_round_trips_its_encoder(self):
        self.assertEqual(self.registry.classes, sorted(CLASSES))
        self.assertTrue(np.isfinite(self.registry.min_similarity))
        self.assertIsNotNone(self.predictor.registry)
        loaded = self.predictor.registry.encoder
        self.assertEqual(loaded.encoder_weight, 0.5)
        sequences = _sequences([20, 21])
        np.testing.assert_allclose(loaded.encode(sequences), self.encoder.encode(sequences), atol=1e-5)
        with self.assertRaises(ValueError):
            build_base_registry(self.predictor.ensemble, list(CLASSES), _sequences([0]), [CLASSES[0]])

    def test_encoder_only_space_needs_no_summary(self):
        encoder = RegistryEncoder(self.predictor.ensemble, encoder_weight=1.0)
        self.assertEqual(encoder.encode(_sequences([3])).shape[0], 1)
        with self.assertRaises(ValueError):
            RegistryEncoder(self.predictor.ensemble, encoder_weight=0.5)

    def test_registered_sign_wins_on_its_own_clip_only_above_threshold(self):
        raw = clip(40)
        vocabulary = self.predictor.build_vocabulary([Exemplar("đi học", raw), Exemplar(CLASSES[0], clip(41))])
        self.assertEqual(vocabulary.labels, ["đi học"])
        result = self.predictor.predict_raw(raw, top_k=3, vocabulary=vocabulary)
        self.assertEqual((result["label"], result["accepted"]), ("đi học", True))
        self.assertTrue(result["registry"]["selected"])
        self.assertEqual(result["top"][0]["label"], "đi học")
        self.assertEqual(len(result["top"]), 3)

        strict = OpenVocabulary(self.predictor.registry, self.predictor.registry.encoder,
                                {"đi học": process_sequence(raw, target_len=30)[None]}, margin=10.0)
        plain = self.predictor.predict_raw(raw, top_k=3)
        kept = self.predictor.predict_raw(raw, top_k=3, vocabulary=strict)
        self.assertEqual(kept["label"], plain["label"])
        self.assertNotIn("selected", kept["registry"])

    def test_personalized_windows_match_individual_predictions(self):
        windows = [clip(40), clip(41), clip(42)]
        memory = self.predictor.build_memory([Exemplar(CLASSES[i], windows[i]) for i in range(2)])
        vocab = self.predictor.build_vocabulary([Exemplar("đi học", windows[-1])])
        batch = self.predictor.predict_windows(windows, ensemble=memory, vocabulary=vocab)
        for window, result in zip(windows, batch, strict=True):
            single = self.predictor.predict_raw(window, ensemble=memory, vocabulary=vocab)
            self.assertEqual(result["label"], single["label"])
            self.assertEqual(result["memory"]["label"], single["memory"]["label"])
            self.assertAlmostEqual(result["confidence"], single["confidence"], places=5)
        self.assertEqual(batch[-1]["label"], "đi học")

    def test_new_label_cannot_shadow_a_class_and_known_labels_build_nothing(self):
        with self.assertRaises(ValueError):
            OpenVocabulary(self.predictor.registry, self.predictor.registry.encoder,
                           {CLASSES[0]: _sequences([1])})
        self.assertIsNone(self.predictor.build_vocabulary([Exemplar(CLASSES[1], clip(2))]))

    def test_registry_for_other_classes_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "ensemble.pt"
            shutil.copy(self.checkpoint, checkpoint)
            other = SignRegistry()
            other.register("khác", np.ones(4))
            other.save(checkpoint.with_name(REGISTRY_FILE), self.encoder)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                predictor = VSLPredictor(checkpoint, device="cpu")
        self.assertIsNone(predictor.registry)
        self.assertTrue(any("registry" in str(item.message) for item in caught))


class OpenVocabularyServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OpenVocabularyTests.setUpClass()
        cls.predictor, cls.directory = OpenVocabularyTests.predictor, OpenVocabularyTests.directory

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        self.client = create_app(self.predictor).test_client()
        self.frames = [fake_landmarks(seed=700 + index) for index in range(30)]

    def test_health_reports_open_vocabulary(self):
        self.assertTrue(self.client.get("/api/health").get_json()["open_vocabulary"])

    def test_sample_accepts_new_label_and_normalizes_it(self):
        body = self.client.post("/api/memory/sample", json={"label": "  đi   học ", "landmarks": self.frames}).get_json()
        self.assertTrue(body["ok"])
        self.assertEqual((body["label"], body["new_label"]), ("đi học", True))
        known = self.client.post("/api/memory/sample", json={"label": CLASSES[0].upper(), "landmarks": self.frames}).get_json()
        self.assertEqual((known["label"], known["new_label"]), (CLASSES[0], False))
        for label in ["", "   ", "x" * 41, 5]:
            with self.subTest(label=label):
                response = self.client.post("/api/memory/sample", json={"label": label, "landmarks": self.frames})
                self.assertEqual(response.status_code, 400)

    def test_stream_recognizes_registered_sign(self):
        sample = self.client.post("/api/memory/sample", json={"label": "đi học", "landmarks": self.frames}).get_json()
        memory = {"strength": 0.5, "exemplars": [{"label": "đi học", "features": sample["features"], "frames": sample["frames"]}]}
        opened = self.client.post("/api/stream", json={"memory": memory})
        self.assertEqual(opened.status_code, 201, opened.get_json())
        summary = opened.get_json()["memory"]
        self.assertEqual((summary["exemplars"], summary["new_labels"], summary["ignored"]), (1, {"đi học": 1}, []))
        sid = opened.get_json()["session_id"]
        body = self.client.post(f"/api/stream/{sid}", json={"landmarks": self.frames}).get_json()
        self.assertEqual((body["label"], body["accepted"]), ("đi học", True))

        updated = self.client.post(f"/api/stream/{sid}/memory", json={"memory": None}).get_json()
        self.assertIsNone(updated["memory"])
        body = self.client.post(f"/api/stream/{sid}", json={"landmarks": self.frames}).get_json()
        self.assertIn(body["top"][0]["label"], CLASSES)


if __name__ == "__main__":
    unittest.main()

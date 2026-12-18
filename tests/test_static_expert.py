"""Check static fusion, complementary classification and held-out training."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.app.realtime import load_predictor, parse_args
from src.model.continuous import ContinuousDecoder
from src.features.extract import FEATURE_DIM, FEATURE_VERSION, PRESENCE_SLICE, SEQ_FEATURE_DIM, STROKE_SLICE, FEATURE_SLICES
from src.model.static_expert import RAW, SplitExpert, StaticExpert, summarize, train_experts


class StaticExpertTests(unittest.TestCase):
    def setUp(self):
        self.classes = ("a", "gặp", "b")
        n = RAW.sum()
        self.expert = StaticExpert(self.classes, np.zeros(n), np.ones(n), np.zeros((3, n)), np.array([0., 9., 0.]))
        self.sequence = np.zeros((30, SEQ_FEATURE_DIM), dtype=np.float32)
        self.sequence[:, PRESENCE_SLICE] = [0, 1]

    def test_static_blend_preserves_mass_and_weakens_with_motion(self):
        moving = self.sequence.copy()
        moving[:, STROKE_SLICE] = 1
        base = np.array([[.5, .1, .4]] * 2)
        fused = self.expert.fuse([self.sequence, moving], base)
        np.testing.assert_allclose(fused.sum(1), 1)
        np.testing.assert_equal(fused[:, 1], base[:, 1])
        self.assertGreater(fused[0, 2], fused[1, 2])
        self.assertEqual(fused[0].argmax(), 2)
        self.assertEqual(fused[1].argmax(), 0)

    def test_fallback_for_general_signs_and_missing_or_two_hands(self):
        both = self.sequence.copy()
        both[:, PRESENCE_SLICE] = 1
        batch = [self.sequence, both, np.zeros_like(both)]
        base = np.array([[.1, .8, .1], [.7, .1, .2], [.7, .1, .2]])
        np.testing.assert_equal(self.expert.fuse(batch, base), base)

    def test_split_maps_labels_in_original_order(self):
        split = SplitExpert(self.expert, ["gặp"])
        result = split.fuse([self.sequence, np.zeros_like(self.sequence)], np.ones((2, 1)))
        np.testing.assert_allclose(result.sum(1), 1)
        np.testing.assert_equal(result.argmax(1), [2, 1])
        with self.assertRaises(ValueError):
            SplitExpert(self.expert, ["a"])

    def test_optional_stroke_gate_shifts_mass_to_temporal_branch(self):
        self.sequence[:, STROKE_SLICE] = 1
        scores = np.ones((1, 1))
        learned = SplitExpert(self.expert, ["gặp"])
        gated = SplitExpert(self.expert, ["gặp"], use_stroke=True)
        self.assertEqual(learned.fuse([self.sequence], scores).argmax(), 2)
        self.assertEqual(gated.fuse([self.sequence], scores).argmax(), 1)

    def test_roundtrip_and_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "expert.npz"
            self.expert.save(path)
            loaded = StaticExpert.load(path, self.classes, FEATURE_VERSION)
            np.testing.assert_equal(loaded.distribution(self.sequence), self.expert.distribution(self.sequence))
            for labels, version in [(self.classes[::-1], FEATURE_VERSION), (self.classes, FEATURE_VERSION + 1)]:
                with self.assertRaises(ValueError):
                    StaticExpert.load(path, labels, version)

    def test_continuous_split_fuses_each_window_before_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "static.npz"
            self.expert.save(path)
            dynamic = Path(tmp) / "dynamic.pt"
            dynamic.touch()
            args = parse_args(["--continuous", "--fusion", "split", "--static-expert", str(path),
                               "--dynamic-checkpoint", str(dynamic)])
            model = Mock(last_match=None, side_effect=lambda x: torch.ones(len(x), 1))
            model.buffers.side_effect = lambda: iter([torch.zeros(1)])
            checkpoint = dict(classes=["gặp"], feature_version=FEATURE_VERSION, reject_threshold=.5,
                              in_shape=(30, SEQ_FEATURE_DIM))
            with patch("src.model.predict.training.load_ensemble", return_value=(model, checkpoint)):
                predictor = load_predictor(args, "cpu")
            self.assertEqual(predictor.classes, self.classes)
            one = self.sequence[:, :FEATURE_DIM].copy()
            both = one.copy()
            both[:, PRESENCE_SLICE] = 1
            batch = predictor.predict_windows([one[:6], both[:8]])
            self.assertEqual([row["label"] for row in batch], ["b", "gặp"])
            self.assertEqual(model.call_count, 1)
            self.assertEqual(predictor.predict_raw(one[:6]), batch[0])
            decoder = ContinuousDecoder(predictor)
            words = []
            for frame in np.concatenate((one[:8], both[:8], one[:8])):
                words.extend(decoder.push(frame))
            words.extend(decoder.flush())
            self.assertEqual([item.label for item in words], ["b", "gặp", "b"])
            predictor.threshold = 1.
            self.assertFalse(predictor.predict_windows([one[:6]])[0]["accepted"])

    def test_short_static_window_suppresses_only_weaker_split_transitions(self):
        def predictions(windows):
            if len(windows) < 3:
                return [dict(label=None, confidence=.4, accepted=False) for _ in windows]
            return [dict(label=name, confidence=score, probability_gap=2 * score - 1, accepted=True)
                    for name, score in (("b", .99), ("gặp", .92), ("gặp", .77))]

        predictor = Mock()
        predictor.predict_windows.side_effect = predictions
        for expert, sizes in [(SplitExpert(self.expert, ["gặp"]), [6, 8]), (self.expert, [6, 8, 12])]:
            predictor.static_expert = expert
            decoder = ContinuousDecoder(predictor)
            for frame in self.sequence[:12, :FEATURE_DIM]:
                decoder.push(frame)
            self.assertEqual([item.end - item.start for item in decoder.candidates], sizes)

    def test_fusion_cli_preserves_base_and_blend(self):
        base = parse_args(["--continuous"])
        self.assertIsNone(base.static_expert)
        self.assertIsNone(base.dynamic_checkpoint)
        blend = parse_args(["--continuous", "--fusion", "blend"])
        self.assertEqual(blend.static_expert.name, "static.npz")
        self.assertIsNone(blend.dynamic_checkpoint)
        split = parse_args(["--continuous", "--fusion", "--stroke-gate"])
        self.assertEqual(split.dynamic_checkpoint.parent.name, "dynamic")
        self.assertEqual(split.static_expert, blend.static_expert)
        self.assertTrue(split.stroke_gate)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--fusion", "blend", "--dynamic-checkpoint", "dynamic.pt"])

    def test_fold_excludes_all_copies_of_held_out_groups(self):
        batch = np.stack([self.sequence] * 12)
        batch[:, :, FEATURE_SLICES["hand_local"]] = np.arange(12)[:, None, None]
        groups = np.repeat(np.arange(6).astype(str), 2)
        folds = {str(i): i // 3 for i in range(6)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.npz"
            np.savez(path, X=batch, y=np.repeat([0, 1, 2] * 2, 2), classes=self.classes, groups=groups)
            experts = train_experts(path, self.classes, folds)
            for held_out, model in experts.items():
                expected = [summarize(row) for row, group in zip(batch, groups) if folds[group] != held_out]
                np.testing.assert_allclose(model.mean, np.mean(expected, axis=0))

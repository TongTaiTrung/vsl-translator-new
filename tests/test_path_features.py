"""Tests for the path-shape columns (PATH_SLICE) and legacy 434-column checkpoints."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.features import extract as fx
from src.model import training as tr
from src.model.predict import VSLPredictor

TURNS, SIGNED, ABSOLUTE, STRAIGHT, HOOK, REL_NET, REL_RANGE = range(2 * fx.PATH_POINTS, fx.PATH_SIDE_DIM)


def _clip(xs, ys, side=1, palm_offset=(0.0, 0.25), rest_until=0):
    xs, ys = np.asarray(xs, np.float32), np.asarray(ys, np.float32)
    raw = np.full((len(xs), fx.FEATURE_DIM), np.nan, dtype=np.float32)
    raw[:, fx.PRESENCE_SLICE] = 0.0
    start = fx.FEATURE_SLICES["hand_pos"].start + 9 * side
    sign = 1.0 if side else -1.0
    palm = np.stack([sign * xs + palm_offset[0], ys + palm_offset[1], np.zeros_like(xs)], 1)
    tip = np.stack([sign * xs, ys, np.zeros_like(xs)], 1)
    raw[:, start:start + 3] = palm
    raw[:, start + 3:start + 6] = 0.5 * (palm + tip)
    raw[:, start + 6:start + 9] = tip
    raw[:, fx.PRESENCE_SLICE.start + side] = 1.0
    if rest_until:
        raw[:rest_until, start + 1] = 1.3
        raw[:rest_until, start + 4] = 1.3
        raw[:rest_until, start + 7] = 1.3
    return raw


def _breve(n=30, scale=1.0, shift=(0.0, 0.0)):
    t = np.linspace(0, 1, n)
    return shift[0] + scale * 0.6 * t, shift[1] + scale * 0.25 * np.sin(np.pi * t) - 0.2


def _tilde(n=30):
    t = np.linspace(0, 1, n)
    return 0.6 * t, -0.25 * np.sin(2 * np.pi * t) - 0.2


def _right_path(seq):
    return seq[0, fx.PATH_SLICE.start + fx.PATH_SIDE_DIM: fx.PATH_SLICE.stop]


class PathShapeTests(unittest.TestCase):
    def test_layout_appends_path_after_stroke_with_own_group(self):
        self.assertEqual(fx.PATH_SLICE.start, fx.STROKE_SLICE.stop)
        self.assertEqual(fx.PATH_SLICE.stop, fx.SEQ_FEATURE_DIM)
        self.assertEqual(fx.LEGACY_SEQ_FEATURE_DIM, 434)
        self.assertEqual(fx.PATH_DIM, 2 * fx.PATH_SIDE_DIM)
        groups = tr.default_groups(fx.SEQ_FEATURE_DIM)
        self.assertIn((fx.PATH_SLICE.start, fx.PATH_SLICE.stop), groups)
        self.assertIn((fx.STROKE_SLICE.start, fx.STROKE_SLICE.stop), groups)
        self.assertEqual(tr.default_groups(fx.LEGACY_SEQ_FEATURE_DIM)[-1], (fx.STROKE_SLICE.start, fx.STROKE_SLICE.stop))
        left = np.arange(fx.PATH_SLICE.start, fx.PATH_SLICE.start + fx.PATH_SIDE_DIM)
        self.assertTrue(np.isin(left, fx.SIDE_COLUMNS["left"]).all())
        self.assertTrue(np.isin(left + fx.PATH_SIDE_DIM, fx.SIDE_COLUMNS["right"]).all())

    def test_breve_has_one_vertical_turn_and_tilde_two(self):
        breve = _right_path(fx.process_sequence(_clip(*_breve())))
        tilde = _right_path(fx.process_sequence(_clip(*_tilde())))
        self.assertAlmostEqual(breve[TURNS], 1.0)
        self.assertAlmostEqual(tilde[TURNS], 2.0)
        self.assertGreater(abs(breve[SIGNED]), 0.4)
        self.assertLess(abs(tilde[SIGNED]), 0.5 * abs(breve[SIGNED]))
        self.assertGreater(tilde[ABSOLUTE], breve[ABSOLUTE])
        self.assertGreater(np.abs(breve[:2 * fx.PATH_POINTS] - tilde[:2 * fx.PATH_POINTS]).max(), 0.1)

    def test_path_is_constant_over_time_and_invariant_to_scale_and_position(self):
        base = fx.process_sequence(_clip(*_breve()))
        moved = fx.process_sequence(_clip(*_breve(scale=1.5, shift=(-0.2, 0.1))))
        self.assertTrue(np.allclose(base[:, fx.PATH_SLICE], base[:1, fx.PATH_SLICE]))
        np.testing.assert_allclose(_right_path(base)[:REL_NET], _right_path(moved)[:REL_NET], atol=0.05)

    def test_still_or_tiny_motion_gives_zero_path(self):
        rng = np.random.default_rng(0)
        xs, ys = 0.01 * rng.normal(size=30), -0.2 + 0.01 * rng.normal(size=30)
        seq = fx.process_sequence(_clip(xs, ys))
        self.assertTrue(np.all(seq[:, fx.PATH_SLICE] == 0))

    def test_hand_rising_from_rest_does_not_change_the_path(self):
        xs, ys = _breve(24)
        plain = fx.process_sequence(_clip(xs, ys), target_len=24)
        risen = fx.process_sequence(_clip(np.r_[np.zeros(8), xs], np.r_[np.zeros(8), ys], rest_until=8), target_len=32)
        np.testing.assert_allclose(_right_path(plain), _right_path(risen), atol=0.08)

    def test_two_frame_landmark_spike_does_not_add_turns(self):
        xs, ys = _breve()
        ys = ys.copy()
        ys[14:16] += 0.5
        seq = fx.process_sequence(_clip(xs, ys))
        self.assertAlmostEqual(_right_path(seq)[TURNS], 1.0)

    def test_end_hook_and_finger_rotation_columns_respond(self):
        t = np.linspace(0, 1, 30)
        phase = np.clip((t - 0.75) / 0.25, 0.0, 1.0) * np.pi
        hook_x = 0.08 * np.sin(phase)
        hook_y = np.where(t < 0.75, -1.2 * t, -0.9 + 0.08 * (1 - np.cos(phase)))
        hook = _right_path(fx.process_sequence(_clip(hook_x, hook_y)))
        straight = _right_path(fx.process_sequence(_clip(np.zeros(30), -0.6 * t)))
        self.assertGreater(abs(hook[HOOK]), 0.5)
        self.assertLess(abs(straight[HOOK]), 0.05)
        self.assertGreater(straight[STRAIGHT], 0.95)
        raw = _clip(np.zeros(30), -0.6 * t)
        start = fx.FEATURE_SLICES["hand_pos"].start + 9
        angle = np.linspace(0, np.pi / 2, 30)
        raw[:, start] = raw[:, start + 6] - 0.25 * np.sin(angle)
        raw[:, start + 1] = raw[:, start + 7] + 0.25 * np.cos(angle)
        turned = _right_path(fx.process_sequence(raw))
        self.assertGreater(abs(turned[REL_NET]), 0.3)
        self.assertLess(abs(straight[REL_NET]), 0.05)

    def test_left_path_mirrors_to_right(self):
        left = fx.process_sequence(_clip(*_breve(), side=0))
        right = fx.process_sequence(_clip(*_breve(), side=1))
        perm, sign = fx.LEFT_MIRROR
        cols = fx.SIDE_COLUMNS["left"]
        is_path = np.isin(cols, np.arange(fx.PATH_SLICE.start, fx.PATH_SLICE.start + fx.PATH_SIDE_DIM))
        mirrored = (left[0, cols[perm]] * sign)[is_path[perm]]
        np.testing.assert_allclose(mirrored, _right_path(right), atol=1e-5)

    def test_still_versions_have_zero_path(self):
        xs, ys = _breve(14)
        hold = np.full(8, 0.0)
        raw = _clip(np.r_[hold, xs, hold + xs[-1]], np.r_[hold + ys[0], ys, hold + ys[-1]])
        versions = fx.still_versions(fx.process_sequence(raw), target_len=30)
        self.assertTrue(versions)
        for version in versions:
            self.assertTrue(np.all(version[:, fx.PATH_SLICE] == 0))


class LegacyCheckpointTests(unittest.TestCase):
    def test_434_column_checkpoint_still_predicts_from_new_sequences(self):
        legacy = fx.LEGACY_SEQ_FEATURE_DIM
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ensemble.pt"
            config = tr.Config(d_model=16, gru_hidden=8, kernels=(3,), n_blocks=1)
            groups = tr.default_groups(legacy)
            model = tr.VSLNet(legacy, 2, groups, config).eval()
            norm = tr.Normalizer(np.random.default_rng(0).normal(size=(4, 30, legacy)).astype(np.float32), presence_aware=True)
            self.assertIsNotNone(tr.hand_feature_columns(legacy))
            self.assertEqual(len(tr.hand_feature_columns(legacy)[1]), int((fx.SIDE_COLUMNS["right"] < legacy).sum()))
            tr.save_ensemble(path, [model], [norm], config, groups, ["A", "B"], 1.0, 0.0, (30, legacy))
            predictor = VSLPredictor(path, device="cpu", min_confidence=0.0, min_probability_gap=0.0)
            sequence = fx.process_sequence(_clip(*_breve()))
            self.assertEqual(sequence.shape, (30, fx.SEQ_FEATURE_DIM))
            full = predictor.predict_processed(sequence, top_k=1)
            with torch.no_grad():
                direct = predictor.ensemble(torch.as_tensor(sequence[None, :, :legacy]))
            self.assertAlmostEqual(full["confidence"], float(direct.max()), places=5)


if __name__ == "__main__":
    unittest.main()

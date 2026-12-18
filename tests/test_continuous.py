"""Tests for batched sliding windows, interval decoding and live sign boundaries."""

import unittest
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from src.app.realtime import ContinuousTranslator, LivePreview, parse_args
from src.app.continuous_benchmark import replay, stream, summarize
from src.app.decoder_benchmark import fast_in_mixed
from src.app.transition_benchmark import cases, summary
from src.features.extract import FEATURE_DIM, FEATURE_SLICES, REST_Y, SEQ_FEATURE_DIM
from src.model.static_expert import StaticExpert
from src.model.continuous import ContinuousConfig, ContinuousDecoder, ContinuousSession, Segment, best_path
from src.model.predict import VSLPredictor


class FakePredictor:
    def __init__(self):
        self.calls = []

    def predict_windows(self, windows):
        self.calls.append([len(window) for window in windows])
        results = []
        for window in windows:
            label = "a" if np.all(window == 0) else "b" if np.all(np.abs(window) == 1) else None
            results.append(dict(label=label, accepted=bool(label), confidence=0.98, probability_gap=0.96))
        return results


class ContinuousTests(unittest.TestCase):
    def test_short_hold_ignores_one_edge_only_with_a_confident_static_prediction(self):
        def mask(edge, label="b", confidence=.92, enabled=True, gap=False):
            decoder = ContinuousDecoder(FakePredictor(), ContinuousConfig(recover_short_hold=enabled))
            decoder.last_label = "v"
            raw = np.zeros((6, FEATURE_DIM))
            local = raw[:, FEATURE_SLICES["hand_local"]].reshape(6, 2, -1)
            local[edge, 0] = 2
            local[:, 1] = np.nan
            if gap:
                local[3, 0] = np.nan
            preds = [dict(label=label, confidence=confidence, accepted=True)]
            return decoder._transition_mask(raw, [6], preds)

        for edge in (0, -1):
            self.assertEqual(mask(edge, enabled=False), {6})
            self.assertEqual(mask(edge), set())
            self.assertEqual(mask(edge, confidence=.89), {6})
            self.assertEqual(mask(edge, gap=True), {6})
            self.assertEqual(mask(edge, label="gặp", confidence=.75), {6})
        self.assertEqual(mask(slice(0, 2)), {6})
        self.assertEqual(mask(slice(-2, None)), {6})

    def test_transition_cases_pair_the_same_clips_and_count_missing_middle_signs(self):
        samples = list(cases(["b/1", "o/1", "k/1"], np.random.default_rng(2)))
        self.assertEqual(len(samples), 18)
        self.assertTrue(all(keys == samples[0][1] for _, keys, _ in samples[:6]))
        self.assertEqual([n[1] for _, _, n in samples[:6]], [2, 3, 4, 6, 8, 12])
        row = dict(length="intentional", lengths=[8, 6, 8], keys=["b/1", "o/1", "k/1"],
                   reference=list("bok"), starts=[0, 9, 16], durations=[8, 6, 8],
                   previous=[("b", 7), ("k", 23)], current=[("b", 7), ("o", 14), ("k", 23)])
        scores = summary([row])["intentional_6"]
        self.assertEqual(scores["previous"]["middle_matched"], 0)
        self.assertEqual(scores["current"]["middle_matched"], 1)
        self.assertIsNone(scores["previous"]["middle_p90_ms"])
        self.assertAlmostEqual(scores["current"]["middle_p90_ms"], 5000 / 30)

    def test_transient_pose_guard_is_independent_of_the_letter_pair(self):
        def spell(labels, hold, enabled=True):
            def predict(windows):
                return [dict(label=labels[int(np.median(w[:, 0]))], confidence=.86, accepted=True,
                             probability_gap=.80) for w in windows]

            decoder = ContinuousDecoder(Mock(predict_windows=predict), ContinuousConfig(transition_guard=enabled))
            words = []
            for index in [0] * 8 + [1] * hold + [2] * 12:
                raw = np.zeros(FEATURE_DIM)
                raw[0] = index
                raw[FEATURE_SLICES["hand_local"]] = index
                words.extend(s.label for s in decoder.push(raw))
            words.extend(s.label for s in decoder.flush())
            return "".join(words)

        for labels in ("ian", "boc", "kuy"):
            with self.subTest(labels=labels):
                self.assertEqual(spell(labels, 4, False), labels)
                self.assertEqual(spell(labels, 4), labels[::2])
                self.assertEqual(spell(labels, 8), labels)

    def test_transition_guard_checks_both_hands_and_respects_motion_evidence(self):
        decoder = ContinuousDecoder(FakePredictor())
        decoder.last_label = "u"
        raw = np.zeros((12, FEATURE_DIM))
        local = raw[:, FEATURE_SLICES["hand_local"]].reshape(12, 2, -1)
        for side in (0, 1):
            local.fill(0)
            local[-3:, side] = 2
            for label, confidence, expected in (("m", .86, {6, 8}), ("m", .94, {6}),
                                                 ("gặp", .76, {6}), ("gặp", .95, set()), ("u", .86, set())):
                predictions = [dict(accepted=True, label=label, confidence=confidence)] * 3
                self.assertEqual(decoder._transition_mask(raw, [6, 8, 12], predictions), expected)
            local[:, side] = np.nan
            self.assertEqual(decoder._transition_mask(raw, [6], [dict(accepted=True, label="m", confidence=.85)]), set())

    def test_guard_does_not_filter_first_sign_or_reuse_history_after_flush(self):
        decoder = ContinuousDecoder(FakePredictor())
        raw = np.zeros((6, FEATURE_DIM))
        raw[3:, FEATURE_SLICES["orientation"]] = 2
        preds = [dict(accepted=True, label="v", confidence=.86)]
        self.assertEqual(decoder._transition_mask(raw, [6], preds), set())
        decoder.last_label = "k"
        self.assertEqual(decoder._transition_mask(raw, [6], preds), {6})
        decoder.flush()
        self.assertEqual(decoder._transition_mask(raw, [6], preds), set())

    def test_guard_uses_expert_partition_and_ignores_resting_hand(self):
        expert = Mock(spec=StaticExpert, static_labels={"custom"})
        decoder = ContinuousDecoder(Mock(static_expert=expert))
        decoder.last_label = "previous"
        raw = np.zeros((6, FEATURE_DIM))
        pos = raw[:, FEATURE_SLICES["hand_pos"]].reshape(6, 2, -1, 3)
        local = raw[:, FEATURE_SLICES["hand_local"]].reshape(6, 2, -1)
        local[:, 0] = np.linspace(0, 1, 6)[:, None]
        preds = [dict(accepted=True, label="custom", confidence=.95)]
        self.assertEqual(decoder._transition_mask(raw, [6], preds), {6})
        pos[:, 0, 0, 1] = REST_Y + .1
        self.assertEqual(decoder._transition_mask(raw, [6], preds), set())

    def test_blocked_window_is_not_emitted_on_pause_or_flush(self):
        prediction = dict(accepted=True, label="k", confidence=.94, probability_gap=.89)
        decoder = ContinuousDecoder(Mock(predict_windows=lambda windows: [prediction] * len(windows)))
        decoder.last_label = "u"
        decoder.end = decoder.boundary = 30
        for i in range(6):
            frame = np.zeros(FEATURE_DIM)
            frame[FEATURE_SLICES["hand_local"]] = i
            self.assertFalse(decoder.push(frame))
        self.assertIsNone(decoder.preview)
        self.assertFalse(decoder.pause(.12))
        self.assertFalse(decoder.flush())
        self.assertIsNone(decoder.pending)

    def test_switch_metric_excludes_fast_prefix_and_can_exclude_final_sign(self):
        row = dict(reference=list("abcde"), events=[("a", 6), ("b", 16), ("c", 62), ("d", 80)],
                   durations=[8, 45, 12, 60, 8], starts=[0, 10, 56, 70, 131])
        jump = fast_in_mixed([row], after_slow=True)
        self.assertEqual(jump, dict(signs=2, matched=1, median_ms=200, p90_ms=200))
        self.assertEqual(fast_in_mixed([row], after_slow=True, interior=True)["signs"], 1)

    def test_switch_reuses_short_evidence_only_with_strong_dp_confirmation(self):
        def predict(windows):
            t = int(windows[0][-1, 0])
            label = "a" if t <= 32 else "b"
            confidence = .81 if t == 38 else .93
            return [dict(label=label, accepted=True, confidence=confidence, probability_gap=.74)] * len(windows)

        def commits(switch):
            decoder = ContinuousDecoder(Mock(predict_windows=predict), ContinuousConfig(fast_switch=switch))
            words = [(i, s.label) for i in range(1, 41) for s in decoder.push(np.full(FEATURE_DIM, i))]
            self.assertEqual(decoder.boundary, 32)
            self.assertEqual(decoder.announced is not None, switch)
            words.extend((41, s.label) for s in decoder.flush())
            self.assertIsNone(decoder.announced)
            return words

        self.assertEqual(commits(False), [(8, "a"), (41, "b")])
        self.assertEqual(commits(True), [(8, "a"), (40, "b")])

    def test_announced_word_can_grow_but_cannot_overlap_a_new_word(self):
        decoder = ContinuousDecoder(FakePredictor())
        decoder.last_label = "a"
        decoder.end = 52
        decoder.announced = Segment(32, 40, "b", .86, .72)
        longer = Segment(32, 44, "b", .90, .82)
        noise = Segment(34, 46, "noise", .99, .98)
        next_word = Segment(44, 52, "c", .95, .90)
        decoder.candidates = [decoder.announced, longer, noise, next_word]
        self.assertEqual(decoder.flush(), [next_word])
        self.assertIsNone(decoder.announced)

    def test_short_confirmation_expires_when_the_same_scan_commits_a_label(self):
        decoder = ContinuousDecoder(FakePredictor())
        decoder.last_label = "a"
        decoder.short_label = "b"
        decoder.end = 36
        first = Segment(20, 28, "b", .93, .85)
        second = Segment(28, 36, "b", .98, .96)
        decoder.candidates = [first, second]
        self.assertEqual(decoder._decode(False), [first])
        self.assertIsNone(decoder.announced)
        self.assertIsNone(decoder.short_label)
        self.assertFalse(decoder.flush())

    def test_short_pause_does_not_release_the_same_label_or_repeat_a_commit(self):
        decoder = ContinuousDecoder(FakePredictor())
        events = [s.label for i in [0] * 40 + [1] * 7 for s in decoder.push(np.full(FEATURE_DIM, i))]
        self.assertEqual(events, ["a"])
        self.assertFalse(decoder.pause(.09))
        self.assertEqual([s.label for s in decoder.pause(.10)], ["b"])
        self.assertFalse(decoder.pause(.25))
        for _ in range(12):
            self.assertFalse(decoder.push(np.ones(FEATURE_DIM)))
        self.assertFalse(decoder.flush())
        self.assertIsNone(decoder.last_label)
        self.assertIsNone(decoder.short_label)

    def test_pause_ignores_weak_and_competing_segments(self):
        decoder = ContinuousDecoder(FakePredictor())
        decoder.last_label = "a"
        decoder.end = 48
        weak = Segment(40, 48, "b", .82, .64)
        decoder.candidates = [weak]
        self.assertFalse(decoder.pause(.12))
        self.assertEqual(decoder.flush(), [weak])
        decoder.last_label = "a"
        decoder.end = 96
        strong = [Segment(80, 88, "b", .95, .90), Segment(88, 96, "c", .95, .90)]
        decoder.candidates = strong.copy()
        self.assertFalse(decoder.pause(.12))
        self.assertEqual(decoder.flush(), strong)

    def test_replay_measures_the_same_pause_inside_a_sentence_and_at_end(self):
        frames = [np.zeros(FEATURE_DIM)] * 40 + [-np.ones(FEATURE_DIM)] * 6
        old, _ = replay(FakePredictor(), frames, ContinuousConfig(fast_switch=False))
        new, _ = replay(FakePredictor(), frames)
        live, _ = replay(FakePredictor(), frames + [np.full(FEATURE_DIM, np.nan)] * 4 + [-np.ones(FEATURE_DIM)] * 8)
        self.assertEqual(old, [("a", 7), ("b", 63)])
        self.assertEqual(new, [("a", 7), ("b", 48)])
        self.assertEqual(live, new)

    def test_mixed_tempo_benchmark_uses_each_signs_own_duration(self):
        frames, starts = stream([np.ones((2, 1)), np.zeros((3, 1))], [60, 8])
        self.assertEqual((len(frames), starts), (69, [0, 61]))
        row = dict(length="mixed", reference=["a", "b"], events=[("a", 30), ("b", 67)],
                   durations=[60, 8], starts=starts, times=[1.0])
        self.assertAlmostEqual(summarize([row])["median_after_end_ms"], -16000 / 30)
        self.assertEqual(fast_in_mixed([row]), dict(signs=1, matched=1, median_ms=200, p90_ms=200))

    def test_slow_hold_discards_a_transient_label_and_recovers_fast_timing(self):
        def decode(adaptive):
            def predict(windows):
                results = []
                for window in windows:
                    t = int(window[-1, 0])
                    label = "a" if t <= 32 else "noise" if t <= 44 else "b" if t <= 50 else "c"
                    confidence = .82 if label == "noise" else .95
                    results.append(dict(label=label, accepted=True, confidence=confidence, probability_gap=.72))
                return results

            decoder = ContinuousDecoder(Mock(predict_windows=predict), ContinuousConfig(adaptive=adaptive))
            return [(i, item.label) for i in range(1, 57) for item in decoder.push(np.full(FEATURE_DIM, i))]

        self.assertIn((40, "noise"), decode(False))
        self.assertEqual(decode(True), [(8, "a"), (48, "b"), (56, "c")])

    def test_adaptive_wait_preserves_nonoverlapping_words_and_resets_on_release(self):
        decoder = ContinuousDecoder(FakePredictor())
        decoder.end = 48
        first = Segment(28, 36, "a", .73, .69)
        overlap = Segment(34, 42, "noise", .75, .66)
        second = Segment(36, 44, "b", .95, .91)
        decoder.candidates = [first, overlap, second]
        self.assertEqual(decoder.flush(), [first, second])
        self.assertEqual(decoder.last_change, decoder.end)
        self.assertIsNone(decoder.last_label)
        decoder.end += 10
        weak = Segment(48, 54, "a", .75, .68)
        decoder.candidates = [weak]
        self.assertEqual(decoder._decode(False), [weak])

    def test_slow_weak_candidate_expires_or_flushes_without_being_lost(self):
        for final in (True, False):
            decoder = ContinuousDecoder(FakePredictor())
            weak = Segment(24, 32, "a", .74, .70)
            decoder.end = 36
            decoder.candidates = [weak]
            self.assertEqual(decoder._decode(False), [])
            if final:
                self.assertEqual(decoder.flush(), [weak])
            else:
                decoder.end = weak.end + decoder.config.slow_lookahead
                self.assertEqual(decoder._decode(False), [weak])
            self.assertEqual(decoder.flush(), [])

    def test_invalid_adaptive_settings(self):
        for settings in (dict(slow_after=0), dict(slow_confidence=1.1), dict(slow_lookahead=-1),
                         dict(pause_seconds=0), dict(pause_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                ContinuousConfig(**settings)

    def test_interval_scheduling_beats_greedy_and_skips_weak_segments(self):
        a = Segment(0, 10, "a", .95, .90)
        b = Segment(10, 20, "b", .95, .90)
        rival = Segment(4, 16, "c", .99, .98)
        weak = Segment(20, 23, "x", .66, .32)
        self.assertEqual(best_path([b, weak, rival, a], 3), [a, b])
        self.assertEqual(best_path([], 3), [])

    def test_window_batch_uses_predictor_rejection(self):
        predictor = VSLPredictor.__new__(VSLPredictor)
        predictor.target_len = 30
        predictor.classes = ("a", "b")
        predictor.ensemble = Mock()
        predictor.threshold = .5
        predictor.min_probability_gap = .1
        rows = [[("a", .52), ("b", .48)], [("b", .9), ("a", .1)]]
        with patch("src.model.predict.training.predict_topk", return_value=rows) as predict:
            result = predictor.predict_windows([np.zeros((n, FEATURE_DIM)) for n in (8, 12)])
            self.assertEqual(predict.call_args.args[1].shape, (2, 30, SEQ_FEATURE_DIM))
            self.assertEqual(result[0]["rejection_reason"], "ambiguous")
            self.assertEqual(result[1]["label"], "b")

    def test_multiscale_stride_hold_and_final_partial_stride(self):
        predictor = FakePredictor()
        decoder = ContinuousDecoder(predictor)
        events = []
        for value in [0] * 80 + [1] * 7:
            events.extend(decoder.push(np.full(FEATURE_DIM, value)))
        self.assertIn([6, 8], predictor.calls)
        self.assertEqual([event.label for event in events], ["a"])
        self.assertEqual([event.label for event in decoder.flush()], ["b"])
        self.assertEqual(decoder.flush(), [])
        self.assertLessEqual(len(decoder.frames), 38)

    def test_rejected_windows_and_short_input(self):
        predictor = FakePredictor()
        decoder = ContinuousDecoder(predictor)
        for _ in range(40):
            self.assertFalse(decoder.push(np.full(FEATURE_DIM, 2)))
        self.assertIn([6, 8, 12, 16, 22, 30, 38], predictor.calls)
        self.assertFalse(decoder.flush())
        for _ in range(5):
            self.assertFalse(decoder.push(np.zeros(FEATURE_DIM)))
        self.assertFalse(decoder.flush())

    def test_release_flushes_and_allows_repetition(self):
        session = ContinuousSession(FakePredictor(), landmarkers=Mock())
        with ContinuousTranslator(session.predictor, session=session) as translator:
            for start in (0, 2):
                for i in range(6):
                    state = session.update_features(np.zeros(FEATURE_DIM), now=start + i / 15)
                    self.assertFalse(state["decoded"])
                state = session.update_features(np.full(FEATURE_DIM, np.nan), now=start + 1.2)
                with patch.object(session, "update_frame", return_value=state):
                    self.assertEqual(translator.process(None)["committed"], "a")
                    self.assertIsNone(translator.process(None)["committed"])
            self.assertEqual(translator.words, ["a", "a"])
            self.assertEqual(translator.undo(), "a")
            translator.clear()
            self.assertFalse(translator.words)
            self.assertFalse(session.decoder.candidates)
        session.landmarkers.close.assert_called_once()

    def test_stable_prefix_commits_without_waiting_for_longer_windows(self):
        decoder = ContinuousDecoder(FakePredictor())
        events = []
        for i in range(16):
            for item in decoder.push(np.full(FEATURE_DIM, i // 8)):
                events.append((i + 1, item.label))
        self.assertEqual(events, [(8, "a"), (16, "b")])
        self.assertFalse(decoder.flush())

    def test_preview_buffers_burst_in_capture_order_and_drains_after_release(self):
        session = ContinuousSession(FakePredictor(), landmarkers=Mock())
        blocked, release = Event(), Event()
        timestamps = []

        def detect(frame, timestamp_ms):
            timestamps.append(timestamp_ms)
            blocked.set()
            release.wait(3)
            return frame[0, 0, 0], None, timestamp_ms

        session.landmarkers.detect.side_effect = detect

        def feature(value, hands):
            return np.full(FEATURE_DIM, np.nan if value == 2 else -int(value))

        with ContinuousTranslator(session.predictor, session=session) as translator, \
                patch("src.app.realtime.extract", side_effect=feature):
            preview = LivePreview(translator)
            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            try:
                preview.update(frame, now=0)
                self.assertTrue(blocked.wait(2))
                for i in range(1, 14):
                    frame.fill(i // 8)
                    state = preview.update(frame, now=i / 30)
                    self.assertFalse(state["decoded"])
                frame.fill(2)
                state = preview.update(frame, now=1.2)
                self.assertEqual(state["pending"], 15)
                self.assertEqual(state["dropped"], 0)
                self.assertEqual(preview.last_frame[0, 0, 0], 2)
                release.set()
                self.assertEqual(preview.drain(), ["a", "b"])
                self.assertEqual(timestamps, [round(i * 1000 / 30) for i in range(14)] + [1200])
                self.assertFalse(preview.update(frame, now=1.3)["decoded"])
            finally:
                release.set()
                preview.close()
            self.assertEqual(translator.words, ["a", "b"])

    def test_preview_bounds_pending_work_and_finishes_on_close(self):
        session = ContinuousSession(FakePredictor(), landmarkers=Mock())
        release = Event()

        def detect(frame, timestamp_ms):
            release.wait(3)
            return None, None, timestamp_ms

        session.landmarkers.detect.side_effect = detect
        with ContinuousTranslator(session.predictor, session=session) as translator, \
                patch("src.app.realtime.extract", return_value=np.zeros(FEATURE_DIM)):
            preview = LivePreview(translator, capacity=8)
            try:
                for _ in range(10):
                    result = preview.update(np.zeros((16, 16, 3), dtype=np.uint8), now=1)
                self.assertEqual((result["pending"], result["dropped"]), (8, 2))
            finally:
                release.set()
                decoded = preview.close()
            self.assertEqual(decoded, ["a"])
            self.assertEqual([call.kwargs["timestamp_ms"] for call in session.landmarkers.detect.call_args_list],
                             list(range(1000, 1008)))

    def test_mode_is_opt_in(self):
        self.assertFalse(parse_args([]).continuous)
        self.assertTrue(parse_args(["--continuous"]).continuous)
        with self.assertRaises(ValueError):
            ContinuousConfig(windows=())

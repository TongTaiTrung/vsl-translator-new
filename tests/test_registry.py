"""Tests for the embedding sign registry and the few-shot evaluation split."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.model import training
from src.model.fewshot_eval import evaluate_split, split_classes
from src.model.registry import SignRegistry, embed


def _cluster(center, count, rng, noise=0.05):
    return center + rng.normal(0, noise, (count, len(center)))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.centers = np.eye(4, 8)
        self.registry = SignRegistry()
        for index, name in enumerate(["a", "b", "c"]):
            self.registry.register(name, _cluster(self.centers[index], 3, self.rng))

    def test_predicts_nearest_prototype(self):
        queries = np.concatenate([_cluster(self.centers[index], 5, self.rng) for index in range(3)])
        labels = [result["label"] for result in self.registry.predict(queries)]
        self.assertEqual(labels, ["a"] * 5 + ["b"] * 5 + ["c"] * 5)

    def test_register_appends_normalizes_and_checks_dimension(self):
        self.assertEqual(self.registry.register("a", np.ones(8) * 3), 4)
        np.testing.assert_allclose(np.linalg.norm(self.registry.examples["a"], axis=1), 1.0, atol=1e-5)
        self.assertEqual(self.registry.register("Xin Chào", np.ones(8)), 1)
        self.assertIn("Xin Chào", self.registry.classes)
        with self.assertRaises(ValueError):
            self.registry.register("d", np.ones(5))
        with self.assertRaises(ValueError):
            self.registry.register("d", np.full(8, np.nan))

    def test_unknown_and_ambiguous_are_rejected(self):
        self.registry.min_similarity, self.registry.min_gap = 0.6, 0.2
        unknown, between = self.registry.predict(np.stack([self.centers[3], self.centers[0] + self.centers[1]]))
        self.assertEqual(unknown["rejection_reason"], "unknown")
        self.assertEqual(between["rejection_reason"], "ambiguous")
        self.assertTrue(self.registry.predict(self.centers[0])[0]["accepted"])

    def test_calibrate_rejects_most_unknown_clips(self):
        known = np.concatenate([_cluster(self.centers[index], 10, self.rng) for index in range(3)])
        labels = ["a"] * 10 + ["b"] * 10 + ["c"] * 10
        report = self.registry.calibrate(known, labels, _cluster(self.centers[3], 20, self.rng), unknown_reject=0.9)
        self.assertLessEqual(report["unknown_accept"], 0.1)
        self.assertGreater(report["known_accept_correct"], 0.9)
        self.assertGreater(self.registry.calibrate(known, labels)["known_accept"], 0.9)

    def test_save_and_load_round_trip(self):
        self.registry.min_similarity = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            loaded = SignRegistry.load(self.registry.save(Path(tmp) / "registry.npz"))
        self.assertEqual(loaded.classes, self.registry.classes)
        self.assertAlmostEqual(loaded.min_similarity, 0.5)
        np.testing.assert_allclose(loaded.prototypes()[1], self.registry.prototypes()[1])

    def test_empty_registry_refuses_to_predict(self):
        with self.assertRaises(ValueError):
            SignRegistry().predict(np.ones(8))


class EmbedTests(unittest.TestCase):
    def test_embed_gives_unit_vectors_for_cosine_encoder(self):
        sequences, labels, _ = training.make_demo_dataset(n_classes=3, per_class=4)[:3]
        cfg = training.Config(head="cosine")
        model = training.build_model(sequences.shape[-1], 3, training.default_groups(sequences.shape[-1]), cfg).eval()
        ensemble = training.VSLEnsemble([model], sequences.mean((0, 1))[None], sequences.std((0, 1))[None] + 1)
        vectors = embed(ensemble, sequences)
        self.assertEqual(vectors.shape, (len(sequences), 128))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(embed(ensemble, sequences[0]), vectors[:1], atol=1e-5)

    def test_members_are_concatenated_so_similarity_averages_per_member(self):
        sequences = training.make_demo_dataset(n_classes=3, per_class=4)[0]
        cfg = training.Config(head="cosine")
        groups = training.default_groups(sequences.shape[-1])
        torch.manual_seed(0)
        models = [training.build_model(sequences.shape[-1], 3, groups, cfg).eval() for _ in range(2)]
        mean, std = sequences.mean((0, 1)), sequences.std((0, 1)) + 1
        pair = training.VSLEnsemble(models, np.stack([mean, mean]), np.stack([std, std]))
        singles = [embed(training.VSLEnsemble([model], mean[None], std[None]), sequences) for model in models]
        vectors = embed(pair, sequences)
        self.assertEqual(vectors.shape, (len(sequences), 256))
        np.testing.assert_allclose(vectors @ vectors.T, 0.5 * sum(single @ single.T for single in singles), atol=1e-5)


class FewShotSplitTests(unittest.TestCase):
    def test_split_keeps_novel_classes_out_of_encoder_training(self):
        classes = [f"c{index}" for index in range(10)]
        base, novel = split_classes(classes, 3, np.random.default_rng(1))
        self.assertEqual(len(novel), 3)
        self.assertFalse(set(base) & set(novel))
        self.assertEqual(sorted(base + novel), classes)

    def test_evaluate_split_scores_registered_queries(self):
        rng = np.random.default_rng(0)
        centers = np.eye(4, 16)
        embeddings = np.concatenate([_cluster(centers[index], 6, rng) for index in range(4)])
        labels = np.repeat(np.arange(4), 6)
        origins = np.asarray([f"{label}/{index}" for index, label in enumerate(labels)])
        report = evaluate_split(embeddings, labels, origins, np.asarray(["a", "b", "c", "d"]), novel=["c", "d"],
                                base_query=np.isin(np.arange(24), [0, 6]), shots=2, rng=rng)
        self.assertEqual(report["novel_way_accuracy"], 1.0)
        self.assertEqual(report["all_way_novel_accuracy"], 1.0)
        self.assertEqual(report["all_way_base_accuracy"], 1.0)
        self.assertEqual(report["novel_queries"], 8)


if __name__ == "__main__":
    unittest.main()

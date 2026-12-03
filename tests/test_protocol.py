"""Offline regression checks for shared checkpoints, input transforms, splits and cutoff handling."""

import unittest

import numpy as np
from PIL import Image
import yaml

from src.data.mnist import build_mnist_splits, mnist_transform
from src.pipeline.catalog import select_pipeline_runs
from src.pipeline.paths import SOURCE, enable_original_imports


class ProtocolTests(unittest.TestCase):
    def test_shared_runs(self):
        catalog = yaml.safe_load((SOURCE / "configs/experiments.yaml").read_text())
        for stage in (1, 2):

            def ids(name):
                return [row[0] for row in select_pipeline_runs(stage, name, catalog)[1]]

            self.assertEqual(ids("E1"), ids("E2a"))
            self.assertEqual(ids("E2d"), ids("E2e"))
            self.assertEqual(len(set(ids("all"))), 12)
            for name, count in (("E2", 4), ("E3", 4), ("E4", 3), ("E5", 3), ("E6", 2)):
                self.assertEqual(len(ids(name)), count)
                self.assertIn(ids("E2d")[0], ids(name))
        self.assertEqual(ids("e6_dinov2"), ids("E2d"))

    def test_split_membership(self):
        class Source:
            targets = np.r_[np.zeros(30596, dtype=int), np.full(500, 7)]

        train, calibration, monitor = build_mnist_splits(Source(), 42)
        self.assertEqual([len(train), len(calibration), len(monitor)], [27500, 3000, 192])
        self.assertEqual(
            len(set(train.indices) | set(calibration.indices) | set(monitor.indices)), 30692
        )
        self.assertTrue(np.all(Source.targets[train.indices] <= 4))
        self.assertTrue(np.all(Source.targets[calibration.indices] <= 4))
        self.assertEqual(np.count_nonzero(Source.targets[monitor.indices] >= 5), 96)
        other = build_mnist_splits(Source(), 42, "clip_vit_b16")
        for first, second in zip((train, calibration, monitor), other):
            np.testing.assert_array_equal(first.indices, second.indices)

    def test_grayscale_normalization(self):
        image = Image.new("L", (28, 28), color=255)
        for name, mean, std in (
            ("dinov2reg_vit_small_14", 0.485, 0.229),
            ("clip_vit_b16", 0.48145466, 0.26862954),
        ):
            tensor = mnist_transform(name)(image)
            self.assertEqual(tuple(tensor.shape), (3, 224, 224))
            self.assertAlmostEqual(tensor[0, 0, 0].item(), (1 - mean) / std, places=5)

    def test_cached_results_and_model_midpoint(self):
        enable_original_imports()
        from src.evaluation.metrics import f1_score_max
        from src.evaluation.review import review_color_norm

        labels = np.array([0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.2, 0.4, 0.5])
        # The tie at .2 flags one normal along with all three positives.
        self.assertAlmostEqual(f1_score_max(labels, scores), 6 / 7)
        for cutoff in (0.02, 0.10):
            norm = review_color_norm({0: np.linspace(0.001, 0.15, 100)}, cutoff)
            self.assertAlmostEqual(float(norm(cutoff)), 0.5)


if __name__ == "__main__":
    unittest.main()

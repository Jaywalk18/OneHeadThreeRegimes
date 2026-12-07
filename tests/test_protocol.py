import csv
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "analysis")]
from evaluation.run_imagenet_c_eval import knn_top1
from linear_probe import probe_datasets
from simclr_cifar import simclr_augmentation
from summarize import HEADS, OBJECTIVES, load_core, variance_shares, welch_contrast
from vicreg_cifar import effective_rank


class ProtocolTests(unittest.TestCase):
    def test_six_training_recipes_and_frozen_probe(self):
        for objective in OBJECTIVES:
            with self.subTest(objective=objective), patch.object(sys, "argv", ["train", "--out-dir", "unused"]):
                args = importlib.import_module(objective + "_cifar").parse_args()
                self.assertEqual((args.dataset, args.aug, args.epochs, args.batch_size),
                                 ("imagenet100", "eml-aug", 200, 128))
                self.assertEqual(args.lr, 3e-4 if objective == "simclr" else 0.05)
                self.assertEqual((args.hidden_dim, args.proj_dim), (2048, 2048)
                                 if objective in ("vicreg", "barlow") else (512, 128))
        with patch.object(sys, "argv", ["probe", "--ckpt", "unused"]):
            args = importlib.import_module("linear_probe").parse_args()
        self.assertEqual((args.dataset, args.epochs, args.batch_size, args.lr),
                         ("imagenet100", 50, 256, 1e-3))

    def test_explicit_strength_and_probability_override_strong_recipe(self):
        strong = simclr_augmentation(aug="strong-jitter").transforms[2]
        explicit = simclr_augmentation(aug="strong-jitter", jitter_strength=0.4,
                                       jitter_p=0.8).transforms[2]
        self.assertEqual((strong.p, explicit.p), (1.0, 0.8))
        self.assertAlmostEqual(strong.transforms[0].brightness[0], 0.2)
        self.assertAlmostEqual(explicit.transforms[0].brightness[0], 0.6)

    def test_rank_is_undefined_for_zero_or_nonfinite_spectrum(self):
        self.assertIsNone(effective_rank(torch.ones(4, 3)))
        self.assertIsNone(effective_rank(torch.full((4, 3), float("nan"))))
        self.assertAlmostEqual(effective_rank(torch.eye(3)), 2., places=4)

    def test_probe_rejects_a_different_class_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split, cls in (("train", "a"), ("val", "b")):
                root = Path(tmp) / split / cls
                root.mkdir(parents=True)
                Image.new("RGB", (4, 4)).save(root / "image.png")
            with self.assertRaisesRegex(ValueError, "mappings differ"):
                probe_datasets("imagenet100", tmp, None)

    def test_corruption_votes_follow_labels_in_the_gallery(self):
        gallery = torch.eye(4)
        labels = torch.tensor([2, 0, 1, 3])
        order = torch.tensor([3, 0, 2])
        result = knn_top1(gallery[order], labels[order], gallery, labels, k=1, chunk=2)
        self.assertEqual(result, 1.)
        self.assertEqual(knn_top1(gallery[order], (labels[order]+1) % 4, gallery, labels, 1, 1), 0.)

    def test_interaction_and_contrast_follow_the_inputs(self):
        additive = np.array([[1., 3.], [2., 4.]])
        self.assertAlmostEqual(variance_shares(additive)[2], 0.)
        self.assertAlmostEqual(variance_shares(np.array([[1., -1.], [-1., 1.]]))[2], 1.)
        sample = np.array([3., 4., 5.])
        cases = {(obj, head): sample.copy() for obj in ("barlow", "vicreg") for head in ("mlp", "tanh")}
        cases["barlow", "tanh"] -= 2.
        contrast = welch_contrast(cases)
        self.assertAlmostEqual(contrast["estimate_pp"], -2.)
        self.assertLess(contrast["ci95_pp"][0], -2.)
        self.assertGreater(contrast["ci95_pp"][1], -2.)

    def test_duplicate_seed_does_not_replace_a_missing_run(self):
        fields = ["objective", "head", "seed", "final_top1_pct"]
        row = dict(zip(fields, (OBJECTIVES[0], HEADS[0], 0, 0.)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "observations.csv"
            with path.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=fields)
                writer.writeheader()
                writer.writerows([row, row])
            with self.assertRaisesRegex(ValueError, "duplicate core seed"):
                load_core(path)


if __name__ == "__main__":
    unittest.main()

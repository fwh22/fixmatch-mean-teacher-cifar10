"""Offline invariant tests. Run with python -m unittest discover -s tests -v."""
import math
import unittest

import numpy as np
import torch
from torch import nn

from ssl_cifar.data import ToyImages, View, balanced_split, transform
from ssl_cifar.engine import losses
from ssl_cifar.methods import consistency_loss, fixmatch_loss, make_ema, update_ema
from ssl_cifar.models import build_model


class DataTests(unittest.TestCase):
    def test_disjoint_balanced_repeatable(self):
        raw = ToyImages()
        split = balanced_split(raw.targets, 20, 30, 4)
        again = balanced_split(raw.targets, 20, 30, 4)
        parts = (split.labeled, split.unlabeled, split.validation)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(raw)))
        np.testing.assert_array_equal(split.labeled, again.labeled)
        for values in parts:
            counts = np.bincount(np.array(raw.targets)[values])
            np.testing.assert_array_equal(counts, np.full(10, len(values) // 10))
        self.assertFalse(np.array_equal(split.labeled, balanced_split(raw.targets, 20, 30, 5).labeled))

    def test_invalid_counts(self):
        raw = ToyImages()
        for l, v in [(25, 10), (0, 10), (10, 0), (90, 30)]:
            with self.subTest(labeled=l, val=v), self.assertRaises(ValueError):
                balanced_split(raw.targets, l, v, 0)

    def test_two_view_data_has_no_target(self):
        base = ToyImages()
        view = View(base, [0], transform("weak"), transform("strong"))
        torch.manual_seed(1)
        images = view[0]
        base.targets[0] = 9
        torch.manual_seed(1)
        for before, after in zip(images, view[0], strict=True):
            self.assertEqual(before.shape, (3, 32, 32))
            torch.testing.assert_close(before, after)


class AlgorithmTests(unittest.TestCase):
    def test_mask_and_denominator(self):
        weak = torch.tensor([[7., 0.], [0., 0.]], requires_grad=True)
        strong = torch.zeros((2, 2), requires_grad=True)
        loss, fraction = fixmatch_loss(weak, strong, .95)
        self.assertAlmostEqual(loss.item(), math.log(2) / 2, places=6)
        self.assertEqual(fraction.item(), .5)
        loss.backward()
        self.assertIsNone(weak.grad)
        torch.testing.assert_close(strong.grad, torch.tensor([[-.25, .25], [0., 0.]]))

    def test_no_accepted_examples(self):
        weak = torch.zeros((3, 2))
        strong = torch.randn((3, 2), requires_grad=True)
        value, fraction = fixmatch_loss(weak, strong, .9)
        value.backward()
        self.assertEqual((value.item(), fraction.item()), (0., 0.))
        torch.testing.assert_close(strong.grad, torch.zeros_like(strong))

    def test_consistency_has_no_teacher_gradient(self):
        student = torch.tensor([[1., 0.]], requires_grad=True)
        teacher = torch.tensor([[0., 1.]], requires_grad=True)
        loss = consistency_loss(student, teacher)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.abs().sum().item(), 0.)
        self.assertEqual(consistency_loss(student, student).item(), 0.)

    def test_ema_is_frozen_and_copies_bn_buffers(self):
        m = nn.BatchNorm2d(2)
        ema = make_ema(m)
        self.assertFalse(ema.training)
        self.assertTrue(all(not p.requires_grad for p in ema.parameters()))
        with torch.no_grad():
            m.weight.fill_(3)
            m.num_batches_tracked.fill_(23)
        update_ema(ema, m, .9, 2)
        torch.testing.assert_close(ema.weight, torch.full((2,), 2.))
        self.assertEqual(ema.num_batches_tracked.item(), 23)

    def test_three_objectives_and_different_batch_sizes(self):
        x, y = torch.randn(2, 3, 32, 32), torch.tensor([1, 2])
        views = (torch.randn(6, 3, 32, 32), torch.randn(6, 3, 32, 32))
        for method in ("supervised", "fixmatch", "mean-teacher"):
            with self.subTest(method=method):
                model = build_model("tiny")
                ema = make_ema(model)
                ce, u, mask = losses(method, model, ema, x, y, views, .0)
                (ce + u).backward()
                self.assertEqual(ce.ndim, 0)
                self.assertTrue(torch.isfinite(ce + u))
                self.assertTrue(all(w.grad is None for w in ema.parameters()))
                if method == "supervised":
                    self.assertEqual(u.item(), 0.)
                else:
                    self.assertGreater(u.item(), 0.)
                if method == "fixmatch":
                    self.assertEqual(mask.item(), 1.)

    def test_wide_resnet_shape(self):
        model = build_model("wrn28-2").eval()
        with torch.no_grad():
            self.assertEqual(model(torch.zeros(2, 3, 32, 32)).shape, (2, 10))


if __name__ == "__main__":
    unittest.main()

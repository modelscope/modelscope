# Copyright (c) Alibaba, Inc. and its affiliates.

import math
import unittest
from functools import partial
from unittest.mock import patch

import torch

from modelscope.metrics import image_denoise_metric
from modelscope.metrics.builder import MetricKeys
from modelscope.metrics.image_denoise_metric import ImageDenoiseMetric
from modelscope.utils.test_utils import test_level


@unittest.skipUnless(test_level() >= 0, 'skip test in current test level')
class TestImageDenoiseMetric(unittest.TestCase):

    def setUp(self):

        def images(values):
            return torch.tensor(values).view(-1, 1, 1, 1).expand(-1, 3, 12, 12)

        self.preds = images([0.5, 0.375, 0.75])
        self.targets = images([0., 0.25, 0.5])

    def _evaluate(self, metric):
        if torch.cuda.is_available():
            return metric.evaluate()
        # The default 3D SSIM implementation requires CUDA.
        ssim = partial(image_denoise_metric.calculate_ssim, ssim3d=False)
        with patch.object(image_denoise_metric, 'calculate_ssim', ssim):
            return metric.evaluate()

    def test_uneven_batches_match_individual_images(self):
        # NAFNet returns one list of singleton tensors per output.
        preds = list(self.preds.split(1))
        targets = list(self.targets.split(1))
        individual = ImageDenoiseMetric()
        for pred, target in zip(preds, targets):
            individual.add({'pred': [pred], 'target': [target]}, {})
        expected = self._evaluate(individual)
        self.assertAlmostEqual(expected[MetricKeys.PSNR], 20 * math.log10(4))

        first = ImageDenoiseMetric()
        first.add({'pred': preds[:2], 'target': targets[:2]}, {})
        last = ImageDenoiseMetric()
        last.add({'pred': preds[2:], 'target': targets[2:]}, {})
        first.merge(last)
        self.assertEqual(self._evaluate(first), expected)

    def test_tensor_batch_matches_chw_images(self):
        batch = ImageDenoiseMetric()
        batch.add({'pred': self.preds, 'target': self.targets}, {})
        individual = ImageDenoiseMetric()
        for pred, target in zip(self.preds, self.targets):
            individual.add({'pred': pred, 'target': target}, {})
        self.assertEqual(self._evaluate(batch), self._evaluate(individual))

    def test_mismatched_batch_sizes(self):
        metric = ImageDenoiseMetric()
        metric.add({'pred': self.preds, 'target': self.targets[:2]}, {})
        with self.assertRaisesRegex(ValueError, 'predictions and targets'):
            self._evaluate(metric)


if __name__ == '__main__':
    unittest.main()

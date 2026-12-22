# Copyright (c) Alibaba, Inc. and its affiliates.
import unittest

import torch

from modelscope.metrics.builder import MetricKeys
from modelscope.metrics.movie_scene_segmentation_metric import (
    MovieSceneSegmentationMetric, )


class MovieSceneSegmentationMetricTest(unittest.TestCase):

    def test_no_correct_scene_boundaries(self):
        for preds in ([0, 0], [0, 1]):
            with self.subTest(preds=preds):
                metric = MovieSceneSegmentationMetric()
                metric.add({'pred': torch.tensor(preds)},
                           {'label': torch.tensor([1, 0])})
                self.assertEqual(metric.evaluate()[MetricKeys.F1], 0.)

    def test_partial_match(self):
        metric = MovieSceneSegmentationMetric()
        metric.add({'pred': torch.tensor([1, 0, 1])},
                   {'label': torch.tensor([1, 1, 0])})
        self.assertAlmostEqual(metric.evaluate()[MetricKeys.F1], 50., places=3)

# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest

import numpy as np

from modelscope.metrics.builder import MetricKeys
from modelscope.metrics.text_ranking_metric import TextRankingMetric


class TestTextRankingMetric(unittest.TestCase):

    def test_mrr_with_numeric_relevance_labels(self):
        for dtype in (np.int32, np.float32):
            with self.subTest(dtype=dtype):
                metric = TextRankingMetric(mrr_k=2)
                metric.qids = [1, 1, 2, 2]
                metric.logits = [0.9, 0.1, 0.8, 0.2]
                metric.labels = list(np.array([1, 0, 0, 1], dtype=dtype))
                self.assertEqual(metric.evaluate()[MetricKeys.MRR], 0.75)

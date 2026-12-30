# Copyright (c) Alibaba, Inc. and its affiliates.

import pickle
import unittest

import torch

from modelscope.metrics.builder import MetricKeys
from modelscope.metrics.inbatch_recall_metric import InbatchRecallMetric
from modelscope.outputs import OutputKeys


class TestInbatchRecallMetric(unittest.TestCase):

    def add_batch(self, metric, images, texts):
        metric.add(
            {
                OutputKeys.IMG_EMBEDDING: images,
                OutputKeys.TEXT_EMBEDDING: texts,
            }, {})

    def test_all_images_remain_candidates_across_query_blocks(self):
        generator = torch.Generator().manual_seed(37)
        images = torch.randn(1025, 16, generator=generator)
        images = torch.nn.functional.normalize(images)
        texts = images.clone()
        # The best image for the last query is in the first block.
        texts[-1] = images[0]
        expected = (images @ texts.t()).argmax(dim=0)
        self.assertEqual(expected[-1].item(), 0)
        hits = (expected == torch.arange(len(texts))).sum().item()

        metric = InbatchRecallMetric()
        self.add_batch(metric, images, texts)
        self.assertEqual(metric.evaluate()[MetricKeys.BatchAcc],
                         hits / len(texts))

    def test_ties_use_first_image_and_merge_weights_by_batch_size(self):
        metric = InbatchRecallMetric()
        features = torch.ones(513, 8)
        self.add_batch(metric, features, features)
        self.assertEqual(metric.evaluate()[MetricKeys.BatchAcc], 1 / 513)

        other = InbatchRecallMetric()
        self.add_batch(other, torch.eye(3), torch.eye(3))
        metric.merge(pickle.loads(pickle.dumps(other)))
        self.assertEqual(metric.evaluate()[MetricKeys.BatchAcc], 4 / 516)


if __name__ == '__main__':
    unittest.main()

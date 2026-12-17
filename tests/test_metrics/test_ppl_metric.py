import math
import pickle
import unittest

import torch

from modelscope.metrics.ppl_metric import PplMetric


class TestPplMetric(unittest.TestCase):

    def setUp(self):
        # The target has probability 1/2 once and 1/8 three times.
        self.logits = torch.zeros(2, 3, 2, dtype=torch.float64)
        self.logits[1, :, 1] = math.log(7)
        self.labels = torch.tensor([[0, -100, -100], [0, 0, 0]])
        self.expected = (2 * 8**3)**0.25

    def test_batch_partition(self):
        together = PplMetric()
        together.add({'logits': self.logits}, {'labels': self.labels})
        self.assertAlmostEqual(together.evaluate()['ppl'], self.expected)

        split = PplMetric()
        for i in range(2):
            split.add({'logits': self.logits[i:i + 1]},
                      {'labels': self.labels[i:i + 1]})
        self.assertAlmostEqual(split.evaluate()['ppl'], self.expected)

    def test_merge(self):
        first, second = PplMetric(), PplMetric()
        first.add({'logits': self.logits[:1]}, {'labels': self.labels[:1]})
        second.add({'logits': self.logits[1:]}, {'labels': self.labels[1:]})
        first.merge(pickle.loads(pickle.dumps(second)))
        self.assertAlmostEqual(first.evaluate()['ppl'], self.expected)

    def test_ignored_batch(self):
        metric = PplMetric()
        ignored = torch.full_like(self.labels, -100)
        metric.add({'logits': self.logits}, {'labels': ignored})
        self.assertTrue(math.isnan(metric.evaluate()['ppl']))
        metric.add({'logits': self.logits}, {'labels': self.labels})
        self.assertAlmostEqual(metric.evaluate()['ppl'], self.expected)


if __name__ == '__main__':
    unittest.main()

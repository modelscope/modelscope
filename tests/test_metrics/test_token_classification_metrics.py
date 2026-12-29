# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest

import numpy as np

from modelscope.metrics.token_classification_metric import \
    TokenClassificationMetric
from modelscope.utils.import_utils import exists
from modelscope.utils.test_utils import test_level


class TestTokenClsMetrics(unittest.TestCase):

    @unittest.skipUnless(
        exists('seqeval'), 'Skip because seqeval is not installed.')
    def test_variable_length_batches(self):
        label2id = {'B-city': 0, 'I-city': 1, 'O': 2}
        metric = TokenClassificationMetric(label2id=label2id)
        other = TokenClassificationMetric(label2id=label2id)
        # One correctly predicted city, then a missed two-token city.
        short = {'logits': np.eye(3)[[2, 0, 2]][None, ...]}
        long = {'logits': np.eye(3)[[2, 2, 2, 2, 2]][None, ...]}
        short_labels = {'labels': np.array([[-100, 0, -100]])}
        long_labels = {'labels': np.array([[-100, 0, 1, 2, -100]])}
        metric.add(short, short_labels)
        other.add(long, long_labels)
        metric.merge(other)

        result = metric.evaluate()
        self.assertAlmostEqual(result['precision'], 1.0)
        self.assertAlmostEqual(result['recall'], 0.5)
        self.assertAlmostEqual(result['f1'], 2 / 3)
        self.assertAlmostEqual(result['accuracy'], 0.5)

    @unittest.skipUnless(
        exists('seqeval'), 'Skip because seqeval is not installed.')
    def test_value(self):
        metric = TokenClassificationMetric()

        class Trainer:
            pass

        metric.trainer = Trainer()
        metric.trainer.label2id = {
            'B-obj': 0,
            'I-obj': 1,
            'O': 2,
        }

        outputs = {
            'logits':
            np.array([[[2.0, 1.0, 0.5], [1.0, 1.5, 1.0], [2.0, 1.0, 3.0],
                       [2.4, 1.5, 4.0], [2.0, 1.0, 3.0], [2.4, 1.5, 1.7],
                       [2.0, 1.0, 0.5], [2.4, 1.5, 0.5]]])
        }
        inputs = {'labels': np.array([[0, 1, 2, 2, 0, 1, 2, 2]])}
        metric.add(outputs, inputs)
        ret = metric.evaluate()
        self.assertTrue(np.isclose(ret['precision'], 0.25))
        self.assertTrue(np.isclose(ret['recall'], 0.5))
        self.assertTrue(np.isclose(ret['accuracy'], 0.5))
        print(ret)


if __name__ == '__main__':
    unittest.main()

# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest

import numpy as np

from modelscope.metrics.ned_metric import NedMetric
from modelscope.outputs import OutputKeys
from modelscope.utils.test_utils import test_level


class TestNedMetric(unittest.TestCase):

    def test_text_predictions_without_output_labels(self):
        metric = NedMetric()
        metric.add({OutputKeys.TEXT: ['cat']}, {OutputKeys.LABELS: ['cut']})
        metric.add({OutputKeys.CAPTION: np.array(['car'])},
                   {OutputKeys.LABEL: np.array(['car'])})
        self.assertAlmostEqual(metric.evaluate()['ned'], (2 / 3 + 1) / 2)

    def test_prediction_priority_and_label_fallback(self):
        metric = NedMetric()
        metric.add(
            {
                OutputKeys.CAPTION: None,
                OutputKeys.TEXT: ['cat'],
                OutputKeys.LABEL: ['dog']
            }, {OutputKeys.LABEL: ['cat']})
        metric.add({OutputKeys.LABEL: ['car']}, {OutputKeys.LABEL: ['car']})
        self.assertEqual(metric.evaluate()['ned'], 1.0)

    @unittest.skipUnless(test_level() >= 0, 'skip test in current test level')
    def test_an_empty_string_does_not_score_below_zero(self):
        metric = NedMetric()
        metric.preds = ['', 'ab', 'cat', 'yes']
        metric.labels = ['ab', '', 'cut', 'yes']
        score = metric.evaluate()['ned']
        # An empty string against "ab" used to return distance 2, so the
        # score was -1. The normalized distance is 1, so the score is 0.
        # cat/cut is still 2/3 and an exact match is still 1.
        expected_score = (0.0 + 0.0 + (1.0 - 1.0 / 3.0) + 1.0) / 4.0
        self.assertAlmostEqual(score, expected_score)


if __name__ == '__main__':
    unittest.main()

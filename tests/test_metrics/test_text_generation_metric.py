# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest

from modelscope.metrics.text_generation_metric import TextGenerationMetric


class TestTextGenerationMetric(unittest.TestCase):

    def test_empty_hypotheses(self):
        metric = TextGenerationMetric()
        metric.add({'preds': ['', '  ']}, {'tgts': ['one two', 'three four']})
        self.assertEqual(metric.evaluate(), {
            'rouge-1': 0.0,
            'rouge-l': 0.0,
            'bleu-1': 0.0,
            'bleu-4': 0.0
        })

    def test_periods_are_filtered_only_for_rouge(self):
        metric = TextGenerationMetric()
        metric.add({'preds': ['. . . .']}, {'tgts': ['. . . .']})
        result = metric.evaluate()
        self.assertEqual(result['rouge-1'], 0.0)
        self.assertEqual(result['rouge-l'], 0.0)
        self.assertAlmostEqual(result['bleu-4'], 1.0)

    def test_filtered_pairs_stay_in_the_denominator(self):
        metric = TextGenerationMetric()
        metric.add({'preds': ['one two']}, {'tgts': ['one two']})
        self.assertAlmostEqual(metric.evaluate()['rouge-1'], 1.0)
        metric.add({'preds': ['']}, {'tgts': ['three four']})
        result = metric.evaluate()
        self.assertAlmostEqual(result['rouge-1'], 0.5)
        self.assertAlmostEqual(result['rouge-l'], 0.5)


if __name__ == '__main__':
    unittest.main()

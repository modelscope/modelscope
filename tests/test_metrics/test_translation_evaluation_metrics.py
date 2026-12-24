# Copyright (c) Alibaba, Inc. and its affiliates.

import unittest

from modelscope.metrics.translation_evaluation_metric import \
    TranslationEvaluationMetric
from modelscope.models.nlp.unite.configuration import InputFormat
from modelscope.utils.test_utils import test_level


class TestTranslationEvaluationMetrics(unittest.TestCase):

    @unittest.skipUnless(test_level() >= 0, 'skip test in current test level')
    def test_value(self):
        metric = TranslationEvaluationMetric(gap_threshold=25.0)

        outputs = {'score': [0.25, 0.22, 0.30, 0.78, 1.11, 0.95, 1.00, 0.86]}
        inputs = {
            'lp': ['zh-en'] * 8,
            'segment_id': [0, 0, 0, 1, 1, 2, 2, 2],
            'raw_score': [94.0, 60.0, 25.0, 59.5, 90.0, 100.0, 80.0, 60.0],
            'input_format': [InputFormat.SRC_REF] * 8,
        }
        metric.add(outputs, inputs)
        result = metric.evaluate()
        self.assertAlmostEqual(result['src-ref_zh-en'], 1 / 5)
        self.assertAlmostEqual(result['src-ref_avg'], 1 / 5)

    def test_groups_compare_their_own_scores(self):
        metric = TranslationEvaluationMetric()
        metric.add({'score': [2, 1, 1, 2, 1, 2]}, {
            'lp': ['zh-en', 'en-de', 'zh-en', 'en-de', 'zh-en', 'zh-en'],
            'segment_id': [0] * 6,
            'raw_score': [95, 95, 70, 70, 95, 70],
            'input_format': [InputFormat.SRC] * 4 + [InputFormat.REF] * 2,
        })
        self.assertEqual(
            metric.evaluate(), {
                'src_zh-en': 1.0,
                'src_en-de': -1.0,
                'src_avg': 0.0,
                'ref_zh-en': -1.0,
                'ref_avg': -1.0
            })

    def test_single_segment_excludes_ties_and_small_gaps(self):
        metric = TranslationEvaluationMetric()
        metric.add({'score': [1, 1, 2]}, {
            'lp': ['zh-en'] * 3,
            'segment_id': [0] * 3,
            'raw_score': [10, 90, 80],
            'input_format': [InputFormat.SRC_REF] * 3,
        })
        self.assertEqual(metric.evaluate()['src-ref_zh-en'], 1.0)

    def test_merge_keeps_hypotheses_for_each_segment_together(self):
        first = TranslationEvaluationMetric()
        second = TranslationEvaluationMetric()
        inputs = {
            'lp': ['zh-en'] * 2,
            'segment_id': [0, 1],
            'input_format': [InputFormat.SRC_REF] * 2,
        }
        first.add({'score': [1, 2]}, dict(inputs, raw_score=[10, 10]))
        second.add({'score': [2, 1]}, dict(inputs, raw_score=[90, 90]))
        first.merge(second)
        self.assertEqual(first.evaluate()['src-ref_zh-en'], 0.0)


if __name__ == '__main__':
    unittest.main()
